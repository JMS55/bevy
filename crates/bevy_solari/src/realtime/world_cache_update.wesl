import package::scene::bindings::passes_alpha_test_at;
import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_pbr::render::utils::{rand_f, rand_range_u, sample_cosine_hemisphere};
import bevy_render::maths::PI;
import package::realtime::light_candidates::{generate_directional_light_candidate, generate_local_light_candidate, light_candidate_split, local_light_candidate, LightCandidate, NO_LIGHT_TILE_SLOT};
import package::scene::sampling::{calculate_resolved_light_contribution, ResolvedLightSample, trace_visibility, sample_environment_map_light};
import package::scene::bindings::RAY_T_MIN;
import package::scene::shading_ray::{ShadingPayload, shading_closest_hit, shading_miss, trace_shading_ray, ShadingRay};
import package::scene::ray_cone::RayCone;
import package::realtime::world_cache_query::query_world_cache;
import package::realtime::bindings::{
    view,
    constants,
    world_cache,
};

enable wgpu_ray_query;
enable wgpu_ray_tracing_pipeline;
enable wgpu_ray_tracing_invocation_reorder;
enable primitive_index;

// Stages of every ray tracing pipeline. Hits are shaded in ray generation unless the
// CLOSEST_HIT_SHADING or MISS_SHADER experiment variants move that work into these stages.
var<incoming_ray_payload> incoming_payload: ShadingPayload;

@miss
@incoming_payload(incoming_payload)
fn miss(@builtin(world_ray_direction) ray_direction: vec3<f32>) {
    incoming_payload = shading_miss(incoming_payload, ray_direction);
}

@closest_hit
@incoming_payload(incoming_payload)
fn closest_hit(@builtin(instance_custom_data) instance_id: u32, @builtin(primitive_index) triangle_id: u32, @builtin(hit_barycentrics) barycentrics: vec2<f32>, @builtin(hit_kind) hit_kind: u32, @builtin(world_ray_direction) ray_direction: vec3<f32>, @builtin(ray_t_current_max) t: f32) {
    incoming_payload = shading_closest_hit(incoming_payload, instance_id, triangle_id, barycentrics, hit_kind, ray_direction, t);
}

@any_hit
@incoming_payload(incoming_payload)
fn any_hit(@builtin(instance_custom_data) instance_id: u32, @builtin(primitive_index) triangle_id: u32, @builtin(hit_barycentrics) barycentrics: vec2<f32>) {
    if !passes_alpha_test_at(instance_id, triangle_id, barycentrics) {
        ignoreIntersection();
    }
}

@if(WORLD_CACHE_FORCE_OPAQUE)
const WORLD_CACHE_RAY_FLAG = RAY_FLAG_FORCE_OPAQUE;
@if(!WORLD_CACHE_FORCE_OPAQUE)
const WORLD_CACHE_RAY_FLAG = RAY_FLAG_NONE;

fn trace_world_cache_ray(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_max: f32) -> ShadingRay {
    return trace_shading_ray(ray_origin, ray_direction, RAY_T_MIN, ray_t_max, WORLD_CACHE_RAY_FLAG, RayCone(0.0, 0.0), 4u, 0u);
}

@if(COMPUTE_ENTRY)
@compute @workgroup_size(64, 1, 1)
fn update_world_cache(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(global_invocation_id) global_id: vec3<u32>) {
    update_world_cache_impl(global_id.x, workgroup_id);
}

// Launched as (64, ceil(update_count / 64), 1) rays, standing in for 64-wide workgroups.
@if(!COMPUTE_ENTRY)
@ray_generation
fn update_world_cache(@builtin(ray_invocation_id) ray_id: vec3<u32>) {
    update_world_cache_impl(ray_id.x + ray_id.y * 64u, vec3(ray_id.y, 0u, 0u));
}

fn update_world_cache_impl(active_cell_index: u32, workgroup_id: vec3<u32>) {
    let active_cell_id = get_active_cell(active_cell_index);
    if active_cell_id == NO_ACTIVE_CELL { return; }

    let cell_index = world_cache.active_cell_indices[active_cell_id];
    let geometry_data = world_cache.geometry_data[cell_index];
    var rng = cell_index + constants.frame_rng;

    // Direct light
    var new_radiance = sample_random_light_ris(geometry_data.world_position, geometry_data.world_normal, workgroup_id.xy, &rng);

    // Indirect light
    let ray_direction = sample_cosine_hemisphere(geometry_data.world_normal, &rng);
    let shading_ray = trace_world_cache_ray(geometry_data.world_position + (geometry_data.world_normal * RAY_T_MIN), ray_direction, constants.world_cache_max_gi_ray_distance);
    let ray = shading_ray.ray;
    if ray.kind != RAY_QUERY_INTERSECTION_NONE {
        let ray_hit = shading_ray.hit;
        if ray.front_face || ray_hit.double_sided {
            let cell_life = atomicLoad(&world_cache.life[cell_index]);
            let radiance = query_world_cache(ray_hit.world_position, ray_hit.geometric_world_normal, view.world_position, cell_life, &rng);
            new_radiance += ray_hit.material.base_color * radiance;
        }
    } else {
        // The ray is cut short at world_cache_max_gi_ray_distance to save on traversal costs.
        // A miss here may actually have been a surface further away if we kept tracing, and not actually have been a miss.
        // We could be leaking sky light due to this if world_cache_max_gi_ray_distance is too small.
        new_radiance += PI * shading_ray.miss_radiance;
    }

    // Blend the new sample into the cell
    let old_radiance = world_cache.radiance[cell_index];
    let luminance_delta = world_cache.luminance_deltas[cell_index];

    // https://bsky.app/profile/gboisse.bsky.social/post/3m5blga3ftk2a
    let sample_count = min(old_radiance.a + 1.0, constants.world_cache_max_temporal_samples);
    let frames_between_updates = ceil(f32(world_cache.active_cells_count) / f32(constants.world_cache_max_cell_updates_per_frame));
    let trend = abs(luminance_delta) * min(16.0 / frames_between_updates, 8.0);
    let alpha = trend / max(luminance(old_radiance.rgb), 0.001);
    let max_sample_count = mix(constants.world_cache_max_temporal_samples, 1.0, pow(saturate(alpha), 1.0 / 8.0));
    let blend_amount = max(1.0 / min(sample_count, max_sample_count), saturate(frames_between_updates / constants.world_cache_max_temporal_samples));

    let blended_radiance = mix(old_radiance.rgb, new_radiance, blend_amount);
    let blended_luminance_delta = mix(luminance_delta, luminance(blended_radiance) - luminance(old_radiance.rgb), 1.0 / 8.0);

    world_cache.radiance[cell_index] = vec4(blended_radiance, sample_count);
    world_cache.luminance_deltas[cell_index] = blended_luminance_delta;
}

const NO_ACTIVE_CELL = 0xFFFFFFFFu;

fn get_active_cell(thread_id: u32) -> u32 {
    let active_cells_count = world_cache.active_cells_count;
    if thread_id >= min(active_cells_count, constants.world_cache_max_cell_updates_per_frame) { return NO_ACTIVE_CELL; }

    return (world_cache.update_window_start + thread_id) % active_cells_count;
}

fn sample_random_light_ris(world_position: vec3<f32>, world_normal: vec3<f32>, workgroup_id: vec2<u32>, rng: ptr<function, u32>) -> vec3<f32> {
    let split = light_candidate_split(constants.world_cache_local_light_sample_count);
    var workgroup_rng = (workgroup_id.x * 5782582u) + workgroup_id.y;
    let light_tile_start = rand_range_u(128u, &workgroup_rng) * 1024u;

    // Only the winner's light tile slot (or its directional candidate's RNG state) is kept, and
    // the winner is resolved again after the loop.
    var weight_sum = 0.0;
    var selected_target_function = 0.0;
    var selected_light_tile_slot = NO_LIGHT_TILE_SLOT;
    var selected_directional_rng = 0u;
    for (var i = 0u; i < split.directional; i++) {
        let candidate_rng = *rng;
        let candidate = generate_directional_light_candidate(split, rng);
        let target_function = world_cache_light_target_function(candidate.resolved_light_sample, world_position, world_normal);
        let resampling_weight = target_function.x * target_function.y;
        weight_sum += resampling_weight;
        if rand_f(rng) * weight_sum < resampling_weight {
            selected_target_function = target_function.x;
            selected_light_tile_slot = NO_LIGHT_TILE_SLOT;
            selected_directional_rng = candidate_rng;
        }
    }
    let tile_offset = rand_range_u(1024u, rng);
    for (var i = 0u; i < split.local; i++) {
        let candidate = generate_local_light_candidate(split, light_tile_start, tile_offset, i);
        let target_function = world_cache_light_target_function(candidate.resolved_light_sample, world_position, world_normal);
        let resampling_weight = target_function.x * target_function.y;
        weight_sum += resampling_weight;
        if rand_f(rng) * weight_sum < resampling_weight {
            selected_target_function = target_function.x;
            selected_light_tile_slot = candidate.light_tile_slot;
        }
    }

    if selected_target_function <= 0.0 { return vec3(0.0); }

    var selected: LightCandidate;
    if selected_light_tile_slot == NO_LIGHT_TILE_SLOT {
        var directional_rng = selected_directional_rng;
        selected = generate_directional_light_candidate(split, &directional_rng);
    } else {
        selected = local_light_candidate(split, selected_light_tile_slot);
    }
    let light_contribution = calculate_resolved_light_contribution(selected.resolved_light_sample, world_position, world_normal);
    let contribution = light_contribution.radiance * saturate(dot(light_contribution.wi, world_normal));

    var unbiased_contribution_weight = weight_sum / selected_target_function;
    unbiased_contribution_weight *= trace_visibility(world_position + (world_normal * RAY_T_MIN), selected.resolved_light_sample.world_position, WORLD_CACHE_RAY_FLAG);

    return contribution * unbiased_contribution_weight;
}

/// x: target function, y: inverse pdf of the candidate
fn world_cache_light_target_function(resolved_light_sample: ResolvedLightSample, world_position: vec3<f32>, world_normal: vec3<f32>) -> vec2<f32> {
    let light_contribution = calculate_resolved_light_contribution(resolved_light_sample, world_position, world_normal);
    let contribution = light_contribution.radiance * saturate(dot(light_contribution.wi, world_normal));
    return vec2(luminance(contribution), light_contribution.inverse_pdf);
}
