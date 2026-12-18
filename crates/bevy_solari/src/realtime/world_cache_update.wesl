import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_pbr::render::utils::{rand_f, rand_range_u, sample_cosine_hemisphere};
import bevy_render::maths::PI;
import package::realtime::light_candidates::{generate_directional_light_candidate, generate_local_light_candidate, light_candidate_split, local_light_candidate, LightCandidate, NO_LIGHT_TILE_SLOT};
import package::scene::sampling::{area_to_solid_angle_pdf, calculate_resolved_light_contribution, emissive_light_area_pdf, local_light_count, power_heuristic, ResolvedLightSample, trace_visibility, sample_environment_map_light};
import package::scene::bindings::{trace_ray, resolve_ray_hit_full, RAY_T_MIN};
import package::realtime::world_cache_query::query_world_cache;
import package::realtime::bindings::{
    view,
    constants,
    world_cache,
};

enable wgpu_ray_query;

@if(WORLD_CACHE_FORCE_OPAQUE)
const WORLD_CACHE_RAY_FLAG = RAY_FLAG_FORCE_OPAQUE;
@if(!WORLD_CACHE_FORCE_OPAQUE)
const WORLD_CACHE_RAY_FLAG = RAY_FLAG_NONE;

// Each workgroup sees a dispersed set of hashed world-space cells.
var<workgroup> observed_change: array<vec2<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn update_world_cache(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(global_invocation_id) thread_id: vec3<u32>) {
    let active_cell_id = get_active_cell(thread_id.x);
    let lane = thread_id.x % 64u;
    var cell_index = 0u;
    var new_radiance = vec3(0.0);
    var old_radiance = vec4(0.0);
    if active_cell_id != NO_ACTIVE_CELL {
        cell_index = world_cache.active_cell_indices[active_cell_id];
        let geometry_data = world_cache.geometry_data[cell_index];
        var rng = cell_index + constants.frame_rng;

        // Direct light
        new_radiance = sample_random_light_ris(geometry_data.world_position, geometry_data.world_normal, workgroup_id.xy, &rng);

        // Indirect light
        new_radiance += trace_gi_ray(geometry_data.world_position, geometry_data.world_normal, cell_index, &rng);

        // Blend the new sample into the cell
        old_radiance = world_cache.radiance[cell_index];
    }
    // Normalize against the prior estimate so no single bright cell dominates.
    let prior = luminance(old_radiance.rgb);
    let current = luminance(new_radiance);
    let pair = vec2(prior, min(current, 8.0 * prior)) / max(prior, 0.01);
    observed_change[lane] = select(vec2(0.0), pair, old_radiance.a >= 6.0);
    workgroupBarrier();
    var cohort = vec2(0.0);
    for (var i = 0u; i < 64u; i++) {
        cohort += observed_change[i];
    }
    if active_cell_id == NO_ACTIVE_CELL { return; }
    let ratio = clamp(cohort.y / max(cohort.x, 0.001), 0.1, 4.0);
    let consensus = cohort.x >= 28.0 && (ratio < 0.55 || ratio > 1.9);
    if consensus {
        old_radiance = vec4(old_radiance.rgb * ratio, old_radiance.a);
    }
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

    let light_distance = distance(selected.resolved_light_sample.world_position.xyz, world_position);
    let gi_ray_can_hit_light = light_contribution.brdf_rays_can_hit && light_distance < constants.world_cache_max_gi_ray_distance;
    if gi_ray_can_hit_light && light_contribution.inverse_solid_angle_pdf > 0.0 {
        let p_nee_strategy = 1.0 / light_contribution.inverse_solid_angle_pdf;
        let p_brdf_at_nee = saturate(dot(world_normal, light_contribution.wi)) / PI;
        let nee_mis_weight = power_heuristic(p_nee_strategy, p_brdf_at_nee);
        unbiased_contribution_weight *= nee_mis_weight;
    }

    return contribution * unbiased_contribution_weight;
}

/// x: target function, y: inverse pdf of the candidate
fn world_cache_light_target_function(resolved_light_sample: ResolvedLightSample, world_position: vec3<f32>, world_normal: vec3<f32>) -> vec2<f32> {
    let light_contribution = calculate_resolved_light_contribution(resolved_light_sample, world_position, world_normal);
    let contribution = light_contribution.radiance * saturate(dot(light_contribution.wi, world_normal));
    return vec2(luminance(contribution), light_contribution.inverse_pdf);
}

fn trace_gi_ray(world_position: vec3<f32>, world_normal: vec3<f32>, cell_index: u32, rng: ptr<function, u32>) -> vec3<f32> {
    let ray_direction = sample_cosine_hemisphere(world_normal, rng);
    let ray = trace_ray(world_position + (world_normal * RAY_T_MIN), ray_direction, RAY_T_MIN, constants.world_cache_max_gi_ray_distance, WORLD_CACHE_RAY_FLAG);
    if ray.kind == RAY_QUERY_INTERSECTION_NONE {
        // The ray is cut short at world_cache_max_gi_ray_distance to save on traversal costs.
        // A miss here may actually have been a surface further away if we kept tracing, and not actually have been a miss.
        // We could be leaking sky light due to this if world_cache_max_gi_ray_distance is too small.
        return PI * sample_environment_map_light(ray_direction);
    }

    let ray_hit = resolve_ray_hit_full(ray, -ray_direction, 0.0);
    var radiance = vec3(0.0);

    let NdotV_hit = dot(ray_hit.world_normal, -ray_direction);
    if any(ray_hit.material.emissive > vec3(0.0)) && NdotV_hit > 0.0 {
        let split = light_candidate_split(constants.world_cache_local_light_sample_count);
        let p_light = area_to_solid_angle_pdf(emissive_light_area_pdf(ray_hit, local_light_count()), ray.t, NdotV_hit);
        let p_brdf = saturate(dot(world_normal, ray_direction)) / PI;
        let emissive_mis_weight = power_heuristic(p_brdf, p_light * f32(split.local));
        radiance += PI * ray_hit.material.emissive * emissive_mis_weight;
    }

    if ray.front_face || ray_hit.double_sided {
        let cell_life = atomicLoad(&world_cache.life[cell_index]);
        let cached_radiance = query_world_cache(ray_hit.world_position, ray_hit.geometric_world_normal, view.world_position, cell_life, rng);
        radiance += ray_hit.material.base_color * cached_radiance;
    }

    return radiance;
}
