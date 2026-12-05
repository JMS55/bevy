import package::scene::bindings::passes_alpha_test_at;
import package::scene::shading_ray::{ShadingPayload, shading_closest_hit, shading_miss};
import package::realtime::launch::launch_ids;
import package::realtime::gbuffer_utils::gpixel_resolve;
import package::realtime::initial_path::generate_initial_path;
import package::realtime::bindings::{constants, depth_buffer, gbuffer, view, view_output};
import package::realtime::world_cache_query::{query_world_cache, WORLD_CACHE_CELL_LIFETIME};
@if(PACK_LIVE_STATE)
import bevy_pbr::render::rgb9e5::rgb9e5_to_vec3_;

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

// compute_lighting variant: 8x4 (one warp) workgroups, measured fastest for the compute version
@if(COMPUTE_ENTRY)
@compute @workgroup_size(8, 4, 1)
fn initial_and_shade(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(global_invocation_id) global_id: vec3<u32>) {
    initial_and_shade_impl(global_id, workgroup_id);
}

@if(!COMPUTE_ENTRY)
@ray_generation
fn initial_and_shade(@builtin(ray_invocation_id) ray_id: vec3<u32>) {
    let ids = launch_ids(ray_id);
    initial_and_shade_impl(ids.global_id, ids.workgroup_id);
}

fn initial_and_shade_impl(global_id: vec3<u32>, workgroup_id: vec3<u32>) {
    if any(global_id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }

    let pixel_index = global_id.x + global_id.y * u32(view.main_pass_viewport.z);
    var rng = pixel_index + constants.frame_rng;

    let depth = textureLoad(depth_buffer, global_id.xy, 0);
    if depth == 0.0 { return; }

    let surface = gpixel_resolve(textureLoad(gbuffer, global_id.xy, 0), depth, global_id.xy, view.main_pass_viewport.zw, view.world_from_clip, view.world_position);

    let path = generate_initial_path(surface.world_position, surface.world_normal, surface.material, workgroup_id.xy, global_id.xy, &rng);

    var pixel_color = path.radiance;
    // PACK_LIVE_STATE: reread x1's emissive (rgb9e5 in the G-buffer, so exact) instead of keeping it
    // live across every trace
    @if(PACK_LIVE_STATE) {
        pixel_color += rgb9e5_to_vec3_(textureLoad(gbuffer, global_id.xy, 0).g);
    } @else {
        pixel_color += surface.material.emissive;
    }
    pixel_color *= view.exposure;
    textureStore(view_output, global_id.xy, vec4(pixel_color, 1.0));

    @if(VISUALIZE_WORLD_CACHE)
    textureStore(view_output, global_id.xy, vec4(query_world_cache(surface.world_position, surface.world_normal, view.world_position, WORLD_CACHE_CELL_LIFETIME, &rng) * view.exposure, 1.0));
}
