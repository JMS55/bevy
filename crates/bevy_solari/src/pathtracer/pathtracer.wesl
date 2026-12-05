import package::scene::bindings::passes_alpha_test_at;
import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_pbr::render::utils::{rand_f, rand_vec2f};
import bevy_render::view::View;
import package::scene::brdf::{evaluate_brdf, evaluate_and_sample_brdf, brdf_pdf, F_AB};
import package::scene::sampling::{sample_random_light, random_emissive_light_pdf, power_heuristic, sample_environment_map_light};
import package::scene::bindings::{RAY_T_MIN, RAY_T_MAX, MIRROR_ROUGHNESS_THRESHOLD};
import package::scene::shading_ray::{ShadingPayload, shading_closest_hit, shading_miss, trace_shading_ray};
import package::scene::ray_cone::{ray_cone_from_camera, ray_cone_propagate, ray_cone_scatter};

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

@group(1) @binding(0) var accumulation_texture: texture_storage_2d<rgba32float, read_write>;
@group(1) @binding(1) var view_output: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var<uniform> view: View;

@ray_generation
fn pathtrace(@builtin(ray_invocation_id) global_id: vec3<u32>) {
    if any(global_id.xy >= vec2u(view.viewport.zw)) {
        return;
    }

    let old_color = textureLoad(accumulation_texture, global_id.xy);

    // Setup RNG
    let pixel_index = global_id.x + global_id.y * u32(view.viewport.z);
    let frame_index = u32(old_color.a) * 5782582u;
    var rng = pixel_index + frame_index;

    // Shoot the first ray from the camera
    let pixel_center = vec2<f32>(global_id.xy) + 0.5;
    let jitter = rand_vec2f(&rng) - 0.5;
    let pixel_uv = (pixel_center + jitter) / view.viewport.zw;
    let pixel_ndc = (pixel_uv * 2.0) - 1.0;
    let primary_ray_target = view.world_from_clip * vec4(pixel_ndc.x, -pixel_ndc.y, 1.0, 1.0);
    var ray_origin = view.world_position;
    var ray_direction = normalize((primary_ray_target.xyz / primary_ray_target.w) - ray_origin);
    var ray_t_min = 0.0;
    var ray_cone = ray_cone_from_camera(view.clip_from_view, view.viewport.w, view.mip_bias);

    // Path trace
    var radiance = vec3(0.0);
    var throughput = vec3(1.0);
    var p_bounce = 0.0;
    loop {
        let shading_ray = trace_shading_ray(ray_origin, ray_direction, ray_t_min, RAY_T_MAX, RAY_FLAG_NONE, ray_cone, select(0u, 1u, p_bounce == 0.0), select(1u, 0u, p_bounce == 0.0));
        let ray = shading_ray.ray;
        if ray.kind != RAY_QUERY_INTERSECTION_NONE {
            let wo = -ray_direction;
            ray_cone = ray_cone_propagate(ray_cone, ray.t);
            let ray_hit = shading_ray.hit;
            let NdotV = max(dot(ray_hit.world_normal, wo), 0.0001);
            let F_ab = F_AB(ray_hit.material.perceptual_roughness, NdotV);

            // Emissive contribution
            var mis_weight = 1.0;
            if p_bounce != 0.0 { // Not first bounce
                let p_light = random_emissive_light_pdf(ray_hit, ray.t, NdotV);
                mis_weight = power_heuristic(p_bounce, p_light);
            }
            if dot(ray_hit.world_normal, wo) > 0.0 {
                radiance += mis_weight * throughput * ray_hit.material.emissive;
            }

            // Sample direct lighting, but only if the surface is not mirror-like
            let is_perfectly_specular = ray_hit.material.roughness <= MIRROR_ROUGHNESS_THRESHOLD && ray_hit.material.metallic > 0.9999;
            if !is_perfectly_specular {
                let direct_lighting = sample_random_light(ray_hit.world_position, ray_hit.world_normal, &rng);

                mis_weight = 1.0;
                if direct_lighting.brdf_rays_can_hit {
                    let pdf_of_bounce = brdf_pdf(wo, direct_lighting.wi, ray_hit.world_normal, ray_hit.material, F_ab);
                    mis_weight = power_heuristic(1.0 / direct_lighting.inverse_solid_angle_pdf, pdf_of_bounce);
                }

                let direct_lighting_brdf = evaluate_brdf(wo, direct_lighting.wi, ray_hit.world_normal, ray_hit.material, F_ab);
                radiance += mis_weight * throughput * direct_lighting.radiance * direct_lighting.inverse_pdf * direct_lighting_brdf;
            }

            // Sample new ray direction from the material BRDF for next bounce and apply BRDF
            let next_bounce = evaluate_and_sample_brdf(wo, ray_hit.world_normal, ray_hit.material, F_ab, &rng);
            if next_bounce.pdf == 0.0 { break; }
            ray_cone = ray_cone_scatter(ray_cone, ray_direction, ray_hit.geometric_world_normal, ray_hit.curvature, ray_hit.material.roughness, next_bounce.diffuse_selected, p_bounce == 0.0);
            ray_direction = next_bounce.wi;
            ray_origin = ray_hit.world_position + (ray_hit.geometric_world_normal * RAY_T_MIN);
            ray_t_min = RAY_T_MIN;
            p_bounce = next_bounce.pdf;
            throughput *= next_bounce.throughput;

            // Russian roulette for early termination
            let rr = saturate(luminance(throughput));
            if rand_f(&rng) >= rr { break; }
            throughput /= rr;
        } else {
            radiance += throughput * shading_ray.miss_radiance;
            break;
        }
    }

    // Camera exposure
    radiance *= view.exposure;

    // Accumulation over time via running average
    let new_color = mix(old_color.rgb, radiance, 1.0 / (old_color.a + 1.0));
    textureStore(accumulation_texture, global_id.xy, vec4(new_color, old_color.a + 1.0));
    textureStore(view_output, global_id.xy, vec4(new_color, 1.0));
}
