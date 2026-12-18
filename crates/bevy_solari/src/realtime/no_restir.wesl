import package::realtime::gbuffer_utils::{gpixel_resolve, ResolvedGPixel};
import package::realtime::initial_path::{generate_initial_path, primary_direct, aperture_weight};
import package::realtime::bindings::{constants, depth_buffer, gbuffer, view, view_output};
import package::realtime::world_cache_query::{query_world_cache, WORLD_CACHE_CELL_LIFETIME};

import constants::WORLD_CACHE_SIZE;
@if(DLSS_RR_GUIDE_BUFFERS)
import package::realtime::bindings::{load_motion_vector, previous_view, specular_motion_vectors, world_cache};
@if(DLSS_RR_GUIDE_BUFFERS)
import package::realtime::resolve_dlss_rr_textures::reflection_motion;

enable wgpu_ray_query;

// Experimental A/B switch. Set to true to reduce feedback on fast surfaces.
// This changes only the value stored for the next frame.
const SHORTEN_HISTORY_IN_MOTION = false;

// Prototype storage for one record per internal pixel. The cache writes
// position and normal only. Frame stride 5782582 flips bit one on each
// consecutive frame. Never read the word that this dispatch writes.
@if(DLSS_RR_GUIDE_BUFFERS)
fn store_sample(index: u32, bits: u32) {
    if (constants.frame_rng & 2u) == 0u {
        world_cache.geometry_data[index].padding_a = bits;
    } else {
        world_cache.geometry_data[index].padding_b = bits;
    }
}

// RGB555 with a shared exponent, 4-bit reflected distance fraction,
// 8-bit logarithmic reverse depth. Zero marks an unusable pixel.
@if(DLSS_RR_GUIDE_BUFFERS)
fn pack_sample(value: vec3<f32>, fraction: f32, depth: f32) -> u32 {
    let peak = max(max(value.x, value.y), max(value.z, 0.00001));
    let exponent = clamp(ceil(log2(peak)), -15.0, 16.0);
    let rgb = vec3u(round(saturate(value * exp2(-exponent)) * 31.0));
    let color = rgb.x | (rgb.y << 5u) | (rgb.z << 10u) | (u32(exponent + 15.0) << 15u);
    let z = u32(clamp(round(log2(depth) * 12.0 + 255.0), 1.0, 255.0));
    return color | (u32(round(saturate(fraction) * 15.0)) << 20u) | (z << 24u);
}

@if(DLSS_RR_GUIDE_BUFFERS)
fn projected_aperture(pixel: vec2<u32>, surface: ResolvedGPixel, depth: f32, fresh: vec3<f32>) -> vec4<f32> {
    let size = view.main_pass_viewport.zw;
    let fraction = select(0.55, reflection_motion.z, reflection_motion.z > 0.0);
    if constants.reset != 0u {
        return vec4(fresh, fraction);
    }

    // Specular motion excludes camera jitter. Restore it for the history lookup.
    let world = vec4(surface.world_position, 1.0);
    let c = view.clip_from_world * world;
    let p = previous_view.clip_from_world * world;
    let cu = view.unjittered_clip_from_world * world;
    let pu = previous_view.unjittered_clip_from_world * world;
    let to_uv = vec2(0.5, -0.5);
    let jitter = ((p.xy - pu.xy) / max(p.w, 0.0001) - (c.xy - cu.xy) / max(c.w, 0.0001)) * to_uv;
    let ray = vec4(surface.world_position - view.world_position, 0.0);
    let now = view.unjittered_clip_from_world * ray;
    let prev = previous_view.unjittered_clip_from_world * ray;
    let sky = (now.xy / max(now.w, 0.0001) - prev.xy / max(prev.w, 0.0001)) * to_uv;
    let primary = load_motion_vector(pixel);
    let estimate = mix(primary, sky, fraction);
    let velocity = select(estimate, reflection_motion.xy, reflection_motion.z > 0.0);
    let center = vec2f(pixel) + (jitter - velocity) * size;

    // Project a GGX-like kernel into the plane of the virtual reflection.
    // Its narrow axis contracts at grazing angles.
    let normal = surface.world_normal;
    let cosine = max(0.05, dot(normal, -normalize(ray.xyz)));
    let projected = view.view_from_world * vec4(normal, 0.0);
    let major = normalize(vec2(projected.x, -projected.y) + vec2(1e-7));
    let minor = vec2(major.y, -major.x);
    let radius = surface.material.roughness * abs(view.clip_from_view[1][1]) * size.y * 0.65;
    let stride = vec2(clamp(radius * cosine * 0.3, 1.0, 2.0), clamp(radius * 0.28, 1.0, 3.0));
    let taps = array(
        vec2(-2.0, -2.0), vec2(0.0, -2.0), vec2(2.0, -2.0),
        vec2(-1.0, -1.0), vec2(1.0, -1.0),
        vec2(-2.0, 0.0), vec2(0.0), vec2(2.0, 0.0),
        vec2(-1.0, 1.0), vec2(1.0, 1.0),
        vec2(-2.0, 2.0), vec2(0.0, 2.0), vec2(2.0, 2.0),
    );
    var sum = vec4(0.0);
    var weight_sum = 0.0;
    var prediction = fresh;
    for (var i = 0u; i < 13u; i++) {
        let loc = vec2i(round(center)) + vec2i(round(taps[i] * stride));
        if any(loc < vec2i(0)) || any(loc >= vec2i(size)) { continue; }
        let address = u32(loc.x) + u32(loc.y) * u32(size.x);
        var bits = 0u;
        if (constants.frame_rng & 2u) == 0u {
            bits = world_cache.geometry_data[address].padding_b;
        } else {
            bits = world_cache.geometry_data[address].padding_a;
        }
        let z = exp2((f32(bits >> 24u) - 255.0) / 12.0);
        if bits == 0u || abs(z - depth) > 0.15 * depth { continue; }
        let ratio = f32((bits >> 20u) & 15u) / 15.0;
        let scale = exp2(f32((bits >> 15u) & 31u) - 15.0) / 31.0;
        let color = vec3f(vec3u(bits, bits >> 5u, bits >> 10u) & vec3u(31u)) * scale;
        if i == 6u { prediction = color; }

        let delta = vec2f(loc) - center;
        let width = radius * max(0.15, sqrt(fraction * ratio)) * vec2(1.3, cosine * 1.5);
        let q = vec2(dot(delta, major), dot(delta, minor)) / max(vec2(0.55), width);
        let r = 1.0 + dot(q, q);
        let weight = 1.0 / (r * r);
        sum += vec4(color, ratio) * weight;
        weight_sum += weight;
    }

    if weight_sum <= 0.01 {
        return vec4(fresh, fraction);
    }

    // A signed prediction error lets new lighting affect the result immediately.
    // Feed back some unfiltered radiance to limit repeated spatial diffusion.
    let average = sum / weight_sum;
    let value = max(vec3(0.0), average.rgb + 0.38 * (fresh - prediction));

    let guide = mix(primary, sky, mix(fraction, average.w, 0.8));
    textureStore(specular_motion_vectors, pixel, vec4(mix(velocity, guide, 0.7), vec2(0.0)));
    return vec4(value, mix(fraction, average.w, 0.55));
}

@compute @workgroup_size(8, 8, 1)
fn initial_and_shade(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(global_invocation_id) global_id: vec3<u32>) {
    if any(global_id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }

    let pixel_index = global_id.x + global_id.y * u32(view.main_pass_viewport.z);
    var rng = pixel_index + constants.frame_rng;

    let depth = textureLoad(depth_buffer, global_id.xy, 0);
    var surface: ResolvedGPixel;
    var pixel_color = vec3(0.0);
    if depth != 0.0 {
        surface = gpixel_resolve(textureLoad(gbuffer, global_id.xy, 0), depth, global_id.xy, view.main_pass_viewport.zw, view.world_from_clip, view.world_position);
        let path = generate_initial_path(surface.world_position, surface.world_normal, surface.material, workgroup_id.xy, global_id.xy, &rng);
        pixel_color = path.radiance;
    }

    // Commit once per internal pixel, including a zero for the background or
    // any other surface that a later reflection must not reuse.
    @if(DLSS_RR_GUIDE_BUFFERS) {
        let size = vec2u(view.main_pass_viewport.zw);
        if size.x * size.y <= WORLD_CACHE_SIZE {
            var record = 0u;
            if aperture_weight > 0.0 {
                let fresh = max(vec3(0.0), pixel_color - primary_direct);
                let result = projected_aperture(global_id.xy, surface, depth, fresh);
                var feedback = 0.65;
                if SHORTEN_HISTORY_IN_MOTION {
                    let motion_pixels = length(load_motion_vector(global_id.xy) * view.main_pass_viewport.zw);
                    feedback -= 0.35 * smoothstep(3.0, 14.0, motion_pixels);
                }
                record = pack_sample(mix(fresh, result.rgb, feedback), result.w, depth);
                pixel_color = primary_direct + mix(fresh, result.rgb, aperture_weight);
            }
            store_sample(pixel_index, record);
        }
    }

    if depth == 0.0 { return; }
    pixel_color += surface.material.emissive;
    pixel_color *= view.exposure;
    textureStore(view_output, global_id.xy, vec4(pixel_color, 1.0));

    @if(VISUALIZE_WORLD_CACHE)
    textureStore(view_output, global_id.xy, vec4(query_world_cache(surface.world_position, surface.world_normal, view.world_position, WORLD_CACHE_CELL_LIFETIME, &rng) * view.exposure, 1.0));
}
