import bevy_core_pipeline::tonemapping::tonemapping_luminance as luminance;
import bevy_pbr::render::utils::{rand_f, rand_range_u};
import bevy_render::maths::PI;
import bevy_render::utils::octahedral_encode;
import package::scene::brdf::{brdf_eval_context, brdf_pdf, BrdfEvalContext, evaluate_and_sample_brdf, evaluate_brdf, evaluate_brdf_with_context, EvaluateAndSampleBrdfResult, F_AB};
import package::realtime::light_candidates::{candidate_light_sample, generate_directional_light_candidate, generate_local_light_candidate, light_candidate_split, local_light_candidate, LightCandidate, NO_LIGHT_TILE_SLOT};
import package::realtime::bindings::{empty_reservoir, Reservoir, constants, view};
import package::scene::sampling::{calculate_resolved_light_contribution, isinf, local_light_count, LightSample, NULL_LIGHT_ID, ResolvedLightSample, power_heuristic, trace_visibility, sample_environment_map_light};
import package::scene::bindings::{MIRROR_ROUGHNESS_THRESHOLD, RAY_T_MAX, RAY_T_MIN, ResolvedMaterial, ResolvedRayHitFull};
import package::scene::shading_ray::trace_shading_ray;
import package::realtime::world_cache_query::{get_cell_size, query_world_cache, WORLD_CACHE_CELL_LIFETIME};
@if(TERMINATE_STATS) import package::realtime::world_cache_query::cache_terminates_at_hit;
@if(TERMINATE_STATS) import package::realtime::bindings::world_cache;
import package::scene::ray_cone::{RayCone, ray_cone_apply_curvature, ray_cone_apply_roughness, ray_cone_from_camera, ray_cone_propagate};

@if(DLSS_RR_GUIDE_BUFFERS)
import package::realtime::resolve_dlss_rr_textures::{is_delta_mirror, primary_surface_glossy, psr_bounce_reflectance, psr_chain_mirror, psr_environment_miss, psr_init, replace_primary_surface, PsrState};
@if(PACK_LIVE_STATE)
import package::realtime::bindings::{depth_buffer, gbuffer};
@if(PACK_LIVE_STATE)
import package::realtime::gbuffer_utils::{gpixel_resolve, ResolvedGPixel};
@if(PACK_LIVE_STATE)
import bevy_pbr::render::rgb9e5::{rgb9e5_to_vec3_, vec3_to_rgb9e5_};

enable wgpu_ray_query;

const RECONNECTION_FOOTPRINT_KAPPA = 0.02;
const RECONNECTION_ROUGHNESS_MIN = 0.6;
const RECONNECTION_RELAX_DISTANCE = 1.0;

const CACHE_TERMINATION_MIN_SOLID_ANGLE = PI;

/// What tracing one path produced.
///
/// `radiance` is shaded straight into the pixel. With ReSTIR the reservoir additionally carries the
/// candidate chosen for reuse, and `radiance` holds the radiance that can not be reused.
/// Without ReSTIR there is no reservoir and `radiance` is the entire estimate.
struct InitialSamplingResult {
    @if(RESTIR) reservoir: Reservoir,
    radiance: vec3<f32>,
}

/// Path vertices use the following convention: x0 = camera, x1 = primary ray hit (the G-buffer
/// surface), x2 = first BRDF-sampled hit (the reconnection vertex).
struct PathState {
    ray_origin: vec3<f32>,
    normal: vec3<f32>,
    wo: vec3<f32>,
    material: ResolvedMaterial,
    /// Ray cone at the current vertex, used to filter textures.
    ray_cone: RayCone,
    /// Throughput past x1. With ReSTIR the brdf*cos at x1 is factored out of it, see x1_brdf.
    throughput_past_first_hit: vec3<f32>,
    /// Reconnection vertex x2, the first BRDF-sampled hit shared by every length >= 2 candidate
    @if(RESTIR) x2_position: vec3<f32>,
    @if(RESTIR) x2_normal: vec3<f32>,
    /// If false, candidates built on x2 are shaded directly into radiance instead of
    /// published to the reservoir
    @if(RESTIR) x2_reusable: bool,
    /// brdf*cos at x1 for the direction toward x2, applied at shade time
    @if(RESTIR) x1_brdf: vec3<f32>,
    /// Radiance shaded directly at this pixel
    radiance: vec3<f32>,
    @if(RESTIR) reservoir: Reservoir,
    @if(RESTIR) weight_sum: f32,
    @if(RESTIR) selected_target_function: f32,
}

fn new_path_state(world_position: vec3<f32>, world_normal: vec3<f32>, wo: vec3<f32>, material: ResolvedMaterial, ray_cone: RayCone) -> PathState {
    var path: PathState;
    path.ray_origin = world_position + (world_normal * RAY_T_MIN);
    path.normal = world_normal;
    path.wo = wo;
    path.material = material;
    path.ray_cone = ray_cone;
    path.throughput_past_first_hit = vec3(1.0);
    path.radiance = vec3(0.0);
    @if(RESTIR) {
        path.x1_brdf = vec3(0.0);
        path.x2_position = vec3(0.0);
        path.x2_normal = vec3(0.0);
        path.x2_reusable = false;
        path.reservoir = empty_reservoir();
        path.reservoir.confidence_weight = 1.0;
        path.weight_sum = 0.0;
        path.selected_target_function = 0.0;
    }
    return path;
}

fn generate_initial_path(world_position: vec3<f32>, world_normal: vec3<f32>, material: ResolvedMaterial, workgroup_id: vec2<u32>, pixel_id: vec2<u32>, rng: ptr<function, u32>) -> InitialSamplingResult {
    let wo = normalize(view.world_position - world_position);
    let primary_NdotV = max(dot(world_normal, wo), 0.0001);
    let primary_F_ab = F_AB(material.perceptual_roughness, primary_NdotV);

    // The G-buffer holds no curvature, so the cone leaves x1 as if it were flat
    let camera_ray_cone = ray_cone_from_camera(view.clip_from_view, view.main_pass_viewport.w, view.mip_bias);
    let primary_ray_cone = ray_cone_propagate(camera_ray_cone, distance(view.world_position, world_position));

    var path = new_path_state(world_position, world_normal, wo, material, primary_ray_cone);

    @if(DLSS_RR_GUIDE_BUFFERS)
    var psr = psr_init(world_normal, material);
    // PACK_LIVE_STATE: the only x1 fact the loop needs after a trace, everything else is reloaded
    @if(PACK_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS)
    var primary_glossy = primary_surface_glossy(material);

    for (var bounce = 0u; bounce < constants.max_bounces; bounce++) {
        let NdotV = max(dot(path.normal, path.wo), 0.0001);
        let F_ab = F_AB(path.material.perceptual_roughness, NdotV);

        // Sample lights via NEE
        var di_samples = select(constants.secondary_local_light_samples, constants.primary_local_light_samples, bounce == 0u);
        generate_nee_candidate(&path, F_ab, di_samples, workgroup_id, bounce, rng);

        // Sample the BRDF and trace the next ray
        var next_bounce = evaluate_and_sample_brdf(path.wo, path.normal, path.material, F_ab, rng);
        if next_bounce.pdf == 0.0 { break; }
        var ray_cone = ray_cone_apply_roughness(path.ray_cone, path.material.roughness, next_bounce.diffuse_selected, bounce == 0u);
        // Bit 2: terminate_into_cache will likely end the path at this hit (wide lobe or last bounce).
        // Bit 3: only if its hit checks pass (wide lobe, not the last bounce).
        let last_bounce = bounce == constants.max_bounces - 1u;
        let wide_lobe = 1.0 / next_bounce.pdf >= CACHE_TERMINATION_MIN_SOLID_ANGLE;
        let likely_terminates = wide_lobe || last_bounce;
        let path_bits = select(0u, 1u, bounce == 0u) | select(0u, 2u, next_bounce.diffuse_selected) | select(0u, 4u, likely_terminates) | select(0u, 8u, wide_lobe && !last_bounce);

        // LEAN_LIVE_STATE: everything below that needs only pre-hit data is computed before the trace,
        // so path.normal, path.wo, path.material and F_ab are dead across it (SER spills every value
        // live across reorderThread).
        @if(LEAN_LIVE_STATE)
        var p_nee = nee_probability(path.material);
        @if(LEAN_LIVE_STATE && RESTIR)
        if bounce == 0u {
            // At bounce 0 the path vertex is x1, so path.* and F_ab equal the x1 values
            path.x1_brdf = evaluate_brdf(path.wo, next_bounce.wi, path.normal, path.material, F_ab);
        }
        @if(LEAN_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS)
        var psr_reflectance = vec3(0.0);
        @if(LEAN_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS)
        if !psr.finished && !next_bounce.diffuse_selected {
            psr_reflectance = psr_bounce_reflectance(path.wo, next_bounce.wi, path.normal, path.material, F_ab, isinf(next_bounce.pdf));
        }

        // PACK_LIVE_STATE: pack what crosses the trace and unpack right after, so only the packed copy
        // is live across it
        // PACK_LIVE_STATE: fold this bounce's throughputs in before the trace (without ReSTIR nothing
        // after it needs them apart), so they don't cross it
        @if(PACK_LIVE_STATE && !RESTIR)
        path.throughput_past_first_hit *= next_bounce.throughput;
        @if(PACK_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS)
        if !psr.finished && !next_bounce.diffuse_selected {
            psr.throughput *= psr_reflectance;
        }

        // PACK_NO_QUANT (measurement): pack's reload and folding without the quantized copies
        @if(PACK_LIVE_STATE && !PACK_NO_QUANT)
        var packed_path = pack_path_state(path);
        @if(PACK_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS && !PACK_NO_QUANT)
        let packed_psr = pack_psr_state(psr);
        // PACK_MORE: the loop's scalars too. The BRDF pdf rides in the throughput's spare f16 and the PSR
        // reflection length in the PSR throughput's; the ray cone, NEE scale, bounce and every flag in
        // two more words.
        @if(PACK_MORE) {
            packed_path.throughput.y = pack2x16float(vec2(path.throughput_past_first_hit.z, min(next_bounce.pdf, 65504.0)));
        }
        @if(PACK_MORE)
        var loop_flags = select(0u, 1u, next_bounce.diffuse_selected);
        @if(PACK_MORE && DLSS_RR_GUIDE_BUFFERS) {
            loop_flags |= psr_flags(psr, primary_glossy);
        }
        @if(PACK_MORE)
        let packed_loop = pack_loop_state(ray_cone, p_nee * f32(di_samples), bounce, loop_flags);

        let shading_ray = trace_shading_ray(path.ray_origin, next_bounce.wi, RAY_T_MIN, RAY_T_MAX, RAY_FLAG_NONE, ray_cone, path_bits, bounce);
        let ray = shading_ray.ray;

        @if(PACK_LIVE_STATE && !PACK_NO_QUANT)
        unpack_path_state(&path, packed_path);
        @if(PACK_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS && !PACK_NO_QUANT)
        unpack_psr_state(&psr, packed_psr);
        @if(PACK_MORE) {
            let loop_state = unpack_loop_state(packed_loop);
            ray_cone = loop_state.ray_cone;
            // The emissive MIS weight only needs p_nee * di_samples
            p_nee = loop_state.nee_scale;
            di_samples = 1u;
            bounce = loop_state.bounce;
            next_bounce.diffuse_selected = (loop_state.flags & 1u) != 0u;
            next_bounce.pdf = unpack2x16float(packed_path.throughput.y).y;
            @if(DLSS_RR_GUIDE_BUFFERS) {
                psr.finished = (loop_state.flags & 2u) != 0u;
                psr.replace_fully = (loop_state.flags & 4u) != 0u;
                psr.mirror_parity_odd = (loop_state.flags & 8u) != 0u;
                primary_glossy = (loop_state.flags & 16u) != 0u;
            }
        }
        @if(PACK_LIVE_STATE) {
            next_bounce.wi = shading_ray.direction;
        }
        @if(PACK_LIVE_STATE && !RESTIR) {
            next_bounce.throughput = vec3(1.0);
        }
        @if(PACK_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS) {
            psr_reflectance = vec3(1.0);
        }

        if ray.kind == RAY_QUERY_INTERSECTION_NONE {
            @if(DLSS_RR_GUIDE_BUFFERS)
            if !psr.finished && !next_bounce.diffuse_selected {
                @if(PACK_LIVE_STATE) {
                    psr_environment_miss(pixel_id, normalize(view.world_position - reload_x1(pixel_id).world_position));
                } @else {
                    psr_environment_miss(pixel_id, wo);
                }
            }

            let environment_map_light_radiance = shading_ray.miss_radiance;
            @if(RESTIR) {
                generate_environment_map_light_candidate(&path, next_bounce, environment_map_light_radiance, primary_F_ab, material.perceptual_roughness, world_position + (world_normal * RAY_T_MIN), bounce, rng);
            } @else {
                path.radiance += path.throughput_past_first_hit * next_bounce.throughput * environment_map_light_radiance;
            }

            break;
        }

        let ray_cone_at_hit = ray_cone_propagate(ray_cone, ray.t);
        let ray_hit = shading_ray.hit;
        let p_brdf = next_bounce.pdf;

        @if(DLSS_RR_GUIDE_BUFFERS)
        if !psr.finished {
            if next_bounce.diffuse_selected {
                // Took the non-specular lobe, so not a mirror reflection. Keep the guide-buffer defaults.
                psr.finished = true;
            } else {
                @if(LEAN_LIVE_STATE) {
                    psr.throughput *= psr_reflectance;
                } @else {
                    psr.throughput *= psr_bounce_reflectance(path.wo, next_bounce.wi, path.normal, path.material, F_ab, isinf(p_brdf));
                }
                psr.reflection_length += ray.t;

                @if(PACK_LIVE_STATE)
                let x1_glossy = primary_glossy;
                @if(!PACK_LIVE_STATE)
                let x1_glossy = primary_surface_glossy(material);
                if !x1_glossy && is_delta_mirror(ray_hit.material) {
                    // Still in the mirror chain, fold this mirror's reflection into the chain.
                    psr = psr_chain_mirror(psr, ray_hit.world_normal);
                } else {
                    psr.finished = true;
                    @if(PACK_LIVE_STATE) {
                        // Reload x1 from the G-buffer (same inputs, same values) instead of keeping it live
                        let x1 = reload_x1(pixel_id);
                        let x1_wo = normalize(view.world_position - x1.world_position);
                        let x1_F_ab = F_AB(x1.material.perceptual_roughness, max(dot(x1.world_normal, x1_wo), 0.0001));
                        replace_primary_surface(pixel_id, psr, ray_hit, x1.material, x1.world_position, x1.world_normal, x1_wo, x1_F_ab);
                    } @else {
                        replace_primary_surface(pixel_id, psr, ray_hit, material, world_position, world_normal, wo, primary_F_ab);
                    }
                }
            }
        }

        // Capture x2, the first BRDF-sampled hit
        if bounce == 0u {
            @if(RESTIR) {
                path.x2_position = ray_hit.world_position;
                path.x2_normal = ray_hit.world_normal;

                @if(!LEAN_LIVE_STATE)
                path.x1_brdf = evaluate_brdf(wo, next_bounce.wi, world_normal, material, primary_F_ab);

                path.x2_reusable = reconnection_reusable(ray.t, p_brdf, next_bounce.wi, next_bounce.diffuse_selected, ray_hit, world_position, material.perceptual_roughness, primary_NdotV);

                // The primary brdf*cos is applied at shade time, so divide it out of next_bounce.throughput
                // to leave 1/pdf (or 1/specular_weight for mirrors, avoiding the 1/INF = 0 that would kill
                // mirror GI).
                path.throughput_past_first_hit *= next_bounce.throughput / max(path.x1_brdf, vec3(0.0001));
            } @else {
                // Nothing is reused, so there is no shade-time reconnection to factor the primary
                // brdf*cos out for.
                path.throughput_past_first_hit *= next_bounce.throughput;
            }
        } else {
            // Later bounces keep the full brdf*cos/pdf for L_at_reconnection.
            path.throughput_past_first_hit *= next_bounce.throughput;
        }

        // Resample emissive hits
        if any(ray_hit.material.emissive > vec3(0.0)) && dot(ray_hit.world_normal, -next_bounce.wi) > 0.0 {
            @if(!LEAN_LIVE_STATE)
            let p_nee = nee_probability(path.material);
            generate_emissive_candidate(&path, ray_hit, next_bounce.wi, p_brdf, p_nee, ray.t, di_samples, bounce, rng);
        }

        // Try terminating into the world cache
        let terminated = terminate_into_cache(&path, ray, ray_hit, p_brdf, bounce, rng);
        @if(TERMINATE_STATS)
        record_terminate_stats(path_bits, ray.front_face, ray_hit.double_sided, ray.t, ray_hit.world_position, terminated || bounce == constants.max_bounces - 1u);
        if terminated {
            break;
        }

        // Advance to the next vertex
        path.ray_origin = ray_hit.world_position + (ray_hit.geometric_world_normal * RAY_T_MIN);
        path.normal = ray_hit.world_normal;
        path.wo = -next_bounce.wi;
        path.material = ray_hit.material;
        path.ray_cone = ray_cone_apply_curvature(ray_cone_at_hit, next_bounce.wi, ray_hit.geometric_world_normal, ray_hit.curvature);

        // Russian roulette for early termination
        if bounce > 0u {
            // With ReSTIR, throughput_past_first_hit has the primary brdf*cos divided out (so it can be
            // re-applied at shade time), which inflates it. Multiply x1_brdf back in to get the true
            // energy-bounded path throughput, which is the correct quantity for the RR survival
            // probability. Without ReSTIR it already is that quantity.
            var full_throughput = path.throughput_past_first_hit;
            @if(RESTIR)
            full_throughput *= max(path.x1_brdf, vec3(0.0001));
            let rr = saturate(luminance(full_throughput));
            if rand_f(rng) >= rr { break; }
            path.throughput_past_first_hit /= rr;
        }
    }

    var result: InitialSamplingResult;
    result.radiance = path.radiance;
    @if(RESTIR) {
        if path.selected_target_function > 0.0 {
            path.reservoir.unbiased_contribution_weight = path.weight_sum / path.selected_target_function;
        }
        result.reservoir = path.reservoir;
    }
    return result;
}

/// Probability of running NEE for lights that BRDF rays can also hit, proportional to how diffuse the
/// vertex is. On smooth metals BRDF samples find those lights well, so mostly skip NEE there to
/// increase performance. Perfect mirrors skip NEE entirely, since NEE can't sample their delta lobe.
/// Pure dielectrics always run NEE.
fn nee_probability(material: ResolvedMaterial) -> f32 {
    if material.roughness <= MIRROR_ROUGHNESS_THRESHOLD && material.metallic > 0.9999 { return 0.0; }
    return mix(1.0, material.perceptual_roughness, material.metallic);
}

fn generate_nee_candidate(
    path: ptr<function, PathState>,
    F_ab: vec2<f32>,
    di_samples: u32,
    workgroup_id: vec2<u32>,
    bounce: u32,
    rng: ptr<function, u32>,
) {
    let p_nee = nee_probability((*path).material);
    if p_nee == 0.0 { return; }

    var di = sample_light_ris((*path).ray_origin, (*path).normal, (*path).wo, (*path).material, F_ab, di_samples, workgroup_id, bounce, rng);
    let di_target_function = luminance(di.brdf_radiance);
    if di_target_function <= 0.0 { return; }

    // Only skip lights that can also be sampled by BRDF rays. NEE is the only way to find analytic lights like
    // the sun, so skipping them would add a ton of variance.
    let p_keep = select(1.0, p_nee, di.brdf_rays_can_hit);
    if rand_f(rng) >= p_keep { return; }

    // Trace visibility
    di.unbiased_contribution_weight *= trace_visibility((*path).ray_origin, di.world_position, RAY_FLAG_NONE);
    if di.unbiased_contribution_weight <= 0.0 { return; }

    // MIS against the BRDF strategy. RIS over N candidates makes the effective NEE pdf at the
    // winner roughly N * light_pdf(winner), which inverse_solid_angle_pdf already sums over the
    // candidates, so scale by p_nee for the stochastic gate.
    var nee_mis_weight = 1.0;
    if di.brdf_rays_can_hit && di.inverse_solid_angle_pdf > 0.0 {
        let p_nee_strategy = (1.0 / di.inverse_solid_angle_pdf) * p_nee;
        let p_brdf_at_nee = brdf_pdf((*path).wo, di.wi, (*path).normal, (*path).material, F_ab);
        nee_mis_weight = power_heuristic(p_nee_strategy, p_brdf_at_nee);
    }

    if bounce == 0u {
        @if(RESTIR) {
            // Bounce 0: Candidate is the light sample, stored by reference and re-resolved each frame
            // nee_mis_weight goes into the target function since it gets recomputed per-pixel during reuse
            let target_function = di_target_function * nee_mis_weight;
            let resampling_weight = target_function * di.unbiased_contribution_weight / p_keep;

            (*path).weight_sum += resampling_weight;
            if rand_f(rng) * (*path).weight_sum < resampling_weight {
                (*path).reservoir.light_sample = di.light_sample;
                (*path).selected_target_function = target_function;
            }
        } @else {
            (*path).radiance += di.brdf_radiance * di.unbiased_contribution_weight * nee_mis_weight / p_keep;
        }
    } else {
        // Deeper bounces: Candidate is the reconnection radiance at x2
        let L_at_reconnection = (*path).throughput_past_first_hit * di.brdf_radiance * di.unbiased_contribution_weight * nee_mis_weight / p_keep;

        @if(RESTIR) {
            resample_reconnection_candidate(path, L_at_reconnection, rng);
        } @else {
            (*path).radiance += L_at_reconnection;
        }
    }
}

struct DiSample {
    unbiased_contribution_weight: f32,
    light_sample: LightSample,
    world_position: vec4<f32>,
    wi: vec3<f32>,
    brdf_radiance: vec3<f32>,
    inverse_solid_angle_pdf: f32,
    brdf_rays_can_hit: bool,
}

/// RIS over the directional and local light candidates, see `LightCandidateSplit`.
/// The loop only keeps the winner's light tile slot (or the RNG state its directional candidate was
/// generated from), and resolves the winner again afterwards, to keep the loop's state small.
fn sample_light_ris(ray_origin: vec3<f32>, normal: vec3<f32>, wo: vec3<f32>, material: ResolvedMaterial, F_ab: vec2<f32>, di_samples: u32, workgroup_id: vec2<u32>, bounce: u32, rng: ptr<function, u32>) -> DiSample {
    let split = light_candidate_split(di_samples);
    var workgroup_rng = (workgroup_id.x * 5782582u) + workgroup_id.y + bounce;
    let light_tile_start = rand_range_u(128u, &workgroup_rng) * 1024u;

    let brdf_ctx = brdf_eval_context(wo, normal, material, F_ab);
    var weight_sum = 0.0;
    var selected_target_function = 0.0;
    var selected_light_tile_slot = NO_LIGHT_TILE_SLOT;
    var selected_directional_rng = 0u;
    for (var i = 0u; i < split.directional; i++) {
        let candidate_rng = *rng;
        let candidate = generate_directional_light_candidate(split, rng);
        let target_function = light_ris_target_function(candidate.resolved_light_sample, ray_origin, brdf_ctx);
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
        let target_function = light_ris_target_function(candidate.resolved_light_sample, ray_origin, brdf_ctx);
        let resampling_weight = target_function.x * target_function.y;
        weight_sum += resampling_weight;
        if rand_f(rng) * weight_sum < resampling_weight {
            selected_target_function = target_function.x;
            selected_light_tile_slot = candidate.light_tile_slot;
        }
    }

    if selected_target_function <= 0.0 {
        return DiSample(0.0, LightSample(NULL_LIGHT_ID, 0u), vec4(0.0), vec3(0.0), vec3(0.0), 0.0, false);
    }

    var selected: LightCandidate;
    if selected_light_tile_slot == NO_LIGHT_TILE_SLOT {
        var directional_rng = selected_directional_rng;
        selected = generate_directional_light_candidate(split, &directional_rng);
    } else {
        selected = local_light_candidate(split, selected_light_tile_slot);
    }
    let light_contribution = calculate_resolved_light_contribution(selected.resolved_light_sample, ray_origin, normal);
    let brdf_radiance = evaluate_brdf_with_context(brdf_ctx, light_contribution.wi) * light_contribution.radiance;
    let unbiased_contribution_weight = weight_sum / selected_target_function;
    let light_sample = candidate_light_sample(selected.light_sample, selected_light_tile_slot);

    return DiSample(unbiased_contribution_weight, light_sample, selected.resolved_light_sample.world_position, light_contribution.wi, brdf_radiance, light_contribution.inverse_solid_angle_pdf, light_contribution.brdf_rays_can_hit);
}

/// x: target function, y: inverse pdf of the candidate
fn light_ris_target_function(resolved_light_sample: ResolvedLightSample, ray_origin: vec3<f32>, brdf_ctx: BrdfEvalContext) -> vec2<f32> {
    let light_contribution = calculate_resolved_light_contribution(resolved_light_sample, ray_origin, brdf_ctx.world_normal);
    let brdf_radiance = evaluate_brdf_with_context(brdf_ctx, light_contribution.wi) * light_contribution.radiance;
    return vec2(luminance(brdf_radiance), light_contribution.inverse_pdf);
}

fn generate_emissive_candidate(
    path: ptr<function, PathState>,
    ray_hit: ResolvedRayHitFull,
    wi: vec3<f32>,
    p_brdf: f32,
    p_nee: f32,
    ray_t: f32,
    di_samples: u32,
    bounce: u32,
    rng: ptr<function, u32>,
) {
    let NdotV_hit = max(dot(ray_hit.world_normal, -wi), 0.0001);
    let area_pdf = 1.0 / (f32(local_light_count()) * f32(ray_hit.triangle_count) * ray_hit.triangle_area);
    let p_light = area_pdf * ray_t * ray_t / NdotV_hit;
    let emissive_mis_weight = power_heuristic(p_brdf, p_light * p_nee * f32(di_samples));

    @if(RESTIR) {
        if !(*path).x2_reusable {
            // x1 -> x2 not reuse-safe (mirror/sharp lobe or failed gate): shade directly at this pixel
            // instead of publishing, since a reuse shift would waste it or make a firefly. Mirror lobes
            // always land here (p_brdf = INF, footprint 0), where emissive_mis_weight is 1.
            (*path).radiance += (*path).x1_brdf * (*path).throughput_past_first_hit * ray_hit.material.emissive * emissive_mis_weight;
        } else if bounce == 0u {
            // Bounce 0: Candidate is the emissive hit
            let target_function = luminance((*path).x1_brdf * ray_hit.material.emissive) * emissive_mis_weight;
            let resampling_weight = luminance((*path).x1_brdf * (*path).throughput_past_first_hit * ray_hit.material.emissive) * emissive_mis_weight;

            (*path).weight_sum += resampling_weight;
            if rand_f(rng) * (*path).weight_sum < resampling_weight {
                (*path).reservoir.light_sample = LightSample(NULL_LIGHT_ID, bitcast<u32>(area_pdf));
                (*path).reservoir.sample_point_world_position = (*path).x2_position;
                (*path).reservoir.sample_point_world_normal = octahedral_encode((*path).x2_normal);
                (*path).reservoir.radiance = ray_hit.material.emissive;
                (*path).selected_target_function = target_function;
            }
        } else {
            // Deeper bounces: Candidate is the reconnection radiance at x2
            let emissive_L_at_reconnection = (*path).throughput_past_first_hit * ray_hit.material.emissive * emissive_mis_weight;
            resample_reconnection_candidate(path, emissive_L_at_reconnection, rng);
        }
    } @else {
        (*path).radiance += (*path).throughput_past_first_hit * ray_hit.material.emissive * emissive_mis_weight;
    }
}

@if(RESTIR)
fn generate_environment_map_light_candidate(
    path: ptr<function, PathState>,
    next_bounce: EvaluateAndSampleBrdfResult,
    environment_map_light_radiance: vec3<f32>,
    primary_F_ab: vec2<f32>,
    x1_perceptual_roughness: f32,
    x1_ray_origin: vec3<f32>,
    bounce: u32,
    rng: ptr<function, u32>,
) {
    if all(environment_map_light_radiance == vec3(0.0)) { return; }

    if bounce == 0u {
        // Bounce 0: Candidate is the sky direction
        // At bounce 0 the path vertex is x1, so x1_* equal the path's material and ray origin
        if !x1_lobe_reusable(next_bounce.pdf, next_bounce.diffuse_selected, x1_perceptual_roughness) {
            (*path).radiance += next_bounce.throughput * environment_map_light_radiance;
            return;
        }

        // Publish the candidate as a point RAY_T_MAX along wi.
        // Neighbors see almost the same direction, and the reconnection jacobian evaluates to ~1.
        //
        // TODO: Once the environment map light is a proper LightSource that we sample during NEE,
        // store this as a LightSample instead.
        @if(LEAN_LIVE_STATE)
        let x1_brdf = (*path).x1_brdf;
        @if(!LEAN_LIVE_STATE)
        let x1_brdf = evaluate_brdf((*path).wo, next_bounce.wi, (*path).normal, (*path).material, primary_F_ab);
        let target_function = luminance(x1_brdf * environment_map_light_radiance);
        let resampling_weight = luminance(next_bounce.throughput * environment_map_light_radiance);

        (*path).weight_sum += resampling_weight;
        if rand_f(rng) * (*path).weight_sum < resampling_weight {
            (*path).reservoir.light_sample = LightSample(NULL_LIGHT_ID, 0u);
            (*path).reservoir.sample_point_world_position = x1_ray_origin + next_bounce.wi * RAY_T_MAX;
            (*path).reservoir.sample_point_world_normal = octahedral_encode(-next_bounce.wi);
            (*path).reservoir.radiance = environment_map_light_radiance;
            (*path).selected_target_function = target_function;
        }
    } else {
        // Deeper bounces: Candidate is the reconnection radiance at x2
        let L_at_reconnection = (*path).throughput_past_first_hit * next_bounce.throughput * environment_map_light_radiance;
        resample_reconnection_candidate(path, L_at_reconnection, rng);
    }
}

/// `terminate_stats` variant: [hint * 2 + path ended at this hit] for `terminate` (0-3) and
/// `terminate_exact` (4-7). Same logic as `terminate_exact_hint` in shading_ray.wesl.
@if(TERMINATE_STATS)
fn record_terminate_stats(path_bits: u32, front_face: bool, double_sided: bool, t: f32, hit_position: vec3<f32>, ended: bool) {
    let hint = (path_bits & 4u) != 0u;
    var back_face_ends = !front_face;
    @if(TERMINATE_EXACT_DOUBLE_SIDED)
    back_face_ends = back_face_ends && !double_sided;
    var exact = back_face_ends || hint;
    if !back_face_ends && (path_bits & 8u) != 0u {
        exact = cache_terminates_at_hit(true, t, hit_position, view.world_position);
    }
    let e = select(0u, 1u, ended);
    atomicAdd(&world_cache.terminate_stats[select(0u, 2u, hint) + e], 1u);
    atomicAdd(&world_cache.terminate_stats[4u + select(0u, 2u, exact) + e], 1u);
}

fn terminate_into_cache(
    path: ptr<function, PathState>,
    ray: RayIntersection,
    ray_hit: ResolvedRayHitFull,
    p_brdf: f32,
    bounce: u32,
    rng: ptr<function, u32>,
) -> bool {
    // Terminate the path if hitting the back face of a single-sided mesh
    if !ray.front_face && !ray_hit.double_sided { return true; }

    // Only terminate into the world cache when the bounce was from a wide-enough BRDF sample
    // because the cache is less noisy than continuing the path for rough surfaces,
    // but less accurate for smooth surfaces
    let lobe_solid_angle = 1.0 / p_brdf;
    let broad_enough_to_terminate = lobe_solid_angle >= CACHE_TERMINATION_MIN_SOLID_ANGLE;
    let forced_terminate = bounce == constants.max_bounces - 1u;
    if !(broad_enough_to_terminate || forced_terminate) { return false; }

    // Only use the cache when the ray cleared the cache cell (diagonal = sqrt(3) * cell_size). Short
    // rays land in a cell that may straddle occluders and leak light through corners.
    var rng_copy = *rng;
    let world_cache_cell_size = get_cell_size(ray_hit.world_position, view.world_position, &rng_copy);
    if ray.t <= sqrt(3.0) * world_cache_cell_size { return false; }

    let cached_radiance = query_world_cache(ray_hit.world_position, ray_hit.geometric_world_normal, view.world_position, WORLD_CACHE_CELL_LIFETIME, rng);

    let cache_outgoing = (ray_hit.material.base_color / PI) * cached_radiance;
    let cache_L_at_reconnection = (*path).throughput_past_first_hit * cache_outgoing;

    @if(RESTIR) {
        resample_reconnection_candidate(path, cache_L_at_reconnection, rng);
    } @else {
        (*path).radiance += cache_L_at_reconnection;
    }

    return true;
}

/// Resample radiance arriving at x1 through the reconnection vertex x2. `L_at_reconnection` excludes the
/// brdf*cos at x1, which is re-applied at shade time from whichever pixel ends up reusing the candidate.
@if(RESTIR)
fn resample_reconnection_candidate(path: ptr<function, PathState>, L_at_reconnection: vec3<f32>, rng: ptr<function, u32>) {
    if !(*path).x2_reusable {
        // x1 -> x2 not reuse-safe: shade directly at this pixel instead of publishing.
        (*path).radiance += (*path).x1_brdf * L_at_reconnection;
        return;
    }

    let target_function = luminance((*path).x1_brdf * L_at_reconnection);
    let resampling_weight = target_function;

    (*path).weight_sum += resampling_weight;
    if rand_f(rng) * (*path).weight_sum < resampling_weight {
        (*path).reservoir.light_sample = LightSample(NULL_LIGHT_ID, 0u);
        (*path).reservoir.sample_point_world_position = (*path).x2_position;
        (*path).reservoir.sample_point_world_normal = octahedral_encode((*path).x2_normal);
        (*path).reservoir.radiance = L_at_reconnection;
        (*path).selected_target_function = target_function;
    }
}

/// ReSTIR PT Enhanced: Algorithmic Advances for Faster and More Robust ReSTIR Path Tracing
/// Section 4 (sorta)
/// https://research.nvidia.com/labs/rtr/publication/lin2026restirptenhanced/lin2026restirptenhanced.pdf
@if(RESTIR)
fn reconnection_reusable(ray_t: f32, p_brdf: f32, wi: vec3<f32>, diffuse_selected: bool, ray_hit: ResolvedRayHitFull, world_position: vec3<f32>, x1_perceptual_roughness: f32, primary_NdotV: f32) -> bool {
    // ray_footprint = t^2 / (p_brdf * cos_x2) is the area a sample represents at x2. It goes to 0 for
    // mirror lobes (p_brdf = INF) and shrinks for sharp lobes or short segments. Compared against a
    // uniform 1/(4*PI) primary footprint, so the test trades roughness against distance.
    let cos_x2 = max(dot(ray_hit.world_normal, -wi), 0.0001);
    let ray_footprint = (ray_t * ray_t) / (p_brdf * cos_x2);
    let primary_dist = length(view.world_position - world_position);
    let primary_footprint = 4.0 * PI * primary_dist * primary_dist / primary_NdotV;
    let footprint_ok = ray_footprint >= (RECONNECTION_FOOTPRINT_KAPPA / 100.0) * primary_footprint;

    let x1_lobe_ok = x1_lobe_reusable(p_brdf, diffuse_selected, x1_perceptual_roughness);

    // Guard at x2. A sharp reflector there makes the stored radiance view-dependent and wrong to
    // reuse from a neighbor's direction. The roughness floor relaxes with segment length: a distant
    // glossy x2 is seen by neighbors from nearly the same direction, so the view-dependence washes out.
    // Diffuse, rough, and emissive vertices are always reuse-safe.
    let x2_is_light = any(ray_hit.material.emissive > vec3(0.0));
    let x2_roughness = mix(1.0, ray_hit.material.perceptual_roughness, ray_hit.material.metallic);
    let x2_roughness_floor = RECONNECTION_ROUGHNESS_MIN * saturate(RECONNECTION_RELAX_DISTANCE / ray_t);
    let x2_end_ok = x2_is_light || x2_roughness >= x2_roughness_floor;

    return footprint_ok && x1_lobe_ok && x2_end_ok;
}

/// Whether the lobe sampled at x1 is wide enough for its candidates to be reused by neighbors.
@if(RESTIR)
fn x1_lobe_reusable(p_brdf: f32, diffuse_selected: bool, x1_perceptual_roughness: f32) -> bool {
    return !isinf(p_brdf) && (diffuse_selected || x1_perceptual_roughness >= RECONNECTION_ROUGHNESS_MIN);
}

/// PACK_LIVE_STATE: the primary surface, recomputed from the G-buffer exactly as the caller resolved it.
@if(PACK_LIVE_STATE)
fn reload_x1(pixel_id: vec2<u32>) -> ResolvedGPixel {
    let depth = textureLoad(depth_buffer, pixel_id, 0);
    return gpixel_resolve(textureLoad(gbuffer, pixel_id, 0), depth, pixel_id, view.main_pass_viewport.zw, view.world_from_clip, view.world_position);
}

/// PACK_LIVE_STATE: path state packed across a trace. Throughputs as f16, radiance as rgb9e5 after
/// exposure (so it stays well inside rgb9e5's range).
@if(PACK_LIVE_STATE)
struct PackedPathState {
    throughput: vec2<u32>,
    radiance: u32,
    @if(RESTIR) x1_brdf: vec2<u32>,
    @if(RESTIR) reservoir_radiance: u32,
}

@if(PACK_LIVE_STATE)
fn pack_f16x3(v: vec3<f32>) -> vec2<u32> {
    return vec2(pack2x16float(v.xy), pack2x16float(vec2(v.z, 0.0)));
}

@if(PACK_LIVE_STATE)
fn unpack_f16x3(v: vec2<u32>) -> vec3<f32> {
    return vec3(unpack2x16float(v.x), unpack2x16float(v.y).x);
}

@if(PACK_LIVE_STATE)
fn pack_path_state(path: PathState) -> PackedPathState {
    var p: PackedPathState;
    p.throughput = pack_f16x3(path.throughput_past_first_hit);
    p.radiance = vec3_to_rgb9e5_(path.radiance * view.exposure);
    @if(RESTIR) {
        p.x1_brdf = pack_f16x3(path.x1_brdf);
        p.reservoir_radiance = vec3_to_rgb9e5_(path.reservoir.radiance * view.exposure);
    }
    return p;
}

@if(PACK_LIVE_STATE)
fn unpack_path_state(path: ptr<function, PathState>, p: PackedPathState) {
    (*path).throughput_past_first_hit = unpack_f16x3(p.throughput);
    (*path).radiance = rgb9e5_to_vec3_(p.radiance) / view.exposure;
    @if(RESTIR) {
        (*path).x1_brdf = unpack_f16x3(p.x1_brdf);
        (*path).reservoir.radiance = rgb9e5_to_vec3_(p.reservoir_radiance) / view.exposure;
    }
}

/// PACK_MORE: the throughput (a product of Fresnel terms in [0, 1]) as rgb9e5, and the rotor as its
/// three smallest components (15 bits each, the dropped one rebuilt from unit length, its index in 2
/// bits) next to the reflection length as f16.
@if(PACK_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS)
struct PackedPsrState {
    @if(!PACK_MORE) throughput: vec2<u32>,
    @if(PACK_MORE) throughput: u32,
    mirror_rotor: vec2<u32>,
}

@if(PACK_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS && !PACK_MORE)
fn pack_psr_state(psr: PsrState) -> PackedPsrState {
    return PackedPsrState(pack_f16x3(psr.throughput), vec2(pack2x16snorm(psr.mirror_rotor.xy), pack2x16snorm(psr.mirror_rotor.zw)));
}

@if(PACK_MORE && DLSS_RR_GUIDE_BUFFERS)
fn pack_psr_state(psr: PsrState) -> PackedPsrState {
    return PackedPsrState(vec3_to_rgb9e5_(psr.throughput), pack_rotor_and_length(psr.mirror_rotor, psr.reflection_length));
}

/// `q` and `-q` are the same rotation (`mirror_rotor` is only used as a sandwich product), so the
/// dropped (largest) component is made positive and rebuilt as sqrt(1 - |rest|^2).
@if(PACK_MORE && DLSS_RR_GUIDE_BUFFERS)
fn pack_rotor_and_length(q: vec4<f32>, reflection_length: f32) -> vec2<u32> {
    let a = abs(q);
    var largest = 3u;
    var rest = q.xyz;
    var dropped = q.w;
    if a.x >= max(a.y, max(a.z, a.w)) {
        largest = 0u; rest = q.yzw; dropped = q.x;
    } else if a.y >= max(a.z, a.w) {
        largest = 1u; rest = q.xzw; dropped = q.y;
    } else if a.z >= a.w {
        largest = 2u; rest = q.xyw; dropped = q.z;
    }
    rest *= select(1.0, -1.0, dropped < 0.0);
    // The rest lie in [-1/sqrt(2), 1/sqrt(2)]
    let u = vec3<u32>(round(saturate(rest * 0.70710678 + 0.5) * 32767.0));
    return vec2(u.x | (u.y << 15u) | (largest << 30u), u.z | (pack2x16float(vec2(reflection_length, 0.0)) << 16u));
}

@if(PACK_MORE && DLSS_RR_GUIDE_BUFFERS)
fn unpack_rotor(p: vec2<u32>) -> vec4<f32> {
    let u = vec3(p.x & 0x7fffu, (p.x >> 15u) & 0x7fffu, p.y & 0x7fffu);
    let rest = (vec3<f32>(u) / 32767.0 - 0.5) * 1.41421356;
    let dropped = sqrt(max(1.0 - dot(rest, rest), 0.0));
    switch p.x >> 30u {
        case 0u: { return vec4(dropped, rest); }
        case 1u: { return vec4(rest.x, dropped, rest.yz); }
        case 2u: { return vec4(rest.xy, dropped, rest.z); }
        default: { return vec4(rest, dropped); }
    }
}

@if(PACK_MORE)
struct LoopState {
    ray_cone: RayCone,
    nee_scale: f32,
    bounce: u32,
    flags: u32,
}

/// PACK_MORE: the ray cone as two f16s, then the NEE scale (f16) | bounce (8 bits) | flags (8 bits).
@if(PACK_MORE)
fn pack_loop_state(ray_cone: RayCone, nee_scale: f32, bounce: u32, flags: u32) -> vec2<u32> {
    let cone = pack2x16float(vec2(ray_cone.width, ray_cone.spread_angle));
    return vec2(cone, (pack2x16float(vec2(nee_scale, 0.0)) & 0xffffu) | (bounce << 16u) | (flags << 24u));
}

@if(PACK_MORE)
fn unpack_loop_state(p: vec2<u32>) -> LoopState {
    let cone = unpack2x16float(p.x);
    return LoopState(RayCone(cone.x, cone.y), unpack2x16float(p.y & 0xffffu).x, (p.y >> 16u) & 0xffu, p.y >> 24u);
}

@if(PACK_MORE && DLSS_RR_GUIDE_BUFFERS)
fn psr_flags(psr: PsrState, primary_glossy: bool) -> u32 {
    return select(0u, 2u, psr.finished) | select(0u, 4u, psr.replace_fully) | select(0u, 8u, psr.mirror_parity_odd) | select(0u, 16u, primary_glossy);
}

@if(PACK_LIVE_STATE && DLSS_RR_GUIDE_BUFFERS)
fn unpack_psr_state(psr: ptr<function, PsrState>, p: PackedPsrState) {
    @if(PACK_MORE) {
        (*psr).throughput = rgb9e5_to_vec3_(p.throughput);
        (*psr).mirror_rotor = unpack_rotor(p.mirror_rotor);
        (*psr).reflection_length = unpack2x16float(p.mirror_rotor.y >> 16u).x;
    } @else {
        (*psr).throughput = unpack_f16x3(p.throughput);
        (*psr).mirror_rotor = vec4(unpack2x16snorm(p.mirror_rotor.x), unpack2x16snorm(p.mirror_rotor.y));
    }
}
