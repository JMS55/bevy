//! Shading rays: rays whose hit gets shaded, traced through the ray tracing pipeline.
//!
//! Experiment variants (shader defs, set from `SolariExperiment`):
//! - `NO_SER`: plain ray query, no hit object or reordering.
//! - `ANY_HIT_ALPHA_TEST`: traverse with `hitObjectTraceRay`, alpha testing in the any hit stage,
//!   instead of a ray query loop recorded with `hitObjectRecordFromQuery`.
//! - `CLOSEST_HIT_SHADING`: resolve the hit surface in the closest hit stage (after reordering)
//!   through `hitObjectExecuteShader`, instead of in ray generation.
//! - `MISS_SHADER`: sample the environment in the miss stage.
//! - Reorder hint: material id (default), `REORDER_HIT_MISS`, `REORDER_HIT_OBJECT` (no user hint),
//!   `REORDER_PATH` (material + caller path state), `REORDER_RESOLVED` (reorder after resolving,
//!   by roughness/metallic/emissive), `REORDER_TERMINATE` (1 bit: the path likely terminates at
//!   this hit, RTXPT's hint), `REORDER_MATERIAL_TERMINATE` (material, then the terminate bit),
//!   `REORDER_NONE`. `constants::REORDER_BITS` hint bits.
//! - `REORDER_FIRST_BOUNCE_ONLY`: only reorder when `bounce == 0`.
//! - `REORDER_HITS_ONLY`: misses skip `reorderThread` (RTXPT shades misses inline, unsorted).
//! - `LEAN_LIVE_STATE`: read the intersection back from the hit object after reordering.
//! - `PACK_LIVE_STATE`: read the ray direction back from the hit object after reordering instead of
//!   keeping it live across the reorder, return it (`ShadingRay::direction`) for the caller to use,
//!   and zero `result` per call so the previous call's hit isn't carried around the caller's bounce
//!   loop.
//! - `LIVE_STATE_PROBE`: measurement only, `NO_SER` plus a `traceRay` where SER would reorder.
//! - `COMPUTE_ENTRY`: the pipeline is a compute pipeline; implies `NO_SER`.

import package::scene::bindings::{tlas, material_ids, trace_ray, passes_alpha_test, resolve_ray_hit_full, resolve_ray_hit_full_at, ResolvedRayHitFull, RAY_NO_CULL};
import package::scene::sampling::sample_environment_map_light;
import package::scene::ray_cone::{RayCone, ray_cone_propagate};
@if(REORDER_TERMINATE_EXACT) import package::realtime::bindings::view;
@if(REORDER_TERMINATE_EXACT) import package::realtime::world_cache_query::cache_terminates_at_hit;
@if(TERMINATE_EXACT_DOUBLE_SIDED) import package::scene::bindings::{materials, MATERIAL_FLAG_DOUBLE_SIDED};

enable wgpu_ray_query;
enable wgpu_ray_tracing_pipeline;
enable wgpu_ray_tracing_invocation_reorder;

/// Payload shared by every stage of a pipeline, so ray generation, closest hit, any hit and miss
/// agree on its type.
struct ShadingPayloadData {
    /// In: the ray cone at the ray origin, for texture filtering at the hit.
    @if(CLOSEST_HIT_SHADING) ray_cone: RayCone,
    /// Out (closest hit): the resolved hit surface.
    @if(CLOSEST_HIT_SHADING) hit: ResolvedRayHitFull,
    /// Out (miss): the environment radiance along the ray.
    @if(MISS_SHADER) miss_radiance: vec3<f32>,
}

@if(SHADING_PAYLOAD)
alias ShadingPayload = ShadingPayloadData;
@if(!SHADING_PAYLOAD)
alias ShadingPayload = u32;

@if(!COMPUTE_ENTRY)
var<ray_payload> shading_payload: ShadingPayload;

/// What a shading ray found. `hit` is only valid when `ray.kind != RAY_QUERY_INTERSECTION_NONE`,
/// `miss_radiance` only when it is.
struct ShadingRay {
    ray: RayIntersection,
    hit: ResolvedRayHitFull,
    miss_radiance: vec3<f32>,
    /// PACK_LIVE_STATE: the ray direction, read back from the hit object after the reorder
    @if(PACK_LIVE_STATE) direction: vec3<f32>,
}

const HIT_KIND_FRONT_FACING_TRIANGLE = 0xFEu;

/// Body of every pipeline's closest hit stage.
fn shading_closest_hit(payload: ShadingPayload, instance_id: u32, triangle_id: u32, hit_barycentrics: vec2<f32>, hit_kind: u32, ray_direction: vec3<f32>, t: f32) -> ShadingPayload {
    var p = payload;
    @if(CLOSEST_HIT_SHADING) {
        let ray_cone_at_hit = ray_cone_propagate(p.ray_cone, t);
        p.hit = resolve_ray_hit_full_at(instance_id, triangle_id, hit_barycentrics, hit_kind == HIT_KIND_FRONT_FACING_TRIANGLE, -ray_direction, ray_cone_at_hit.width);
    }
    return p;
}

/// Body of every pipeline's miss stage.
fn shading_miss(payload: ShadingPayload, ray_direction: vec3<f32>) -> ShadingPayload {
    var p = payload;
    @if(MISS_SHADER) {
        p.miss_radiance = sample_environment_map_light(ray_direction);
    }
    return p;
}

/// `path_bits`: caller path state. Bit 0: first bounce. Bit 1: diffuse lobe sampled. Bit 2: the path
/// likely terminates at this hit. Bit 3: it terminates only if `terminate_into_cache`'s hit checks pass
/// (a wide lobe, not the last bounce).
const PATH_BIT_TERMINATES = 4u;
const PATH_BIT_CACHE_CHECKS = 8u;

/// `reorder=terminate_exact`: the terminate bit with the hit known. A miss and a back face end the
/// path; a wide-lobe ray ends it only if it leaves its cache cell.
@if(REORDER_TERMINATE_EXACT)
fn terminate_exact_hint(intersection: RayIntersection, ray_origin: vec3<f32>, ray_direction: vec3<f32>, path_bits: u32) -> u32 {
    if intersection.kind == RAY_QUERY_INTERSECTION_NONE { return 1u; }
    var back_face_ends = !intersection.front_face;
    // exact_ds: a back face only ends the path on a single-sided material (two loads, back faces only)
    @if(TERMINATE_EXACT_DOUBLE_SIDED)
    if back_face_ends {
        back_face_ends = (materials[material_ids[intersection.instance_custom_data]].flags & MATERIAL_FLAG_DOUBLE_SIDED) == 0u;
    }
    if back_face_ends { return 1u; }
    if (path_bits & PATH_BIT_TERMINATES) == 0u { return 0u; }
    if (path_bits & PATH_BIT_CACHE_CHECKS) == 0u { return 1u; }
    let hit_position = ray_origin + ray_direction * intersection.t;
    return select(0u, 1u, cache_terminates_at_hit(true, intersection.t, hit_position, view.world_position));
}

/// Groups threads before shading.
fn reorder_hint(intersection: RayIntersection, path_bits: u32) -> u32 {
    let all_ones = (1u << constants::REORDER_BITS) - 1u;
    let terminates = select(0u, 1u, (path_bits & PATH_BIT_TERMINATES) != 0u);
    @if(REORDER_TERMINATE) {
        return terminates;
    }
    @if(REORDER_HIT_MISS) {
        return select(1u, 0u, intersection.kind == RAY_QUERY_INTERSECTION_NONE);
    }
    if intersection.kind == RAY_QUERY_INTERSECTION_NONE { return all_ones; }
    let material_id = material_ids[intersection.instance_custom_data];
    @if(REORDER_PATH) {
        return (material_id % (all_ones >> 2u)) | ((path_bits & 3u) << (constants::REORDER_BITS - 2u));
    }
    @if(REORDER_MATERIAL_TERMINATE) {
        // The driver sorts by shader id first, then the hint's MSB down. RTXPT's shader id is the
        // material, so put the material above the terminate bit.
        return ((material_id % (all_ones >> 1u)) << 1u) | terminates;
    }
    return material_id % all_ones;
}

fn resolved_reorder_hint(result: ShadingRay) -> u32 {
    if result.ray.kind == RAY_QUERY_INTERSECTION_NONE { return 0u; }
    let m = result.hit.material;
    return 1u | (u32(saturate(m.roughness) * 7.99) << 1u) | (select(0u, 1u, m.metallic > 0.5) << 4u) | (select(0u, 1u, any(m.emissive > vec3(0.0))) << 5u);
}

/// Traces a ray whose hit will be shaded, and resolves the hit (or the environment on a miss).
/// `ray_flag` is `RAY_FLAG_NONE` (alpha tested) or `RAY_FLAG_FORCE_OPAQUE`. `ray_cone` is the cone at
/// the ray origin. `path_bits` and `bounce` feed the reordering variants.
fn trace_shading_ray(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32, ray_cone: RayCone, path_bits: u32, bounce: u32) -> ShadingRay {
    var result: ShadingRay;
    @if(PACK_LIVE_STATE) {
        result = ShadingRay();
        result.direction = ray_direction;
    }

    @if(NO_SER || LIVE_STATE_PROBE) {
        result.ray = trace_ray(ray_origin, ray_direction, ray_t_min, ray_t_max, ray_flag);
        // Measurement only: a pipeline trace where SER would reorder, so Nsight's RT live state view
        // (which needs GLSL debug info, and spirv-cross can't translate hit objects) lists what is live
        // at that point. The miss/closest hit stages leave the payload alone.
        @if(LIVE_STATE_PROBE)
        traceRay(tlas, RayDesc(ray_flag, RAY_NO_CULL, ray_t_min, ray_t_max, ray_origin, ray_direction), &shading_payload);
        if result.ray.kind != RAY_QUERY_INTERSECTION_NONE {
            result.hit = resolve_ray_hit_full(result.ray, -ray_direction, ray_cone_propagate(ray_cone, result.ray.t).width);
        } else {
            result.miss_radiance = sample_environment_map_light(ray_direction);
        }
    } @else {
        let ray = RayDesc(ray_flag, RAY_NO_CULL, ray_t_min, ray_t_max, ray_origin, ray_direction);
        var hit: hit_object;

        // Force-opaque rays need no alpha test, so they always traverse through the pipeline
        var pipeline_traversal = (ray_flag & RAY_FLAG_FORCE_OPAQUE) != 0u;
        @if(ANY_HIT_ALPHA_TEST) {
            pipeline_traversal = true;
        }
        if pipeline_traversal {
            hitObjectTraceRay(&hit, tlas, ray, &shading_payload);
        } else {
            var rq: ray_query;
            rayQueryInitialize(&rq, tlas, ray);
            while rayQueryProceed(&rq) {
                let candidate = rayQueryGetCandidateIntersection(&rq);
                if passes_alpha_test(candidate) {
                    rayQueryConfirmIntersection(&rq);
                }
            }
            hitObjectRecordFromQuery(&hit, &rq);
        }
        result.ray = hitObjectGetIntersection(&hit);

        // PACK_LIVE_STATE: the direction doesn't cross the reorder, it's read back from the hit object
        var direction = ray_direction;
        // PACK_MORE: the cone (texture LOD at the hit) crosses the reorder as two f16s
        var cone = ray_cone;
        @if(PACK_MORE)
        let packed_cone = pack2x16float(vec2(ray_cone.width, ray_cone.spread_angle));

        var reorder = true;
        @if(REORDER_FIRST_BOUNCE_ONLY) {
            reorder = bounce == 0u;
        }
        @if(REORDER_HITS_ONLY) {
            reorder = reorder && result.ray.kind != RAY_QUERY_INTERSECTION_NONE;
        }

        // Reorder before shading
        @if(!REORDER_NONE && !REORDER_RESOLVED) {
            if reorder {
                @if(REORDER_HIT_OBJECT) {
                    reorderThread(&hit);
                } @else {
                    @if(REORDER_TERMINATE_EXACT) {
                        reorderThread(&hit, terminate_exact_hint(result.ray, ray_origin, ray_direction, path_bits), 1u);
                    } @elif(REORDER_TERMINATE) {
                        reorderThread(&hit, reorder_hint(result.ray, path_bits), 1u);
                    } @else {
                        reorderThread(&hit, reorder_hint(result.ray, path_bits), constants::REORDER_BITS);
                    }
                }
            }
        }

        // LEAN_LIVE_STATE: read the intersection again from the reordered hit object instead of
        // keeping it live across the reorder
        @if(LEAN_LIVE_STATE)
        result.ray = hitObjectGetIntersection(&hit);

        @if(PACK_LIVE_STATE) {
            // Hits and misses both record the ray (a query without a hit is recorded as a miss)
            direction = hitObjectGetWorldRayDirection(&hit);
            result.direction = direction;
        }
        @if(PACK_MORE) {
            let unpacked_cone = unpack2x16float(packed_cone);
            cone = RayCone(unpacked_cone.x, unpacked_cone.y);
        }

        @if(SHADING_PAYLOAD) {
            @if(CLOSEST_HIT_SHADING) {
                shading_payload.ray_cone = ray_cone;
            }
            hitObjectExecuteShader(&hit, &shading_payload);
        }

        if result.ray.kind != RAY_QUERY_INTERSECTION_NONE {
            @if(CLOSEST_HIT_SHADING) {
                result.hit = shading_payload.hit;
            } @else {
                result.hit = resolve_ray_hit_full(result.ray, -direction, ray_cone_propagate(cone, result.ray.t).width);
            }
        } else {
            @if(MISS_SHADER) {
                result.miss_radiance = shading_payload.miss_radiance;
            } @else {
                result.miss_radiance = sample_environment_map_light(direction);
            }
        }

        // Reorder after resolving the surface, by its properties (keeps result live across the reorder)
        @if(REORDER_RESOLVED) {
            if reorder {
                reorderThread(&hit, resolved_reorder_hint(result), 6u);
            }
        }
    }

    return result;
}
