//! Runtime-switchable experiment variants for the ray tracing pipeline / shader execution
//! reordering study.
//!
//! A variant is a comma-separated list of flags, e.g. `"anyhit,ch,reorder=hitmiss,bits=8"`. An
//! empty string is the default configuration. It is read from the `SOLARI_VARIANT` environment
//! variable at startup and can be changed at runtime by replacing the [`SolariExperiment`]
//! resource: pipelines for each variant are queued on first use and cached, so switching back and
//! forth inside one running app costs one pipeline compile per new variant.
//!
//! Flags:
//! - `noser`: trace shading rays with plain ray queries, no hit objects or reordering.
//! - `anyhit`: shading rays traverse with `hitObjectTraceRay` and alpha test in the any hit stage,
//!   instead of a ray query loop recorded with `hitObjectRecordFromQuery`.
//! - `ch`: resolve hit surfaces in the closest hit stage, run after reordering through
//!   `hitObjectExecuteShader`, instead of in ray generation.
//! - `miss`: sample the environment in the miss stage, also through `hitObjectExecuteShader`.
//! - `hitgroups`: two hit groups, instances with alpha-masked (non-opaque) BLASes use the second,
//!   which is the only one with an any hit stage. Otherwise every instance uses one hit group.
//! - `compute_reuse`: ReSTIR temporal and spatial passes as compute pipelines (they trace only
//!   visibility rays) instead of ray generation.
//! - `compute_lighting`: without ReSTIR, `initial_and_shade` as a compute pipeline with ray queries
//!   and 8x4 workgroups (as the compute-only version) instead of ray generation.
//! - `compute_wc`: world cache update as a compute pipeline with ray queries.
//! - `wc_alphatest`: alpha test world cache rays (overrides `SolariLighting::world_cache_force_opaque`).
//! - `swizzle`: launch per-pixel ray generation as (64, 8x8 tile count), so consecutive launch ids
//!   cover 8x8 tiles like compute workgroups, instead of (width, height).
//! - `reorder=<mode>`: reorder hint. `material` (default), `hitmiss`, `hitobject` (no user hint),
//!   `path` (material + path state bits), `resolved` (reorder after resolving the surface, by
//!   roughness/metallic/emissive), `terminate` (1 bit: the path likely terminates at this hit, as
//!   in RTXPT), `material_terminate` (material, then the terminate bit), `terminate_exact` (the
//!   terminate bit, plus the checks `terminate_into_cache` makes after the hit: a ray too short to
//!   leave its cache cell continues, a back face ends the path, as does a miss), `none` (never
//!   reorder).
//! - `bits=<n>`: number of reorder hint bits (default 16).
//! - `reorder_first`: only reorder the first bounce of a path.
//! - `reorder_hits`: only hits reorder; misses skip `reorderThread` (as in RTXPT).
//! - `lean`: shrink the state live across `reorderThread`: hoist hit-independent work above the trace
//!   and read the intersection back from the hit object after reordering.
//! - `pack`: `lean`, plus keep the primary surface (x1) out of the state live across the trace
//!   (bounce-0 reuse tests computed before it, rare PSR branches reload the G-buffer), and pack the
//!   path state across it: f16 throughputs, rgb9e5 radiance, snorm16 PSR rotor; the ray direction is
//!   read back from the hit object. Without ReSTIR only: with ReSTIR it is just `lean`.
//! - `pack2`: `pack`, plus the loop's scalars across the trace: ray cone, BRDF pdf, NEE scale and PSR
//!   reflection length as f16 (two in spare f16 slots of the packed throughputs), bounce and every
//!   bool in one word. Without ReSTIR only.
//!   Lossy, but only in rounding.
//! - `wg8x4`: 8x4 pixel "workgroups" (the light tile is picked per workgroup) instead of 8x8, so one
//!   is warp-sized. Not with `swizzle`.
//! - `probe`: measurement only. No SER, plus a `traceRay` where SER would reorder, so Nsight's ray
//!   tracing live state view can report what is live there (see solari_variants/README.md).
//! - `exact_ds`: with `reorder=terminate_exact` (and `terminate_stats`), a back face only counts as
//!   ending the path on single-sided materials, as in `terminate_into_cache` (two loads, back faces
//!   only).
//! - `pack_noquant`: measurement only. `pack` without its f16/rgb9e5 copies: only the x1 reload and
//!   the pre-trace throughput folding.
//! - `terminate_stats`: measurement only. Counts, at every hit of the lighting pass, how the
//!   `terminate` and `terminate_exact` hints compare with whether the path really ended there
//!   (diagnostics `solari_lighting/terminate_stats_<i>`, see the README).
//!
//! BLAS flags are fixed when BLASes are built, so `SOLARI_NO_DUPLICATE_ANY_HIT=1` (sets
//! `NO_DUPLICATE_ANY_HIT_INVOCATION` on alpha-masked geometry) is a startup-only switch.

use bevy_ecs::{
    change_detection::DetectChanges,
    resource::Resource,
    system::{Commands, Res},
};
use bevy_render::Extract;
use bevy_shader::ShaderDefVal;

#[derive(Resource, Clone, Debug, PartialEq, Eq, Hash)]
pub struct SolariExperiment {
    pub no_ser: bool,
    pub any_hit: bool,
    pub closest_hit_shading: bool,
    pub miss_shader: bool,
    pub hit_groups: bool,
    pub compute_reuse: bool,
    pub compute_world_cache: bool,
    pub compute_lighting: bool,
    pub world_cache_alpha_test: bool,
    pub tile_swizzle: bool,
    pub reorder: ReorderMode,
    pub reorder_bits: u32,
    pub reorder_first_bounce_only: bool,
    pub reorder_hits_only: bool,
    pub lean_live_state: bool,
    pub live_state_probe: bool,
    pub pack_live_state: bool,
    pub pack_more: bool,
    pub workgroup_8x4: bool,
    pub terminate_stats: bool,
    pub pack_no_quant: bool,
    pub terminate_exact_double_sided: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReorderMode {
    Material,
    HitMiss,
    HitObject,
    Path,
    Resolved,
    Terminate,
    TerminateExact,
    MaterialTerminate,
    None,
}

impl Default for SolariExperiment {
    fn default() -> Self {
        Self {
            no_ser: false,
            any_hit: false,
            closest_hit_shading: false,
            miss_shader: false,
            hit_groups: false,
            compute_reuse: false,
            compute_world_cache: false,
            compute_lighting: false,
            world_cache_alpha_test: false,
            tile_swizzle: false,
            reorder: ReorderMode::Material,
            reorder_bits: 16,
            reorder_first_bounce_only: false,
            reorder_hits_only: false,
            lean_live_state: false,
            live_state_probe: false,
            pack_live_state: false,
            pack_more: false,
            workgroup_8x4: false,
            terminate_stats: false,
            pack_no_quant: false,
            terminate_exact_double_sided: false,
        }
    }
}

impl SolariExperiment {
    /// Reads `SOLARI_VARIANT` (and the older `SOLARI_NO_SER=1`), falling back to the default.
    pub fn from_env() -> Self {
        let mut spec = std::env::var("SOLARI_VARIANT").unwrap_or_default();
        if std::env::var("SOLARI_NO_SER").is_ok_and(|v| v == "1") {
            spec.push_str(",noser");
        }
        Self::parse(&spec).unwrap_or_else(|error| {
            tracing::error!("Invalid SOLARI_VARIANT {spec:?}: {error}");
            Self::default()
        })
    }

    /// Parses a comma-separated variant spec, see the module docs.
    pub fn parse(spec: &str) -> Result<Self, String> {
        let mut variant = Self::default();
        for flag in spec.split([',', ' ', '\n', '\r']).map(str::trim) {
            match flag {
                "" | "default" | "base" => {}
                "noser" => variant.no_ser = true,
                "anyhit" => variant.any_hit = true,
                "ch" => variant.closest_hit_shading = true,
                "miss" => variant.miss_shader = true,
                "hitgroups" => variant.hit_groups = true,
                "compute_reuse" => variant.compute_reuse = true,
                "compute_wc" => variant.compute_world_cache = true,
                "compute_lighting" => variant.compute_lighting = true,
                "wc_alphatest" => variant.world_cache_alpha_test = true,
                "swizzle" => variant.tile_swizzle = true,
                "reorder_first" => variant.reorder_first_bounce_only = true,
                "reorder_hits" => variant.reorder_hits_only = true,
                "lean" => variant.lean_live_state = true,
                "probe" => variant.live_state_probe = true,
                "terminate_stats" => variant.terminate_stats = true,
                "exact_ds" => variant.terminate_exact_double_sided = true,
                "pack_noquant" => {
                    variant.pack_no_quant = true;
                    variant.pack_live_state = true;
                    variant.lean_live_state = true;
                }
                "pack" => {
                    variant.pack_live_state = true;
                    variant.lean_live_state = true;
                }
                "pack2" => {
                    variant.pack_more = true;
                    variant.pack_live_state = true;
                    variant.lean_live_state = true;
                }
                "wg8x4" => variant.workgroup_8x4 = true,
                _ => {
                    if let Some(mode) = flag.strip_prefix("reorder=") {
                        variant.reorder = match mode {
                            "material" => ReorderMode::Material,
                            "hitmiss" => ReorderMode::HitMiss,
                            "hitobject" => ReorderMode::HitObject,
                            "path" => ReorderMode::Path,
                            "resolved" => ReorderMode::Resolved,
                            "terminate" => ReorderMode::Terminate,
                            "terminate_exact" => ReorderMode::TerminateExact,
                            "material_terminate" => ReorderMode::MaterialTerminate,
                            "none" => ReorderMode::None,
                            _ => return Err(format!("unknown reorder mode {mode:?}")),
                        };
                    } else if let Some(bits) = flag.strip_prefix("bits=") {
                        variant.reorder_bits = bits
                            .parse()
                            .ok()
                            .filter(|bits| (3..=16).contains(bits))
                            .ok_or_else(|| format!("bits must be 3..=16, got {bits:?}"))?;
                    } else {
                        return Err(format!("unknown flag {flag:?}"));
                    }
                }
            }
        }
        if (variant.no_ser || variant.live_state_probe) && (variant.closest_hit_shading || variant.miss_shader || variant.any_hit) {
            return Err("ch, miss and anyhit need hit objects, so they can't be combined with noser".into());
        }
        if variant.pack_no_quant && variant.pack_more {
            return Err("pack_noquant can't be combined with pack2".into());
        }
        if variant.workgroup_8x4 && variant.tile_swizzle {
            return Err("wg8x4 can't be combined with swizzle".into());
        }
        Ok(variant)
    }

    /// Whether the ray tracing pipelines need the `ShadingPayloadData` payload.
    fn shading_payload(&self) -> bool {
        self.closest_hit_shading || self.miss_shader
    }

    /// Shader defs for a pipeline of this variant. `compute` is true for compute pipelines, which
    /// can't use hit objects.
    pub fn shader_defs(&self, compute: bool) -> Vec<ShaderDefVal> {
        let mut defs = vec![ShaderDefVal::UInt("REORDER_BITS".into(), self.reorder_bits)];
        if self.lean_live_state {
            defs.push("LEAN_LIVE_STATE".into());
        }
        if self.pack_live_state {
            defs.push("PACK_LIVE_STATE".into());
        }
        if self.pack_more {
            defs.push("PACK_MORE".into());
        }
        if self.terminate_stats {
            defs.push("TERMINATE_STATS".into());
        }
        if self.pack_no_quant {
            defs.push("PACK_NO_QUANT".into());
        }
        if self.terminate_exact_double_sided {
            defs.push("TERMINATE_EXACT_DOUBLE_SIDED".into());
        }
        if compute {
            defs.push("COMPUTE_ENTRY".into());
            defs.push("NO_SER".into());
            return defs;
        }
        let mut flag = |enabled: bool, name: &'static str| {
            if enabled {
                defs.push(name.into());
            }
        };
        flag(self.no_ser, "NO_SER");
        flag(self.live_state_probe, "LIVE_STATE_PROBE");
        flag(self.any_hit, "ANY_HIT_ALPHA_TEST");
        flag(self.closest_hit_shading, "CLOSEST_HIT_SHADING");
        flag(self.miss_shader, "MISS_SHADER");
        flag(self.shading_payload(), "SHADING_PAYLOAD");
        flag(self.tile_swizzle, "TILE_SWIZZLE");
        flag(self.workgroup_8x4, "WORKGROUP_8X4");
        flag(self.reorder_first_bounce_only, "REORDER_FIRST_BOUNCE_ONLY");
        flag(self.reorder_hits_only, "REORDER_HITS_ONLY");
        match self.reorder {
            ReorderMode::Material => {}
            ReorderMode::HitMiss => flag(true, "REORDER_HIT_MISS"),
            ReorderMode::HitObject => flag(true, "REORDER_HIT_OBJECT"),
            ReorderMode::Path => flag(true, "REORDER_PATH"),
            ReorderMode::Resolved => flag(true, "REORDER_RESOLVED"),
            ReorderMode::Terminate => flag(true, "REORDER_TERMINATE"),
            ReorderMode::TerminateExact => {
                flag(true, "REORDER_TERMINATE");
                flag(true, "REORDER_TERMINATE_EXACT");
            }
            ReorderMode::MaterialTerminate => flag(true, "REORDER_MATERIAL_TERMINATE"),
            ReorderMode::None => flag(true, "REORDER_NONE"),
        }
        defs
    }

    /// Hit groups of every ray tracing pipeline, indexed by an instance's shader binding table
    /// record offset ([`Self::instance_hit_group`]). There are always two, so a TLAS built for one
    /// variant never indexes past the hit groups of another.
    pub fn hit_groups(&self) -> Vec<bevy_render::render_resource::RayTracingHitGroup> {
        let group = |any_hit: bool| bevy_render::render_resource::RayTracingHitGroup {
            closest_hit_entry_point: "closest_hit".into(),
            any_hit_entry_point: any_hit.then(|| "any_hit".into()),
        };
        if self.hit_groups {
            vec![group(false), group(true)]
        } else {
            vec![group(true), group(true)]
        }
    }

    /// The shader binding table record offset for an instance.
    pub fn instance_hit_group(&self, non_opaque: bool) -> u32 {
        u32::from(self.hit_groups && non_opaque)
    }
}

/// Copies a changed [`SolariExperiment`] into the render world.
pub fn extract_solari_experiment(
    mut commands: Commands,
    experiment: Extract<Res<SolariExperiment>>,
) {
    if experiment.is_changed() {
        commands.insert_resource(experiment.clone());
    }
}

/// Startup-only: set `NO_DUPLICATE_ANY_HIT_INVOCATION` on alpha-masked BLAS geometry.
pub fn no_duplicate_any_hit() -> bool {
    std::env::var("SOLARI_NO_DUPLICATE_ANY_HIT").is_ok_and(|v| v == "1")
}
