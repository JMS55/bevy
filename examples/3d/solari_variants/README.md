# Solari ray tracing pipeline / SER variants: instructions for the RTX 5080 run

Branch `solari-rt-pipelines` on `JMS55/bevy`. Experiment branch: not for merging.

Solari runs every per-pixel pass as a **ray tracing pipeline** (`@ray_generation` entry points,
`trace_rays`) on wgpu 31, and traces shading rays through **hit objects** with **shader execution
reordering** (SER, `reorderThread`). The 3080 this was developed on has no reorder hardware
(`reorderThread` is a no-op on Ampere). The point of the 5080 run is to measure what reordering and
the other pipeline variants do on hardware that actually reorders.

Every variant is switched **at runtime inside one running app** (`SolariExperiment` resource,
`crates/bevy_solari/src/experiment.rs`). There are no rebuilds or relaunches per variant: one launch
per (scene, ReSTIR) config cycles through all of them.

## Setup

1. `git fetch origin && git switch solari-rt-pipelines`
2. `naga` comes from `JMS55/wgpu` branch `naga-31-ignore-intersection`. It's naga 31.0.1 plus
   `ignoreIntersection()` / `acceptHitAndEndSearch()`. `wgsl-types` is vendored in
   `vendor/wgsl-types`. Both are set up in the root `Cargo.toml` `[patch.crates-io]`, so nothing to
   do.
3. DLSS: set `DLSS_SDK` to a DLSS 310.9.x SDK (310.9.16 on the 3080, 310.9.1 also works with `dlss_wgpu` 7) and build with
   the `dlss` features below. Without the SDK, drop `bevy/dlss zero_day/dlss` from the features:
   timings then aren't comparable to the 3080 numbers, but the variant-vs-variant comparisons still
   are. Say which one you used.
4. Assets:
   - Bistro needs `assets/Bistro_Godot.glb`. It's untracked here; it's an LFS file on `JMS55/bevy-anr`.
     Ask JMS55 if you don't have it.
   - Zero-Day downloads its assets on first run (the `https` feature) into `.web-asset-cache/`. The
     first launch takes minutes.
5. Build (release; `CARGO_INCREMENTAL=0` keeps the target dir small):
   ```sh
   CARGO_INCREMENTAL=0 cargo build --release -p bevy -p zero_day --example solari --bin zero_day \
     --features "bevy/bevy_solari bevy/https bevy/free_camera bevy/dlss zero_day/dlss bevy/embedded_watcher"
   ```
   Needs rustc 1.100 or newer (stable 1.98 fails); e.g. `cargo +1.100` or `cargo +nightly`.
6. Check that the GPU actually reorders: `vulkaninfo | grep -i reorder` should show
   `rayTracingInvocationReorderReorderingHint = REORDER` (the 3080 shows `NONE`).

## Running

`examples/3d/solari_variants/vrun.sh <bistro|zeroday> <restir 0|1> <cycles> <windows> <variant>...`

- Launches the scene with the perf harness (`examples/3d/perf_harness.rs`). The camera and animation
  freeze after loading, vsync is off, and each `*/elapsed_gpu` span is recorded as 3-second-window
  medians.
- Primes each variant once: switches to it, waits until it renders (pipeline compile), and
  screenshots it.
- Then measures `cycles` interleaved rounds of `windows` windows per variant, discarding the window
  that straddles each switch.
- Prints lighting / world cache medians vs the first variant, plus each screenshot's mean
  |diff|/255 and brightness ratio vs the first variant. Then it prints the app log's errors.
- Output goes to `examples/3d/solari_variants/out/` (CSV, log, PNGs). `OUT_DIR`, `SOLARI_EXE` and
  `ZERO_DAY_EXE` override the paths.
- Keep the app window visible and unminimized while it runs, and run nothing else on the GPU.
- Needs bash (Git Bash on Windows) and Python 3. Pillow is optional, for the image column.

Expected time: about 10 s to prime each variant, plus `cycles × (windows + 1) × 3 s` per variant to
measure.

### What to run

Run all four configs, with 2 cycles × 2 windows, and the default variant first:

```sh
V="default noser anyhit ch miss ch,miss anyhit,ch hitgroups hitgroups,anyhit compute_reuse compute_wc \
wc_alphatest wc_alphatest,anyhit swizzle reorder=none reorder=hitmiss reorder=hitobject reorder=path \
reorder=resolved bits=4 bits=8 reorder_first anyhit,reorder=none ch,reorder=none"
for c in "bistro 0" "bistro 1" "zeroday 0" "zeroday 1"; do
  examples/3d/solari_variants/vrun.sh $c 2 2 $V | tee -a out_5080.txt
done
```

That's about 25 min per config. Then re-run, at more cycles, the variants whose result is within
~3% of the default or otherwise ambiguous, and keep `default` in every run. Zero-Day is noisier than
Bistro: Bistro repeats to about 1%, while Zero-Day's lighting jumps between two speed levels about 4%
apart, so only trust larger Zero-Day differences.

If you can, lock the GPU clocks first: `nvidia-smi -lgc <base>,<base>` needs an admin shell, so ask
the person at the machine; reset afterwards with `nvidia-smi -rgc`. Report whether clocks were
locked.

`SOLARI_NO_DUPLICATE_ANY_HIT=1` sets `NO_DUPLICATE_ANY_HIT_INVOCATION` on alpha-masked BLAS
geometry. BLAS flags are fixed at build time, so this one is a separate launch: compare
`anyhit` with and without it.

### Variant flags

Combine flags with commas. `default` is the baseline: ray-query alpha-test loop, recorded with
`hitObjectRecordFromQuery`, reordered by material id with 16 hint bits, surface resolved in ray
generation.

| flag | what changes |
|---|---|
| `noser` | plain ray queries, no hit objects or `reorderThread` (no SER at all) |
| `anyhit` | shading rays traverse with `hitObjectTraceRay`; alpha test in the any hit stage (`ignoreIntersection`) |
| `ch` | surface resolve (vertex fetch, textures, normal map) moves into the closest hit stage, run after reordering via `hitObjectExecuteShader`; result returned in a ~140-byte payload |
| `miss` | environment lookup moves into the miss stage, via `hitObjectExecuteShader` (12-byte payload) |
| `hitgroups` | two hit groups: opaque instances → group 0 (no any hit), alpha-masked → group 1 (any hit). Default: all instances use one group |
| `compute_reuse` | ReSTIR temporal + spatial passes as compute pipelines (they only trace visibility rays) |
| `compute_wc` | world cache update as a compute pipeline with ray queries |
| `wc_alphatest` | alpha test world cache rays (default: force opaque) |
| `swizzle` | ray generation launched as (64, #8x8 tiles), so 64 consecutive launch ids cover one 8x8 tile |
| `reorder=none` | hit objects but never `reorderThread` |
| `reorder=hitmiss` | 1-bit hint: hit or miss |
| `reorder=hitobject` | `reorderThread(&hit)` with no user hint (driver sorts by hit object only) |
| `reorder=path` | material id + 2 path-state bits (first bounce, diffuse lobe) |
| `reorder=resolved` | reorder *after* resolving the surface, by roughness bucket / metallic / emissive |
| `bits=N` | number of hint bits (3–16, default 16) |
| `reorder_first` | only reorder on a path's first bounce |
| `reorder=terminate` | RTXPT's hint: 1 bit, "the path likely terminates at this hit" (wide BRDF lobe or last bounce) |
| `reorder=material_terminate` | material id, then the terminate bit as the lowest bit (RTXPT sorts by per-material shader id, then that bit) |
| `reorder_hits` | misses skip `reorderThread`, as in RTXPT (it shades misses inline, unsorted) |
| `reorder=terminate_exact` | the `terminate` bit plus the checks `terminate_into_cache` makes once the hit is known (a miss or back face ends the path; a wide-lobe ray ends it only if it leaves its cache cell). 3080 counters (`terminate_stats`), share of hits where the hint is wrong: Bistro 22.4% -> 4.4%, Zero-Day 8.9% -> 0.9% |
| `exact_ds` | with `reorder=terminate_exact`: a back face ends the path only on a single-sided material (two loads, back faces only). Wrong hints: Bistro 4.4% -> 1.6%, Zero-Day 0.94% -> 0.14% (the rest is the cache's LOD dither) |
| `pack_noquant` | measurement only: `pack` without the f16/rgb9e5 copies (x1 reload and throughput folding only) |
| `terminate_stats` | measurement only: counts, per frame, `terminate` and `terminate_exact` hints against whether the path really ended at each hit (diagnostics `render/solari_lighting/terminate_stats_<i>`, logged by the perf harness; index = hint * 2 + ended, `terminate` 0-3, `terminate_exact` 4-7) |
| `lean` | shrink the state live across `reorderThread`: hoist hit-independent work (PSR reflectance, emissive NEE probability, bounce-0 x1 BRDF) above the trace and read the intersection back from the hit object after reordering. Lossless |
| `pack` | `lean` plus: keep the primary surface out of the live state (rare PSR branches reload it from the G-buffer), fold this bounce's BRDF/PSR throughput into the path before the trace, and pack what crosses the reorder (f16 throughputs, rgb9e5 radiance, the ray direction comes back from the hit object, snorm16 PSR rotor). Static estimate, ReSTIR off: 312 B (default) / 229 B (lean) / 93 B (pack) live across `reorderThread`. Lossy only in rounding. Without ReSTIR only: with ReSTIR it is just `lean` |
| `pack2` | `pack` plus: BRDF pdf in the throughput's spare f16, the ray cone as f16x2 (also across the reorder inside `trace_shading_ray`), NEE scale/bounce/flags in one word, PSR throughput as rgb9e5, PSR rotor as smallest-three (3x15 bits) next to an f16 reflection length. Static estimate, ReSTIR off, DLSS-RR on: 56 B (pack: 90 B), of which ~20 B are a spirv-opt artifact. Without ReSTIR only |
| `compute_lighting` | without ReSTIR, `initial_and_shade` as a compute pipeline (ray queries, 8x4 workgroups, no SER) |
| `wg8x4` | 8x4 instead of 8x8 pixel "workgroups" for picking the presampled light tile, so one is warp-sized. Not with `swizzle` |

Restrictions: `noser` can't be combined with `anyhit`, `ch` or `miss`. The parser rejects those
combinations, and a rejected spec is logged as `perf: bad variant`.

## 3080 reference (Ampere, no reorder hardware, 1080p DLSS-RR, clocks not locked)

Smoke run, 1 window per variant, ReSTIR on; lighting time vs default:

| variant | Bistro | Zero-Day |
|---|---|---|
| anyhit | +8% | +16% |
| ch | +12% | +30% |
| miss | — | +5% |
| ch,miss | +15% | +39% |
| hitgroups | 0% | 0% |
| compute_reuse | 0% | 0% |
| compute_wc | world cache −9% | world cache −9% |
| wc_alphatest | world cache +38% | 0% |
| swizzle | +12% | +13% |
| reorder=* / bits / reorder_first / noser | within 1% (reorder is a no-op on Ampere) | within 1% |

Every variant matches the default image within run-to-run noise: Bistro 1.2–1.8/255, Zero-Day ±4%
brightness. That covers the pathtracer too (`solari --bistro --pathtracer`, which also takes
`SOLARI_VARIANT=...`).

## What to report back

Paste the four tables from `vrun.sh` (they're also in `out_5080.txt`) into the notes file this
branch's README points to, or into the chat that sent you, and add:

- GPU and driver, whether clocks were locked, and DLSS on or off.
- Which reorder variant wins, by how much vs `reorder=none` and vs `noser`, per scene and ReSTIR
  setting. This is the main question: does SER pay for itself on Blackwell?
- Whether `anyhit` and `ch` stop being slower once reordering is real. On the 3080 they cost 8–30%.
- `swizzle`, `compute_reuse`, `compute_wc` and `hitgroups` deltas, and whether any variant's image
  column is far outside the noise. That would be a bug: send its PNG next to the default's.
