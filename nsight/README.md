# Nsight live state at reorderThread (5080)

Measures the bytes the driver keeps live across SER's `reorderThread` in Solari's no-ReSTIR lighting raygen
(`initial_and_shade`, PSR pipeline, Bistro, DLSS-RR on), per variant: default, lean, pack, pack2.

Validated on the 3080 with the probe variant (a traceRay where SER would reorder): the app's own WGSL and
`spv_probe/` both give 25 B in 5 values. So Nsight 2026.4 reports call-site bytes without debug info.
`spv_<variant>/` adds NonSemantic.Shader.DebugInfo to naga's SPIR-V (`add_debuginfo.py`) so each live value
also maps to its WGSL line. The spirv-cross/glslang round trip can't do this: it drops the EXT hit-object ops.
The `BEVY_RT_SPIRV_DIR` hook in `pipeline_cache.rs` swaps it in by pipeline label. That hook is local-only and
not for main. The SPIR-V was built from this commit's composed WGSL (Bistro, ReSTIR off, DLSS-RR on).

Ampere drops the reorder, so the real variants only mean something on Ada/Blackwell.

## Steps
1. Install Nsight Graphics 2026.4 or newer. It must have
   `host\windows-desktop-nomad-x64\ngfx-mcp.exe`; 2026.3.1 doesn't. Check with `python -I nsight/mcp.py`,
   which should list `gpu_trace.*` tools.
2. Check out this branch, run `cargo update -p naga -p naga-types` (the getters need naga 48d5b20+), then
   build with the usual command plus `bevy/spirv_shader_passthrough`:
   `CARGO_INCREMENTAL=0 cargo +nightly build --release -p bevy -p zero_day --example solari --bin zero_day --features "bevy/bevy_solari bevy/https bevy/free_camera bevy/dlss zero_day/dlss bevy/spirv_shader_passthrough"`
3. Optional check that the SPIR-V matches your build. Run Bistro once with `BEVY_DUMP_WGSL=<dir>`,
   `PERF_RESTIR=0` and `SOLARI_VARIANT=pack2`. One dumped file should be
   `initial_and_shade_33e41672b4e3d1ef.wgsl`. Expected hashes for the other variants: default
   `efcae9239421d120`, lean `e8cc7ae598cc947c`, pack `79b0a83cba858e03`.
4. From the repo root, under the GPU lock (about 1.5 min per capture):
   `python -I nsight/live_state.py target/release/examples/solari.exe nsight/out default:none lean:none pack:none pack2:none default lean pack pack2`
   - `X:none` captures the app's own WGSL. That gives the bytes. Plain `X` swaps in `nsight/spv_X`, which
     gives the same bytes plus WGSL lines in the .lss.json.
   - `NSIGHT_ARCH` defaults to `Blackwell GB20x`. If launch_session rejects it, the error lists valid names.
   - Each capture prints its call sites as `Callsite #k in <fn> ... -> N B in M values`, and writes
     `nsight/out/<name>.lss.json` and `.ngfx-gputrace`.
5. Send back the printed call-site lines. If something fails, send the launch/collect output instead.
