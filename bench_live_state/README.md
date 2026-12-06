# Live-state A/B (throwaway bench branch, not for merge)

Measures commit 9a8ad1f969 ("Solari: shrink the lighting pass's live state across the trace", branch
`solari8-lighting-live-state`) against its parent 2bfea6c3dc in one running app, by hot-reloading
`crates/bevy_solari/src/realtime/initial_path.wesl` between A (before) and B (after). This branch adds
only the profiling harness (`examples/3d/perf_harness.rs`, hooks in `solari.rs` / zero_day), a
known-good `Cargo.lock` (wgpu 27 era, dlss_wgpu 6.x, DLSS SDK 310.9.1) and this directory.

## Build (release, ~10-20 min cold)

```
CARGO_INCREMENTAL=0 cargo build --release -p bevy -p zero_day --example solari --bin zero_day \
  --features "bevy/bevy_solari bevy/https bevy/free_camera bevy/dlss zero_day/dlss bevy/embedded_watcher"
```

`DLSS_SDK` must point at DLSS 310.9.1 (the SDK the wgpu 31 branch uses is newer and won't link here).

## Run (Git Bash, from the checkout root, one GPU app at a time)

```
bash bench_live_state/run.sh bistro 0 6 2
bash bench_live_state/run.sh zeroday 0 6 2
bash bench_live_state/run.sh bistro 1 3 2
```

Each prints `lighting A <ms> B <ms> B-A` medians. 3080 reference (4x3, r0): Bistro -12.7%, Zero-Day
-10.0%; ReSTIR on Bistro -7.0%. Images were checked on the 3080 (lossless).
