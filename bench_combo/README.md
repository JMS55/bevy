# Combination A/B of PR 61, PR 62 and the live-state commit (bench branch, not for merge)

All on `solari8-split-nee-v2` 2bfea6c3dc. One running app hot-reloads each variant's shader files
(`variants/<name>/` mirrors paths in the checkout). PR 62 (8x4 workgroups) also needs a different dispatch;
this branch's `node.rs` dispatches 8x4 groups while `perf/wg84.marker` exists, and the runner creates or
removes it with each variant (a variant with a `WG84` file is an 8x4 variant).

| variant | contents |
|---|---|
| base | 2bfea6c3dc |
| 62 | + PR 62 (8x4 workgroups for the non-ReSTIR lighting pass) |
| live | + 9a8ad1f969 (live state across the trace) |
| 62live | + both |
| 61 | + PR 61 (light RIS loops), rebased onto 2bfea6c3dc (0ec470ca22) |
| 6162 | + 61 + 62 |
| 61live | + 61 + live (d1a3c38963) |
| all | + 61 + 62 + live |

## Build (release)

```
CARGO_INCREMENTAL=0 cargo build --release --locked -p bevy -p zero_day --example solari --bin zero_day \
  --features "bevy/bevy_solari bevy/https bevy/free_camera bevy/dlss zero_day/dlss bevy/embedded_watcher"
```

## Run (Git Bash, from the checkout root, one GPU app at a time)

```
bash bench_combo/run.sh bistro 0 6 2 base 62 live 62live 61 6162 61live all
bash bench_combo/run.sh zeroday 0 6 2 base 62 live 62live 61 6162 61live all
bash bench_combo/run.sh bistro 1 4 2 base live 61 61live
bash bench_combo/run.sh zeroday 1 4 2 base live 61 61live
```

Each prints per-variant medians against `base` with the per-cycle spread. A few "failed to process
shader" errors right at a switch are expected (files reload one by one); persistent errors are not.
The run leaves `base` installed; `git checkout -- crates` restores the branch's own files.
