# Combination A/B v2 of PR 61, PR 62 and the live-state commit (bench, not for merge)

v1 (bench_combo/) hot-swapped PR 61's four files in one process. PR 61 changes a function signature
across files, so the one-at-a-time reloads left stale pipelines and corrupted the numbers. v2 never
reloads across PR 61:

- Two exes: `base` (shaders of 109858f603) and `61` (this branch, PR 61 rebased onto 2bfea6c3dc).
- `grp.sh`: within one exe, hot-reload only files that are compatible in any order (initial_path.wesl
  for live-state, no_restir.wesl + dispatch marker for PR 62). Expect `errors: 0`.
- `link.sh`: alternating fresh processes of the two exes, no reload at all. With ReSTIR off, both run
  the compiled-in 8x4 no_restir (variants 62 vs 6162); with ReSTIR on, base vs 61.

## Build (checkout root, on this branch; ~2 builds)

```
bash bench_combo2/build.sh
```

## Run (Git Bash, checkout root, one GPU app at a time)

```
bash bench_combo2/grp.sh base bistro 0 4 2 base 62 live 62live
bash bench_combo2/grp.sh 61 bistro 0 4 2 61 6162 61live all
bash bench_combo2/grp.sh base zeroday 0 4 2 base 62 live 62live
bash bench_combo2/grp.sh 61 zeroday 0 4 2 61 6162 61live all
bash bench_combo2/grp.sh base bistro 1 4 2 base live
bash bench_combo2/grp.sh 61 bistro 1 4 2 61 61live
bash bench_combo2/grp.sh base zeroday 1 4 2 base live
bash bench_combo2/grp.sh 61 zeroday 1 4 2 61 61live
bash bench_combo2/link.sh bistro 0 6
bash bench_combo2/link.sh zeroday 0 6
bash bench_combo2/link.sh bistro 1 6
bash bench_combo2/link.sh zeroday 1 6
```

## v3: fresh-process distributions (the ones to trust)

Groups and links hide a driver effect: the same exe compiles to different register/occupancy states from
one process to the next (on the 3080, ReSTIR-on initial pass 16 vs 12 warps/SM, ~5-7% apart). One
process per variant per round, rotated, no hot reload; dist.py reports the median over processes and
the fast/slow states separately (fast = within 4% of that variant's fastest process).

```
bash bench_combo2/build_dist.sh                    # 8 builds -> exe/*-d-<variant>.exe
bash bench_combo2/dist.sh zeroday 1 8 base live 61 61live
bash bench_combo2/dist.sh bistro 1 8 base live 61 61live
bash bench_combo2/dist.sh bistro 0 6 base live 61 61live 62 62live 6162 all
bash bench_combo2/dist.sh zeroday 0 6 base live 61 61live 62 62live 6162 all
```

Every line should say `exit 0 errors 0 reloads 0`.

Afterwards: `git checkout -- crates`.
