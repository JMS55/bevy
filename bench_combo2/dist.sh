#!/bin/bash
# Fresh-process distributions, no hot reload: one process per variant per round, rotated order. Every
# process compiles its own shaders, and the driver can land the same exe in different register/occupancy
# states from run to run, so a variant is a distribution, not a number. Needs build_dist.sh's exes.
# usage: dist.sh <bistro|zeroday> <restir 0|1> <rounds> <variant>...
H=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)
W=$(cd "$H/.." && pwd -W 2>/dev/null || pwd)
M=$H/perf/wg84.marker
scene=$1; restir=$2; rounds=$3; shift 3
vars=("$@")
mkdir -p "$H/perf"
out="$H/dist_${scene}_r$restir.csv"; rm -f "$out"
cd "$W"
for r in $(seq 0 $((rounds - 1))); do
  n=${#vars[@]}; k=$((r % n))
  for v in "${vars[@]:$k}" "${vars[@]:0:$k}"; do
    if [ -f "$H/variants/$v/WG84" ]; then touch "$M"; else rm -f "$M"; fi
    cp "$H/exe/solari-d-$v.exe" "$H/bin/solari-run.exe"; cp "$H/exe/zero_day-d-$v.exe" "$H/bin/zero_day-run.exe"
    log="$H/dist_${scene}_r${restir}.log"
    if [ "$scene" = bistro ]; then
      env BEVY_ASSET_ROOT="$W" AB_WG84_FILE="$M" PERF=1 PERF_RESTIR=$restir PERF_WINDOW=1920x1080 PERF_LOAD_SECS=10 \
        PERF_WARMUP=5 PERF_SECS=6 PERF_LABEL="$v,$r" PERF_OUT="$out" timeout 180 "$H/bin/solari-run.exe" --bistro > "$log" 2>&1
    else
      env BEVY_ASSET_ROOT="$W" AB_WG84_FILE="$M" PERF=1 PERF_RESTIR=$restir PERF_SEEK=5 PERF_LOAD_SECS=18 \
        PERF_WARMUP=5 PERF_SECS=6 PERF_LABEL="$v,$r" PERF_OUT="$out" timeout 240 "$H/bin/zero_day-run.exe" --resolution 1920x1080 > "$log" 2>&1
    fi
    e=$?; errs=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -cE 'ERROR|panicked'); reloads=$(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -c Reloaded)
    echo "round $r $v exit $e errors $errs reloads $reloads"
  done
done
rm -f "$M"
python "$H/dist.py" "$out" "${vars[@]}"
