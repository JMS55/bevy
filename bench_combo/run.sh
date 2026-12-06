#!/bin/bash
# N-way hot-reload A/B of the combo variants in one running app (checkout on solari8-combo-bench, release build per README).
# usage: run.sh <bistro|zeroday> <restir 0|1> <cycles> <windows per phase> <variant>...
H=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)
W=$(cd "$H/.." && pwd -W 2>/dev/null || pwd)
M=$H/perf/wg84.marker
scene=$1; restir=$2; cycles=$3; per=$4; shift 4
name="${scene}_r$restir"
out="$H/$name.csv"
rm -f "$out" "$M"
echo warmup > "$H/perf/label.txt"
cd "$W"
if [ "$scene" = bistro ]; then
  env BEVY_ASSET_ROOT="$W" AB_WG84_FILE="$M" PERF=1 PERF_RESTIR=$restir PERF_WINDOW=1920x1080 PERF_LOAD_SECS=10 \
    PERF_WARMUP=2 PERF_PERIOD=3 PERF_LABEL_FILE="$H/perf/label.txt" PERF_OUT="$out" "$W/target/release/examples/solari.exe" --bistro > "$H/$name.log" 2>&1 &
else
  env BEVY_ASSET_ROOT="$W" AB_WG84_FILE="$M" PERF=1 PERF_RESTIR=$restir PERF_SEEK=5 PERF_LOAD_SECS=18 \
    PERF_WARMUP=2 PERF_PERIOD=3 PERF_LABEL_FILE="$H/perf/label.txt" PERF_OUT="$out" "$W/target/release/zero_day.exe" --resolution 1920x1080 > "$H/$name.log" 2>&1 &
fi
app=$!
for _ in $(seq 1 120); do
  [ -f "$out" ] && grep -q warmup "$out" && break
  sleep 1
done
if [ -f "$out" ] && grep -q warmup "$out"; then
  python "$H/abn.py" "$out" "$name" "$cycles" "$per" "$W" "$M" "$@"
else
  echo "FAILED: no warmup rows, see $H/$name.log"
fi
kill $app 2>/dev/null
taskkill //F //IM solari.exe > /dev/null 2>&1
taskkill //F //IM zero_day.exe > /dev/null 2>&1
rm -f "$M"
echo "errors: $(sed 's/\x1b\[[0-9;]*m//g' "$H/$name.log" | grep -cE 'ERROR|panicked')"
sed 's/\x1b\[[0-9;]*m//g' "$H/$name.log" | grep -E 'ERROR|panicked' | head -3
