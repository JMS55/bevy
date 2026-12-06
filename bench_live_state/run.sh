#!/bin/bash
# Hot-reload A/B of bench_live_state/A (before, 2bfea6c3dc) vs B (after, 9a8ad1f969) initial_path.wesl in
# one running app. Needs the release build from README.md (embedded_watcher feature).
# usage: bench_live_state/run.sh <bistro|zeroday> <restir 0|1> <cycles> <windows per phase>
# Prints medians per span; leaves B installed (= the committed file) when done.
H=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)
W=$(cd "$H/.." && pwd -W 2>/dev/null || pwd)
T=$W/crates/bevy_solari/src/realtime/initial_path.wesl
name="${1}_r$2"
out="$H/$name.csv"
rm -f "$out"
cp "$H/A/initial_path.wesl" "$T"
echo warmup > "$H/perf/label.txt"
cd "$W"
if [ "$1" = bistro ]; then
  env BEVY_ASSET_ROOT="$W" PERF=1 PERF_RESTIR=$2 PERF_WINDOW=1920x1080 PERF_LOAD_SECS=10 \
    PERF_WARMUP=2 PERF_PERIOD=3 PERF_LABEL_FILE="$H/perf/label.txt" PERF_OUT="$out" \
    "$W/target/release/examples/solari.exe" --bistro > "$H/$name.log" 2>&1 &
else
  env BEVY_ASSET_ROOT="$W" PERF=1 PERF_RESTIR=$2 PERF_SEEK=5 PERF_LOAD_SECS=18 \
    PERF_WARMUP=2 PERF_PERIOD=3 PERF_LABEL_FILE="$H/perf/label.txt" PERF_OUT="$out" \
    "$W/target/release/zero_day.exe" --resolution 1920x1080 > "$H/$name.log" 2>&1 &
fi
app=$!
for _ in $(seq 1 120); do
  [ -f "$out" ] && grep -q warmup "$out" && break
  sleep 1
done
if ! [ -f "$out" ] || ! grep -q warmup "$out"; then
  echo "FAILED: no warmup rows after 120 s, see $H/$name.log"
else
  python "$H/ab.py" "$out" "$name" "$3" "$4" "$T=$H/A/initial_path.wesl|$H/B/initial_path.wesl"
fi
kill $app 2>/dev/null
taskkill //F //IM solari.exe > /dev/null 2>&1
taskkill //F //IM zero_day.exe > /dev/null 2>&1
cp "$H/B/initial_path.wesl" "$T"
echo "reload log lines: $(sed 's/\x1b\[[0-9;]*m//g' "$H/$name.log" | grep -ciE 'reload|hot')  errors: $(sed 's/\x1b\[[0-9;]*m//g' "$H/$name.log" | grep -cE 'ERROR|panicked')"
