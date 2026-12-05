#!/bin/bash
# One running app per (scene, ReSTIR) config; switches Solari experiment variants inside it.
# usage: vrun.sh <bistro|zeroday> <restir 0|1> <cycles> <windows per phase> <variant>...
# Env: SOLARI_EXE / ZERO_DAY_EXE (default target/release/...), BEVY_ROOT (default: this checkout),
#      OUT_DIR (default examples/3d/solari_variants/out).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=${BEVY_ROOT:-$(cd "$HERE/../../.." && pwd)}
OUT=${OUT_DIR:-$HERE/out}
mkdir -p "$OUT" "$HERE/perf"
scene=$1; restir=$2; cycles=$3; windows=$4; shift 4
name="${scene}_r${restir}"
csv="$OUT/$name.csv"
log="$OUT/$name.log"
rm -f "$csv"
echo "${1:-}" > "$HERE/perf/variant.txt"
echo warmup > "$HERE/perf/label.txt"
: > "$HERE/perf/shot.txt"

# embedded_watcher resolves shader paths against the working directory
cd "$ROOT"
common=(PERF=1 PERF_RESTIR=$restir PERF_WARMUP=2 PERF_PERIOD=3 BEVY_ASSET_ROOT="$ROOT"
  PERF_LABEL_FILE="$HERE/perf/label.txt" PERF_VARIANT_FILE="$HERE/perf/variant.txt"
  PERF_SHOT_REQUEST="$HERE/perf/shot.txt" PERF_OUT="$csv")
if [ "$scene" = bistro ]; then
  env "${common[@]}" PERF_WINDOW=1920x1080 PERF_LOAD_SECS=10 \
    "${SOLARI_EXE:-$ROOT/target/release/examples/solari}" --bistro > "$log" 2>&1 &
else
  env "${common[@]}" PERF_SEEK=5 PERF_LOAD_SECS=18 \
    "${ZERO_DAY_EXE:-$ROOT/target/release/zero_day}" --resolution 1920x1080 > "$log" 2>&1 &
fi
app=$!
for _ in $(seq 1 120); do
  [ -f "$csv" ] && grep -q warmup "$csv" && break
  sleep 1
done
python "$HERE/vab.py" "$csv" "$name" "$cycles" "$windows" "$OUT" "$@"
kill $app 2>/dev/null
sleep 1
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    for exe in "${SOLARI_EXE:-solari}" "${ZERO_DAY_EXE:-zero_day}"; do
      image=$(basename "$exe"); [[ $image == *.exe ]] || image=$image.exe
      taskkill //F //IM "$image" > /dev/null 2>&1
    done ;;
  *) pkill -f "${SOLARI_EXE:-examples/solari}" 2>/dev/null; pkill -f "${ZERO_DAY_EXE:-release/zero_day}" 2>/dev/null ;;
esac
echo "log errors: $(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -cE 'ERROR|panicked')"
sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -E 'ERROR|panicked' | cut -c1-400 | sort -u | head -20
