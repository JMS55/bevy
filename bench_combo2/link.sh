#!/bin/bash
# Fresh processes alternating the base exe and the PR 61 exe, no hot reload: links the two groups.
# r0 runs the compiled-in 8x4 no_restir with the 8x4 marker (= variants 62 vs 6162); r1 = base vs 61.
# usage: link.sh <bistro|zeroday> <restir> <rounds>
H=$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)
W=$(cd "$H/.." && pwd -W 2>/dev/null || pwd)
M=$H/perf/wg84.marker
scene=$1; restir=$2; rounds=$3
out="$H/link_${scene}_r$restir.csv"; rm -f "$out"
touch "$M"
cd "$W"
for r in $(seq 0 $((rounds - 1))); do
  if [ $((r % 2)) = 0 ]; then order="base 61"; else order="61 base"; fi
  for set in $order; do
    cp "$H/exe/solari-$set.exe" "$H/bin/solari-run.exe"; cp "$H/exe/zero_day-$set.exe" "$H/bin/zero_day-run.exe"
    log="$H/link_${scene}_r${restir}_$set.log"
    if [ "$scene" = bistro ]; then
      env BEVY_ASSET_ROOT="$W" AB_WG84_FILE="$M" PERF=1 PERF_RESTIR=$restir PERF_WINDOW=1920x1080 PERF_LOAD_SECS=10 \
        PERF_WARMUP=6 PERF_SECS=8 PERF_LABEL="$set,$r" PERF_OUT="$out" timeout 180 "$H/bin/solari-run.exe" --bistro > "$log" 2>&1
    else
      env BEVY_ASSET_ROOT="$W" AB_WG84_FILE="$M" PERF=1 PERF_RESTIR=$restir PERF_SEEK=5 PERF_LOAD_SECS=18 \
        PERF_WARMUP=6 PERF_SECS=8 PERF_LABEL="$set,$r" PERF_OUT="$out" timeout 240 "$H/bin/zero_day-run.exe" --resolution 1920x1080 > "$log" 2>&1
    fi
    echo "round $r $set exit $? reloads $(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -c Reloaded) errors $(sed 's/\x1b\[[0-9;]*m//g' "$log" | grep -cE 'ERROR|panicked')"
  done
done
rm -f "$M"
python - "$out" "$rounds" <<'EOF'
import csv, statistics as st, sys
out, rounds = sys.argv[1], int(sys.argv[2])
rows = [r for r in csv.reader(open(out)) if r and r[2].endswith("solari_lighting/lighting/elapsed_gpu")]
val = {(r[0], int(r[1])): float(r[3]) for r in rows}
b = [val[("base", i)] for i in range(rounds) if ("base", i) in val]
s = [val[("61", i)] for i in range(rounds) if ("61", i) in val]
pairs = [(val[("61", i)] / val[("base", i)] - 1) * 100 for i in range(rounds) if ("61", i) in val and ("base", i) in val]
print("base per round:", [round(x, 3) for x in b])
print("61   per round:", [round(x, 3) for x in s])
print(f"lighting median base {st.median(b):.3f}  61 {st.median(s):.3f}  ({(st.median(s) / st.median(b) - 1) * 100:+.1f}%)  paired per round {[round(p, 1) for p in pairs]}")
EOF
