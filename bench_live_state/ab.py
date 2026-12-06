"""Interleaved hot-reload A/B: alternately install file sets A and B, measure windows of each, print medians.

usage: python -I ab.py <csv> <name> <cycles> <windows_per_phase> <target>=<A_file>:<B_file> [...]
Labels written: <name>_A<i>, <name>_B<i>. The first window of each phase is discarded (straddles the reload).
"""
import csv, os, shutil, statistics as st, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LABEL = os.path.join(HERE, "perf", "label.txt")
csvp, name, cycles, per = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
def parse(arg):
    target, rest = arg.split("=", 1)
    a, b = rest.split("|")
    return target, a, b
pairs = [parse(a) for a in sys.argv[5:]]

def rows(label):
    if not os.path.exists(csvp): return []
    return [r for r in csv.reader(open(csvp)) if r[0] == label]

def phase(label, which):
    for target, a, b in pairs:
        shutil.copyfile(a if which == "A" else b, target)
    open(LABEL, "w").write(label)
    t0 = time.time()
    while time.time() - t0 < 300:
        n = sum(1 for r in rows(label) if r[1].endswith("solari_lighting/lighting/elapsed_gpu"))
        if n >= per + 1: return
        time.sleep(1)
    print("timeout in", label)

for i in range(cycles):
    phase(f"{name}_A{i}", "A")
    phase(f"{name}_B{i}", "B")
for target, a, b in pairs:
    shutil.copyfile(a, target)  # leave A installed
open(LABEL, "w").write(f"{name}_after")

def collect(prefix, span):
    vals = []
    for i in range(cycles):
        rs = [float(r[2]) for r in rows(f"{name}_{prefix}{i}") if r[1].endswith(span)]
        vals += rs[1:]
    return vals
sums = {}
for span in ["solari_lighting/lighting/elapsed_gpu", "solari_lighting/resolve_dlss_rr_textures/elapsed_gpu"]:
    A, B = collect("A", span), collect("B", span)
    if A and B:
        sums[span] = (st.median(A), st.median(B))
if len(sums) == 2:
    sa = sum(v[0] for v in sums.values()); sb = sum(v[1] for v in sums.values())
    print(f"{'lighting+resolve':24s} A {sa:.3f}  B {sb:.3f}  B-A {sb-sa:+.3f} ms ({(sb/sa-1)*100:+.1f}%)")
def total_per_window(prefix, i):
    """Sum of all solari_lighting spans, per measurement window (rows of one window share a block of lines)."""
    rs = [r for r in rows(f"{name}_{prefix}{i}") if r[1].startswith("render/solari_lighting/") and r[1].endswith("/elapsed_gpu")]
    spans = sorted(set(r[1] for r in rs))
    per_span = {sp: [float(r[2]) for r in rs if r[1] == sp][1:] for sp in spans}
    n = min(len(v) for v in per_span.values()) if per_span else 0
    return [sum(per_span[sp][k] for sp in spans) for k in range(n)]
tot_a, tot_b = [], []
for i in range(cycles):
    ta, tb = total_per_window("A", i), total_per_window("B", i)
    tot_a += ta; tot_b += tb
    print(f"  cycle {i}: solari total A {[round(x, 3) for x in ta]}  B {[round(x, 3) for x in tb]}")
if tot_a and tot_b:
    ma, mb = st.median(tot_a), st.median(tot_b)
    print(f"{'SOLARI TOTAL':24s} A {ma:.3f}  B {mb:.3f}  B-A {mb-ma:+.3f} ms ({(mb/ma-1)*100:+.1f}%)")
for span in ["solari_lighting/lighting/elapsed_gpu", "solari_lighting/resolve_dlss_rr_textures/elapsed_gpu", "solari_lighting/world_cache/elapsed_gpu", "dlss_ray_reconstruction/elapsed_gpu"]:
    A, B = collect("A", span), collect("B", span)
    if not A or not B: continue
    ma, mb = st.median(A), st.median(B)
    print(f"{span.split('/')[-2]:24s} A {ma:.3f} (n={len(A)})  B {mb:.3f} (n={len(B)})  B-A {mb-ma:+.3f} ms ({(mb/ma-1)*100:+.1f}%)")
