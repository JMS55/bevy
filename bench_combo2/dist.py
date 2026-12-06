"""Summarize dist.sh: per variant the sorted per-process lighting medians, the overall median, and the
fast-state median (processes within 4% of the variant's fastest), plus how often each state occurred."""
import csv, statistics as st, sys
out, variants = sys.argv[1], sys.argv[2:]
rows = [r for r in csv.reader(open(out)) if r and r[2].endswith("solari_lighting/lighting/elapsed_gpu")]
vals = {v: sorted(float(r[3]) for r in rows if r[0] == v) for v in variants}
ref = variants[0]
def fast(xs):
    return [x for x in xs if x <= min(xs) * 1.04]
def slow(xs):
    return [x for x in xs if x > min(xs) * 1.04]
fr, mr = st.median(fast(vals[ref])), st.median(vals[ref])
print(f"{out}: lighting ms per process; fast = within 4% of the variant's fastest; change vs {ref}")
for v in variants:
    xs = vals[v]
    if not xs:
        print(f"{v:8s} no data"); continue
    f, s = fast(xs), slow(xs)
    sm = f"{st.median(s):.3f} x{len(s)}" if s else "-"
    print(f"{v:8s} median {st.median(xs):.3f} ({(st.median(xs) / mr - 1) * 100:+5.1f}%)  fast {st.median(f):.3f} x{len(f)} ({(st.median(f) / fr - 1) * 100:+5.1f}%)  slow {sm}  all {[round(x, 3) for x in xs]}")
