"""N-way interleaved hot-reload A/B: rotate through variant file sets in one running app.

usage: python abn.py <csv> <name> <cycles> <windows_per_phase> <checkout_root> <wg84_marker> <variant>...
Each <variant> is a directory under variants/ whose files mirror paths in the checkout. A variant that
contains a file named WG84 also creates <wg84_marker> (the bench build then dispatches 8x4 groups).
Cycle i visits the variants starting at offset i (rotation), so no variant always follows the same one.
The first window of each phase is discarded (it straddles the reload). Prints medians per variant and
each variant against the first one, with a paired per-cycle spread.
"""
import csv, os, shutil, statistics as st, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
LABEL = os.path.join(HERE, "perf", "label.txt")
csvp, name, cycles, per, root, marker = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
variants = sys.argv[7:]
LIGHTING = "solari_lighting/lighting/elapsed_gpu"
# Windows discarded at the start of each phase (reload + recompile of every Solari pipeline)
DISCARD = 2


def rows(label):
    if not os.path.exists(csvp):
        return []
    with open(csvp) as f:
        return [r for r in csv.reader(f) if r and r[0] == label]


def install(v):
    vdir = os.path.join(HERE, "variants", v)
    srcs = [os.path.join(dp, fn) for dp, _, fs in os.walk(vdir) for fn in fs if fn != "WG84"]
    # Imported modules first, the files that import them last, so fewer reloads see a half-installed set
    srcs.sort(key=lambda p: (os.path.basename(p) in ("initial_path.wesl", "no_restir.wesl"), p))
    for src in srcs:
        for attempt in range(20):  # the file can be briefly locked (watcher, antivirus)
            try:
                shutil.copyfile(src, os.path.join(root, os.path.relpath(src, vdir)))
                break
            except OSError:
                time.sleep(0.25)
        time.sleep(0.05)
    # A pipeline that failed on a half-installed set isn't always recompiled once the set is complete
    # (seen as a variant measuring ~10% too fast), so rewrite every Solari shader: every pipeline then
    # recompiles from the final files
    time.sleep(1.0)
    solari = os.path.join(root, "crates", "bevy_solari", "src")
    for dp, _, fs in os.walk(solari):
        for fn in fs:
            if fn.endswith(".wesl"):
                path = os.path.join(dp, fn)
                with open(path, "rb") as f:
                    data = f.read()
                for attempt in range(20):
                    try:
                        with open(path, "wb") as f:
                            f.write(data)
                        break
                    except OSError:
                        time.sleep(0.25)
    if os.path.exists(os.path.join(vdir, "WG84")):
        open(marker, "w").close()
    elif os.path.exists(marker):
        os.remove(marker)


def phase(label, v):
    install(v)
    with open(LABEL, "w") as f:
        f.write(label)
    t0 = time.time()
    while time.time() - t0 < 300:
        if sum(1 for r in rows(label) if r[1].endswith(LIGHTING)) >= per + DISCARD:
            return
        time.sleep(1)
    print("timeout in", label, flush=True)


for i in range(cycles):
    order = variants[i % len(variants):] + variants[:i % len(variants)]
    for v in order:
        phase(f"{name}_{v}_{i}", v)
    print(f"cycle {i} done", flush=True)
install(variants[0])
with open(LABEL, "w") as f:
    f.write(f"{name}_after")


def window_vals(v, i, span):
    return [float(r[2]) for r in rows(f"{name}_{v}_{i}") if r[1].endswith(span)][DISCARD:]


def total_windows(v, i):
    rs = [r for r in rows(f"{name}_{v}_{i}") if r[1].startswith("render/solari_lighting/") and r[1].endswith("/elapsed_gpu")]
    spans = sorted(set(r[1] for r in rs))
    per_span = {sp: [float(r[2]) for r in rs if r[1] == sp][DISCARD:] for sp in spans}
    n = min(len(x) for x in per_span.values()) if per_span else 0
    return [sum(per_span[sp][k] for sp in spans) for k in range(n)]


spans = [("lighting", LIGHTING), ("world_cache", "solari_lighting/world_cache/elapsed_gpu"), ("dlss_rr", "dlss_ray_reconstruction/elapsed_gpu")]
ref = variants[0]
print(f"\n{name}: {cycles} cycles x {per} windows, medians in ms, change vs {ref}; [min..max] of per-cycle paired change")
print(f"{'variant':10s} {'lighting':>22s} {'cycle spread':>18s} {'world_cache':>16s} {'solari total':>18s}")
for v in variants:
    out = [f"{v:10s}"]
    l_ref = [x for i in range(cycles) for x in window_vals(ref, i, LIGHTING)]
    l_v = [x for i in range(cycles) for x in window_vals(v, i, LIGHTING)]
    m_ref, m_v = st.median(l_ref), st.median(l_v)
    paired = []
    for i in range(cycles):
        a, b = window_vals(ref, i, LIGHTING), window_vals(v, i, LIGHTING)
        if a and b:
            paired.append((st.median(b) / st.median(a) - 1) * 100)
    out.append(f"{m_v:8.3f} ({(m_v / m_ref - 1) * 100:+6.1f}%)")
    out.append(f"[{min(paired):+5.1f}..{max(paired):+5.1f}]" if paired else "")
    wc_ref = [x for i in range(cycles) for x in window_vals(ref, i, spans[1][1])]
    wc_v = [x for i in range(cycles) for x in window_vals(v, i, spans[1][1])]
    if wc_ref and wc_v:
        out.append(f"{st.median(wc_v):7.3f} ({(st.median(wc_v) / st.median(wc_ref) - 1) * 100:+5.1f}%)")
    t_ref = [x for i in range(cycles) for x in total_windows(ref, i)]
    t_v = [x for i in range(cycles) for x in total_windows(v, i)]
    if t_ref and t_v:
        out.append(f"{st.median(t_v):8.3f} ({(st.median(t_v) / st.median(t_ref) - 1) * 100:+5.1f}%)")
    print("  ".join(out))
