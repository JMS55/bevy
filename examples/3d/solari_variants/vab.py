"""Interleaved A/B of Solari experiment variants inside one running app.

usage: python -I vab.py <csv> <name> <cycles> <windows_per_phase> <shot_dir> <variant>...

Talks to the perf harness (examples/3d/perf_harness.rs) through three files next to this script:
perf/variant.txt (PERF_VARIANT_FILE), perf/label.txt (PERF_LABEL_FILE), perf/shot.txt
(PERF_SHOT_REQUEST). Variant specs are `SolariExperiment` strings (bevy_solari::experiment), e.g.
"" or "default" for the baseline, "anyhit,ch".

1. Prime: switch to each variant once and wait until it renders (compiles its pipelines), then
   screenshot it. A variant that never renders is reported as FAILED (check the app log).
2. Measure: `cycles` rounds over all variants, `windows_per_phase` + 1 windows each, the first
   window of each phase discarded (it straddles the switch).
3. Print medians per variant vs the first variant, and the mean |diff|/255 of each screenshot vs
   the first variant's.
"""
import csv
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.join(HERE, "perf")
os.makedirs(PERF, exist_ok=True)
VARIANT = os.path.join(PERF, "variant.txt")
LABEL = os.path.join(PERF, "label.txt")
SHOT = os.path.join(PERF, "shot.txt")

csvp, name, cycles, per, shot_dir = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
variants = sys.argv[6:]
LIGHTING = "solari_lighting/lighting/elapsed_gpu"
SPANS = [LIGHTING, "solari_lighting/world_cache/elapsed_gpu", "solari_lighting/presample_light_tiles/elapsed_gpu"]


def rows(label):
    if not os.path.exists(csvp):
        return []
    with open(csvp, newline="") as f:
        return [r for r in csv.reader(f) if len(r) >= 3 and r[0] == label]


def write(path, text):
    with open(path, "w") as f:
        f.write(text)


def wait_rows(label, count, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if sum(1 for r in rows(label) if r[1].endswith(LIGHTING)) >= count:
            return True
        time.sleep(0.5)
    return False


failed = set()
shots = {}
for i, v in enumerate(variants):
    write(VARIANT, v)
    write(LABEL, f"{name}_prime{i}")
    if not wait_rows(f"{name}_prime{i}", 2, 120):
        print(f"FAILED to render: variant {i} {v!r}")
        failed.add(i)
        continue
    shot = os.path.join(shot_dir, f"{name}_v{i}.png")
    if os.path.exists(shot):
        os.remove(shot)
    write(SHOT, shot)
    time.sleep(2.0)
    shots[i] = shot

live = [i for i in range(len(variants)) if i not in failed]
for c in range(cycles):
    for i in live:
        label = f"{name}_v{i}_c{c}"
        write(VARIANT, variants[i])
        write(LABEL, label)
        if not wait_rows(label, per + 1, 120):
            print(f"timeout in {label}")
write(LABEL, f"{name}_after")


def collect(i, span):
    vals = []
    for c in range(cycles):
        vals += [float(r[2]) for r in rows(f"{name}_v{i}_c{c}") if r[1].endswith(span)][1:]
    return vals


def image_diff(a, b):
    try:
        from PIL import Image, ImageChops, ImageStat
    except ImportError:
        return None
    if not (os.path.exists(a) and os.path.exists(b)):
        return None
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    if ia.size != ib.size:
        return None
    diff = ImageStat.Stat(ImageChops.difference(ia, ib)).mean
    mean_a, mean_b = ImageStat.Stat(ia).mean, ImageStat.Stat(ib).mean
    return sum(diff) / 3, sum(mean_b) / max(sum(mean_a), 1e-9)


base = live[0] if live else None
print(f"\n{name}: medians in ms, n = windows; image vs variant {base} (mean |diff|/255, brightness ratio)")
print(f"{'variant':40s} {'lighting':>18s} {'world_cache':>18s} {'total':>8s} {'image':>16s}")
base_meds = {}
for i in live:
    meds = {}
    for span in SPANS:
        vals = collect(i, span)
        meds[span] = st.median(vals) if vals else float("nan")
    if i == base:
        base_meds = meds
    total = sum(meds.values())
    base_total = sum(base_meds.values())

    def fmt(span):
        m, b = meds[span], base_meds[span]
        return f"{m:7.3f} ({(m / b - 1) * 100:+5.1f}%)"

    img = image_diff(shots.get(base, ""), shots.get(i, ""))
    img_s = f"{img[0]:5.2f} x{img[1]:.3f}" if img else "-"
    print(f"{(variants[i] or 'default')[:40]:40s} {fmt(LIGHTING):>18s} {fmt(SPANS[1]):>18s} {(total / base_total - 1) * 100:+7.1f}% {img_s:>16s}")
for i in sorted(failed):
    print(f"{(variants[i] or 'default')[:40]:40s} FAILED")
