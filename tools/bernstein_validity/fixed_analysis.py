"""Join bernstein_elements.csv (fixed vertices per element) with bernstein_blocked_<i>.csv (certified step per element)."""
import csv
import sys
from collections import Counter

d = sys.argv[1]
els = {int(r["element"]): r for r in csv.DictReader(open(f"{d}/bernstein_elements.csv"))}
n = len(els)
cols = [c for c in next(iter(els.values())) if c.endswith("_fixed_vertices")]
print(f"{n} elements")
for c in cols:
    h = Counter(int(r[c]) for r in els.values())
    print(f"  {c}: " + ", ".join(f"{k} fixed: {h[k]}" for k in sorted(h)))
    for k in (3, 4):
        sel = [r for r in els.values() if int(r[c]) >= k]
        if sel:
            v = sorted(float(r["volume_over_mean"]) for r in sel)
            b = sorted(float(r["min_b_over_J0"]) for r in sel)
            print(f"    >= {k} fixed: {len(sel)} elements, volume/mean median {v[len(v)//2]:.3g} min {v[0]:.3g}, min b/J0 median {b[len(b)//2]:.3g} min {b[0]:.3g}")

# all elements: degenerate (micro) elements vs fixed
micro = {e for e, r in els.items() if float(r["volume_over_mean"]) < 1e-6}
for c in cols:
    h = Counter(int(els[e][c]) for e in micro)
    print(f"  micro-elements (volume < 1e-6 mean, {len(micro)}) by {c}: " + ", ".join(f"{k}: {h[k]}" for k in sorted(h)))

i = 0
while True:
    try:
        rows = list(csv.DictReader(open(f"{d}/bernstein_blocked_{i}.csv")))
    except FileNotFoundError:
        break
    print(f"blocked line search {i}: {len(rows)} elements with t < 1")
    for thr in (1e-1, 1e-2, 1e-3, 1e-4):
        sel = [int(r["element"]) for r in rows if float(r["t"]) < thr]
        for c in cols:
            h = Counter(int(els[e][c]) for e in sel)
            print(f"  t < {thr:g}: {len(sel):5d} elements; by {c}: " + ", ".join(f"{k}: {h[k]}" for k in sorted(h)))
    print("  10 worst: " + "; ".join(
        f"{r['element']} t={float(r['t']):.2g} vol/mean={float(els[int(r['element'])]['volume_over_mean']):.2g} "
        + " ".join(f"{c.replace('_fixed_vertices','')}={els[int(r['element'])][c]}" for c in cols) for r in rows[:10]))
    i += 1
