"""Summarize polyfem runs: per accepted iteration energy terms, step, min b/J0, wall time."""
import re
import sys
from datetime import datetime

TS = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\]")


def parse(path):
    rows = []
    t0 = None
    step = None
    minb = None
    last_energy = None
    status = []
    for line in open(path, errors="replace"):
        m = TS.match(line)
        if m:
            t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f")
            if t0 is None:
                t0 = t
        if "final_step_size=" in line:
            step = float(re.search(r"final_step_size=([0-9.eE+-]+)", line).group(1))
        mb = re.search(r"min b/J0 = ([0-9.eE+-]+|inf)", line)
        if mb and "iteration" in line:
            minb = float(mb.group(1))
        if "Energy after iteration" in line:
            it = int(re.search(r"iteration (\d+)", line).group(1))
            terms = dict((k, float(v)) for k, v in re.findall(r"(\w+)=([0-9.eE+-]+|nan|inf)", line.split("iteration")[1]))
            if last_energy is not None and it == last_energy:
                continue  # repeated after a strategy change
            last_energy = it
            rows.append(dict(it=it, time=(t - t0).total_seconds(), step=step, minb=minb, **terms))
        if "Solve failed" in line or "exit=" in line or "final static check" in line or "Finished" in line or "converged" in line.lower():
            status.append(re.sub(r"^\[[^]]*\] \[polyfem\] ", "", line.strip())[:200])
    return rows, status


for path in sys.argv[1:]:
    rows, status = parse(path)
    print(f"== {path.split('/')[-2]}: {len(rows)} iterations")
    if rows:
        steps = [r["step"] for r in rows if r["step"] is not None]
        r0, r1 = rows[0], rows[-1]
        keys = [k for k in ("total", "AMIPS", "bernstein_barrier", "jensen_amips", "Laplacian") if k in r1]
        print("   first: " + " ".join(f"{k}={r0.get(k, float('nan')):.6g}" for k in keys))
        print("   last : " + " ".join(f"{k}={r1.get(k, float('nan')):.6g}" for k in keys) + f"  (t={r1['time']:.0f}s)")
        if steps:
            s = sorted(steps)
            print(f"   step: median {s[len(s) // 2]:.3g}, max {s[-1]:.3g}, last 5 {[f'{x:.2g}' for x in steps[-5:]]}")
        mb = [r["minb"] for r in rows if r["minb"] is not None]
        if mb:
            print(f"   min b/J0: last {mb[-1]:.3g}, smallest {min(mb):.3g}")
    for s in status[-4:]:
        print("   " + s)
