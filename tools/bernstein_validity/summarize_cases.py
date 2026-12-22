"""Table of the runs written by run_cases.py: per variant, one line per case.

usage: python3 -I summarize_cases.py <runs dir> [variant,variant,...] [--csv out.csv]

Columns: status (ok / fail / timeout), wall time, Newton iterations over all solves, hard-constraint
error after the AL phase, final energies (the elastic term is AMIPS, or jensen_amips with option 2),
the final certificate check and min b/J0 (option 2), and the smallest accepted line-search step.
"""
import csv
import json
import os
import re
import sys

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse(d):
    r = dict(status="missing")
    if not os.path.exists(os.path.join(d, "result.json")):
        return r
    res = json.load(open(os.path.join(d, "result.json")))
    r.update(seconds=res["seconds"])
    log = ANSI.sub("", open(os.path.join(d, "log.txt"), errors="replace").read()) if os.path.exists(os.path.join(d, "log.txt")) else ""
    out = ANSI.sub("", open(os.path.join(d, "stdout.log"), errors="replace").read()) if os.path.exists(os.path.join(d, "stdout.log")) else ""
    iters = [int(m) for m in re.findall(r"Finished: .*?\(iters=(\d+)", log)]
    r["newton_iters"] = sum(iters)
    r["solves"] = len(iters)
    errs = re.findall(r"Current error = ([0-9.e+-]+)", log)
    r["hard_error"] = float(errs[-1]) if errs else None
    en = re.findall(r"Energy after iteration \d+: total=([0-9.e+-]+), (\w+)=([0-9.e+-]+).*?soft=([0-9.e+-]+)", log)
    if en:
        r["total"], r["elastic_name"], r["elastic"], r["soft"] = float(en[-1][0]), en[-1][1], float(en[-1][2]), float(en[-1][3])
    fc = re.findall(r"final static check \(MiSo\) (\w+).*?min b/J0 = ([0-9.e+-]+)", log)
    if fc:
        r["final_check"], r["min_b"] = fc[-1][0], float(fc[-1][1])
    steps = [float(s) for s in re.findall(r"final_step_size=([0-9.e+-]+)", log)]
    if steps:
        r["min_step"] = min(steps)
    if res["timeout"]:
        r["status"] = "timeout"
    elif res["exit"] == 0 and "Saving json" in log + out:
        r["status"] = "ok"
    else:
        m = re.findall(r"(?:terminating due to uncaught exception of type [\w:]+: |\[error\] )(.*)", out + log)
        r["status"] = "fail"
        r["error"] = (m[-1] if m else f"exit {res['exit']}")[:150]
    return r


def main():
    root = sys.argv[1]
    variants = sys.argv[2].split(",") if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None
    csv_out = sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None
    cases = sorted(e.name for e in os.scandir(root) if e.is_dir())
    if variants is None:
        variants = sorted({v.name for c in cases for v in os.scandir(os.path.join(root, c)) if v.is_dir()})
    rows = []
    for c in cases:
        for v in variants:
            rows.append(dict(case=c, variant=v, **parse(os.path.join(root, c, v))))
    for v in variants:
        sel = [r for r in rows if r["variant"] == v]
        n_ok = sum(r["status"] == "ok" for r in sel)
        print(f"== {v}: {n_ok}/{len(sel)} ok")
        for r in sel:
            line = f"  {r['case']:24s} {r['status']:8s} {r.get('seconds', 0):7.1f}s"
            if r["status"] == "ok" or "newton_iters" in r:
                line += f" it {r.get('newton_iters', 0):4d}"
            if r.get("hard_error") is not None:
                line += f" hard_err {r['hard_error']:.1e}"
            if "elastic" in r:
                line += f" {r['elastic_name']} {r['elastic']:.4g} soft {r['soft']:.4g}"
            if "final_check" in r:
                line += f" check {r['final_check']} minb {r['min_b']:.1e}"
            if "min_step" in r:
                line += f" min_step {r['min_step']:.1e}"
            if r.get("error"):
                line += f" | {r['error']}"
            print(line)
    if csv_out:
        keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("case", "variant", "status"), k))
        with open(csv_out, "w", newline="") as f:
            w = csv.DictWriter(f, keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
