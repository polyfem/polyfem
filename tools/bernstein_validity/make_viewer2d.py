"""Standalone HTML viewer of 2D runs: curved elements at the start and end of each solve, coloured by min b/J0.

usage: python3 -I make_viewer2d.py <runs dir> <out.html> [--variants option2,option2_volume]
       [--compare main,pr575_continuous,pr575_static]
       [--title T] [--finding HTML]

<runs dir>/<case>/<variant>/ holds the files of one run (as written by run_cases.py): result.json
({exit, timeout, seconds}), log.txt, and, for runs with solver/advanced/bernstein_validity/diagnostics = true,
bernstein_curves_initial.csv and bernstein_curves_final.csv (written by BernsteinValidityForm in 2D).
--variants are drawn; --compare variants only appear in the table.
"""
import argparse
import base64
import csv
import json
import os
import re
import struct

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def run_summary(d):
    """Status, time and a few numbers of one run, from result.json and log.txt."""
    r = dict(status="missing")
    if not os.path.exists(os.path.join(d, "result.json")):
        return r
    res = json.load(open(os.path.join(d, "result.json")))
    r["seconds"] = res["seconds"]
    # the log file if the run wrote one (stdout repeats it), else stdout
    f = os.path.join(d, "log.txt") if os.path.exists(os.path.join(d, "log.txt")) else os.path.join(d, "stdout.log")
    log = ANSI.sub("", open(f, errors="replace").read()) if os.path.exists(f) else ""
    if f.endswith("log.txt") and os.path.exists(os.path.join(d, "stdout.log")):
        # uncaught exceptions only reach stdout
        log += "\n" + "\n".join(l for l in open(os.path.join(d, "stdout.log"), errors="replace") if "uncaught exception" in l)
    r["iterations"] = sum(int(m) for m in re.findall(r"Finished: .*?\(iters=(\d+)", log))
    errs = re.findall(r"Current error = ([0-9.e+-]+)", log)
    if errs:
        r["hard_error"] = float(errs[-1])
    soft = re.findall(r"Energy after iteration \d+: .*?soft=([0-9.e+-]+)", log)
    if soft:
        r["soft"] = float(soft[-1])
    fc = re.findall(r"final static check \(MiSo\) (\w+)", log)
    if fc:
        r["final_check"] = fc[-1]
    if res["timeout"]:
        r["status"] = "timeout"
    elif res["exit"] == 0 and "Saving json" in log:
        r["status"] = "ok"
    else:
        m = re.findall(r"(?:uncaught exception of type [\w:]+: )(.*)", log)
        r["status"] = "fail"
        r["error"] = (m[-1] if m else f"exit {res['exit']}")[:160]
    return r


def read_curves(path):
    if not os.path.exists(path):
        return None
    minb, vol, xy, ns = [], [], [], None
    for row in csv.DictReader(open(path)):
        minb.append(float(row["min_b_over_J0"]))
        vol.append(float(row["volume_over_mean"]))
        ns = int(row["n_samples"])
        xy.extend(float(v) for v in row["xy"].split())
    return dict(minb=minb, vol=vol, ns=ns, xy=xy)


def f32(a):
    return base64.b64encode(struct.pack(f"<{len(a)}f", *a)).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("out")
    ap.add_argument("--variants", default="option2,option2_volume")
    ap.add_argument("--compare", default="main,pr575_continuous,pr575_static")
    ap.add_argument("--title", default="Option 2 (Jensen bound of AMIPS) on the 2D failure cases")
    ap.add_argument("--finding", default="")
    a = ap.parse_args()
    variants = [v for v in a.variants.split(",") if v]
    compare = [v for v in a.compare.split(",") if v]
    cases = sorted(e.name for e in os.scandir(a.runs) if e.is_dir())

    data = dict(title=a.title, finding=a.finding, variants=variants, compare=compare, cases=[])
    for c in cases:
        entry = dict(name=c, runs={}, geo={})
        for v in compare + variants:
            entry["runs"][v] = run_summary(os.path.join(a.runs, c, v))
        for v in variants:
            d = os.path.join(a.runs, c, v)
            ini, fin = read_curves(os.path.join(d, "bernstein_curves_initial.csv")), read_curves(os.path.join(d, "bernstein_curves_final.csv"))
            if ini is None:
                continue
            if "initial" not in entry["geo"]:  # the initial state is the same for every variant
                entry["geo"]["initial"] = dict(ns=ini["ns"], xy=f32(ini["xy"]), minb=ini["minb"], vol=ini["vol"])
            if fin is not None:
                entry["geo"][v] = dict(ns=fin["ns"], xy=f32(fin["xy"]), minb=fin["minb"], vol=fin["vol"])
        data["cases"].append(entry)

    here = os.path.dirname(os.path.abspath(__file__))
    html = open(os.path.join(here, "viewer2d_template.html")).read()
    html = html.replace("/*TITLE*/", a.title).replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
    open(a.out, "w").write(html)
    n_geo = sum(len(c["geo"]) for c in data["cases"])
    print(f"wrote {a.out} ({len(html) / 1e6:.2f} MB): {len(cases)} cases, {n_geo} drawn states")


if __name__ == "__main__":
    main()
