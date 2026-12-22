"""Run a folder of polyfem cases with several solver variants, in parallel, one thread per run.

usage: python3 -I run_cases.py <cases dir> <out dir> <variant,variant,...> [--bin PolyFEM_bin] [--main-bin PolyFEM_bin]
       [--jobs 8] [--timeout 300] [--only case,case] [--skip-done]

Each case is a folder with constraints.json (paths relative to it), as in the 2D C1 fitting failures.
Each run gets <out>/<case>/<variant>/: run.json (paths absolute), log.txt, stdout.log, stats.json,
solution.txt, result.json ({exit, timeout, seconds}) and, for option 2 runs, the diagnostics CSVs
(bernstein_curves_*.csv in 2D, for make_viewer2d.py).

Variants:
  main               the input as given, run with --main-bin (e.g. a build of polyfem main)
  pr575_continuous   option 2 off, check_inversion ConservativeContinuous (the input's "Conservative")
  pr575_static       option 2 off, check_inversion ConservativeStatic
  option2            material JensenAMIPS (the Jensen bound; defaults: element_weight mean), check_inversion Discrete
  option2_volume     as option2 with element_weight volume (the AMIPS bound itself)
  option2_static     as option2 with check_inversion ConservativeStatic (static check of each accepted step)
  option2_continuous as option2 with check_inversion ConservativeContinuous (continuous check caps each step)
"""
import argparse
import concurrent.futures as cf
import copy
import json
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BIN = os.path.normpath(os.path.join(HERE, "..", "..", "build", "PolyFEM_bin"))


def with_check(c, mode):
    c["solver"].setdefault("advanced", {})["check_inversion"] = mode
    return c


def with_option2(c, check="Discrete", **extra):
    """The Jensen bound: AMIPS materials become JensenAMIPS (power 1 on the rest pose)."""
    with_check(c, check)
    materials = c["materials"] if isinstance(c["materials"], list) else [c["materials"]]
    for m in materials:
        if m.get("type") != "AMIPS" or m.get("power", 1) != 1 or not m.get("use_rest_pose", False):
            raise SystemExit(f"option 2 needs AMIPS with power 1 and use_rest_pose, not {m}")
        m["type"] = "JensenAMIPS"
        m.pop("power", None)
        m.pop("use_rest_pose", None)
    c["solver"]["advanced"]["bernstein_validity"] = {"diagnostics": True, **extra}
    return c


VARIANTS = {
    "main": lambda c: c,
    # the input's "Conservative" capped the step with the continuous check; PR 575 splits it in two
    "pr575_continuous": lambda c: with_check(c, "ConservativeContinuous"),
    "pr575_static": lambda c: with_check(c, "ConservativeStatic"),
    "option2": lambda c: with_option2(c),
    "option2_volume": lambda c: with_option2(c, element_weight="volume"),
    "option2_static": lambda c: with_option2(c, check="ConservativeStatic"),
    "option2_continuous": lambda c: with_option2(c, check="ConservativeContinuous"),
}


def make_config(case_dir, variant):
    c = json.load(open(os.path.join(case_dir, "constraints.json")))
    for g in c["geometry"]:
        g["mesh"] = os.path.join(case_dir, g["mesh"])
    for i, s in enumerate(c.get("constraints", {}).get("soft", [])):
        s["data"] = os.path.join(case_dir, s["data"])
        if variant != "main":  # main has no constraint names
            s.setdefault("name", "soft" if i == 0 else f"soft{i}")
    if "constraints" in c:
        c["constraints"]["hard"] = [os.path.join(case_dir, h) for h in c["constraints"].get("hard", [])]
    c["output"] = {"log": {"path": "log.txt", "level": "debug"}, "data": {"solution": "solution.txt"}, "json": "stats.json"}
    return VARIANTS[variant](copy.deepcopy(c))


def run(case_dir, out_dir, variant, binary, timeout):
    d = os.path.join(out_dir, os.path.basename(case_dir), variant)
    os.makedirs(d, exist_ok=True)
    json.dump(make_config(case_dir, variant), open(os.path.join(d, "run.json"), "w"), indent=1)
    t0 = time.time()
    with open(os.path.join(d, "stdout.log"), "w") as out:
        p = subprocess.Popen([binary, "-j", "run.json", "--max_threads", "1"], cwd=d, stdout=out, stderr=subprocess.STDOUT)
        try:
            code, timed_out = p.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            code, timed_out = None, True
    res = dict(case=os.path.basename(case_dir), variant=variant, exit=code, timeout=timed_out, seconds=round(time.time() - t0, 1))
    json.dump(res, open(os.path.join(d, "result.json"), "w"))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cases")
    ap.add_argument("out")
    ap.add_argument("variants")
    ap.add_argument("--bin", default=DEFAULT_BIN, help="PolyFEM_bin of this branch (default: build/PolyFEM_bin)")
    ap.add_argument("--main-bin", default="", help="PolyFEM_bin for the 'main' variant")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-done", action="store_true", help="skip runs that already have a result.json")
    a = ap.parse_args()
    variants = a.variants.split(",")
    unknown = [v for v in variants if v not in VARIANTS]
    if unknown:
        ap.error(f"unknown variants {unknown}; known: {list(VARIANTS)}")
    if "main" in variants and not a.main_bin:
        ap.error("the 'main' variant needs --main-bin")
    cases = sorted(e.path for e in os.scandir(a.cases) if e.is_dir() and not e.name.startswith((".", "_")))
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if os.path.basename(c) in keep]
    jobs = [(c, v) for v in variants for c in cases]
    if a.skip_done:
        jobs = [(c, v) for c, v in jobs if not os.path.exists(os.path.join(a.out, os.path.basename(c), v, "result.json"))]
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        for r in ex.map(lambda cv: run(cv[0], a.out, cv[1], a.main_bin if cv[1] == "main" else a.bin, a.timeout), jobs):
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
