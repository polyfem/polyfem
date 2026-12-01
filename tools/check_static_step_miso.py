#!/usr/bin/env python3
"""Replay a saved cubic tetrahedron pair with PolyFEM's production MISO static check.

Build the helper with: cmake --build build --target polyfem_check_static_step_miso
The script requires Python VTK. It uses the exported samples, which may differ
slightly from the in-memory samples PolyFEM supplied to MISO during the solve.
"""
import argparse
import math
from pathlib import Path
import subprocess

from check_static_step import marked_element, read_element, read_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("accepted", help="Accepted state VTU")
    parser.add_argument("rejected", help="Rejected trial VTU")
    parser.add_argument("--element", type=int, help="Zero-based VTK cell index (default: infer from marker)")
    parser.add_argument("--threshold", type=float, default=0, help="PolyFEM jacobian_threshold")
    parser.add_argument("--max-iter", type=int, default=100_000, help="PolyFEM conservative_max_iter")
    parser.add_argument("--checker", type=Path,
                        default=Path(__file__).resolve().parents[1] / "build" / "polyfem_check_static_step_miso",
                        help="Path to the compiled MISO checker")
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or not 0 < args.max_iter <= 2**32 - 1:
        parser.error("Expected a finite threshold and a positive unsigned 32-bit iteration limit.")
    if not args.checker.is_file():
        parser.error(f"Checker not found at {args.checker}. Build the polyfem_check_static_step_miso target.")
    try:
        rejected_grid = read_grid(args.rejected)
        element = args.element if args.element is not None else marked_element(rejected_grid)
        nodes, rest, rejected = read_element(rejected_grid, element)
        accepted_nodes, accepted_rest, accepted = read_element(read_grid(args.accepted), element)
        if nodes != accepted_nodes or rest != accepted_rest:
            raise ValueError("The accepted and rejected files have different rest points or node order.")
    except (ImportError, ValueError) as exc:
        parser.error(str(exc))

    rows = [f"{args.threshold:.17g} {args.max_iter}"]
    for node, point, start, end in zip(nodes, rest, accepted, rejected):
        lattice = [str(int(3*x)) for x in node[1:]]
        u = [a-b for a, b in zip(start, point)]
        v = [a-b for a, b in zip(end, point)]
        rows.append(" ".join(lattice + [format(float(x), ".17g") for x in (*point, *u, *v)]))

    print(f"Element {element}, static threshold {args.threshold:g}, MISO iteration limit {args.max_iter}", flush=True)
    try:
        return subprocess.run([str(args.checker.resolve())], input="\n".join(rows) + "\n", text=True).returncode
    except OSError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
