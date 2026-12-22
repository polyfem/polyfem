"""Standalone HTML viewer of the elements that block the line search.

Usage: python3 tools/bernstein_validity/make_viewer.py <run dir> <out.html> [--title T] [--set blocked|micro|frozen3|nofree] [--finding HTML]

The run dir needs bernstein_elements.csv; bernstein_blocked_0.csv (the first blocked line search) is optional.

The CSVs come from a run with solver/advanced/bernstein_validity/diagnostics = true.
Elements are drawn by their corners (straight-sided), at the state the CSV was written
(the initial state of the solve) or at rest.
"""
import argparse
import csv
import json
import os
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("out")
ap.add_argument("--title", default="Elements that block the line search")
ap.add_argument("--set", default="blocked", choices=["blocked", "micro", "frozen3", "nofree"])
ap.add_argument("--finding", default=None, help="HTML for the findings box (default: computed from the blocked line search)")
args = ap.parse_args()
run, out_path, title = args.run, args.out, args.title

rows = list(csv.DictReader(open(f"{run}/bernstein_elements.csv")))
names = [c[: -len("_fixed_vertices")] for c in rows[0] if c.endswith("_fixed_vertices")]
bit = {n: 1 << k for k, n in enumerate(names)}
soft = "Laplacian" if "Laplacian" in names else next(n for n in names if n not in ("dirichlet", "dirichlet_or_soft"))

bpath = f"{run}/bernstein_blocked_0.csv"
blocked = {int(r["element"]): float(r["t"]) for r in csv.DictReader(open(bpath))} if os.path.exists(bpath) else {}

node_index, cur, rest, node_mask = {}, [], [], []
elems, face_flags = [], {}
for r in rows:
    ids = []
    for c in range(4):
        v = int(r[f"v{c}"])
        if v not in node_index:
            node_index[v] = len(cur)
            cur.append([float(r[f"p{a}{c}"]) for a in "xyz"])
            rest.append([float(r[f"r{a}{c}"]) for a in "xyz"])
            node_mask.append(int(r[f"mask{c}"]))
        ids.append(node_index[v])
    elems.append(ids)
    for c in range(4):  # facet opposite corner c, flagged if all its P3 nodes are constrained
        f = tuple(sorted(ids[i] for i in range(4) if i != c))
        face_flags[f] = face_flags.get(f, 0) | int(r[f"fmask{c}"])

n = len(rows)
attr = dict(
    vol=[float(r["volume_over_mean"]) for r in rows],
    minb=[float(r["min_b_over_J0"]) for r in rows],
    leaves=[int(r["leaves"]) for r in rows],
    nd=[int(r["dirichlet_fixed_vertices"]) for r in rows],
    ns=[int(r[f"{soft}_fixed_vertices"]) for r in rows],
    t=[blocked.get(e) for e in range(n)],
)

# surfaces: facets whose P3 nodes are all frozen / all Laplacian-constrained, and the rest of the boundary
faces = Counter()
for ids in elems:
    for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        faces[tuple(sorted(ids[i] for i in f))] += 1
bfaces = [[], [], []]  # frozen, soft, other boundary
for f, k in faces.items():
    m = face_flags.get(f, 0)
    if m & bit["dirichlet"]:
        bfaces[0].extend(f)
    elif m & bit[soft]:
        bfaces[1].extend(f)
    elif k == 1:
        bfaces[2].extend(f)
n_internal_frozen = sum(1 for f, k in faces.items() if k == 2 and face_flags.get(f, 0) & bit["dirichlet"])
n_boundary_soft = sum(1 for f, k in faces.items() if k == 1 and face_flags.get(f, 0) & bit[soft])
print(f"frozen facets inside the mesh: {n_internal_frozen}; Laplacian facets on the boundary: {n_boundary_soft}")

# summary cross-tabs at a few thresholds
def tab(thr):
    sel = [e for e, t in blocked.items() if t < thr]
    union = Counter(attr["nd"][e] + attr["ns"][e] for e in sel)
    return dict(thr=thr, n=len(sel),
                nd=[sum(1 for e in sel if attr["nd"][e] == k) for k in range(5)],
                ns=[sum(1 for e in sel if attr["ns"][e] == k) for k in range(5)],
                nu=[union[k] for k in range(5)])

summary = dict(
    n_elements=n, n_nodes=len(cur),
    all=dict(nd=[sum(1 for x in attr["nd"] if x == k) for k in range(5)],
             nu=[sum(1 for e in range(n) if attr["nd"][e] + attr["ns"][e] == k) for k in range(5)]),
    micro=sum(1 for v in attr["vol"] if v < 1e-6),
    tabs=[tab(t) for t in (1e-1, 1e-2, 1e-3)],
    soft=soft,
)


def rnd(a):
    return [float(f"{x:.9g}") for x in a]


data = dict(
    title=title, cur=rnd([c for p in cur for c in p]), rest=rnd([c for p in rest for c in p]),
    mask=node_mask, bit={"dirichlet": bit["dirichlet"], "soft": bit[soft]},
    elems=[i for e in elems for i in e], attr=attr, bfaces=bfaces, summary=summary,
    default_set=args.set, finding=args.finding, has_blocked=bool(blocked),
)
html = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer_template.html")).read()
html = html.replace("/*TITLE*/", title).replace("/*DATA*/", json.dumps(data, separators=(",", ":")))
open(out_path, "w").write(html)
print("wrote", out_path, f"{len(html) / 1e6:.2f} MB;", n, "elements,", len(cur), "corner nodes,",
      [len(b) // 3 for b in bfaces], "boundary faces (frozen, soft, other);", len(blocked), "blocked")
