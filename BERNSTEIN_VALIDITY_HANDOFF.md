# Jensen bound of AMIPS with a Bernstein certificate ("option 2"): handoff notes

What was done, how to switch it on and off, what it gives on the 3D robocat inputs and on
the 2D C1-fitting failures, and what is still open. Written so another person, or another
Claude session, can pick it up.

## TL;DR

- **What it is.** `BernsteinValidityForm` replaces AMIPS by an upper bound computed from the
  Bernstein coefficients of det J on a per-element subdivision tree. Three things come from
  the same coefficients:
  - the energy (the bound), which is finite only if every coefficient is positive;
  - a certificate that no element is inverted anywhere (not only at quadrature points);
  - a closed-form cap on each line-search step that keeps the certificate.
- **One switch.** `solver/advanced/bernstein_validity/enabled` (default `false`). Off, the
  solver is exactly the PR #575 one (elastic form, `check_inversion`, ...). On, the form
  replaces the elastic form; nothing else needs to be set.
- **Works in 2D and 3D**, for simplices of any order (tested with P3 Bernstein triangles
  and tets), including meshes with degenerate corners (`solver/advanced/degenerate_edges`,
  see below).
- **2D C1-fitting failures (22 cases):** polyfem main converges on 0 of them, PR #575 on
  12 (`ConservativeContinuous`) or 21–22 (`ConservativeStatic`, which is not deterministic),
  option 2 on all 22, in at most 42 Newton iterations and 11 s.
- **3D robocat, isolated-surface input (41348 P3 tets):** option 2 converges in 48 Newton
  iterations (3.1 h, peak 30 GB): Laplacian 6071 → 1.06, final check passed.
- **3D robocat warm start (one layer of tets between the frozen box and the Laplacian
  surface):** still stalls (Laplacian 4765 → 2800 in 150 iterations). 7481 of its 9967 tets
  have all 4 corners constrained; the blocking tets have no free corner. That input needs
  remeshing (see Open issues), not a different solver.
- **Option 1** (AMIPS plus a log barrier on the coefficients) and the soft-constraint
  continuation were tried and removed: option 2 did better, and the continuation did not
  address the real issue (the over-constrained layer).

## Using it

```json
"solver": {
  "advanced": {
    "bernstein_validity": {"enabled": true}
  }
}
```

That is a complete setup. While it is on:
- the elastic form (quadrature AMIPS) is disabled, and with it
  `solver/advanced/check_inversion`, which is unused (checked: `ConservativeStatic` and
  `Discrete` give identical runs). Use `"Discrete"` to skip the conservative check's setup;
- the materials must be AMIPS with `power: 1` and `use_rest_pose: true` (an error says so
  otherwise); the material `weight` is honoured;
- `solver/advanced/degenerate_edges` is supported whatever `check_inversion` is (see
  Degenerate corners);
- it is rejected in differentiable mode (no shape derivatives).

Removing the block, or `"enabled": false`, gives the baseline.

### Settings (`solver/advanced/bernstein_validity/...`)

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Replace AMIPS by its Jensen bound (this form). |
| `element_weight` | `"mean"` | `mean`: every element's bound is scaled by the mean rest volume instead of its own, so each element counts as much as one of mean size. This stiffens small elements; it is the fast setting (2–10× fewer iterations in 2D, and it is what made the 3D isolated-surface run converge). `volume`: the element's own volume, so the energy bounds AMIPS itself; slightly better fits, many more iterations. |
| `tau` | `0.1` | Certified step margin: along a step, every coefficient stays ≥ tau × its value at the start. |
| `certify_depth` | `16` | Deepest leaf the initial certification may create (the robocat warm start needs 16: 73 elements need up to 12249 leaves). |
| `max_depth` | `3` | Deepest leaf created by refinement after accepted steps. |
| `rel_tol` | `0.02` | Refinement: split a leaf where the bound exceeds a quadrature estimate of AMIPS by more than rel_tol × the element's energy. |
| `refine` | `true` | Refine after accepted steps. |
| `project_hessian` | `true` | Project each element's Hessian to PSD. |
| `quadrature_order` | `-1` | Quadrature order of the bound's numerators; ≤ 0 means exact on straight elements. |
| `final_check` | `true` | When a solve finishes, cross-check the result with the conservative static check (MiSo, `utils::is_valid`) and log it. |
| `diagnostics` | `false` | Constraint statistics, step-blocking analysis, and CSVs in the working directory (see Diagnostics). |

## How it works

All Bernstein coefficients b of det J on every leaf positive ⇒ det J > 0 everywhere in the
leaf (convex hull property). On a leaf, det J has degree dim·(p − 1) (P3: 4 in 2D,
15 coefficients; 6 in 3D, 84 coefficients), and b is a linear function of det J at the
leaf's lattice points.

- **Energy.** AMIPS = ∫ |F|² det(F)^(−2/dim). With F = J W⁻¹ (W the rest Jacobian) and
  h(y) = y^(−2/dim) convex, Jensen's inequality on the Bernstein partition of unity gives
  AMIPS ≤ Σ_leaves Σ_a Q_a h(b_a), Q_a = ∫_leaf B_a |F|² det(W)^(1 + 2/dim), by quadrature.
  The bound blows up as any coefficient → 0, so it is its own barrier. Gradient and Hessian
  are exact (the Hessian is projected to PSD per element). The bound is tight at rest.
- **Certified step.** Along a direction D, each coefficient is a polynomial of degree dim in
  the step t. The cap is the smallest t in (0, 1] where some coefficient falls to τ times
  its value at t = 0, over all leaves and elements. polysolve's line search applies it
  after its own NaN-free halving and before Armijo.
- **Refinement.** After each accepted step, a leaf splits (into 2^dim children) where the
  bound is loose (`rel_tol`). Children are kept only if certified, so the mesh is never
  un-certified. Nothing is refined during a line search.
- **Initial certification.** At the first `init`, leaves split until certified, down to
  `certify_depth`; if an element can't be certified, the solve stops with an error that
  names it.
- **Derivatives and assembly.** The Hessian takes the derivatives of b as products of
  Bernstein polynomials: d det J / dU = Σ cofactor(J) · ∇φ (degrees dim − 1 and 1 in the
  degree-(p − 1) coefficients), so neither its gradients nor its second derivatives go through
  the lattice points. The gradient alone goes through the lattice (cheaper there). The
  sparsity pattern is built once at `init`, and elements are colored so that no two of a
  color share a node; each color adds its element blocks straight into the matrix values in
  parallel. On bone1 (12k P3 tets, 4 threads, another 4-thread run alongside) a Hessian
  takes 1.4 s instead of 7.8 s, and the whole solve 60 s instead of 201 s, with the same
  iterates; knot1 150 → 45 s, armchair 397 → 140 s, 3_holes 381 → 156 s.

### Degenerate corners (`solver/advanced/degenerate_edges`)

The C1 inputs come with control points collapsed onto element corners in the rest geometry
(each line of the file: a corner and the control point next to it on an incident edge), so
det J = 0 at those corners. The solver identifies each collapsed control point's dofs with
its corner's (`NLProblem::discover_dof_identifications`), so the collapse is exact in every
configuration and det J vanishes there by construction.

- **Structural zeros.** On the one leaf (per level) touching the corner, the coefficient of
  det J at the corner is 0, and with two collapsed control points also the first ring
  around it (the gradient of det J vanishes there too): 1 or 4 coefficients. They are set
  to 0 and left out of the certificate, the step bound and the energy. All the others
  positive gives det J > 0 on the leaf except at the corner (the same notion of validity as
  the PR's degenerate MiSo checks). At setup, the form checks that these coefficients are
  zeros of the rest geometry.
- **Energy.** Jensen over the other coefficients with weights B_a / s, s = sum of their B_a:
  `(sum b_a B_a)^(-a) <= s^(-1-a) sum B_a b_a^(-a)`, a = 2/dim. The corner leaf's quadrature
  weights get the factor s^(-1-a); the integrand stays bounded (det W / s is bounded, and
  so is F, since the displacement collapses with the geometry). Quadrature points are
  interior, so s > 0 there.
- **Guard.** `check_collapse` throws if a collapsed control point's displacement differs
  from its corner's (at init, on every trial step and every accepted step).
- **Loading.** With the option on, the degenerate edges are loaded (and the dofs identified)
  even if `check_inversion` is not conservative. The final MiSo check gets the degenerate
  mesh.
- **Checked** on the bone1 C1 input (12010 P3 tets, 1440 with a degenerate corner: 848 with
  one collapsed control point, 592 with two): structural zeros at rest ≤ 1.3e-14 J0; every
  element certified without subdivision (min b/J0 0.27); the self-test passes on degenerate
  elements of both kinds. Runs on the five 3D C1 inputs are in progress.

## Results

### 2D C1-fitting failures (22 cases, P3 Bernstein triangles, 29–674 elements)

Inputs: `first_try_2d_failures.zip` (not in the repo). Each case has hard (AL) and soft
C1 constraints and AMIPS. One run per case, single-threaded, 300 s limit (600 s for
option 2).

| Run | Converged | Newton iterations (max) | Time (max) |
|---|---|---|---|
| polyfem main, input as given (`check_inversion: Conservative`) | 0 / 22 (15 time out, 6 fail the line search, 1 reaches the 500-iteration limit) | — | — |
| PR #575, `ConservativeContinuous` (the input's `Conservative`) | 12 / 22 (10 time out) | 366 | 248 s |
| PR #575, `ConservativeStatic` | 21 / 22 (1 times out), then 22 / 22 on a rerun | 234 | 21 s |
| **Option 2 (`element_weight: mean`, the default)** | **22 / 22** | **42** | **11 s** |
| Option 2, `element_weight: volume` | 22 / 22 | 155 | 25 s |

- Every option 2 result passes the final check, and meets the hard constraints to 1e-7 or
  better (the AL tolerance).
- Max iterations and time are over the converged cases (all Newton solves of a run,
  AL phase included).
- Fit: soft energies with `volume` match `ConservativeStatic` (e.g. 31.86 vs 31.84, 26.13
  vs 26.13). `mean` is within a few percent on most cases, but higher on a few: 241943
  (1.85 vs 0.22 with C1, 2.04 vs 0.013 without) and 265598 (1.02 vs 0.76).
- `ConservativeStatic` is not deterministic: two byte-identical inputs (45829 and 45835)
  converged on one and timed out on the other, and iteration counts change between runs.
  Option 2 runs are reproducible.

### 3D robocat

| Input | Run | Result |
|---|---|---|
| Isolated surface (41348 tets) | option 2, `mean` | Converged in 48 Newton iterations (relative gradient 7e-5): Laplacian 6071 → 1.06, Jensen AMIPS 3.31 → 6.00, final check passed, smallest min b/J0 1.6e-9. 3.1 h, peak 30 GB. |
| Warm start (9967 tets) | baseline (MiSo static check) | Stalls at iteration 3 (steps 1e-9 to 1e-7). |
| Warm start | option 2, `volume` | 81 iterations (time cap), Laplacian 4692. |
| Warm start | option 2, `mean` | 150 iterations (cap), Laplacian 2801. |

The isolated-surface input has free vertices between the frozen box and the Laplacian
surface: 22 of its 41348 tets have all 4 corners constrained, against 7481 of 9967 in the
warm start.

### Warm start: why it stalls

Run `tools/bernstein_validity/configs/diagnostics.json`, then
`python3 tools/bernstein_validity/fixed_analysis.py <run dir>`.

- The whole outer boundary is Dirichlet (id 1, zero displacement). The Laplacian soft
  constraint acts on an *internal* surface (6959 nodes); the two node sets are disjoint.
- The mesh is essentially one layer of tets between the two: 7481 of 9967 tets have all 4
  corners constrained (frozen or Laplacian), 2100 more have 3.
- At the first Newton step, 523 of the 543 tets with certified step < 0.1 have no free
  corner; every tet with step < 0.01 has 1–2 frozen corners and 2–3 on the Laplacian
  surface. Tets with 3 frozen corners are not the problem (none limits the step).

## Diagnostics

With `diagnostics: true`, in the working directory:
- log: per constraint (Dirichlet, each soft constraint, their union), how many elements
  have 0..dim+1 constrained corners; on each rejected full step, a histogram of per-element
  certified steps with the worst elements and their constraints;
- `bernstein_elements.csv` (first `init`): per element volume/mean, min b/J0, leaves,
  constrained corners and nodes per constraint, and per corner its node, constraint masks
  and rest/current position;
- `bernstein_blocked_<i>.csv`: per-element certified steps of the first 5 blocked line
  searches;
- 2D only: `bernstein_curves_initial.csv` and `bernstein_curves_final.csv`, each element's
  curved boundary (sampled) and min b/J0, at the start and the end of the solve.

**Self-test.** `POLYFEM_BERNSTEIN_SELFTEST=1` checks a few elements at the first `init`
(the worst, moderately distorted and random ones), each moved along a random certified
direction first: the Bernstein form against det J from polyfem's bases, that min b is a
lower bound, gradient and Hessian against finite differences, the certified step against
sampling, and the bound against fine-quadrature AMIPS. Results are in the log; all pass in
2D (a C1-fitting case) and 3D (the warm start). On the two nearly flat warm-start elements
(min b/J0 6e-11 and 7e-8), the finite differences are limited by roundoff: the directional
derivative is ~1e-13 against an energy of ~1e-4, so they agree to 4e-4 at the largest h and
get worse as h shrinks.

## Files

| File | What |
|---|---|
| `src/polyfem/utils/BernsteinDet.{hpp,cpp}` | Simplex Bernstein utilities: degree-n lattice and Vandermonde inverse (det J at lattice points → coefficients), `det_polynomial` (coefficients of det(J + tD) in t), `smallest_root_in_unit_interval`. |
| `src/polyfem/solver/forms/BernsteinValidityForm.{hpp,cpp}` | The form: subdivision trees, certification, energy/gradient/Hessian, certified step, refinement, final check, self-test, diagnostics. |
| `src/polyfem/solver/SolveData.{hpp,cpp}` | `init_forms` takes `solver/advanced/bernstein_validity`; if enabled, builds the form, inserts it before the elastic form (so its `is_step_valid` sees the full step) and disables the elastic form. With `diagnostics`, passes Dirichlet and soft-constraint dofs to the form. |
| `src/polyfem/varforms/NonlinearElasticVarForm.cpp`, `.../diff/DifferentiableNonlinearElasticVarForm.cpp` | Pass the setting; the differentiable path rejects it. With the option on, load `degenerate_edges` whatever `check_inversion` is and pass the corners to the form. |
| `src/polyfem/solver/forms/ElasticForm.{hpp,cpp}` | `load_degenerate_edges(..., force)`: load without a conservative check (for the dof identification and the Bernstein form). |
| `src/polyfem/solver/forms/QuadraticPenaltyForm.hpp` | `penalty_weight()`, `matrix()` accessors for the diagnostics. |
| `src/polyfem/solver/NLProblem.cpp` | The energy trace also writes each form's gradient norm on the free dofs. |
| `src/polyfem/main.cpp` | In a JSON that points at a checkpoint, every other key now patches the checkpoint's configuration (before, only the path was read). |
| `json-specs/input-spec.json` | `/solver/advanced/bernstein_validity/*`. |
| `tools/bernstein_validity/` | Configs, runner, summaries and viewers (below). |

This branch is PR #575 (`federico/convergence-fixes`) with JcDai/polyfem#2
(`separate_energy_log`: static checkpoint loading, per-form energy log, static-check
debugging tools) merged in, plus this work.

## Tools (`tools/bernstein_validity/`)

| Script | Usage |
|---|---|
| `configs/option2.json` | Robocat warm start with option 2 (needs `robocat_warm_start.h5` next to it): `PolyFEM_bin -j option2.json`. |
| `configs/diagnostics.json` | One iteration with `diagnostics: true`, for `fixed_analysis.py` and `make_viewer.py`. |
| `run_cases.py` | Runs a folder of cases (each with `constraints.json`, e.g. the 2D failures) with several variants in parallel, one thread each: `python3 -I run_cases.py <cases> <out> option2,pr575_static --jobs 8`. Variants: `main` (input as given, with `--main-bin`), `pr575_continuous`, `pr575_static`, `option2`, `option2_volume`, `option2_static`. |
| `summarize_cases.py` | `python3 -I summarize_cases.py <out> [variants]`: per variant and case, status, time, iterations, hard-constraint error, energies, final check, min b/J0, smallest step. |
| `make_viewer2d.py` + `viewer2d_template.html` | `python3 -I make_viewer2d.py <out> viewer.html`: standalone page with the results table of every variant and the curved elements of each case at the start and end of each option 2 run, coloured by min b/J0 (zoom, pan, hover, "zoom to worst"; `#case=<name>&variant=<v>&zoom=worst` in the URL). |
| `make_viewer.py` + `viewer_template.html` | 3D: `python3 make_viewer.py <diagnostics run dir> viewer.html --title T [--set blocked\|micro\|frozen3\|nofree]`: WebGL page of the blocking, micro, 3-frozen or no-free-corner tets and the frozen and Laplacian surfaces. |
| `fixed_analysis.py` | `python3 fixed_analysis.py <run dir>`: corner-constraint tables of the blocking elements from the diagnostics CSVs. |
| `summarize.py` | `python3 summarize.py run1/log.txt ...`: first and last energies, step statistics, min b/J0, final status per run. |

## Open issues and next steps

- **Warm-start robocat input.** The layer of tets with no free corner can only follow the
  Laplacian surface through its high-order nodes. Remeshing the layer (free vertices
  between the frozen box and the surface), as the isolated-surface input does, is what
  made 3D converge.
- **Thin elements at convergence.** On the isolated-surface run, min b/J0 kept decreasing
  (1e-6 at iteration 10, 1.6e-9 at the end): certified valid, but some elements are close
  to flat. A larger `tau` or a quality term would keep more margin.
- **`mean` vs `volume`.** `mean` changes the objective (small elements count more). It is
  the default because it is much faster and more robust; switch to `volume` when the fit
  matters more than speed.
- **Performance.** 3D: ~4 min per iteration on 41k P3 tets, ~100k leaves at the end.
  Nothing has been profiled.
- **Degenerate corners.** One per element, with 1 or 2 collapsed control points (what
  `read_degenerate_edges` supports). Near the corner the bound's quadrature is less
  accurate (the s factor); refinement splits that leaf when the bound is loose.
- **Not done.** No unit tests (the self-test is an env-var path); no shape derivatives;
  only AMIPS (power 1, rest pose). Any energy convex in 1/det J would plug into the same
  bound.
