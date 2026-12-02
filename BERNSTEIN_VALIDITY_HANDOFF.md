# Bernstein validity certificate: handoff notes

Experimental work on getting the robocat warm start (P3 tets, AMIPS + Laplacian soft
constraint) past the line-search stall. These notes say what was done, how to run it,
what was found, and what is still open. They're written so another person, or another
Claude session, can pick it up.

Everything new is under `experiments/` in the JSON and off by default. Existing runs
behave as before.

## TL;DR

- **The problem.** With the MiSo static check, the warm start stalls at iteration 3:
  - the check is inconclusive at element 8067 (depth 27–29) and rejects element 1170;
  - steps are 1e-9 to 1e-7;
  - the Laplacian term goes 4765.3139 → 4765.3100.
- **What was added.** A certificate of det J > 0 built from the Bernstein coefficients of
  det J on a per-element subdivision tree (`BernsteinValidityForm`). It plays two roles:
  - it is part of the energy, either as option 1 (a barrier) or option 2 (a Jensen
    bound of AMIPS);
  - it caps the line-search step at the certified maximum, so every accepted iterate is
    provably valid.
- **Best configuration so far:**
  - option 2 (`mode: jensen`);
  - every element weighted equally (`element_weight: mean`);
  - a continuation on the soft-constraint weight (`experiments/penalty_continuation`).
  - Result: the Laplacian term drops from 4765 to 41 over five stages (110 Newton
    iterations), and to 33 during the sixth (weight ×0.1), with a certified-valid mesh at
    every iterate. Without the continuation, the best run reached 2800 after
    150 iterations.
- **Why the steps were tiny.** Three causes stack up:
  - The Laplacian gradient is about 1e8 times AMIPS's, so Newton heads for the
    Laplacian minimizer alone.
  - 13% of the elements are micro-elements, which get no stiffness under volume weighting.
  - The mesh is essentially one layer of tets between the frozen outer boundary and the
    Laplacian-constrained internal surface: 7481 of 9967 tets have all 4 corners
    constrained.
- **Every strong blocker is a tet with no free corner:** 1–2 frozen corners, the rest on
  the Laplacian surface.
  - Tets with 3 frozen corners are not the problem. There are 2729 of them, they are
    well shaped, and none limits the step below 1e-2.

## Branch layout

This branch is PR #575 (`federico/convergence-fixes`) with
`JcDai/polyfem:separate_energy_log` (JcDai/polyfem#2) merged in, plus one commit with
this work. JcDai/polyfem#2 contributes:
- the static checkpoint loading the repro needs;
- the per-form energy log;
- the static-check debugging tools.

The commit is "Bernstein validity certificate for P3 elements (experimental)".

## Files

| File | What |
|---|---|
| `src/polyfem/utils/BernsteinDet.{hpp,cpp}` | Simplex Bernstein utilities:<br>• degree-n lattice and the Vandermonde inverse that turns det J at the lattice points into Bernstein coefficients (P3 tet: det J has degree 6, 84 coefficients);<br>• `det_polynomial`: the cubic coefficients of det(J + tD);<br>• `smallest_root_in_unit_interval`. |
| `src/polyfem/solver/forms/BernsteinValidityForm.{hpp,cpp}` | The form. Per element:<br>• a subdivision tree whose leaves store a 10×10 de Casteljau matrix acting on the degree-2 Bernstein coefficients of the geometric map and basis gradients;<br>• initial certification (`init`), down to `certify_depth`;<br>• energy, gradient and Hessian for both modes;<br>• `max_step` (certified step) and `is_step_valid`;<br>• refinement after accepted steps (`post_step`), down to `max_depth`;<br>• optional MiSo cross-check in `finish()`;<br>• self-test;<br>• diagnostics. |
| `src/polyfem/solver/SolveData.cpp` | Builds the form from `experiments/bernstein_validity` and inserts it before the elastic form, so its `is_step_valid` sees the full step. Jensen mode disables the elastic form. With `diagnostics`, it passes the Dirichlet dofs and each soft constraint's dofs to the form. |
| `src/polyfem/solver/NLProblem.{hpp,cpp}` | The energy trace also writes each form's gradient norm on the free dofs. `post_step` drives the adaptive kappa. |
| `src/polyfem/solver/forms/ElasticForm.{hpp,cpp}` | `set_quadrature_tree`: barrier mode integrates AMIPS on the certificate's leaves. |
| `src/polyfem/solver/forms/QuadraticPenaltyForm.hpp` | Accessors (`penalty_weight()`, `matrix()`) for the continuation and the diagnostics. |
| `src/polyfem/varforms/NonlinearElasticVarForm.{hpp,cpp}` | `solve_penalty_continuation`: the intermediate solves with scaled soft-constraint weights, run before the regular full-weight solve. |
| `src/polyfem/utils/Experiments.{hpp,cpp}`, `json-specs/input-spec.json` | The settings below. |
| `src/polyfem/main.cpp` | In a JSON that points at a checkpoint, every other key now patches the checkpoint's configuration. Before, only the path was read, so the solver and `experiments` settings were silently ignored. |
| `tools/bernstein_validity/` | Analysis scripts, the viewer and example configs (see below). |

## How it works

All Bernstein coefficients b of det J on every leaf positive ⇒ det J > 0 everywhere in
the element (convex hull property). b is linear in the leaf's det J samples, which are
cubic in the displacement for 3D. So:

- **Certified step.** Along a direction D, each coefficient is a cubic in t. The step
  cap is the smallest t in (0, 1] where some coefficient falls to τ times its value at
  t = 0 (`tau`, default 0.1), minimised over leaves and elements. The line search runs
  in this order:
  1. polysolve's own halving until every form accepts;
  2. the cap;
  3. Armijo.
- **Option 1, `mode: barrier`.** Quadrature AMIPS plus the IPC clamped log barrier on
  b/J0. It is active below `s_hat`. Weight: κ · element weight · leaf weight.
- **Option 2, `mode: jensen`.** AMIPS is replaced by the Jensen upper bound
  ‖F‖² det W^{5/3} Σ_α B_α b_α^{-2/3}, computed per leaf. The elastic form is disabled and
  kept only to report the true AMIPS. The bound blows up as any coefficient → 0, so it
  is itself the barrier.
- **Refinement.** After accepted steps, leaves split where the bound is loose:
  - option 1: min b < ŝ·J0 and min b ≤ ½ of the smallest lattice value;
  - option 2: bound − quadrature > `rel_tol` × the element energy.

  Children are kept only if certified, so the mesh is never un-certified.
- **`element_weight: mean`.** Weights every element by the mean rest volume instead of
  its own. With volume weighting, the 1313 micro-elements (rest volume < 1e-6 of the
  mean, down to 1e-16) have no stiffness. The Newton direction then moves their nodes
  about 1000 times their size, and they block the step. With equal weights, their
  stiffness scales like 1/h², so they resist.
- **`penalty_continuation`.** Every `QuadraticPenaltyForm` weight is multiplied by
  `initial_scale`, then `initial_scale·factor`, and so on, while it stays below 1. Each
  stage is a full `solve_reduced`, capped at `max_iterations`, and stops at
  `rel_grad_norm_tol` relative to the stage's first gradient. Then the regular solve
  runs at full weight with `solver/nonlinear` settings. The final MiSo check runs only
  after the final solve.

### Settings (`experiments/...`)

| Key | Default | Meaning |
|---|---|---|
| `bernstein_validity/enabled` | `false` | Enable the certificate form. |
| `bernstein_validity/mode` | `"barrier"` | `barrier` (option 1) or `jensen` (option 2), see above. |
| `bernstein_validity/kappa` | `1` | Barrier stiffness (barrier mode). |
| `bernstein_validity/s_hat` | `0.1` | Barrier activation threshold on b/J0, where J0 is the element's mean rest det J. |
| `bernstein_validity/tau` | `0.1` | Certified step margin. |
| `bernstein_validity/max_depth` | `3` | Deepest leaf created by refinement after accepted steps. |
| `bernstein_validity/certify_depth` | `5` | Deepest leaf the initial certification may create. **The robocat warm start needs 16:** 73 elements need up to 12249 leaves. |
| `bernstein_validity/rough_ratio` | `0` | Barrier mode: split leaves whose det F range at the lattice exceeds this. 0 disables. |
| `bernstein_validity/rel_tol` | `0.02` | Jensen mode: refinement tolerance on the bound's gap. |
| `bernstein_validity/refine` | `true` | Refine after accepted steps. |
| `bernstein_validity/project_hessian` | `true` | Project each element's Hessian to PSD. |
| `bernstein_validity/quadrature_order` | `-1` | Jensen mode: quadrature order of the numerators. ≤ 0 means exact on straight elements. |
| `bernstein_validity/sync_elastic_quadrature` | `true` | Barrier mode: integrate AMIPS on the certificate's leaves. |
| `bernstein_validity/final_check` | `true` | MiSo static check on the result when the solve finishes normally. |
| `bernstein_validity/adaptive_kappa` | `false` | Barrier mode: IPC-style kappa. The initial value comes from gradient balancing, and kappa doubles while min b/J0 < `kappa_threshold` keeps decreasing. Up to `kappa_max` (1e16). |
| `bernstein_validity/leaf_weight` | `"volume"` | Barrier mode: `volume` (leaf volume fraction) or `uniform`. |
| `bernstein_validity/element_weight` | `"volume"` | `volume` or `mean`. **Use `mean`.** |
| `bernstein_validity/diagnostics` | `false` | Constraint statistics, step-blocking analysis, and CSVs in the working directory (see Diagnostics). |
| `penalty_continuation/enabled` | `false` | Turn the continuation on. |
| `penalty_continuation/initial_scale` | `1e-6` | Penalty scale of the first stage. |
| `penalty_continuation/factor` | `10` | Scale increase between stages. |
| `penalty_continuation/max_iterations` | `50` | Newton iterations per intermediate stage. |
| `penalty_continuation/rel_grad_norm_tol` | `1e-3` | Relative gradient tolerance of the intermediate stages. |

Always use `solver/advanced/check_inversion: "Discrete"` with the certificate. It replaces
the MiSo check inside the loop.

## Running the repro

```sh
mkdir build && cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j PolyFEM_bin
# The warm start is robocat_warm_start.h5 from warm_start_input.zip (not in the repo).
mkdir run && cd run && ln -s /path/to/robocat_warm_start.h5 .
cp ../../tools/bernstein_validity/configs/option2_equal_weights_continuation.json checkpoint.json
../PolyFEM_bin -j checkpoint.json --max_threads 16
```

| Config (`tools/bernstein_validity/configs/`) | What |
|---|---|
| `option2_equal_weights_continuation.json` | Current best: Jensen + equal weights + continuation. |
| `option2_equal_weights.json` | The same, without the continuation. |
| `option1_barrier.json` | Option 1, κ = 1e8. |
| `diagnostics.json` | One iteration with `diagnostics: true`: CSVs for the scripts and the viewer. |

The original `checkpoint.json` from the zip runs the unchanged solver (the baseline that
stalls).

Useful log lines (`log.txt`, debug level):
- `Penalty continuation ...`: per stage, the penalty value at full weight, the other
  forms, and min b/J0.
- `Energy after iteration N: total=... jensen_amips=... Laplacian=...`: per-form values,
  at the stage's scaled weight.
- `Bernstein validity: iteration N: split ... leaves ..., min b/J0 = ...`: refinement and
  the smallest coefficient.
- `final_step_size=` in the line-search lines: the accepted step.
- `Bernstein validity: step blocked; ...`: with diagnostics only. Histogram of per-element
  certified steps along the full Newton step, with the worst elements.

Iterations cost about 7–13 s with 16 threads. The initial certification takes about 0.1 s.
A run that hits `solver/nonlinear/max_iterations` ends with "Solve failed: Reached
iteration limit". That is the cap, not a stall, and it still writes `last_accepted.*`.

**Self-test.** `POLYFEM_BERNSTEIN_SELFTEST=1` checks 8 elements at the first `init`
(the worst, moderate and random ones):
- the Bernstein form against det J from polyfem's bases;
- that min b is a lower bound;
- gradient and Hessian against finite differences;
- the certified step against sampling;
- in Jensen mode, the bound against fine-quadrature AMIPS.

The results are in the log.

## Results (robocat warm start, Laplacian term at full weight)

| Run | Iterations | Laplacian |
|---|---|---|
| Baseline (MiSo static check) | fails at 3 | 4765.31 |
| Option 1, report settings (κ = 1, s_hat = 0.1) | 69 (time cap) | 4747.0 |
| Option 1, κ = 1e8 | 234 (cap) | 3854.9 |
| Option 2, report settings | 81 (cap) | 4691.9 |
| Option 2, `element_weight: mean` | 150 (cap) | 2800.7 |
| Option 2, mean weights + continuation | 110 over stages 1–5, then stage 6 | 41.0 after stage 5, 33.3 in stage 6 (iteration 31) |

Continuation stages (scale of the penalty weights → Laplacian at full weight, Jensen AMIPS,
min b/J0):

| Stage | Penalty scale | Newton iterations | Time | Laplacian (full weight) | Jensen AMIPS | min b/J0 |
|---|---|---|---|---|---|---|
| start | — | — | — | 4765.3 | 0.765 | 6.3e-11 |
| 1 | 1e-6 | 48 | 324 s | 2220.4 | 0.691 | 7.9e-3 |
| 2 | 1e-5 | 4 | 32 s | 727.7 | 0.696 | 3.6e-3 |
| 3 | 1e-4 | 7 | 62 s | 218.4 | 0.710 | 1.5e-4 |
| 4 | 1e-3 | 12 | 117 s | 81.3 | 0.751 | 8.1e-6 |
| 5 | 1e-2 | 39 | 495 s | 41.0 | 0.866 | 3.1e-7 |
| 6 | 1e-1 | (running) | | 33.3 at iteration 31 | 1.045 | |
| final | 1 | (pending) | | | | |

Every stage except the last two ended on the relative-gradient tolerance, well before
the 50-iteration cap.

The small first scale matters. A test starting at 1e-2 with 3 iterations per stage
reached only 4390.

The first stage repairs the degenerate elements: min b/J0 goes from 6e-11 to 8e-3,
because with the Laplacian weak the equal-weight Jensen term dominates. The later
stages trade that margin back as the Laplacian pulls the internal surface. Steps in
the continuation are 0.03–1, against 1e-5 to 1e-2 without it.

## Diagnosis: what blocks the steps

Run `configs/diagnostics.json`, then `python3 tools/bernstein_validity/fixed_analysis.py <run dir>`.

**Constraints.**
- The whole outer boundary is Dirichlet: id 1, zero displacement, 12136 P3 nodes,
  2698 facets.
- The Laplacian soft constraint acts on an *internal* surface: 6959 nodes, 1478 facets
  whose 10 nodes are all constrained.
- The two node sets are disjoint.
- The `fitting` soft constraint has weight 0.

**Mesh structure.**
- 7481 of 9967 tets have all 4 corners constrained (frozen or Laplacian), and 2100 more
  have 3. The free dofs are mostly P3 edge, face and interior nodes.
- 2729 tets have 3+ frozen corners. They are well shaped: median min b/J0 0.98,
  volume/mean 1.4.
- None of the 1313 micro-elements touches the frozen boundary; 977 of them have 3+
  corners on the Laplacian surface.

**Blockers at the first Newton step** (option 2, mean weights):

| Certified step | Elements | Frozen corners (0/1/2/3/4) | Laplacian corners | Constrained corners (either) |
|---|---|---|---|---|
| t < 0.1 | 543 | 8 / 269 / 193 / 73 / 0 | 5 / 75 / 204 / 259 / 0 | 523 with all 4 |
| t < 0.01 | 4 | 0 / 3 / 1 / 0 / 0 | 0 / 0 / 1 / 3 / 0 | all 4 |
| t < 1e-3 | 1 (element 1176) | 1 frozen | 3 Laplacian | all 4 |

- Element 1176 has t = 1.9e-5 and volume/mean 0.0019.
  - It has one frozen corner and three corners on the Laplacian surface.
  - 7 of its nodes are Laplacian-constrained: 3 corners and 2 edges. So its 3-corner
    triangle is not a surface facet: it spans across a fold of the surface.
- The worst few (1176, 3164, 1094) sit together near (0.63, 0.82, 0.26).
- 7308 and 5777 sit near (0.33, 0.16, 0.16).

**Viewer.**

```sh
python3 tools/bernstein_validity/make_viewer.py <diagnostics run dir> viewer.html "title"
```

This writes a standalone WebGL page (no external scripts):
- blocking, micro, 3-frozen and no-free-corner tets, colored by certified step;
- the frozen and Laplacian surfaces;
- hover details, and click or double-click to zoom;
- the most-blocking table.

## Open issues and next steps

- **Pending: the full-weight solve after the continuation.** Stage 6 and the final solve
  were still running when this was written. Check whether the final solve keeps
  improving, or stalls again on the elements with no free corner.
- **The layer is the bottleneck.** With the outer boundary frozen and most tets
  spanning from it to the Laplacian surface, the surface can only move as far as those
  tets can shear or compress. Their corners are all prescribed, so only the high-order
  nodes adapt. Options to try:
  - add free vertices to the layer (refine, or insert a vertex in tets with no free
    corner);
  - let the outer boundary slide or relax;
  - accept a Laplacian residual: it's a soft constraint, and the continuation shows how
    much is reachable at each weight.
- **min b/J0 decreases stage after stage** (8e-3 → 4e-3 → 1e-4 → 8e-6 → 3e-7). Late
  stages approach degeneracy, and the certified steps shrink with it. A larger `tau`,
  or stopping the continuation at a weight where the mesh stays healthy, may be better
  than forcing full weight.
- **Objective.** AMIPS is arbitrary here. Any quality energy with a barrier at det J = 0
  plugs into the same certificate:
  - option 2's bound works for any energy that is convex in 1/det;
  - option 1 works with any energy.
- **Performance.** There are about 12k–16k leaves. Nothing has been profiled or
  optimised.
- **Not done.**
  - No unit tests: the self-test is an env-var path.
  - Option 1's adaptive kappa never left 1, because the barrier and Laplacian gradients
    are nearly orthogonal.
  - The final MiSo cross-check only runs when a solve finishes normally, so it hasn't run
    on the capped runs.
  - The 2D code paths exist but have never been run.

## Scripts (`tools/bernstein_validity/`)

| Script | Usage |
|---|---|
| `summarize.py` | `python3 summarize.py run1/log.txt run2/log.txt ...`: per-run first and last energies, step statistics, min b/J0, final status. |
| `fixed_analysis.py` | `python3 fixed_analysis.py <run dir>`: joins `bernstein_elements.csv` and `bernstein_blocked_<i>.csv` (diagnostics) into the corner-constraint tables above. |
| `make_viewer.py` + `viewer_template.html` | The viewer above. |

CSV columns of `bernstein_elements.csv`, written once at the first `init`:
- per element: volume over mean, min b/J0, leaves, and per constraint the fixed corners
  and fixed nodes;
- per corner: the global node `v`, the constraint bit mask (`mask`), the bit mask of the
  constraints that fix the whole opposite facet (`fmask`), and the rest (`r*`) and
  current (`p*`) positions.

The bit order follows the column order: dirichlet, then the soft constraints, then
`dirichlet_or_soft`.
