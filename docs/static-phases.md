# Static nonlinear elasticity phases

Use the normal PolyFEM executable. The default `solver.solve_phase` is
`full`. For a staged solve, start from the same static configuration
(including both hard and soft resources), set `solver.solve_phase` to
`project` and set `output.checkpoint.path` to `checkpoint.h5`.

```sh
PolyFEM_bin -j project.json -o phase_a
PolyFEM_bin -j reduced.json -o phase_b
```

A minimal `reduced.json` beside the phase directories is

```json
{
  "input": {"checkpoint": {"path": "phase_a/checkpoint.h5"}},
  "solver": {"solve_phase": "reduced"}
}
```

Projection uses the standard AL feasibility loop with zero soft weights,
then exports the projected full displacement before any reduced Newton step.
Reduced mode accepts a checkpoint or starts from rest. It checks the
projection and runs the existing reduced solve without falling back to AL.
The original rest mesh, constraints and ordering travel with the checkpoint.
For another reduced solve, change the checkpoint path and supply the entire
`constraints.soft` array with updated weights. JSON merge patches replace
arrays. Use a fresh output directory each time. Keep the same material,
basis, hard constraints and resource names.

Read the last `solver_info` entry in the configured output JSON. Its
`info` includes `solve_phase`, `warm_started`, `al_subsolves`,
`projection_delta_inf`, `hard_residual_inf` and `reduced_iterations`.
Reduced solves also report `converged` and `termination_reason`.
A failed projection or unconverged reduced solve exits unsuccessfully and
does not publish a new checkpoint. Checkpoints store double-precision displacement and, for
JensenAMIPS, ordered Bernstein subdivision paths in
`/checkpoint/state/bernstein_leaf_paths`. Restart rebuilds the leaves and
recertifies them before projection. Older files without paths start from
root elements. Conservative AMIPS without degenerate edges saves live points
and weights as doubles. Newton history is reset on restart.
For a binary input-order export set `output.data.solution` to `solution.bin`
and `output.data.advanced.reorder_nodes` to true. Separate phases do not support homogenization or
lagging. Run `python tests/test_static_phases.py` with h5py and NumPy,
setting `POLYFEM_BIN` if the executable is outside `build/`.
