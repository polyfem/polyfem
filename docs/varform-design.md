# VarForm Architecture

This document describes how PolyFEM separates the application (`State`) from the
variational formulations (`VarForm`), and what each part owns. The aims are:

- a small and understandable path for forward simulations;
- physics-specific solve and output code inside the VarForms;
- shared FEM, mesh, solver, and assembler code that does not depend on `State`.

## Runtime Routing

`src/polyfem/main.cpp` and `app/app.cpp` are the application boundaries.

1. The input JSON is loaded and command-line overrides are applied.
2. Forward simulations run through `polyfem::State`.
3. `State::init` infers the formulation from the materials and asks
   `VarFormFactory` to create it, rejecting unsupported configurations.
4. Optimizations (an input with `states`) create the differentiable VarForms of
   their states through the same factory.

`VarFormFactory::unsupported_reason` returns the first option that a
formulation does not support, and `check_options` warns about the ones it
ignores. `create` then chooses the class:

| formulation | VarForm |
| --- | --- |
| `Laplacian`, `Helmholtz`, `Electrostatics` | `ScalarVarForm` |
| `LinearElasticity`, `HookeLinearElasticity` | `LinearElasticVarForm`, or a nonlinear elastic form if the input needs one (see below) |
| other elastic materials, `MultiModels`, `MaterialSum` | `NonlinearElasticStaticVarForm`, or `NonlinearElasticTransientVarForm` with a `time` block |
| `Stokes`, `NavierStokes`, `OperatorSplitting` | `StokesVarForm`, `NavierStokesVarForm`, `OperatorSplittingVarForm` |
| `IncompressibleLinearElasticity`, `Bilaplacian` | `IncompressibleElasticVarForm`, `BilaplacianVarForm` |
| `ThermoElasticity`, `GrowthElasticity`, `NavierStokesFSI` | `ThermoElasticVarForm`, `GrowthElasticVarForm`, `NavierStokesFSIVarForm` |

A linear elastic material uses the nonlinear forms with contact, follower or
cavity pressures, file, periodic or zero-mean constraints, a macro displacement
gradient, and, in time-dependent problems, with quasistatic steps, Rayleigh
damping, or viscous damping.

## Ownership Boundaries

### `polyfem::State`

`State` is a thin application facade. It owns:

- validated and defaulted input arguments;
- logger and thread initialization;
- mesh loading from application-facing input formats;
- the selected `VarForm`;
- the high-level `load_mesh()` and `solve()` entry points.

It does not own FE bases, assemblers, solver state, output sampling, mesh, or the
solution.

### `varform::VarForm`

The base class owns what every formulation has:

- the mesh;
- the problem (boundary conditions, right-hand side, exact solution);
- the input arguments, units, output path, statistics, and timings;
- preparation, the common output, checkpoints, and the output-file lifecycle.

It does not own FE spaces, assemblers, or matrices. `build_fe_space` builds an
`FESpace` (bases, orders, node maps, and the geometric mapping, which several
spaces can share) and its `VarFormBoundaryState` for the derived class that owns
them.

### Derived VarForms

Derived VarForms own the physics-specific behavior and all FE spaces. Each has a
primary space, `space_`, with its assemblers, caches, and boundary state; the
forms with more unknowns own one more set for each additional space.

- `ScalarVarForm` owns scalar linear solves.
- `ElasticVarForm` owns the displacement space, and output and initialization
  shared by the elastic forms.
- `LinearElasticVarForm` owns linear static and transient elasticity solves.
- `NonlinearElasticVarForm` owns nonlinear/contact state shared by its static
  and transient subclasses.
- `FluidVarForm` owns the velocity and pressure spaces shared by `StokesVarForm`
  (one linear solve per step) and `NavierStokesVarForm` (one nonlinear solve per
  step).
- `OperatorSplittingVarForm` owns a velocity and a pressure space, and advances
  them with separate advection, diffusion, and projection steps.
- `NavierStokesFSIVarForm` adds the displacement of the fluid mesh to the fluid
  spaces. With a separate solid mesh it also owns a child
  `NonlinearElasticTransientVarForm` for the solid. All blocks are solved in one
  nonlinear problem.
- `IncompressibleElasticVarForm` owns the pressure space of the mixed
  formulation and the mixed assemblers.
- `BilaplacianVarForm` owns the space of the auxiliary variable and the mixed
  assemblers.
- `ThermoElasticVarForm` adds a temperature space to
  `NonlinearElasticVarForm`, with its own problem, mass matrix, and time
  integrator, and solves both fields in one nonlinear problem.
- `GrowthElasticVarForm` adds a growth space to `NonlinearElasticVarForm`. The
  growth is prescribed, or solved in increments of a pseudo-time; there is no
  `time` block.

The classes in `varforms/diff` derive from the scalar, linear elastic, and
nonlinear elastic forms and implement `DifferentiableVarForm`, the interface
that optimizations use. No other form can be differentiated.

Duplicating auxiliary-space bookkeeping in mixed VarForms is intentional, it
keeps assumptions about the number and the meaning of the spaces out of the base
class.

`mesh/MMGRemesh` is a shared mesh utility that is used by the remeshing in optimizations.

## Boundary conditions

`Problem::setup_bc` selects boundary primitives by kind and FE-space ID. Its
DOF overload collects Dirichlet constraints of one FE space. The fluid and
bilaplacian forms use it only for the velocity and for the solution; conditions
that name their pressure or auxiliary space are rejected during initialization.
Its grouped overload returns selected primitives by boundary
tag; cavity selection uses this interface instead of a separate setup function.

`NormalAlignedNeumann` selects follower loads from `pressure_boundary`;
`PressureCavity` selects `pressure_cavity`. The JSON
`normal_aligned_neumann_boundary` remains part of ordinary Neumann assembly.

Only nonlinear elasticity requests follower and cavity loads. Scalar, fluid,
bilaplacian, incompressible-elastic, and operator-splitting forms request their
Dirichlet and Neumann data. These VarForms log and throw during initialization
when follower or cavity loads are configured. The factory still uses these
loads to select nonlinear elasticity where needed.

## Lifecycle

The lifecycle of a forward simulation is:

```text
State::init(args)
  -> validate/default args
  -> select and initialize VarForm

State::load_mesh(...)
  -> construct mesh and obstacles
  -> VarForm::set_geometry(geometry)
  -> VarForm-specific mesh initialization

State::solve(solution)
  -> VarForm::solve(solution)
  -> VarForm::prepare(): spaces, right-hand side, mass matrix
  -> continue from the checkpoint, if there is one
  -> solve static or transient problem

caller
  -> compute_errors(solution)
  -> save_json(solution)
  -> export_data(solution)
```

Preparation is an internal, idempotent lifecycle step. Production callers use
`solve()`, while tests that need prepared FEM data use `VarFormTestAccess`.
`set_args()`, `init()` and `set_geometry()` invalidate prepared data, and derived VarForms clear
their owned solve state during reset.

## Solution Layout

All VarForms expose one `Eigen::MatrixXd` solution.

Single-space forms store only their primary unknowns.

Forms with several spaces store one stacked solution, the primary space first:

| VarForm | blocks |
| --- | --- |
| `FluidVarForm`, `OperatorSplittingVarForm` | velocity, pressure, and the multiplier of the average pressure if no boundary condition fixes the pressure level |
| `NavierStokesFSIVarForm` | velocity, pressure, mesh displacement; with a solid mesh also the solid displacement and the multipliers of the interface conditions; the multiplier of the average pressure, if needed |
| `IncompressibleElasticVarForm` | displacement, pressure |
| `BilaplacianVarForm` | solution, auxiliary variable |
| `ThermoElasticVarForm` | displacement, temperature |
| `GrowthElasticVarForm` | displacement, growth |

Each mixed VarForm is responsible for:

- computing its block sizes;
- expanding primary matrices into the stacked system;
- splitting the stacked solution for solving and output;
- keeping algebraic auxiliary variables out of time integration.

Callers see one solution, while the VarForm owns its block interpretation.

## Checkpoints

A checkpoint stores the input, the mesh, the stacked solution, and the state of
every time integrator. `VarForm::serialize_checkpoint` and
`deserialize_checkpoint` handle the solution; a derived form overrides both to
add the node ordering of its spaces (`write_checkpoint_ordering`), so that a
different numbering of the nodes in the continued simulation is detected, or
corrected if `input/checkpoint/reorder` is set. The primary integrator is stored in
`/checkpoint/state/primary_integrator`; `ThermoElasticVarForm` adds
`temperature_integrator`, and `NavierStokesFSIVarForm` adds
`mesh_motion_integrator` and `solid_integrator`. They are restored with
`restore_checkpoint_integrator`.

## Output Architecture

Output is part of the VarForm lifecycle.
The writer and VarForm are coupled by small data contracts rather than by
writer access to VarForm internals.

### Geometry Contract

`io::OutputSpace` contains only data needed to construct output geometry:

- mesh;
- geometric mapping bases;
- output sampling orders;
- polygon/polyhedron geometry;
- local boundary data;
- optional obstacle and collision geometry;
- optional output point-node information.

It does not contain physics assemblers, FE solution bases, or a `State`.

### Sampling Contract

`io::OutGeometryData` constructs volume, surface, wire, contact, grid, and point
samples. It passes each sample to an `io::OutputFieldFunction`.

`io::OutputSample` describes the sampled locations and their association with
the simulation mesh:

- physical and local coordinates;
- element, primitive, and node IDs where applicable;
- normals;
- sample domain and output-cell count;
- time and time step;
- optional explicitly requested fields.

### Physics Contract

`VarForm::output_fields(sample, solution, options)` returns named
`io::OutputField` values. Each field declares point or cell association.
The writer validates each field's row count against the sample before passing
it to Paraview.

The VarForm owns:

- the meaning of the solution blocks;
- interpolation using its FE spaces;
- physics-specific derived quantities;
- deciding whether an expensive field should be computed;
- compatibility aliases such as `solution` (fluid and growth problems write
  this copy only if `output/paraview/fields` requests it).

The geometry writer owns:

- output mesh construction and sampling;
- Paraview/HDF5/VTM/PVD serialization;
- geometry-only fields such as normals, sidesets, and discretization order.


## Adding a VarForm

A new single-space VarForm should:

1. derive from `VarForm`, `ScalarVarForm`, or `ElasticVarForm` as appropriate;
2. initialize its assembler, mass assembler, and problem;
3. override `solve_problem()`;
4. implement `output_fields()` and `save_json()`;
5. add factory support and routing tests;
6. add representative numerical, output, and restart tests.

A new mixed or multiphysics VarForm should additionally:

1. own each auxiliary FE space and assembler explicitly;
2. define and document the stacked solution layout;
3. split the solution internally for solves and output;
4. define which blocks are time integrated;
5. avoid adding auxiliary-space assumptions to the base `VarForm`.

## Test Strategy

The forms need four complementary kinds of tests:

- routing tests: verify that supported scenes select the intended VarForm and
  unsupported ones are rejected;
- numerical integration tests: verify stored error metrics for representative
  formulations;
- output contract tests: verify field names, associations, dimensions, and
  representative values;
- restart tests: verify every transient VarForm can save and resume its own
  time-integrator state.

## Known Gaps

- The scene `standard/homogenization.json` still fails and is listed in
  `tests/known_issues.txt`.
- Only the scalar and elastic forms can be used in optimizations.
