"""Convert the input files of PolyFEM before June 2022 (version 1) to the current format."""

import argparse
import json
import math
import os

LINE_SEARCHES = {"armijo": "Armijo", "armijo_alt": "Armijo",
                 "bisection": "Backtracking", "backtracking": "Backtracking"}
NONLINEAR_SOLVERS = {"newton": "Newton", "lbfgs": "L-BFGS", "l-bfgs": "L-BFGS"}
TIME_INTEGRATORS = {"implict_euler": "ImplicitEuler", "implict_newmark": "ImplicitNewmark"}

SELECTION_ENTRIES = ["id", "axis", "position", "relative", "normal", "point",
                     "center", "radius", "box"]


def copy_entry(key, f, t):
    rename_entry(key, f, key, t)


def rename_entry(key, f, key2, t):
    if f.get(key) is not None:
        t[key2] = f[key]


def not_converted(key, f, reason):
    if f.get(key):
        print(f"Warning: {key} is not converted, {reason}")


def merge_patch(target, patch):
    """Apply a JSON merge patch (RFC 7396), like the old handling of default_params."""
    for key, val in patch.items():
        if val is None:
            target.pop(key, None)
        elif isinstance(val, dict) and isinstance(target.get(key), dict):
            merge_patch(target[key], val)
        else:
            target[key] = val
    return target


def remove_empty(val):
    """Remove the empty objects and lists that are entries of an object."""
    if isinstance(val, dict):
        for key in list(val):
            remove_empty(val[key])
            if isinstance(val[key], (dict, list)) and len(val[key]) == 0:
                del val[key]
    elif isinstance(val, list):
        for entry in val:
            remove_empty(entry)


def convert_selection(old):
    n = {}
    for entry in SELECTION_ENTRIES:
        copy_entry(entry, old, n)
    # A plane without a point was given by its distance from the origin
    if "normal" in n and "point" not in n:
        norm = math.sqrt(sum(x * x for x in n["normal"]))
        n["point"] = [x / norm * old.get("offset", 0) for x in n["normal"]]
    return n


def convert_material(name, old):
    n = {"type": name}
    for key in ["id", "lambda", "mu", "k", "elasticity_tensor", "E", "nu", "rho",
                "alphas", "mus", "Ds", "viscosity"]:
        copy_entry(key, old, n)
    rename_entry("young", old, "E", n)
    rename_entry("poisson", old, "nu", n)
    rename_entry("density", old, "rho", n)
    return n


def convert_geometry(old, j):
    j["geometry"] = []
    is_single_mesh = bool(old.get("mesh"))
    for o in [{"mesh": old["mesh"]}] if is_single_mesh else old.get("meshes") or []:
        n = {}
        copy_entry("type", o, n)
        copy_entry("mesh", o, n)
        copy_entry("enabled", o, n)
        n["transformation"] = convert_transformation(o)
        rename_entry("body_id", o, "volume_selection", n)
        rename_entry("boundary_id", o, "surface_selection", n)
        copy_entry("n_refs", old, n)

        n["advanced"] = {}
        rename_entry("refinenemt_location", old, "refinement_location", n["advanced"])
        copy_entry("refinement_location", old, n["advanced"])
        if is_single_mesh:
            n["advanced"]["normalize_mesh"] = old.get("normalize_mesh", True)
        j["geometry"].append(n)

    if not is_single_mesh and j["geometry"] and old.get("normalize_mesh", True):
        print("Warning: normalize_mesh is not converted, it was applied to the union of all meshes")
    not_converted("force_linear_geometry", old, "it is not available anymore")
    if old.get("min_component", -1) != -1:
        not_converted("min_component", old, "it is not available anymore")
    not_converted("bc_tag", old, "set surface_selection to a file with one line per boundary primitive: "
                  "its id followed by its vertices")

    for i, o in enumerate(old.get("obstacles") or []):
        n = {}
        copy_entry("type", o, n)
        copy_entry("mesh", o, n)
        n["is_obstacle"] = True
        copy_entry("enabled", o, n)
        if n.get("type") == "plane":
            n["point"] = o.get("position", [0, 0, 0])
            n["normal"] = o.get("normal", [0, 1, 0])
        elif n.get("type") == "ground":
            n["height"] = o.get("height", 0)
        else:
            n["transformation"] = convert_transformation(o)
            if "displacement" in o:
                n["surface_selection"] = 1000 + i
                j["boundary_conditions"].setdefault("obstacle_displacements", []).append({
                    "id": 1000 + i,
                    "value": o["displacement"]
                })
                not_converted("interpolation", o, "see boundary_conditions/obstacle_displacements")
        j["geometry"].append(n)

    # Body ids and boundary sidesets are global: add them to all meshes
    for t in j["geometry"]:
        if t.get("is_obstacle", False):
            continue
        if old.get("body_ids"):
            t["volume_selection"] = [convert_selection(o) for o in old["body_ids"]]
        if old.get("boundary_sidesets"):
            t["surface_selection"] = [convert_selection(o) for o in old["boundary_sidesets"]]
        elif is_single_mesh and not old.get("bc_tag"):
            if old["mesh"].lower().endswith(".msh"):
                print("Warning: if the mesh has no physical groups on its boundary, "
                      "set surface_selection to {\"threshold\": -1}")
            else:
                t["surface_selection"] = {"threshold": old.get("boundary_id_threshold", -1)}


def convert_transformation(o):
    n = {}
    rename_entry("position", o, "translation", n)
    for key in ["rotation", "rotation_mode", "scale", "dimensions"]:
        copy_entry(key, o, n)
    return n


def convert_space(old, j):
    space = j["space"] = {"advanced": {}}
    copy_entry("discr_order", old, space)
    if old.get("bodies_discr_order"):
        space["discr_order"] = [{"id": o["body_id"], "order": o["discr"]} for o in old["bodies_discr_order"]]
    if "pressure_discr_order" in old:
        # The unknown has the space 0, the pressure the space 1
        orders = space.get("discr_order", 1)
        orders = orders if isinstance(orders, list) else [{"order": orders}]
        space["discr_order"] = [{**o, "fe_space": 0} for o in orders] + [
            {"fe_space": 1, "order": old["pressure_discr_order"]}]
    copy_entry("use_p_ref", old, space)
    rename_entry("poly_bases", old, "poly_basis_type", space)
    if old.get("use_spline"):
        space["basis_type"] = "Spline"
    elif old.get("serendipity"):
        space["basis_type"] = "Serendipity"

    rename_entry("iso_parametric", old, "isoparametric", space["advanced"])
    for key in ["discr_order_max", "bc_method", "n_boundary_samples", "quadrature_order",
                "integral_constraints", "n_harmonic_samples", "B", "h1_formula", "count_flipped_els"]:
        copy_entry(key, old, space["advanced"])
    not_converted("particle", old, "it is not available anymore")


def convert_time(old, j, is_time_dependent):
    """Convert the time stepping and return the time step."""
    if not is_time_dependent:
        return 1

    time = j["time"] = {}
    copy_entry("t0", old, time)
    if old.get("dt", -1) > 0:
        time["dt"] = old["dt"]
    if old.get("tend", -1) > 0:
        time["tend"] = old["tend"]
    if len(time.keys() & {"dt", "tend"}) < 2:
        time["time_steps"] = old.get("time_steps", 10)
    if len(time.keys() & {"dt", "tend"}) == 0:
        time["tend"] = 1

    name = old.get("time_integrator", "ImplicitEuler")
    integrator = {"type": TIME_INTEGRATORS.get(name, name)}
    params = old.get("time_integrator_params", {})
    if integrator["type"] == "ImplicitNewmark":
        copy_entry("gamma", params, integrator)
        copy_entry("beta", params, integrator)
    elif integrator["type"] == "BDF":
        rename_entry("num_steps", params, "steps", integrator)
        rename_entry("BDF_order", old, "steps", integrator)
    not_converted("damping_stiffness", params, "see solver/rayleigh_damping")
    time["integrator"] = integrator if len(integrator) > 1 else integrator["type"]
    rename_entry("ignore_inertia", old, "quasistatic", time)

    return time["dt"] if "dt" in time else time["tend"] / time["time_steps"]


def convert_solver(old, j, dt):
    params = old.get("solver_params", {})
    solver = j["solver"] = {"linear": {}, "nonlinear": {"line_search": {}, "advanced": {}},
                            "augmented_lagrangian": {}, "contact": {"CCD": {}}, "advanced": {}}

    rename_entry("solver_type", old, "solver", solver["linear"])
    rename_entry("precond_type", old, "precond", solver["linear"])

    nonlinear = solver["nonlinear"]
    for key, names, t, key2 in [("nl_solver", NONLINEAR_SOLVERS, nonlinear, "solver"),
                                ("line_search", LINE_SEARCHES, nonlinear["line_search"], "method")]:
        if key in old:
            if old[key].lower() in names:
                t[key2] = names[old[key].lower()]
            else:
                print(f"Warning: {key} {old[key]} is not available anymore, the default is used")
    rename_entry("nl_iterations", params, "max_iterations", nonlinear)

    # The current tolerances are relative to these scales and include the time step,
    # see convert_jsons_to_new_tols.py
    if "gradNorm" in params or "fDelta" in params:
        solver["advanced"]["characteristic_length"] = 1
        solver["advanced"]["characteristic_force_density"] = 1
        nonlinear["norm_type"] = "Euclidean"
        nonlinear["rel_grad_norm_tol"] = 0
    if "gradNorm" in params:
        if not params.get("useGradNorm", True):
            nonlinear["x_delta_tol"] = params["gradNorm"] * dt
        elif params.get("relativeGradient", False):
            nonlinear["rel_grad_norm_tol"] = params["gradNorm"]
        else:
            nonlinear["grad_norm_tol"] = params["gradNorm"] * dt
    if "fDelta" in params:
        nonlinear["advanced"]["f_delta_tol"] = params["fDelta"] * dt
    copy_entry("use_grad_norm_tol", params, nonlinear["line_search"])

    not_converted("force_al", old, "the augmented Lagrangian is used when it is needed")
    rename_entry("al_weight", old, "initial_weight", solver["augmented_lagrangian"])
    rename_entry("max_al_weight", old, "max_weight", solver["augmented_lagrangian"])

    for key in ["friction_iterations", "friction_convergence_tol", "barrier_stiffness"]:
        copy_entry(key, old, solver["contact"])
    rename_entry("broad_phase_method", params, "broad_phase", solver["contact"]["CCD"])
    rename_entry("ccd_tolerance", params, "tolerance", solver["contact"]["CCD"])
    if "ccd_max_iterations" in params:
        solver["contact"]["CCD"]["max_iterations"] = int(params["ccd_max_iterations"])

    copy_entry("cache_size", old, solver["advanced"])
    copy_entry("lump_mass_matrix", old, solver["advanced"])
    # This term was only used in static problems
    if "time" not in j:
        rename_entry("lagged_damping_weight", old, "lagged_regularization_weight", solver["advanced"])


def convert_output(old, j, is_time_dependent):
    export = old.get("export", {})
    output = j["output"] = {"paraview": {"options": {}}, "data": {}, "advanced": {}, "reference": {}}
    paraview = output["paraview"]

    rename_entry("output", old, "json", output)
    if is_time_dependent and old.get("save_time_sequence", True):
        paraview["file_name"] = export.get("time_sequence", "sim.pvd")
    else:
        rename_entry("paraview", export, "file_name", paraview)
    for key in ["skip_frame", "vismesh_rel_area"]:
        copy_entry(key, old, paraview)
    for key in ["skip_frame", "high_order_mesh", "volume", "surface", "wireframe"]:
        copy_entry(key, export, paraview)

    rename_entry("material_params", export, "material", paraview["options"])
    for key in ["body_ids", "contact_forces", "friction_forces", "velocity", "acceleration"]:
        copy_entry(key, export, paraview["options"])

    for key in ["solution", "full_mat", "stiffness_mat", "stress_mat", "mises", "nodes"]:
        copy_entry(key, export, output["data"])
    not_converted("solution_mat", export, "it is not available anymore, use solution")
    for key in ["u_path", "v_path", "a_path"]:
        not_converted(key, export, "use output/checkpoint to continue a simulation")
        not_converted(key, old.get("import", {}), "use input/checkpoint to continue a simulation")

    for key in ["compute_error", "curved_mesh_size", "save_solve_sequence_debug", "save_time_sequence"]:
        copy_entry(key, old, output["advanced"])
    for key in ["sol_on_grid", "sol_at_node", "vis_boundary_only", "spectrum"]:
        copy_entry(key, export, output["advanced"])

    rename_entry("exact", old.get("problem_params", {}), "solution", output["reference"])
    rename_entry("exact_grad", old.get("problem_params", {}), "gradient", output["reference"])


def PolyFEM_convert(old):
    j = {"boundary_conditions": {}, "initial_conditions": {}}
    copy_entry("root_path", old, j)

    params = old.get("problem_params", {})
    problem = old.get("problem")
    is_generic = problem in [None, "GenericScalar", "GenericTensor"]
    if problem is None:
        print("Missing problem assuming generic")
    if is_generic:
        is_time_dependent = params.get("is_time_dependent", False)
        for key in ["rhs", "dirichlet_boundary", "neumann_boundary", "pressure_boundary"]:
            copy_entry(key, params, j["boundary_conditions"])
        for key in ["solution", "velocity", "acceleration"]:
            rename_entry("initial_" + key, params, key, j["initial_conditions"])
    else:
        is_time_dependent = any(key in old for key in ["tend", "dt", "time_steps"])
        j["preset_problem"] = {**params, "type": problem}

    convert_geometry(old, j)
    convert_space(old, j)
    dt = convert_time(old, j, is_time_dependent)

    j["contact"] = {}
    rename_entry("has_collision", old, "enabled", j["contact"])
    for key in ["dhat_percentage", "dhat", "epsv"]:
        copy_entry(key, old, j["contact"])
    rename_entry("mu", old, "friction_coefficient", j["contact"])
    rename_entry("coeff_friction", old, "friction_coefficient", j["contact"])

    convert_solver(old, j, dt)

    # Materials
    if "scalar_formulation" in old and problem != "GenericTensor":
        material_name = old["scalar_formulation"]
    elif "tensor_formulation" in old and problem != "GenericScalar":
        material_name = old["tensor_formulation"]
    else:
        material_name = "Laplacian" if problem == "GenericScalar" else "LinearElasticity"
        print("Warning using default material name:", material_name)
    if old.get("body_params"):
        j["materials"] = [convert_material(material_name, o) for o in old["body_params"]]
    else:
        j["materials"] = convert_material(material_name, old.get("params", {}))

    convert_output(old, j, is_time_dependent)

    remove_empty(j)

    return j


def load(path):
    """Load an old file and add its default_params."""
    with open(path, "r") as f:
        j = json.load(f)
    if j.get("default_params"):
        root = j.get("root_path") or os.path.dirname(path)
        try:
            with open(os.path.join(root, j["default_params"]), "r") as f:
                j = merge_patch(json.load(f), j)
        except FileNotFoundError as e:
            print("Warning: default_params is ignored,", e)
    return j


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_json', help='input version 1 JSON param')
    parser.add_argument('output_json', help='output JSON param in the current format')
    args = parser.parse_args()

    conv = PolyFEM_convert(load(args.input_json))
    try:
        # Keeps short lists on one line
        import jsbeautifier
        conv = jsbeautifier.beautify(json.dumps(conv, ensure_ascii=False, separators=(',', ':')),
                                     {"brace_style": "collapse", "indent_size": 4})
    except ImportError:
        conv = json.dumps(conv, ensure_ascii=False, indent=4)

    with open(args.output_json, 'w', encoding='utf-8') as f:
        f.write(conv + "\n")
