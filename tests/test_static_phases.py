"""Exercise the installed CLI with a static constrained Bernstein problem."""

import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import unittest

import h5py
import numpy as np


BINARY = Path(os.environ.get("POLYFEM_BIN", Path(__file__).resolve().parents[1] / "build/PolyFEM_bin")).resolve()


@unittest.skipUnless(BINARY.is_file(), "Set POLYFEM_BIN to the built executable")
class StaticPhases(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        (self.inputs / "mesh.msh").write_text("""$MeshFormat
2.2 0 8
$EndMeshFormat
$Nodes
5
1 0 0 0
2 1 0 0
3 0 1 0
4 0 0 1
5 0.25 0.25 0.25
$EndNodes
$Elements
4
1 4 2 1 1 1 2 3 5
2 4 2 1 1 1 2 5 4
3 4 2 1 1 1 5 3 4
4 4 2 1 1 5 2 3 4
$EndElements
""")
        with h5py.File(self.inputs / "hard.h5", "w") as f:
            f["A"] = np.eye(4, 5)
            f["b"] = np.tile([0.001, 0., 0.], (4, 1))
        with h5py.File(self.inputs / "fit.h5", "w") as f:
            f["A"] = np.eye(5)[4:]
            f["b"] = [[0.015, 0., 0.]]
        self.case = {
            "geometry": [{"mesh": "mesh.msh", "volume_selection": 1}],
            "space": {"discr_order": 1, "basis_type": "Bernstein"},
            "materials": [{"id": 1, "type": "JensenAMIPS"}],
            "constraints": {"hard": ["hard.h5"], "soft": self.soft(100)},
            "solver": {"advanced": {"check_inversion": "Discrete"},
                       "nonlinear": {"solver": "Newton", "grad_norm_tol": 1e-8}},
            "experiments": {"al_soft_scale": 0},
            "output": {"json": "stats.json", "checkpoint": {"path": "state.h5"}},
        }

    @staticmethod
    def soft(weight):
        return [{"name": "fitting", "data": "fit.h5", "weight": weight}]

    def solve(self, name, config, success=True):
        out = self.root / name
        out.mkdir()
        path = out / "run.json"
        path.write_text(json.dumps(config))
        result = subprocess.run([BINARY, "-j", path, "-o", out, "--max_threads", "1"],
                                env={**os.environ, "NANOMPI_NUM_RANKS": "1"}, cwd=out,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
        if not success:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse((out / "state.h5").exists())
            return result.stdout
        self.assertEqual(result.returncode, 0, result.stdout[-1200:])
        info = json.loads((out / "stats.json").read_text())["solver_info"][-1]["info"]
        with h5py.File(out / "state.h5") as f:
            self.assertEqual(f["checkpoint/metadata/dt"][()], 0)
            return f["checkpoint/state/solution"][:], info

    def test_log_continuation(self):
        self.case["root_path"] = str(self.inputs)
        self.case["materials"][0].update(type="JensenIsometric", barrier="log")
        self.case["geometry"][0]["surface_selection"] = 1
        self.case["boundary_conditions"] = {"dirichlet_boundary": [{"id": 1, "value": [0, 0, 0]}]}
        del self.case["constraints"]["hard"]
        self.case["solver"]["solve_phase"] = "reduced"
        bv = {"element_weight": "volume"}
        self.case["solver"]["advanced"]["bernstein_validity"] = bv
        original, info = self.solve("legacy", self.case)
        self.assertNotIn("r_stat", info)
        # Rest volume 1/6. These weights exactly reproduce D - 2 log det.
        bv["log_continuation"] = {"elasticity": 1/6, "k": 1/3, "inner_tolerance": 1e-7}
        same, info = self.solve("same", self.case)
        np.testing.assert_allclose(same, original, atol=1e-6)
        self.assertAlmostEqual(info["rest_volume"], 1/6)
        self.assertAlmostEqual(info["aggregate_complementarity"], 1/3)
        self.assertLessEqual(info["r_stat"], 1e-7)
        self.assertGreater(info["min_coefficient_ratio"], 0)
        bv["log_continuation"].update(k=0.)
        _, info = self.solve("auto", self.case)
        self.assertTrue(info["gradient_cancellation"])
        self.assertGreater(info["k"], 0)
        self.assertAlmostEqual(info["k"] * info["initial_force_norm"], info["initial_gradient"])
        restart = {"input": {"checkpoint": {"path": "../auto/state.h5"}},
                   "solver": {"solve_phase": "reduced", "advanced": {"bernstein_validity": {
                       "log_continuation": {"initial_gradient": info["initial_gradient"], "k": info["k"] / 10}}}}}
        _, next_info = self.solve("next", restart)
        self.assertTrue(next_info["warm_started"])
        self.assertAlmostEqual(next_info["k"], info["k"] / 10)
        self.assertEqual(next_info["initial_gradient"], info["initial_gradient"])
        self.assertLessEqual(next_info["r_stat"], 1e-7)

    def test_log_scaling(self):
        self.case["root_path"] = str(self.inputs)
        self.case["materials"][0].update(type="JensenIsometric", barrier="log")
        self.case["geometry"][0]["surface_selection"] = 1
        self.case["boundary_conditions"] = {"dirichlet_boundary": [{"id": 1, "value": [0, 0, 0]}]}
        del self.case["constraints"]["hard"]
        self.case["solver"]["solve_phase"] = "reduced"
        self.case["solver"]["advanced"]["bernstein_validity"] = {
            "element_weight": "volume", "log_continuation": {"elasticity": .001, "inner_tolerance": 1e-6}}
        mesh = self.inputs / "mesh.msh"
        lines = mesh.read_text().splitlines()
        start = lines.index("$Nodes") + 2
        reference = None
        for length in (1., .1, 10.):
            scaled = lines.copy()
            for i in range(start, start + 5):
                node, *xyz = lines[i].split()
                scaled[i] = " ".join([node] + [str(float(x) * length) for x in xyz])
            mesh.write_text("\n".join(scaled) + "\n")
            with h5py.File(self.inputs / "fit.h5", "r+") as f:
                f["b"][0, 0] = .015 * length
            self.case["constraints"]["soft"] = self.soft(2 / length**2)
            sol, info = self.solve("scaled" + str(length), self.case)
            values = np.r_[sol.ravel() / length, info["k"], info["initial_gradient"] * length,
                           info["min_coefficient_ratio"], info["r_comp"]]
            if reference is None:
                reference = values
            np.testing.assert_allclose(values, reference, atol=1e-7)

    def test_collapsed_corner_vtu(self):
        for order in (1, 2):
            with self.subTest(collapsed_tangents=order):
                self.check_corner(order)

    def check_corner(self, order):
        # Gmsh P3 tetrahedron. Multiply x (or both x and y) by x+y+z.
        # The corresponding tangents vanish only at the origin.
        nodes = np.array([
            [0, 0, 0], [3, 0, 0], [0, 3, 0], [0, 0, 3], [1, 0, 0], [2, 0, 0],
            [2, 1, 0], [1, 2, 0], [0, 2, 0], [0, 1, 0], [0, 0, 2], [0, 0, 1],
            [0, 1, 2], [0, 2, 1], [1, 0, 2], [2, 0, 1], [1, 1, 0], [1, 0, 1],
            [0, 1, 1], [1, 1, 1],
        ]) / 3.
        nodes[:, :order] *= nodes.sum(axis=1, keepdims=True)
        rows = "".join(f"{i} {x} {y} {z}\n" for i, (x, y, z) in enumerate(nodes, 1))
        ids = " ".join(map(str, range(1, 21)))
        (self.inputs / "mesh.msh").write_text(
            "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n20\n" + rows
            + f"$EndNodes\n$Elements\n1\n1 29 2 1 1 {ids}\n$EndElements\n")
        (self.inputs / "edges.txt").write_text("0 4\n" if order == 1 else "0 4\n0 9\n")
        with h5py.File(self.inputs / "hard.h5", "w") as f:
            f["A"] = np.eye(4, 20)
            f["b"] = np.zeros((4, 3))
        self.case["root_path"] = str(self.inputs)
        self.case["space"]["discr_order"] = 3
        self.case["constraints"]["soft"] = []
        self.case["solver"].update(solve_phase="project", advanced={
            "check_inversion": "ConservativeStatic", "degenerate_edges": str(self.inputs / "edges.txt")})
        self.case["output"]["paraview"] = {
            "file_name": "mesh.vtu", "options": {"force_high_order": True},
            "fields": ["solution", "energy"]}
        name = f"collapsed{order}"
        self.solve(name, self.case)
        self.check_vtu(name, {"solution": 0., "energy": 3.})
        self.case["output"]["paraview"]["fields"] = ["energy", "energy_avg", "F", "F_avg"]
        self.solve(name + "_tensor", self.case)
        self.check_vtu(name + "_tensor", {"energy": 3., "energy_avg": 3.,
                                         "F_1": [1., 0., 0.], "F_avg_1": [1., 0., 0.]})

    def check_vtu(self, name, expected):
        raw = (self.root / name / "mesh.vtu").read_bytes()
        start = raw.index(b"_", raw.index(b"<AppendedData")) + 1
        # Undeformed AMIPS is 3 and F is identity, including the corner limit.
        for field, value in expected.items():
            offset = re.search(rb'Name="' + field.encode() + rb'"[^>]*offset="(\d+)"', raw[:start])
            self.assertIsNotNone(offset, field)
            pos = start + int(offset[1])
            size = int.from_bytes(raw[pos:pos + 8], "little")
            values = np.frombuffer(raw, "<f8", size // 8, pos + 8).reshape(20, -1)
            np.testing.assert_allclose(values, np.broadcast_to(value, values.shape), atol=1e-12)

    def test_limit_does_not_publish_a_checkpoint(self):
        self.case["root_path"] = str(self.inputs)
        self.case["solver"]["solve_phase"] = "reduced"
        self.case["solver"]["nonlinear"].update(max_iterations=1, allow_out_of_iterations=True)
        self.assertIn("Reduced solve did not converge", self.solve("limit", self.case, success=False))

    def test_conservative_amips_quadrature(self):
        self.case["root_path"] = str(self.inputs)
        self.case["materials"][0].update(type="AMIPS", power=1, use_rest_pose=True)
        self.case["solver"].update(solve_phase="project", advanced={"check_inversion": "ConservativeStatic"})
        self.solve("a", self.case)
        self.solve("b", {"input": {"checkpoint": {"path": "../a/state.h5"}},
                         "solver": {"solve_phase": "reduced"}})
        with h5py.File(self.root / "a/state.h5") as a, h5py.File(self.root / "b/state.h5") as b:
            for key in ("checkpoint/state/quadrature_sizes", "checkpoint/state/quadrature"):
                np.testing.assert_array_equal(a[key][:], b[key][:])

    def test_projection_and_restarts(self):
        self.case["root_path"] = str(self.inputs)
        baseline, _ = self.solve("full", self.case)
        self.case["solver"]["solve_phase"] = "project"
        projected, info = self.solve("a", self.case)
        self.assertEqual(info["reduced_iterations"], 0)
        self.assertGreater(info["projection_delta_inf"], 0)
        self.assertLess(info["hard_residual_inf"], 1e-12)
        with h5py.File(self.root / "a/state.h5") as f:
            self.assertEqual(f["checkpoint/state/solution"].dtype, np.float64)
            self.assertIn("checkpoint/state/bernstein_leaf_paths", f)
        self.inputs.rename(self.root / "unavailable")
        restart = {"input": {"checkpoint": {"path": "../a/state.h5"}},
                   "solver": {"solve_phase": "reduced"}}
        split, info = self.solve("b", restart)
        self.assertTrue(info["warm_started"] and info["converged"])
        self.assertAlmostEqual(info["initial_displacement_norm"], np.linalg.norm(projected))
        self.assertEqual(info["al_subsolves"], 0)
        self.assertLess(info["projection_delta_inf"], 1e-12)
        np.testing.assert_allclose(split, baseline, atol=1e-9)
        self.assertGreater(np.linalg.norm(split - projected), 1e-5)
        restart["input"]["checkpoint"]["path"] = "../b/state.h5"
        restart["constraints"] = {"soft": self.soft(1000)}
        heavier, info = self.solve("next", restart)
        self.assertAlmostEqual(info["initial_displacement_norm"], np.linalg.norm(split))
        self.assertGreater(np.linalg.norm(heavier - split), 1e-5)
        self.assertLess(info["hard_residual_inf"], 1e-12)
        with h5py.File(self.root / "b/state.h5", "r+") as f:
            paths = f["checkpoint/state/bernstein_leaf_paths"]
            count = paths[5]
            paths[5] = 0
        self.assertIn("Invalid Bernstein leaf count", self.solve("invalid_tree", restart, success=False))
        with h5py.File(self.root / "b/state.h5", "r+") as f:
            f["checkpoint/state/bernstein_leaf_paths"][5] = count
            f["checkpoint/state/solution"][0, 0] = np.nan
        self.assertIn("Non-finite initial displacement", self.solve("invalid", restart, success=False))


if __name__ == "__main__":
    unittest.main()
