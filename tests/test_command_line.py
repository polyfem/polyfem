"""Tests of the PolyFEM command line program: exit code, log and options."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PROGRAM = None


def write_grid(path, n=2):
    """Triangle mesh of the unit square as an ASCII Gmsh 2.2 file."""
    index = lambda i, j: j * (n + 1) + i + 1
    nodes = [(i / n, j / n) for j in range(n + 1) for i in range(n + 1)]
    cells = []
    for j in range(n):
        for i in range(n):
            a, b, c, d = index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)
            cells += [(a, b, c), (a, c, d)]
    lines = ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$Nodes", str(len(nodes))]
    lines += [f"{i + 1} {x} {y} 0" for i, (x, y) in enumerate(nodes)]
    lines += ["$EndNodes", "$Elements", str(len(cells))]
    lines += [f"{i + 1} 2 2 1 1 {a} {b} {c}" for i, (a, b, c) in enumerate(cells)]
    lines += ["$EndElements", ""]
    path.write_text("\n".join(lines), encoding="utf8")


class CommandLineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        write_grid(self.root / "mesh.msh")

    def scene(self):
        return {
            "geometry": {"mesh": "mesh.msh", "surface_selection": {"threshold": 1e-6}},
            "materials": {"type": "Laplacian"},
            "boundary_conditions": {"rhs": 1, "dirichlet_boundary": [{"id": 1, "value": 0}]},
            "solver": {"linear": {"solver": "Eigen::SparseLU"}},
        }

    def transient_scene(self):
        scene = self.scene()
        scene["materials"] = {"type": "NeoHookean", "E": 100, "nu": 0.3, "rho": 1}
        scene["boundary_conditions"] = {
            "rhs": [0, 1],
            "dirichlet_boundary": [{"id": 1, "value": [0, 0]}],
        }
        scene["time"] = {"tend": 0.02, "dt": 0.01}
        return scene

    def optimization(self):
        return {
            "states": [{"path": "scene.json"}],
            "parameters": "auto",
            "variable_to_simulation": [{"type": "shape", "state": 0, "composition": []}],
            "functionals": [{"type": "stress_norm", "state": 0}],
            "compute_objective": True,
        }

    def run_program(self, config, *options, name="input.json"):
        path = self.root / name
        path.write_text(json.dumps(config), encoding="utf8")
        return subprocess.run(
            [PROGRAM, "--json", str(path), *options],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=900,  # only ends runs that hang, builds with sanitizers are slow
        )

    def test_success(self):
        result = self.run_program(self.scene())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_invalid_input_ends_with_an_error(self):
        scene = self.scene()
        scene["output"] = {"log": {"path": "log.txt", "quiet": True}}
        scene["geometry"]["mesh"] = "missing.msh"
        result = self.run_program(scene)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("missing.msh", result.stderr)
        self.assertIn("missing.msh", (self.root / "log.txt").read_text(encoding="utf8"))

        scene = self.scene()
        scene["no_such_option"] = 1
        result = self.run_program(scene)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_log_level(self):
        scene = self.scene()
        scene["geometry"]["mesh"] = "missing.msh"
        for level, shown in ("error", True), ("critical", False), ("off", False):
            with self.subTest(level):
                result = self.run_program(scene, "--log_level", level)
                self.assertEqual("[error]" in result.stdout, shown, result.stdout)
                self.assertNotIn("[info]", result.stdout)

    def test_optimization_options(self):
        scene = self.scene()
        scene["solver"]["linear"]["solver"] = "NotASolver"
        (self.root / "scene.json").write_text(json.dumps(scene), encoding="utf8")
        config = self.optimization()
        config["output"] = {"log": {"path": "opt.txt"}}

        # The specification of optimizations does not describe the functionals.
        options = ["--no_strict_validation", "-o", "results"]
        result = self.run_program(config, *options)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn("NotASolver", result.stdout + result.stderr)
        result = self.run_program(config, *options, "--enable_overwrite_solver")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.root / "results" / "opt.txt").is_file())

    def test_checkpoint_in_the_input(self):
        scene = self.transient_scene()
        scene["output"] = {"checkpoint": {"path": "checkpoint_{}.h5"}}
        result = self.run_program(scene)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        checkpoint = sorted(self.root.glob("checkpoint_*.h5"))[0]

        config = {"input": {"checkpoint": {"path": checkpoint.name}}}
        result = self.run_program(config, "-o", "continued")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("ignoring in the input", result.stdout)

        config["materials"] = {"type": "NeoHookean", "E": 1, "nu": 0.3}
        result = self.run_program(config, "-o", "continued")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("ignoring in the input: materials", result.stdout)


if __name__ == "__main__":
    PROGRAM = sys.argv.pop(1)
    unittest.main()
