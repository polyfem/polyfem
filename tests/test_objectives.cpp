// Tests for objectives and their gradients.
#include "SmallScene.hpp"

#include <polyfem/optimization/AdjointNLProblem.hpp>
#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/OptState.hpp>
#include <polyfem/optimization/VarFormDiff.hpp>
#include <polyfem/optimization/forms/ParametrizationForm.hpp>
#include <polyfem/optimization/forms/TransientForm.hpp>
#include <polyfem/optimization/parametrization/Parametrizations.hpp>
#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>

#include <h5pp/h5pp.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using namespace polyfem;
using namespace polyfem::solver;
using namespace polyfem::test;

namespace
{
	/// Solver settings that are accurate enough for finite differences.
	json tight_solver()
	{
		return R"({
			"linear": {"solver": "Eigen::SparseLU"},
			"max_threads": 1,
			"nonlinear": {"norm_type": "Euclidean", "rel_grad_norm_tol": 0, "first_grad_norm_tol": 1e-13,
				"grad_norm_tol": 1e-11, "line_search": {"use_grad_norm_tol": 1e-6}},
			"advanced": {"characteristic_force_density": 1, "characteristic_length": 1}
		})"_json;
	}

	json opt_state(const std::string &mesh_path, const json &materials)
	{
		json args = small_scene(mesh_path, materials);
		args["solver"] = tight_solver();
		return args;
	}

	/// The grid mesh of the unit square moved to corner + [0, size(0)] x [0, size(1)].
	GridMesh block(const Cell cell, const int n, const Eigen::Vector2d &corner, const Eigen::Vector2d &size, const int body)
	{
		return grid_mesh(
			cell, n,
			[=](const Eigen::Vector3d &p) { return Eigen::Vector3d(corner(0) + size(0) * p(0), corner(1) + size(1) * p(1), p(2)); },
			[=](const Eigen::Vector3d &) { return body; });
	}

	/// An optimization problem from JSON inputs, set up like in PolyFEM_bin.
	class OptScene
	{
	public:
		OptScene(const std::vector<json> &states, const json &variables, const json &functionals, const json &parameters = "auto")
		{
			json args;
			args["states"] = json::array();
			for (size_t i = 0; i < states.size(); ++i)
			{
				const std::string path = (dir_.path() / ("state" + std::to_string(i) + ".json")).string();
				std::ofstream(path) << states[i].dump();
				args["states"].push_back({{"path", path}});
			}
			args["variable_to_simulation"] = variables;
			args["parameters"] = parameters;
			args["functionals"] = functionals;
			args["solver"] = R"({"max_threads": 1})"_json;
			args["output"] = R"({"directory": "", "log": {"level": "error", "quiet": true}})"_json;

			opt.init(args, /*strict_validation=*/false);
			opt.create_varforms(/*max_threads=*/1);
			opt.init_variables();
			opt.create_problem();
			opt.initial_guess(x);
		}

		double value(const Eigen::VectorXd &y)
		{
			opt.nl_problem->solution_changed(y);
			return opt.nl_problem->value(y);
		}

		Eigen::VectorXd gradient(const Eigen::VectorXd &y)
		{
			opt.nl_problem->solution_changed(y);
			Eigen::VectorXd grad;
			opt.nl_problem->gradient(y, grad);
			return grad;
		}

		OptState opt;
		Eigen::VectorXd x; ///< the initial value of the variables

	private:
		TempDirectory dir_;
	};

	/// A fixed direction with entries of different sizes and signs.
	Eigen::VectorXd some_direction(const int size)
	{
		return Eigen::VectorXd::NullaryExpr(size, [](const Eigen::Index i) { return std::sin(1. + 3. * i); });
	}

	/// The derivative along a direction must agree with central differences of the value.
	/// A solve that ends one iteration earlier than its neighbors disturbs the difference of a single
	/// step size, so a larger one is tried before the test fails.
	void check_gradient(OptScene &scene, const Eigen::VectorXd &x, const double step, const double tolerance)
	{
		const Eigen::VectorXd direction = some_direction(x.size());
		const double derivative = scene.gradient(x).dot(direction);
		REQUIRE(std::isfinite(derivative));
		double fd = 0;
		for (const double h : {step, 10 * step})
		{
			fd = (scene.value(x + h * direction) - scene.value(x - h * direction)) / (2 * h);
			if (std::abs(derivative - fd) <= tolerance * std::abs(fd))
				break;
		}
		CAPTURE(derivative, fd);
		CHECK(std::abs(fd) > 1e-10); // otherwise the comparison says nothing
		CHECK(std::abs(derivative - fd) <= tolerance * std::abs(fd));
	}

	const json shape_variable = R"([{"type": "shape", "state": 0, "composition": []}])"_json;
	const json elastic_variable = R"([{"type": "elastic", "state": 0, "composition": []}])"_json;

	/// Two blocks on top of each other. The lower one (body 2, sides 11 to 14) is fixed at its
	/// bottom; the vertices of the two are not aligned. Rotation turns the whole scene.
	json two_blocks(const TempDirectory &dir, const double gap, const int upper_body = 1, const int lower_body = 2, const bool rotated = false)
	{
		GridMesh upper = block(Cell::Triangle, 2, {0.13, gap}, {0.8, 0.5}, upper_body);
		GridMesh lower = block(Cell::Triangle, 2, {0, -0.5}, {1, 0.5}, lower_body);
		if (rotated)
			for (GridMesh *mesh : {&upper, &lower})
				for (Eigen::Vector3d &v : mesh->vertices)
					v = Eigen::Vector3d(-v(1), v(0), 0);

		json args = opt_state("", R"({"type": "NeoHookean", "E": 1000, "nu": 0.3, "rho": 1})"_json);
		args["geometry"] = json::array();
		args["geometry"].push_back({{"mesh", dir.write("upper.msh", upper)}, {"surface_selection", R"([{"threshold": 1e-6}])"_json}});
		args["geometry"].push_back({{"mesh", dir.write("lower.msh", lower)}, {"surface_selection", R"([{"threshold": 1e-6, "id_offset": 10}])"_json}});
		args["contact"] = R"({"enabled": true, "use_convergent_formulation": true, "dhat": 0.05})"_json;
		args["solver"]["contact"] = R"({"barrier_stiffness": 100})"_json;
		// The bottom is on the right after the rotation.
		args["boundary_conditions"]["dirichlet_boundary"] = json::array();
		args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", rotated ? 13 : 12}, {"value", {0, 0}}});
		return args;
	}

	json transient(const std::string &type, const json &objective)
	{
		return {{"type", "transient_integral"}, {"state", 0}, {"integral_type", type}, {"static_objective", objective}};
	}

	/// A static objective with a given value at each time step.
	class PrescribedForm : public StaticForm
	{
	public:
		PrescribedForm(const std::function<double(int)> &f) : StaticForm(VariableToSimulationGroup()), f_(f) {}

		double value_unweighted_step(const int time_step, const Eigen::VectorXd &) const override { return f_(time_step); }
		Eigen::VectorXd compute_adjoint_rhs_step(const int, const Eigen::VectorXd &, const varform::DifferentiableVarForm &varform, const DiffCache &) const override
		{
			return Eigen::VectorXd::Zero(varform.primary_space().ndof());
		}
		void compute_partial_gradient_step(const int, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override
		{
			gradv.setZero(x.size());
		}

	private:
		std::function<double(int)> f_;
	};
} // namespace

// A corner element has two or three faces on the surface; each node counts once per face.
TEST_CASE("gradient of a surface target with corner elements", "[objectives]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Quad, Cell::Tet);
	CAPTURE(int(cell));
	const bool is_volume = cell == Cell::Tet;

	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(cell, 2)), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
	state["boundary_conditions"] = is_volume
									   ? R"({"rhs": [0, 1, 0.5], "dirichlet_boundary": [{"id": 1, "value": [0, 0, 0]}]})"_json
									   : R"({"rhs": [0, 1], "dirichlet_boundary": [{"id": 1, "value": [0, 0]}]})"_json;
	json functional = R"([{"type": "displacement-target", "state": 0, "surface_selection": [1, 2, 3, 4, 5, 6]}])"_json;
	functional[0]["target_displacement"] = is_volume ? json({0.1, 0.2, -0.1}) : json({0.1, 0.2});

	OptScene scene({state}, elastic_variable, functional);
	check_gradient(scene, scene.x, 1e-4, 1e-6);
}

TEST_CASE("gradient of the compliance", "[objectives]")
{
	TempDirectory dir;
	const GridMesh mesh = grid_mesh(Cell::Triangle, 4, nullptr, [](const Eigen::Vector3d &c) { return c(0) < 0.5 ? 1 : 2; });
	json state = opt_state(dir.write("mesh.msh", mesh), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}], "neumann_boundary": [{"id": 3, "value": [1, 0.5]}]})"_json;

	const json functional = GENERATE(
		R"([{"type": "compliance", "state": 0}])"_json,
		R"([{"type": "compliance", "state": 0, "volume_selection": [2]}])"_json);
	CAPTURE(functional.dump());

	SECTION("shape")
	{
		OptScene scene({state}, shape_variable, functional);
		check_gradient(scene, scene.x, 1e-5, 1e-6);
	}
	SECTION("material")
	{
		OptScene scene({state}, elastic_variable, functional);
		check_gradient(scene, scene.x, 1e-4, 1e-6);
	}
}

// The upper block starts in contact and flies away, so that no contact is left at the last step.
TEST_CASE("GCP force objective over several time steps", "[objectives]")
{
	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.02);
	state["contact"] = R"({"enabled": true, "use_gcp_formulation": true, "dhat": 0.05, "alpha_t": 0.95})"_json;
	state["time"] = R"({"time_steps": 4, "dt": 0.01})"_json;
	state["initial_conditions"] = R"({"velocity": [{"id": 1, "value": [0, 1]}]})"_json;
	const json force = R"({"type": "gcp_force_norm", "state": 0})"_json;

	OptScene all({state}, shape_variable, json::array({transient("uniform", force)}));
	const double value = all.value(all.x);

	double sum = 0, last = 0;
	for (int step = 1; step <= 4; ++step)
	{
		json one = transient("steps", force);
		one["steps"] = {step};
		OptScene scene({state}, shape_variable, json::array({one}));
		last = scene.value(scene.x);
		sum += 0.01 * last;
	}
	CHECK(last == 0);
	CHECK(sum > 0);
	CHECK(value == Catch::Approx(sum).epsilon(1e-10));

	check_gradient(all, all.x, 1e-6, 1e-5);
}

// The norm of the contact force does not depend on how the bodies are numbered and in which
// direction the scene is turned.
TEST_CASE("GCP force objective is independent of body ids and orientation", "[objectives]")
{
	const auto value = [](const int upper, const int lower, const bool rotated, const std::vector<int> &surfaces) {
		TempDirectory dir;
		json state = two_blocks(dir, /*gap=*/0.02, upper, lower, rotated);
		state["contact"] = R"({"enabled": true, "use_gcp_formulation": true, "dhat": 0.05, "alpha_t": 0.95})"_json;
		state["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", rotated ? 1 : 4}, {"value", {0, 0}}});
		json force = R"({"type": "gcp_force_norm", "state": 0})"_json;
		force["surface_selection"] = surfaces;
		OptScene scene({state}, shape_variable, json::array({force}));
		return scene.value(scene.x);
	};

	const double reference = value(1, 2, false, {});
	CHECK(reference > 0);
	CHECK(value(7, 8, false, {}) == Catch::Approx(reference).epsilon(1e-8));
	CHECK(value(1, 2, true, {}) == Catch::Approx(reference).epsilon(1e-8));
	// Contact happens only between the bottom of the upper and the top of the lower block.
	CHECK(value(1, 2, false, {2, 14}) == Catch::Approx(reference).epsilon(1e-8));
	CHECK(value(1, 2, false, {2, 12}) == 0);
}

TEST_CASE("GCP force objective needs a GCP simulation", "[objectives]")
{
	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.02);
	state["boundary_conditions"]["dirichlet_boundary"].push_back(R"({"id": 4, "value": [0, 0]})"_json);
	OptScene scene({state}, shape_variable, R"([{"type": "gcp_force_norm", "state": 0}])"_json);
	REQUIRE_THROWS(scene.value(scene.x));
}

// The objective looks only at the first of two simulations that share the variable.
TEST_CASE("contact force objectives with two simulations", "[objectives]")
{
	const bool gcp = GENERATE(false, true);
	CAPTURE(gcp);

	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.02);
	if (gcp)
		state["contact"] = R"({"enabled": true, "use_gcp_formulation": true, "dhat": 0.05, "alpha_t": 0.95})"_json;
	state["time"] = R"({"time_steps": 2, "dt": 0.01})"_json;

	const json force = gcp ? R"({"type": "gcp_force_norm", "state": 0})"_json
						   : R"({"type": "quadratic_contact_force_norm", "state": 0, "dhat": 0.05, "surface_selection": [2, 14]})"_json;
	OptScene scene({state, state}, R"([{"type": "shape", "state": [0, 1], "composition": []}])"_json, json::array({transient("uniform", force)}));
	check_gradient(scene, scene.x, 1e-6, 1e-5);
}

TEST_CASE("contact force objective in a static simulation", "[objectives]")
{
	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.02);
	state["boundary_conditions"]["dirichlet_boundary"].push_back(R"({"id": 4, "value": [0, 0]})"_json);

	OptScene scene({state}, shape_variable, R"([{"type": "log_contact_force_norm", "state": 0, "dhat": 0.05, "surface_selection": [2, 14]}])"_json);
	check_gradient(scene, scene.x, 1e-6, 1e-5);
}

// The upper block hangs from its top and sags towards the lower one, outside the range of the
// contact of the simulation.
TEST_CASE("collision barriers of the rest and of the deformed shape", "[objectives]")
{
	const bool obstacle = GENERATE(false, true);
	const std::string type = GENERATE("collision_barrier", "deformed_collision_barrier");
	CAPTURE(obstacle, type);

	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.1);
	state["materials"] = R"({"type": "NeoHookean", "E": 100, "nu": 0.3})"_json;
	state["contact"]["dhat"] = 0.001;
	state["boundary_conditions"]["rhs"] = {0, 10};
	state["boundary_conditions"]["dirichlet_boundary"].push_back(R"({"id": 4, "value": [0, 0]})"_json);
	if (obstacle)
	{
		const std::string path = (dir.path() / "lower.obj").string();
		std::ofstream(path) << "v 0 -0.5 0\nv 1 -0.5 0\nv 1 0 0\nv 0 0 0\nl 1 2\nl 2 3\nl 3 4\nl 4 1\n";
		state["geometry"][1] = {{"mesh", path}, {"is_obstacle", true}};
		state["boundary_conditions"]["dirichlet_boundary"] = R"([{"id": 4, "value": [0, 0]}])"_json;
	}

	json functional = R"([{"state": 0, "dhat": 0.2}])"_json;
	functional[0]["type"] = type;

	OptScene scene({state}, shape_variable, functional);
	check_gradient(scene, scene.x, 1e-6, 1e-5);

	if (type == "deformed_collision_barrier")
	{
		// The value changes with the displacement, not only with the rest shape.
		OptScene material({state}, elastic_variable, functional);
		check_gradient(material, material.x, 1e-3, 1e-5);
	}
}

TEST_CASE("deformed collision barrier rejects transient simulations", "[objectives]")
{
	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.1);
	state["time"] = R"({"time_steps": 2, "dt": 0.01})"_json;
	REQUIRE_THROWS(OptScene({state}, shape_variable, R"([{"type": "deformed_collision_barrier", "state": 0, "dhat": 0.2}])"_json));
}

// Blocks with one cell per side. Only the two inner end points of the facing sides have a point of
// the other side below them, at distance gap; all other pairs are out of range or on the same side.
TEST_CASE("layer thickness of two parallel sides", "[objectives]")
{
	const double gap = 0.1, dhat = 0.2;

	TempDirectory dir;
	json state = two_blocks(dir, gap);
	dir.write("upper.msh", block(Cell::Triangle, 1, {0.25, gap}, {1, 0.5}, 1));
	dir.write("lower.msh", block(Cell::Triangle, 1, {0, -0.5}, {1, 0.5}, 2));
	state["boundary_conditions"]["dirichlet_boundary"].push_back(R"({"id": 4, "value": [0, 0]})"_json);

	json functional = R"([{"type": "layer_thickness", "state": 0, "boundary_ids": [2, 14]}])"_json;
	functional[0]["dhat"] = dhat;

	OptScene scene({state}, shape_variable, functional);
	const double expected = 2 * std::pow(gap * gap - dhat * dhat, 2);
	CHECK(scene.value(scene.x) == Catch::Approx(expected).epsilon(1e-10));
	check_gradient(scene, scene.x, 1e-6, 1e-6);
}

// The top of a quadrilateral face is split in two triangles.
TEST_CASE("layer thickness of a corner above a hexahedral surface", "[objectives]")
{
	const double gap = 0.1, dhat = 0.18;
	const Cell cell = GENERATE(Cell::Hex, Cell::Tet, Cell::Prism);
	CAPTURE(int(cell));

	// The upper cube stands on its corner. Its other vertices and the edges of the lower cube are far away.
	const Eigen::Matrix3d R = Eigen::Quaterniond::FromTwoVectors(Eigen::Vector3d(1, 1, 1), Eigen::Vector3d(0, 0, 1)).toRotationMatrix();
	const Eigen::Vector3d tip(0.5, 0.207, 1 + gap);
	TempDirectory dir;
	json state = opt_state("", R"({"type": "NeoHookean", "E": 1000, "nu": 0.3})"_json);
	state["geometry"] = json::array();
	state["geometry"].push_back({{"mesh", dir.write("lower.msh", grid_mesh(cell, 1))}, {"surface_selection", R"([{"id": 3, "axis": "-z", "position": 0.01}, {"id": 1, "axis": "z", "position": 0.01}])"_json}});
	state["geometry"].push_back({{"mesh", dir.write("upper.msh", grid_mesh(cell, 1, [&](const Eigen::Vector3d &p) { return Eigen::Vector3d(R * p + tip); }))}, {"surface_selection", R"([{"id": 4, "axis": "z", "position": 2}, {"id": 2, "axis": "-z", "position": 2}])"_json}});
	// Without fixed nodes the adjoint system is singular.
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 3, "value": [0, 0, 0]}, {"id": 4, "value": [0, 0, 0]}]})"_json;
	state["contact"] = R"({"enabled": true, "use_convergent_formulation": true, "dhat": 0.01})"_json;
	state["solver"]["contact"] = R"({"barrier_stiffness": 100})"_json;

	json functional = R"([{"type": "layer_thickness", "state": 0, "boundary_ids": [1, 2, 3, 4]}])"_json;
	functional[0]["dhat"] = dhat;
	OptScene scene({state}, shape_variable, functional);
	CHECK(scene.value(scene.x) == Catch::Approx(std::pow(gap * gap - dhat * dhat, 2)).epsilon(1e-10));
	check_gradient(scene, scene.x, 1e-6, 1e-6);
}

TEST_CASE("contact objectives need vertices on the selected surfaces", "[objectives]")
{
	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.02);
	json functional = GENERATE(
		R"([{"type": "quadratic_contact_force_norm", "state": 0, "dhat": 0.05}])"_json,
		R"([{"type": "log_contact_force_norm", "state": 0, "dhat": 0.05}])"_json,
		R"([{"type": "layer_thickness", "state": 0, "dhat": 0.05}])"_json);
	CAPTURE(functional.dump());
	const std::string option = functional[0]["type"] == "layer_thickness" ? "boundary_ids" : "surface_selection";
	const auto evaluate = [&](const std::vector<int> &ids) {
		functional[0][option] = ids;
		OptScene scene({state}, shape_variable, functional);
		return scene.value(scene.x);
	};
	state["boundary_conditions"]["dirichlet_boundary"].push_back(R"({"id": 4, "value": [0, 0]})"_json);
	CHECK(evaluate({2, 14}) > 0);
	CHECK_THROWS(evaluate({77}));
	CHECK_THROWS(evaluate(std::vector<int>()));
}

// The simulation has no loads and no contact, the distance of the blocks is only in the range of the objective.
TEST_CASE("contact force objective in small units", "[objectives]")
{
	const double scale = GENERATE(1., 1e-7);
	CAPTURE(scale);
	TempDirectory dir;
	const auto scaled = [&](const std::string &name, GridMesh mesh) {
		for (Eigen::Vector3d &v : mesh.vertices)
			v *= scale;
		return dir.write(name, mesh);
	};
	json state = opt_state("", R"({"type": "NeoHookean", "E": 1, "nu": 0.3})"_json);
	state["geometry"] = json::array();
	state["geometry"].push_back({{"mesh", scaled("upper.msh", block(Cell::Triangle, 2, {0.13, 0.1}, {0.8, 0.5}, 1))}, {"surface_selection", {{{"threshold", 1e-6 * scale}}}}});
	state["geometry"].push_back({{"mesh", scaled("lower.msh", block(Cell::Triangle, 2, {0, -0.5}, {1, 0.5}, 2))}, {"surface_selection", {{{"threshold", 1e-6 * scale}, {"id_offset", 10}}}}});
	state["contact"] = {{"enabled", true}, {"use_convergent_formulation", true}, {"dhat", 1e-3 * scale}};
	state["solver"]["contact"] = R"({"barrier_stiffness": 100})"_json;
	state["boundary_conditions"]["dirichlet_boundary"] = R"([{"id": 4, "value": [0, 0]}, {"id": 12, "value": [0, 0]}])"_json;

	json functional = R"([{"type": "quadratic_contact_force_norm", "state": 0, "surface_selection": [2, 14]}])"_json;
	functional[0]["dhat"] = 0.2 * scale;
	OptScene scene({state}, shape_variable, functional);
	const double value = scene.value(scene.x);
	REQUIRE(value > 0);

	const Eigen::VectorXd direction = scale * some_direction(scene.x.size());
	const double derivative = scene.gradient(scene.x).dot(direction) / value;
	for (const double step : {1e-3, 1e-4})
	{
		const double fd = (scene.value(scene.x + step * direction) - scene.value(scene.x - step * direction)) / (2 * step) / value;
		CAPTURE(step, derivative, fd);
		CHECK(std::abs(fd) > 1e-2);
		CHECK(std::abs(derivative - fd) <= 100 * step * step * std::abs(fd));
	}
}

namespace
{
	/// Bends the vertical edges and moves the vertices of the top, so that the quads are not parallelograms and not flat.
	Eigen::Vector3d distort(const Eigen::Vector3d &p)
	{
		return {p(0) * (1 + 0.5 * p(1)) + 0.1 * p(2), p(1) + 0.2 * p(0) * p(2), p(2) * (1 + 0.4 * p(0) - 0.3 * p(1) + 0.5 * p(0) * p(1))};
	}
} // namespace

// The side x = 0 of the cube is mapped to the trapezoid 0 <= y <= 1, 0 <= z <= 1 + y.
TEST_CASE("surface objective on quadrilaterals that are not parallelograms", "[objectives]")
{
	const Cell cell = GENERATE(Cell::Hex, Cell::Pyramid, Cell::Tet);
	CAPTURE(int(cell));
	TempDirectory dir;
	const GridMesh mesh = grid_mesh(cell, 1, [](const Eigen::Vector3d &p) { return Eigen::Vector3d(p(0), p(1), p(2) * (1 + p(1))); });
	json state = opt_state(dir.write("mesh.msh", mesh), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": ["y-1", 0, 0]}]})"_json;

	// Integral of (y - 1)^2 (1 + y).
	OptScene scene({state}, elastic_variable, R"([{"type": "displacement-target", "state": 0, "surface_selection": [1], "target_displacement": [0, 0, 0]}])"_json);
	CHECK(scene.value(scene.x) == Catch::Approx(5. / 12).epsilon(1e-10));
}

TEST_CASE("shape gradient of a surface objective with surface loads", "[objectives]")
{
	const Cell cell = GENERATE(Cell::Quad, Cell::Tet, Cell::Hex, Cell::Prism, Cell::Pyramid);
	CAPTURE(int(cell));
	const bool is_volume = cell != Cell::Quad;

	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(cell, is_volume ? 1 : 2, distort)), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
	// By the position: the sides of the distorted mesh are not flat.
	state["geometry"]["surface_selection"] = R"([{"id": 1, "axis": "-x", "position": 0.15, "relative": false}])"_json;
	state["geometry"]["surface_selection"].push_back(is_volume ? R"({"id": 3, "axis": "x", "position": 0.95, "relative": false})"_json : R"({"id": 3, "axis": "x", "position": 0.9, "relative": false})"_json);
	state["boundary_conditions"] = is_volume
									   ? R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0, 0]}], "neumann_boundary": [{"id": 3, "value": [0.5, 1, -0.7]}]})"_json
									   : R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}], "neumann_boundary": [{"id": 3, "value": [0.5, 1]}]})"_json;
	json functional = R"([{"type": "displacement-target", "state": 0, "surface_selection": [3]}])"_json;
	functional[0]["target_displacement"] = is_volume ? json({0.1, 0.2, -0.1}) : json({0.1, 0.2});

	OptScene scene({state}, shape_variable, functional);
	check_gradient(scene, scene.x, 1e-4, 1e-5);
	check_gradient(scene, scene.x, 1e-5, 1e-6);
}

// The loads and the material are zero or different at t = 0, a static problem is solved at t = 1.
TEST_CASE("shape gradient of a static simulation with values that depend on time", "[objectives]")
{
	const std::string load = GENERATE("rhs", "surface", "pressure", "material");
	const bool linear = GENERATE(true, false);
	CAPTURE(load, linear);
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), R"({"E": 10, "nu": 0.3})"_json);
	state["materials"]["type"] = linear ? "LinearElasticity" : "NeoHookean";
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}]})"_json;
	if (load == "rhs")
		state["boundary_conditions"]["rhs"] = {0, "t"};
	else if (load == "surface")
		state["boundary_conditions"]["neumann_boundary"] = R"([{"id": 3, "value": ["0.2*t", "0.5*t"]}])"_json;
	else if (load == "pressure")
		state["boundary_conditions"]["pressure_boundary"] = R"([{"id": 3, "value": "-t"}])"_json;
	else
	{
		state["materials"]["E"] = "10*(1+t)";
		state["boundary_conditions"]["rhs"] = {0, 1};
	}
	json functional = R"([{"type": "position", "state": 0, "dim": 1}])"_json;
	if (linear)
		functional.push_back(R"({"type": "compliance", "state": 0})"_json);
	OptScene scene({state}, shape_variable, functional);
	check_gradient(scene, scene.x, 1e-4, 1e-5);
	check_gradient(scene, scene.x, 1e-5, 1e-6);
}

// The end of the loaded side is fixed, its position changes the pressure force of the next node.
TEST_CASE("shape gradient with a pressure next to a fixed side", "[objectives]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	CAPTURE(int(cell));
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(cell, 2)), R"({"type": "NeoHookean", "E": 10, "nu": 0.3})"_json);
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}], "pressure_boundary": [{"id": 4, "value": 1}]})"_json;
	if (cell == Cell::Tet)
		state["boundary_conditions"]["dirichlet_boundary"][0]["value"] = {0, 0, 0};
	OptScene scene({state}, shape_variable, R"([{"type": "position", "state": 0, "dim": 1}])"_json);
	check_gradient(scene, scene.x, 1e-4, 1e-5);
	check_gradient(scene, scene.x, 1e-5, 1e-6);
}

// The end of the loaded side is free, so the pressure has no potential.
TEST_CASE("adjoint systems that are not symmetric with a solver for symmetric matrices", "[objectives]")
{
	const bool transient_problem = GENERATE(false, true);
	const std::string adjoint_solver = GENERATE("Eigen::SparseLU", "Eigen::SimplicialLDLT");
	CAPTURE(transient_problem, adjoint_solver);
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), R"({"type": "NeoHookean", "E": 10, "nu": 0.3, "rho": 1})"_json);
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}], "pressure_boundary": [{"id": 4, "value": 1}]})"_json;
	state["solver"]["adjoint_linear"]["solver"] = adjoint_solver;
	if (transient_problem)
		state["time"] = R"({"time_steps": 3, "dt": 0.5})"_json;
	json functional = R"([{"type": "position", "state": 0, "dim": 1}])"_json;
	if (transient_problem)
		functional[0] = transient("uniform", functional[0]);
	OptScene scene({state}, elastic_variable, functional);
	check_gradient(scene, scene.x, 1e-3, 1e-5);
	check_gradient(scene, scene.x, 1e-4, 1e-6);
}

// The adhesion pulls the free upper block down and slows its sliding.
TEST_CASE("gradient of a transient simulation with adhesion", "[objectives]")
{
	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.03);
	state["contact"] = R"({"enabled": true, "use_convergent_formulation": true, "dhat": 0.01,
		"adhesion": {"adhesion_enabled": true, "dhat_p": 0.02, "dhat_a": 0.06, "adhesion_strength": 1,
			"tangential_adhesion_coefficient": 0.5, "epsa": 0.1}})"_json;
	state["time"] = R"({"time_steps": 3, "dt": 0.01})"_json;
	state["initial_conditions"] = R"({"velocity": [{"id": 1, "value": [0.1, 0]}]})"_json;

	const json functional = json::array({transient("uniform", R"({"type": "displacement-target", "state": 0, "surface_selection": [1, 2, 3, 4], "target_displacement": [0.1, 0.1]})"_json)});
	OptScene scene({state}, shape_variable, functional);
	check_gradient(scene, scene.x, 1e-5, 1e-6);
}

// The top of the lower block is fixed, so every adhesion pair contains fixed vertices, and the
// objective depends on their displacement.
TEST_CASE("gradient of a static simulation with adhesion next to fixed vertices", "[objectives]")
{
	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.03);
	state["contact"] = R"({"enabled": true, "use_convergent_formulation": true, "dhat": 0.01,
		"adhesion": {"adhesion_enabled": true, "dhat_p": 0.02, "dhat_a": 0.06, "adhesion_strength": 100}})"_json;
	state["boundary_conditions"]["dirichlet_boundary"].push_back(R"({"id": 4, "value": [0, 0]})"_json);
	state["boundary_conditions"]["dirichlet_boundary"].push_back(R"({"id": 14, "value": [0, 0]})"_json);

	OptScene scene({state}, shape_variable, R"([{"type": "displacement-target", "state": 0, "target_displacement": [0.1, 0.1]}])"_json);
	check_gradient(scene, scene.x, 1e-6, 1e-5);
}

// The pressure acts on the deformed surface, so the problem is not linear although the material is.
TEST_CASE("gradient of linear elasticity with a pressure boundary", "[objectives]")
{
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 3)), R"({"type": "LinearElasticity", "E": 1, "nu": 0.3})"_json);
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}], "pressure_boundary": [{"id": 4, "value": 0.1}]})"_json;

	OptScene scene({state}, elastic_variable, R"([{"type": "position", "state": 0, "dim": 1}])"_json);
	check_gradient(scene, scene.x, 1e-5, 1e-6);
}

// The coefficient cannot be negative, so the derivative at 0 is compared with one-sided differences.
TEST_CASE("gradient with respect to a friction coefficient of 0", "[objectives]")
{
	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.02);
	state["time"] = R"({"time_steps": 3, "dt": 0.01})"_json;
	state["initial_conditions"] = R"({"velocity": [{"id": 1, "value": [1, 0]}]})"_json;

	const json functional = json::array({transient("uniform", R"({"type": "position", "state": 0, "dim": 0, "volume_selection": [1]})"_json)});
	OptScene scene({state}, R"([{"type": "friction", "state": 0, "composition": []}])"_json, functional);
	REQUIRE(scene.x.size() == 1);
	REQUIRE(scene.x(0) == 0);

	const auto value = [&](const double mu) { return scene.value(Eigen::VectorXd::Constant(1, mu)); };
	const double derivative = scene.gradient(scene.x)(0);
	const double h = 1e-4;
	const double fd = (-3 * value(0) + 4 * value(h) - value(2 * h)) / (2 * h);
	CAPTURE(derivative, fd);
	CHECK(std::abs(fd) > 1e-8);
	CHECK(std::abs(derivative - fd) <= 1e-4 * std::abs(fd));
}

// The collision mesh has a vertex in the middle of every quadrilateral face, which is not a node.
TEST_CASE("gradient with respect to the friction coefficient of hexahedra", "[objectives]")
{
	const auto cube = [](const int n, const Eigen::Vector3d &corner, const Eigen::Vector3d &size, const int body) {
		return grid_mesh(
			Cell::Hex, n,
			[=](const Eigen::Vector3d &p) -> Eigen::Vector3d { return corner + size.cwiseProduct(p); },
			[=](const Eigen::Vector3d &) { return body; });
	};
	TempDirectory dir;
	json state = two_blocks(dir, /*gap=*/0.02);
	state["geometry"][0]["mesh"] = dir.write("upper_hex.msh", cube(1, {0.13, 0.02, 0.17}, {0.6, 0.5, 0.7}, 1));
	state["geometry"][1]["mesh"] = dir.write("lower_hex.msh", cube(2, {0, -0.5, 0}, {1, 0.5, 1}, 2));
	state["boundary_conditions"]["dirichlet_boundary"][0]["value"] = {0, 0, 0};
	state["contact"]["friction_coefficient"] = 0.2;
	state["time"] = R"({"time_steps": 3, "dt": 0.01})"_json;
	state["initial_conditions"] = R"({"velocity": [{"id": 1, "value": [1, 0, 0.5]}]})"_json;

	const json functional = json::array({transient("uniform", R"({"type": "position", "state": 0, "dim": 0, "volume_selection": [1]})"_json)});
	OptScene scene({state}, R"([{"type": "friction", "state": 0, "composition": []}])"_json, functional);
	REQUIRE(scene.x.size() == 1);
	REQUIRE(scene.x(0) == 0.2);
	check_gradient(scene, scene.x, 1e-4, 1e-4);
}

TEST_CASE("time integration of an objective", "[objectives]")
{
	const Eigen::VectorXd x = Eigen::VectorXd::Zero(1);
	const double dt = 0.5; // 4 steps, up to t = 2
	const auto integral = [&](const std::string &type, const std::function<double(double)> &f) {
		return TransientForm({}, 4, dt, type, {}, std::make_shared<PrescribedForm>([&](const int step) { return f(step * dt); })).value(x);
	};

	for (const std::string type : {"uniform", "trapezoidal", "simpson"})
	{
		CAPTURE(type);
		CHECK(integral(type, [](double) { return 3.; }) == Catch::Approx(6));
	}
	CHECK(integral("trapezoidal", [](const double t) { return t; }) == Catch::Approx(2));
	CHECK(integral("simpson", [](const double t) { return t * t * t; }) == Catch::Approx(4));

	const auto constant = std::make_shared<PrescribedForm>([](int) { return 1.; });
	const auto create = [&](const int time_steps, const std::string &type, const std::vector<int> &steps) {
		TransientForm({}, time_steps, dt, type, steps, constant);
	};
	REQUIRE_NOTHROW(create(4, "steps", {1, 4}));
	REQUIRE_THROWS(create(4, "steps", {5}));
	REQUIRE_THROWS(create(4, "steps", {-1}));
	REQUIRE_THROWS(create(4, "steps", {}));
	REQUIRE_THROWS(create(3, "simpson", {})); // needs an even number of steps
	REQUIRE_THROWS(integral("unknown", [](double) { return 1.; }));
}

// These rules also use the initial state, which depends on the variables.
TEST_CASE("gradient of time integrals with the initial state", "[objectives]")
{
	const std::string type = GENERATE("trapezoidal", "simpson");
	const std::string variable = GENERATE("shape", "initial");
	const bool fixed_side = GENERATE(false, true);
	CAPTURE(type, variable, fixed_side);

	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), R"({"type": "NeoHookean", "E": 100, "nu": 0.3, "rho": 1})"_json);
	state["boundary_conditions"] = R"({"rhs": [0, 1]})"_json;
	// The initial values of the nodes of this side are variables too.
	if (fixed_side)
		state["boundary_conditions"]["dirichlet_boundary"] = R"([{"id": 1, "value": [0, 0]}])"_json;
	state["time"] = R"({"time_steps": 4, "dt": 0.05})"_json;

	json variables = R"([{"state": 0, "composition": []}])"_json;
	variables[0]["type"] = variable;
	OptScene scene({state}, variables, json::array({transient(type, R"({"type": "displacement-target", "state": 0, "target_displacement": [0.1, 0.1]})"_json)}));
	check_gradient(scene, scene.x, 1e-3, 2e-5);
	check_gradient(scene, scene.x, 1e-4, 1e-6);
}

TEST_CASE("minimal distance to a target rejects steps outside of the simulation", "[objectives]")
{
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 1)), R"({"type": "NeoHookean", "E": 100, "nu": 0.3, "rho": 1})"_json);
	state["boundary_conditions"] = R"({"rhs": [0, 1]})"_json;
	state["time"] = R"({"time_steps": 2, "dt": 0.1})"_json;

	json functional = R"([{"type": "min-dist-target", "state": 0, "target": [0.5, 1]}])"_json;
	const json initial = R"([{"type": "initial", "state": 0, "composition": []}])"_json;
	functional[0]["steps"] = {1, 2};
	REQUIRE_NOTHROW(OptScene({state}, initial, functional));
	functional[0]["steps"] = {1, 3};
	REQUIRE_THROWS(OptScene({state}, initial, functional));
	functional[0]["steps"] = json::array();
	REQUIRE_THROWS(OptScene({state}, initial, functional));
}

// The time integral of the harmonic sum 1 / (1 / J_1 + 1 / J_2 + ...).
TEST_CASE("gradient of the harmonic sum over time steps", "[objectives]")
{
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), R"({"type": "NeoHookean", "E": 100, "nu": 0.3, "rho": 1})"_json);
	state["boundary_conditions"] = R"({"rhs": [0, 1], "dirichlet_boundary": [{"id": 1, "value": [0, 0]}]})"_json;
	state["time"] = R"({"time_steps": 3, "dt": 0.1})"_json;

	const json objective = R"({"type": "displacement-target", "state": 0, "target_displacement": [0.1, 0.1], "weight": 2})"_json;
	json functional = transient("uniform", objective);
	functional["type"] = "proxy_transient_integral";
	functional["steps"] = {1, 3, 3};
	OptScene scene({state}, shape_variable, json::array({functional}));

	double inverse = 0;
	for (const int step : {1, 3, 3})
	{
		json one = transient("steps", objective);
		one["steps"] = {step};
		OptScene single({state}, shape_variable, json::array({one}));
		inverse += 1 / single.value(single.x);
	}
	CHECK(scene.value(scene.x) == Catch::Approx(1 / inverse).epsilon(1e-10));
	check_gradient(scene, scene.x, 1e-5, 1e-6);
}

// The vertices are moved only along the loaded side, which stays straight, so that the direction of
// the load does not change. The load is normal to the shape before the step, not to the solution.
TEST_CASE("shape gradient with quadratic displacements and a normal load", "[objectives]")
{
	const std::string material = GENERATE("LinearElasticity", "NeoHookean");
	const bool is_transient = GENERATE(false, true);
	if (is_transient && material == "LinearElasticity")
		return; // not supported
	const int order = GENERATE(1, 2);
	CAPTURE(material, is_transient, order);

	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", material}, {"E", 10}, {"nu", 0.3}, {"rho", 1}});
	state["space"]["discr_order"] = order;
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}],
		"normal_aligned_neumann_boundary": [{"id": 4, "value": 0.5}], "neumann_boundary": [{"id": 3, "value": [0, 0.3]}]})"_json;
	json functional = R"({"type": "position", "state": 0, "dim": 1})"_json;
	if (is_transient)
	{
		state["time"] = R"({"time_steps": 1, "dt": 0.1})"_json; // the load is not lagged in the first step
		functional = transient("uniform", functional);
	}

	json variable = shape_variable;
	variable[0]["active_dimensions"] = {0};
	OptScene scene({state}, variable, json::array({functional}));
	check_gradient(scene, scene.x, 1e-4, 1e-6);
}

TEST_CASE("shape gradient of a scalar problem with a flux", "[objectives]")
{
	const int order = GENERATE(1, 2);
	CAPTURE(order);
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), R"({"type": "Laplacian"})"_json);
	state["space"]["discr_order"] = order;
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": 0}], "neumann_boundary": [{"id": 3, "value": 0.7}, {"id": 4, "value": 0.2}], "rhs": 1})"_json;
	OptScene scene({state}, shape_variable, R"([{"type": "dirichlet_energy", "state": 0}])"_json);
	check_gradient(scene, scene.x, 1e-6, 1e-6);
}

TEST_CASE("transient gradient does not depend on the start time", "[objectives]")
{
	const auto gradient = [](const double t0, const std::string &load) {
		TempDirectory dir;
		json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), R"({"type": "NeoHookean", "E": 10, "nu": 0.3, "rho": 1})"_json);
		state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}], "normal_aligned_neumann_boundary": [{"id": 4}]})"_json;
		state["boundary_conditions"]["normal_aligned_neumann_boundary"][0]["value"] = load;
		state["time"] = R"({"time_steps": 3, "dt": 0.1})"_json;
		state["time"]["t0"] = t0;
		OptScene scene({state}, shape_variable, json::array({transient("uniform", R"({"type": "position", "state": 0, "dim": 1})"_json)}));
		return scene.gradient(scene.x);
	};

	const Eigen::VectorXd reference = gradient(0, "5 * t");
	const Eigen::VectorXd shifted = gradient(2, "5 * (t - 2)");
	CHECK(reference.norm() > 1e-3);
	CHECK((reference - shifted).norm() <= 1e-9 * reference.norm());
}

TEST_CASE("target needs a reference with the same elements", "[objectives]")
{
	TempDirectory dir;
	const json material = R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json;
	const auto left_or_right = [](const Eigen::Vector3d &c) { return c(0) < 0.5 ? 1 : 2; };
	const auto mostly_left = [](const Eigen::Vector3d &c) { return c(0) < 0.75 ? 1 : 2; };
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 4, nullptr, left_or_right)), material);
	state["boundary_conditions"] = R"({"rhs": [0, 1], "dirichlet_boundary": [{"id": 1, "value": [0, 0]}]})"_json;

	const json functional = R"([{"type": "target", "state": 0, "target_state": 1}])"_json;
	REQUIRE_NOTHROW(OptScene({state, state}, elastic_variable, functional));

	json other = state;
	SECTION("fewer elements")
	{
		other["geometry"]["mesh"] = dir.write("other.msh", grid_mesh(Cell::Triangle, 2, nullptr, left_or_right));
	}
	SECTION("same number of elements, but not in each body")
	{
		other["geometry"]["mesh"] = dir.write("other.msh", grid_mesh(Cell::Triangle, 4, nullptr, mostly_left));
	}
	REQUIRE_THROWS_WITH(OptScene({state, other}, elastic_variable, functional), Catch::Matchers::ContainsSubstring("surface_selection"));
}

TEST_CASE("target compares only the bodies on the selected surface", "[objectives]")
{
	// Body 1 has the sides 1 to 4, body 2 the sides 11 to 14.
	TempDirectory dir;
	const auto two_bodies = [&](const std::string &name, const int n_left, const double load) {
		json state = opt_state("", R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
		state["geometry"] = json::array();
		state["geometry"].push_back({{"mesh", dir.write(name + "_left.msh", block(Cell::Triangle, n_left, {0, 0}, {1, 1}, 1))}, {"surface_selection", R"([{"threshold": 1e-6}])"_json}});
		state["geometry"].push_back({{"mesh", dir.write(name + "_right.msh", block(Cell::Triangle, 2, {2, 0}, {1, 1}, 2))}, {"surface_selection", R"([{"threshold": 1e-6, "id_offset": 10}])"_json}});
		state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}, {"id": 11, "value": [0, 0]}]})"_json;
		state["boundary_conditions"]["rhs"] = {0, load};
		return state;
	};
	const json state = two_bodies("mesh", 2, 1);
	json functional = R"([{"type": "target", "state": 0, "target_state": 1, "surface_selection": [13]}])"_json;

	SECTION("other bodies can have another mesh")
	{
		const int n_left = GENERATE(1, 3);
		SECTION("all bodies") {}
		SECTION("given bodies")
		{
			functional[0]["reference_cached_body_ids"] = {2};
		}
		OptScene scene({state, two_bodies("reference", n_left, 0.5)}, elastic_variable, functional);
		check_gradient(scene, scene.x, 1e-4, 1e-6);
	}
	SECTION("a selected surface of a body that is not compared")
	{
		functional[0]["reference_cached_body_ids"] = {2};
		functional[0]["surface_selection"] = {3, 13};
		const json reference = two_bodies("reference", GENERATE(1, 2, 3), 0.5);
		REQUIRE_THROWS_WITH(OptScene({state, reference}, elastic_variable, functional), Catch::Matchers::ContainsSubstring("reference_cached_body_ids"));
	}
}

TEST_CASE("soft constraint with power 1", "[objectives]")
{
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
	state["boundary_conditions"] = R"({"rhs": [0, 1], "dirichlet_boundary": [{"id": 1, "value": [0, 0]}]})"_json;

	// The volume is 1.
	json functional = R"([{"type": "soft_constraint", "power": 1, "objective": {"type": "volume", "state": 0}}])"_json;

	SECTION("above")
	{
		functional[0]["soft_bound"] = {0.2, 0.7};
		OptScene scene({state}, shape_variable, functional);
		CHECK(scene.value(scene.x) == Catch::Approx(0.3));
		check_gradient(scene, scene.x, 1e-6, 1e-6);
	}
	SECTION("below")
	{
		functional[0]["soft_bound"] = {1.2, 1.7};
		OptScene scene({state}, shape_variable, functional);
		CHECK(scene.value(scene.x) == Catch::Approx(0.2));
		check_gradient(scene, scene.x, 1e-6, 1e-6);
	}
	SECTION("inside")
	{
		functional[0]["soft_bound"] = {0.2, 1.7};
		OptScene scene({state}, shape_variable, functional);
		CHECK(scene.value(scene.x) == 0);
		CHECK(scene.gradient(scene.x).norm() == 0);
	}
	SECTION("reversed bounds")
	{
		functional[0]["soft_bound"] = {1.7, 0.2};
		REQUIRE_THROWS(OptScene({state}, shape_variable, functional));
	}
}

namespace
{
	/// A periodic cell that is stretched by a macroscopic displacement gradient.
	json periodic_cell(const TempDirectory &dir)
	{
		// Only interior vertices are moved, so that opposite sides match.
		const auto map = [](const Eigen::Vector3d &p) -> Eigen::Vector3d {
			const double bump = p(0) * (1 - p(0)) * p(1) * (1 - p(1));
			return p + Eigen::Vector3d(0.5 * bump, 0.3 * bump, 0);
		};
		json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 3, map)), R"({"type": "NeoHookean", "E": 10, "nu": 0.3})"_json);
		state["boundary_conditions"] = R"({"periodic": [{"boundary_ids": [1, 3]}, {"boundary_ids": [2, 4]}]})"_json;
		state["constraints"] = R"({"macro_displacement_gradient": {"value": [[0, 0], [0, -0.1]], "fixed_components": [3]}})"_json;
		return state;
	}
} // namespace

TEST_CASE("gradient of geometric objectives with a periodic shape", "[objectives]")
{
	const json functional = GENERATE(
		R"([{"type": "AMIPS", "state": 0}])"_json,
		R"([{"type": "boundary_smoothing", "state": 0}])"_json,
		R"([{"type": "boundary_smoothing", "state": 0, "scale_invariant": false}])"_json,
		R"([{"type": "collision_barrier", "state": 0, "dhat": 0.4}])"_json,
		R"([{"type": "layer_thickness", "state": 0, "dhat": 1.3, "boundary_ids": [2, 4]}])"_json,
		R"([{"type": "deformed_collision_barrier", "state": 0, "dhat": 0.4}])"_json,
		R"([{"type": "stress", "state": 0, "dimensions": [1, 1]}])"_json);
	CAPTURE(functional.dump());

	TempDirectory dir;
	const json variable = R"([{"type": "periodic-shape", "state": 0, "composition": []}])"_json;
	json cell = periodic_cell(dir);
	cell["constraints"]["zero_mean"] = true; // otherwise the adjoint system is singular
	OptScene scene({cell}, variable, functional);
	const Eigen::VectorXd x = scene.x + 0.01 * some_direction(scene.x.size()).cwiseAbs2();
	check_gradient(scene, x, 1e-6, 1e-5);
}

TEST_CASE("gradient of a periodic cell with linear constraints", "[objectives]")
{
	const std::string type = GENERATE("shape", "periodic-shape");
	const std::string objective = GENERATE("homo_disp_grad", "stress", "position");
	CAPTURE(type, objective);
	TempDirectory dir;
	json cell = periodic_cell(dir);
	// Without a stiff part the displacement would be linear for every shape.
	const auto map = [](const Eigen::Vector3d &p) -> Eigen::Vector3d {
		const double bump = p(0) * (1 - p(0)) * p(1) * (1 - p(1));
		return p + Eigen::Vector3d(0.5 * bump, 0.3 * bump, 0);
	};
	cell["geometry"]["mesh"] = dir.write("two_bodies.msh", grid_mesh(Cell::Triangle, 3, map, [](const Eigen::Vector3d &c) { return c.x() < 0.5 && c.y() < 0.4 ? 1 : 2; }));
	json stiff = cell["materials"], soft = cell["materials"];
	stiff["id"] = 1;
	stiff["E"] = 40;
	soft["id"] = 2;
	cell["materials"] = {stiff, soft};

	const auto constrain_vertices = [&]() {
		// The displacements of two vertices, without the macroscopic part
		const std::string path = (dir.path() / "constraint.hdf5").string();
		Eigen::MatrixXd A = Eigen::MatrixXd::Zero(2, 16), b(2, 2);
		A(0, 5) = A(1, 10) = 1;
		b << 0.01, -0.02, 0.03, 0.01;
		h5pp::File file(path, h5pp::FileAccess::REPLACE);
		file.writeDataset(A, "A");
		file.writeDataset(b, "b");
		cell["constraints"]["hard"] = json::array({path});
	};

	json variable = json::array({{{"type", type}, {"state", 0}, {"composition", json::array()}}});
	if (type == "shape") // opposite sides must match
		variable[0]["active_geometry_nodes"] = R"({"type": "interior", "selection": [1, 2]})"_json;
	json functional = json::array({{{"type", objective}, {"state", 0}}});
	if (objective == "position")
		functional[0]["dim"] = 0;
	else
		functional[0]["dimensions"] = objective == "stress" ? json{1, 1} : json{0, 0};

	SECTION("zero mean")
	{
		cell["constraints"]["zero_mean"] = true;
		OptScene scene({cell}, variable, functional);
		if (objective == "position") // changes with a translation
			CHECK_THROWS_WITH(scene.gradient(scene.x), Catch::Matchers::ContainsSubstring("constraints/zero_mean"));
		else
			check_gradient(scene, scene.x, 1e-6, 1e-5);
	}
	SECTION("hard constraint")
	{
		constrain_vertices();
		if (type == "shape")
		{
			REQUIRE_THROWS_WITH(OptScene({cell}, variable, functional), Catch::Matchers::ContainsSubstring("constraints/hard"));
		}
		else
		{
			OptScene scene({cell}, variable, functional);
			check_gradient(scene, scene.x, 1e-6, 1e-5);
		}
	}
	SECTION("Dirichlet condition at a corner")
	{
		cell["geometry"]["point_selection"] = R"([{"id": 7, "box": [[-0.1, -0.1], [0.1, 0.1]]}])"_json;
		cell["boundary_conditions"]["dirichlet_boundary"] = R"([{"id": 7, "value": [0.01, -0.02]}])"_json;
		OptScene scene({cell}, variable, functional);
		check_gradient(scene, scene.x, 1e-6, 1e-5);
	}
	SECTION("zero mean and hard constraint")
	{
		cell["constraints"]["zero_mean"] = true;
		constrain_vertices();
		REQUIRE_THROWS_WITH(OptScene({cell}, variable, functional), Catch::Matchers::ContainsSubstring(type == "shape" ? "constraints/hard" : "constraints/zero_mean"));
	}
	SECTION("material")
	{
		cell["constraints"]["zero_mean"] = true;
		REQUIRE_THROWS_WITH(OptScene({cell}, elastic_variable, functional), Catch::Matchers::ContainsSubstring("constraints/macro_displacement_gradient"));
	}
}

namespace
{
	/// A square with n cells per side; the surface objectives do not use the simulation.
	json square(const TempDirectory &dir, const int n, const std::function<int(const Eigen::Vector3d &)> &body = nullptr)
	{
		json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, n, nullptr, body)), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
		state["boundary_conditions"] = R"({"rhs": [0, 1], "dirichlet_boundary": [{"id": 1, "value": [0, 0]}]})"_json;
		return state;
	}

	/// The vertices, and the index of the one at a position.
	int vertex_at(const OptScene &scene, const double px, const double py)
	{
		Eigen::MatrixXd V;
		scene.opt.varforms[0]->get_vertices(V);
		Eigen::Index vertex;
		REQUIRE((V.rowwise() - Eigen::RowVector2d(px, py)).rowwise().norm().minCoeff(&vertex) < 1e-10);
		return vertex;
	}
} // namespace

TEST_CASE("boundary smoothing does not see interior vertices", "[objectives]")
{
	const bool scale_invariant = GENERATE(true, false);
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	CAPTURE(scale_invariant, int(cell));

	TempDirectory dir;
	json state = square(dir, 2);
	if (cell == Cell::Tet)
	{
		dir.write("mesh.msh", grid_mesh(Cell::Tet, 2));
		state["boundary_conditions"] = R"({"rhs": [0, 1, 0], "dirichlet_boundary": [{"id": 1, "value": [0, 0, 0]}]})"_json;
	}
	json functional = R"([{"type": "boundary_smoothing", "state": 0}])"_json;
	functional[0]["scale_invariant"] = scale_invariant;
	OptScene scene({state}, shape_variable, functional);

	const int dim = cell == Cell::Tet ? 3 : 2;
	Eigen::MatrixXd V;
	scene.opt.varforms[0]->get_vertices(V);
	Eigen::Index center;
	REQUIRE((V.array() - 0.5).matrix().rowwise().norm().minCoeff(&center) < 1e-10);

	Eigen::VectorXd moved = scene.x;
	moved.segment(center * dim, dim).array() += 0.05;
	const double value = scene.value(scene.x);
	CHECK(value > 0);
	CHECK(scene.value(moved) == Catch::Approx(value).epsilon(1e-12));

	const Eigen::VectorXd gradient = scene.gradient(moved);
	CHECK(gradient.norm() > 0);
	CHECK(gradient.segment(center * dim, dim).norm() == 0);
}

// At a corner of the unit square the sum of the two edge vectors is (1, 1) and the sum of their
// lengths is 2.
TEST_CASE("options of the boundary smoothing", "[objectives]")
{
	const double power = GENERATE(1., 2., 2.5);
	CAPTURE(power);

	TempDirectory dir;
	json functional = R"([{"type": "boundary_smoothing", "state": 0}])"_json;
	functional[0]["power"] = power;

	SECTION("all dimensions")
	{
		OptScene scene({square(dir, 1)}, shape_variable, functional);
		CHECK(scene.value(scene.x) == Catch::Approx(4 * std::pow(std::sqrt(0.5), power)));
		check_gradient(scene, scene.x + 0.1 * some_direction(scene.x.size()), 1e-6, 1e-6);
	}
	SECTION("one dimension")
	{
		functional[0]["dimensions"] = {0};
		OptScene scene({square(dir, 1)}, shape_variable, functional);
		CHECK(scene.value(scene.x) == Catch::Approx(4 * std::pow(0.5, power)));
		check_gradient(scene, scene.x + 0.1 * some_direction(scene.x.size()), 1e-6, 1e-6);
	}
	SECTION("regular vertices")
	{
		// The vertices in the middle of the sides have a sum of 0.
		OptScene scene({square(dir, 2)}, shape_variable, functional);
		CHECK(scene.value(scene.x) == Catch::Approx(4 * std::pow(std::sqrt(0.5), power)));
		CHECK(scene.gradient(scene.x).allFinite());
	}
}

TEST_CASE("stress norm with a power that is not an integer", "[objectives]")
{
	const double power = GENERATE(1.5, 2., 3.5);
	CAPTURE(power);

	// One element per body and a homogeneous uniaxial stress: sigma_xx = 2, area 1.
	TempDirectory dir;
	json state = square(dir, 1);
	state["materials"] = R"({"type": "LinearElasticity", "E": 10, "nu": 0})"_json;
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": [0, 0]}, {"id": 3, "value": [0.2, 0]}]})"_json;
	json functional = R"([{"type": "stress_norm", "state": 0}])"_json;
	functional[0]["power"] = power;

	OptScene scene({state}, shape_variable, functional);
	CHECK(scene.value(scene.x) == Catch::Approx(std::pow(2, power)));
	check_gradient(scene, scene.x, 1e-5, 1e-6);
}

TEST_CASE("AMIPS of a selection of bodies", "[objectives]")
{
	TempDirectory dir;
	const json state = square(dir, 4, [](const Eigen::Vector3d &c) { return c(0) < 0.5 ? 1 : 2; });
	OptScene scene({state}, shape_variable, R"([{"type": "AMIPS", "state": 0, "volume_selection": [1]}])"_json);

	const auto moved = [&](const double px, const double py) {
		Eigen::VectorXd x = scene.x;
		x.segment(2 * vertex_at(scene, px, py), 2) += Eigen::Vector2d(0.05, 0.02);
		return x;
	};
	const double rest = scene.value(scene.x);
	const Eigen::VectorXd in_first = moved(0.25, 0.5), in_second = moved(0.75, 0.5);
	const int second = vertex_at(scene, 0.75, 0.5);
	CHECK(scene.value(in_first) > rest * (1 + 1e-6));
	CHECK(scene.value(in_second) == Catch::Approx(rest).epsilon(1e-12));

	const Eigen::VectorXd x = scene.x + 0.02 * some_direction(scene.x.size());
	check_gradient(scene, x, 1e-6, 1e-6);
	CHECK(scene.gradient(x).segment(2 * second, 2).norm() == 0);
}

namespace
{
	class RecordingForm : public ParametrizationForm
	{
	public:
		using ParametrizationForm::ParametrizationForm;

		Eigen::VectorXd post_step_x;

	protected:
		void post_step_with_param(const polysolve::nonlinear::PostStepData &data) override { post_step_x = data.x; }
		void compute_partial_gradient_with_param(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override { gradv.setZero(x.size()); }
	};
} // namespace

// The slice keeps 2 of 5 variables, so a gradient with 5 entries cannot be mapped again.
TEST_CASE("post step of a form with a slice of the variables", "[objectives]")
{
	RecordingForm form(CompositeParametrization({std::make_shared<SliceMap>(1, 3, 5)}));
	const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(5, 0, 4);
	const Eigen::VectorXd grad = Eigen::VectorXd::Ones(5);
	const json info;
	form.post_step(polysolve::nonlinear::PostStepData(0, info, x, grad));
	REQUIRE(form.post_step_x.size() == 2);
	CHECK(form.post_step_x(0) == 1);
	CHECK(form.post_step_x(1) == 2);
}

TEST_CASE("objectives reject unsupported options", "[objectives]")
{
	TempDirectory dir;

	SECTION("homogenized displacement gradient")
	{
		const json variable = R"([{"type": "periodic-shape", "state": 0, "composition": []}])"_json;
		const json functional = R"([{"type": "homo_disp_grad", "state": 0, "dimensions": [0, 0]}])"_json;
		const json cell = periodic_cell(dir);
		REQUIRE_NOTHROW(OptScene({cell}, variable, functional));
		REQUIRE_THROWS(OptScene({cell}, variable, R"([{"type": "homo_disp_grad", "state": 0}])"_json));
		REQUIRE_THROWS(OptScene({cell}, variable, R"([{"type": "homo_disp_grad", "state": 0, "dimensions": [0, 2]}])"_json));
		REQUIRE_THROWS(OptScene({square(dir, 2)}, shape_variable, functional));
	}
	SECTION("stress norm of electrostatics")
	{
		json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Tet, 1)), R"({"type": "Electrostatics", "epsilon": 1})"_json);
		state["boundary_conditions"] = R"({"rhs": 1, "dirichlet_boundary": [{"id": 1, "value": 0}]})"_json;
		REQUIRE_NOTHROW(OptScene({state}, shape_variable, R"([{"type": "stress_norm", "state": 0, "power": 2}])"_json));
		REQUIRE_THROWS(OptScene({state}, shape_variable, R"([{"type": "stress_norm", "state": 0, "power": 3}])"_json));
	}
	SECTION("material smoothing without a material variable")
	{
		const json functional = R"([{"type": "elastic_material_smoothing", "state": 0}])"_json;
		REQUIRE_NOTHROW(OptScene({square(dir, 2)}, elastic_variable, functional));
		REQUIRE_THROWS(OptScene({square(dir, 2)}, shape_variable, functional));
	}
	SECTION("material smoothing with lambda = 0")
	{
		json state = square(dir, 2);
		state["materials"]["nu"] = 0;
		OptScene scene({state}, elastic_variable, R"([{"type": "elastic_material_smoothing", "state": 0}])"_json);
		REQUIRE_THROWS(scene.value(scene.x));
	}
	SECTION("one damping variable for different damping parameters")
	{
		json state = square(dir, 2);
		dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2, nullptr, [](const Eigen::Vector3d &c) { return c(0) < 0.5 ? 1 : 2; }));
		state["materials"] = R"([{"id": 1, "type": "NeoHookean", "E": 100, "nu": 0.3, "rho": 1, "phi": 0.1, "psi": 0.2},
			{"id": 2, "type": "NeoHookean", "E": 200, "nu": 0.3, "rho": 1, "phi": 0.1, "psi": 0.2}])"_json;
		state["time"] = R"({"time_steps": 1, "dt": 0.1})"_json;
		const json variable = R"([{"type": "damping", "state": 0, "composition": []}])"_json;
		const json functional = json::array({transient("uniform", R"({"type": "position", "state": 0, "dim": 1})"_json)});
		REQUIRE_NOTHROW(OptScene({state}, variable, functional));
		state["materials"][1]["phi"] = 0.3;
		REQUIRE_THROWS(OptScene({state}, variable, functional));

		// This material has no damping parameters in the specification, the variable adds them.
		state["materials"][1] = R"({"id": 2, "type": "MooneyRivlin", "c1": 30, "c2": 10, "k": 100, "rho": 1})"_json;
		REQUIRE_THROWS_WITH(OptScene({state}, variable, functional), Catch::Matchers::ContainsSubstring("initial"));
		const json parameters = R"([{"number": 2, "initial": [0.2, 0.1]}])"_json;
		OptScene given({state}, variable, functional, parameters);
		check_gradient(given, given.x, 1e-4, 1e-5);
		state["materials"][0]["psi"] = 0;
		state["materials"][0]["phi"] = 0;
		OptScene without_damping({state}, variable, functional);
		CHECK(without_damping.x == Eigen::VectorXd::Zero(2));
	}
}

TEST_CASE("selections of geometry nodes contain all vertices of the cells", "[objectives]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Quad, Cell::Tet, Cell::Hex, Cell::Prism);
	const int dim = cell == Cell::Triangle || cell == Cell::Quad ? 2 : 3;
	// Vertices inside a grid of 2 x 2 (x 2) cells, on one side, and on the other sides
	const auto [type, count_2d, count_3d] = GENERATE(table<std::string, int, int>({{"interior", 1, 1}, {"boundary", 3, 9}, {"boundary_excluding_surface", 5, 17}}));
	CAPTURE(int(cell), type);
	TempDirectory dir;
	const json state = opt_state(dir.write("mesh.msh", grid_mesh(cell, 2)), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
	json variable = shape_variable;
	variable[0]["active_geometry_nodes"] = {{"type", type}, {"selection", {1}}};
	const OptScene scene({state}, variable, R"([{"type": "position", "state": 0, "dim": 1}])"_json);
	CHECK(scene.x.size() == dim * (dim == 2 ? count_2d : count_3d));
}

// The values depend on the position, which is allowed for vertices that do not move.
TEST_CASE("fixed sides of hexahedra can have values that depend on the position", "[objectives]")
{
	const bool moves = GENERATE(false, true);
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Hex, 2)), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
	state["boundary_conditions"] = R"({"dirichlet_boundary": [{"id": 1, "value": ["y", 0, 0]}]})"_json;
	json variable = shape_variable;
	variable[0]["active_geometry_nodes"] = {{"type", moves ? "boundary" : "interior"}, {"selection", {1}}};
	const json functional = R"([{"type": "position", "state": 0, "dim": 1}])"_json;
	if (moves)
		CHECK_THROWS_WITH(OptScene({state}, variable, functional), Catch::Matchers::ContainsSubstring("depend on x, y or z"));
	else
		CHECK_NOTHROW(OptScene({state}, variable, functional));
}

// The same marker twice counts twice, in the value and in the gradient.
TEST_CASE("node target with repeated nodes", "[objectives]")
{
	TempDirectory dir;
	const json state = square(dir, 2);
	const std::string markers = (dir.path() / "markers.txt").string();
	std::ofstream(markers) << "1 1 1.1 1.2\n1 1 1.3 1.1\n1 0.5 1 0.6\n";
	json functional = R"([{"type": "node-target", "state": 0}])"_json;
	functional[0]["target_data_path"] = markers;

	OptScene scene({state}, elastic_variable, functional);
	check_gradient(scene, scene.x, 1e-4, 1e-6);
}

// The nodes of quadratic elements have other numbers than the vertices of the mesh.
TEST_CASE("prescribed displacement of the vertices of quadratic elements", "[objectives]")
{
	const int order = GENERATE(1, 2);
	CAPTURE(order);

	TempDirectory dir;
	json state = square(dir, 1);
	state["space"]["discr_order"] = order;
	const std::string nodes = (dir.path() / "nodes.txt").string();
	std::ofstream(nodes) << "0 0 0\n2 0 0\n3 0 0\n";
	state["boundary_conditions"]["dirichlet_boundary"] = {nodes};

	OptScene scene({state}, R"([{"type": "dirichlet-nodes", "state": 0, "composition": []}])"_json, R"([{"type": "stress_norm", "state": 0, "power": 2}])"_json);
	REQUIRE(scene.x.size() == 6);
	check_gradient(scene, scene.x, 1e-4, 1e-6);
}

// Without active contacts the matrix of the adjoint is the same in all steps, except in the first ones where the order of BDF grows.
TEST_CASE("gradient of transient linear elasticity with inactive contact", "[objectives]")
{
	const json integrator = GENERATE(json("ImplicitEuler"), json({{"type", "BDF"}, {"steps", 2}}));
	CAPTURE(integrator.dump());

	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3, "rho": 1})"_json);
	state["boundary_conditions"] = R"({"rhs": [0, 1], "dirichlet_boundary": [{"id": 1, "value": [0, 0]}]})"_json;
	state["time"] = R"({"time_steps": 4, "dt": 0.1})"_json;
	state["time"]["integrator"] = integrator;
	state["contact"] = R"({"enabled": true, "use_convergent_formulation": true, "dhat": 1e-3})"_json;
	state["solver"]["contact"] = R"({"barrier_stiffness": 1})"_json;

	OptScene scene({state}, elastic_variable, json::array({transient("uniform", R"({"type": "position", "state": 0, "dim": 1})"_json)}));
	check_gradient(scene, scene.x, 1e-4, 1e-6);
}

TEST_CASE("the adjoint is solved only for the simulations that the variables change", "[objectives]")
{
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), R"({"type": "NeoHookean", "E": 10, "nu": 0.3})"_json);
	state["boundary_conditions"] = R"({"rhs": [0, 1], "dirichlet_boundary": [{"id": 1, "value": [0, 0]}]})"_json;
	json fixed = state;
	fixed["boundary_conditions"]["rhs"] = {0.5, 0};

	// The objective (J_0 + 1)^2 / (J_1 + 2) depends on both simulations.
	const json functional = R"([{"type": "divide", "objective": [
		{"type": "power", "power": 2, "objective": {"type": "plus-const", "value": 1, "objective": {"type": "position", "state": 0, "dim": 1}}},
		{"type": "plus-const", "value": 2, "objective": {"type": "position", "state": 1, "dim": 0}}]}])"_json;
	OptScene scene({state, fixed}, elastic_variable, functional);
	check_gradient(scene, scene.x, 1e-4, 1e-6);
	scene.gradient(scene.x); // the simulations of the comparison have removed the adjoints
	CHECK(scene.opt.diff_caches[0]->adjoint_mat().size() > 0);
	CHECK(scene.opt.diff_caches[1]->adjoint_mat().size() == 0);
}

TEST_CASE("the nodes of a surface are listed once", "[objectives]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	CAPTURE(int(cell));
	const bool is_volume = cell == Cell::Tet;
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(cell, 2)), R"({"type": "LinearElasticity", "E": 10, "nu": 0.3})"_json);
	state["boundary_conditions"]["dirichlet_boundary"] = {{{"id", 1}, {"value", is_volume ? json({0, 0, 0}) : json({0, 0})}}};
	OptScene scene({state}, elastic_variable, R"([{"type": "position", "state": 0, "dim": 1}])"_json);

	const auto check_ids = [&](std::vector<int> ids, const int expected_size) {
		CHECK(int(ids.size()) == expected_size);
		std::sort(ids.begin(), ids.end());
		CHECK(std::adjacent_find(ids.begin(), ids.end()) == ids.end());
	};
	std::vector<int> ids;
	compute_surface_node_ids(*scene.opt.varforms[0], 1, ids);
	check_ids(ids, is_volume ? 9 : 3);
	compute_total_surface_node_ids(*scene.opt.varforms[0], ids);
	check_ids(ids, is_volume ? 26 : 8);
}

TEST_CASE("the solutions of the steps are read without copies", "[objectives]")
{
	TempDirectory dir;
	json state = opt_state(dir.write("mesh.msh", grid_mesh(Cell::Triangle, 1)), R"({"type": "NeoHookean", "E": 100, "nu": 0.3, "rho": 1})"_json);
	state["boundary_conditions"] = R"({"rhs": [0, 1]})"_json;
	state["time"] = R"({"time_steps": 2, "dt": 0.1})"_json;
	OptScene scene({state}, shape_variable, json::array({transient("uniform", R"({"type": "position", "state": 0, "dim": 1})"_json)}));
	scene.value(scene.x);

	// Free fall with the implicit Euler method: rhs = -force
	const DiffCache &cache = *scene.opt.diff_caches[0];
	REQUIRE(cache.size() == 3);
	const Eigen::Vector3d position(0, -0.01, -0.03), velocity(0, -0.1, -0.2), acceleration(0, -1, -1);
	for (int step = 0; step < 3; ++step)
	{
		REQUIRE(cache.u(step).size() == 8);
		CHECK(cache.u(step)(1) == Catch::Approx(position(step)).margin(1e-9));
		CHECK(cache.v(step)(1) == Catch::Approx(velocity(step)).margin(1e-8));
		if (step > 0)
			CHECK(cache.acc(step)(1) == Catch::Approx(acceleration(step)).margin(1e-7));
		CHECK(&cache.u(step) == &cache.u(step - 3));
		CHECK(&cache.v(step) == &cache.v(step - 3));
		CHECK(&cache.acc(step) == &cache.acc(step - 3));
	}
}
