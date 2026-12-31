// Optimization input: validation, variables, driver and restarts.
#include "SmallScene.hpp"

#include <polyfem/Units.hpp>
#include <polyfem/io/Checkpoint.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/mesh/GeometryLoader.hpp>
#include <polyfem/mesh/MeshLoader.hpp>
#include <polyfem/optimization/AdjointNLProblem.hpp>
#include <polyfem/optimization/BuildFromJson.hpp>
#include <polyfem/optimization/OptState.hpp>
#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/Optimizations.hpp>
#include <polyfem/optimization/parametrization/Parametrization.hpp>
#include <polyfem/optimization/var2sims/VariableToSimulation.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/varforms/NonlinearElasticVarForm.hpp>
#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>

#include <polysolve/nonlinear/Solver.hpp>

#include <h5pp/h5pp.h>

#include <spdlog/sinks/ostream_sink.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace polyfem;
using namespace polyfem::test;

namespace
{
	/// A small optimization problem. The states are written to a temporary folder and
	/// all inputs are validated like on the command line.
	struct SmallOptimization
	{
		TempDirectory dir;
		std::vector<json> states;
		json args;
		OptState opt;
		bool strict = true;

		SmallOptimization()
		{
			args["parameters"] = "auto";
			args["variable_to_simulation"] = json::array();
			args["functionals"] = json::array();
			args["output"] = {{"directory", (dir.path() / "out").string()}, {"save_frequency", 1000000}, {"log", {{"level", "error"}, {"quiet", true}}}};
			args["solver"] = {{"max_threads", 1}, {"linear", {{"solver", "Eigen::SimplicialLDLT"}}}};
		}

		json input()
		{
			args["states"] = json::array();
			for (int i = 0; i < states.size(); ++i)
			{
				const std::string path = (dir.path() / ("state" + std::to_string(i) + ".json")).string();
				std::ofstream(path) << states[i];
				args["states"].push_back({{"path", path}});
			}
			return args;
		}

		void init()
		{
			opt.init(input(), strict);
			opt.create_varforms(/*max_threads=*/1);
			opt.init_variables();
		}

		void create()
		{
			init();
			opt.create_problem();
		}

		double value(const Eigen::VectorXd &x)
		{
			opt.nl_problem->solution_changed(x);
			return opt.nl_problem->value(x);
		}

		/// The derivative in a fixed direction and its central finite difference.
		std::pair<double, double> derivatives(const Eigen::VectorXd &x, const double dt, const Eigen::VectorXd &direction)
		{
			value(x);
			Eigen::VectorXd grad;
			opt.nl_problem->gradient(x, grad);
			REQUIRE(grad.size() == x.size());
			const double forward = value(x + dt * direction);
			const double backward = value(x - dt * direction);
			return {grad.dot(direction), (forward - backward) / (2 * dt)};
		}

		/// A direction without symmetries.
		static Eigen::VectorXd direction(const int size)
		{
			return Eigen::VectorXd::NullaryExpr(size, [](const Eigen::Index i) { return std::sin(1.3 * i + 0.4) + 0.3; });
		}
	};

	json tight_solver()
	{
		return {{"linear", {{"solver", "Eigen::SparseLU"}}},
				{"adjoint_linear", {{"solver", "Eigen::SparseLU"}}},
				{"max_threads", 1},
				{"nonlinear", {{"norm_type", "Euclidean"}, {"rel_grad_norm_tol", 0}, {"first_grad_norm_tol", 0}, {"grad_norm_tol", 1e-11}, {"max_iterations", 200}, {"line_search", {{"use_grad_norm_tol", 1e-6}}}}}};
	}

	/// The unit square, fixed on the left (id 1) and pulled on the right (id 3).
	json elastic_state(const std::string &mesh_path, const std::string &type = "NeoHookean")
	{
		json state = small_scene(mesh_path, {{"type", type}, {"E", 100}, {"nu", 0.3}, {"rho", 1}});
		state["solver"] = tight_solver();
		state["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", 1}, {"value", {0, 0}}}});
		state["boundary_conditions"]["neumann_boundary"] = json::array({{{"id", 3}, {"value", {4, 6}}}});
		return state;
	}

	/// A block (body 2) that slides on a fixed slab (body 1, all sides have the id 10). No vertex of the
	/// block is above a vertex of the slab: the tangent direction of the contact has a kink there.
	json sliding_block(const TempDirectory &dir)
	{
		const std::string slab = dir.write("slab.msh", grid_mesh(Cell::Triangle, 4, [](const Eigen::Vector3d &p) -> Eigen::Vector3d { return {2 * p.x() - 0.6, 0.2 * (p.y() - 1), 0}; }));
		const std::string block = dir.write("block.msh", grid_mesh(Cell::Triangle, 3, [](const Eigen::Vector3d &p) -> Eigen::Vector3d { return {0.05 + 0.6 * p.x(), 0.01 + 0.6 * p.y(), 0}; }));
		json state = small_scene("", {{"type", "NeoHookean"}, {"E", 1e4}, {"nu", 0.3}, {"rho", 100}});
		state["geometry"] = json::array({{{"mesh", slab}, {"volume_selection", 1}, {"surface_selection", 10}},
										 {{"mesh", block}, {"volume_selection", 2}, {"surface_selection", {{"threshold", 1e-6}}}}});
		state["solver"] = tight_solver();
		state["solver"]["nonlinear"]["grad_norm_tol"] = 1e-10;
		state["solver"]["contact"] = {{"barrier_stiffness", 1e4}};
		state["contact"] = {{"enabled", true}, {"dhat", 0.02}, {"epsv", 0.1}, {"friction_coefficient", 0.3}, {"use_convergent_formulation", true}};
		state["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", 10}, {"value", {0, 0}}}});
		state["boundary_conditions"]["rhs"] = {-6, 9.8};
		return state;
	}

	/// Boundary values that are zero in all time steps.
	json zero_dirichlet(const int id, const double dt, const int time_steps)
	{
		const std::vector<double> zeros(time_steps + 1, 0);
		std::vector<double> times;
		for (int i = 0; i <= time_steps; ++i)
			times.push_back(i * dt);
		return {{"id", id}, {"value", {zeros, zeros}}, {"time_reference", times}};
	}

	json variable(const std::string &type)
	{
		return {{"type", type}, {"state", 0}, {"composition", json::array()}};
	}

	void add_contact(json &state, const json &options)
	{
		state["contact"] = {{"enabled", true}, {"dhat", 1e-3}, {"use_convergent_formulation", true}};
		state["contact"].merge_patch(options);
		state["solver"]["contact"] = {{"barrier_stiffness", 10}};
	}
} // namespace

TEST_CASE("optimization inputs of the data repository follow the specification", "[opt_input]")
{
	namespace fs = std::filesystem;

	// Keys and inputs that are older than the current format.
	const std::vector<std::string> old_keys = {
		"/solver/contact", "/solver/advanced/characteristic_force_density", "/solver/nonlinear/debug_fd_eps", "/output/solve_log_level"};
	const std::set<std::string> old_inputs = {
		"2d-shape-traction-force", "3d-bspline-shape-matching", "3d-bspline-shape-mesh-matching", "3d-bspline-shape-trajectory-opt",
		"initial-opt", "macro_strain-opt", "multiparameter-sdf-trajectory-surface-opt", "shape-stress-bbw-opt",
		"shape-trajectory-surface-opt-bspline", "shape-trajectory-surface-opt-new"};
	const std::set<std::string> old_functionals = {
		"damping-transient-opt.json", "material-transient-opt.json", "dirichlet-ref-opt.json", "friction-contact-opt.json",
		"initial-contact-min-dist-opt.json", "initial-contact-opt.json", "initial-contact-smooth-opt.json",
		"damping-opt", "friction-opt", "material-opt"};

	std::vector<std::pair<std::string, fs::path>> inputs;
	for (const auto &entry : fs::directory_iterator(fs::path(POLYFEM_DIFF_DIR) / "input"))
		if (entry.path().filename().string().find("-opt") != std::string::npos && entry.path().extension() == ".json")
			inputs.emplace_back(entry.path().filename().string(), entry.path());
	for (const auto &entry : fs::directory_iterator(fs::path(POLYFEM_DIFF_DIR) / "optimizations"))
		if (fs::exists(entry.path() / "run.json") && !old_inputs.count(entry.path().filename().string()))
			inputs.emplace_back(entry.path().filename().string(), entry.path() / "run.json");
	REQUIRE(inputs.size() > 30);

	for (const auto &[name, path] : inputs)
	{
		CAPTURE(name);
		json args = json::parse(std::ifstream(path));
		if (!args.contains("states"))
			continue;
		for (const std::string &key : old_keys)
		{
			const json::json_pointer pointer(key);
			if (args.contains(pointer))
				args[pointer.parent_pointer()].erase(pointer.back());
		}
		args["solver"]["linear"]["solver"] = "Eigen::SimplicialLDLT";

		const bool strict = !old_functionals.count(name);
		json validated;
		REQUIRE_NOTHROW(validated = solver::AdjointOptUtils::apply_opt_json_spec(args, strict));
		CHECK(validated["functionals"].size() == args["functionals"].size());
		// The driver validates the input of each remeshing round again.
		json again;
		REQUIRE_NOTHROW(again = solver::AdjointOptUtils::apply_opt_json_spec(validated, strict));
		CHECK(again == validated);
	}
}

TEST_CASE("unknown keys of an optimization input are found by the strict validation", "[opt_input]")
{
	SmallOptimization problem;
	problem.states = {elastic_state("mesh.msh")};
	problem.args["variable_to_simulation"] = json::array({variable("shape")});
	problem.args["functionals"] = json::array({{{"type", "power"}, {"power", 2}, {"objective", {{"type", "stress_norm"}, {"state", 0}, {"volume_selection", 1}}}}});
	const json args = problem.input();

	const auto check = [&](const std::string &pointer) {
		CAPTURE(pointer);
		json wrong = args;
		wrong[json::json_pointer(pointer)] = 1;
		CHECK_THROWS(solver::AdjointOptUtils::apply_opt_json_spec(wrong, true));
		CHECK_NOTHROW(solver::AdjointOptUtils::apply_opt_json_spec(wrong, false));
	};

	json validated;
	REQUIRE_NOTHROW(validated = solver::AdjointOptUtils::apply_opt_json_spec(args, true));
	// A single id is accepted in place of a list.
	CHECK(validated["functionals"][0]["objective"]["volume_selection"] == json::array({1}));
	check("/unknown");
	check("/functionals/0/unknown");
	check("/functionals/0/objective/unknown");
	check("/variable_to_simulation/0/unknown");
}

TEST_CASE("objectives are validated with the options that exist", "[opt_input]")
{
	SmallOptimization problem;
	const auto validate = [&](const json &functional) {
		problem.args["functionals"] = json::array({functional});
		return solver::AdjointOptUtils::apply_opt_json_spec(problem.input(), true)["functionals"][0];
	};

	// types without an implementation
	for (const std::string type : {"disp_grad", "weighted_solution", "strain_norm", "control_smoothing"})
	{
		CAPTURE(type);
		CHECK_THROWS(validate({{"type", type}, {"state", 0}}));
	}

	const json stress = {{"type", "stress_norm"}, {"state", 0}};
	for (const std::string type : {"uniform", "trapezoidal", "simpson", "final", "steps"})
	{
		CAPTURE(type);
		CHECK_NOTHROW(validate({{"type", "transient_integral"}, {"state", 0}, {"integral_type", type}, {"static_objective", stress}}));
	}
	CHECK(validate({{"type", "mesh-target"}, {"state", 0}, {"delta", 0.5}, {"mesh_path", "target.obj"}})["delta"] == 0.5);
	CHECK_NOTHROW(validate({{"type", "position"}, {"state", 0}, {"dim", 1}}));
	CHECK_NOTHROW(validate({{"type", "homo_disp_grad"}, {"state", 0}, {"dimensions", {0, 1}}}));
	CHECK_NOTHROW(validate({{"type", "parametrized_product"}, {"parametrization", {{{"type", "exp"}}, {{"type", "slice"}, {"from", 0}, {"to", 1}}}}}));
}

TEST_CASE("an optimization without a nonlinear solver uses a method without second derivatives", "[opt_input]")
{
	SmallOptimization problem;
	const json args = solver::AdjointOptUtils::apply_opt_json_spec(problem.input(), true);
	CHECK(args["solver"]["nonlinear"]["solver"] == "L-BFGS");
	CHECK_NOTHROW(solver::AdjointOptUtils::make_nl_solver(args["solver"]["nonlinear"], args["solver"]["linear"], 1));

	for (const std::string name : {"Newton", "DenseNewton"})
	{
		json nonlinear = args["solver"]["nonlinear"];
		nonlinear["solver"] = name;
		CHECK_THROWS_WITH(
			solver::AdjointOptUtils::make_nl_solver(nonlinear, args["solver"]["linear"], 1),
			Catch::Matchers::ContainsSubstring("second derivatives"));
	}
}

namespace
{
	/// Find Young's modulus / 100 such that a bar under uniaxial tension gets a given length.
	/// Two-dimensional materials are in plane stress, so that u_x = traction / E * x.
	void youngs_modulus_from_length(SmallOptimization &problem, const double solution)
	{
		const double nu = 0.3, traction = 5;
		json state = small_scene(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "LinearElasticity"}, {"E", 100}, {"nu", nu}, {"rho", 1}});
		state["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", 1}, {"value", {0, 0}}, {"dimension", {true, false}}}, {{"id", 2}, {"value", {0, 0}}, {"dimension", {false, true}}}});
		state["boundary_conditions"]["neumann_boundary"] = json::array({{{"id", 3}, {"value", {traction, 0}}}});
		problem.states = {state};

		problem.args["parameters"] = json::array({{{"number", 1}, {"initial", {1}}}});
		problem.args["variable_to_simulation"] = json::array({variable("elastic")});
		problem.args["variable_to_simulation"][0]["composition"] = {
			{{"type", "slice"}, {"parameter_index", 0}},
			{{"type", "scale"}, {"value", 100}},
			{{"type", "append-const"}, {"size", 1}, {"value", nu}, {"start", 1}},
			{{"type", "E-nu-to-lambda-mu"}, {"is_volume", false}},
			{{"type", "per-body-to-per-elem"}, {"state", 0}}};
		const double length = traction / (100 * solution);
		problem.args["functionals"] = json::array({{{"type", "displacement-target"}, {"state", 0}, {"surface_selection", {3}}, {"target_displacement", {length, 0}}, {"active_dimension", {true, false}}, {"weight", 1e4}}});
		problem.args["solver"]["nonlinear"] = {{"solver", "L-BFGS"}, {"grad_norm_tol", 1e-9}, {"max_iterations", 100}};
	}
} // namespace

TEST_CASE("an optimization that is validated strictly finds a known Young's modulus", "[opt_input]")
{
	SmallOptimization problem;
	youngs_modulus_from_length(problem, 1.7);
	REQUIRE(problem.opt.run(problem.input(), /*strict_validation=*/true) == EXIT_SUCCESS);
	Eigen::VectorXd x(1);
	x << 1.7;
	CHECK(problem.opt.eval(x) < 1e-12);

	// The length of the last solution
	CHECK(problem.opt.diff_caches[0]->u(0).maxCoeff() == Catch::Approx(5 / (100 * 1.7)).epsilon(1e-4));
}

TEST_CASE("invalid state indices and parameter blocks are reported", "[opt_input]")
{
	SmallOptimization problem;
	youngs_modulus_from_length(problem, 1.7);
	const auto message = [&]() {
		try
		{
			problem.create();
			Eigen::VectorXd x;
			problem.opt.initial_guess(x);
		}
		catch (const std::exception &e)
		{
			return std::string(e.what());
		}
		return std::string("no error");
	};

	SECTION("state of a functional")
	{
		problem.args["functionals"][0]["state"] = 1;
		CHECK_THAT(message(), Catch::Matchers::ContainsSubstring("\"state\""));
	}
	SECTION("missing target state")
	{
		problem.args["functionals"][0] = {{"type", "target"}, {"state", 0}};
		CHECK_THAT(message(), Catch::Matchers::ContainsSubstring("\"target_state\""));
	}
	SECTION("target state")
	{
		problem.args["functionals"][0] = {{"type", "center-target"}, {"state", 0}, {"target_state", 1}};
		CHECK_THAT(message(), Catch::Matchers::ContainsSubstring("\"target_state\""));
	}
	SECTION("state of a variable")
	{
		problem.args["variable_to_simulation"][0]["state"] = {0, 1};
		CHECK_THAT(message(), Catch::Matchers::ContainsSubstring("\"state\""));
	}
	SECTION("state of a composition")
	{
		problem.args["variable_to_simulation"][0]["composition"][4]["state"] = 2;
		CHECK_THAT(message(), Catch::Matchers::ContainsSubstring("\"state\""));
	}
	SECTION("state of the number of parameters")
	{
		problem.args["parameters"][0] = {{"number", {{"state", 1}, {"surface_selection", {3}}}}};
		CHECK_THAT(message(), Catch::Matchers::ContainsSubstring("\"state\""));
	}
	SECTION("parameter block of a slice")
	{
		problem.args["variable_to_simulation"][0]["composition"][0]["parameter_index"] = 1;
		CHECK_THAT(message(), Catch::Matchers::ContainsSubstring("\"parameter_index\""));
	}
	SECTION("wrong number of initial values")
	{
		problem.args["parameters"][0]["initial"] = {1, 2};
		CHECK_THAT(message(), Catch::Matchers::ContainsSubstring("\"initial\""));
	}
	SECTION("more blocks than variables, without initial values")
	{
		problem.args["parameters"].push_back({{"number", 1}});
		CHECK_THAT(message(), Catch::Matchers::ContainsSubstring("\"initial\""));
	}
}

TEST_CASE("a slice with a range uses the number of all parameters", "[opt_input]")
{
	SmallOptimization problem;
	youngs_modulus_from_length(problem, 1.7);
	problem.args["parameters"] = {{{"number", 1}, {"initial", {5}}}, {{"number", 1}, {"initial", {1.7}}}, {{"number", 1}, {"initial", {6}}}};
	problem.args["variable_to_simulation"][0]["composition"][0] = {{"type", "slice"}, {"from", 1}, {"to", 2}};
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	REQUIRE(x.size() == 3);
	CHECK(problem.value(x) < 1e-12);
	Eigen::VectorXd grad;
	x(1) = 1;
	problem.value(x);
	problem.opt.nl_problem->gradient(x, grad);
	CHECK(grad(0) == 0);
	CHECK(std::abs(grad(1)) > 1e-6);
	CHECK(grad(2) == 0);
}

TEST_CASE("states can use the solution of another state as initial guess", "[opt_input]")
{
	// The states only differ in the load, so that a chain is an incremental load.
	SmallOptimization problem;
	const std::string mesh = problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2));
	for (const double load : {3, 1, 2})
	{
		problem.states.push_back(elastic_state(mesh));
		problem.states.back()["boundary_conditions"]["neumann_boundary"][0]["value"] = {4 * load, 6 * load};
	}
	problem.args["variable_to_simulation"] = json::array({variable("shape")});
	problem.args["variable_to_simulation"][0]["state"] = {0, 1, 2};
	problem.args["functionals"] = json::array({{{"type", "stress_norm"}, {"state", 0}}, {{"type", "stress_norm"}, {"state", 2}}});

	json args = problem.input();
	const auto value = [&](const std::vector<int> &sources, const bool parallel) {
		for (int i = 0; i < sources.size(); ++i)
			args["states"][i]["initial_guess"] = sources[i];
		args["solver"]["advanced"]["solve_in_parallel"] = parallel;
		OptState opt;
		opt.init(args, problem.strict);
		opt.create_varforms(/*max_threads=*/1);
		opt.init_variables();
		opt.create_problem();
		Eigen::VectorXd x;
		opt.initial_guess(x);
		opt.nl_problem->solution_changed(x);
		return opt.nl_problem->value(x);
	};

	const double expected = value({-1, -1, -1}, false);
	CHECK(value({-1, -1, -1}, true) == Catch::Approx(expected));

	SECTION("chain")
	{
		// state 1 -> state 2 -> state 0
		CHECK(value({2, -1, 1}, false) == Catch::Approx(expected));
		CHECK_THROWS_WITH(value({2, -1, 1}, true), Catch::Matchers::ContainsSubstring("solve_in_parallel"));
	}
	SECTION("loads that depend on the start")
	{
		json state = problem.states[0];
		state["boundary_conditions"]["normal_aligned_neumann_boundary"] = {{{"id", 4}, {"value", 1}}};
		std::ofstream(args["states"][0]["path"].get<std::string>()) << state;
		CHECK_NOTHROW(value({-1, 0, 1}, false));
		CHECK_THROWS_WITH(value({2, -1, 1}, false), Catch::Matchers::ContainsSubstring("normal_aligned_neumann_boundary"));
		add_contact(problem.states[0], {{"friction_coefficient", 0.1}});
		std::ofstream(args["states"][0]["path"].get<std::string>()) << problem.states[0];
		CHECK_THROWS_WITH(value({2, -1, 1}, false), Catch::Matchers::ContainsSubstring("friction"));
	}
	SECTION("self edge")
	{
		CHECK_THROWS_WITH(value({0, -1, -1}, false), Catch::Matchers::ContainsSubstring("depends on itself"));
	}
	SECTION("cycle")
	{
		CHECK_THROWS_WITH(value({1, 0, -1}, false), Catch::Matchers::ContainsSubstring("depends on itself"));
		CHECK_THROWS_WITH(value({1, 2, 1}, false), Catch::Matchers::ContainsSubstring("depends on itself"));
	}
	SECTION("index out of range")
	{
		CHECK_THROWS_WITH(value({3, -1, -1}, false), Catch::Matchers::ContainsSubstring("\"initial_guess\""));
		CHECK_THROWS_WITH(value({-2, -1, -1}, false), Catch::Matchers::ContainsSubstring("\"initial_guess\""));
	}
}

TEST_CASE("the kinetic energy of a moving body is half of the mass times the squared velocity", "[opt_input]")
{
	SmallOptimization problem;
	json state = small_scene(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}, {"rho", 7}});
	state["solver"] = tight_solver();
	state["time"] = {{"dt", 0.1}, {"time_steps", 2}};
	state["initial_conditions"]["velocity"] = json::array({{{"id", 1}, {"value", {3, 4}}}});
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable("initial")});
	problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "final"}, {"static_objective", {{"type", "kinetic"}, {"state", 0}}}}});
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	CHECK(problem.value(x) == Catch::Approx(0.5 * 7 * 25));
}

TEST_CASE("the derivative with respect to boundary values counts each node once", "[opt_input]")
{
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 3)));
	const int time_steps = 4;
	state["time"] = {{"dt", 0.05}, {"time_steps", time_steps}};
	// The sides 1 and 2 have a common corner.
	state["boundary_conditions"]["dirichlet_boundary"] = {zero_dirichlet(1, 0.05, time_steps), zero_dirichlet(2, 0.05, time_steps)};
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable("dirichlet-boundary")});
	problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "uniform"}, {"static_objective", {{"type", "stress_norm"}, {"state", 0}}}}});

	SECTION("one side")
	{
		problem.args["variable_to_simulation"][0]["active_boundary_ids"] = {GENERATE(1, 2)};
	}
	SECTION("two sides with a common corner") {}

	problem.create();
	Eigen::VectorXd x = 0.01 * SmallOptimization::direction(problem.opt.ndof).reverse();
	const auto [derivative, fd] = problem.derivatives(x, 1e-5, SmallOptimization::direction(x.size()));
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-5).margin(1e-5));
}

TEST_CASE("the derivative with respect to boundary values includes the points with the same id", "[opt_input]")
{
	const json active_ids = GENERATE(json::array({1}), json::array({2}), json::array({1, 2}));
	CAPTURE(active_ids.dump());
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 3)));
	const int time_steps = 3;
	state["time"] = {{"dt", 0.05}, {"time_steps", time_steps}};
	state["boundary_conditions"]["dirichlet_boundary"] = {zero_dirichlet(1, 0.05, time_steps), zero_dirichlet(2, 0.05, time_steps)};
	SECTION("points on the sides")
	{
		// The points get the same ids as the sides, a corner gets the id of one of its sides.
		state["geometry"]["point_selection"] = {{"threshold", 1e-6}};
	}
	SECTION("points away from the side with the same id")
	{
		state["geometry"]["point_selection"] = json::array({{{"id", 1}, {"box", {{0.6, 0.6}, {1.1, 1.1}}}}});
	}
	SECTION("points on one side with the id of another side")
	{
		state["geometry"]["point_selection"] = json::array({{{"id", 2}, {"box", {{-0.1, 0.5}, {0.1, 1.1}}}}});
	}
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable("dirichlet-boundary")});
	problem.args["variable_to_simulation"][0]["active_boundary_ids"] = active_ids;
	problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "uniform"}, {"static_objective", {{"type", "stress_norm"}, {"state", 0}}}}});

	problem.create();
	const Eigen::VectorXd x = 0.01 * SmallOptimization::direction(problem.opt.ndof).reverse();
	const auto [derivative, fd] = problem.derivatives(x, 1e-5, SmallOptimization::direction(x.size()));
	CHECK(std::abs(fd) > 1e-3);
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-5));
}

TEST_CASE("the shape derivative of a pressure includes the fixed vertices", "[opt_input]")
{
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 3)));
	state["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", 3}, {"value", {0.1, 0}}});
	state["boundary_conditions"]["neumann_boundary"] = json::array();
	state["boundary_conditions"]["pressure_boundary"] = json::array({{{"id", 4}, {"value", 5}}});
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable("shape")});
	problem.args["functionals"] = json::array({{{"type", "position"}, {"state", 0}, {"dim", 0}}});
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	const auto [derivative, fd] = problem.derivatives(x, 1e-5, SmallOptimization::direction(x.size()));
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-6));
}

TEST_CASE("a functional has the same weight in the value and in the gradient", "[opt_input]")
{
	SmallOptimization problem;
	problem.states = {elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)))};
	problem.args["variable_to_simulation"] = json::array({variable("shape")});
	const json stress = {{"type", "stress_norm"}, {"state", 0}, {"weight", 1}}, position = {{"type", "position"}, {"state", 0}, {"dim", 0}, {"weight", 1}};
	problem.args["functionals"] = json::array({stress, position});
	problem.create();
	OptState &opt = problem.opt;
	std::vector<std::reference_wrapper<const io::ResourceIO>> resources;
	for (const auto &resource : opt.state_resources)
		resources.emplace_back(*resource);
	json functionals = opt.args["functionals"]; // with all default values

	Eigen::VectorXd x;
	opt.initial_guess(x);
	const auto value = [&](const json &functional) {
		opt.nl_problem = std::make_unique<solver::AdjointNLProblem>(
			from_json::build_form(functional, opt.variable_to_simulations, opt.varforms, opt.diff_caches, resources),
			opt.variable_to_simulations, opt.varforms, opt.diff_caches, opt.args);
		// A nonlinear solver may scale the forms of a problem.
		opt.nl_problem->normalize_forms();
		const auto [derivative, fd] = problem.derivatives(x, 1e-5, SmallOptimization::direction(x.size()));
		CHECK(derivative == Catch::Approx(fd).epsilon(1e-6));
		return problem.value(x);
	};

	const double stress_value = value(functionals[0]), position_value = value(functionals[1]);
	SECTION("one functional")
	{
		functionals[0]["weight"] = 3;
		CHECK(value(functionals[0]) == Catch::Approx(3 * stress_value));
	}
	SECTION("sum")
	{
		functionals[0]["weight"] = 3;
		functionals[1]["weight"] = 0.5;
		CHECK(value(functionals) == Catch::Approx(3 * stress_value + 0.5 * position_value));
	}
	SECTION("sum of sums")
	{
		functionals[0]["weight"] = 3;
		functionals[1]["weight"] = 0.5;
		CHECK(value(json::array({functionals, functionals[0]})) == Catch::Approx(6 * stress_value + 0.5 * position_value));
	}
}

TEST_CASE("a new simulation removes the adjoint of the previous one", "[opt_input]")
{
	SmallOptimization problem;
	problem.states = {elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)))};
	problem.args["variable_to_simulation"] = json::array({variable("elastic")});
	problem.args["functionals"] = json::array({{{"type", "position"}, {"state", 0}, {"dim", 0}}});
	problem.create();
	Eigen::VectorXd x, grad;
	problem.opt.initial_guess(x);
	problem.value(x);
	problem.opt.nl_problem->gradient(x, grad);
	CHECK(problem.opt.diff_caches[0]->adjoint_mat().norm() > 0);
	problem.value(1.1 * x);
	CHECK(problem.opt.diff_caches[0]->adjoint_mat().size() == 0);
	CHECK(problem.opt.diff_caches[0]->size() == 1);
}

TEST_CASE("a simulation without variables is solved again after a change", "[opt_input]")
{
	const bool parallel = GENERATE(false, true);
	CAPTURE(parallel);
	const auto setup = [&](SmallOptimization &problem, const double scale) {
		problem.states = {
			elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2))),
			elastic_state(problem.dir.write("scaled.msh", grid_mesh(Cell::Triangle, 2, [scale](const Eigen::Vector3d &p) -> Eigen::Vector3d { return scale * p; })))};
		problem.args["variable_to_simulation"] = json::array({variable("elastic")});
		problem.args["functionals"] = json::array({{{"type", "position"}, {"state", 1}, {"dim", 0}}});
		problem.args["solver"]["advanced"]["solve_in_parallel"] = parallel;
		problem.create();
	};
	SmallOptimization problem, scaled;
	setup(problem, 1);
	setup(scaled, 1.2);
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	const double before = problem.value(x);

	// Without a change the solution is used again.
	const Eigen::VectorXd solution = problem.opt.diff_caches[1]->u(0);
	CHECK(problem.value(1.1 * x) == before);
	CHECK(problem.opt.diff_caches[1]->u(0) == solution);

	Eigen::MatrixXd vertices;
	problem.opt.varforms[1]->get_vertices(vertices);
	problem.opt.varforms[1]->set_vertex_positions(1.2 * vertices);
	const double after = problem.value(x);
	CHECK(std::abs(after - before) > 0.1 * std::abs(before));
	CHECK(after == Catch::Approx(scaled.value(x)).epsilon(1e-9));
}

TEST_CASE("a simulation that ended with an error is not used", "[opt_input]")
{
	const bool parallel = GENERATE(false, true);
	CAPTURE(parallel);
	SmallOptimization problem;
	const std::string mesh = problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2));
	problem.states = {elastic_state(mesh), elastic_state(mesh)};
	// The displacement of the second step turns the elements inside out.
	json &state = problem.states[1];
	state["time"] = {{"dt", 0.1}, {"time_steps", 2}, {"quasistatic", false}};
	state["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", 3}, {"value", {"if(t - 0.15, -1.5, 0)", 0}}});
	state["solver"]["augmented_lagrangian"] = {{"initial_weight", 1e4}, {"max_weight", 1e4}};
	problem.args["variable_to_simulation"] = json::array({variable("elastic")});
	problem.args["functionals"] = json::array({{{"type", "position"}, {"state", 0}, {"dim", 0}}});
	problem.args["solver"]["advanced"]["solve_in_parallel"] = parallel;
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	for (int i = 0; i < 2; ++i)
	{
		CAPTURE(i);
		CHECK_THROWS(problem.value(x));
		// The first step was solved.
		CHECK(problem.opt.diff_caches[1]->size() > 0);
	}
}

TEST_CASE("the convergence norm of a linear material follows the shape", "[opt_input]")
{
	const std::string material = GENERATE("LinearElasticity", "NeoHookean");
	CAPTURE(material);
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), material);
	add_contact(state, json::object()); // linear materials need the nonlinear solver
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable("shape")});
	problem.args["functionals"] = json::array({{{"type", "position"}, {"state", 0}, {"dim", 0}}});
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	const auto &form = dynamic_cast<const varform::NonlinearElasticVarForm &>(*problem.opt.varforms[0]);
	// The area, once per component
	problem.value(x);
	CHECK(form.embedding_norm_matrix().sum() == Catch::Approx(2));
	problem.value(1.2 * x);
	CHECK(form.embedding_norm_matrix().sum() == Catch::Approx(2 * 1.2 * 1.2));
}

TEST_CASE("the first step of the stored simulation is the given initial state", "[opt_input]")
{
	const int order = GENERATE(1, 2);
	CAPTURE(order);
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)));
	state["time"] = {{"dt", 0.01}, {"time_steps", 1}, {"integrator", {{"type", "BDF"}, {"steps", order}}}};
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable("elastic")});
	problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "final"}, {"static_objective", {{"type", "position"}, {"state", 0}, {"dim", 0}}}}});
	problem.create();
	const int ndof = problem.opt.varforms[0]->primary_space().ndof();
	// The newest values are in the first column.
	varform::InitialConditionOverride history{Eigen::MatrixXd::Constant(ndof, order, 0.001), Eigen::MatrixXd::Constant(ndof, order, 0.03), Eigen::MatrixXd::Constant(ndof, order, 0.2)};
	if (order == 2)
	{
		history.solution.col(1).setConstant(0.0007);
		history.velocity.col(1).setConstant(0.01);
		history.acceleration.col(1).setConstant(0.1);
	}
	problem.opt.diff_caches[0]->initial_condition_override = history;
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	problem.value(x);
	const DiffCache &cache = *problem.opt.diff_caches[0];
	CHECK((cache.u(0) - history.solution.col(0)).norm() < 1e-14);
	CHECK((cache.v(0) - history.velocity.col(0)).norm() < 1e-14);
	CHECK((cache.acc(0) - history.acceleration.col(0)).norm() < 1e-14);
}

namespace
{
	/// A square ring with a gas in the hole, whose boundary has the id 2. The unit of the pressure is 1e6 Pa.
	json gas_in_ring(const TempDirectory &dir)
	{
		const int n = 3;
		GridMesh ring = grid_mesh(Cell::Triangle, n);
		std::vector<std::vector<int>> cells;
		for (const auto &cell : ring.cells)
			if (!std::all_of(cell.begin(), cell.end(), [&](const int v) { return v / (n + 1) >= 1 && v / (n + 1) <= 2 && v % (n + 1) >= 1 && v % (n + 1) <= 2; }))
				cells.push_back(cell);
		ring.cells = cells;
		ring.bodies.resize(cells.size());

		json state = elastic_state(dir.write("ring.msh", ring));
		state["units"] = {{"length", "m"}, {"mass", "kg"}, {"time", "ms"}};
		state["materials"]["E"] = 1;
		state["geometry"]["surface_selection"] = json::array(
			{{{"id", 1}, {"axis", "-x"}, {"position", 1e-3}, {"relative", true}}, {{"id", 2}, {"box", {{0.3, 0.3}, {0.7, 0.7}}}, {"relative", true}}});
		state["boundary_conditions"]["neumann_boundary"] = json::array();
		state["boundary_conditions"]["pressure_cavity"] = json::array({{{"id", 2}, {"value", -0.05}}});
		return state;
	}
} // namespace

TEST_CASE("the derivative with respect to boundary values includes the gas in a cavity", "[opt_input]")
{
	SmallOptimization problem;
	json state = gas_in_ring(problem.dir);
	const json stress = {{"type", "stress_norm"}, {"state", 0}};

	SECTION("nodes of the cavity")
	{
		// The left side and two corners of the hole
		const std::string nodes = (problem.dir.path() / "nodes.txt").string();
		std::ofstream(nodes) << "0 0 0\n4 0 0\n8 0 0\n12 0 0\n5 0.01 0.005\n10 -0.01 0.02\n";
		state["boundary_conditions"]["dirichlet_boundary"] = json::array({nodes});
		problem.args["variable_to_simulation"] = json::array({variable("dirichlet-nodes")});
		problem.args["functionals"] = json::array({stress});
	}
	SECTION("side that is not in the cavity")
	{
		state["time"] = {{"dt", 0.5}, {"time_steps", 3}};
		state["boundary_conditions"]["dirichlet_boundary"] = json::array({zero_dirichlet(1, 0.5, 3)});
		problem.args["variable_to_simulation"] = json::array({variable("dirichlet-boundary")});
		problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "uniform"}, {"static_objective", stress}}});
	}
	problem.states = {state};
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	const auto [derivative, fd] = problem.derivatives(x, 1e-5, 0.1 * SmallOptimization::direction(x.size()));
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-5));
}

TEST_CASE("transient gradients are correct for every order of BDF", "[opt_input]")
{
	const int order = GENERATE(1, 2, 3, 6);
	const bool history = GENERATE(false, true);
	const auto [type, dt] = GENERATE(table<std::string, double>({{"elastic", 1e-2}, {"shape", 1e-5}, {"pressure", 1e-4}, {"dirichlet-boundary", 1e-5}}));
	CAPTURE(order, history, type);

	const int time_steps = 8;
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)));
	state["time"] = {{"dt", 0.025}, {"time_steps", time_steps}, {"integrator", {{"type", "BDF"}, {"steps", order}}}};
	state["boundary_conditions"]["dirichlet_boundary"] = json::array({zero_dirichlet(1, 0.025, time_steps)});
	// The pressure acts on a side that has a common corner with the fixed side.
	state["boundary_conditions"]["pressure_boundary"] = json::array({{{"id", 4}, {"value", 2}}});
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable(type)});
	problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "uniform"}, {"static_objective", {{"type", "position"}, {"state", 0}, {"dim", 0}}}}});
	if (type != "elastic") // the stress has no derivative with respect to the material
		problem.args["functionals"].push_back({{"type", "transient_integral"}, {"state", 0}, {"integral_type", "final"}, {"static_objective", {{"type", "stress_norm"}, {"state", 0}}}});
	problem.create();
	if (history)
	{
		// All previous steps that the integrator needs are given.
		const auto values = [&](const double scale, const double shift) -> Eigen::MatrixXd {
			return Eigen::MatrixXd::NullaryExpr(problem.opt.varforms[0]->primary_space().ndof(), order, [=](const Eigen::Index i, const Eigen::Index k) { return scale * std::sin(1.7 * i + 0.3 * k + shift); });
		};
		problem.opt.diff_caches[0]->initial_condition_override = varform::InitialConditionOverride{values(1e-2, 0), values(0.1, 1), values(0, 0)};
	}

	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	if (type == "dirichlet-boundary")
		x = 0.01 * SmallOptimization::direction(x.size()).reverse();
	const auto [derivative, fd] = problem.derivatives(x, dt, SmallOptimization::direction(x.size()));
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-5));
	for (int step = 1; step <= time_steps; ++step)
		CHECK(problem.opt.diff_caches[0]->bdf_order(step) == std::min(order, history ? order : step));
}

TEST_CASE("the name of the time integrator does not change the gradient", "[opt_input]")
{
	const auto gradient = [](const json &integrator) {
		SmallOptimization problem;
		json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)));
		state["time"] = {{"dt", 0.05}, {"time_steps", 4}, {"integrator", integrator}};
		problem.states = {state};
		problem.args["variable_to_simulation"] = json::array({variable("elastic")});
		problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "final"}, {"static_objective", {{"type", "position"}, {"state", 0}, {"dim", 0}}}}});
		problem.create();
		Eigen::VectorXd x, grad;
		problem.opt.initial_guess(x);
		problem.value(x);
		problem.opt.nl_problem->gradient(x, grad);
		return grad;
	};

	const int order = GENERATE(1, 2, 3);
	CAPTURE(order);
	const Eigen::VectorXd expected = gradient({{"type", "BDF"}, {"steps", order}});
	CHECK((gradient("BDF" + std::to_string(order)) - expected).norm() <= 1e-10 * expected.norm());
	if (order == 1)
		CHECK((gradient("ImplicitEuler") - expected).norm() <= 1e-10 * expected.norm());
}

TEST_CASE("the derivative with friction uses the velocity of the time integrator", "[opt_input]")
{
	SmallOptimization problem;
	json state = sliding_block(problem.dir);
	const int order = GENERATE(1, 2, 3);
	CAPTURE(order);
	state["time"] = {{"dt", 0.02}, {"time_steps", 5}, {"integrator", {{"type", "BDF"}, {"steps", order}}}};
	problem.states = {state};
	problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "final"}, {"static_objective", {{"type", "position"}, {"state", 0}, {"dim", 0}, {"volume_selection", {2}}}}}});

	double dt = 0, tolerance = 1e-5;
	SECTION("shape")
	{
		problem.args["variable_to_simulation"] = json::array({variable("shape")});
		dt = 1e-6;
	}
	SECTION("elastic")
	{
		problem.args["variable_to_simulation"] = json::array({variable("elastic")});
		// the derivative is only about 1e-8, so the accuracy of the solver is visible in small differences
		dt = 10;
		tolerance = 1e-3;
	}
	SECTION("friction")
	{
		problem.args["variable_to_simulation"] = json::array({variable("friction")});
		dt = 1e-4;
	}

	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	const auto [derivative, fd] = problem.derivatives(x, dt, SmallOptimization::direction(x.size()));
	CHECK(derivative == Catch::Approx(fd).epsilon(tolerance));
}

TEST_CASE("constant boundary values are the initial values of all time steps", "[opt_input]")
{
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)));
	const int time_steps = 3;
	state["time"] = {{"dt", 0.05}, {"time_steps", time_steps}};
	state["boundary_conditions"]["dirichlet_boundary"][0]["value"] = {0.1, -0.05};
	state["boundary_conditions"]["pressure_boundary"] = json::array({{{"id", 4}, {"value", 0.1}}});
	problem.states = {state};
	const json stress = {{"type", "stress_norm"}, {"state", 0}};
	problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "uniform"}, {"static_objective", stress}}});

	const auto check = [&](const Eigen::VectorXd &expected) {
		problem.create();
		Eigen::VectorXd x;
		problem.opt.initial_guess(x);
		REQUIRE(x.size() == expected.size());
		CHECK((x - expected).norm() < 1e-14);
		// Each time step can be changed on its own.
		const auto [derivative, fd] = problem.derivatives(x, 1e-5, SmallOptimization::direction(x.size()));
		CHECK(derivative == Catch::Approx(fd).epsilon(1e-5));
	};

	SECTION("dirichlet-boundary")
	{
		problem.args["variable_to_simulation"] = json::array({variable("dirichlet-boundary")});
		check(Eigen::Vector2d(0.1, -0.05).replicate(time_steps, 1));
	}
	SECTION("pressure")
	{
		problem.args["variable_to_simulation"] = json::array({variable("pressure")});
		check(Eigen::VectorXd::Constant(time_steps, 0.1));
	}
}

TEST_CASE("nodal boundary values are the initial values of dirichlet-nodes", "[opt_input]")
{
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)));
	const std::string nodes = (problem.dir.path() / "nodes.txt").string();
	// The left and the right side are fixed, a pressure acts on the side between them. Static problems are solved at t = 1.
	std::ofstream(nodes) << "0 0.01 0.02\n3 0.03 -0.04\n6 0.05 0.06\n2 -0.01 0.03\n5 0.02 0\n8 0.04 -0.01\n";
	state["boundary_conditions"]["dirichlet_boundary"] = json::array({nodes});
	state["boundary_conditions"]["neumann_boundary"] = json::array();
	state["boundary_conditions"]["pressure_boundary"] = json::array({{{"id", 4}, {"value", "3*t"}}});
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable("dirichlet-nodes")});
	problem.args["functionals"] = json::array({{{"type", "stress_norm"}, {"state", 0}}});
	problem.create();
	Eigen::VectorXd x, expected(12);
	// The values are sorted by the number of the node.
	expected << 0.01, 0.02, -0.01, 0.03, 0.03, -0.04, 0.02, 0, 0.05, 0.06, 0.04, -0.01;
	problem.opt.initial_guess(x);
	REQUIRE(x.size() == expected.size());
	CHECK((x - expected).norm() < 1e-14);
	const auto [derivative, fd] = problem.derivatives(x, 1e-6, SmallOptimization::direction(x.size()));
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-5));
}

TEST_CASE("boundary values that cannot be changed in each time step are reported", "[opt_input]")
{
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)));
	state["time"] = {{"dt", 0.05}, {"time_steps", 3}};
	json &dirichlet = state["boundary_conditions"]["dirichlet_boundary"][0];
	std::string message;
	SECTION("all ids")
	{
		dirichlet["id"] = "all";
		message = "integer id";
	}
	SECTION("list of ids without times")
	{
		dirichlet["id"] = {1, 2};
		dirichlet["value"] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
		message = "\"time_reference\"";
	}
	SECTION("interpolation")
	{
		dirichlet["interpolation"] = json::array({{{"type", "linear"}}});
		message = "\"interpolation\"";
	}
	SECTION("list without times")
	{
		dirichlet["value"] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
		message = "\"time_reference\"";
	}
	SECTION("times without the initial time")
	{
		dirichlet["value"] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
		dirichlet["time_reference"] = {0.05, 0.1, 0.15, 0.2};
		message = "\"time_reference\"";
	}
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable("dirichlet-boundary")});
	CHECK_THROWS_WITH(problem.init(), Catch::Matchers::ContainsSubstring(message));
}

TEST_CASE("two shape variables cannot move the same vertex", "[opt_input]")
{
	SmallOptimization problem;
	problem.states = {elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)))};
	const auto select = [&](const std::vector<int> &first, const std::vector<int> &second) {
		problem.args["variable_to_simulation"] = {variable("shape"), variable("shape")};
		problem.args["parameters"] = json::array();
		for (int i = 0; i < 2; ++i)
		{
			json &shape = problem.args["variable_to_simulation"][i];
			shape["active_geometry_nodes"] = {{"type", "boundary"}, {"selection", i == 0 ? first : second}};
			shape["composition"] = json::array({{{"type", "slice"}, {"parameter_index", i}}});
			problem.args["parameters"].push_back({{"number", {{"state", 0}, {"surface_selection", i == 0 ? first : second}}}});
		}
	};
	select({2}, {4});
	CHECK_NOTHROW(problem.init());
	select({2}, {3});
	CHECK_THROWS_WITH(problem.init(), Catch::Matchers::ContainsSubstring("Two shape variables"));
	// The common corner can be moved in different directions.
	problem.args["variable_to_simulation"][0]["active_dimensions"] = {0};
	problem.args["variable_to_simulation"][1]["active_dimensions"] = {1};
	problem.args["parameters"] = {{{"number", 3}}, {{"number", 3}}};
	CHECK_NOTHROW(problem.init());
}

TEST_CASE("mesh smoothing is used only if some vertices are free", "[opt_input]")
{
	SmallOptimization problem;
	problem.states = {elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 3)))};
	problem.args["variable_to_simulation"] = json::array({variable("shape")});
	problem.args["functionals"] = json::array({{{"type", "volume"}, {"state", 0}}});
	problem.args["solver"]["advanced"]["enable_slim"] = true;
	const bool only_boundary = GENERATE(false, true);
	if (only_boundary)
		problem.args["variable_to_simulation"][0]["active_geometry_nodes"] = {{"type", "boundary"}, {"selection", {1, 2, 3, 4}}};
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	problem.value(x);
	CHECK(problem.opt.nl_problem->after_line_search_custom_operation(x, 1.1 * x) == only_boundary);
}

TEST_CASE("values per body cannot be used as vertex positions", "[opt_input]")
{
	SmallOptimization problem;
	problem.states = {elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)))};
	problem.args["variable_to_simulation"] = json::array({variable("shape")});
	problem.args["variable_to_simulation"][0]["composition"] = json::array({{{"type", "per-body-to-per-node"}, {"state", 0}}});
	CHECK_THROWS_WITH(problem.init(), Catch::Matchers::ContainsSubstring("per-body-to-per-node"));
}

TEST_CASE("values per body are not given to the nodes of obstacles", "[opt_input]")
{
	SmallOptimization problem;
	const std::string mesh = problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2));
	json state = small_scene("", {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}, {"rho", 1}});
	const auto translated = [&](const double x) { return json{{"translation", {x, 0}}}; };
	state["geometry"] = {{{"mesh", mesh}, {"volume_selection", 1}},
						 {{"mesh", mesh}, {"volume_selection", 2}, {"transformation", translated(2)}},
						 {{"mesh", mesh}, {"is_obstacle", true}, {"transformation", translated(4)}}};
	state["time"] = {{"dt", 0.05}, {"time_steps", 2}};
	state["contact"] = {{"enabled", true}, {"use_convergent_formulation", true}};
	state["solver"] = tight_solver();
	state["solver"]["contact"] = {{"barrier_stiffness", 100}};
	problem.states = {state};
	problem.opt.init(problem.input(), problem.strict);
	problem.opt.create_varforms(1);

	const auto map = from_json::build_parametrization({{"type", "per-body-to-per-node"}, {"state", 0}}, problem.opt.varforms, {});
	Eigen::VectorXd values(4);
	values << 1, 2, 3, 4;
	const Eigen::VectorXd y = map->eval(values);
	const int n_nodes = problem.opt.varforms[0]->primary_space().n_bases;
	REQUIRE(y.size() == 2 * n_nodes);
	REQUIRE(n_nodes == 27);
	// 9 nodes per body, and zero for the obstacle
	CHECK(y.sum() == Catch::Approx(9 * values.sum()));
	CHECK(y.squaredNorm() == Catch::Approx(9 * values.squaredNorm()));
	const Eigen::VectorXd term = Eigen::VectorXd::Ones(y.size());
	const Eigen::VectorXd grad = map->apply_jacobian(term, values);
	CHECK((grad - Eigen::VectorXd::Constant(4, 9)).norm() < 1e-12);
}

namespace
{
	/// Move the interior vertices of a distorted mesh of [0, 2] x [0, 1] and find Young's modulus as above.
	void shape_and_material(SmallOptimization &problem)
	{
		youngs_modulus_from_length(problem, 1.7);
		// The mesh covers [0, 1] x [0, 2] before the transformation.
		problem.dir.write("bar.msh", grid_mesh(Cell::Triangle, 4, [](const Eigen::Vector3d &p) -> Eigen::Vector3d {
							  const double bump = std::sin(M_PI * p.x()) * std::sin(M_PI * p.y());
							  return {p.x() + 0.1 * bump, 2 * p.y() - 0.15 * bump, 0};
						  }));
		problem.states[0]["geometry"]["mesh"] = (problem.dir.path() / "bar.msh").string();
		problem.states[0]["geometry"]["transformation"] = {{"scale", {2, 0.5}}};
		problem.states[0]["geometry"]["volume_selection"] = 1;
		// The bar is twice as long.
		problem.args["functionals"][0]["target_displacement"][0] = 2 * problem.args["functionals"][0]["target_displacement"][0].get<double>();

		json shape = variable("shape");
		shape["active_geometry_nodes"] = {{"type", "interior"}, {"selection", {1}}};
		shape["composition"] = json::array({{{"type", "slice"}, {"parameter_index", 0}}});
		problem.args["variable_to_simulation"].insert(problem.args["variable_to_simulation"].begin(), shape);
		problem.args["variable_to_simulation"][1]["composition"][0]["parameter_index"] = 1;
		problem.args["parameters"].insert(problem.args["parameters"].begin(), json{{"number", {{"state", 0}, {"volume_selection", {1}}, {"exclude_boundary_nodes", true}}}});
		problem.args["functionals"].push_back({{"type", "AMIPS"}, {"state", 0}, {"weight", 1e-3}});
		problem.args["solver"]["nonlinear"]["max_iterations"] = 60;
		problem.args["solver"]["nonlinear"]["allow_out_of_iterations"] = true;
		problem.args["output"]["log"]["level"] = "off";
	}

	/// Adds the sides of the bounding box with the ids of small_scene to a triangle mesh.
	void write_side_ids(const std::string &path)
	{
		std::ifstream in(path);
		std::vector<std::string> lines;
		for (std::string line; std::getline(in, line);)
			lines.push_back(line);
		in.close();

		const auto find = [&](const std::string &line) { return std::find(lines.begin(), lines.end(), line) - lines.begin(); };
		const int first_node = find("$Nodes") + 2, n_nodes = std::stoi(lines[first_node - 1]);
		Eigen::MatrixXd V(n_nodes, 2);
		for (int i = 0; i < n_nodes; ++i)
		{
			int id;
			std::istringstream(lines[first_node + i]) >> id >> V(i, 0) >> V(i, 1);
		}
		const int first_cell = find("$Elements") + 2, n_cells = std::stoi(lines[first_cell - 1]);
		std::vector<std::string> sides;
		for (int e = 0; e < n_cells; ++e)
		{
			int id, type, tags, body, entity, v[3];
			std::istringstream(lines[first_cell + e]) >> id >> type >> tags >> body >> entity >> v[0] >> v[1] >> v[2];
			for (int i = 0; i < 3; ++i)
			{
				const int a = v[i], b = v[(i + 1) % 3];
				for (int side = 0; side < 4; ++side)
				{
					const int d = side % 2;
					const double position = side < 2 ? V.col(d).minCoeff() : V.col(d).maxCoeff();
					if (std::abs(V(a - 1, d) - position) > 1e-8 || std::abs(V(b - 1, d) - position) > 1e-8)
						continue;
					std::ostringstream line;
					line << n_cells + sides.size() + 1 << " 1 2 " << side + 1 << " " << side + 1 << " " << a << " " << b;
					sides.push_back(line.str());
				}
			}
		}
		lines[first_cell - 1] = std::to_string(n_cells + sides.size());
		lines.insert(lines.begin() + first_cell + n_cells, sides.begin(), sides.end());

		std::ofstream out(path);
		for (const std::string &line : lines)
			out << line << "\n";
	}

	Eigen::MatrixXd bounding_box(const varform::DifferentiableVarForm &varform)
	{
		Eigen::MatrixXd vertices, box(2, 2);
		varform.get_vertices(vertices);
		box << vertices.colwise().minCoeff(), vertices.colwise().maxCoeff();
		return box;
	}
} // namespace

TEST_CASE("periodic remeshing is requested after the given number of iterations", "[opt_input]")
{
	SmallOptimization problem;
	shape_and_material(problem);
	problem.args["remeshing"] = {{"trigger", {{"periodic", {{"period", 3}}}}}};
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	for (int iteration = 1; iteration <= 6; ++iteration)
	{
		CAPTURE(iteration);
		CHECK(problem.opt.nl_problem->stop(x) == (iteration % 3 == 0));
	}
}

TEST_CASE("remeshing keeps the domain and the values of the other variables", "[opt_input]")
{
	SmallOptimization problem;
	shape_and_material(problem);
	problem.args["remeshing"] = {{"max_restarts", 1}, {"trigger", {{"periodic", {{"period", 8}}}}}};
	const std::string log_path = (problem.dir.path() / "log.txt").string();
	problem.args["output"]["log"] = {{"level", "error"}, {"quiet", true}, {"path", log_path}, {"file_level", "info"}};

	REQUIRE(problem.opt.run(problem.input(), /*strict_validation=*/true) == EXIT_SUCCESS);
	problem.opt.init_logger("", spdlog::level::err, spdlog::level::err, /*is_quiet=*/true); // closes the file
	std::ifstream log_file(log_path);
	const std::string log((std::istreambuf_iterator<char>(log_file)), std::istreambuf_iterator<char>());
	for (const std::string round : {"remesh_round_0", "remesh_round_1"})
		CHECK_THAT(log, Catch::Matchers::ContainsSubstring("Saving adjoint output to " + (problem.dir.path() / "out" / round).lexically_normal().string()));

	REQUIRE(std::filesystem::exists(problem.dir.path() / "out" / "remesh_round_1"));

	Eigen::MatrixXd expected(2, 2);
	expected << 0, 0, 2, 1;
	CHECK((bounding_box(*problem.opt.varforms[0]) - expected).norm() < 1e-8);
	CHECK(problem.opt.varforms[0]->get_mesh().get_body_id(0) == 1);

	// The second round starts from the modulus of the first round.
	const double initial = problem.opt.args["parameters"][1]["initial"][0];
	CHECK(std::abs(initial - 1.7) < 0.9 * std::abs(1 - 1.7));
	// The last round is solved until convergence.
	CHECK(problem.opt.args["remeshing"]["trigger"].empty());
}

TEST_CASE("remeshing keeps a body id that is stored in the mesh", "[opt_input]")
{
	SmallOptimization problem;
	shape_and_material(problem);
	problem.args["remeshing"] = {{"max_restarts", 1}, {"trigger", {{"periodic", {{"period", 3}}}}}};
	json &geometry = problem.states[0]["geometry"];
	int id = 1; // stored in the mesh
	geometry.erase("volume_selection");
	SECTION("without a selection") {}
	SECTION("with an offset")
	{
		id = 5;
		geometry["volume_selection"] = {{"id_offset", 4}};
	}
	SECTION("with side ids that are selected again")
	{
		write_side_ids(geometry["mesh"]);
	}
	problem.states[0]["materials"]["id"] = id;
	problem.states[0]["materials"] = json::array({problem.states[0]["materials"]});
	problem.args["parameters"][0]["number"]["volume_selection"] = {id};
	problem.args["variable_to_simulation"][0]["active_geometry_nodes"]["selection"] = {id};

	REQUIRE(problem.opt.run(problem.input(), /*strict_validation=*/true) == EXIT_SUCCESS);
	REQUIRE(std::filesystem::exists(problem.dir.path() / "out" / "remesh_round_1"));
	const mesh::Mesh &mesh = problem.opt.varforms[0]->get_mesh();
	for (int e = 0; e < mesh.n_elements(); ++e)
		CHECK(mesh.get_body_id(e) == id);
}

TEST_CASE("remeshing keeps the shape of the other simulations", "[opt_input]")
{
	SmallOptimization problem;
	shape_and_material(problem);
	problem.states.push_back(problem.states[0]);
	problem.states[1]["boundary_conditions"]["rhs"] = {5, 3};
	json shape = problem.args["variable_to_simulation"][0];
	shape["state"] = 1;
	shape["composition"][0]["parameter_index"] = 2;
	problem.args["variable_to_simulation"].push_back(shape);
	problem.args["parameters"].push_back(problem.args["parameters"][0]);
	problem.args["parameters"][2]["number"]["state"] = 1;
	SECTION("number of parameters from a selection") {}
	SECTION("fixed number of parameters")
	{
		// The mesh of this simulation does not change.
		problem.args["parameters"][2] = {{"number", 18}};
	}
	problem.args["functionals"].push_back({{"type", "AMIPS"}, {"state", 1}, {"weight", 1e-2}});
	problem.args["functionals"].push_back({{"type", "elastic_energy"}, {"state", 1}});
	problem.args["remeshing"] = {{"state", 0}, {"max_restarts", 1}, {"trigger", {{"periodic", {{"period", 5}}}}}};
	const json input = problem.input();

	Eigen::VectorXd initial;
	{
		OptState opt;
		json without_remeshing = input;
		without_remeshing.erase("remeshing");
		opt.init(without_remeshing, true);
		opt.create_varforms(1);
		opt.init_variables();
		opt.initial_guess(initial);
	}
	REQUIRE(problem.opt.run(input, /*strict_validation=*/true) == EXIT_SUCCESS);
	REQUIRE(std::filesystem::exists(problem.dir.path() / "out" / "remesh_round_1"));

	// The second round starts from the shape at the end of the first round.
	const Eigen::VectorXd restart = problem.opt.args["parameters"][2]["initial"];
	REQUIRE(restart.size() == 18);
	CHECK((restart - initial.tail(18)).norm() > 1e-3);
	CHECK(problem.opt.varforms[1]->get_mesh().n_vertices() == 25);
}

TEST_CASE("a range of parameters in front of the shape is valid after remeshing", "[opt_input]")
{
	SmallOptimization problem;
	shape_and_material(problem);
	problem.args["parameters"] = {problem.args["parameters"][1], problem.args["parameters"][0]};
	problem.args["variable_to_simulation"] = {problem.args["variable_to_simulation"][1], problem.args["variable_to_simulation"][0]};
	problem.args["variable_to_simulation"][0]["composition"][0] = {{"type", "slice"}, {"from", 0}, {"to", 1}};
	problem.args["variable_to_simulation"][1]["composition"][0]["parameter_index"] = 1;
	problem.args["functionals"].push_back({{"type", "power"}, {"power", 2}, {"weight", 1e-8}, {"objective", {{"type", "parametrized_product"}, {"parametrization", json::array({{{"type", "slice"}, {"from", 0}, {"to", 1}}})}}}});
	problem.args["remeshing"] = {{"max_restarts", 1}, {"trigger", {{"periodic", {{"period", 8}}}}}};
	REQUIRE(problem.opt.run(problem.input(), /*strict_validation=*/true) == EXIT_SUCCESS);
	const double initial = problem.opt.args["parameters"][0]["initial"][0];
	CHECK(std::abs(initial - 1.7) < 0.9 * std::abs(1 - 1.7));
}

TEST_CASE("remeshing without restarts is the same as no remeshing", "[opt_input]")
{
	Eigen::MatrixXd vertices[2];
	for (int i = 0; i < 2; ++i)
	{
		SmallOptimization problem;
		shape_and_material(problem);
		// A single geometry can be given without a list.
		REQUIRE(problem.states[0]["geometry"].is_object());
		if (i == 1)
			problem.args["remeshing"] = {{"max_restarts", 0}, {"trigger", {{"periodic", {{"period", 1}}}}}};
		REQUIRE(problem.opt.run(problem.input(), true) == EXIT_SUCCESS);
		problem.opt.varforms[0]->get_vertices(vertices[i]);
	}
	REQUIRE(vertices[0].rows() == vertices[1].rows());
	CHECK((vertices[0] - vertices[1]).norm() < 1e-12);
}

TEST_CASE("inputs that cannot be remeshed are rejected before the optimization", "[opt_input]")
{
	SmallOptimization problem;
	shape_and_material(problem);
	problem.args["remeshing"] = {{"max_restarts", 1}, {"trigger", {{"periodic", {{"period", 1}}}}}};
	json &shape = problem.args["parameters"][0];
	json &geometry = problem.states[0]["geometry"];
	std::string message;

	SECTION("two bodies in two meshes")
	{
		json other = geometry;
		other["transformation"]["translation"] = {5, 0};
		other["volume_selection"] = 2;
		geometry = {geometry, other};
		message = "only one geometry";
	}
	SECTION("two bodies in one mesh")
	{
		geometry["volume_selection"] = json::array({{{"id", 2}, {"box", {{0, 0}, {0.5, 1}}}, {"relative", true}}, {{"id", 1}, {"box", {{0, 0}, {1, 1}}}, {"relative", true}}});
		shape["number"]["volume_selection"] = {1, 2};
		problem.args["variable_to_simulation"][0]["active_geometry_nodes"]["selection"] = {1, 2};
		// two moduli for two bodies
		problem.args["parameters"][1] = {{"number", 2}, {"initial", {1, 1}}};
		problem.args["variable_to_simulation"][1]["composition"][2]["size"] = 2;
		problem.args["variable_to_simulation"][1]["composition"][2]["start"] = 2;
		message = "only one volume id";
	}
	SECTION("fixed number of shape parameters")
	{
		shape["number"] = 2 * 9;
		message = "number of vertices";
	}
	SECTION("material per element")
	{
		problem.args["variable_to_simulation"][1]["composition"].erase(4);
		message = "per-body-to-per-elem";
	}
	SECTION("side ids that are stored in the mesh")
	{
		geometry.erase("surface_selection");
		write_side_ids(geometry["mesh"]);
		message = "surface_selection";
	}
	SECTION("empty selection of the sides")
	{
		geometry["surface_selection"] = json::array();
		write_side_ids(geometry["mesh"]);
		message = "surface_selection";
	}
	SECTION("range of parameters behind the shape")
	{
		problem.args["variable_to_simulation"][1]["composition"][0] = {{"type", "slice"}, {"from", 18}, {"to", 19}};
		message = "parameter_index";
	}
	SECTION("range of parameters for the shape")
	{
		problem.args["variable_to_simulation"][0]["composition"][0] = {{"type", "slice"}, {"from", 0}, {"to", 18}};
		message = "parameter_index";
	}
	SECTION("fixed number of all parameters")
	{
		std::swap(problem.args["parameters"][0], problem.args["parameters"][1]);
		problem.args["variable_to_simulation"][0]["composition"][0]["parameter_index"] = 1;
		problem.args["variable_to_simulation"][1]["composition"][0] = {{"type", "slice"}, {"from", 0}, {"to", 1}, {"last", 19}};
		message = "parameter_index";
	}
	SECTION("range of parameters behind the shape in an objective")
	{
		problem.args["functionals"].push_back({{"type", "power"}, {"power", 2}, {"objective", {{"type", "parametrized_product"}, {"parametrization", json::array({{{"type", "slice"}, {"from", 18}, {"to", 19}}})}}}});
		message = "in front of";
	}
	SECTION("the shapes of two simulations with the same parameters")
	{
		problem.states.push_back(problem.states[0]);
		problem.args["variable_to_simulation"].push_back(problem.args["variable_to_simulation"][0]);
		problem.args["variable_to_simulation"][2]["state"] = 1;
		message = "another simulation";
	}
	CHECK_THROWS_WITH(problem.opt.run(problem.input(), true), Catch::Matchers::ContainsSubstring(message));
}

TEST_CASE("point ids that are stored in the mesh are not lost by remeshing", "[opt_input]")
{
	// Only meshes in HDF5 files can store point ids.
	SmallOptimization problem;
	shape_and_material(problem);
	problem.args["remeshing"] = {{"max_restarts", 1}, {"trigger", {{"periodic", {{"period", 1}}}}}};
	const std::filesystem::path path = problem.dir.path() / "input.h5";
	{
		const io::FileSystemIO files(problem.dir.path());
		mesh::MeshData data = mesh::MeshLoader(files).load_fem("bar.msh")->to_mesh_data();
		data.node_ids.assign(data.vertices.rows(), 7);
		io::CheckpointWriter writer(path, json::object(), io::CheckpointMetadata());
		writer.write_mesh("/checkpoint/meshes/active", data);
		writer.write_matrix("/checkpoint/state/solution", Eigen::MatrixXd::Ones(3, 1));
		writer.finalize();
	}
	problem.states[0]["geometry"]["mesh"] = "/checkpoint/meshes/active";
	json args = problem.input();
	args["states"][0]["path"] = "/state.json";
	h5pp::File(path, h5pp::FileAccess::READWRITE).writeDataset(problem.states[0].dump(), "state.json");

	CHECK_THROWS_WITH(problem.opt.run(args, io::HDF5IO(path), true), Catch::Matchers::ContainsSubstring("point_selection"));
}

namespace
{
	/// The error of a small elastic problem after a change of the state; empty if there is none.
	std::string error_of(const std::string &variable_type, const std::function<void(json &, const SmallOptimization &)> &change, const json &nodes = json())
	{
		SmallOptimization problem;
		problem.states = {elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)))};
		problem.args["variable_to_simulation"] = json::array({variable(variable_type)});
		if (!nodes.is_null())
			problem.args["variable_to_simulation"][0]["active_geometry_nodes"] = nodes;
		problem.args["functionals"] = json::array({{{"type", "stress_norm"}, {"state", 0}}});
		change(problem.states[0], problem);
		try
		{
			problem.create();
		}
		catch (const std::exception &e)
		{
			return e.what();
		}
		return "";
	}
} // namespace

TEST_CASE("simulations without a complete adjoint are rejected", "[opt_input]")
{
	const json time = {{"dt", 0.1}, {"time_steps", 2}};
	const auto check = [](const std::string &option, const std::function<void(json &, const SmallOptimization &)> &change) {
		CAPTURE(option);
		CHECK_THAT(error_of("elastic", change), Catch::Matchers::ContainsSubstring(option));
	};

	CHECK(error_of("elastic", [&](json &state, const SmallOptimization &) { state["time"] = time; }) == "");
	check("quasistatic", [&](json &state, const SmallOptimization &) {
		state["time"] = time;
		state["time"]["quasistatic"] = true;
	});
	check("rayleigh_damping", [&](json &state, const SmallOptimization &) {
		state["time"] = time;
		state["solver"]["rayleigh_damping"] = json::array({{{"form", "elasticity"}, {"stiffness_ratio", 0.1}}});
	});

	CHECK(error_of("elastic", [](json &state, const SmallOptimization &) { add_contact(state, {{"friction_coefficient", 0.2}}); }) == "");
	CHECK(error_of("elastic", [](json &state, const SmallOptimization &) { add_contact(state, {{"use_gcp_formulation", true}}); }) == "");
	check("friction_coefficient", [](json &state, const SmallOptimization &) { add_contact(state, {{"use_gcp_formulation", true}, {"friction_coefficient", 0.2}}); });
	check("use_esp_formulation", [](json &state, const SmallOptimization &) { add_contact(state, {{"use_esp_formulation", true}}); });

	check("zero_mean", [](json &state, const SmallOptimization &) { state["constraints"]["zero_mean"] = true; });
	check("boundary_conditions/periodic", [](json &state, const SmallOptimization &) { state["boundary_conditions"]["periodic"] = json::array({{{"boundary_ids", {2, 4}}}}); });
	const auto constraint = [](const SmallOptimization &problem) {
		const std::string path = (problem.dir.path() / "constraint.hdf5").string();
		h5pp::File file(path, h5pp::FileAccess::REPLACE);
		Eigen::MatrixXd A = Eigen::MatrixXd::Zero(1, 9), b(1, 2);
		A(0, 8) = 1;
		b << 0.1, -0.02;
		file.writeDataset(A, "A");
		file.writeDataset(b, "b");
		return path;
	};
	check("hard", [&](json &state, const SmallOptimization &problem) { state["constraints"]["hard"] = json::array({constraint(problem)}); });
	CHECK(error_of("elastic", [&](json &state, const SmallOptimization &problem) { state["constraints"]["soft"] = json::array({{{"data", constraint(problem)}, {"weight", 50}}}); }) == "");
}

TEST_CASE("shape variables are rejected if a force or a value misses in the shape derivative", "[opt_input]")
{
	const json interior = {{"type", "interior"}, {"selection", {1}}};
	const auto rejected_for_shapes = [&](const std::string &option, const bool also_interior, const std::function<void(json &)> &change) {
		CAPTURE(option);
		const auto change_state = [&](json &state, const SmallOptimization &) { change(state); };
		CHECK_THAT(error_of("shape", change_state), Catch::Matchers::ContainsSubstring(option));
		CHECK(error_of("elastic", change_state) == "");
		CHECK((error_of("shape", change_state, interior) == "") == !also_interior);
	};

	CHECK(error_of("shape", [](json &, const SmallOptimization &) {}) == "");
	rejected_for_shapes("friction_coefficient", true, [](json &state) { add_contact(state, {{"friction_coefficient", 0.2}}); });
	rejected_for_shapes("tangential_adhesion_coefficient", true, [](json &state) {
		add_contact(state, {{"adhesion", {{"adhesion_enabled", true}, {"dhat_p", 1e-3}, {"dhat_a", 2e-3}, {"adhesion_strength", 1}, {"tangential_adhesion_coefficient", 0.1}}}});
	});
	rejected_for_shapes("materials", true, [](json &state) { state["materials"]["E"] = "100 + 10 * x"; });
	rejected_for_shapes("rhs", true, [](json &state) { state["boundary_conditions"]["rhs"] = {0, "x*y"}; });
	CHECK(error_of("shape", [](json &state, const SmallOptimization &) { state["boundary_conditions"]["rhs"] = {0, "exp(1)"}; }) == "");
	rejected_for_shapes("initial_conditions", true, [](json &state) {
		state["time"] = {{"dt", 0.1}, {"time_steps", 2}};
		state["initial_conditions"]["velocity"] = json::array({{{"id", 1}, {"value", {"x", 0}}}});
	});
	rejected_for_shapes("dirichlet_boundary", false, [](json &state) { state["boundary_conditions"]["dirichlet_boundary"][0]["value"] = {"0.1*y", 0}; });
	rejected_for_shapes("neumann_boundary", false, [](json &state) { state["boundary_conditions"]["neumann_boundary"][0]["value"] = {"y", 0}; });
	rejected_for_shapes("pressure_boundary", false, [](json &state) { state["boundary_conditions"]["pressure_boundary"] = json::array({{{"id", 4}, {"value", "x"}}}); });
}

TEST_CASE("shapes can be optimized if no vertex with a value that depends on the position moves", "[opt_input]")
{
	// Body 1 is the left half of the square, the vertices of the interface belong to both bodies.
	SmallOptimization problem;
	const auto body = [](const Eigen::Vector3d &c) { return c.x() < 0.5 ? 1 : 2; };
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 4, nullptr, body)));
	json material = state["materials"], other = state["materials"];
	material["id"] = 1;
	other["id"] = 2;
	std::string option;
	bool transient = false;
	SECTION("material")
	{
		material["E"] = "100 + 50 * x";
		option = "materials";
	}
	SECTION("material of a list of bodies")
	{
		material["id"] = {1, 3};
		material["E"] = "100 + 50 * x";
		option = "materials";
	}
	SECTION("body force")
	{
		state["boundary_conditions"]["rhs"] = {{{"id", 1}, {"value", {"5*x", 0}}}, {{"id", 2}, {"value", {1, 2}}}};
		option = "rhs";
	}
	SECTION("initial velocity")
	{
		state["initial_conditions"]["velocity"] = {{{"id", 1}, {"value", {"x*x", 0}}}, {{"id", 2}, {"value", {0.1, 0.2}}}};
		option = "initial_conditions/velocity";
		transient = true;
	}
	if (transient)
		state["time"] = {{"dt", 0.05}, {"time_steps", 3}};
	state["materials"] = {material, other};
	problem.states = {state};
	problem.args["variable_to_simulation"] = json::array({variable("shape")});
	json &nodes = problem.args["variable_to_simulation"][0]["active_geometry_nodes"];
	const json objective = {{"type", "stress_norm"}, {"state", 0}};
	problem.args["functionals"] = json::array({transient ? json{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "uniform"}, {"static_objective", objective}} : objective});

	// Only the right side of body 2
	nodes = {{"type", "boundary"}, {"selection", {3}}};
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	const auto [derivative, fd] = problem.derivatives(x, 1e-5, SmallOptimization::direction(x.size()));
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-5));

	for (const json &selection : {json{{"type", "boundary"}, {"selection", {1}}}, json{{"type", "interior"}, {"selection", {2}}}, json::array()})
	{
		CAPTURE(selection.dump());
		nodes = selection;
		CHECK_THROWS_WITH(problem.create(), Catch::Matchers::ContainsSubstring(option));
	}
	// A projection of the initial values depends on the shape of all bodies.
	nodes = {{"type", "boundary"}, {"selection", {3}}};
	problem.opt.state_args[0]["space"]["advanced"]["bc_method"] = "lsq";
	if (transient)
		CHECK_THROWS_WITH(problem.create(), Catch::Matchers::ContainsSubstring(option));
	else
		CHECK_NOTHROW(problem.create());
}

TEST_CASE("optimizations accept Dirichlet conditions with a list of ids", "[opt_input]")
{
	SECTION("shape of a side without values that depend on the position")
	{
		const auto change = [](json &state, const SmallOptimization &) {
			state["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", json::array({1})}, {"value", {"0.1*y", 0}}}});
		};
		CHECK(error_of("shape", change, {{"type", "boundary"}, {"selection", {3}}}) == "");
		CHECK_THAT(error_of("shape", change, {{"type", "boundary"}, {"selection", {4}}}), Catch::Matchers::ContainsSubstring("dirichlet_boundary"));
	}

	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 3)));
	const int time_steps = 3;
	state["time"] = {{"dt", 0.05}, {"time_steps", time_steps}};
	problem.args["variable_to_simulation"] = json::array({variable("dirichlet-boundary")});
	problem.args["functionals"] = json::array({{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "uniform"}, {"static_objective", {{"type", "stress_norm"}, {"state", 0}}}}});
	int n_ids = 0;
	SECTION("values for all ids of a list")
	{
		state["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", {1, 2}}, {"value", {0.1, -0.05}}}});
		n_ids = 2;
	}
	SECTION("values for one id of a list")
	{
		state["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", {1, 2}}, {"value", {0.1, -0.05}}}});
		problem.args["variable_to_simulation"][0]["active_boundary_ids"] = {2};
		n_ids = 1;
	}
	SECTION("list of ids in another condition")
	{
		state["boundary_conditions"]["dirichlet_boundary"] = {{{"id", 1}, {"value", {0.1, -0.05}}}, {{"id", {2, 4}}, {"value", {0, 0}}}};
		problem.args["variable_to_simulation"][0]["active_boundary_ids"] = {1};
		n_ids = 1;
	}
	if (n_ids == 0)
		return;
	problem.states = {state};
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	REQUIRE(x.size() == 2 * n_ids * time_steps);
	CHECK((x - Eigen::Vector2d(0.1, -0.05).replicate(n_ids * time_steps, 1)).norm() < 1e-14);
	const auto [derivative, fd] = problem.derivatives(x, 1e-5, SmallOptimization::direction(x.size()));
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-5));
}

TEST_CASE("a reference that no variable changes can use options without an adjoint", "[opt_input]")
{
	SmallOptimization problem;
	json state = elastic_state(problem.dir.write("square.msh", grid_mesh(Cell::Triangle, 2)));
	json reference = state;
	reference["boundary_conditions"]["neumann_boundary"][0]["value"] = {3, 7};
	const json time = {{"dt", 0.1}, {"time_steps", 2}};
	std::string option;
	SECTION("quasistatic")
	{
		state["time"] = reference["time"] = time;
		reference["time"]["quasistatic"] = true;
		option = "quasistatic";
	}
	SECTION("Rayleigh damping")
	{
		state["time"] = reference["time"] = time;
		reference["solver"]["rayleigh_damping"] = json::array({{{"form", "elasticity"}, {"stiffness_ratio", 0.1}}});
		option = "rayleigh_damping";
	}
	SECTION("GCP contact with friction")
	{
		add_contact(reference, {{"use_gcp_formulation", true}, {"friction_coefficient", 0.2}});
		option = "friction_coefficient";
	}
	SECTION("ESP contact")
	{
		add_contact(reference, {{"use_esp_formulation", true}});
		option = "use_esp_formulation";
	}
	SECTION("periodic boundary")
	{
		reference["boundary_conditions"]["periodic"] = json::array({{{"boundary_ids", {2, 4}}}});
		option = "boundary_conditions/periodic";
	}
	SECTION("zero mean")
	{
		reference["constraints"]["zero_mean"] = true;
		reference["boundary_conditions"].erase("dirichlet_boundary");
		reference["boundary_conditions"]["neumann_boundary"] = {{{"id", 1}, {"value", {-3, 0}}}, {{"id", 3}, {"value", {3, 0}}}};
		option = "zero_mean";
	}
	SECTION("hard constraint")
	{
		const std::string path = (problem.dir.path() / "constraint.hdf5").string();
		h5pp::File file(path, h5pp::FileAccess::REPLACE);
		Eigen::MatrixXd A = Eigen::MatrixXd::Zero(1, 9), b(1, 2);
		A(0, 8) = 1;
		b << 0.1, -0.02;
		file.writeDataset(A, "A");
		file.writeDataset(b, "b");
		reference["constraints"]["hard"] = json::array({path});
		option = "constraints/hard";
	}
	problem.states = {state, reference};
	problem.args["variable_to_simulation"] = json::array({variable("elastic")});
	const json objective = {{"type", "target"}, {"state", 0}, {"target_state", 1}, {"surface_selection", {3}}};
	problem.args["functionals"] = json::array({state.contains("time") ? json{{"type", "transient_integral"}, {"state", 0}, {"integral_type", "uniform"}, {"static_objective", objective}} : objective});
	problem.create();
	Eigen::VectorXd x;
	problem.opt.initial_guess(x);
	const auto [derivative, fd] = problem.derivatives(x, 1e-2, SmallOptimization::direction(x.size()));
	CHECK(std::abs(fd) > 1e-10);
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-5));

	// The adjoint of the second simulation is needed if a variable changes it, or its initial guess.
	json args = problem.input();
	args["states"][1]["initial_guess"] = 0;
	problem.opt.init(args, problem.strict);
	CHECK_THROWS_WITH(problem.opt.create_varforms(1), Catch::Matchers::ContainsSubstring(option));
	problem.args["variable_to_simulation"][0]["state"] = {0, 1};
	CHECK_THROWS_WITH(problem.create(), Catch::Matchers::ContainsSubstring(option));
}

TEST_CASE("generated meshes are loaded without a warning", "[opt_input]")
{
	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	args["geometry"] = json::array({args["geometry"]});
	State state;
	state.init(args, /*strict_validation=*/true);
	json geometry = state.args["geometry"];
	REQUIRE(geometry.is_array());
	Units units;
	units.init(state.args["units"]);
	varform::DifferentiableVarForm::set_generated_mesh(geometry[0], dir.write("generated.msh", grid_mesh(Cell::Triangle, 3)));

	std::ostringstream log;
	const auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(log);
	const auto level = logger().level();
	logger().set_level(spdlog::level::warn);
	logger().sinks().push_back(sink);
	const io::FileSystemIO resources(dir.path());
	const auto mesh = mesh::GeometryLoader(units, resources).load_fem(geometry);
	logger().sinks().pop_back();
	logger().set_level(level);

	CHECK(mesh->n_vertices() == 16);
	CHECK(log.str() == "");
}
