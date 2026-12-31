// Tests for elastic solves, contact and the augmented Lagrangian.
#include "SmallScene.hpp"
#include "VarFormTestAccess.hpp"

#include <polyfem/io/Checkpoint.hpp>
#include <polyfem/solver/ALSolver.hpp>
#include <polyfem/solver/CachedLinearSolver.hpp>
#include <polyfem/solver/NLHomoProblem.hpp>
#include <polyfem/solver/NLProblem.hpp>
#include <polyfem/solver/forms/BarrierContactForm.hpp>
#include <polyfem/solver/forms/ElasticForm.hpp>
#include <polyfem/solver/forms/FrictionForm.hpp>
#include <polyfem/solver/forms/InertiaForm.hpp>
#include <polyfem/solver/forms/NormalAdhesionForm.hpp>
#include <polyfem/solver/forms/PeriodicContactForm.hpp>
#include <polyfem/solver/forms/RayleighDampingForm.hpp>
#include <polyfem/solver/forms/TangentialAdhesionForm.hpp>
#include <polyfem/solver/forms/lagrangian/MatrixLagrangianForm.hpp>
#include <polyfem/time_integrator/ImplicitTimeIntegrator.hpp>
#include <polyfem/varforms/ThermoElasticVarForm.hpp>

#include <polysolve/linear/Solver.hpp>
#include <polysolve/nonlinear/PostStepData.hpp>

#include <h5pp/h5pp.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <sstream>

using namespace polyfem;
using namespace polyfem::test;

namespace
{
	/// The solver data of a nonlinear elastic form, for example after a run.
	struct NonlinearAccess : varform::NonlinearElasticVarForm
	{
		static solver::SolveData &solve_data(varform::VarForm &form)
		{
			return dynamic_cast<varform::NonlinearElasticVarForm &>(form).*(&NonlinearAccess::solve_data_);
		}
		/// The unknowns with which a homogenization starts: the periodic fluctuation and the macro displacement gradient.
		static Eigen::VectorXd start_homogenization(varform::VarForm &form, Eigen::MatrixXd &solution)
		{
			return (dynamic_cast<varform::NonlinearElasticVarForm &>(form).*(&NonlinearAccess::init_homogenization_solve))(solution, 0, nullptr);
		}
		static const json &form_args(varform::VarForm &form)
		{
			return dynamic_cast<varform::NonlinearElasticVarForm &>(form).*(&NonlinearAccess::args);
		}
	};

	json dirichlet(const int id, const json &value)
	{
		return {{"id", id}, {"value", value}};
	}

	/// Runs a scene and calls a function after every step, before the time integrator moves on.
	SceneResult run_scene(const json &args, const varform::ForwardStepCallback &post_step)
	{
		SceneResult result;
		result.state = std::make_unique<State>();
		result.state->init(args, true);
		result.state->load_mesh();
		result.state->variational_formulation->solve(result.solution, nullptr, post_step);
		return result;
	}

	/// The nodal values of an output field.
	Eigen::VectorXd output_field(const varform::VarForm &form, const Eigen::MatrixXd &solution, const std::string &name)
	{
		const int dim = form.output_space().mesh->dimension();
		io::OutputSample sample;
		sample.node_ids = Eigen::VectorXi::LinSpaced(solution.size() / dim, 0, solution.size() / dim - 1);
		for (const io::OutputField &field : form.output_fields(sample, solution, io::OutputFieldOptions{{name}}))
			if (field.name == name)
				return utils::flatten(field.values);
		throw std::runtime_error("no field " + name);
	}

	std::vector<double> sorted(const Eigen::MatrixXd &values)
	{
		std::vector<double> result(values.data(), values.data() + values.size());
		std::sort(result.begin(), result.end());
		return result;
	}

	/// The number of nonlinear solves of a type ("al" or "rc") in the statistics.
	int count_solves(const varform::VarForm &form, const std::string &type, const bool only_lagging = false)
	{
		int count = 0;
		for (const json &info : VarFormTestAccess::solver_info(form))
			count += info["type"] == type && (!only_lagging || info.contains("lag_i"));
		return count;
	}

	/// The mesh of a cell with a horizontal slit, periodic in x and y: two solid layers joined
	/// by a column on each side. The faces of the slit are 0.01 apart.
	GridMesh slit_cell()
	{
		const int n = 5;
		GridMesh mesh = grid_mesh(Cell::Triangle, n);
		std::vector<std::vector<int>> cells;
		for (const std::vector<int> &cell : mesh.cells)
		{
			Eigen::Vector3d center = Eigen::Vector3d::Zero();
			for (const int v : cell)
				center += mesh.vertices[v] / double(cell.size());
			if (center.y() < 0.4 || center.y() > 0.6 || center.x() < 0.2 || center.x() > 0.8)
				cells.push_back(cell);
		}
		mesh.cells = cells;
		mesh.bodies.assign(cells.size(), 1);
		for (Eigen::Vector3d &v : mesh.vertices)
			v.y() = v.y() < 0.5 ? v.y() * 0.495 / 0.4 : 1 - (1 - v.y()) * 0.495 / 0.4;
		return mesh;
	}

	/// Compression in y of the cell with a slit, enough to bring its faces into contact.
	json slit_cell_scene(const TempDirectory &directory, const bool periodic_contact, const double E = 100)
	{
		json args = small_scene(directory.write("cell.msh", slit_cell()), {{"type", "NeoHookean"}, {"E", E}, {"nu", 0.3}, {"rho", 0.01 * E}});
		args["boundary_conditions"]["periodic"] = {{{"boundary_ids", {1, 3}}}, {{"boundary_ids", {2, 4}}}};
		args["constraints"] = {
			{"zero_mean", true},
			{"macro_displacement_gradient", {{"value", {{0, 0}, {0, -0.05}}}, {"fixed_components", {0, 1, 2, 3}}}}};
		args["contact"] = {{"enabled", true}, {"dhat", 0.005}, {"periodic", periodic_contact}};
		return args;
	}

	/// A periodic cell: two solid layers joined by columns, with a horizontal slit of height 0.01 between
	/// the columns. The content is moved by half a period in the directions d with the bit d of moved.
	GridMesh moved_slit_cell(const Cell type, const int moved, const bool has_slit = true)
	{
		const int n = 4;
		const auto layer = [](const double x) { return std::min(int(x * n), n - 1); };
		// The two inner layers of the unmoved cell
		const auto is_inner = [&](const int i, const int d) {
			const int unmoved = (i + ((moved >> d) & 1) * n / 2) % n;
			return unmoved == 1 || unmoved == 2;
		};

		std::vector<double> y = {0};
		for (int j = 0; j < n; ++j)
			y.push_back(y.back() + (is_inner(j, 1) ? 0.005 : 0.495));
		const bool is_volume = type == Cell::Tet || type == Cell::Hex;
		const GridMesh grid = grid_mesh(
			type, n, [&](const Eigen::Vector3d &p) { return Eigen::Vector3d(p.x(), y[std::lround(p.y() * n)], p.z()); },
			[&](const Eigen::Vector3d &center) {
				return has_slit && is_inner(layer(center.x()), 0) && is_inner(layer(center.y()), 1) && (!is_volume || is_inner(layer(center.z()), 2)) ? 2 : 1;
			});

		// Without the cells and the vertices in the slit
		GridMesh mesh;
		mesh.type = type;
		std::map<int, int> new_index;
		for (size_t i = 0; i < grid.cells.size(); ++i)
		{
			if (grid.bodies[i] == 2)
				continue;
			mesh.cells.push_back(grid.cells[i]);
			for (int &v : mesh.cells.back())
			{
				const auto [it, is_new] = new_index.emplace(v, mesh.vertices.size());
				if (is_new)
					mesh.vertices.push_back(grid.vertices[v]);
				v = it->second;
			}
		}
		mesh.bodies.assign(mesh.cells.size(), 1);
		return mesh;
	}

	/// A block above a fixed obstacle, with gravity and a horizontal initial velocity.
	json sliding_block_scene(const TempDirectory &directory, const json &material)
	{
		const std::string block = directory.write("block.msh", grid_mesh(Cell::Triangle, 1, [](const Eigen::Vector3d &x) -> Eigen::Vector3d {
													  return Eigen::Vector3d(0.1 * x.x(), 0.1 * x.y() + 0.0005, 0);
												  }));
		const std::string ground = directory.write("ground.msh", grid_mesh(Cell::Triangle, 1, [](const Eigen::Vector3d &x) -> Eigen::Vector3d {
													   return Eigen::Vector3d(2 * x.x() - 1, 0.1 * x.y() - 0.1, 0);
												   }));
		json args = small_scene(block, material);
		args["geometry"] = {
			{{"mesh", block}, {"surface_selection", {{"threshold", 1e-6}}}},
			{{"mesh", ground}, {"is_obstacle", true}}};
		args["contact"] = {{"enabled", true}, {"dhat", 0.001}, {"epsv", 0.001}, {"friction_coefficient", 0.5}};
		args["boundary_conditions"]["rhs"] = {0, 10};
		args["initial_conditions"]["velocity"] = {{{"id", 1}, {"value", {0.2, 0}}}};
		args["time"] = {{"dt", 0.01}, {"time_steps", 2}, {"integrator", "ImplicitEuler"}};
		return args;
	}

	/// Two blocks, one above the other, held at the bottom and at the top; the gap is 0.006.
	json adhesive_blocks_scene(const TempDirectory &directory, const double strength)
	{
		const auto block = [&](const std::string &name, const double y) {
			return directory.write(name, grid_mesh(Cell::Triangle, 2, [y](const Eigen::Vector3d &x) -> Eigen::Vector3d {
									   return Eigen::Vector3d(x.x(), x.y() + y, 0);
								   }));
		};
		json args = small_scene("", {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}, {"rho", 1}});
		args["geometry"] = {
			{{"mesh", block("lower.msh", -1)}, {"surface_selection", {{"threshold", 1e-6}}}},
			{{"mesh", block("upper.msh", 0.006)}, {"surface_selection", {{"threshold", 1e-6}, {"id_offset", 10}}}}};
		args["contact"] = {
			{"enabled", true},
			{"dhat", 0.001},
			{"adhesion", {{"adhesion_enabled", true}, {"dhat_p", 0.002}, {"dhat_a", 0.01}, {"adhesion_strength", strength}}}};
		args["boundary_conditions"]["dirichlet_boundary"] = {dirichlet(2, {0, 0}), dirichlet(14, {0, 0})};
		return args;
	}

	json thermo_material(const double E = 1000)
	{
		return {
			{"type", "ThermoElasticity"},
			{"displacement_space_id", 0},
			{"temperature_space_id", 1},
			{"elastic_material", {{"type", "NeoHookean"}, {"E", E}, {"nu", 0.3}}},
			{"alpha", 0.01},
			{"T0", 300},
			{"rho", 1},
			{"heat_capacity", 1},
			{"conductivity", 1}};
	}
} // namespace

// ---------------------------------------------------------------- linear forms

TEST_CASE("transient linear elasticity agrees with the nonlinear solver", "[elastic_solve]")
{
	const std::string integrator = GENERATE("ImplicitEuler", "ImplicitNewmark", "BDF2", "BDF3");
	const std::string option = GENERATE("none", "time-dependent stiffness", "viscous damping", "damping with one viscosity", "damping with an expression", "damping with a unit", "Rayleigh damping");
	if (option.rfind("damping", 0) == 0 && integrator != "BDF2")
		return;
	CAPTURE(integrator, option);

	json material = {{"type", "LinearElasticity"}, {"E", 100}, {"nu", 0.3}, {"rho", 2}};
	if (option == "time-dependent stiffness")
		material["E"] = "100*(1+20*t)";
	else if (option == "viscous damping")
	{
		material["phi"] = 10;
		material["psi"] = 10;
	}
	else if (option == "damping with one viscosity")
		material["psi"] = 10;
	else if (option == "damping with an expression")
		material["phi"] = "10+x";
	else if (option == "damping with a unit")
		material["psi"] = {{"value", 0.01}, {"unit", "kPa*s"}};

	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), material);
	args["boundary_conditions"] = {
		{"dirichlet_boundary", {dirichlet(2, {"0.1*t", 0})}},
		{"neumann_boundary", {{{"id", 3}, {"value", {"10*t", 1}}}}},
		{"rhs", {1, "3+t"}}};
	args["initial_conditions"]["velocity"] = {{{"id", 1}, {"value", {"0.3*y", "0.2*x"}}}};
	args["time"] = {{"dt", 0.05}, {"time_steps", 4}, {"integrator", integrator}};
	if (option == "Rayleigh damping")
		args["solver"]["rayleigh_damping"] = {{{"form", "elasticity"}, {"stiffness", 0.1}}};
	const SceneResult linear = run_scene(args);
	const bool is_linear_form = dynamic_cast<varform::LinearElasticVarForm *>(linear.state->variational_formulation.get()) != nullptr;
	CHECK(is_linear_form == (option == "none" || option == "time-dependent stiffness"));

	// A pressure boundary selects the nonlinear solver.
	args["boundary_conditions"]["pressure_boundary"] = {{{"id", 4}, {"value", 0}}};
	const SceneResult nonlinear = run_scene(args);
	REQUIRE(nonlinear.state->variational_formulation->name() == "NonlinearElasticTransient");

	CHECK(linear.solution.norm() > 1e-2);
	CHECK((linear.solution - nonlinear.solution).lpNorm<Eigen::Infinity>() < 1e-7);

	if (option.rfind("damping", 0) == 0)
	{
		args["materials"].erase("phi");
		args["materials"].erase("psi");
		CHECK((run_scene(args).solution - linear.solution).lpNorm<Eigen::Infinity>() > 1e-4);
	}
}

TEST_CASE("exported forces of transient linear elasticity are in balance", "[elastic_solve]")
{
	const std::string integrator = GENERATE("ImplicitEuler", "ImplicitNewmark", "BDF2", "BDF3");
	CAPTURE(integrator);

	const TempDirectory directory;
	json args = small_scene(
		directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)),
		{{"type", "LinearElasticity"}, {"E", 100}, {"nu", 0.3}, {"rho", 2}});
	// No Dirichlet condition: the sum of the forces is zero at every node.
	args["boundary_conditions"] = {{"neumann_boundary", {{{"id", 3}, {"value", {"10*t", 1}}}}}, {"rhs", {1, "3+t"}}};
	args["initial_conditions"]["velocity"] = {{{"id", 1}, {"value", {"0.3*y", "0.2*x"}}}};
	args["time"] = {{"dt", 0.05}, {"time_steps", 4}, {"integrator", integrator}};
	args["output"]["paraview"]["options"]["forces"] = true;

	std::unique_ptr<State> state = std::make_unique<State>();
	state->init(args, true);
	state->load_mesh();
	int checked_steps = 0;
	Eigen::MatrixXd solution;
	state->variational_formulation->solve(solution, nullptr, [&](const int step, const Eigen::MatrixXd &u) {
		if (step == 0)
			return;
		CAPTURE(step);
		const Eigen::VectorXd inertia = output_field(*state->variational_formulation, u, "inertia_forces");
		const Eigen::VectorXd sum = inertia + output_field(*state->variational_formulation, u, "elastic_forces")
									+ output_field(*state->variational_formulation, u, "body_forces");
		CHECK(inertia.norm() > 0.1);
		CHECK(sum.norm() < 1e-8 * inertia.norm());
		++checked_steps;
	});
	CHECK(checked_steps == 4);
}

TEST_CASE("saved velocity and acceleration belong to the saved step", "[elastic_solve]")
{
	const std::string type = GENERATE("LinearElasticity", "NeoHookean", "ThermoElasticity");
	CAPTURE(type);

	const TempDirectory directory;
	json args = small_scene(
		directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)),
		type == "ThermoElasticity" ? thermo_material() : json({{"type", type}, {"E", 100}, {"nu", 0.3}, {"rho", 2}}));
	if (type == "ThermoElasticity")
		args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", 300}, {"fe_space", 1}}};
	// Free fall
	args["boundary_conditions"]["rhs"] = type == "ThermoElasticity" ? json({{{"value", {0, 2}}, {"fe_space", 0}}}) : json({0, 2});
	args["time"] = {{"dt", 0.1}, {"time_steps", 3}, {"integrator", "ImplicitEuler"}};
	args["output"]["directory"] = directory.path().string();
	args["output"]["advanced"] = {{"save_time_sequence", true}};
	args["output"]["paraview"] = {{"file_name", "out.pvd"}, {"options", {{"use_hdf5", true}, {"velocity", true}, {"acceleration", true}}}};
	const SceneResult result = run_scene(args);

	for (int step = 1; step <= 3; ++step)
	{
		CAPTURE(step);
		const h5pp::File file((directory.path() / ("step_" + std::to_string(step) + ".hdf")).string(), h5pp::FileAccess::READONLY);
		const auto velocity = file.readDataset<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>("/VTKHDF/PointData/velocity");
		const auto acceleration = file.readDataset<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>("/VTKHDF/PointData/acceleration");
		CHECK(velocity.col(1).cwiseAbs().minCoeff() == Catch::Approx(2 * 0.1 * step));
		CHECK(velocity.col(1).cwiseAbs().maxCoeff() == Catch::Approx(2 * 0.1 * step));
		CHECK(acceleration.col(1).cwiseAbs().minCoeff() == Catch::Approx(2));
		CHECK(acceleration.col(1).cwiseAbs().maxCoeff() == Catch::Approx(2));
	}
}

TEST_CASE("a quasistatic linear run gives the static solution of the last load", "[elastic_solve]")
{
	const bool incompressible = GENERATE(false, true);
	CAPTURE(incompressible);

	json material = {{"type", "LinearElasticity"}, {"E", 100}, {"nu", 0.3}, {"rho", 2}};
	if (incompressible)
		material.update({{"type", "IncompressibleLinearElasticity"}, {"displacement_space_id", 0}, {"pressure_space_id", 1}});
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), material);
	if (incompressible)
		args["space"]["discr_order"] = {{{"fe_space", 0}, {"order", 2}}, {{"fe_space", 1}, {"order", 1}}};
	args["boundary_conditions"] = {{"dirichlet_boundary", {dirichlet(2, {0, 0})}}, {"rhs", {1, 3}}};
	const SceneResult at_rest = run_scene(args);

	args["boundary_conditions"]["rhs"] = {"t", "3*t"};
	args["time"] = {{"tend", 1}, {"time_steps", 2}, {"integrator", "ImplicitEuler"}, {"quasistatic", true}};
	const SceneResult incremental = run_scene(args);

	CHECK(at_rest.solution.norm() > 1e-2);
	CHECK((at_rest.solution - incremental.solution).lpNorm<Eigen::Infinity>() < 1e-8);
}

TEST_CASE("transient incompressible elasticity integrates the acceleration", "[elastic_solve]")
{
	json args;
	const TempDirectory directory;
	args = small_scene(
		directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)),
		{{"type", "IncompressibleLinearElasticity"}, {"E", 100}, {"nu", 0.45}, {"rho", 2}, {"displacement_space_id", 0}, {"pressure_space_id", 1}});
	args["space"]["discr_order"] = {{{"fe_space", 0}, {"order", 2}}, {{"fe_space", 1}, {"order", 1}}};

	SECTION("free fall with an initial velocity")
	{
		// Implicit Euler for constant acceleration g gives u_n = n dt v + n (n+1) / 2 dt^2 g.
		const double dt = GENERATE(0.1, 0.01);
		const int steps = GENERATE(1, 4);
		CAPTURE(dt, steps);
		args["boundary_conditions"]["rhs"] = {{{"value", {0, 3}}, {"fe_space", 0}}};
		args["initial_conditions"]["velocity"] = {{{"id", 1}, {"value", {0.5, 0}}, {"fe_space", 0}}};
		args["time"] = {{"dt", dt}, {"time_steps", steps}, {"integrator", "ImplicitEuler"}};
		const SceneResult result = run_scene(args);
		const int n_nodes = 25;
		for (int i = 0; i < n_nodes; ++i)
		{
			CHECK(result.solution(2 * i) == Catch::Approx(steps * dt * 0.5));
			CHECK(std::abs(result.solution(2 * i + 1)) == Catch::Approx(steps * (steps + 1) / 2 * dt * dt * 3));
		}
	}

	SECTION("motion that is linear in space and quadratic in time")
	{
		// u = t^2 (x, -y): the stress is constant and rho u'' = 2 rho (x, -y). Newmark is exact for it.
		args["boundary_conditions"]["dirichlet_boundary"] = json::array();
		for (int side = 1; side <= 4; ++side)
			args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", side}, {"value", {"x*t^2", "-y*t^2"}}, {"fe_space", 0}});
		args["boundary_conditions"]["rhs"] = {{{"value", {"-2*x", "2*y"}}, {"fe_space", 0}}};
		args["initial_conditions"]["acceleration"] = {{{"id", 1}, {"value", {"2*x", "-2*y"}}, {"fe_space", 0}}};
		args["time"] = {{"dt", 0.25}, {"time_steps", 4}, {"integrator", "ImplicitNewmark"}};
		const SceneResult result = run_scene(args);

		std::vector<double> expected;
		for (int i = 0; i < 25; ++i)
		{
			expected.push_back((i % 5) / 4.);
			expected.push_back(-(i % 5) / 4.);
		}
		std::sort(expected.begin(), expected.end());
		const std::vector<double> values = sorted(result.solution.topRows(50));
		for (int i = 0; i < 50; ++i)
			CHECK(values[i] == Catch::Approx(expected[i]).margin(1e-10));
	}
}

TEST_CASE("options that incompressible elasticity does not support are errors", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = small_scene(
		directory.write("mesh.msh", grid_mesh(Cell::Triangle, 1)),
		{{"type", "IncompressibleLinearElasticity"}, {"E", 100}, {"nu", 0.45}, {"displacement_space_id", 0}, {"pressure_space_id", 1}});
	args["space"]["discr_order"] = {{{"fe_space", 0}, {"order", 2}}, {{"fe_space", 1}, {"order", 1}}};
	args["time"] = {{"dt", 0.1}, {"time_steps", 1}, {"integrator", "ImplicitEuler"}};
	CHECK_NOTHROW(run_scene(args));
	args["solver"]["rayleigh_damping"] = {{{"form", "elasticity"}, {"stiffness", 0.1}}};
	CHECK_THROWS(run_scene(args));
}

TEST_CASE("the stiffness of an anisotropic material can depend on time", "[elastic_solve]")
{
	// The second linear step and a nonlinear solve must use the stiffness of the current time.
	const std::string option = GENERATE("Young's modulus", "elasticity tensor", "fiber direction");
	const bool nonlinear = GENERATE(false, true);
	CAPTURE(option, nonlinear);

	json material = {{"type", "HookeLinearElasticity"}, {"rho", 1}};
	json last = material; // the material of the last step, t = 0.02
	if (option == "Young's modulus")
	{
		material.update({{"E", "1000*(1+100*t)"}, {"nu", 0.3}});
		last.update({{"E", 3000}, {"nu", 0.3}});
	}
	else
	{
		const bool rotated = option == "fiber direction";
		material["elasticity_tensor"] = {rotated ? json(2000) : json("2000*(1+50*t)"), 500, 0, 1000, 0, 300};
		last["elasticity_tensor"] = {rotated ? 2000 : 4000, 500, 0, 1000, 0, 300};
		if (rotated)
		{
			material["fiber_direction"] = json::array({json::array({"cos(50*t)", "-sin(50*t)"}), json::array({"sin(50*t)", "cos(50*t)"})});
			last["fiber_direction"] = {{std::cos(1.), -std::sin(1.)}, {std::sin(1.), std::cos(1.)}};
		}
	}

	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), material);
	args["boundary_conditions"] = {{"dirichlet_boundary", {dirichlet(2, {0, 0})}}, {"rhs", {5, 10}}};
	args["time"] = {{"dt", 0.01}, {"time_steps", 2}, {"integrator", "ImplicitEuler"}, {"quasistatic", nonlinear}};
	const SceneResult result = run_scene(args);
	if (!nonlinear)
	{
		// The last step solves (K + M / dt^2) u = f + M (2 u_1 - u_0) / dt^2: compare with the nonlinear solver.
		CHECK(dynamic_cast<varform::LinearElasticVarForm *>(result.state->variational_formulation.get()) != nullptr);
		args["boundary_conditions"]["pressure_boundary"] = {{{"id", 4}, {"value", 0}}};
		const Eigen::MatrixXd expected = run_scene(args).solution;
		CHECK((result.solution - expected).norm() < 1e-8 * expected.norm());
	}
	else
	{
		// A quasistatic run ends with the static solution of the last material.
		args.erase("time");
		args["materials"] = last;
		const Eigen::MatrixXd expected = run_scene(args).solution;
		CHECK((result.solution - expected).norm() < 1e-8 * expected.norm());
	}
}

TEST_CASE("a solve after an interrupted one starts with the initial velocity", "[elastic_solve]")
{
	const std::string type = GENERATE("LinearElasticity", "NeoHookean");
	CAPTURE(type);

	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", type}, {"E", 100}, {"nu", 0.3}, {"rho", 2}});
	args["initial_conditions"]["velocity"] = {{{"id", 1}, {"value", {0, 2}}}};
	args["time"] = {{"dt", 0.1}, {"time_steps", 1}, {"integrator", "ImplicitEuler"}};
	args["output"]["paraview"]["options"]["velocity"] = true;

	State state;
	state.init(args, true);
	state.load_mesh();
	Eigen::MatrixXd solution;
	CHECK_THROWS(state.variational_formulation->solve(solution, nullptr, [](const int step, const Eigen::MatrixXd &) {
		if (step == 1)
			throw std::runtime_error("stop");
	}));

	bool checked = false;
	solution.resize(0, 0);
	state.variational_formulation->solve(solution, nullptr, [&](const int step, const Eigen::MatrixXd &u) {
		if (step != 0)
			return;
		const Eigen::VectorXd velocity = output_field(*state.variational_formulation, u, "velocity");
		CHECK(velocity.lpNorm<Eigen::Infinity>() == Catch::Approx(2));
		checked = true;
	});
	CHECK(checked);
}

TEST_CASE("a time-dependent stiffness has its value at the end of the step", "[elastic_solve]")
{
	const bool incompressible = GENERATE(false, true);
	CAPTURE(incompressible);
	json material = {{"type", "LinearElasticity"}, {"E", "1000*(1+100*t)"}, {"nu", 0.3}, {"rho", 1}};
	if (incompressible)
		material.update({{"type", "IncompressibleLinearElasticity"}, {"displacement_space_id", 0}, {"pressure_space_id", 1}});
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), material);
	if (incompressible)
		args["space"]["discr_order"] = {{{"fe_space", 0}, {"order", 2}}, {{"fe_space", 1}, {"order", 1}}};
	args["boundary_conditions"] = {{"dirichlet_boundary", {dirichlet(2, {0, 0})}}, {"rhs", {0, 10}}};
	args["time"] = {{"dt", 0.01}, {"time_steps", 1}, {"integrator", "ImplicitEuler"}};
	const Eigen::MatrixXd solution = run_scene(args).solution;
	args["materials"]["E"] = 2000;
	const Eigen::MatrixXd expected = run_scene(args).solution;
	args["materials"]["E"] = 1000;
	CHECK((run_scene(args).solution - expected).norm() > 1e-2 * expected.norm());
	CHECK((solution - expected).norm() < 1e-10 * expected.norm());
}

TEST_CASE("a linear solver keeps the factorization only for the same matrix", "[elastic_solve]")
{
	/// Counts the factorizations.
	class CountingSolver : public polysolve::linear::Solver
	{
	public:
		CountingSolver(int &n_factorizations, bool &fails)
			: n_factorizations_(n_factorizations), fails_(fails), solver_(polysolve::linear::Solver::create(json({{"solver", "Eigen::SparseLU"}}), logger())) {}
		void analyze_pattern(const StiffnessMatrix &A, const int precond_num) override { solver_->analyze_pattern(A, precond_num); }
		void factorize(const StiffnessMatrix &A) override
		{
			++n_factorizations_;
			if (fails_)
				throw std::runtime_error("factorization failed");
			solver_->factorize(A);
		}
		void solve(const Ref<const VectorXd> b, Ref<VectorXd> x) override { solver_->solve(b, x); }

	private:
		int &n_factorizations_;
		bool &fails_;
		std::unique_ptr<polysolve::linear::Solver> solver_;
	};

	int count = 0;
	bool fails = false;
	solver::CachedLinearSolver cached(std::make_unique<CountingSolver>(count, fails));
	const auto factorizations_of_solve = [&](const StiffnessMatrix &A) {
		const int before = count;
		const Eigen::VectorXd expected = Eigen::VectorXd::LinSpaced(A.rows(), 1, 2);
		Eigen::VectorXd x(A.rows());
		cached.analyze_pattern(A, A.rows());
		cached.factorize(A);
		cached.solve(A * expected, x);
		CHECK((x - expected).norm() < 1e-12);
		return count - before;
	};

	StiffnessMatrix A = Eigen::MatrixXd(Eigen::Vector4d(1, 2, 3, 4).asDiagonal()).sparseView();
	A.makeCompressed();
	CHECK(factorizations_of_solve(A) == 1);
	CHECK(factorizations_of_solve(A) == 0);
	CHECK(factorizations_of_solve(StiffnessMatrix(A)) == 0);

	A.coeffRef(2, 2) = 5; // value
	CHECK(factorizations_of_solve(A) == 1);
	A.coeffRef(0, 1) = 5; // pattern
	A.makeCompressed();
	CHECK(factorizations_of_solve(A) == 1);
	CHECK(factorizations_of_solve(StiffnessMatrix(A.transpose())) == 1); // same values at other places
	CHECK(factorizations_of_solve(StiffnessMatrix(A.topLeftCorner(3, 3))) == 1);
	CHECK(factorizations_of_solve(StiffnessMatrix(A.topLeftCorner(3, 3))) == 0);

	// After a failure nothing is kept.
	fails = true;
	cached.analyze_pattern(A, A.rows());
	CHECK_THROWS(cached.factorize(A));
	fails = false;
	CHECK(factorizations_of_solve(A) == 1);
	CHECK(factorizations_of_solve(A) == 0);
}

TEST_CASE("the heat equation with growing order of BDF and changing boundary values", "[elastic_solve]")
{
	const TempDirectory directory;
	const double dt = 0.05;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 3)), {{"type", "Laplacian"}, {"rho", 2}});
	args["boundary_conditions"]["dirichlet_boundary"] = {dirichlet(1, "1+t^2"), dirichlet(3, "2*t")};
	args["time"] = {{"dt", dt}, {"time_steps", 6}, {"integrator", {{"type", "BDF"}, {"steps", 3}}}};
	const SceneResult result = run_scene(args);

	auto &form = *result.state->variational_formulation;
	StiffnessMatrix stiffness;
	VarFormTestAccess::build_stiffness_mat(form, stiffness);
	const Eigen::MatrixXd K(stiffness), M(VarFormTestAccess::mass_matrix(form));
	const auto debug = VarFormTestAccess::debug_data(form);
	Eigen::VectorXd x_coordinate(K.rows());
	for (const basis::ElementBases &element : *debug.bases)
		for (const basis::Basis &b : element.bases)
			x_coordinate(b.global()[0].index) = b.global()[0].node(0);

	const std::vector<std::vector<double>> alpha = {{1}, {4 / 3., -1 / 3.}, {18 / 11., -9 / 11., 2 / 11.}};
	const std::vector<double> beta = {1, 2 / 3., 6 / 11.};
	std::vector<Eigen::VectorXd> u = {Eigen::VectorXd::Zero(K.rows())};
	for (int step = 1; step <= 6; ++step)
	{
		const int order = std::min(step, 3) - 1;
		const double t = step * dt;
		Eigen::VectorXd previous = Eigen::VectorXd::Zero(K.rows());
		for (int i = 0; i <= order; ++i)
			previous += alpha[order][i] * u[step - 1 - i];
		Eigen::MatrixXd A = M + beta[order] * dt * K;
		Eigen::VectorXd b = M * previous;
		for (int i = 0; i < K.rows(); ++i)
			if (x_coordinate(i) < 1e-10 || x_coordinate(i) > 1 - 1e-10)
			{
				A.row(i).setZero();
				A(i, i) = 1;
				b(i) = x_coordinate(i) < 0.5 ? 1 + t * t : 2 * t;
			}
		u.push_back(A.partialPivLu().solve(b));
	}
	CHECK((result.solution - u.back()).norm() < 1e-11 * u.back().norm());
}

TEST_CASE("Rayleigh damping reduces the energy of a free vibration", "[elastic_solve]")
{
	// The trapezoidal rule keeps the energy of an undamped linear body.
	const double damping = GENERATE(0., 0.01);
	CAPTURE(damping);
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "LinearElasticity"}, {"E", 100}, {"nu", 0.3}, {"rho", 1}});
	args["boundary_conditions"]["dirichlet_boundary"] = {dirichlet(2, {0, 0})};
	args["initial_conditions"]["velocity"] = {{{"id", 1}, {"value", {"y", 0}}}};
	args["time"] = {{"dt", 0.02}, {"time_steps", 20}, {"integrator", "ImplicitNewmark"}};
	args["output"]["paraview"]["options"]["velocity"] = true;
	if (damping > 0)
		args["solver"]["rayleigh_damping"] = {{{"form", "elasticity"}, {"stiffness", damping}}};
	const SceneResult result = run_scene(args);

	StiffnessMatrix stiffness;
	const auto *linear = dynamic_cast<varform::LinearElasticVarForm *>(result.state->variational_formulation.get());
	CHECK((linear != nullptr) == (damping == 0));
	auto &form = dynamic_cast<varform::ElasticVarForm &>(*result.state->variational_formulation);
	const ElasticFormDebugData data = VarFormTestAccess::elastic_form_data(form);
	data.assembler.assemble(false, data.space.n_bases, data.bases, data.space.geometry_basis_list(), data.assembly_cache, 0, stiffness);
	const Eigen::VectorXd u = result.solution, v = output_field(form, result.solution, "velocity");
	const double energy = (u.dot(stiffness * u) + v.dot(data.mass * v)) / 2;
	const double initial_energy = 1. / 6; // int y^2 / 2
	if (damping == 0)
		CHECK(energy == Catch::Approx(initial_energy).epsilon(1e-8));
	else
		CHECK(energy < 0.8 * initial_energy);
}

TEST_CASE("a time-dependent diffusion coefficient is updated at every step", "[elastic_solve]")
{
	// u = x^2 + 2 int k solves u_t = (k u_x)_x. Implicit Euler gives 2 dt sum_j (1 + j dt) for the integral.
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "Electrostatics"}, {"epsilon", "1+t"}, {"rho", 1}});
	args["space"]["discr_order"] = 2;
	args["boundary_conditions"]["dirichlet_boundary"] = {
		dirichlet(1, "x^2+2*t+t*(t+0.1)"), dirichlet(3, "x^2+2*t+t*(t+0.1)")};
	args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", "x^2"}}};
	args["time"] = {{"dt", 0.1}, {"time_steps", 5}, {"integrator", "ImplicitEuler"}};
	const SceneResult result = run_scene(args);

	const std::vector<double> values = sorted(result.solution);
	REQUIRE(values.size() == 25);
	for (int i = 0; i < 25; ++i)
		CHECK(values[i] == Catch::Approx(std::pow((i / 5) / 4., 2) + 2 * 0.5 + 0.5 * 0.6));
}

// ---------------------------------------------------------------- thermoelasticity

TEST_CASE("stress does not change the temperature of a thermoelastic body", "[elastic_solve]")
{
	// Static: T = 300 + 10 x between two prescribed temperatures. Transient: T = 300 + 5 t in an insulated body
	// with a constant heat source. P1 and implicit Euler are exact for any deformation.
	const bool transient = GENERATE(false, true);
	CAPTURE(transient);

	const int n = 3;
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, n)), thermo_material());
	args["boundary_conditions"]["dirichlet_boundary"] = {
		{{"id", 1}, {"fe_space", 0}, {"value", {0, 0}}},
		{{"id", 3}, {"fe_space", 0}, {"value", {0, 0}}}};
	if (transient)
	{
		args["boundary_conditions"]["rhs"] = {{{"fe_space", 1}, {"value", -5}}};
		args["initial_conditions"]["solution"] = {{{"id", 1}, {"fe_space", 1}, {"value", 300}}};
		args["time"] = {{"dt", 0.5}, {"time_steps", 4}, {"integrator", "ImplicitEuler"}};
	}
	else
	{
		args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", 1}, {"fe_space", 1}, {"value", 300}});
		args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", 3}, {"fe_space", 1}, {"value", 310}});
	}
	const SceneResult result = run_scene(args);

	// The residual is not the gradient of an energy.
	for (const json &info : VarFormTestAccess::solver_info(*result.state->variational_formulation))
		CHECK(info["info"]["line_search"] == "ResidualBacktracking");

	const int n_nodes = (n + 1) * (n + 1);
	// The clamped body is under stress.
	CHECK(result.solution.topRows(2 * n_nodes).lpNorm<Eigen::Infinity>() > 1e-3);
	const std::vector<double> temperature = sorted(result.solution.bottomRows(n_nodes));
	for (int i = 0; i < n_nodes; ++i)
		CHECK(temperature[i] == Catch::Approx(transient ? 310 : 300 + 10. * (i / (n + 1)) / n).epsilon(1e-9));
}

TEST_CASE("a thermoelastic body expands freely", "[elastic_solve]")
{
	// Uniform temperature and no stress: F = exp(alpha (T - T0)) I.
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), thermo_material());
	args["boundary_conditions"]["dirichlet_boundary"] = {
		{{"id", 1}, {"fe_space", 0}, {"value", {0, 0}}, {"dimension", {true, false}}},
		{{"id", 2}, {"fe_space", 0}, {"value", {0, 0}}, {"dimension", {false, true}}},
		{{"id", 1}, {"fe_space", 1}, {"value", 310}},
		{{"id", 3}, {"fe_space", 1}, {"value", 310}}};
	const SceneResult result = run_scene(args);

	const std::vector<double> displacement = sorted(result.solution.topRows(18));
	for (int i = 0; i < 18; ++i)
		CHECK(displacement[i] == Catch::Approx((std::exp(0.1) - 1) * (i / 6) / 2).margin(1e-8));
	for (int i = 18; i < 27; ++i)
		CHECK(result.solution(i) == Catch::Approx(310));
}

TEST_CASE("thermoelastic runs check the initial position for intersections", "[elastic_solve]")
{
	const double shift = GENERATE(0.01, -0.01);
	CAPTURE(shift);
	const TempDirectory directory;
	const auto block = [&](const std::string &name, const double y) {
		return directory.write(name, grid_mesh(Cell::Triangle, 1, [y](const Eigen::Vector3d &x) -> Eigen::Vector3d {
								   return Eigen::Vector3d(x.x() * (1 + y), x.y() + y, 0);
							   }));
	};
	json args = small_scene("", thermo_material());
	args["geometry"] = {{{"mesh", block("lower.msh", 0)}}, {{"mesh", block("upper.msh", 1 + shift)}}};
	args["contact"] = {{"enabled", true}, {"dhat", 0.001}};
	args["initial_conditions"]["solution"] = {{{"id", 1}, {"fe_space", 1}, {"value", 300}}};
	args["time"] = {{"dt", 0.1}, {"time_steps", 1}, {"integrator", "ImplicitEuler"}};
	if (shift > 0)
		CHECK_NOTHROW(run_scene(args));
	else
		CHECK_THROWS(run_scene(args));
}

TEST_CASE("thermoelasticity uses the settings of the augmented Lagrangian solver", "[elastic_solve]")
{
	// The prescribed displacement turns the elements next to the boundary inside out as long as the other nodes do not move.
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 3)), thermo_material());
	args["boundary_conditions"]["dirichlet_boundary"] = {
		{{"id", 2}, {"fe_space", 0}, {"value", {0, 0}}},
		{{"id", 4}, {"fe_space", 0}, {"value", {0, -0.4}}},
		{{"id", 1}, {"fe_space", 1}, {"value", 300}},
		{{"id", 3}, {"fe_space", 1}, {"value", 300}}};
	const SceneResult result = run_scene(args);
	REQUIRE(count_solves(*result.state->variational_formulation, "al") > 0);

	args["solver"]["augmented_lagrangian"]["nonlinear"] = {{"max_iterations", 1}};
	CHECK_THROWS(run_scene(args));
}

// ---------------------------------------------------------------- contact, friction, adhesion

TEST_CASE("adhesion does not depend on the time step without inertia", "[elastic_solve]")
{
	const TempDirectory directory;
	const SceneResult without = run_scene(adhesive_blocks_scene(directory, 1e-12));
	json args = adhesive_blocks_scene(directory, 1e-2);
	const SceneResult at_rest = run_scene(args);
	const double effect = (at_rest.solution - without.solution).lpNorm<Eigen::Infinity>();
	CAPTURE(effect);
	REQUIRE(effect > 1e-6);
	REQUIRE(effect < 2e-3);

	for (const double dt : {0.1, 1., 3.})
	{
		CAPTURE(dt);
		args["time"] = {{"dt", dt}, {"time_steps", 1}, {"integrator", "ImplicitEuler"}, {"quasistatic", true}};
		CHECK((run_scene(args).solution - at_rest.solution).lpNorm<Eigen::Infinity>() < 1e-3 * effect);
	}
}

TEST_CASE("all energies of a transient problem have the scale of the time integrator", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = adhesive_blocks_scene(directory, 1e-6);
	args["contact"]["friction_coefficient"] = 0.1;
	args["contact"]["adhesion"]["tangential_adhesion_coefficient"] = 0.1;
	args["time"] = {{"dt", 0.1}, {"time_steps", 2}, {"integrator", "BDF2"}};
	const SceneResult result = run_scene(args);

	const solver::SolveData &data = NonlinearAccess::solve_data(*result.state->variational_formulation);
	const double scaling = data.time_integrator->acceleration_scaling();
	CHECK(scaling == Catch::Approx(0.01 * 4 / 9.));
	REQUIRE(data.normal_adhesion_form != nullptr);
	REQUIRE(data.tangential_adhesion_form != nullptr);
	CHECK(data.elastic_form->weight() == Catch::Approx(scaling));
	CHECK(data.friction_form->weight() == Catch::Approx(scaling));
	CHECK(data.normal_adhesion_form->weight() == Catch::Approx(scaling));
	CHECK(data.tangential_adhesion_form->weight() == Catch::Approx(scaling));
}

TEST_CASE("friction iterations are done in every elastic formulation", "[elastic_solve]")
{
	const bool thermo = GENERATE(false, true);
	CAPTURE(thermo);
	const TempDirectory directory;
	json args = sliding_block_scene(directory, thermo ? thermo_material(1e5) : json({{"type", "NeoHookean"}, {"E", 1e5}, {"nu", 0.3}, {"rho", 100}}));
	if (thermo)
	{
		args["materials"]["rho"] = 100;
		args["initial_conditions"]["solution"] = {{{"id", 1}, {"fe_space", 1}, {"value", 300}}};
		args["initial_conditions"]["velocity"][0]["fe_space"] = 0;
		args["boundary_conditions"]["rhs"] = {{{"fe_space", 0}, {"value", {0, 10}}}};
	}
	args["solver"]["contact"] = {{"friction_iterations", 4}, {"friction_convergence_tol", 1e-14}, {"barrier_stiffness", 1e5}};
	const SceneResult result = run_scene(args);
	const auto &friction = NonlinearAccess::solve_data(*result.state->variational_formulation).friction_form;
	REQUIRE(friction != nullptr);
	CHECK(count_solves(*result.state->variational_formulation, "rc", true) > 0);
}

TEST_CASE("friction iterations use the tolerance of the last solve", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = sliding_block_scene(directory, {{"type", "NeoHookean"}, {"E", 1e5}, {"nu", 0.3}, {"rho", 100}});
	args["solver"]["contact"] = {{"friction_iterations", 4}, {"friction_convergence_tol", 1e-14}, {"barrier_stiffness", 1e5}};
	args["solver"]["nonlinear"] = {{"grad_norm_tol", 1e-9}, {"rel_grad_norm_tol", 0}, {"first_grad_norm_tol", 1e-12}};
	args["solver"]["augmented_lagrangian"]["nonlinear"] = {{"grad_norm_tol", 1e-3}, {"rel_grad_norm_tol", 0}, {"first_grad_norm_tol", 1e-4}};
	const SceneResult result = run_scene(args);

	double first = 0, lagged = 0;
	int n_lagged = 0;
	for (const json &info : VarFormTestAccess::solver_info(*result.state->variational_formulation))
	{
		double &norm = info.contains("lag_i") ? lagged : first;
		n_lagged += info.contains("lag_i");
		norm = std::max(norm, info["info"]["gradNorm"].get<double>());
	}
	REQUIRE(n_lagged > 0);
	CAPTURE(first, lagged);
	CHECK(lagged < 100 * first);
}

TEST_CASE("periodic contact rejects options that it does not support", "[elastic_solve]")
{
	const std::string option = GENERATE("none", "friction", "adhesion", "GCP", "ESP");
	CAPTURE(option);
	const TempDirectory directory;
	json args = slit_cell_scene(directory, true);
	if (option == "friction")
		args["contact"]["friction_coefficient"] = 0.1;
	else if (option == "adhesion")
		args["contact"]["adhesion"] = {{"adhesion_enabled", true}};
	else if (option == "GCP")
		args["contact"]["use_gcp_formulation"] = true;
	else if (option == "ESP")
		args["contact"]["use_esp_formulation"] = true;

	State state;
	if (option == "none")
		CHECK_NOTHROW(state.init(args, true));
	else
		CHECK_THROWS(state.init(args, true));
}

TEST_CASE("friction acts in a homogenization", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = slit_cell_scene(directory, false);
	args["constraints"]["macro_displacement_gradient"]["value"] = {{0, 0.05}, {0, -0.05}};
	const SceneResult smooth = run_scene(args);
	args["contact"]["friction_coefficient"] = 0.5;
	args["contact"]["epsv"] = 1e-3;
	args["solver"]["contact"]["friction_iterations"] = 3;
	const SceneResult rough = run_scene(args);
	CHECK((smooth.solution - rough.solution).lpNorm<Eigen::Infinity>() > 1e-4);
}

TEST_CASE("the problem of a homogenization passes its state to the periodic contact", "[elastic_solve]")
{
	const TempDirectory directory;
	const SceneResult result = run_scene(slit_cell_scene(directory, true));
	const solver::SolveData &data = NonlinearAccess::solve_data(*result.state->variational_formulation);
	REQUIRE(data.periodic_contact_form != nullptr);
	for (const bool project : {true, false})
	{
		data.nl_problem->set_project_to_psd(project);
		CHECK(data.periodic_contact_form->is_project_to_psd() == project);
		CHECK(data.elastic_form->is_project_to_psd() == project);
	}
}

TEST_CASE("the energy of periodic contact is the one of a single cell", "[elastic_solve]")
{
	const Cell type = GENERATE(Cell::Triangle, Cell::Quad, Cell::Tet);
	const int dim = type == Cell::Tet ? 3 : 2;
	CAPTURE(dim, int(type));

	const TempDirectory directory;
	// The barrier form at the undeformed cell with an applied macro displacement gradient
	const auto evaluate = [&](const GridMesh &cell, const bool periodic_contact, const double stretch, Eigen::VectorXd &gradient) {
		json args = small_scene(directory.write("cell.msh", cell), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
		args["boundary_conditions"]["periodic"] = {{{"boundary_ids", {1, 3}}}, {{"boundary_ids", {2, 4}}}};
		json macro_strain = json::array();
		std::vector<int> components;
		for (int i = 0; i < dim * dim; ++i)
			components.push_back(i);
		for (int i = 0; i < dim; ++i)
			macro_strain.push_back(std::vector<double>(dim, 0));
		if (dim == 3)
			args["boundary_conditions"]["periodic"].push_back({{"boundary_ids", {5, 6}}});
		args["constraints"] = {{"zero_mean", true}, {"macro_displacement_gradient", {{"value", macro_strain}, {"fixed_components", components}}}};
		// All faces of the slit are in contact.
		args["contact"] = {{"enabled", true}, {"dhat", 0.02}, {"periodic", periodic_contact}};
		args["solver"]["contact"]["barrier_stiffness"] = 1e3;

		State state;
		state.init(args, true);
		state.load_mesh();
		VarFormTestAccess::prepare(*state.variational_formulation);
		Eigen::MatrixXd solution = Eigen::MatrixXd::Zero(VarFormTestAccess::debug_data(*state.variational_formulation).n_bases * dim, 1);
		Eigen::VectorXd x = NonlinearAccess::start_homogenization(*state.variational_formulation, solution);
		const solver::SolveData &data = NonlinearAccess::solve_data(*state.variational_formulation);
		if (!periodic_contact)
		{
			const Eigen::VectorXd u = Eigen::VectorXd::Zero(x.size() - dim * dim);
			data.contact_form->init(u);
			data.contact_form->solution_changed(u);
			data.contact_form->first_derivative(u, gradient);
			return data.contact_form->value(u);
		}
		x.setZero();
		x(x.size() - dim * dim + dim + 1) = stretch;
		data.periodic_contact_form->init(x);
		data.periodic_contact_form->solution_changed(x);
		data.periodic_contact_form->first_derivative(x, gradient);
		return data.periodic_contact_form->value(x);
	};

	Eigen::VectorXd gradient, moved_gradient, ignored;
	const GridMesh cell = moved_slit_cell(type, 0);
	const double energy = evaluate(cell, true, 0, gradient);
	CHECK(energy > 0);
	// All contacts are inside of this cell. The single cell also has contacts between the short edges on its
	// outer sides, which are not on the surface of the periodic body; a cell without a slit has only these.
	const double single_energy = evaluate(cell, false, 0, ignored) - evaluate(moved_slit_cell(type, 0, /*has_slit=*/false), false, 0, ignored);
	CHECK(energy == Catch::Approx(single_energy).epsilon(1e-10));

	const double compressed_energy = evaluate(cell, true, -0.2, gradient);
	CHECK(compressed_energy > energy);
	for (int moved = 1; moved < (1 << dim); ++moved)
	{
		CAPTURE(moved);
		const GridMesh moved_cell = moved_slit_cell(type, moved);
		CHECK(evaluate(moved_cell, true, 0, moved_gradient) == Catch::Approx(energy).epsilon(1e-10));
		CHECK(evaluate(moved_cell, true, -0.2, moved_gradient) == Catch::Approx(compressed_energy).epsilon(1e-10));
		// The force on the macro displacement gradient
		CHECK((moved_gradient.tail(dim * dim) - gradient.tail(dim * dim)).norm() <= 1e-9 * gradient.tail(dim * dim).norm());
	}

	// The derivative along the stretch, with contacts across a side
	const double step = 1e-5;
	const GridMesh moved_cell = moved_slit_cell(type, 2);
	const double fd = (evaluate(moved_cell, true, -0.2 + step, ignored) - evaluate(moved_cell, true, -0.2 - step, ignored)) / (2 * step);
	CHECK(gradient(gradient.size() - dim * dim + dim + 1) == Catch::Approx(fd).epsilon(1e-5));
}

TEST_CASE("the output of a homogenization has the forces of the periodic contact", "[elastic_solve]")
{
	const bool transient = GENERATE(false, true);
	CAPTURE(transient);
	const TempDirectory directory;
	json args = slit_cell_scene(directory, true);
	args["solver"]["nonlinear"] = {{"grad_norm_tol", 1e-10}, {"rel_grad_norm_tol", 0}};
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", transient ? "result.pvd" : "result.vtu"}, {"options", {{"forces", true}, {"contact_forces", true}}}};
	if (transient)
		args["time"] = {{"dt", 1}, {"time_steps", 1}, {"quasistatic", true}};
	SceneResult result = run_scene(args);
	const varform::VarForm &form = *result.state->variational_formulation;
	REQUIRE_NOTHROW(form.export_data(result.solution));

	const Eigen::VectorXd contact = output_field(form, result.solution, "periodic_contact_forces");
	const Eigen::VectorXd elastic = output_field(form, result.solution, "elastic_forces");
	CHECK(contact.lpNorm<Eigen::Infinity>() > 1e-2);

	// In equilibrium, the forces on all copies of a node cancel.
	std::map<std::pair<long, long>, Eigen::Vector2d> sums;
	const mesh::Mesh &mesh = VarFormTestAccess::mesh(form);
	const VarFormDebugData data = VarFormTestAccess::debug_data(form);
	std::set<int> visited;
	for (const basis::ElementBases &element : *data.bases)
		for (const basis::Basis &b : element.bases)
		{
			const auto &node = b.global()[0];
			if (!visited.insert(node.index).second)
				continue;
			const auto key = [&](const int d) { return std::lround(1e6 * (node.node(d) > 1 - 1e-6 ? node.node(d) - 1 : node.node(d))); };
			sums.try_emplace({key(0), key(1)}, Eigen::Vector2d::Zero()).first->second +=
				contact.segment<2>(2 * node.index) + elastic.segment<2>(2 * node.index);
		}
	CHECK(sums.size() < mesh.n_vertices());
	for (const auto &[position, sum] : sums)
		CHECK(sum.lpNorm<Eigen::Infinity>() < 1e-6 * elastic.lpNorm<Eigen::Infinity>());
}

TEST_CASE("a homogenization without constraints on the fluctuation is an error", "[elastic_solve]")
{
	const std::string constraint = GENERATE("none", "zero mean", "Dirichlet");
	CAPTURE(constraint);
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	args["constraints"]["macro_displacement_gradient"] = {{"value", {{0.1, 0}, {0, 0}}}, {"fixed_components", {0, 1, 2, 3}}};
	if (constraint == "zero mean")
		args["constraints"]["zero_mean"] = true;
	else if (constraint == "Dirichlet")
		args["boundary_conditions"]["dirichlet_boundary"] = {dirichlet(2, {0, 0})};
	if (constraint == "none")
		CHECK_THROWS(run_scene(args));
	else
		CHECK_NOTHROW(run_scene(args));
}

TEST_CASE("a resumed homogenization starts from the saved macro strain", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2, [](const Eigen::Vector3d &x) -> Eigen::Vector3d {
												// moves the inner node, so that the fluctuation is not zero
												return (x - Eigen::Vector3d(0.5, 0.5, 0)).norm() < 0.1 ? Eigen::Vector3d(0.6, 0.4, 0) : x;
											})),
							{{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	args["materials"] = {{{"id", 1}, {"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}}};
	args["boundary_conditions"]["periodic"] = {{{"boundary_ids", {1, 3}}}, {{"boundary_ids", {2, 4}}}};
	args["constraints"] = {
		{"zero_mean", true},
		{"macro_displacement_gradient", {{"value", {{0, "0.1*t"}, {0, "-0.3*t"}}}, {"fixed_components", {1, 2, 3}}}}};
	args["time"] = {{"dt", 0.25}, {"time_steps", 4}, {"quasistatic", true}};
	args["output"]["directory"] = directory.path().string();
	args["output"]["checkpoint"]["path"] = "checkpoint-{:d}.h5";

	std::vector<Eigen::MatrixXd> steps;
	const SceneResult complete = run_scene(args, [&](const int, const Eigen::MatrixXd &u) { steps.push_back(u); });
	REQUIRE(steps.size() == 5);
	CHECK(steps[2].norm() > 1e-2);

	const io::CheckpointReader checkpoint((directory.path() / "checkpoint-2.h5").string());
	State state;
	state.init(checkpoint.config(), checkpoint, true);
	state.load_mesh();
	std::vector<Eigen::MatrixXd> resumed;
	Eigen::MatrixXd solution;
	state.variational_formulation->solve(solution, nullptr, [&](const int, const Eigen::MatrixXd &u) { resumed.push_back(u); });
	REQUIRE(resumed.size() == 3);
	for (int i = 0; i < 3; ++i)
		CHECK((resumed[i] - steps[2 + i]).lpNorm<Eigen::Infinity>() < 1e-7);

	// The first step starts from u = fluctuation + G x of the checkpoint, at the time 0.5.
	const Eigen::VectorXd start = NonlinearAccess::start_homogenization(*state.variational_formulation, steps[2]);
	const Eigen::VectorXd gradient = start.tail(4);
	CHECK(gradient(0) != 0);
	CHECK(gradient.tail(3).isApprox(Eigen::Vector3d(0.05, 0, -0.15), 1e-10));
	const auto &nodes = *VarFormTestAccess::debug_data(*state.variational_formulation).mesh_nodes;
	for (int i = 0; i < nodes.n_nodes(); ++i)
	{
		const Eigen::RowVectorXd x = nodes.node_position(i);
		for (int d = 0; d < 2; ++d)
			CHECK(steps[2](2 * i + d) == Catch::Approx(start(2 * i + d) + gradient(2 * d) * x(0) + gradient(2 * d + 1) * x(1)).margin(1e-10));
	}
}

TEST_CASE("contact in a homogenization adapts the barrier to the material", "[elastic_solve]")
{
	const bool periodic_contact = GENERATE(false, true);
	CAPTURE(periodic_contact);
	const TempDirectory directory;
	const SceneResult result = run_scene(slit_cell_scene(directory, periodic_contact));
	CHECK(result.solution.norm() > 1e-2);

	// The solution as periodic fluctuation and macro displacement gradient
	const Eigen::VectorXd solution = result.solution;
	Eigen::VectorXd extended = Eigen::VectorXd::Zero(solution.size() + 4);
	extended.head(solution.size()) = solution;
	extended(solution.size() + 3) = -0.05;
	const auto &nodes = *VarFormTestAccess::debug_data(*result.state->variational_formulation).mesh_nodes;
	for (int i = 0; i < nodes.n_nodes(); ++i)
		extended(2 * i + 1) += 0.05 * nodes.node_position(i)(1);

	// At the equilibrium the barrier balances the elastic forces, so with ten times the elastic forces
	// the balance needs ten times the barrier stiffness.
	solver::SolveData &data = NonlinearAccess::solve_data(*result.state->variational_formulation);
	const auto stiffness = [&]() {
		return periodic_contact ? data.periodic_contact_form->barrier_stiffness() : data.contact_form->barrier_stiffness();
	};
	const double solved_stiffness = stiffness();
	CHECK(solved_stiffness > 100);
	data.elastic_form->set_weight(10);
	data.update_barrier_stiffness(solution, extended);
	CHECK(stiffness() == Catch::Approx(10 * solved_stiffness).epsilon(1e-6));
}

TEST_CASE("the adaptive barrier stiffness of the convergent formulation is continuous up to the area", "[elastic_solve]")
{
	// A vertex above an edge: the convergent formulation weights the contact by an area of about 1.
	const double dhat = 1e-3;
	Eigen::MatrixXd vertices(6, 2);
	vertices << 0, 0, 1, 0, 0.5, -1, 0.5, 0, 1, 1, 0, 1;
	vertices.bottomRows(3).col(1).array() += 0.01;
	Eigen::MatrixXi edges(6, 2);
	edges << 0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3;
	ipc::CollisionMesh mesh(vertices, edges);
	mesh.init_area_jacobians();

	const auto stiffness = [&](const double distance) {
		solver::BarrierContactForm form(
			mesh, dhat, /*avg_mass=*/1, true, true, true, /*use_adaptive_barrier_stiffness=*/true, false, false,
			ipc::BroadPhaseMethod::HASH_GRID, 1e-6, 1000000, 1e-9);
		REQUIRE(form.use_convergent_formulation());
		Eigen::VectorXd x = Eigen::VectorXd::Zero(12);
		for (int i = 3; i < 6; ++i)
			x(2 * i + 1) = distance - 0.01;
		form.init(x);
		form.update_barrier_stiffness(x, Eigen::VectorXd::Zero(12));
		return form.barrier_stiffness();
	};
	const double ratio = stiffness(0.5 * dhat) / stiffness(2 * dhat);
	CAPTURE(ratio);
	CHECK(ratio > 1e-2);
	CHECK(ratio < 1e2);
}

TEST_CASE("the regularization of static problems is not in the solution", "[elastic_solve]")
{
	const int iterations = GENERATE(1, 3);
	CAPTURE(iterations);
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	args["boundary_conditions"] = {{"dirichlet_boundary", {dirichlet(2, {0, 0})}}, {"rhs", {1, 3}}};
	const SceneResult expected = run_scene(args);
	args["solver"]["advanced"] = {{"lagged_regularization_weight", 100}, {"lagged_regularization_iterations", iterations}};
	const SceneResult result = run_scene(args);
	CHECK(expected.solution.norm() > 1e-2);
	CHECK((result.solution - expected.solution).lpNorm<Eigen::Infinity>() < 1e-7);
}

TEST_CASE("the broad phase options select the method of the same name", "[elastic_solve]")
{
	const auto method = [](const std::string &name) { return json(name).get<ipc::BroadPhaseMethod>(); };
	CHECK(method("hash_grid") == ipc::BroadPhaseMethod::HASH_GRID);
	CHECK(method("SH") == ipc::BroadPhaseMethod::SPATIAL_HASH);
	CHECK(method("BF") == ipc::BroadPhaseMethod::BRUTE_FORCE);
	CHECK(method("LBVH") == ipc::BroadPhaseMethod::LBVH);
	CHECK(method("STQ") == ipc::BroadPhaseMethod::SWEEP_AND_TINIEST_QUEUE);
	CHECK(method("SAP") == ipc::BroadPhaseMethod::SWEEP_AND_PRUNE);
	CHECK(method("sweep_and_prune") == ipc::BroadPhaseMethod::SWEEP_AND_PRUNE);

	const TempDirectory directory;
	json args = sliding_block_scene(directory, {{"type", "NeoHookean"}, {"E", 1e5}, {"nu", 0.3}, {"rho", 100}});
	args["solver"]["contact"]["CCD"]["broad_phase"] = "LBVH";
	State state;
	CHECK_NOTHROW(state.init(args, true));
}

TEST_CASE("an unknown collision set type is an error", "[elastic_solve]")
{
	const std::string type = GENERATE("IPC", "OGC", "IMPROVED_MAX_APPROX", "ogc");
	CAPTURE(type);
	const TempDirectory directory;
	json args = sliding_block_scene(directory, {{"type", "NeoHookean"}, {"E", 1e5}, {"nu", 0.3}, {"rho", 100}});
	args["contact"]["collision_set_type"] = type;
	args["time"]["time_steps"] = 1;
	const bool strict = GENERATE(true, false);
	if (type == "ogc")
		CHECK_THROWS(run_scene(args, strict));
	else
		CHECK_NOTHROW(run_scene(args, strict));
}

TEST_CASE("the barrier activation distance follows a changed mesh", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 1)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	args["contact"]["enabled"] = true;
	State state;
	state.init(args, true);

	for (const int n : {10, 2})
	{
		CAPTURE(n);
		const GridMesh grid = grid_mesh(Cell::Triangle, n);
		Eigen::MatrixXd vertices(grid.vertices.size(), 2);
		for (int i = 0; i < vertices.rows(); ++i)
			vertices.row(i) = 1e-3 * grid.vertices[i].head<2>();
		Eigen::MatrixXi cells(grid.cells.size(), 3);
		for (int i = 0; i < cells.rows(); ++i)
			cells.row(i) = Eigen::RowVector3i::Map(grid.cells[i].data());
		state.set_mesh(vertices, cells);
		VarFormTestAccess::prepare(*state.variational_formulation);
		// Longer than the shortest edge, the default distance becomes dhat_percentage times that edge.
		CHECK(NonlinearAccess::form_args(*state.variational_formulation)["contact"]["dhat"].get<double>() == Catch::Approx(0.8 * 1e-3 / n));
	}
}

TEST_CASE("a given barrier activation distance is kept, also from a common file", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 10)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	const json contact = {{"enabled", true}, {"dhat", 0.3}}; // longer than the edges
	const std::string source = GENERATE("input", "common", "patch");
	CAPTURE(source);
	const std::string common = (directory.path() / "common.json").string();
	if (source == "input")
		args["contact"] = contact;
	else if (source == "common")
	{
		std::ofstream(common) << json{{"contact", contact}};
		args["common"] = common;
	}
	else
	{
		std::ofstream(common) << json{{"contact", {{"enabled", true}}}};
		args["common"] = common;
		args["patch"] = {{{"op", "add"}, {"path", "/contact/dhat"}, {"value", 0.3}}};
	}
	State state;
	state.init(args, true);
	state.load_mesh();
	VarFormTestAccess::prepare(*state.variational_formulation);
	CHECK(NonlinearAccess::form_args(*state.variational_formulation)["contact"]["dhat"].get<double>() == 0.3);
}

TEST_CASE("changed settings are used when the mesh is loaded again", "[elastic_solve]")
{
	const auto [name, change] = GENERATE(table<std::string, std::function<void(json &)>>({
		{"Young's modulus", [](json &args) { args["materials"][0]["E"] = 50; }},
		{"density", [](json &args) { args["materials"][0]["rho"] = 3; }},
		{"material", [](json &args) { args["materials"][0] = {{"id", 1}, {"type", "SaintVenant"}, {"E", 100}, {"nu", 0.1}, {"rho", 1}}; }},
		{"body force", [](json &args) { args["boundary_conditions"]["rhs"] = {0.5, 0}; }},
		{"load", [](json &args) { args["boundary_conditions"]["neumann_boundary"][0]["value"] = {-2, 1}; }},
		{"pressure", [](json &args) { args["boundary_conditions"]["pressure_boundary"][0]["value"] = -3; }},
		{"prescribed value", [](json &args) { args["boundary_conditions"]["dirichlet_boundary"][0]["value"] = {0.1, 0.2}; }},
		{"fixed side", [](json &args) { args["boundary_conditions"]["dirichlet_boundary"][0]["id"] = 1; }},
		{"initial velocity", [](json &args) { args["initial_conditions"]["velocity"][0]["value"] = {2, 1}; }},
		{"time step", [](json &args) { args["time"]["dt"] = 0.05; }},
		{"number of time steps", [](json &args) { args["time"]["time_steps"] = 3; }},
		{"time integrator", [](json &args) { args["time"]["integrator"] = "BDF2"; }},
	}));
	CAPTURE(name);

	const TempDirectory directory;
	json args = small_scene(
		directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)),
		json::array({{{"id", 1}, {"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}, {"rho", 1}}}));
	args["boundary_conditions"] = {
		{"dirichlet_boundary", {dirichlet(2, {0, 0})}},
		{"neumann_boundary", {{{"id", 3}, {"value", {1, 0}}}}},
		{"pressure_boundary", {{{"id", 4}, {"value", 1}}}},
		{"rhs", {0, 1}}};
	args["initial_conditions"]["velocity"] = {{{"id", 1}, {"value", {0.1, 0}}}};
	args["time"] = {{"dt", 0.1}, {"time_steps", 2}, {"integrator", "ImplicitEuler"}};

	State state;
	state.init(args, true);
	state.load_mesh();
	Eigen::MatrixXd before, after;
	state.solve(before);
	change(state.args);
	state.load_mesh();
	state.solve(after);

	change(args);
	const Eigen::MatrixXd expected = run_scene(args).solution;
	CHECK((before - expected).norm() > 1e-3 * expected.norm());
	CHECK((after - expected).norm() <= 1e-10 * expected.norm());
}

TEST_CASE("changed contact settings are used when the mesh is loaded again", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = sliding_block_scene(directory, {{"type", "NeoHookean"}, {"E", 1e5}, {"nu", 0.3}, {"rho", 100}});
	args["contact"]["friction_coefficient"] = 0;
	args["solver"]["contact"]["barrier_stiffness"] = 1e5;
	args["solver"]["contact"]["friction_iterations"] = 5;
	State state;
	state.init(args, true);
	state.load_mesh();
	Eigen::MatrixXd before, after;
	state.solve(before);
	CHECK(NonlinearAccess::solve_data(*state.variational_formulation).friction_form == nullptr);

	// The number of lagging iterations has no effect without friction, but it is kept for the next problem.
	CHECK(state.args["solver"]["contact"]["friction_iterations"] == 5);
	args["contact"]["friction_coefficient"] = state.args["contact"]["friction_coefficient"] = 0.5;
	state.load_mesh();
	state.solve(after);
	CHECK(NonlinearAccess::solve_data(*state.variational_formulation).friction_form != nullptr);
	const Eigen::MatrixXd expected = run_scene(args).solution;
	CHECK((before - expected).norm() > 1e-3 * expected.norm());
	CHECK((after - expected).norm() <= 1e-8 * expected.norm());
}

TEST_CASE("a new mesh removes the forms of the previous solve", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 1)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	args["boundary_conditions"]["dirichlet_boundary"] = {dirichlet(2, {0, 0})};
	args["boundary_conditions"]["rhs"] = {0, 1};
	const SceneResult result = run_scene(args);
	auto &form = dynamic_cast<varform::NonlinearElasticVarForm &>(*result.state->variational_formulation);
	REQUIRE(NonlinearAccess::solve_data(form).nl_problem != nullptr);
	REQUIRE(!form.embedding_forms().empty());

	form.set_mesh(VarFormTestAccess::mesh(form).copy());
	CHECK(NonlinearAccess::solve_data(form).nl_problem == nullptr);
	CHECK(NonlinearAccess::solve_data(form).elastic_form == nullptr);
	CHECK(form.embedding_forms().empty());
	Eigen::MatrixXd solution;
	form.solve(solution);
	CHECK((solution - result.solution).norm() <= 1e-10 * result.solution.norm());
}

// ---------------------------------------------------------------- damping, soft constraints, energies

TEST_CASE("Rayleigh damping forces are the damping stiffness times the stiffness and the velocity", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 1)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	const SceneResult scene = run_scene(args);
	const std::shared_ptr<solver::Form> elastic = NonlinearAccess::solve_data(*scene.state->variational_formulation).elastic_form;
	const Eigen::VectorXd zero = Eigen::VectorXd::Zero(8), velocity = Eigen::VectorXd::LinSpaced(8, -0.4, 0.7);
	StiffnessMatrix stiffness;
	elastic->second_derivative(zero, stiffness);

	for (const std::string type : {"ImplicitEuler", "BDF2"})
		for (const double dt : {0.1, 0.01})
		{
			CAPTURE(type, dt);
			const auto integrator = time_integrator::ImplicitTimeIntegrator::construct_time_integrator(type);
			integrator->init(zero, zero, zero, dt);
			if (type == "BDF2")
				integrator->update_quantities(zero);
			elastic->set_weight(integrator->acceleration_scaling());

			const auto damping = solver::RayleighDampingForm::create(
				{{"form", "elasticity"}, {"stiffness", 0.2}, {"lagging_iterations", 1}}, {{"elasticity", elastic}}, *integrator);
			damping->init_lagging(zero);
			Eigen::VectorXd gradient;
			damping->first_derivative(velocity / integrator->dv_dx(), gradient);
			CHECK((gradient / integrator->acceleration_scaling()).isApprox(0.2 * (stiffness * velocity), 1e-10));

			// 0.75 ratio dt^3, as documented
			const auto ratio_damping = solver::RayleighDampingForm::create(
				{{"form", "elasticity"}, {"stiffness_ratio", 0.2}, {"lagging_iterations", 1}}, {{"elasticity", elastic}}, *integrator);
			ratio_damping->init_lagging(zero);
			ratio_damping->first_derivative(velocity / integrator->dv_dx(), gradient);
			CHECK(gradient.isApprox(0.75 * 0.2 * std::pow(dt, 3) * (stiffness * velocity), 1e-10));
		}
}

TEST_CASE("contact and friction can be damped", "[elastic_solve]")
{
	const std::string form = GENERATE("contact", "friction");
	CAPTURE(form);
	const TempDirectory directory;
	json args = sliding_block_scene(directory, {{"type", "NeoHookean"}, {"E", 1e5}, {"nu", 0.3}, {"rho", 100}});
	args["solver"]["contact"]["barrier_stiffness"] = 1e5;
	args["solver"]["rayleigh_damping"] = {{{"form", form}, {"stiffness", 0.01}}};
	const SceneResult result = run_scene(args);

	const solver::SolveData &data = NonlinearAccess::solve_data(*result.state->variational_formulation);
	const std::shared_ptr<solver::Form> damped = form == "contact" ? std::shared_ptr<solver::Form>(data.contact_form) : data.friction_form;
	const Eigen::VectorXd x = result.solution;
	StiffnessMatrix hessian, damping_hessian;
	damped->init(x);
	damped->init_lagging(x);
	damped->second_derivative(x, hessian);
	REQUIRE(hessian.norm() > 0);
	const auto damping = solver::RayleighDampingForm::create(
		{{"form", form}, {"stiffness", 0.01}, {"lagging_iterations", 1}}, {{form, damped}}, *data.time_integrator);
	damping->init_lagging(x);
	damping->second_derivative(x, damping_hessian);
	// The damped stiffness includes the stiffness of the barrier; both Hessians have the scale of the time integrator.
	CHECK(damping_hessian.isApprox(0.01 * data.time_integrator->dv_dx() * hessian, 1e-10));
}

TEST_CASE("a soft constraint is the energy w/2 |Ax-b|^2 at every time step size", "[elastic_solve]")
{
	// A free body with a load: the elastic forces sum to zero, so the sum over the nodes of w (u - b) is the load.
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 1)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}, {"rho", 2}});
	const std::string constraint = (directory.path() / "soft.hdf5").string();
	{
		h5pp::File file(constraint, h5pp::FileAccess::REPLACE);
		const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(4, 4);
		const Eigen::MatrixXd b = Eigen::MatrixXd::Constant(4, 2, 0.1);
		file.writeDataset(A, "A");
		file.writeDataset(b, "b");
	}
	const double w = 50;
	args["constraints"]["soft"] = {{{"weight", w}, {"data", constraint}}};
	args["boundary_conditions"]["rhs"] = {0, -3};

	for (const double dt : {0., 0.1, 0.01})
	{
		CAPTURE(dt);
		if (dt > 0)
			args["time"] = {{"dt", dt}, {"time_steps", 1}, {"integrator", "ImplicitEuler"}, {"quasistatic", true}};
		const SceneResult result = run_scene(args);
		const double load = 2 * 3;
		CHECK(result.nodal(2).col(0).sum() == Catch::Approx(4 * 0.1));
		CHECK(result.nodal(2).col(1).sum() == Catch::Approx(4 * 0.1 + load / w));
	}
}

TEST_CASE("the energies in energy.csv sum to the total", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = adhesive_blocks_scene(directory, 1e-6);
	args["materials"]["phi"] = 1;
	args["materials"]["psi"] = 1;
	args["contact"]["friction_coefficient"] = 0.1;
	args["contact"]["adhesion"]["tangential_adhesion_coefficient"] = 0.1;
	args["boundary_conditions"]["rhs"] = {1, 3};
	args["solver"]["rayleigh_damping"] = {{{"form", "elasticity"}, {"stiffness", 0.1}}};
	{
		h5pp::File file((directory.path() / "soft.hdf5").string(), h5pp::FileAccess::REPLACE);
		const Eigen::MatrixXd A = Eigen::MatrixXd::Identity(18, 18);
		const Eigen::MatrixXd b = Eigen::MatrixXd::Constant(18, 2, 0.1);
		file.writeDataset(A, "A");
		file.writeDataset(b, "b");
	}
	args["constraints"]["soft"] = {{{"weight", 5}, {"data", (directory.path() / "soft.hdf5").string()}}};
	args["time"] = {{"dt", 0.1}, {"time_steps", 2}, {"integrator", "BDF2"}};
	args["output"]["directory"] = directory.path().string();
	args["output"]["stats"] = true;
	run_scene(args);

	std::ifstream file(directory.path() / "energy.csv");
	std::string line;
	std::getline(file, line);
	int rows = 0;
	while (std::getline(file, line))
	{
		CAPTURE(line);
		std::vector<double> values;
		std::stringstream stream(line);
		for (std::string value; std::getline(stream, value, ',');)
			values.push_back(std::stod(value));
		double sum = 0, magnitude = 0;
		for (size_t i = 1; i + 1 < values.size(); ++i)
		{
			sum += values[i];
			magnitude += std::abs(values[i]);
		}
		CHECK(std::abs(sum - values.back()) < 1e-4 * magnitude);
		++rows;
	}
	CHECK(rows == 3);
}

// ---------------------------------------------------------------- problems and augmented Lagrangian

TEST_CASE("a nonlinear problem with all nodes prescribed", "[elastic_solve]")
{
	const std::string type = GENERATE("NeoHookean", "ThermoElasticity");
	CAPTURE(type);
	const TempDirectory directory;
	json args = small_scene(
		directory.write("mesh.msh", grid_mesh(Cell::Triangle, 1)),
		type == "NeoHookean" ? json({{"type", type}, {"E", 100}, {"nu", 0.3}}) : thermo_material());
	args["boundary_conditions"]["dirichlet_boundary"] = json::array();
	for (int side = 1; side <= 4; ++side)
	{
		args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", side}, {"value", {"0.1*x", "0.2*y"}}, {"fe_space", 0}});
		if (type == "ThermoElasticity")
			args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", side}, {"value", 300}, {"fe_space", 1}});
	}
	const SceneResult result = run_scene(args);
	const std::vector<double> values = sorted(result.solution.topRows(8));
	const std::vector<double> expected = {0, 0, 0, 0, 0.1, 0.1, 0.2, 0.2};
	for (int i = 0; i < 8; ++i)
		CHECK(values[i] == Catch::Approx(expected[i]).margin(1e-12));
}

TEST_CASE("prescribed values that cannot be applied end the solve", "[elastic_solve]")
{
	SECTION("Dirichlet displacement that turns the element inside out")
	{
		const TempDirectory directory;
		json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
		args["boundary_conditions"]["dirichlet_boundary"] = {dirichlet(2, {0, 0}), dirichlet(4, {0, -1.5})};
		args["solver"]["augmented_lagrangian"] = {{"initial_weight", 1e4}, {"max_weight", 1e4}};
		CHECK_THROWS_WITH(run_scene(args), Catch::Matchers::ContainsSubstring("cannot be applied"));
	}
	SECTION("macro strain that turns the cell inside out")
	{
		const TempDirectory directory;
		json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
		args["boundary_conditions"]["periodic"] = {{{"boundary_ids", {1, 3}}}, {{"boundary_ids", {2, 4}}}};
		args["constraints"] = {
			{"zero_mean", true},
			{"macro_displacement_gradient", {{"value", {{0, 0}, {0, -1.5}}}, {"fixed_components", {0, 1, 2, 3}}}}};
		args["solver"]["augmented_lagrangian"] = {{"initial_weight", 100}, {"max_weight", 100}};
		CHECK_THROWS_WITH(run_scene(args), Catch::Matchers::ContainsSubstring("cannot be applied"));
	}
}

namespace
{
	/// Energy scale/2 |x - target|^2 that accepts only steps shorter than max_step.
	class SpringForm : public solver::Form
	{
	public:
		SpringForm(const Eigen::VectorXd &target, const double scale, const double max_step = 1e100)
			: target_(target), scale_(scale), max_step_(max_step) {}
		std::string name() const override { return "spring"; }
		bool is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override
		{
			return (x1 - x0).norm() < max_step_;
		}

	protected:
		double value_unweighted(const Eigen::VectorXd &x) const override { return scale_ * (x - target_).squaredNorm() / 2; }
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradient) const override { gradient = scale_ * (x - target_); }
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const override
		{
			hessian.resize(x.size(), x.size());
			hessian.setIdentity();
			hessian *= scale_;
		}

	private:
		const Eigen::VectorXd target_;
		const double scale_, max_step_;
	};

	std::shared_ptr<solver::MatrixLagrangianForm> sum_constraint(const int n, const double value)
	{
		StiffnessMatrix A(1, n);
		for (int i = 0; i < n; ++i)
			A.insert(0, i) = 1;
		return std::make_shared<solver::MatrixLagrangianForm>(A, Eigen::MatrixXd::Constant(1, 1, value));
	}

	solver::NLProblem small_problem(const std::shared_ptr<solver::Form> &form, const std::shared_ptr<solver::AugmentedLagrangianForm> &constraint, const int n)
	{
		StiffnessMatrix mass(n, n);
		mass.setIdentity();
		return solver::NLProblem(
			n, 0, {form}, {constraint},
			polysolve::linear::Solver::create(json({{"solver", "Eigen::SparseLU"}}), logger()), 1, 1, mass, 2);
	}
} // namespace

TEST_CASE("the reduced Hessian does not depend on the units", "[elastic_solve]")
{
	const int n = 4;
	const double scale = 1e-14;
	const Eigen::VectorXd x = Eigen::VectorXd::Zero(n);
	StiffnessMatrix unit, small;
	small_problem(std::make_shared<SpringForm>(x, 1), sum_constraint(n, 0), n).hessian(x, unit);
	small_problem(std::make_shared<SpringForm>(x, scale), sum_constraint(n, 0), n).hessian(x, small);
	REQUIRE(unit.rows() == n - 1);
	CHECK(Eigen::MatrixXd(small / scale).isApprox(Eigen::MatrixXd(unit), 1e-10));
}

TEST_CASE("the augmented Lagrangian converges for every weight factor", "[elastic_solve]")
{
	// The constraint is accepted once the solution is close to it.
	const double scaling = GENERATE(2., 10.);
	CAPTURE(scaling);
	const int n = 2;
	const auto constraint = sum_constraint(n, 1);
	solver::NLProblem problem = small_problem(std::make_shared<SpringForm>(Eigen::VectorXd::Zero(n), 1, 1e-6), constraint, n);

	solver::ALSolver solver({constraint}, /*initial_al_weight=*/1, scaling, /*max_al_weight=*/1e4, /*eta_tol=*/0.99, [](const Eigen::VectorXd &) {});
	// The minimum for the weight k and the multiplier l is x = (1, 1) (k - l) / (1 + 2 k): with the
	// exact update l + k c every iteration reduces the distance to the multiplier -1/2 by 1 / (1 + 2 k).
	std::vector<double> errors;
	Eigen::MatrixXd x = Eigen::MatrixXd::Zero(n, 1);
	solver.post_subsolve = [&](const double) { errors.push_back(std::abs(x.sum() - 1)); };
	const json linear = {{"solver", "Eigen::SparseLU"}};
	solver.solve_al(problem, x, json::object({{"solver", "Newton"}}), linear, 1);

	REQUIRE(errors.size() > 1);
	CAPTURE(errors);
	double weight = 1, expected = 1;
	for (const double error : errors)
	{
		// c_{i+1} (1 + 2 k_{i+1}) = c_i (1 + 2 k_i) - 2 k_i c_i = c_i
		expected /= 1 + 2 * weight;
		CHECK(error == Catch::Approx(expected).margin(1e-10));
		weight = 1 - error < 0.99 ? std::min(weight * scaling, 1e4) : weight;
	}
}

namespace
{
	/// Adds nothing to the energy. Records the largest difference between the energy of a contact form and
	/// the one of its collisions computed again, over all positions at which the energy is evaluated outside
	/// of the nonlinear solver. The solver itself also tests with old collisions whether the energy is finite.
	class ContactEnergyCheck : public solver::Form
	{
	public:
		ContactEnergyCheck(const solver::BarrierContactForm &contact, const std::shared_ptr<solver::BarrierContactForm> &reference)
			: contact_(contact), reference_(reference) {}
		std::string name() const override { return "contact-check"; }
		void init(const Eigen::VectorXd &) override { is_solving_ = true; }
		void finish() override { is_solving_ = false; }

		mutable double max_energy = 0, max_difference = 0;

	protected:
		double value_unweighted(const Eigen::VectorXd &x) const override
		{
			if (is_solving_)
				return 0;
			reference_->solution_changed(x);
			max_energy = std::max(max_energy, reference_->value(x));
			max_difference = std::max(max_difference, std::abs(contact_.value(x) - reference_->value(x)));
			return 0;
		}
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradient) const override { gradient.setZero(x.size()); }
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const override { hessian.resize(x.size(), x.size()); }

	private:
		const solver::BarrierContactForm &contact_;
		const std::shared_ptr<solver::BarrierContactForm> reference_;
		bool is_solving_ = false;
	};
} // namespace

TEST_CASE("the augmented Lagrangian evaluates the contact of the prescribed positions", "[elastic_solve]")
{
	// Two unit squares. The upper one starts 0.025 above the lower one and is moved to a distance of 0.005,
	// where the contact with the activation distance 0.01 is active.
	Eigen::MatrixXd V(8, 2);
	V << 0, 0, 1, 0, 1, 1, 0, 1,
		0, 1.005, 1, 1.005, 1, 2.005, 0, 2.005;
	Eigen::MatrixXi E(8, 2);
	E << 0, 1, 1, 2, 2, 3, 3, 0,
		4, 5, 5, 6, 6, 7, 7, 4;
	const ipc::CollisionMesh mesh(V, E, Eigen::MatrixXi(0, 3));
	const auto contact_form = [&mesh] {
		auto form = std::make_shared<solver::BarrierContactForm>(
			mesh, /*dhat=*/0.01, /*avg_mass=*/1, false, false, false, /*use_adaptive_barrier_stiffness=*/false, false, false,
			ipc::BroadPhaseMethod::HASH_GRID, 1e-6, 1000000, 1e-9);
		form->set_barrier_stiffness(1);
		return form;
	};
	const int n = V.size();
	Eigen::MatrixXd x = Eigen::MatrixXd::Zero(n, 1);
	StiffnessMatrix A(8, n);
	for (int i = 0; i < 8; ++i)
	{
		A.insert(i, 8 + i) = 1;
		x(8 + i) = i % 2 == 1 ? 0.02 : 0;
	}
	const auto constraint = std::make_shared<solver::MatrixLagrangianForm>(A, Eigen::MatrixXd::Zero(8, 1));

	const auto contact = contact_form();
	const auto check = std::make_shared<ContactEnergyCheck>(*contact, contact_form());
	StiffnessMatrix mass(n, n);
	mass.setIdentity();
	const json linear = {{"solver", "Eigen::SparseLU"}}, nonlinear = json::object({{"solver", "Newton"}});
	const auto solve = [&](const double max_step, const bool with_al) {
		solver::NLProblem problem(
			n, 0, {contact, std::make_shared<SpringForm>(Eigen::VectorXd::Zero(n), 10, max_step), check}, {constraint},
			polysolve::linear::Solver::create(linear, logger()), 1, 1, mass, 2);
		solver::ALSolver solver({constraint}, /*initial_al_weight=*/100, 2, /*max_al_weight=*/1e4, /*eta_tol=*/0.99, [](const Eigen::VectorXd &) {});
		if (with_al)
			solver.solve_al(problem, x, nonlinear, linear, 1);
		else
			solver.solve_reduced(problem, x, nonlinear, linear, 1);
	};

	SECTION("check before the reduced solve")
	{
		solve(1e100, false);
	}
	SECTION("checks of the iterations with a penalty")
	{
		// The spring accepts only short steps to the constraints, so that several penalty solves are needed.
		solve(1e-3, true);
		CHECK((A * x).norm() < 1e-3);
	}
	REQUIRE(check->max_energy > 0);
	CHECK(check->max_difference <= 1e-12 * check->max_energy);
}

TEST_CASE("a line search keeps the Jacobian positive", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 1)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	args["solver"]["advanced"] = {{"check_inversion", "Conservative"}};
	args["boundary_conditions"]["dirichlet_boundary"] = {dirichlet(2, {0, "-2*y"})};
	const SceneResult scene = run_scene(args);
	const auto &form = *NonlinearAccess::solve_data(*scene.state->variational_formulation).elastic_form;
	const auto &nodes = *VarFormTestAccess::debug_data(*scene.state->variational_formulation).mesh_nodes;

	// u = -y s in the second component: the Jacobian of a step s is 1 - s.
	Eigen::VectorXd x1 = Eigen::VectorXd::Zero(8);
	for (int i = 0; i < 4; ++i)
		x1(2 * i + 1) = -nodes.node_position(i)(1);
	const double step = form.max_step_size(Eigen::VectorXd::Zero(8), x1);
	CHECK(step <= 1);
	CHECK(step > 0.5);
	CHECK(form.is_step_collision_free(Eigen::VectorXd::Zero(8), 0.9 * x1));
	CHECK_FALSE(form.is_step_collision_free(Eigen::VectorXd::Zero(8), 1.01 * x1));
}

TEST_CASE("the refined quadrature does not become coarser in the next solve", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 1)), {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	args["space"]["discr_order"] = 2;
	args["solver"]["advanced"] = {{"check_inversion", "Conservative"}};
	args["boundary_conditions"]["dirichlet_boundary"] = {dirichlet(2, {0, 0})};
	const SceneResult scene = run_scene(args);
	auto &form = *NonlinearAccess::solve_data(*scene.state->variational_formulation).elastic_form;
	const VarFormDebugData data = VarFormTestAccess::debug_data(*scene.state->variational_formulation);
	const auto n_points = [&]() {
		std::vector<int> result;
		for (const basis::ElementBases &element : *data.bases)
		{
			quadrature::Quadrature quadrature;
			element.compute_quadrature(quadrature);
			result.push_back(quadrature.size());
		}
		return result;
	};

	const int ndof = 2 * data.n_bases;
	const Eigen::VectorXd rest = Eigen::VectorXd::Zero(ndof);
	Eigen::VectorXd inverted(ndof); // an element is inverted between its nodes
	for (int i = 0; i < ndof; ++i)
		inverted(i) = std::sin(7. * (i + 1) * (i + 3));

	const json info = json::object();
	const std::vector<int> initial = n_points();
	std::vector<int> previous = initial;
	for (int solve = 0; solve < 2; ++solve)
	{
		form.init(rest);
		// Every step ends closer to the inversion and refines the quadrature more.
		Eigen::VectorXd x = rest;
		for (int i = 0; i < 6; ++i)
		{
			CAPTURE(solve, i);
			const double step = form.max_step_size(x, inverted);
			x += step * (inverted - x);
			form.post_step(polysolve::nonlinear::PostStepData(1, info, x, rest));

			const std::vector<int> current = n_points();
			for (int e = 0; e < int(current.size()); ++e)
				CHECK(current[e] >= previous[e]);
			previous = current;
		}
		form.finish();

		// more than the four parts of one level
		REQUIRE(*std::max_element(previous.begin(), previous.end()) > 4 * initial[0]);
	}
}

TEST_CASE("the Hessian of a linear material follows its time-dependent coefficients", "[elastic_solve]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 1)), {{"type", "LinearElasticity"}, {"E", "100*(1+t)"}, {"nu", 0.3}});
	args["boundary_conditions"]["pressure_boundary"] = {{{"id", 4}, {"value", 0}}};
	args["time"] = {{"dt", 0.1}, {"time_steps", 2}, {"integrator", "ImplicitEuler"}};
	const SceneResult scene = run_scene(args);
	auto &form = *NonlinearAccess::solve_data(*scene.state->variational_formulation).elastic_form;

	const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(8, -0.1, 0.3);
	for (const double t : {0., 2.})
	{
		CAPTURE(t);
		form.update_quantities(t, x);
		Eigen::VectorXd gradient;
		StiffnessMatrix hessian;
		form.first_derivative(x, gradient);
		form.second_derivative(x, hessian);
		CHECK((hessian * x).isApprox(gradient, 1e-10));
	}
}
