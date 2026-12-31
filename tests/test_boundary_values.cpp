// Tests for values, units, boundary conditions and preset problems.
#include "SmallScene.hpp"
#include "VarFormTestAccess.hpp"

#include <polyfem/assembler/RhsAssembler.hpp>
#include <polyfem/solver/forms/BodyForm.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/varforms/ElasticVarForm.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <chrono>

using namespace polyfem;
using namespace polyfem::test;

namespace
{
	const json LAPLACIAN = {{"type", "Laplacian"}};
	const json STOKES = {{"type", "Stokes"}, {"viscosity", 1}, {"velocity_space_id", 0}, {"pressure_space_id", 1}};
	const json NAVIER_STOKES = {{"type", "NavierStokes"}, {"viscosity", 1}, {"velocity_space_id", 0}, {"pressure_space_id", 1}};
	const json BILAPLACIAN = {{"type", "Bilaplacian"}, {"solution_space_id", 0}, {"auxiliary_space_id", 1}};
	const json NEO_HOOKEAN = {{"type", "NeoHookean"}, {"E", 1000}, {"nu", 0.3}, {"rho", 1}};
	const json LINEAR_ELASTICITY = {{"type", "LinearElasticity"}, {"E", 100}, {"nu", 0.3}, {"rho", 2}};
	const json INCOMPRESSIBLE = {{"type", "IncompressibleLinearElasticity"}, {"E", 100}, {"nu", 0.45}, {"rho", 2}, {"displacement_space_id", 0}, {"pressure_space_id", 1}};

	/// Orders for the velocity and the pressure.
	const json TAYLOR_HOOD = json::array({json{{"fe_space", 0}, {"order", 2}}, json{{"fe_space", 1}, {"order", 1}}});

	/// Quadratic elements in the body 2 (x > 0.5) and linear elements in the body 1:
	/// the quadratic nodes on the interface are constrained by the linear ones.
	const json MIXED_ORDER = json::array({json{{"id", 1}, {"order", 1}}, json{{"id", 2}, {"order", 2}}});
	int left_and_right(const Eigen::Vector3d &center) { return center.x() < 0.5 ? 1 : 2; }

	double relative_difference(const Eigen::MatrixXd &a, const Eigen::MatrixXd &b)
	{
		REQUIRE(a.rows() == b.rows());
		REQUIRE(a.cols() == b.cols());
		return (a - b).norm() / b.norm();
	}

	/// Elastic scene without a solve: the assemblers and spaces after prepare().
	struct ElasticFixture
	{
		State state;
		std::shared_ptr<varform::ElasticVarForm> form;

		explicit ElasticFixture(const json &args)
		{
			state.init(args, true);
			state.set_max_threads(1);
			state.load_mesh();
			form = std::dynamic_pointer_cast<varform::ElasticVarForm>(state.variational_formulation);
			REQUIRE(form);
			VarFormTestAccess::prepare(*form);
		}
		ElasticFormDebugData data() { return VarFormTestAccess::elastic_form_data(*form); }
	};
} // namespace

TEST_CASE("the unit of a pressure is applied", "[boundary_values][units]")
{
	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), NEO_HOOKEAN);
	args["boundary_conditions"]["dirichlet_boundary"] = {{{"id", 1}, {"value", {0, 0}}}};
	const auto solve = [&](const json &pressure) {
		args["boundary_conditions"]["pressure_boundary"] = json::array();
		for (const int id : {2, 3, 4})
			args["boundary_conditions"]["pressure_boundary"].push_back({{"id", id}, {"value", pressure}});
		return run_scene(args).solution;
	};
	const Eigen::MatrixXd expected = solve(100);
	CHECK(expected.norm() > 1e-2);
	CHECK(relative_difference(solve({{"value", 0.1}, {"unit", "kPa"}}), expected) < 1e-8);
}

TEST_CASE("scalar boundary values in a list", "[boundary_values]")
{
	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 3)), LAPLACIAN);
	const auto solve = [&](const json &value) {
		args["boundary_conditions"]["dirichlet_boundary"] = json::array({json{{"id", 1}, {"value", 0}}, json{{"id", 3}, {"value", value}}});
		return run_scene(args).solution;
	};
	const Eigen::MatrixXd expected = solve(5);
	CHECK(expected.maxCoeff() == Catch::Approx(5));
	CHECK(relative_difference(solve(json::array({5})), expected) < 1e-12);
	CHECK(relative_difference(solve(json::array({"5*x"})), expected) < 1e-12);

	// Values without an element or a time to select them.
	std::ofstream(dir.path() / "values.txt") << "1\n2\n3\n";
	CHECK_THROWS(solve((dir.path() / "values.txt").string()));
}

TEST_CASE("a condition on all sides with a point selection", "[boundary_values]")
{
	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 4)), LAPLACIAN);
	args["boundary_conditions"] = {{"rhs", 1}, {"dirichlet_boundary", {{{"id", "all"}, {"value", 0}}}}};
	const Eigen::MatrixXd expected = run_scene(args).solution;
	CHECK(expected.norm() > 1e-2);

	args["geometry"]["point_selection"] = json::array({json{{"id", 9}, {"box", {{-0.1, -0.1}, {0.1, 0.1}}}, {"relative", false}}});
	CHECK(relative_difference(run_scene(args).solution, expected) < 1e-10);
}

TEST_CASE("conditions on the boundary id 0 and on all sides", "[boundary_values]")
{
	TempDirectory dir;
	const std::string mesh = dir.write("square.msh", grid_mesh(Cell::Triangle, 3));

	// The left side has the id 0. u = x: zero on the left, unit flux on the right.
	json args = small_scene(mesh, LAPLACIAN);
	args["geometry"]["surface_selection"] = json::array({json{{"id", 0}, {"axis", "-x"}, {"position", 1e-3}, {"relative", true}},
														 json{{"id", 3}, {"axis", "x"}, {"position", 0.999}, {"relative", true}}});
	args["boundary_conditions"] = {{"dirichlet_boundary", {{{"id", 0}, {"value", 0}}}}, {"neumann_boundary", {{{"id", 3}, {"value", 1}}}}};
	args["output"]["reference"] = {{"solution", "x"}, {"gradient", {"1", "0"}}};
	const auto result = run_scene(args);
	CHECK(result.state->variational_formulation->compute_errors(result.solution).l2_err < 1e-12);

	// "all" is the same as the list of all sides.
	args = small_scene(mesh, LAPLACIAN);
	args["boundary_conditions"]["dirichlet_boundary"] = {{{"id", 1}, {"value", 0}}};
	args["boundary_conditions"]["neumann_boundary"] = json::array();
	for (const int id : {1, 2, 3, 4})
		args["boundary_conditions"]["neumann_boundary"].push_back({{"id", id}, {"value", 1}});
	const Eigen::MatrixXd expected = run_scene(args).solution;
	CHECK(expected.norm() > 0.1);
	args["boundary_conditions"]["neumann_boundary"] = {{{"id", "all"}, {"value", 1}}};
	CHECK(relative_difference(run_scene(args).solution, expected) < 1e-12);
}

TEST_CASE("the entries of a separate file with conditions are validated", "[boundary_values]")
{
	TempDirectory dir;
	const std::filesystem::path conditions = dir.path() / "conditions.json";
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), LAPLACIAN);
	args["boundary_conditions"]["dirichlet_boundary"] = json::array({conditions.string()});
	const auto init = [&](const json &entry) {
		std::ofstream(conditions) << json::array({entry});
		State state;
		state.init(args, /*strict_validation=*/true);
	};
	CHECK_NOTHROW(init({{"id", 1}, {"value", "x"}}));
	CHECK_NOTHROW(init({{"id", "all"}, {"value", json::array({1})}, {"time_reference", json::array()}}));
	CHECK_THROWS(init({{"id", 1}, {"value", 1}, {"time_refrence", {0, 1}}}));
	CHECK_THROWS(init({{"id", 1}}));
	CHECK_THROWS(init({{"id", 1.5}, {"value", 1}}));
}

TEST_CASE("vectors with too few components are rejected", "[boundary_values]")
{
	TempDirectory dir;
	json args = small_scene(dir.write("cube.msh", grid_mesh(Cell::Tet, 1)), {{"type", "LinearElasticity"}, {"E", 1}, {"nu", 0.3}, {"rho", 1}});
	args["boundary_conditions"] = {{"rhs", {0, 1, 0}}, {"dirichlet_boundary", {{{"id", 1}, {"value", {0, 0, 0}}}}}, {"neumann_boundary", {{{"id", 3}, {"value", {0, 1, 0}}}}}};
	CHECK_NOTHROW(run_scene(args));

	SECTION("rhs")
	{
		args["boundary_conditions"]["rhs"] = {0, 1};
	}
	SECTION("Dirichlet value")
	{
		args["boundary_conditions"]["dirichlet_boundary"][0]["value"] = {0, 0};
	}
	SECTION("Neumann value")
	{
		args["boundary_conditions"]["neumann_boundary"][0]["value"] = {0, 1};
	}
	SECTION("initial solution")
	{
		args["time"] = {{"tend", 0.1}, {"dt", 0.1}};
		args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", {0, 0}}}};
	}
	CHECK_THROWS(run_scene(args));
}

TEST_CASE("a load next to fixed components acts only on the free ones", "[boundary_values]")
{
	// Homogeneous strain: the left side is fixed only in x, the bottom only in y, and the other sides are loaded.
	const Cell cell = GENERATE(Cell::Triangle, Cell::Quad);
	CAPTURE(int(cell));
	const double lambda = 3, mu = 2, exx = 0.01, eyy = -0.02;
	const double sxx = lambda * (exx + eyy) + 2 * mu * exx, syy = lambda * (exx + eyy) + 2 * mu * eyy;

	TempDirectory dir;
	json args = small_scene(dir.write("mesh.msh", grid_mesh(cell, 3)), {{"type", "LinearElasticity"}, {"lambda", lambda}, {"mu", mu}});
	args["boundary_conditions"]["dirichlet_boundary"] = {
		{{"id", 1}, {"value", {0, 7}}, {"dimension", {true, false}}},
		{{"id", 2}, {"value", {7, 0}}, {"dimension", {false, true}}}};
	args["boundary_conditions"]["neumann_boundary"] = {{{"id", 3}, {"value", {sxx, 0}}}, {{"id", 4}, {"value", {0, syy}}}};
	args["output"]["reference"] = {{"solution", {"0.01*x", "-0.02*y"}}, {"gradient", {"0.01", "0", "0", "-0.02"}}};
	const auto result = run_scene(args);
	const auto errors = result.state->variational_formulation->compute_errors(result.solution);
	CHECK(errors.l2_err < 1e-12);
	CHECK(errors.h1_semi_err < 1e-11);
}

TEST_CASE("reference solutions with a wrong number of components are rejected", "[boundary_values]")
{
	const bool is_volume = GENERATE(false, true);
	const bool is_scalar = GENERATE(false, true);
	CAPTURE(is_volume, is_scalar);
	const int dim = is_volume ? 3 : 2;

	TempDirectory dir;
	json args = small_scene(
		dir.write("mesh.msh", grid_mesh(is_volume ? Cell::Tet : Cell::Triangle, 1)),
		is_scalar ? LAPLACIAN : json{{"type", "LinearElasticity"}, {"E", 1}, {"nu", 0.3}});
	args["boundary_conditions"]["dirichlet_boundary"] = json::array({json{{"id", "all"}, {"value", is_scalar ? json(1) : json(std::vector<double>(dim, 1.))}}});

	// The solution is 1 everywhere.
	const auto run = [&](const int n_solution, const int n_gradient) {
		args["output"]["reference"]["solution"] = is_scalar ? json("1") : json(std::vector<std::string>(n_solution, "1"));
		args["output"]["reference"]["gradient"] = std::vector<std::string>(n_gradient, "0");
		const SceneResult result = run_scene(args);
		return result.state->variational_formulation->compute_errors(result.solution).h1_err;
	};
	const int n_gradient = is_scalar ? dim : dim * dim;
	CHECK(run(dim, n_gradient) < 1e-10);
	CHECK(run(3, n_gradient) < 1e-10); // the third component is not used in 2D
	CHECK_THROWS(run(dim, n_gradient - 1));
	if (!is_scalar)
	{
		CHECK_THROWS(run(dim - 1, n_gradient));
		CHECK_THROWS(run(dim, dim)); // the gradient of a scalar
		if (!is_volume)
			CHECK_THROWS(run(dim, 9)); // the gradient in 3D
	}
}

TEST_CASE("a flux on the side of a scalar problem", "[boundary_values]")
{
	// u = x: zero on the left, unit flux on the right and no flux on the other sides.
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	const bool transient = GENERATE(false, true);
	CAPTURE(int(cell), transient);

	TempDirectory dir;
	json args = small_scene(dir.write("mesh.msh", grid_mesh(cell, 2)), LAPLACIAN);
	args["boundary_conditions"] = {{"dirichlet_boundary", {{{"id", 1}, {"value", 0}}}}, {"neumann_boundary", {{{"id", 3}, {"value", 1}}}}};
	args["output"]["reference"] = {{"solution", "x"}, {"gradient", {"1", "0"}}};
	if (cell == Cell::Tet)
		args["output"]["reference"]["gradient"].push_back("0");
	if (transient)
	{
		// The steady state does not change in time.
		args["time"] = {{"tend", 0.3}, {"dt", 0.1}};
		args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", "x"}}};
	}
	const auto result = run_scene(args);
	const auto errors = result.state->variational_formulation->compute_errors(result.solution);
	CHECK(errors.l2_err < 1e-12);
	CHECK(errors.h1_semi_err < 1e-11);
}

TEST_CASE("repeated static solves use the same loads", "[boundary_values]")
{
	const json material = GENERATE(LAPLACIAN, STOKES, BILAPLACIAN, LINEAR_ELASTICITY, INCOMPRESSIBLE);
	const std::string type = material["type"];
	CAPTURE(type);
	const bool scalar = type == "Laplacian" || type == "Bilaplacian";
	const json value = scalar ? json(1) : json({1, 2});
	const json zero = scalar ? json(0) : json({0, 0});

	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), material);
	if (type == "Stokes" || type == "IncompressibleLinearElasticity")
		args["space"]["discr_order"] = TAYLOR_HOOD;
	args["geometry"]["point_selection"] = json::array({json{{"id", 9}, {"box", {{0.9, 0.9}, {1.1, 1.1}}}, {"relative", false}}});
	args["boundary_conditions"] = {
		{"dirichlet_boundary", json::array({json{{"id", 1}, {"fe_space", 0}, {"value", zero}}})},
		{"nodal_neumann_boundary", json::array({json{{"id", 9}, {"fe_space", 0}, {"value", value}}})}};
	if (type != "Bilaplacian")
		args["boundary_conditions"]["neumann_boundary"] = json::array({json{{"id", 3}, {"fe_space", 0}, {"value", value}}});
	const auto first = run_scene(args);
	CHECK(first.solution.norm() > 1e-3);
	for (int i = 0; i < 2; ++i)
	{
		Eigen::MatrixXd repeated;
		first.state->solve(repeated);
		CHECK(relative_difference(repeated, first.solution) < 1e-10);
	}
}

TEST_CASE("a step of linear elasticity applies every load once", "[boundary_values]")
{
	const bool nodal = GENERATE(false, true);
	const bool surface = GENERATE(false, true);
	const double dt = GENERATE(0.1, 0.01);
	if (!nodal && !surface)
		return;
	CAPTURE(nodal, surface, dt);

	const Eigen::Vector2d traction(3, 1), nodal_force(-1, 2);
	const int n = 2;
	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, n)), LINEAR_ELASTICITY);
	args["geometry"]["point_selection"] = json::array({json{{"id", 9}, {"box", {{0.9, 0.9}, {1.1, 1.1}}}, {"relative", false}}});
	args["boundary_conditions"]["dirichlet_boundary"] = {{{"id", 1}, {"value", {0.02, -0.01}}}};
	if (surface)
		args["boundary_conditions"]["neumann_boundary"] = {{{"id", 3}, {"value", {traction(0), traction(1)}}}};
	if (nodal)
		args["boundary_conditions"]["nodal_neumann_boundary"] = {{{"id", 9}, {"value", {nodal_force(0), nodal_force(1)}}}};
	args["time"] = {{"tend", dt}, {"dt", dt}};
	const auto result = run_scene(args);
	const auto &form = *result.state->variational_formulation;

	// Implicit Euler from rest: (M + dt^2 K) u = dt^2 f at the free nodes.
	StiffnessMatrix K;
	REQUIRE(VarFormTestAccess::build_stiffness_mat(*result.state->variational_formulation, K));
	const Eigen::VectorXd u = result.solution;
	Eigen::VectorXd residual = VarFormTestAccess::mass_matrix(form) * u / (dt * dt) + K * u;
	Eigen::VectorXd load = Eigen::VectorXd::Zero(u.size());
	std::vector<bool> visited(u.size(), false);
	for (const basis::ElementBases &element : *VarFormTestAccess::debug_data(form).bases)
		for (const basis::Basis &basis : element.bases)
		{
			const auto &g = basis.global()[0];
			if (visited[g.index * 2])
				continue;
			visited[g.index * 2] = true;
			const bool corner = g.node(1) < 1e-10 || g.node(1) > 1 - 1e-10;
			if (surface && g.node(0) > 1 - 1e-10)
				load.segment<2>(g.index * 2) += traction / n * (corner ? 0.5 : 1);
			if (nodal && g.node(0) > 1 - 1e-10 && g.node(1) > 1 - 1e-10)
				load.segment<2>(g.index * 2) += nodal_force;
			if (g.node(0) < 1e-10)
			{
				CHECK((u.segment<2>(g.index * 2) - Eigen::Vector2d(0.02, -0.01)).norm() < 1e-14);
				residual.segment<2>(g.index * 2).setZero();
			}
		}
	CHECK((residual - load).norm() < 1e-9 * load.norm());
}

TEST_CASE("a static solve uses the material at the time of the loads", "[boundary_values]")
{
	json material = GENERATE(LINEAR_ELASTICITY, INCOMPRESSIBLE);
	CAPTURE(material["type"]);
	TempDirectory dir;
	const auto solve = [&](const json &E, const json &rhs) {
		material["E"] = E;
		json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), material);
		if (material["type"] == "IncompressibleLinearElasticity")
			args["space"]["discr_order"] = TAYLOR_HOOD;
		args["boundary_conditions"] = {{"rhs", {0, rhs}}, {"dirichlet_boundary", {{{"id", 1}, {"value", {0, 0}}}}}};
		return run_scene(args).solution;
	};
	// Static problems are solved at t = 1.
	CHECK(relative_difference(solve("10*(1+2*t)", "4*t"), solve(30, 4)) < 1e-10);
}

TEST_CASE("the loads of a static form have the gradient of their energy at every time", "[boundary_values]")
{
	TempDirectory dir;
	const std::string load = GENERATE("rhs", "density", "surface");
	CAPTURE(load);
	json material = LINEAR_ELASTICITY;
	if (load == "density")
		material["rho"] = "1+x+3*t";
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), material);
	args["boundary_conditions"]["dirichlet_boundary"] = {{{"id", 1}, {"value", {0, 0}}}};
	args["boundary_conditions"]["rhs"] = {load == "rhs" ? json("1+2*t") : json(1), load == "rhs" ? json("x-t") : json(0)};
	if (load == "surface")
		args["boundary_conditions"]["neumann_boundary"] = {{{"id", 3}, {"value", {"t", "y+t^2"}}}};
	ElasticFixture fixture(args);
	const auto data = fixture.data();
	solver::BodyForm form(
		data.rhs.size(), 0, data.boundary.boundary_nodes, data.boundary.local_boundary, data.boundary.local_neumann_boundary,
		data.boundary_samples, data.rhs, *data.rhs_assembler, data.mass_assembler.density(), false, /*is_time_dependent=*/false);

	const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(data.rhs.size(), -1, 2).array().sin();
	const auto check = [&](const double t) {
		CAPTURE(t);
		Eigen::VectorXd gradient;
		form.first_derivative(x, gradient);
		const double energy = data.rhs_assembler->compute_energy(x, Eigen::MatrixXd(), data.boundary.local_neumann_boundary, data.mass_assembler.density(), data.boundary_samples, t);
		REQUIRE(std::abs(energy) > 1e-3);
		// The energy is linear.
		CHECK(form.value(x) == Catch::Approx(energy).epsilon(1e-10));
		CHECK(gradient.dot(x) == Catch::Approx(energy).epsilon(1e-10));
	};
	check(1); // the time of a static solve
	for (const double t : {0., 0.5, 1.})
	{
		form.update_quantities(t, x);
		check(t);
	}
}

TEST_CASE("nodal values in a file follow the order of the input vertices of every mesh", "[boundary_values]")
{
	const bool scalar = GENERATE(true, false);
	CAPTURE(scalar);
	const auto exact = [](const Eigen::RowVectorXd &p) { return Eigen::Vector2d(p(0) + 2 * p(1), 3 - p(1)); };

	// The values of the boundary vertices.
	const GridMesh grid = grid_mesh(Cell::Triangle, 3);
	TempDirectory dir;
	const std::string values = (dir.path() / "values.txt").string();
	{
		std::ofstream file(values);
		file << std::setprecision(17);
		for (int i = 0; i < grid.vertices.size(); ++i)
		{
			const Eigen::Vector3d &v = grid.vertices[i];
			if (std::min({v.x(), v.y(), 1 - v.x(), 1 - v.y()}) > 1e-10)
				continue;
			file << i << " " << exact(v.transpose())(0);
			if (!scalar)
				file << " " << exact(v.transpose())(1);
			file << "\n";
		}
	}
	json args = small_scene("unused.msh", scalar ? LAPLACIAN : LINEAR_ELASTICITY);
	args["boundary_conditions"]["dirichlet_boundary"] = json::array({values});
	State state;
	state.init(args, true);

	Eigen::MatrixXd vertices(grid.vertices.size(), 2);
	for (int i = 0; i < vertices.rows(); ++i)
		vertices.row(i) = grid.vertices[i].head<2>();
	for (const bool reverse : {false, true, false})
	{
		CAPTURE(reverse);
		// The same mesh; the nodes are numbered in the order of the elements.
		Eigen::MatrixXi cells(grid.cells.size(), 3);
		for (int i = 0; i < cells.rows(); ++i)
			cells.row(reverse ? cells.rows() - 1 - i : i) = Eigen::RowVector3i::Map(grid.cells[i].data());
		state.set_mesh(vertices, cells);
		Eigen::MatrixXd solution;
		state.solve(solution);

		const int dim = scalar ? 1 : 2;
		double error = 0;
		for (const basis::ElementBases &element : *VarFormTestAccess::debug_data(*state.variational_formulation).bases)
			for (const basis::Basis &basis : element.bases)
			{
				const auto &g = basis.global()[0];
				error = std::max(error, (solution.block(g.index * dim, 0, dim, 1) - exact(g.node).head(dim)).norm());
			}
		CHECK(error < 1e-10);
	}
}

TEST_CASE("patch test with a hexahedron next to another type of cell", "[boundary_values]")
{
	const std::string neighbor = GENERATE("prism", "pyramid", "tets");
	const int order = GENERATE(1, 2);
	CAPTURE(neighbor, order);

	// The neighbor is on the side x = 1.
	std::vector<Eigen::Vector3d> vertices = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
	std::vector<std::pair<int, std::vector<int>>> cells = {{5, {0, 1, 2, 3, 4, 5, 6, 7}}}; // Gmsh type and vertices
	if (neighbor == "prism")
	{
		vertices.insert(vertices.end(), {{1.7, 0.5, 0}, {1.7, 0.5, 1}});
		cells.push_back({6, {1, 8, 2, 5, 9, 6}});
	}
	else
	{
		vertices.emplace_back(1.7, 0.4, 0.5);
		if (neighbor == "pyramid")
			cells.push_back({7, {1, 2, 6, 5, 8}});
		else
		{
			cells.push_back({4, {1, 2, 6, 8}});
			cells.push_back({4, {1, 6, 5, 8}});
		}
	}

	TempDirectory dir;
	const std::string path = (dir.path() / "hybrid.msh").string();
	{
		std::ofstream file(path);
		file << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n"
			 << vertices.size() << "\n";
		for (size_t i = 0; i < vertices.size(); ++i)
			file << i + 1 << " " << vertices[i].transpose() << "\n";
		file << "$EndNodes\n$Elements\n"
			 << cells.size() << "\n";
		for (size_t i = 0; i < cells.size(); ++i)
		{
			file << i + 1 << " " << cells[i].first << " 2 1 1";
			for (const int v : cells[i].second)
				file << " " << v + 1;
			file << "\n";
		}
		file << "$EndElements\n";
	}

	// u = x: given on the left side and on the outer sides of the neighbor, no flux on the other sides of the hexahedron.
	json args = small_scene(path, LAPLACIAN);
	args["space"]["discr_order"] = order;
	if (neighbor == "prism")
		args["space"]["discr_orderq"] = order;
	args["geometry"]["surface_selection"] = json::array({json{{"id", 1}, {"axis", "-x"}, {"position", 1e-3}, {"relative", false}},
														 json{{"id", 2}, {"axis", "x"}, {"position", 1.01}, {"relative", false}}});
	args["boundary_conditions"]["dirichlet_boundary"] = {{{"id", 1}, {"value", "x"}}, {{"id", 2}, {"value", "x"}}};
	args["output"]["reference"] = {{"solution", "x"}, {"gradient", {"1", "0", "0"}}};
	if (neighbor == "tets")
	{
		// The diagonal of the common side is not an edge of the hexahedron.
		CHECK_THROWS(run_scene(args));
		return;
	}
	const auto result = run_scene(args);
	const auto errors = result.state->variational_formulation->compute_errors(result.solution);
	CHECK(errors.l2_err < 1e-12);
	CHECK(errors.h1_semi_err < 1e-11);
}

TEST_CASE("repeated static solves of a scene with nodal loads", "[boundary_values]")
{
	const std::filesystem::path path = std::filesystem::path(POLYFEM_DATA_DIR) / "standard" / "laplace_nodal_neumann.json";
	json args;
	std::ifstream(path) >> args;
	args.erase("tests");
	args["root_path"] = path.string();
	args["output"] = {{"directory", ""}, {"log", {{"level", "error"}, {"quiet", true}}}};

	const auto first = run_scene(args, /*strict=*/false);
	const auto &form = *first.state->variational_formulation;
	StiffnessMatrix K;
	REQUIRE(VarFormTestAccess::build_stiffness_mat(*first.state->variational_formulation, K));

	// The exposed body form must have the loads of the solve: K u = -gradient on the free nodes.
	Eigen::VectorXd residual = K * first.solution, gradient;
	VarFormTestAccess::body_form(form).first_derivative(first.solution, gradient);
	REQUIRE(gradient.size() == residual.size());
	for (const int i : VarFormTestAccess::constrained_dofs(form))
		residual(i) = gradient(i) = 0;
	CHECK(residual.norm() > 1);
	CHECK((residual + gradient).norm() < 1e-8 * residual.norm());

	for (int i = 0; i < 2; ++i)
	{
		Eigen::MatrixXd repeated;
		first.state->solve(repeated);
		CHECK(relative_difference(repeated, first.solution) < 1e-10);
	}
}

TEST_CASE("a pressure inlet gives the same steady flow in static and transient solves", "[boundary_values]")
{
	const bool nonlinear = GENERATE(false, true);
	CAPTURE(nonlinear);

	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 3)), nonlinear ? NAVIER_STOKES : STOKES);
	args["space"]["discr_order"] = TAYLOR_HOOD;
	args["boundary_conditions"] = {
		{"dirichlet_boundary", json::array({json{{"id", 2}, {"fe_space", 0}, {"value", {0, 0}}}, json{{"id", 4}, {"fe_space", 0}, {"value", {0, 0}}}})},
		{"normal_aligned_neumann_boundary", json::array({json{{"id", 1}, {"fe_space", 0}, {"value", -10}}})}};
	args["solver"]["nonlinear"] = {{"grad_norm_tol", 1e-10}};
	const Eigen::MatrixXd steady = run_scene(args).solution;
	CHECK(steady.lpNorm<Eigen::Infinity>() > 0.5);

	// Every step reduces the distance to the steady state by a factor of about 1e3.
	args["time"] = {{"dt", 100}, {"time_steps", 6}};
	const Eigen::MatrixXd transient = run_scene(args).solution;
	const int n_velocity = 2 * 7 * 7;
	CHECK(relative_difference(transient.topRows(n_velocity), steady.topRows(n_velocity)) < 1e-6);
}

TEST_CASE("the normals of a fluid follow the displacement of its mesh", "[boundary_values]")
{
	// The mesh displacement turns the unit square by 90 degrees and does not change in time.
	// The flow must be the one on a mesh that is turned from the start and does not move.
	const auto turned = [](const Eigen::Vector3d &p) { return Eigen::Vector3d(-p.y(), p.x(), 0); };
	const auto fluid = [&](const std::string &mesh, const json &material, const int inlet, const int wall1, const int wall2) {
		json args = small_scene(mesh, material);
		args["space"]["discr_order"] = TAYLOR_HOOD;
		args["boundary_conditions"] = {
			{"dirichlet_boundary", json::array({json{{"id", wall1}, {"fe_space", 0}, {"value", {0, 0}}}, json{{"id", wall2}, {"fe_space", 0}, {"value", {0, 0}}}})},
			{"normal_aligned_neumann_boundary", json::array({json{{"id", inlet}, {"fe_space", 0}, {"value", -10}}})}};
		args["solver"]["nonlinear"] = {{"grad_norm_tol", 1e-10}};
		args["time"] = {{"dt", 0.05}, {"time_steps", 3}};
		return args;
	};

	TempDirectory dir;
	const std::string square = dir.write("square.msh", grid_mesh(Cell::Triangle, 3));
	const std::string turned_square = dir.write("turned.msh", grid_mesh(Cell::Triangle, 3, turned));
	const int n_velocity = 2 * 7 * 7;

	const json material = {
		{"type", "NavierStokesFSI"}, {"viscosity", 1}, {"velocity_space_id", 0}, {"pressure_space_id", 1}, {"mesh_displacement_space_id", 2}, {"mesh_material", {{"type", "LinearElasticity"}, {"E", 1}, {"nu", 0.3}}}};
	const auto solve_with_displacement = [&](json args, const json &displacement) {
		args["space"]["discr_order"].push_back({{"fe_space", 2}, {"order", 1}});
		for (const int id : {1, 2, 3, 4})
			args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", id}, {"fe_space", 2}, {"value", displacement}});
		args["initial_conditions"]["solution"] = json::array({json{{"id", 1}, {"fe_space", 2}, {"value", displacement}}});
		return Eigen::MatrixXd(run_scene(args).solution.topRows(n_velocity));
	};
	const Eigen::MatrixXd expected = solve_with_displacement(fluid(turned_square, material, 2, 3, 1), {0, 0});
	CHECK(expected.lpNorm<Eigen::Infinity>() > 0.1);
	CHECK(relative_difference(solve_with_displacement(fluid(square, material, 1, 2, 4), {"-y-x", "x-y"}), expected) < 1e-6);
	// The solver for a fixed domain has a slightly different time discretization.
	CHECK(relative_difference(run_scene(fluid(turned_square, NAVIER_STOKES, 2, 3, 1)).solution.topRows(n_velocity), expected) < 1e-2);
}

TEST_CASE("static errors use the time of the solve", "[boundary_values]")
{
	const std::string type = GENERATE("Laplacian", "Stokes");
	CAPTURE(type);
	TempDirectory dir;
	const std::string mesh = dir.write("square.msh", grid_mesh(Cell::Triangle, 2));
	json args;
	if (type == "Laplacian")
	{
		args = small_scene(mesh, LAPLACIAN);
		args["boundary_conditions"]["dirichlet_boundary"] = {{{"id", "all"}, {"value", "x*t"}}};
		args["output"]["reference"] = {{"solution", "x*t"}, {"gradient", {"t", "0"}}};
	}
	else
	{
		args = small_scene(mesh, STOKES);
		args["space"]["discr_order"] = TAYLOR_HOOD;
		args["boundary_conditions"]["dirichlet_boundary"] = {{{"id", "all"}, {"fe_space", 0}, {"value", {"y*t", 0}}}};
		args["output"]["reference"] = {{"solution", {"y*t", "0"}}, {"gradient", {"0", "t", "0", "0"}}};
	}
	const auto result = run_scene(args);
	const auto errors = result.state->variational_formulation->compute_errors(result.solution);
	CHECK(errors.l2_err < 1e-10);
	CHECK(errors.h1_semi_err < 1e-9);
}

TEST_CASE("initial values at nodes that constrain other nodes", "[boundary_values]")
{
	const std::string method = GENERATE("sample", "lsq");
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	CAPTURE(method, int(cell));
	const int dim = cell == Cell::Tet ? 3 : 2;

	TempDirectory dir;
	json args = small_scene(dir.write("mesh.msh", grid_mesh(cell, 2, nullptr, left_and_right)), NEO_HOOKEAN);
	args["space"] = {{"discr_order", MIXED_ORDER}, {"advanced", {{"bc_method", method}}}};
	args["time"] = {{"tend", 0.1}, {"dt", 0.1}};
	json velocity = {"1+x", "2-y"};
	if (dim == 3)
		velocity.push_back("3+z");
	args["initial_conditions"]["velocity"] = json::array({json{{"id", 1}, {"value", velocity}}, json{{"id", 2}, {"value", velocity}}});
	ElasticFixture fixture(args);
	const auto data = fixture.data();

	bool has_constrained_nodes = false;
	Eigen::MatrixXd values;
	data.rhs_assembler->initial_velocity(values);
	for (const basis::ElementBases &element : data.bases)
		for (const basis::Basis &basis : element.bases)
		{
			has_constrained_nodes = has_constrained_nodes || basis.global().size() > 1;
			for (const basis::Local2Global &g : basis.global())
				for (int d = 0; d < dim; ++d)
					CHECK(values(g.index * dim + d) == Catch::Approx(d == 0 ? 1 + g.node(0) : d == 1 ? 2 - g.node(1)
																									 : 3 + g.node(2))
														   .epsilon(1e-9));
		}
	CHECK(has_constrained_nodes);
}

TEST_CASE("projected initial values do not depend on the element size", "[boundary_values]")
{
	const double size = GENERATE(1., 1e-3);
	CAPTURE(size);
	TempDirectory dir;
	json args = small_scene(dir.write("cube.msh", grid_mesh(Cell::Tet, 2, [&](const Eigen::Vector3d &p) { return Eigen::Vector3d(size * p); })), NEO_HOOKEAN);
	args["geometry"]["surface_selection"] = 1;
	args["space"]["advanced"]["bc_method"] = "lsq";
	args["time"] = {{"tend", 0.1}, {"dt", 0.1}};
	args["initial_conditions"]["velocity"] = {{{"id", 1}, {"value", {1, 2, 3}}}};
	ElasticFixture fixture(args);
	Eigen::MatrixXd values;
	fixture.data().rhs_assembler->initial_velocity(values);
	const Eigen::MatrixXd expected = Eigen::RowVector3d(1, 2, 3).replicate(values.size() / 3, 1).transpose().reshaped();
	CHECK(relative_difference(values, expected) < 1e-8);
}

namespace
{
	/// Pressure or normal-aligned load on all sides of a mesh with linear and quadratic elements.
	json mixed_order_load(TempDirectory &dir, const Cell cell, const std::string &load, const json &value)
	{
		json args = small_scene(dir.write("mesh.msh", grid_mesh(cell, 2, nullptr, left_and_right)), NEO_HOOKEAN);
		args["space"]["discr_order"] = MIXED_ORDER;
		args["geometry"]["surface_selection"] = 1;
		args["boundary_conditions"][load] = {{{"id", 1}, {"value", value}}};
		return args;
	}

	/// The affine displacement u = B x at the nodes of the space.
	Eigen::MatrixXd affine_displacement(const ElasticFormDebugData &data, const Eigen::MatrixXd &B)
	{
		const int dim = B.rows();
		Eigen::MatrixXd u = Eigen::MatrixXd::Zero(data.space.n_bases * dim, 1);
		for (const basis::ElementBases &element : data.bases)
			for (const basis::Basis &basis : element.bases)
				for (const basis::Local2Global &g : basis.global())
					u.block(g.index * dim, 0, dim, 1) = B * g.node.transpose();
		return u;
	}

	/// Rotation in the xy plane, without the identity.
	Eigen::MatrixXd rotation_gradient(const int dim, const double angle)
	{
		Eigen::MatrixXd B = Eigen::MatrixXd::Zero(dim, dim);
		B(0, 0) = B(1, 1) = std::cos(angle) - 1;
		B(1, 0) = std::sin(angle);
		B(0, 1) = -std::sin(angle);
		return B;
	}
} // namespace

TEST_CASE("follower loads rotate with a body of mixed order", "[boundary_values]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	CAPTURE(int(cell));
	const int dim = cell == Cell::Tet ? 3 : 2;
	const double angle = 0.4;
	const Eigen::MatrixXd B = rotation_gradient(dim, angle);
	const Eigen::MatrixXd R = Eigen::MatrixXd::Identity(dim, dim) + B;

	TempDirectory dir;
	SECTION("normal-aligned traction")
	{
		ElasticFixture fixture(mixed_order_load(dir, cell, "normal_aligned_neumann_boundary", "1+x+2*y"));
		const auto data = fixture.data();
		const Eigen::MatrixXd u = affine_displacement(data, B);

		const auto load = [&](const Eigen::MatrixXd &displacement) {
			Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(u.rows(), 1);
			data.rhs_assembler->set_bc({}, {}, data.boundary_samples, data.boundary.local_neumann_boundary, rhs, displacement, 1);
			return rhs;
		};
		const Eigen::MatrixXd reference = load(Eigen::MatrixXd()), rotated = load(u);
		REQUIRE(reference.norm() > 0.1);
		for (int i = 0; i < data.space.n_bases; ++i)
			CHECK((rotated.block(i * dim, 0, dim, 1) - R * reference.block(i * dim, 0, dim, 1)).norm() < 1e-12);

		// The work of the loads is the energy.
		const Eigen::MatrixXd test = Eigen::VectorXd::LinSpaced(u.size(), -1, 1).array().sin();
		CHECK(data.rhs_assembler->compute_energy(test, u, data.boundary.local_neumann_boundary, data.mass_assembler.density(), data.boundary_samples, 1)
			  == Catch::Approx(-test.col(0).dot(rotated.col(0))));
	}

	SECTION("pressure")
	{
		ElasticFixture fixture(mixed_order_load(dir, cell, "pressure_boundary", 3));
		const auto data = fixture.data();
		const auto pressure = VarFormTestAccess::build_pressure_assembler(*fixture.form);
		const std::vector<int> free;
		const auto gradient = [&](const Eigen::MatrixXd &displacement) {
			Eigen::VectorXd grad;
			pressure->compute_energy_grad(displacement, data.boundary.local_pressure_boundary, free, data.boundary_samples, 1, grad);
			return grad;
		};

		const Eigen::MatrixXd u = affine_displacement(data, B);
		const Eigen::VectorXd reference = gradient(Eigen::MatrixXd::Zero(u.rows(), 1)), rotated = gradient(u);
		REQUIRE(reference.norm() > 0.1);
		for (int i = 0; i < data.space.n_bases; ++i)
			CHECK((rotated.segment(i * dim, dim) - R * reference.segment(i * dim, dim)).norm() < 1e-12);

		// Finite differences at a displacement that is not affine.
		Eigen::MatrixXd x = u;
		for (int i = 0; i < x.size(); ++i)
			x(i) += 0.02 * std::sin(3. * i);
		const auto energy = [&](const Eigen::MatrixXd &displacement) {
			return pressure->compute_energy(displacement, data.boundary.local_pressure_boundary, data.boundary_samples, 1);
		};
		const Eigen::VectorXd grad = gradient(x);
		StiffnessMatrix hessian;
		pressure->compute_energy_hess(x, data.boundary.local_pressure_boundary, free, data.boundary_samples, 1, false, hessian);
		const double h = 1e-5;
		for (int seed = 1; seed <= 3; ++seed)
		{
			Eigen::MatrixXd direction(x.rows(), 1);
			for (int i = 0; i < x.size(); ++i)
				direction(i) = std::cos(seed * (i + 1.));
			CHECK(grad.dot(direction.col(0)) == Catch::Approx((energy(x + h * direction) - energy(x - h * direction)) / (2 * h)).epsilon(1e-6));
			const Eigen::VectorXd fd = (gradient(x + h * direction) - gradient(x - h * direction)) / (2 * h);
			CHECK((hessian * direction.col(0) - fd).norm() < 1e-6 * fd.norm());
		}
	}
}

TEST_CASE("a normal-aligned traction depends on the previous displacement", "[boundary_values]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	const bool mixed_order = GENERATE(false, true);
	CAPTURE(int(cell), mixed_order);
	const int dim = cell == Cell::Tet ? 3 : 2;

	TempDirectory dir;
	json args = mixed_order_load(dir, cell, "normal_aligned_neumann_boundary", "1+x+2*y");
	if (!mixed_order)
		args["space"]["discr_order"] = 1;
	ElasticFixture fixture(args);
	const auto data = fixture.data();
	solver::BodyForm form(
		data.rhs.size(), 0, data.boundary.boundary_nodes, data.boundary.local_boundary, data.boundary.local_neumann_boundary,
		data.boundary_samples, data.rhs, *data.rhs_assembler, data.mass_assembler.density(), false, false);

	Eigen::VectorXd u = affine_displacement(data, rotation_gradient(dim, 0.3)).col(0);
	for (int i = 0; i < u.size(); ++i)
		u(i) += 0.02 * std::sin(3. * i);
	const auto gradient = [&](const Eigen::VectorXd &displacement) {
		Eigen::VectorXd grad;
		form.update_quantities(1, displacement);
		form.first_derivative(displacement, grad);
		return grad;
	};
	StiffnessMatrix hessian;
	form.hessian_wrt_u_prev(u, 1, hessian);

	const double h = 1e-5;
	for (int seed = 1; seed <= 3; ++seed)
	{
		const Eigen::VectorXd direction = (Eigen::VectorXd::LinSpaced(u.size(), 1, u.size()) * seed).array().cos();
		const Eigen::VectorXd fd = (gradient(u + h * direction) - gradient(u - h * direction)) / (2 * h);
		REQUIRE(fd.norm() > 1e-2);
		CHECK((hessian * direction - fd).norm() < 1e-6 * fd.norm());
	}
}

TEST_CASE("the gas in a cavity does not depend on the units", "[boundary_values][units]")
{
	// A square ring with a gas at 2e4 Pa above the atmosphere in the hole.
	TempDirectory dir;
	const auto solve = [&](const double scale, const json &units, const double E, const double pressure) {
		GridMesh ring = grid_mesh(Cell::Triangle, 3, [&](const Eigen::Vector3d &p) { return Eigen::Vector3d(scale * p); });
		// The two triangles of the central square.
		const int n = 4;
		std::vector<std::vector<int>> cells;
		for (const auto &cell : ring.cells)
			if (!std::all_of(cell.begin(), cell.end(), [&](const int v) { return v / n >= 1 && v / n <= 2 && v % n >= 1 && v % n <= 2; }))
				cells.push_back(cell);
		REQUIRE(cells.size() == ring.cells.size() - 2);
		ring.cells = cells;
		ring.bodies.resize(cells.size());

		json args = small_scene(dir.write("ring.msh", ring), {{"type", "NeoHookean"}, {"E", E}, {"nu", 0.3}, {"rho", 1}});
		args["units"] = units;
		args["geometry"]["surface_selection"] = json::array({json{{"id", 1}, {"axis", "-x"}, {"position", 1e-3}, {"relative", true}},
															 json{{"id", 2}, {"box", {{0.3, 0.3}, {0.7, 0.7}}}, {"relative", true}}});
		args["boundary_conditions"] = {{"dirichlet_boundary", {{{"id", 1}, {"value", {0, 0}}}}}, {"pressure_cavity", {{{"id", 2}, {"value", -pressure}}}}};
		args["solver"]["nonlinear"] = {{"grad_norm_tol", 1e-10}};
		return Eigen::MatrixXd(run_scene(args).solution / scale);
	};
	const Eigen::MatrixXd si = solve(1, {{"length", "m"}, {"mass", "kg"}, {"time", "s"}}, 1e6, 2e4);
	CHECK(si.lpNorm<Eigen::Infinity>() > 1e-3);
	// 1 Pa = 1e-3 kg/(mm s^2)
	const Eigen::MatrixXd mm = solve(1e3, {{"length", "mm"}, {"mass", "kg"}, {"time", "s"}}, 1e3, 20);
	CHECK(relative_difference(mm, si) < 1e-5);
}

TEST_CASE("every preset problem can be selected in the input", "[boundary_values][presets]")
{
	const std::vector<std::pair<json, std::vector<std::string>>> presets = {
		{LAPLACIAN,
		 {"Linear", "Quadratic", "Cubic", "Sine", "Franke", "FrankeOld", "GenericScalarExact", "Zero_BC", "TimeDependentScalar", "MinSurf", "TestProblem", "Node"}},
		{{{"type", "LinearElasticity"}, {"E", 1}, {"nu", 0.3}, {"rho", 1}},
		 {"Elastic", "Walk", "TorsionElastic", "DoubleTorsionElastic", "ElasticZeroBC", "ElasticExact", "ElasticCantileverExact", "CompressionElasticExact", "QuadraticElasticExact", "LinearElasticExact", "PointBasedTensor", "Gravity", "Kernel"}},
		{STOKES,
		 {"ConstantVelocity", "TwoSpheres", "DrivenCavity", "DrivenCavityC0", "DrivenCavitySmooth", "Flow", "FlowWithObstacle", "CornerFlow", "UnitFlowWithObstacle", "StokesLaw", "TaylorGreenVortex", "SimpleStokeProblemExact", "SineStokeProblemExact", "TransientStokeProblemExact", "Kovnaszy", "Airfoil", "Lshape", "Kernel"}},
		{BILAPLACIAN, {"BilaplacianProblemWithSolution"}}};
	for (const auto &[material, types] : presets)
		for (const std::string &type : types)
		{
			CAPTURE(material, type);
			json args = small_scene("unused.msh", material);
			args["preset_problem"] = {{"type", type}};
			// Static or time dependent, depending on the problem.
			int accepted = 0;
			for (const bool has_time : {false, true})
			{
				if (has_time)
					args["time"] = {{"tend", 1}, {"dt", 1}};
				State state;
				try
				{
					state.init(args, /*strict_validation=*/true);
					++accepted;
				}
				catch (const std::exception &e)
				{
					UNSCOPED_INFO(e.what());
				}
			}
			CHECK(accepted == 1);
		}
}

TEST_CASE("a preset uses the values of the input", "[boundary_values][presets]")
{
	TempDirectory dir;
	const std::string mesh = dir.write("square.msh", grid_mesh(Cell::Triangle, 3));

	// Gravity fixes the side 4 (y max) and has the rhs (0, force); same as the plain conditions.
	const auto plain = [&](const double force) {
		json args = small_scene(mesh, NEO_HOOKEAN);
		args["boundary_conditions"] = {{"rhs", {0, force}}, {"dirichlet_boundary", {{{"id", 4}, {"value", {0, 0}}}}}};
		args["time"] = {{"tend", 0.2}, {"dt", 0.1}};
		return run_scene(args).solution;
	};
	json args = small_scene(mesh, NEO_HOOKEAN);
	args["preset_problem"] = {{"type", "Gravity"}, {"force", 0.3}};
	args["time"] = {{"tend", 0.2}, {"dt", 0.1}};
	CHECK(relative_difference(run_scene(args).solution, plain(0.3)) < 1e-10);
	args["preset_problem"].erase("force");
	CHECK(relative_difference(run_scene(args).solution, plain(0.1)) < 1e-10);

	// The cantilever is smooth if its singular points are far from the domain.
	args = small_scene(mesh, {{"type", "LinearElasticity"}, {"E", 1e4}, {"nu", 0.3}, {"rho", 1}});
	args["space"]["discr_order"] = 3;
	args["preset_problem"] = {{"type", "ElasticCantileverExact"}, {"displacement", 1}, {"E", 1e4}, {"nu", 0.3}, {"mesh_size", {1, 1}}};
	const auto error = [&](const int n) {
		args["geometry"]["mesh"] = dir.write(fmt::format("beam{}.msh", n), grid_mesh(Cell::Triangle, n));
		const auto result = run_scene(args);
		return result.state->variational_formulation->compute_errors(result.solution).l2_err / result.solution.lpNorm<Eigen::Infinity>();
	};
	// Fourth order.
	const double coarse = error(4), fine = error(8);
	CHECK(coarse < 1e-2);
	CHECK(fine < 0.1 * coarse);

	// Inflow 1 -> outflow 3, no slip on the obstacle 2, 4 (the walls).
	args = small_scene(mesh, STOKES);
	args["space"]["discr_order"] = TAYLOR_HOOD;
	args["preset_problem"] = {{"type", "Flow"}, {"inflow_amout", 2}, {"outflow_amout", 2}, {"obstacle", {2, "4:4"}}};
	const Eigen::MatrixXd flow = run_scene(args).solution;
	args.erase("preset_problem");
	args["boundary_conditions"]["dirichlet_boundary"] = json::array();
	for (const int id : {1, 3, 2, 4})
		args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", id}, {"fe_space", 0}, {"value", {id % 2 == 1 ? 2 : 0, 0}}});
	CHECK(relative_difference(flow.topRows(2 * 49), run_scene(args).solution.topRows(2 * 49)) < 1e-10);
}

TEST_CASE("options that are ignored are reported", "[boundary_values][input]")
{
	TempDirectory dir;
	const std::filesystem::path log = dir.path() / "log.txt";
	const auto warnings = [&](json args) {
		args["output"]["log"] = {{"path", log.string()}, {"level", "warning"}, {"file_level", "warning"}, {"quiet", true}};
		{
			State state;
			state.init(args, /*strict_validation=*/true);
			logger().flush();
		}
		std::ifstream file(log);
		return std::string(std::istreambuf_iterator<char>(file), {});
	};
	using Catch::Matchers::ContainsSubstring;

	json args = small_scene("unused.msh", LAPLACIAN);
	SECTION("conditions next to a preset problem")
	{
		args["preset_problem"] = {{"type", "Linear"}};
		CHECK_THAT(warnings(args), !ContainsSubstring("preset_problem"));
		args["boundary_conditions"]["neumann_boundary"] = {{{"id", 1}, {"value", 1}}};
		CHECK_THAT(warnings(args), ContainsSubstring("boundary_conditions.neumann_boundary"));
	}
	SECTION("a quasistatic problem without inertia")
	{
		args["time"] = {{"tend", 1}, {"dt", 1}};
		CHECK_THAT(warnings(args), !ContainsSubstring("quasistatic"));
		args["time"]["quasistatic"] = true;
		CHECK_THAT(warnings(args), ContainsSubstring("time.quasistatic"));
	}
	SECTION("operator splitting")
	{
		args = small_scene("unused.msh", {{"type", "OperatorSplitting"}, {"viscosity", 1}, {"velocity_space_id", 0}, {"pressure_space_id", 1}});
		args["time"] = {{"tend", 1}, {"dt", 1}};
		CHECK_THAT(warnings(args), !ContainsSubstring("time.integrator"));
		args["time"]["integrator"] = "BDF2";
		args["solver"]["advanced"] = {{"lump_mass_matrix", true}};
		CHECK_THAT(warnings(args), ContainsSubstring("time.integrator") && ContainsSubstring("lump_mass_matrix"));
	}
}

TEST_CASE("a list with one time integrator", "[boundary_values][input]")
{
	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), LAPLACIAN);
	args["boundary_conditions"] = {{"rhs", 1}, {"dirichlet_boundary", {{{"id", 1}, {"value", "t"}}}}};
	const json bdf = {{"type", "BDF"}, {"steps", 2}};
	args["time"] = {{"time_steps", 3}, {"dt", 0.1}, {"integrator", bdf}};
	const Eigen::MatrixXd expected = run_scene(args).solution;
	args["time"]["integrator"] = json::array({bdf});
	CHECK(relative_difference(run_scene(args).solution, expected) < 1e-14);
	args["time"]["integrator"] = json::array({bdf, bdf});
	CHECK_THROWS(run_scene(args));
}

TEST_CASE("quasistatic linear elasticity has no inertia", "[boundary_values][input]")
{
	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "LinearElasticity"}, {"E", 10}, {"nu", 0.3}, {"rho", 1000}});
	const auto conditions = [](const json &value) {
		return json{{"dirichlet_boundary", json::array({json{{"id", 1}, {"value", {0, 0}}}, json{{"id", 3}, {"value", {value, 0}}}})}};
	};
	args["boundary_conditions"] = conditions(0.2);
	const Eigen::MatrixXd expected = run_scene(args).solution;
	args["boundary_conditions"] = conditions("t");
	args["solver"]["nonlinear"] = {{"grad_norm_tol", 1e-10}};
	args["time"] = {{"dt", 0.1}, {"time_steps", 2}, {"quasistatic", true}};
	CHECK(relative_difference(run_scene(args).solution, expected) < 1e-8);
}

TEST_CASE("times and contact distances can have units", "[boundary_values][units][input]")
{
	const json with_units = {{"dt", {{"value", 250}, {"unit", "ms"}}}, {"tend", {{"value", 1750}, {"unit", "ms"}}}, {"t0", {{"value", 1}, {"unit", "s"}}}};
	json args = small_scene("unused.msh", NEO_HOOKEAN);
	args["time"] = with_units;
	State state;
	state.init(args, /*strict_validation=*/true);
	CHECK(state.args["time"]["t0"].get<double>() == Catch::Approx(1));
	CHECK(state.args["time"]["dt"].get<double>() == Catch::Approx(0.25));
	CHECK(state.args["time"]["tend"].get<double>() == Catch::Approx(1.75));
	CHECK(state.args["time"]["time_steps"] == 3);

	TempDirectory dir;
	args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 1)), NEO_HOOKEAN);
	args["contact"] = {{"enabled", true}, {"dhat", {{"value", 5}, {"unit", "mm"}}}, {"epsv", {{"value", 2}, {"unit", "mm/s"}}}};
	ElasticFixture fixture(args);
	CHECK(VarFormTestAccess::args(*fixture.form)["contact"]["dhat"].get<double>() == Catch::Approx(5e-3));
	CHECK(VarFormTestAccess::args(*fixture.form)["contact"]["epsv"].get<double>() == Catch::Approx(2e-3));
}

TEST_CASE("inputs that the specification accepts or rejects", "[boundary_values][input]")
{
	const bool strict = GENERATE(false, true);
	CAPTURE(strict);
	const auto init = [&](const json &args) {
		State state;
		state.init(args, strict);
	};
	json args = small_scene("unused.msh", LAPLACIAN);
	CHECK_NOTHROW(init(args));

	SECTION("frames of the output")
	{
		args["output"]["paraview"]["skip_frame"] = 1;
		CHECK_NOTHROW(init(args));
		args["output"]["paraview"]["skip_frame"] = 0;
		CHECK_THROWS(init(args));
	}
	SECTION("a list of ids")
	{
		args["boundary_conditions"]["dirichlet_boundary"] = {{{"id", {1, 3}}, {"value", 1}}};
		CHECK_NOTHROW(init(args));
	}
	SECTION("three consistent time parameters")
	{
		args["time"] = {{"tend", 1}, {"dt", 0.25}, {"time_steps", 4}};
		CHECK_NOTHROW(init(args));
		args["time"]["time_steps"] = 5;
		CHECK_THROWS(init(args));
	}
	SECTION("an array of meshes")
	{
		args["geometry"] = {{"type", "mesh_array"}, {"mesh", "unused.msh"}, {"array", {{"size", {2, 1}}, {"offset", 1.5}}}};
		CHECK_NOTHROW(init(args));
	}
	SECTION("a collision mesh with a maximum edge length")
	{
		args = small_scene("unused.msh", NEO_HOOKEAN);
		args["contact"] = {{"enabled", true}, {"collision_mesh", {{"max_edge_length", 0.1}}}};
		CHECK_NOTHROW(init(args));
	}
}

TEST_CASE("the inertia uses the density at the initial time", "[boundary_values]")
{
	const std::string type = GENERATE(
		"Laplacian", "Bilaplacian", "Stokes", "NavierStokes", "OperatorSplitting", "LinearElasticity",
		"IncompressibleLinearElasticity", "NeoHookean", "ThermoElasticity");
	CAPTURE(type);

	json material = {{"type", type}};
	const bool is_fluid = type == "Stokes" || type == "NavierStokes" || type == "OperatorSplitting";
	const bool is_mixed = is_fluid || type == "IncompressibleLinearElasticity";
	const bool is_scalar = type == "Laplacian" || type == "Bilaplacian";
	if (is_fluid)
		material["viscosity"] = 1;
	else if (type == "ThermoElasticity")
		material.update({{"elastic_material", {{"type", "NeoHookean"}, {"E", 1}, {"nu", 0.3}}}, {"conductivity", 1}, {"heat_capacity", 1}, {"alpha", 0.01}, {"T0", 0}});
	else if (!is_scalar)
		material.update({{"E", 1}, {"nu", 0.3}});
	if (is_mixed)
		material.update({{is_fluid ? "velocity_space_id" : "displacement_space_id", 0}, {"pressure_space_id", 1}});
	else if (type == "Bilaplacian")
		material.update({{"solution_space_id", 0}, {"auxiliary_space_id", 1}});
	else if (type == "ThermoElasticity")
		material.update({{"displacement_space_id", 0}, {"temperature_space_id", 1}});

	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Triangle, 2)), material);
	args["time"] = {{"t0", 1}, {"dt", 0.1}, {"time_steps", 2}};
	if (is_mixed)
		args["space"]["discr_order"] = TAYLOR_HOOD;
	if (is_mixed || type == "Bilaplacian" || type == "ThermoElasticity")
	{
		args["boundary_conditions"]["rhs"] = json::array({json{{"fe_space", 0}, {"value", is_scalar ? json(1) : json{0, 1}}}});
		args["boundary_conditions"]["dirichlet_boundary"] = json::array({json{{"id", 1}, {"fe_space", 0}, {"value", is_scalar ? json(0) : json{0, 0}}}});
	}
	else
	{
		args["boundary_conditions"]["rhs"] = is_scalar ? json(1) : json{0, 1};
		args["boundary_conditions"]["dirichlet_boundary"] = json::array({json{{"id", 1}, {"value", is_scalar ? json(0) : json{0, 0}}}});
	}
	const auto solve = [&](const json &rho) {
		args["materials"]["rho"] = rho;
		return run_scene(args).solution;
	};

	// The density is 3 for t >= 0.5 and 2 before.
	const Eigen::MatrixXd expected = solve(3);
	CHECK(relative_difference(solve(2), expected) > 1e-3);
	CHECK(relative_difference(solve("if(t-0.5, 3, 2)"), expected) < 1e-10);

	// A mass that changes is not implemented.
	CHECK_THROWS_WITH(solve("1+t"), Catch::Matchers::ContainsSubstring("density"));
	CHECK_THROWS_WITH(solve("if(t-1.15, 3, 2)"), Catch::Matchers::ContainsSubstring("density"));
}

TEST_CASE("the density can change without inertia", "[boundary_values]")
{
	// A bar that hangs from its upper side: the end moves by rho g h^2 / (2 E).
	TempDirectory dir;
	json args = small_scene(dir.write("square.msh", grid_mesh(Cell::Quad, 2)), {{"type", "NeoHookean"}, {"E", 1e5}, {"nu", 0}, {"rho", "1+t"}});
	args["space"]["discr_order"] = 2;
	args["boundary_conditions"] = {{"rhs", {0, 1}}, {"dirichlet_boundary", {{{"id", 4}, {"value", {0, 0}}}}}};
	args["time"] = {{"t0", 0}, {"dt", 1}, {"time_steps", 3}, {"quasistatic", true}};
	const SceneResult result = run_scene(args);
	CHECK(result.nodal(2).col(1).minCoeff() == Catch::Approx(-4 / 2e5).epsilon(1e-3));
}

TEST_CASE("errors of preset problems do not depend on the density", "[boundary_values][presets]")
{
	TempDirectory dir;
	const std::string mesh = dir.write("square.msh", grid_mesh(Cell::Triangle, 3));
	const json linear_elasticity = {{"type", "LinearElasticity"}, {"E", 1}, {"nu", 0.3}};
	const json neo_hookean = {{"type", "NeoHookean"}, {"E", 1}, {"nu", 0.3}};

	json material, preset, order, time;
	double tolerance = 1e-9; // the solution is in the finite element space
	int quadrature_order = -1;
	SECTION("Quadratic")
	{
		material = LAPLACIAN;
		preset = {{"type", "Quadratic"}};
		order = 2;
	}
	SECTION("Franke")
	{
		material = LAPLACIAN;
		preset = {{"type", "Franke"}};
		order = 4;
		tolerance = 1e-2;
	}
	SECTION("linear elasticity")
	{
		material = linear_elasticity;
		preset = {{"type", "ElasticExact"}};
		order = 4;
	}
	SECTION("Neo-Hookean")
	{
		material = neo_hookean;
		preset = {{"type", "ElasticExact"}};
		order = 4;
		tolerance = 1e-4;
	}
	SECTION("cantilever")
	{
		material = {{"type", "LinearElasticity"}, {"E", 1e4}, {"nu", 0.3}};
		preset = {{"type", "ElasticCantileverExact"}, {"displacement", 1}, {"E", 1e4}, {"nu", 0.3}, {"mesh_size", {1, 1}}};
		order = 3;
		tolerance = 1e-2;
	}
	SECTION("bilaplacian")
	{
		material = BILAPLACIAN;
		preset = {{"type", "BilaplacianProblemWithSolution"}};
		order = json::array({json{{"fe_space", 0}, {"order", 3}}, json{{"fe_space", 1}, {"order", 3}}});
		tolerance = 1e-2;
	}
	SECTION("static scalar problem")
	{
		material = LAPLACIAN;
		preset = {{"type", "GenericScalarExact"}, {"func", 2}};
		order = 2;
	}
	SECTION("heat equation, linear in time")
	{
		material = LAPLACIAN;
		preset = {{"type", "GenericScalarExact"}, {"func", 0}};
		order = 2;
		time = {{"dt", 0.1}, {"time_steps", 5}};
	}
	SECTION("heat equation, quadratic in time")
	{
		material = LAPLACIAN;
		preset = {{"type", "GenericScalarExact"}, {"func", 1}};
		order = 2;
		time = {{"dt", 0.1}, {"time_steps", 5}, {"integrator", {{"type", "BDF"}, {"steps", 2}}}};
		tolerance = 5e-2; // the first step has order 1
	}
	SECTION("Navier-Stokes")
	{
		material = NAVIER_STOKES;
		preset = {{"type", "TransientStokeProblemExact"}, {"viscosity", 1}};
		order = TAYLOR_HOOD;
		time = {{"dt", 0.1}, {"time_steps", 3}};
		quadrature_order = 6; // for the convection
	}
	SECTION("stationary Navier-Stokes")
	{
		material = NAVIER_STOKES;
		preset = {{"type", "SimpleStokeProblemExact"}, {"func", 0}};
		order = TAYLOR_HOOD;
		quadrature_order = 6;
	}
	CAPTURE(preset.dump());

	json args = small_scene(mesh, material);
	args["preset_problem"] = preset;
	if (quadrature_order > 0)
	{
		args["space"]["advanced"]["quadrature_order"] = quadrature_order;
		args["space"]["advanced"]["mass_quadrature_order"] = quadrature_order;
	}
	args["space"]["discr_order"] = order;
	if (!time.is_null())
		args["time"] = time;
	args["solver"]["nonlinear"] = {{"grad_norm_tol", 1e-11}};
	const auto error = [&](const double rho) {
		args["materials"]["rho"] = rho;
		const SceneResult result = run_scene(args);
		return result.state->variational_formulation->compute_errors(result.solution).l2_err / result.solution.lpNorm<Eigen::Infinity>();
	};
	CHECK(error(1) < tolerance);
	CHECK(error(5) < tolerance);
}

TEST_CASE("conditions can use the boundary id 0", "[boundary_values]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Quad, Cell::Tet, Cell::Hex, Cell::Prism);
	const bool interior = GENERATE(false, true);
	CAPTURE(int(cell), interior);
	const bool is_volume = cell != Cell::Triangle && cell != Cell::Quad;

	// The sides at x = 0.5 inside the mesh, or at x = 1.
	TempDirectory dir;
	const std::string mesh = dir.write("mesh.msh", grid_mesh(cell, 2));
	const double x = interior ? 0.5 : 1;
	const json low = is_volume ? json{x - 0.01, -1, -1} : json{x - 0.01, -1}, high = is_volume ? json{x + 0.01, 2, 2} : json{x + 0.01, 2};

	const auto scene = [&](const int id, const json &material) {
		json args = small_scene(mesh, material);
		args["geometry"]["surface_selection"] = json::array(
			{json{{"id", 7}, {"axis", "-x"}, {"position", 1e-3}, {"relative", true}},
			 json{{"id", id}, {"box", json::array({low, high})}, {"relative", false}, {"boundary_only", !interior}}});
		return args;
	};

	std::vector<Eigen::MatrixXd> dirichlet, neumann, pressure;
	for (const int id : {5, 0})
	{
		json args = scene(id, LAPLACIAN);
		args["boundary_conditions"]["dirichlet_boundary"] = json::array({json{{"id", 7}, {"value", 0}}, json{{"id", id}, {"value", 1}}});
		dirichlet.push_back(run_scene(args).solution);
		CHECK(dirichlet.back().maxCoeff() == Catch::Approx(1));

		args["boundary_conditions"] = {{"dirichlet_boundary", {{{"id", 7}, {"value", 0}}}}, {"neumann_boundary", {{{"id", id}, {"value", 1}}}}};
		neumann.push_back(run_scene(args).solution);
		CHECK(neumann.back().maxCoeff() > 0.1);

		if (interior)
			continue;
		args = scene(id, NEO_HOOKEAN);
		const json zero = is_volume ? json{0, 0, 0} : json{0, 0};
		args["boundary_conditions"] = {{"dirichlet_boundary", {{{"id", 7}, {"value", zero}}}}, {"pressure_boundary", {{{"id", id}, {"value", 10}}}}};
		pressure.push_back(run_scene(args).solution);
		CHECK(pressure.back().norm() > 1e-3);
	}
	CHECK(relative_difference(dirichlet[1], dirichlet[0]) < 1e-10);
	CHECK(relative_difference(neumann[1], neumann[0]) < 1e-10);
	if (!interior)
		CHECK(relative_difference(pressure[1], pressure[0]) < 1e-8);
}

TEST_CASE("the positions of many nodes are found", "[boundary_values]")
{
	struct Access : public varform::VarForm
	{
		using VarForm::rebuild_node_positions;
	};

	// One element per node, that also has the node of the next element.
	const int n = GENERATE(10, 50000);
	std::vector<basis::ElementBases> bases(n);
	for (int e = 0; e < n; ++e)
	{
		bases[e].bases.resize(2);
		for (const int i : {0, 1})
		{
			const int node = (e + i) % n;
			bases[e].bases[i].init(1, node, i, Eigen::RowVector2d(node, -2 * node));
		}
	}

	// All nodes in another order, and one of them twice.
	std::vector<int> nodes;
	for (int i = 0; i < n; ++i)
		nodes.push_back((n - 1 - i) ^ 1);
	nodes.push_back(3);

	std::vector<RowVectorNd> positions;
	const auto start = std::chrono::steady_clock::now();
	Access::rebuild_node_positions(bases, nodes, positions);
	const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

	REQUIRE(positions.size() == nodes.size());
	int wrong = 0;
	for (int i = 0; i < nodes.size(); ++i)
		wrong += positions[i].size() != 2 || positions[i](0) != nodes[i] || positions[i](1) != -2 * nodes[i];
	CHECK(wrong == 0);
	CHECK(seconds < 2); // a search for every node takes n^2 / 2 steps
}
