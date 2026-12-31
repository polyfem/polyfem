// Tests for bases and quadrature in small scenes.
#include "SmallScene.hpp"
#include "VarFormTestAccess.hpp"

#include <polyfem/assembler/ElementAssemblyValues.hpp>
#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/io/OutStatsData.hpp>
#include <polyfem/mesh/Mesh.hpp>
#include <polyfem/mesh/MeshData.hpp>
#include <polyfem/mesh/mesh3D/Mesh3D.hpp>
#include <polyfem/utils/Logger.hpp>

#include <spdlog/sinks/ostream_sink.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <map>
#include <set>
#include <sstream>

using namespace polyfem;
using namespace polyfem::test;

namespace
{
	using Cells = std::vector<std::vector<int>>;

	mesh::MeshData mesh_data(const Eigen::MatrixXd &vertices, const Cells &cells)
	{
		size_t width = 0;
		for (const auto &cell : cells)
			width = std::max(width, cell.size());
		Eigen::MatrixXi elements = Eigen::MatrixXi::Constant(cells.size(), width, -1);
		for (int i = 0; i < elements.rows(); ++i)
			for (int j = 0; j < cells[i].size(); ++j)
				elements(i, j) = cells[i][j];
		return mesh::MeshData(vertices, elements);
	}

	json scene_args(const json &materials)
	{
		json args = small_scene("", materials);
		args.erase("geometry");
		args["geometry"][0]["mesh"] = "";
		return args;
	}

	/// Collects the warnings of the logger, which State::init sets up.
	class LogCapture
	{
	public:
		LogCapture() : sink_(std::make_shared<spdlog::sinks::ostream_sink_mt>(stream_))
		{
			sink_->set_level(spdlog::level::warn);
			level_ = logger().level();
			logger().set_level(spdlog::level::warn);
			logger().sinks().push_back(sink_);
		}
		~LogCapture()
		{
			auto &sinks = logger().sinks();
			sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
			logger().set_level(level_);
		}
		std::string str() const { return stream_.str(); }

	private:
		std::ostringstream stream_;
		spdlog::sink_ptr sink_;
		spdlog::level::level_enum level_;
	};

	/// Solves on a mesh whose boundary has the id 1, optionally returns the warnings.
	SceneResult solve_on(const mesh::MeshData &data, const json &args, std::string *warnings = nullptr, const std::vector<int> &body_ids = {})
	{
		SceneResult result;
		result.state = std::make_unique<State>();
		result.state->init(args, true);
		auto mesh = mesh::Mesh::create(data);
		mesh->compute_boundary_ids([](const size_t, const std::vector<int> &, const RowVectorNd &, const bool is_boundary) { return is_boundary ? 1 : -1; });
		if (!body_ids.empty())
			mesh->set_body_ids(body_ids);
		result.state->variational_formulation->set_mesh(std::move(mesh));
		const LogCapture log;
		result.state->solve(result.solution);
		if (warnings)
			*warnings = log.str();
		return result;
	}

	/// Value of a discrete function at a point of an element (in the reference element, or in space for polygons).
	Eigen::RowVectorXd evaluate(const std::vector<basis::ElementBases> &bases, const int e, const Eigen::MatrixXd &uv, const Eigen::MatrixXd &nodal)
	{
		std::vector<assembler::AssemblyValues> values;
		bases[e].evaluate_bases(uv, values);
		Eigen::RowVectorXd result = Eigen::RowVectorXd::Zero(nodal.cols());
		for (int j = 0; j < values.size(); ++j)
			for (const auto &g : bases[e].bases[j].global())
				result += g.val * values[j].val(0) * nodal.row(g.index);
		return result;
	}

	/// Largest error of the solution at the quadrature points.
	double largest_error(const SceneResult &scene, const int components, const std::function<Eigen::RowVectorXd(const Eigen::RowVectorXd &)> &exact)
	{
		const auto debug = VarFormTestAccess::debug_data(*scene.state->variational_formulation);
		const Eigen::MatrixXd nodal = scene.nodal(components);
		double error = 0;
		for (int e = 0; e < debug.bases->size(); ++e)
		{
			quadrature::Quadrature quadrature;
			(*debug.bases)[e].compute_quadrature(quadrature);
			Eigen::MatrixXd points;
			(*debug.geometry_bases)[e].eval_geom_mapping(quadrature.points, points);
			for (int q = 0; q < points.rows(); q += 1 + points.rows() / 20)
				error = std::max(error, (evaluate(*debug.bases, e, quadrature.points.row(q), nodal) - exact(points.row(q))).cwiseAbs().maxCoeff());
		}
		return error;
	}

	/// A pentagon with a ring of quads or triangles and, if two_rings, a second ring of triangles.
	void pentagon_mesh(const bool triangles, const bool two_rings, const double scale, Eigen::MatrixXd &vertices, Cells &cells)
	{
		const int n_rings = two_rings ? 3 : 2;
		vertices.resize(5 * n_rings, 2);
		for (int r = 0; r < n_rings; ++r)
			for (int i = 0; i < 5; ++i)
			{
				const double angle = 2 * M_PI * i / 5 + 0.1 * r;
				vertices.row(5 * r + i) << scale * (0.4 + 0.4 * r) * std::cos(angle), scale * (0.45 + 0.4 * r) * std::sin(angle);
			}
		cells = {{0, 1, 2, 3, 4}};
		for (int r = 0; r + 1 < n_rings; ++r)
			for (int i = 0; i < 5; ++i)
			{
				const int a = 5 * r + i, b = 5 * r + (i + 1) % 5, c = 5 * (r + 1) + (i + 1) % 5, d = 5 * (r + 1) + i;
				if (triangles || r > 0)
				{
					cells.push_back({a, d, c});
					cells.push_back({a, c, b});
				}
				else
					cells.push_back({a, d, c, b});
			}
	}

	json laplace_args(const std::string &dirichlet, const std::string &rhs = "0")
	{
		json args = scene_args({{"type", "Laplacian"}});
		args["boundary_conditions"] = {{"rhs", rhs}, {"dirichlet_boundary", {{{"id", 1}, {"value", dirichlet}}}}};
		return args;
	}
} // namespace

TEST_CASE("Hexahedral Lagrange elements converge with order p + 1", "[bases][scene]")
{
	const auto map = [](const Eigen::Vector3d &x) -> Eigen::Vector3d {
		const double bump = 0.12 * std::sin(M_PI * x(0)) * std::sin(M_PI * x(1)) * std::sin(M_PI * x(2));
		return x + bump * Eigen::Vector3d(1, -1, 0.5);
	};
	TempDirectory directory;
	const int order = GENERATE(1, 2, 3);
	CAPTURE(order);

	double errors[2];
	for (const int i : {0, 1})
	{
		const int n = 2 << i;
		json args = small_scene(directory.write("hex.msh", grid_mesh(Cell::Hex, n, map)), {{"type", "Laplacian"}});
		args["space"]["discr_order"] = order;
		const std::string solution = "sin(2*x+0.3)*cos(1.5*y)*exp(0.5*z)";
		args["boundary_conditions"] = {{"rhs", "(-4-2.25+0.25)*" + solution}, {"dirichlet_boundary", {{{"id", "all"}, {"value", solution}}}}};
		args["output"]["reference"]["solution"] = solution;
		const SceneResult scene = run_scene(args);
		errors[i] = scene.state->variational_formulation->compute_errors(scene.solution).l2_err;
	}
	CAPTURE(errors[0], errors[1]);
	CHECK(std::log2(errors[0] / errors[1]) > order + 1 - 0.4);
}

#ifdef POLYFEM_WITH_CLIPPER
TEST_CASE("Polygons with harmonic bases reproduce linear functions", "[bases][polygon][scene]")
{
	const bool triangles = GENERATE(true, false);
	const int constraints = GENERATE(1, 2);
	const int order = GENERATE(1, 2);
	CAPTURE(triangles, constraints, order);
	Eigen::MatrixXd vertices;
	Cells cells;
	pentagon_mesh(triangles, false, 1, vertices, cells);

	json args = laplace_args("1+2*x-3*y");
	args["space"]["discr_order"] = order;
	args["space"]["advanced"]["integral_constraints"] = constraints;
	const SceneResult scalar = solve_on(mesh_data(vertices, cells), args);
	CHECK(largest_error(scalar, 1, [](const Eigen::RowVectorXd &x) { return Eigen::RowVectorXd::Constant(1, 1 + 2 * x(0) - 3 * x(1)); }) < 1e-7);

	args["materials"] = {{"type", "LinearElasticity"}, {"E", 10}, {"nu", 0.3}, {"rho", 1}};
	args["boundary_conditions"] = {{"rhs", {0, 0}}, {"dirichlet_boundary", {{{"id", 1}, {"value", {"0.1*x-0.2*y", "0.3*x+0.1*y"}}}}}};
	const SceneResult elastic = solve_on(mesh_data(vertices, cells), args);
	CHECK(largest_error(elastic, 2, [](const Eigen::RowVectorXd &x) { return Eigen::RowVector2d(0.1 * x(0) - 0.2 * x(1), 0.3 * x(0) + 0.1 * x(1)); }) < 1e-7);
}
#endif

#ifdef POLYFEM_WITH_CLIPPER
TEST_CASE("Polygons next to bodies of other materials", "[bases][polygon][scene]")
{
	const bool triangles = GENERATE(true, false);
	const int constraints = GENERATE(1, 2);
	CAPTURE(triangles, constraints);
	Eigen::MatrixXd vertices;
	Cells cells;
	pentagon_mesh(triangles, true, 1, vertices, cells);
	std::vector<int> bodies(cells.size(), 2);
	bodies[0] = 1;

	// The strain has no trace: the stress 2 mu strain is the same for every lambda.
	json args = laplace_args("0");
	args["space"]["advanced"]["integral_constraints"] = constraints;
	args["boundary_conditions"] = {{"rhs", {0, 0}}, {"dirichlet_boundary", {{{"id", 1}, {"value", {"0.1*x-0.2*y", "0.3*x-0.1*y"}}}}}};
	const auto materials = [](const json &lambda_1, const json &lambda_2) {
		return json::array({{{"id", 1}, {"type", "LinearElasticity"}, {"lambda", lambda_1}, {"mu", 4}}, {{"id", 2}, {"type", "LinearElasticity"}, {"lambda", lambda_2}, {"mu", 4}}});
	};
	const auto error = [&](const json &materials) {
		args["materials"] = materials;
		return largest_error(solve_on(mesh_data(vertices, cells), args, nullptr, bodies), 2, [](const Eigen::RowVectorXd &x) { return Eigen::RowVector2d(0.1 * x(0) - 0.2 * x(1), 0.3 * x(0) - 0.1 * x(1)); });
	};
	CHECK(error(materials(1, 1)) < 1e-7);
	if (constraints == 1)
		CHECK(error(materials(1, 20)) < 1e-7);
	else
	{
		CHECK_THROWS_WITH(error(materials(1, 20)), Catch::Matchers::ContainsSubstring("integral_constraints"));
		CHECK_THROWS_WITH(error(materials("1+x*x", "1+x*x")), Catch::Matchers::ContainsSubstring("integral_constraints"));
	}
}
#endif

#ifdef POLYFEM_WITH_CLIPPER
TEST_CASE("Polygons next to elements with constrained nodes reproduce linear functions", "[bases][polygon][scene]")
{
	// the ring next to the polygon has order 2, its outer nodes are constrained to the outer ring of order 1
	Eigen::MatrixXd vertices;
	Cells cells;
	pentagon_mesh(true, true, 1, vertices, cells);
	TempDirectory directory;
	const std::string orders = (directory.path() / "orders.txt").string();
	{
		std::ofstream file(orders);
		for (int e = 0; e < cells.size(); ++e)
			file << (e <= 10 ? 2 : 1) << "\n";
	}
	json args = laplace_args("1+2*x-3*y");
	args["space"]["discr_order"] = orders;
	const SceneResult scene = solve_on(mesh_data(vertices, cells), args);
	CHECK(largest_error(scene, 1, [](const Eigen::RowVectorXd &x) { return Eigen::RowVectorXd::Constant(1, 1 + 2 * x(0) - 3 * x(1)); }) < 1e-7);
}
#endif

#ifdef POLYFEM_WITH_CLIPPER
TEST_CASE("The harmonic bases do not depend on the unit of length", "[bases][polygon][scene]")
{
	Eigen::MatrixXd values[3];
	const double scales[3] = {1, 1e-2, 1e2};
	for (int i = 0; i < 3; ++i)
	{
		Eigen::MatrixXd vertices;
		Cells cells;
		pentagon_mesh(false, false, scales[i], vertices, cells);
		const std::string l = fmt::format("{:.17g}", scales[i]);
		json args = laplace_args("(x^2-y^2+0.5*x*y)/(" + l + "*" + l + ")");
		args["space"]["discr_order"] = 2;
		const SceneResult scene = solve_on(mesh_data(vertices, cells), args);
		const auto debug = VarFormTestAccess::debug_data(*scene.state->variational_formulation);
		values[i].resize(3, 1);
		for (int k = 0; k < 3; ++k)
			values[i].row(k) = evaluate(*debug.bases, 0, scales[i] * Eigen::RowVector2d(0.1 * k, 0.2 - 0.15 * k), scene.nodal(1));
	}
	CHECK((values[0] - values[1]).cwiseAbs().maxCoeff() < 1e-7);
	CHECK((values[0] - values[2]).cwiseAbs().maxCoeff() < 1e-7);
}
#endif

TEST_CASE("A mesh of polygons only", "[bases][polygon][scene]")
{
	// three pentagons around the origin
	Eigen::MatrixXd vertices(10, 2);
	vertices.row(9).setZero();
	for (int i = 0; i < 9; ++i)
		vertices.row(i) << std::cos(2 * M_PI * i / 9), std::sin(2 * M_PI * i / 9);
	const Cells cells = {{9, 0, 1, 2, 3}, {9, 3, 4, 5, 6}, {9, 6, 7, 8, 0}};

	json args = laplace_args("1+2*x-3*y");
	for (const std::string type : {"MeanValue", "Wachspress"})
	{
		CAPTURE(type);
		args["space"]["poly_basis_type"] = type;
		const SceneResult scene = solve_on(mesh_data(vertices, cells), args);
		CHECK(scene.solution.size() == 10);
		// the quadrature of the rational functions is not exact
		CHECK(largest_error(scene, 1, [](const Eigen::RowVectorXd &x) { return Eigen::RowVectorXd::Constant(1, 1 + 2 * x(0) - 3 * x(1)); }) < 1e-3);
	}
	args["space"]["poly_basis_type"] = "MFSHarmonic";
	CHECK_THROWS(solve_on(mesh_data(vertices, cells), args));
}

#ifdef POLYFEM_WITH_CLIPPER
TEST_CASE("Unsupported options for polygons are rejected", "[bases][polygon][scene]")
{
	Eigen::MatrixXd vertices;
	Cells cells;
	pentagon_mesh(true, false, 1, vertices, cells);

	json args = laplace_args("x");
	CHECK_NOTHROW(solve_on(mesh_data(vertices, cells), args));

	json quadratic = args;
	quadratic["space"]["discr_order"] = 2;
	for (const std::string type : {"MeanValue", "Wachspress"})
	{
		quadratic["space"]["poly_basis_type"] = type;
		CHECK_THROWS(solve_on(mesh_data(vertices, cells), quadratic));
	}

	json samples = args;
	samples["space"]["advanced"]["n_harmonic_samples"] = 3;
	CHECK_THROWS(solve_on(mesh_data(vertices, cells), samples));

	json nonlinear = args;
	nonlinear["materials"] = {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}, {"rho", 1}};
	nonlinear["boundary_conditions"] = {{"rhs", {0, 0}}, {"dirichlet_boundary", {{{"id", 1}, {"value", {0, 0}}}}}};
	CHECK_THROWS(solve_on(mesh_data(vertices, cells), nonlinear));

	// a polygon on the boundary, next to a triangle
	CHECK_THROWS(solve_on(mesh_data(vertices, {{0, 1, 2, 3, 4}, {0, 5, 6}, {0, 6, 1}}), args));
}
#endif

TEST_CASE("Spline bases need quads or hexahedra", "[bases][spline][scene]")
{
	json args = laplace_args("x");
	args["space"]["basis_type"] = "Spline";
	Eigen::MatrixXd v2(6, 2);
	v2 << 0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1;
	CHECK_NOTHROW(solve_on(mesh_data(v2, {{0, 1, 4, 3}, {1, 2, 5, 4}}), args));
	CHECK_THROWS(solve_on(mesh_data(v2, {{0, 1, 4, 3}, {1, 2, 4}}), args));

	Eigen::MatrixXd v3(4, 3);
	v3 << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
	CHECK_THROWS(solve_on(mesh_data(v3, {{0, 1, 2, 3}}), args));
}

TEST_CASE("Spline bases warn about ignored options", "[bases][spline][scene]")
{
	json args = laplace_args("x");
	args["space"]["basis_type"] = "Spline";
	args["space"]["discr_order"] = 3;
	Eigen::MatrixXd vertices(6, 2);
	vertices << 0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1;
	State state;
	state.init(args, true);
	auto mesh = mesh::Mesh::create(mesh_data(vertices, {{0, 1, 4, 3}, {1, 2, 5, 4}}));
	mesh->compute_boundary_ids([](const size_t, const std::vector<int> &, const RowVectorNd &, const bool is_boundary) { return is_boundary ? 1 : 2; });
	state.variational_formulation->set_mesh(std::move(mesh));

	const LogCapture log;
	VarFormTestAccess::prepare(*state.variational_formulation);
	CHECK_THAT(log.str(), Catch::Matchers::ContainsSubstring("discr_order"));
	CHECK_THAT(log.str(), Catch::Matchers::ContainsSubstring("1 interior"));
}

TEST_CASE("Discretization orders from lists and files", "[bases][scene]")
{
	Eigen::MatrixXd vertices(6, 2);
	vertices << 0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1;
	mesh::MeshData data = mesh_data(vertices, {{0, 1, 4}, {0, 4, 3}, {1, 2, 5}, {1, 5, 4}});
	data.body_ids = {1, 1, 2, 2};

	json args = laplace_args("x");
	{
		std::string warnings;
		args["space"]["discr_order"] = {{{"id", 1}, {"order", 2}}};
		CHECK(solve_on(data, args, &warnings).solution.size() == 6 + 4);
		CHECK_THAT(warnings, Catch::Matchers::ContainsSubstring("volume ids 2"));
	}
	{
		std::string warnings;
		args["space"]["discr_order"] = {{{"id", -1}, {"order", 1}}, {{"id", 1}, {"order", 2}}};
		CHECK_NOTHROW(solve_on(data, args, &warnings));
		CHECK_THAT(warnings, !Catch::Matchers::ContainsSubstring("volume ids"));
	}

	TempDirectory directory;
	const std::string path = (directory.path() / "orders.txt").string();
	std::ofstream(path) << "1\n1\n2\n";
	args["space"]["discr_order"] = path;
	CHECK_THROWS(solve_on(data, args));
	std::ofstream(path) << "1\n1\n2\n2\n";
	CHECK_NOTHROW(solve_on(data, args));
}

TEST_CASE("Orders of tetrahedra in meshes with prisms", "[bases][scene]")
{
	Eigen::MatrixXd vertices(7, 3);
	vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0.3, 0.3, 2;
	mesh::MeshData data = mesh_data(vertices, {{0, 1, 2, 3, 4, 5}, {3, 4, 5, 6}});
	data.body_ids = {1, 2};
	json args = laplace_args("x");
	args["space"]["discr_order"] = {{{"id", 1}, {"order", 2}}, {{"id", 2}, {"order", 1}}};
	{
		std::string warnings;
		const SceneResult scene = solve_on(data, args, &warnings);
		CHECK((*VarFormTestAccess::debug_data(*scene.state->variational_formulation).bases)[1].bases.size() == 10);
		CHECK_THAT(warnings, Catch::Matchers::ContainsSubstring("raised"));
	}
	{
		// a higher order is kept
		std::string warnings;
		args["space"]["discr_order"] = {{{"id", 1}, {"order", 2}}, {{"id", 2}, {"order", 3}}};
		const SceneResult scene = solve_on(data, args, &warnings);
		CHECK((*VarFormTestAccess::debug_data(*scene.state->variational_formulation).bases)[1].bases.size() == 20);
		CHECK_THAT(warnings, !Catch::Matchers::ContainsSubstring("raised"));
		CHECK(largest_error(scene, 1, [](const Eigen::RowVectorXd &x) { return x.head(1); }) < 1e-10);
	}
}

TEST_CASE("A priori p-refinement", "[bases][scene]")
{
	// a strip of triangles, one of them is almost flat
	const auto orders = [](const double scale, const json &discr_order, const bool quad) {
		Eigen::MatrixXd vertices(9, 2);
		vertices << 0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1, 0.5, 0.02, 3, 0, 3, 1;
		Cells cells = {{0, 1, 6}, {0, 6, 3}, {6, 1, 4}, {6, 4, 3}, {1, 2, 4}, {2, 5, 4}};
		if (quad)
			cells = {{0, 1, 6}, {0, 6, 3}, {6, 1, 4}, {6, 4, 3}, {1, 2, 5, 4}, {2, 7, 8, 5}};
		else
		{
			cells.push_back({2, 7, 8});
			cells.push_back({2, 8, 5});
		}
		mesh::MeshData data = mesh_data(scale * vertices, cells);
		data.body_ids.assign(cells.size(), 1);
		json args = laplace_args("x");
		args["space"]["use_p_ref"] = true;
		args["space"]["discr_order"] = discr_order;
		const SceneResult scene = solve_on(data, args);
		CHECK(largest_error(scene, 1, [](const Eigen::RowVectorXd &x) { return x.head(1); }) < 1e-9 * scale);
		std::vector<int> result;
		for (const auto &b : *VarFormTestAccess::debug_data(*scene.state->variational_formulation).bases)
			result.push_back(b.bases.size());
		return result;
	};

	const std::vector<int> expected = orders(1, 1, false);
	CHECK(expected[0] > 3);      // the flat triangle is refined
	CHECK(expected.back() == 3); // a good one is not
	CHECK(orders(1e-3, 1, false) == expected);
	CHECK(orders(1e3, 1, false) == expected);
	CHECK(orders(1, json::array({{{"id", 1}, {"order", 1}}}), false) == expected);

	const std::vector<int> with_quads = orders(1, 1, true);
	CHECK(with_quads[0] > 3);
	CHECK(with_quads[4] == 4);
}

TEST_CASE("A priori p-refinement is rejected for mixed formulations", "[bases][scene]")
{
	// with less than three triangles the pressure is not unique
	Eigen::MatrixXd vertices(5, 2);
	vertices << 0, 0, 1, 0, 1, 1, 0, 1, 0.5, 0.5;
	json args = scene_args({{"type", "Stokes"}, {"viscosity", 1}, {"velocity_space_id", 0}, {"pressure_space_id", 1}});
	args["space"]["discr_order"] = {{{"fe_space", 0}, {"order", 2}}, {{"fe_space", 1}, {"order", 1}}};
	args["boundary_conditions"] = {{"rhs", {0, 0}}, {"dirichlet_boundary", {{{"id", 1}, {"value", {0, 0}}}}}};
	const auto data = mesh_data(vertices, {{0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}});
	CHECK_NOTHROW(solve_on(data, args));
	args["space"]["use_p_ref"] = true;
	try
	{
		solve_on(data, args);
		FAIL("no error");
	}
	catch (const std::exception &e)
	{
		CHECK(std::string(e.what()).find("use_p_ref") != std::string::npos);
	}
}

TEST_CASE("A constant traction on a trapezoid gives the exact nodal forces", "[bases][scene]")
{
	// the face x = 0 is the trapezoid (0,0), (1,0), (1,1), (0,2) in y and z
	const Cell cell = GENERATE(Cell::Hex, Cell::Prism);
	const auto map = [](const Eigen::Vector3d &x) { return Eigen::Vector3d(x(0), x(1), x(2) * (2 - x(1))); };
	TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(cell, 1, map)), {{"type", "LinearElasticity"}, {"E", 10}, {"nu", 0.3}, {"rho", 1}});
	args["boundary_conditions"] = {{"rhs", {0, 0, 0}}, {"neumann_boundary", {{{"id", 1}, {"value", {0, 3, 0}}}}}, {"dirichlet_boundary", {{{"id", 3}, {"value", {0, 0, 0}}}}}};

	State state;
	state.init(args, true);
	state.load_mesh();
	auto &form = dynamic_cast<varform::ElasticVarForm &>(*state.variational_formulation);
	VarFormTestAccess::prepare(form);
	const auto data = VarFormTestAccess::elastic_form_data(form);
	Eigen::MatrixXd forces = Eigen::MatrixXd::Zero(data.space.n_bases * 3, 1);
	data.rhs_assembler->set_bc({}, {}, data.boundary_samples, data.boundary.local_neumann_boundary, forces);

	// area element of the bilinear map: 2 - y, times the bilinear functions; the integral of (2 - y) (1 - y) is 5/6, the one of (2 - y) y is 2/3
	double total = 0;
	std::set<int> visited;
	for (const auto &element : data.bases)
		for (const auto &b : element.bases)
		{
			const auto &g = b.global()[0];
			if (!visited.insert(g.index).second || std::abs(g.node(0)) > 1e-12)
				continue;
			const double expected = 3 * 0.5 * (g.node(1) < 0.5 ? 5. / 6 : 2. / 3);
			CHECK(forces(3 * g.index + 1) == Catch::Approx(expected).epsilon(1e-10));
			total += forces(3 * g.index + 1);
		}
	CHECK(total == Catch::Approx(3 * 1.5).epsilon(1e-10));
}

TEST_CASE("Neumann conditions use the length of curved edges", "[bases][scene]")
{
	// one triangle of order 2, the hypotenuse is a parabola through a point of the unit circle
	const double c = std::sqrt(0.5);
	Eigen::MatrixXd vertices(3, 2);
	vertices << 0, 0, 1, 0, 0, 1;
	mesh::MeshData mesh = mesh_data(vertices, {{0, 1, 2}});
	mesh.higher_order_nodes.resize(6, 2);
	mesh.higher_order_nodes << vertices, 0.5, 0, c, c, 0, 0.5;
	mesh.higher_order_connectivity = {{0, 1, 2, 3, 4, 5}};

	json args = scene_args({{"type", "LinearElasticity"}, {"E", 10}, {"nu", 0.3}, {"rho", 1}});
	args["space"]["discr_order"] = 2;
	args["space"]["advanced"]["n_boundary_samples"] = 20;
	args["boundary_conditions"] = {{"rhs", {0, 0}}, {"neumann_boundary", {{{"id", 1}, {"value", {3, 0}}}}}, {"dirichlet_boundary", {{{"id", 2}, {"value", {0, 0}}}}}};
	State state;
	state.init(args, true);
	auto runtime_mesh = mesh::Mesh::create(mesh);
	runtime_mesh->compute_boundary_ids([](const size_t, const std::vector<int> &, const RowVectorNd &p, const bool) { return p(0) > 0.1 && p(1) > 0.1 ? 1 : 2; });
	auto &form = dynamic_cast<varform::ElasticVarForm &>(*state.variational_formulation);
	form.set_mesh(std::move(runtime_mesh));
	VarFormTestAccess::prepare(form);
	const auto data = VarFormTestAccess::elastic_form_data(form);
	Eigen::MatrixXd forces = Eigen::MatrixXd::Zero(data.space.n_bases * 2, 1);
	data.rhs_assembler->set_bc({}, {}, data.boundary_samples, data.boundary.local_neumann_boundary, forces);

	// length of the parabola from a fine polyline
	const auto parabola = [&](const double t) -> Eigen::RowVector2d {
		return (1 - t) * (1 - 2 * t) * vertices.row(1) + 4 * t * (1 - t) * Eigen::RowVector2d(c, c) + t * (2 * t - 1) * vertices.row(2);
	};
	double length = 0;
	const int n = 20000;
	for (int i = 0; i < n; ++i)
		length += (parabola(double(i + 1) / n) - parabola(double(i) / n)).norm();

	double total = 0;
	for (int i = 0; i < forces.size(); i += 2)
		total += forces(i);
	CHECK(total == Catch::Approx(3 * length).epsilon(1e-6));
}

TEST_CASE("The geometry uses the rational weights of the mesh", "[bases][scene]")
{
	// quarter of a disk
	const double c = std::sqrt(0.5);
	Eigen::MatrixXd vertices(3, 2);
	vertices << 0, 0, 1, 0, 0, 1;
	mesh::MeshData mesh = mesh_data(vertices, {{0, 1, 2}});
	mesh.higher_order_nodes.resize(6, 2);
	mesh.higher_order_nodes << vertices, 0.5, 0, c, c, 0, 0.5;
	mesh.higher_order_connectivity = {{0, 1, 2, 3, 4, 5}};
	mesh.higher_order_weights = {{1, 1, 1, 1, (1 + c) / 2, 1}};

	json args = laplace_args("x");
	args["space"]["discr_order"] = 2;
	args["space"]["advanced"]["quadrature_order"] = 14;
	const SceneResult scene = solve_on(mesh, args);
	const auto debug = VarFormTestAccess::debug_data(*scene.state->variational_formulation);
	assembler::ElementAssemblyValues vals;
	vals.compute(0, false, (*debug.bases)[0], (*debug.geometry_bases)[0]);
	CHECK((vals.det.array() * vals.quadrature.weights.array()).sum() == Catch::Approx(M_PI / 4).epsilon(1e-7));
}

TEST_CASE("Polyhedra with harmonic bases", "[bases][polygon][scene]")
{
	// grid of unit cubes, one cell is flagged as a general polyhedron
	const auto grid = [](const int nx, const int n, const int polyhedron) {
		Eigen::MatrixXd vertices((nx + 1) * (n + 1) * (n + 1), 3);
		Cells cells;
		const auto id = [&](int x, int y, int z) { return z * (nx + 1) * (n + 1) + y * (nx + 1) + x; };
		for (int z = 0; z <= n; ++z)
			for (int y = 0; y <= n; ++y)
				for (int x = 0; x <= nx; ++x)
				{
					vertices.row(id(x, y, z)) << x, y, z;
					if (x < nx && y < n && z < n)
						cells.push_back({id(x, y, z), id(x + 1, y, z), id(x + 1, y + 1, z), id(x, y + 1, z), id(x, y, z + 1), id(x + 1, y, z + 1), id(x + 1, y + 1, z + 1), id(x, y + 1, z + 1)});
				}
		mesh::MeshData data = mesh_data(vertices, cells);

		const auto hexes = mesh::Mesh::create(data);
		const auto &m = dynamic_cast<const mesh::Mesh3D &>(*hexes);
		data.faces.resize(m.n_faces());
		for (int f = 0; f < m.n_faces(); ++f)
			for (int j = 0; j < 4; ++j)
				data.faces[f].push_back(m.face_vertex(f, j));
		data.cell_faces.resize(cells.size());
		data.cell_face_orientations.resize(cells.size());
		data.cell_kernel_points.resize(cells.size(), 3);
		for (int c = 0; c < cells.size(); ++c)
		{
			for (int j = 0; j < 6; ++j)
			{
				data.cell_faces[c].push_back(m.cell_face(c, j));
				data.cell_face_orientations[c].push_back(m.cell_face_orientation(c, j));
			}
			data.cell_kernel_points.row(c) = m.kernel(c);
			data.cell_is_hex.push_back(c != polyhedron);
		}
		return data;
	};
	const auto linear = [](const Eigen::RowVectorXd &x) { return Eigen::RowVectorXd::Constant(1, 1 + 2 * x(0) - 3 * x(1) + x(2)); };

	json args = laplace_args("1+2*x-3*y+z");
	args["space"]["advanced"]["integral_constraints"] = 1;
	CHECK(largest_error(solve_on(grid(3, 3, 13), args), 1, linear) < 1e-7);

	// on the boundary
	CHECK_THROWS_WITH(solve_on(grid(2, 1, 1), args), Catch::Matchers::ContainsSubstring("polyhedron"));
}
