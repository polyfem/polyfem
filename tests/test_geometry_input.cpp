// Tests for geometry entries, selections, obstacles and collision surfaces.
#include "SmallScene.hpp"
#include "VarFormTestAccess.hpp"

#include <polyfem/basis/LagrangeBasis2d.hpp>
#include <polyfem/basis/LagrangeBasis3d.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/mesh/GeometryLoader.hpp>
#include <polyfem/mesh/MeshData.hpp>
#include <polyfem/mesh/mesh2D/Mesh2D.hpp>
#include <polyfem/mesh/mesh3D/Mesh3D.hpp>
#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Selection.hpp>

#include <igl/PI.h>
#include <igl/boundary_facets.h>
#include <igl/doublearea.h>
#include <igl/euler_characteristic.h>
#include <igl/is_edge_manifold.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <vector>

using namespace polyfem;
using namespace polyfem::mesh;
using namespace polyfem::test;
using Catch::Matchers::ContainsSubstring;

namespace
{
	const json neo_hookean = {{"type", "NeoHookean"}, {"E", 1e6}, {"nu", 0.3}, {"rho", 1000}};

	json to_list(const Eigen::VectorXd &v)
	{
		return std::vector<double>(v.data(), v.data() + v.size());
	}

	/// Rest positions of the nodes of the body.
	Eigen::MatrixXd rest_nodes(const State &state)
	{
		const VarFormDebugData debug = VarFormTestAccess::debug_data(*state.variational_formulation);
		const int dim = debug.mesh->dimension();
		Eigen::MatrixXd nodes = Eigen::MatrixXd::Zero(debug.n_bases - debug.n_obstacle_vertices, dim);
		for (const auto &element : *debug.bases)
			for (const auto &basis : element.bases)
				for (const auto &global : basis.global())
					nodes.row(global.index) = global.node.head(dim);
		return nodes;
	}

	/// The unit square or cube in free fall onto an obstacle: 0.88 length units in 0.4 time units without contact.
	json falling_body(const std::string &mesh, const json &obstacle, const Eigen::VectorXd &up)
	{
		json args = small_scene(mesh, neo_hookean);
		args["geometry"] = json::array({args["geometry"], obstacle});
		args["contact"] = {{"enabled", true}, {"dhat", 1e-2}};
		args["boundary_conditions"]["rhs"] = to_list(9.81 * up);
		args["time"] = {{"tend", 0.4}, {"dt", 0.05}};
		args["output"]["advanced"]["save_time_sequence"] = false;
		return args;
	}

	State &prepare_scene(State &state, const json &args)
	{
		state.init(args, true);
		state.load_mesh();
		VarFormTestAccess::prepare(*state.variational_formulation);
		return state;
	}

	/// A geometry entry with all the defaults.
	json geometry_entry(const std::string &mesh, const json &changes = json::object())
	{
		json entry = {
			{"type", "mesh"},
			{"mesh", mesh},
			{"enabled", true},
			{"is_obstacle", false},
			{"unit", ""},
			{"extract", "volume"},
			{"n_refs", 0},
			{"advanced", {{"normalize_mesh", false}, {"refinement_location", 0.5}, {"min_component", -1}, {"force_linear_geometry", false}}},
			{"transformation",
			 {{"dimensions", json::array()}, {"scale", json::array()}, {"rotation", json::array()}, {"rotation_mode", "xyz"}, {"translation", json::array()}}},
			{"curve_selection", nullptr},
			{"volume_selection", {{"id_offset", 0}}}};
		entry.merge_patch(changes);
		return entry;
	}

	json transformation(const json &changes)
	{
		json transform = geometry_entry("")["transformation"];
		transform.merge_patch(changes);
		return transform;
	}

	struct AffineMap
	{
		MatrixNd A;
		VectorNd b;
	};

	AffineMap affine_map(const json &changes, const Eigen::VectorXd &mesh_dimensions)
	{
		AffineMap map;
		GeometryLoader::construct_affine_transformation(1, transformation(changes), mesh_dimensions, map.A, map.b);
		return map;
	}

	Eigen::Vector3d map_coordinates(const Eigen::Vector3d &p, const double shift, const double scale)
	{
		return scale * p + shift * Eigen::Vector3d(1, 0, 0);
	}
} // namespace

TEST_CASE("bodies stay above plane and ground obstacles", "[geometry_input][contact]")
{
	const TempDirectory dir;
	const int dim = GENERATE(2, 3);
	const bool is_tilted = GENERATE(false, true);
	CAPTURE(dim, is_tilted);

	const double height = -0.1;
	Eigen::VectorXd up = Eigen::VectorXd::Unit(dim, 1);
	json obstacle = {{"type", "ground"}, {"height", height}, {"is_obstacle", true}};
	if (is_tilted)
	{
		// The point is far from the body: only the plane matters.
		up(0) = 0.6;
		up(1) = 0.8;
		const Eigen::Vector2d point = height * up.head(2) + 7 * Eigen::Vector2d(-0.8, 0.6);
		// The normal does not have to be a unit vector.
		obstacle = {{"type", "plane"}, {"point", {point(0), point(1)}}, {"normal", {1.2, 1.6}}, {"is_obstacle", true}};
		if (dim == 3)
		{
			obstacle["point"].push_back(4);
			obstacle["normal"].push_back(0);
		}
	}

	const std::string mesh = dir.write("body.msh", grid_mesh(dim == 2 ? Cell::Triangle : Cell::Tet, 1));
	const SceneResult result = run_scene(falling_body(mesh, obstacle, up));

	const Eigen::MatrixXd rest = rest_nodes(*result.state);
	const Eigen::MatrixXd displacement = result.nodal(dim).topRows(rest.rows());
	const double mean_fall = -(displacement * up).mean();
	const double lowest = ((rest + displacement) * up).minCoeff();
	CHECK(mean_fall > 0.05);
	CHECK(lowest > height);
	CHECK(lowest < height + 0.02);
}

TEST_CASE("contact with planes reports unsupported inputs", "[geometry_input][contact]")
{
	const TempDirectory dir;
	const std::string square = dir.write("square.msh", grid_mesh(Cell::Triangle, 1));
	const std::string cube = dir.write("cube.msh", grid_mesh(Cell::Tet, 1));

	const int dim = GENERATE(2, 3);
	CAPTURE(dim);
	json args = falling_body(
		dim == 2 ? square : cube, {{"type", "ground"}, {"height", -0.1}, {"is_obstacle", true}}, Eigen::VectorXd::Unit(dim, 1));

	SECTION("body behind the plane")
	{
		args["geometry"][1]["height"] = 1.5;
		REQUIRE_THROWS_WITH(run_scene(args), ContainsSubstring("not on the side of the normal"));
	}
	SECTION("contact formulation without planes")
	{
		if (dim == 3)
		{
			args["contact"]["use_gcp_formulation"] = true;
			REQUIRE_THROWS_WITH(run_scene(args), ContainsSubstring("do not support plane and ground obstacles"));
		}
	}
	SECTION("number of entries")
	{
		args["geometry"][1] = {{"type", "plane"}, {"point", json::array({0, 0, 0})}, {"normal", json::array({0, 1})}, {"is_obstacle", true}};
		REQUIRE_THROWS_WITH(run_scene(args), ContainsSubstring("one entry per dimension"));
	}
	SECTION("zero normal")
	{
		args["geometry"][1] = {{"type", "plane"}, {"point", to_list(Eigen::VectorXd::Zero(dim))}, {"normal", to_list(Eigen::VectorXd::Zero(dim))}, {"is_obstacle", true}};
		REQUIRE_THROWS_WITH(run_scene(args), ContainsSubstring("\"normal\" is zero"));
	}
}

TEST_CASE("the vertices of the mesh of a plane lie on the plane", "[geometry_input][obstacle]")
{
	const Eigen::VectorXd point = Eigen::Vector3d(1, 2, 3), normal = Eigen::Vector3d(1, -2, 0.5).normalized();
	for (const int dim : {2, 3})
	{
		CAPTURE(dim);
		const VectorNd n = normal.head(dim).normalized();
		const Obstacle::Plane plane(point.head(dim), n);
		const Eigen::MatrixXd &V = plane.vis_v();
		CHECK((V * n - Eigen::VectorXd::Constant(V.rows(), n.dot(point.head(dim)))).lpNorm<Eigen::Infinity>() < 1e-12);
		CHECK((V.colwise().mean().transpose() - point.head(dim)).norm() < 1e-12);

		// Ten segments of length 1, or 10 x 10 squares of area 1
		if (dim == 2)
		{
			double length = 0;
			for (int e = 0; e < plane.vis_e().rows(); ++e)
				length += (V.row(plane.vis_e()(e, 0)) - V.row(plane.vis_e()(e, 1))).norm();
			CHECK(length == Catch::Approx(10));
		}
		else
		{
			Eigen::VectorXd double_area;
			igl::doublearea(V, plane.vis_f(), double_area);
			CHECK(double_area.minCoeff() == Catch::Approx(1));
			CHECK(double_area.sum() / 2 == Catch::Approx(100));
		}
	}
}

TEST_CASE("the collision surface is closed and oriented for every cell type and order", "[geometry_input][contact]")
{
	const TempDirectory dir;
	const std::string cells = GENERATE("tet", "hex", "serendipity hex", "prism", "pyramid");
	const int order = GENERATE(1, 2, 3);
	const bool is_sampled = GENERATE(false, true);
	CAPTURE(cells, order, is_sampled);

	if ((cells == "serendipity hex" && order != 2) || (cells == "pyramid" && order > 2))
		return;
	// The node positions of cubic hexahedra do not match their bases.
	if (cells == "hex" && order == 3)
		return;

	const std::string mesh_path = (dir.path() / "cube.msh").string();
	if (cells == "pyramid")
	{
		// One pyramid per face of the cube, with the apex at the center
		std::ofstream(mesh_path) << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n9\n"
									"1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n5 0 0 1\n6 1 0 1\n7 1 1 1\n8 0 1 1\n9 0.5 0.5 0.5\n"
									"$EndNodes\n$Elements\n6\n"
									"1 7 2 1 1 1 2 3 4 9\n2 7 2 1 1 5 8 7 6 9\n3 7 2 1 1 1 5 6 2 9\n"
									"4 7 2 1 1 2 6 7 3 9\n5 7 2 1 1 3 7 8 4 9\n6 7 2 1 1 4 8 5 1 9\n$EndElements\n";
	}
	else
		write_msh(mesh_path, grid_mesh(cells == "tet" ? Cell::Tet : (cells == "prism" ? Cell::Prism : Cell::Hex), 2));

	json args = small_scene(mesh_path, neo_hookean);
	args["space"] = {{"discr_order", order}};
	if (cells == "serendipity hex")
		args["space"]["basis_type"] = "Serendipity";
	args["contact"] = {{"enabled", true}, {"dhat", 1e-3}};
	if (is_sampled)
		args["contact"]["collision_mesh"] = {{"enabled", true}, {"tessellation_type", "max_order"}};
	State state;
	prepare_scene(state, args);

	const io::OutputSpace output = state.variational_formulation->output_space();
	REQUIRE(output.collision_mesh != nullptr);
	const Eigen::MatrixXd V = output.collision_mesh->rest_positions();
	const Eigen::MatrixXi F = output.collision_mesh->faces();
	REQUIRE(F.rows() > 0);

	Eigen::MatrixXi open_edges;
	igl::boundary_facets(F, open_edges);
	CHECK(open_edges.rows() == 0);
	CHECK(igl::is_edge_manifold(F));
	CHECK(igl::euler_characteristic(F) == 2);

	Eigen::VectorXd double_area;
	igl::doublearea(V, F, double_area);
	CHECK(double_area.minCoeff() > 0);
	CHECK(double_area.sum() / 2 == Catch::Approx(6));

	int n_inverted = 0;
	for (int f = 0; f < F.rows(); ++f)
	{
		const Eigen::RowVector3d a = V.row(F(f, 0)), b = V.row(F(f, 1)), c = V.row(F(f, 2));
		n_inverted += (b - a).cross(c - a).dot(a - Eigen::RowVector3d::Constant(0.5)) <= 0;
	}
	CHECK(n_inverted == 0);

	// The surface follows a linear displacement exactly.
	Eigen::Matrix3d A;
	A << 0.1, 0.2, -0.1, 0.05, -0.2, 0.3, 0.15, 0.1, 0.25;
	const Eigen::MatrixXd displaced = output.collision_mesh->displace_vertices(rest_nodes(state) * A.transpose());
	CHECK((displaced - V - V * A.transpose()).lpNorm<Eigen::Infinity>() < 1e-10);
}

TEST_CASE("quadratic hexahedra do not fall through an obstacle", "[geometry_input][contact]")
{
	const TempDirectory dir;
	const std::string basis_type = GENERATE("Lagrange", "Serendipity");
	CAPTURE(basis_type);

	std::ofstream(dir.path() / "floor.obj") << "v -5 -0.1 -5\nv 5 -0.1 -5\nv 5 -0.1 5\nv -5 -0.1 5\nf 1 4 3\nf 1 3 2\n";
	json args = falling_body(
		dir.write("cube.msh", grid_mesh(Cell::Hex, 1)),
		{{"mesh", (dir.path() / "floor.obj").string()}, {"is_obstacle", true}},
		Eigen::Vector3d(0, 1, 0));
	args["space"] = {{"discr_order", 2}, {"basis_type", basis_type}};
	const SceneResult result = run_scene(args);

	const Eigen::MatrixXd rest = rest_nodes(*result.state);
	const Eigen::MatrixXd displacement = result.nodal(3).topRows(rest.rows());
	const double lowest = (rest + displacement).col(1).minCoeff();
	CHECK(displacement.col(1).mean() < -0.05);
	CHECK(lowest > -0.1);
	CHECK(lowest < -0.08);
}

TEST_CASE("tractions on skewed hexahedra integrate the load over the deformed face", "[geometry_input][boundary_sampler]")
{
	// Prism over the trapezoid (0,0), (2,0), (1,1), (0,1): area 3/2, integral of x 7/6, integral of y 2/3.
	const TempDirectory dir;
	const auto map = [](const Eigen::Vector3d &p) { return Eigen::Vector3d(p.x() * (2 - p.y()), p.y(), p.z()); };
	json args = small_scene(dir.write("trapezoid.msh", grid_mesh(Cell::Hex, 1, map)), {{"type", "LinearElasticity"}, {"E", 1}, {"nu", 0.3}});
	args["boundary_conditions"]["neumann_boundary"] = {{{"id", 6}, {"value", {"x", "y", "1"}}}};
	State state;
	prepare_scene(state, args);

	auto &form = dynamic_cast<varform::ElasticVarForm &>(*state.variational_formulation);
	const ElasticFormDebugData data = VarFormTestAccess::elastic_form_data(form);
	Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(data.rhs.rows(), data.rhs.cols());
	data.rhs_assembler->set_bc(
		data.boundary.local_boundary, data.boundary.boundary_nodes, data.boundary_samples,
		data.boundary.local_neumann_boundary, rhs, Eigen::MatrixXd(), 1);

	// The bases sum to one: the entries sum to the integral of the traction.
	Eigen::Vector3d total = Eigen::Vector3d::Zero();
	for (int i = 0; i < rhs.size(); ++i)
		total(i % 3) += rhs(i);
	const double sign = total.z() < 0 ? -1 : 1;
	CHECK(sign * total.x() == Catch::Approx(7. / 6));
	CHECK(sign * total.y() == Catch::Approx(2. / 3));
	CHECK(sign * total.z() == Catch::Approx(3. / 2));
}

TEST_CASE("transformations follow the documentation", "[geometry_input][transformation]")
{
	const Eigen::VectorXd size2 = Eigen::Vector2d(2, 4), size3 = Eigen::Vector3d(2, 4, 5);
	const auto rotation = [](const double degrees, const Eigen::Vector3d &axis) {
		return Eigen::Matrix3d(Eigen::AngleAxisd(degrees * igl::PI / 180, axis.normalized()));
	};
	const auto is_near = [](const Eigen::MatrixXd &a, const Eigen::MatrixXd &b) { return (a - b).lpNorm<Eigen::Infinity>() < 1e-12; };

	SECTION("a list with one angle in 2D")
	{
		Eigen::Matrix2d expected;
		expected << 0, -1, 1, 0;
		CHECK(is_near(affine_map({{"rotation", {90}}}, size2).A, expected));
		CHECK(is_near(affine_map({{"rotation", 90}}, size2).A, expected));
		CHECK(is_near(affine_map(json::object(), size2).A, Eigen::Matrix2d::Identity()));
		REQUIRE_THROWS_WITH(affine_map({{"rotation", {90, 0, 0}}}, size2), ContainsSubstring("2D rotation"));
	}
	SECTION("scale and dimensions need all the entries")
	{
		CHECK(is_near(affine_map({{"scale", 2}}, size3).A, 2 * Eigen::Matrix3d::Identity()));
		CHECK(is_near(affine_map({{"dimensions", {4, 4, 5}}}, size3).A, Eigen::Vector3d(2, 1, 1).asDiagonal().toDenseMatrix()));
		// The third entry of a 3D input is ignored in 2D.
		CHECK(is_near(affine_map({{"scale", {2, 3, 1}}}, size2).A, Eigen::Vector2d(2, 3).asDiagonal().toDenseMatrix()));

		REQUIRE_THROWS_WITH(affine_map({{"scale", {2}}}, size3), ContainsSubstring("one entry per dimension"));
		REQUIRE_THROWS_WITH(affine_map({{"scale", {2, 2}}}, size3), ContainsSubstring("one entry per dimension"));
		REQUIRE_THROWS_WITH(affine_map({{"dimensions", {2, 1}}}, size3), ContainsSubstring("one entry per dimension"));
		REQUIRE_THROWS_WITH(affine_map({{"dimensions", 2}}, size3), ContainsSubstring("one entry per dimension"));
	}
	SECTION("order of the rotation arguments")
	{
		const Eigen::Vector3d axis(1, 2, 3);
		CHECK(is_near(affine_map({{"rotation_mode", "axis_angle"}, {"rotation", {40, 1, 2, 3}}}, size3).A, rotation(40, axis)));
		const Eigen::Quaterniond q(rotation(40, axis));
		CHECK(is_near(affine_map({{"rotation_mode", "quaternion"}, {"rotation", {q.x(), q.y(), q.z(), q.w()}}}, size3).A, rotation(40, axis)));
		const Eigen::Vector3d v = 40 * axis.normalized();
		CHECK(is_near(affine_map({{"rotation_mode", "rotation_vector"}, {"rotation", {v.x(), v.y(), v.z()}}}, size3).A, rotation(40, axis)));

		const Eigen::Matrix3d Rx = rotation(10, Eigen::Vector3d::UnitX()), Ry = rotation(20, Eigen::Vector3d::UnitY()), Rz = rotation(30, Eigen::Vector3d::UnitZ());
		CHECK(is_near(affine_map({{"rotation", {10, 20, 30}}}, size3).A, Rz * Ry * Rx));
		CHECK(is_near(affine_map({{"rotation_mode", "zyx"}, {"rotation", {10, 20, 30}}}, size3).A, Rx * Ry * Rz));
		CHECK(is_near(affine_map({{"rotation_mode", "y"}, {"rotation", 20}}, size3).A, Ry));
		CHECK(is_near(affine_map({{"rotation_mode", "y"}, {"rotation", {20}}}, size3).A, Ry));
		// The angle about z can be missing if it is not used.
		CHECK(is_near(affine_map({{"rotation_mode", "xy"}, {"rotation", {10, 20}}}, size3).A, Ry * Rx));
		CHECK(is_near(affine_map({{"rotation_mode", "xyx"}, {"rotation", {10, 20}}}, size3).A, Rx * Ry * Rx));
	}
	SECTION("wrong modes and sizes")
	{
		for (const std::string mode : {"euler", "", "xyw", "w"})
		{
			CAPTURE(mode);
			REQUIRE_THROWS_WITH(affine_map({{"rotation_mode", mode}, {"rotation", {10, 20, 30}}}, size3), ContainsSubstring("Unknown rotation_mode"));
		}
		REQUIRE_THROWS_WITH(affine_map({{"rotation", 90}}, size3), ContainsSubstring("single angle"));
		REQUIRE_THROWS_WITH(affine_map({{"rotation", {10, 20}}}, size3), ContainsSubstring("needs 3 entries"));
		REQUIRE_THROWS_WITH(affine_map({{"rotation_mode", "xz"}, {"rotation", {10, 20}}}, size3), ContainsSubstring("needs 3 entries"));
		REQUIRE_THROWS_WITH(affine_map({{"rotation", {10, 20, 30, 40}}}, size3), ContainsSubstring("needs 3 entries"));
		REQUIRE_THROWS_WITH(affine_map({{"rotation_mode", "axis_angle"}, {"rotation", {10, 20, 30}}}, size3), ContainsSubstring("needs 4 entries"));
		REQUIRE_THROWS_WITH(affine_map({{"rotation_mode", "quaternion"}, {"rotation", {10, 20, 30}}}, size3), ContainsSubstring("needs 4 entries"));
		REQUIRE_THROWS_WITH(affine_map({{"rotation_mode", "rotation_vector"}, {"rotation", {1, 0, 0, 90}}}, size3), ContainsSubstring("needs 3 entries"));
	}
}

TEST_CASE("selections check the dimension of their points", "[geometry_input][selection]")
{
	const io::FileSystemIO resources(".");
	const int dim = GENERATE(2, 3);
	CAPTURE(dim);
	const utils::Selection::BBox bbox = {{RowVectorNd::Zero(dim), RowVectorNd::Constant(dim, 2)}};
	const auto build = [&](json selection, const bool relative) {
		selection["id"] = 4;
		selection["relative"] = relative;
		return utils::Selection::build(selection, bbox, resources);
	};

	const json right = std::vector<double>(dim, 0.5), wrong = std::vector<double>(5 - dim, 0.5);
	const json right_max = std::vector<double>(dim, 1.5), wrong_max = std::vector<double>(5 - dim, 1.5);
	for (const bool relative : {false, true})
	{
		CAPTURE(relative);
		CHECK_NOTHROW(build({{"box", {right, right_max}}}, relative));
		CHECK_NOTHROW(build({{"center", right}, {"radius", 1.}}, relative));
		CHECK_NOTHROW(build({{"p1", right}, {"p2", right_max}, {"radius", 1.}}, relative));
		CHECK_NOTHROW(build({{"axis", dim == 2 ? "-y" : "-z"}, {"position", 0.5}}, relative));
		CHECK_NOTHROW(build({{"normal", right}, {"point", right}}, relative));

		REQUIRE_THROWS_WITH(build({{"box", {wrong, wrong_max}}}, relative), ContainsSubstring("\"box\" has"));
		REQUIRE_THROWS_WITH(build({{"box", {right, wrong_max}}}, relative), ContainsSubstring("\"box\" has"));
		REQUIRE_THROWS_WITH(build({{"center", wrong}, {"radius", 1.}}, relative), ContainsSubstring("\"center\" has"));
		REQUIRE_THROWS_WITH(build({{"p1", wrong}, {"p2", right_max}, {"radius", 1.}}, relative), ContainsSubstring("\"p1\" has"));
		REQUIRE_THROWS_WITH(build({{"p1", right}, {"p2", wrong_max}, {"radius", 1.}}, relative), ContainsSubstring("\"p2\" has"));
		REQUIRE_THROWS_WITH(build({{"normal", wrong}, {"point", right}}, relative), ContainsSubstring("\"normal\" has"));
		REQUIRE_THROWS_WITH(build({{"normal", right}, {"point", wrong}}, relative), ContainsSubstring("\"point\" has"));
		for (const json &axis : {json(dim == 2 ? "z" : "w"), json(0), json(dim + 1), json("")})
			REQUIRE_THROWS_WITH(build({{"axis", axis}, {"position", 0.5}}, relative), ContainsSubstring("\"axis\" is not an axis"));
	}
}

TEST_CASE("box side selections have a default threshold for each dimension", "[geometry_input][selection]")
{
	const io::FileSystemIO resources(".");
	const auto selects = [&](const int dim, const double distance) {
		const utils::Selection::BBox bbox = {{RowVectorNd::Zero(dim), RowVectorNd::Constant(dim, 1)}};
		const auto selection = utils::Selection::build({{"threshold", -1}, {"id_offset", 0}}, bbox, resources);
		RowVectorNd p = RowVectorNd::Constant(dim, 0.5);
		p(0) = distance;
		return selection->id(0, {}, p) == 1;
	};
	CHECK(selects(3, 5e-3));
	CHECK_FALSE(selects(3, 2e-2));
	CHECK(selects(2, 5e-8));
	CHECK_FALSE(selects(2, 5e-3));
}

TEST_CASE("file selections", "[geometry_input][selection]")
{
	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const utils::Selection::BBox bbox = {{RowVectorNd::Zero(3), RowVectorNd::Ones(3)}};
	const RowVectorNd p = RowVectorNd::Zero(3);
	const std::string by_vertices = (dir.path() / "vertices.txt").string(), by_index = (dir.path() / "index.txt").string();
	std::ofstream(by_vertices) << "7 3 1 2\n8 5 4 2\n9 2 3 1\n";
	std::ofstream(by_index) << "5\n6\n";

	// The three ways to name the file
	for (const json &input : {json(by_vertices), json{{"file", by_vertices}}, json{{"id", by_vertices}, {"id_offset", 0}}})
	{
		CAPTURE(input.dump());
		const auto selection = utils::Selection::build_selections(input, bbox, resources).front();
		REQUIRE(selection->inside(0, {1, 2, 3}, p));
		CHECK(selection->id(0, {1, 2, 3}, p) == 7); // not 9: the first row counts
		REQUIRE(selection->inside(1, {2, 4, 5}, p));
		CHECK(selection->id(1, {2, 4, 5}, p) == 8);
		CHECK_FALSE(selection->inside(2, {1, 2, 4}, p));
	}

	const auto offset = utils::Selection::build({{"id", by_vertices}, {"id_offset", 100}}, bbox, resources);
	CHECK(offset->id(0, {1, 2, 3}, p) == 107);

	const auto indexed = utils::Selection::build({{"file", by_index}}, bbox, resources);
	REQUIRE(indexed->inside(1, {1, 2, 4}, p));
	CHECK(indexed->id(1, {1, 2, 4}, p) == 6);
	REQUIRE_THROWS_WITH(indexed->id(2, {1, 2, 4}, p), ContainsSubstring("has 2 IDs, but none for primitive 2"));
}

TEST_CASE("geometry entries with the keys of another type", "[geometry_input]")
{
	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const GeometryLoader loader(Units(), resources);
	const std::string mesh = dir.write("square.msh", grid_mesh(Cell::Triangle, 1));

	json entry = geometry_entry(mesh, {{"array", {{"offset", 2}, {"size", {3, 2}}, {"relative", false}}}});
	CHECK(loader.load_fem(json::array({entry}))->n_elements() == 12);
	entry["is_obstacle"] = true;
	CHECK(loader.load_obstacles(json::array({entry}), {}, {}, 2).n_vertices() == 24);

	const auto load = [&](const json &keys) {
		json obstacle = geometry_entry(mesh, {{"is_obstacle", true}});
		obstacle.erase("mesh");
		obstacle.update(keys);
		return loader.load_obstacles(json::array({obstacle}), {}, {}, 2);
	};
	REQUIRE_THROWS_WITH(load({{"height", 0}}), ContainsSubstring("needs \"type\": \"ground\""));
	REQUIRE_THROWS_WITH(load({{"point", {0, 0}}, {"normal", {0, 1}}}), ContainsSubstring("needs \"type\": \"plane\""));
	REQUIRE_THROWS_WITH(load({{"mesh_sequence", {mesh}}, {"fps", 1}}), ContainsSubstring("needs \"type\": \"mesh_sequence\""));
}

TEST_CASE("merging many meshes keeps their order", "[geometry_input]")
{
	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const GeometryLoader loader(Units(), resources);
	const std::vector<Cell> cells = GENERATE(
		std::vector<Cell>{Cell::Triangle, Cell::Quad}, std::vector<Cell>{Cell::Tet}, std::vector<Cell>{Cell::Hex, Cell::Tet});

	// Seven different meshes with their own body and boundary ids.
	json geometry = json::array();
	for (int i = 0; i < 7; ++i)
	{
		const Cell cell = cells[i % cells.size()];
		const auto map = [i](const Eigen::Vector3d &p) { return map_coordinates(p, 2 * i, 1 + 0.1 * i); };
		const auto body = [i](const Eigen::Vector3d &center) { return 10 * i + (center.x() < 0.5 ? 1 : 2); };
		geometry.push_back(geometry_entry(
			dir.write("mesh" + std::to_string(i) + ".msh", grid_mesh(cell, 1 + i % 3, map, body)),
			{{"surface_selection", 100 + i}}));
	}

	const MeshData merged = loader.load_fem(geometry)->to_mesh_data();
	const auto one_by_one = loader.load_fem_entry(geometry[0]);
	for (int i = 1; i < geometry.size(); ++i)
		one_by_one->append(loader.load_fem_entry(geometry[i]));
	const MeshData expected = one_by_one->to_mesh_data();

	CHECK(merged.vertices == expected.vertices);
	CHECK(merged.elements == expected.elements);
	CHECK(merged.body_ids == expected.body_ids);
	CHECK(merged.boundary_elements == expected.boundary_elements);
	CHECK(merged.boundary_ids == expected.boundary_ids);
	CHECK(merged.faces == expected.faces);
	CHECK(merged.cell_faces == expected.cell_faces);
	CHECK(merged.cell_face_orientations == expected.cell_face_orientations);
}

TEST_CASE("meshes of different dimensions cannot be combined", "[geometry_input]")
{
	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const GeometryLoader loader(Units(), resources);
	const json square = geometry_entry(dir.write("square.msh", grid_mesh(Cell::Triangle, 1)));
	const json cube = geometry_entry(dir.write("cube.msh", grid_mesh(Cell::Tet, 1)));
	REQUIRE_THROWS_WITH(loader.load_fem(json::array({square, cube})), ContainsSubstring("cube.msh is a 3D mesh"));
	REQUIRE_THROWS_WITH(loader.load_fem(json::array({cube, square})), ContainsSubstring("square.msh is a 2D mesh"));
}

TEST_CASE("simulated meshes cannot be mirrored", "[geometry_input][transformation]")
{
	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const GeometryLoader loader(Units(), resources);
	const std::string square = dir.write("square.msh", grid_mesh(Cell::Triangle, 1));
	const std::string cube = dir.write("cube.msh", grid_mesh(Cell::Tet, 1));
	const auto load = [&](const std::string &mesh, const json &scale) {
		return loader.load_fem_entry(geometry_entry(mesh, {{"transformation", {{"scale", scale}}}}));
	};
	REQUIRE_THROWS_WITH(load(square, {-1, 1}), ContainsSubstring("mirrors or flattens"));
	REQUIRE_THROWS_WITH(load(cube, {1, 1, -2}), ContainsSubstring("mirrors or flattens"));
	REQUIRE_THROWS_WITH(load(cube, {1, 0, 1}), ContainsSubstring("mirrors or flattens"));
	// Two reflections are a rotation.
	CHECK_NOTHROW(load(square, {-1, -1}));
}

TEST_CASE("mesh sequences use the transformation of the first mesh", "[geometry_input][obstacle]")
{
	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const GeometryLoader loader(Units(), resources);
	const auto write = [&](const std::string &name, const double scale, const int n) {
		return dir.write(name, grid_mesh(Cell::Triangle, n, [&](const Eigen::Vector3d &p) { return map_coordinates(p, 0, scale); }));
	};
	const std::string first = write("first.msh", 1, 1), second = write("second.msh", 2, 1);

	const auto load = [&](const json &files, const json &changes = json::object()) {
		json entry = geometry_entry("", {{"type", "mesh_sequence"}, {"is_obstacle", true}, {"fps", 1}, {"transformation", {{"dimensions", {3, 3}}}}});
		entry.erase("mesh");
		entry["mesh_sequence"] = files;
		entry.merge_patch(changes);
		return loader.load_obstacles(json::array({entry}), {}, {}, 2);
	};

	SECTION("motion")
	{
		// The square grows from side 1 to side 2, scaled by 3.
		const Obstacle obstacle = load({first, second});
		REQUIRE(obstacle.n_vertices() == 4);
		CHECK(obstacle.v().maxCoeff() == Catch::Approx(3));
		Eigen::MatrixXd displacement = Eigen::MatrixXd::Zero(4, 2);
		obstacle.update_displacement(1, displacement);
		CHECK((displacement - obstacle.v()).norm() < 1e-12);
		obstacle.update_displacement(0.5, displacement);
		CHECK((displacement - obstacle.v() / 2).norm() < 1e-12);
	}
	SECTION("different meshes")
	{
		REQUIRE_THROWS_WITH(load({first, write("finer.msh", 1, 2)}), ContainsSubstring("different vertices or connectivity"));

		// Same vertices, other diagonal
		GridMesh flipped = grid_mesh(Cell::Triangle, 1);
		flipped.cells = {{0, 1, 2}, {1, 3, 2}};
		REQUIRE_THROWS_WITH(
			load({first, dir.write("flipped.msh", flipped)}, {{"extract", "edges"}}), ContainsSubstring("different vertices or connectivity"));
	}
	SECTION("no files")
	{
		REQUIRE_THROWS_WITH(load((dir.path() / "*.obj").string()), ContainsSubstring("contains no files"));
		REQUIRE_THROWS_WITH(load(json::array()), ContainsSubstring("contains no files"));
	}
}

TEST_CASE("obstacles use the first condition with their ID", "[geometry_input][obstacle]")
{
	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const GeometryLoader loader(Units(), resources);
	const json entry = geometry_entry(
		dir.write("square.msh", grid_mesh(Cell::Triangle, 1)), {{"is_obstacle", true}, {"surface_selection", 3}});
	const auto displacement = [&](const std::vector<json> &displacements, const std::vector<json> &dirichlets) {
		const Obstacle obstacle = loader.load_obstacles(json::array({entry}), displacements, dirichlets, 2);
		Eigen::MatrixXd result = Eigen::MatrixXd::Zero(obstacle.n_vertices(), 2);
		obstacle.update_displacement(1, result);
		CHECK((result.rowwise() - result.row(0)).norm() == 0);
		return result(0, 0);
	};
	const auto condition = [](const json &id, const double value) { return json{{"id", id}, {"value", {value, 0}}}; };

	CHECK(displacement({}, {}) == 0);
	CHECK(displacement({}, {condition(3, 1), condition(3, 2)}) == 1);
	CHECK(displacement({}, {condition({1, 3}, 1), condition({3, 4}, 2)}) == 1);
	CHECK(displacement({}, {condition({1, 2}, 1), condition("all", 2), condition(3, 5)}) == 2);
	// File names have no ID.
	CHECK(displacement({}, {"bc.txt", condition({1, 3}, 1)}) == 1);
	// The conditions of the obstacles have priority.
	CHECK(displacement({condition({3}, 7), condition(3, 8)}, {condition(3, 1)}) == 7);
}

TEST_CASE("refinement keeps or recomputes the body ids", "[geometry_input][selection]")
{
	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const GeometryLoader loader(Units(), resources);
	const std::string mesh = dir.write(
		"two_bodies.msh", grid_mesh(Cell::Triangle, 2, nullptr, [](const Eigen::Vector3d &center) { return center.x() < 0.5 ? 1 : 2; }));
	const auto check_ids = [](const Mesh &m, const int left, const int right) {
		CHECK(m.n_elements() == 32);
		for (int e = 0; e < m.n_elements(); ++e)
			CHECK(m.get_body_id(e) == (m.face_barycenter(e)(0) < 0.5 ? left : right));
	};
	const json selection = {
		{{"id", 7}, {"box", {{0, 0}, {0.5, 1}}}, {"relative", false}},
		{{"id", 8}, {"box", {{0.5, 0}, {1, 1}}}, {"relative", false}}};

	for (const json &ids : {json{{"id_offset", 0}}, json{{"id_offset", 5}}, json::array(), json(nullptr)})
	{
		json entry = geometry_entry(mesh, {{"n_refs", 1}});
		entry["volume_selection"] = ids;
		REQUIRE_THROWS_WITH(loader.load_fem_entry(entry), ContainsSubstring("several stored body ids"));
	}

	json entry = geometry_entry(mesh, {{"n_refs", 1}});
	entry["volume_selection"] = selection;
	check_ids(*loader.load_fem_entry(entry), 7, 8);

	// The elements of a non-conforming mesh inherit the ids.
	check_ids(*loader.load_fem_entry(geometry_entry(mesh, {{"n_refs", 1}}), true), 1, 2);
	check_ids(*loader.load_fem_entry(geometry_entry(mesh, {{"n_refs", 1}, {"volume_selection", {{"id_offset", 5}}}}), true), 6, 7);
	check_ids(*loader.load_fem_entry(entry, true), 7, 8);
}

TEST_CASE("primitives that are not selected are marked", "[geometry_input][selection]")
{
	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const GeometryLoader loader(Units(), resources);
	const bool is_volume = GENERATE(false, true);
	const std::vector<double> min(is_volume ? 3 : 2, -1), max(is_volume ? 3 : 2, 0.45);
	const json selection = {{{"id", 5}, {"box", {min, max}}, {"relative", false}, {"boundary_only", false}}};
	const auto mesh = loader.load_fem_entry(geometry_entry(
		dir.write("mesh.msh", grid_mesh(is_volume ? Cell::Tet : Cell::Triangle, 2)),
		{{"surface_selection", selection}, {"point_selection", selection}}));

	const int none = std::numeric_limits<int>::max();
	int n_interior = 0;
	for (int i = 0; i < mesh->n_boundary_elements(); ++i)
	{
		const bool is_boundary = is_volume ? mesh->is_boundary_face(i) : mesh->is_boundary_edge(i);
		const RowVectorNd p = is_volume ? mesh->face_barycenter(i) : mesh->edge_barycenter(i);
		CHECK(mesh->get_boundary_id(i) == (p.maxCoeff() <= 0.45 ? 5 : (is_boundary ? none : -1)));
		n_interior += !is_boundary && p.maxCoeff() > 0.45;
	}
	CHECK(n_interior > 0);

	for (int v = 0; v < mesh->n_vertices(); ++v)
	{
		const RowVectorNd p = mesh->point(v);
		CHECK(mesh->get_node_id(v) == (p.maxCoeff() <= 0.45 ? 5 : (mesh->is_boundary_vertex(v) ? none : -1)));
	}
}

TEST_CASE("the node numbering does not depend on the distance to the origin", "[geometry_input][mesh_nodes]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Quad, Cell::Tet, Cell::Hex, Cell::Prism);
	const int order = cell == Cell::Triangle || cell == Cell::Tet ? 4 : (cell == Cell::Prism ? 2 : 3);
	CAPTURE(int(cell), order);

	const TempDirectory dir;
	const io::FileSystemIO resources(".");
	const GeometryLoader loader(Units(), resources);

	const auto element_nodes = [&](const double shift) {
		// The vertices have few digits, so that the shift does not change the shape.
		const auto map = [&](const Eigen::Vector3d &p) {
			return Eigen::Vector3d(p.x() + 0.25 * p.y() + shift, p.y() + 0.125 * p.x() * p.x() + shift, p.z() + shift);
		};
		const auto mesh = loader.load_fem_entry(geometry_entry(dir.write("mesh.msh", grid_mesh(cell, 2, map))));

		std::vector<basis::ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, basis::InterfaceData> interfaces;
		std::shared_ptr<MeshNodes> mesh_nodes;
		if (mesh->is_volume())
			basis::LagrangeBasis3d::build_bases(
				dynamic_cast<const Mesh3D &>(*mesh), "Laplacian", 2, 2, order, order, false, false, false, false, false, bases, local_boundary, interfaces, mesh_nodes);
		else
			basis::LagrangeBasis2d::build_bases(
				dynamic_cast<const Mesh2D &>(*mesh), "Laplacian", 2, 2, order, false, false, false, false, false, bases, local_boundary, interfaces, mesh_nodes);

		std::vector<std::vector<int>> nodes;
		for (const auto &element : bases)
		{
			nodes.emplace_back();
			for (const auto &basis : element.bases)
				for (const auto &global : basis.global())
					nodes.back().push_back(global.index);
		}
		return nodes;
	};

	const auto expected = element_nodes(0);
	for (const auto &nodes : expected)
		CHECK(std::set<int>(nodes.begin(), nodes.end()).size() == nodes.size());
	CHECK(element_nodes(1e7) == expected);
}
