#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <polyfem/mesh/GeometryLoader.hpp>
#include <polyfem/mesh/MeshUtils.hpp>
#include <polyfem/mesh/mesh2D/Mesh2D.hpp>
#include <polyfem/mesh/mesh2D/NCMesh2D.hpp>
#include <polyfem/mesh/mesh3D/Mesh3D.hpp>
#include <polyfem/mesh/mesh3D/NCMesh3D.hpp>
#include <polyfem/utils/GeometryUtils.hpp>
#include <polyfem/io/Checkpoint.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/mesh/MeshData.hpp>
#include <polyfem/mesh/Obstacle.hpp>

#include <filesystem>
#include <system_error>
#include <fstream>
#include <set>
#include "TestTempPath.hpp"

namespace
{
	using polyfem::json;

	json identity_transform()
	{
		return json{
			{"dimensions", nullptr},
			{"scale", json::array()},
			{"rotation", nullptr},
			{"rotation_mode", "xyz"},
			{"translation", json::array()}};
	}

	json obstacle_mesh_json(const std::filesystem::path &mesh_path, const std::string &extract)
	{
		return json{
			{"mesh", mesh_path.string()},
			{"unit", ""},
			{"extract", extract},
			{"n_refs", 0},
			{"advanced", {{"refinement_location", 0.5}}},
			{"transformation", identity_transform()}};
	}

	json fem_mesh_json(const std::filesystem::path &mesh_path)
	{
		return json{
			{"mesh", mesh_path.string()},
			{"unit", ""},
			{"extract", "volume"},
			{"n_refs", 0},
			{"advanced", {{"normalize_mesh", false}, {"refinement_location", 0.5}, {"min_component", -1}, {"force_linear_geometry", false}}},
			{"transformation", identity_transform()},
			{"curve_selection", nullptr},
			{"volume_selection", {{"id_offset", 0}}}};
	}

	std::filesystem::path write_geometry_loader_obj(const std::string &name, const std::string &contents)
	{
		const std::filesystem::path path = std::filesystem::temp_directory_path() / ("polyfem_geometry_loader_" + name);
		std::ofstream out(path);
		REQUIRE(out.good());
		out << contents;
		return path;
	}

	void require_matrix_approx(const Eigen::MatrixXd &actual, const Eigen::MatrixXd &expected, const double margin = 1e-12)
	{
		REQUIRE(actual.rows() == expected.rows());
		REQUIRE(actual.cols() == expected.cols());
		for (int r = 0; r < actual.rows(); ++r)
			for (int c = 0; c < actual.cols(); ++c)
				CHECK(actual(r, c) == Catch::Approx(expected(r, c)).margin(margin));
	}
} // namespace

TEST_CASE("load_surface keeps a 3D msh's tets with keep_volume", "[geometry][mesh_utils]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	const io::FileSystemIO resources(".");
	const std::string path = std::string(POLYFEM_DATA_DIR) + "/contact/meshes/3D/simple/bar/bar-6.msh";
	const SurfaceMesh volume = MeshLoader(resources).load_surface(path, /*keep_volume=*/true);

	REQUIRE(volume.vertices.cols() == 3);
	REQUIRE(volume.tets.cols() == 4);
	REQUIRE(volume.tets.rows() > 0);
	REQUIRE(volume.faces.cols() == 3);
	REQUIRE(volume.faces.rows() > 0);

	// Interior vertices are referenced by tets, not faces, but are not
	// codimensional.
	CHECK(volume.points.size() == 0);
	CHECK(volume.edges.rows() == 0);

	// Both index into the full vertex set: no remapping.
	CHECK(volume.tets.minCoeff() >= 0);
	CHECK(volume.tets.maxCoeff() < volume.vertices.rows());
	CHECK(volume.faces.minCoeff() >= 0);
	CHECK(volume.faces.maxCoeff() < volume.vertices.rows());

	// The surface is a strict subset of the volume.
	CHECK(volume.faces.rows() < 4 * volume.tets.rows());

	// Without keep_volume the loader finds the same faces.
	const SurfaceMesh surface = MeshLoader(resources).load_surface(path);
	CHECK(surface.tets.rows() == 0);
	CHECK(surface.faces.rows() == volume.faces.rows());
}

TEST_CASE("load_surface keeps no tets for a surface mesh", "[geometry][mesh_utils]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	const io::FileSystemIO resources(".");
	const std::string path = std::string(POLYFEM_DATA_DIR) + "/contact/meshes/3D/obstacles/funnel.obj";
	const SurfaceMesh loaded = MeshLoader(resources).load_surface(path, /*keep_volume=*/true);

	CHECK(loaded.tets.rows() == 0);
	CHECK(loaded.faces.rows() > 0);
}

TEST_CASE("geometry loader handles stored Gmsh surface selections", "[geometry][gmsh]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	const Units units;
	const io::FileSystemIO resources(".");
	const GeometryLoader geometry_loader(units, resources);
	const std::filesystem::path mesh_path = std::filesystem::path(POLYFEM_DATA_DIR) / "gmsh_physical_sides_2d_v22.msh";

	SECTION("explicit surface selections override imported tags")
	{
		json args = fem_mesh_json(mesh_path);
		args["surface_selection"] = 77;
		const auto mesh = geometry_loader.load_fem_entry(args);
		REQUIRE(mesh != nullptr);
		for (int e = 0; e < mesh->n_edges(); ++e)
			CHECK(mesh->get_boundary_id(e) == (mesh->is_boundary_edge(e) ? 77 : -1));
	}

	SECTION("refinement requires an explicit replacement selection")
	{
		json args = fem_mesh_json(mesh_path);
		args["n_refs"] = 1;
		REQUIRE_THROWS_WITH(
			geometry_loader.load_fem_entry(args),
			Catch::Matchers::ContainsSubstring("stored surface selections"));
	}
}

TEST_CASE("geometry loader applies geometry selection from the mesh object", "[geometry][split]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	const std::filesystem::path mesh_path =
		std::filesystem::path(POLYFEM_DATA_DIR) / "standard/simple_fsi_square.msh";
	const io::FileSystemIO resources(".");
	const GeometryLoader geometry_loader(Units(), resources);
	json args = fem_mesh_json(mesh_path);
	args["geometry_selection"] = {{"same_as_volume", true}};
	const auto mesh = geometry_loader.load_fem_entry(args);
	REQUIRE(mesh != nullptr);
	REQUIRE(mesh->has_geometry_ids());

	std::set<int> geometry_ids;
	for (int e = 0; e < mesh->n_elements(); ++e)
	{
		CHECK(mesh->get_geometry_id(e) == mesh->get_body_id(e));
		geometry_ids.insert(mesh->get_geometry_id(e));
	}
	CHECK(geometry_ids == std::set<int>{1, 2});
}

TEST_CASE("geometry selection splits a 2D mesh", "[geometry][split]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	Eigen::Matrix<double, 4, 2> vertices;
	vertices << 0, 0,
		1, 0,
		1, 1,
		0, 1;
	Eigen::Matrix<int, 2, 3> cells;
	cells << 0, 1, 2,
		0, 2, 3;
	auto mesh = Mesh::create(MeshData(vertices, cells));
	mesh->compute_body_ids([](const size_t e, const std::vector<int> &, const RowVectorNd &) { return 10 + int(e); });
	mesh->compute_node_ids([](const size_t v, const RowVectorNd &, const bool) { return 20 + int(v); });
	mesh->compute_boundary_ids([](const size_t, const std::vector<int> &, const RowVectorNd &, const bool boundary) { return boundary ? 7 : -1; });

	const json selection = json::array({{{"id", 4}, {"box", {{-1.0, -1.0}, {0.49, 2.0}}}, {"boundary_only", false}},
										{{"id", 9}, {"box", {{0.49, -1.0}, {2.0, 2.0}}}, {"boundary_only", false}}});
	const polyfem::io::FileSystemIO resources(".");
	const GeometryLoader geometry_loader(Units(), resources);
	geometry_loader.apply_geometry_selection(*mesh, selection);
	REQUIRE(mesh->get_geometry_ids() == std::vector<int>{9, 4});

	auto pieces = mesh->split();
	REQUIRE(pieces.size() == 2);
	CHECK(pieces[0].id == 4);
	CHECK(pieces[1].id == 9);
	for (const auto &piece : pieces)
	{
		CHECK(piece.mesh->n_elements() == 1);
		CHECK(piece.mesh->get_geometry_id(0) == piece.id);
		CHECK(piece.mesh->n_vertices() == 4);
		CHECK(piece.mesh->has_node_ids());
		CHECK(piece.mesh->has_boundary_ids());
		for (int edge = 0; edge < piece.mesh->n_edges(); ++edge)
			CHECK_NOTHROW(piece.mesh->get_boundary_id(edge));
	}
	CHECK(pieces[0].mesh->get_body_id(0) == 11);
	CHECK(pieces[1].mesh->get_body_id(0) == 10);

	const auto &first = dynamic_cast<const Mesh2D &>(*pieces[0].mesh);
	const auto &second = dynamic_cast<const Mesh2D &>(*pieces[1].mesh);
	const auto interface_pairs = compute_mesh_interface(first, second);
	REQUIRE(interface_pairs.size() == 1);
	CHECK(interface_pairs[0].first.face == 0);
	CHECK(interface_pairs[0].second.face == 0);
}

TEST_CASE("split defaults to geometry zero", "[geometry][split]")
{
	using namespace polyfem::mesh;
	Eigen::Matrix<double, 4, 2> vertices;
	vertices << 0, 0, 1, 0, 1, 1, 0, 1;
	Eigen::Matrix<int, 2, 3> cells;
	cells << 0, 1, 2, 0, 2, 3;
	auto mesh = Mesh::create(MeshData(vertices, cells));
	auto pieces = mesh->split();
	REQUIRE(pieces.size() == 1);
	CHECK(pieces[0].id == 0);
	CHECK(pieces[0].mesh->n_elements() == 2);
}

TEST_CASE("geometry selection can reuse volume IDs", "[geometry][split]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;
	Eigen::Matrix<double, 4, 2> vertices;
	vertices << 0, 0, 1, 0, 1, 1, 0, 1;
	Eigen::Matrix<int, 2, 3> cells;
	cells << 0, 1, 2, 0, 2, 3;

	auto mesh = Mesh::create(MeshData(vertices, cells));
	mesh->compute_body_ids([](const size_t e, const std::vector<int> &, const RowVectorNd &) {
		return e == 0 ? 7 : 12;
	});
	const polyfem::io::FileSystemIO resources(".");
	const GeometryLoader geometry_loader(Units(), resources);
	geometry_loader.apply_geometry_selection(*mesh, {{"same_as_volume", true}});
	CHECK(mesh->get_geometry_ids() == std::vector<int>{7, 12});

	auto pieces = mesh->split();
	REQUIRE(pieces.size() == 2);
	CHECK(pieces[0].id == 7);
	CHECK(pieces[1].id == 12);

	auto default_mesh = Mesh::create(MeshData(vertices, cells));
	geometry_loader.apply_geometry_selection(*default_mesh, {{"same_as_volume", true}});
	CHECK(default_mesh->get_geometry_ids() == std::vector<int>{0, 0});
}

TEST_CASE("mesh interface is empty for separated meshes", "[geometry][split]")
{
	using namespace polyfem::mesh;
	Eigen::Matrix<double, 3, 2> vertices;
	vertices << 0, 0, 1, 0, 0, 1;
	Eigen::Matrix<int, 1, 3> cell;
	cell << 0, 1, 2;
	auto first = Mesh::create(MeshData(vertices, cell));
	vertices.rowwise() += Eigen::RowVector2d(3, 0);
	auto second = Mesh::create(MeshData(vertices, cell));
	CHECK(compute_mesh_interface(
			  dynamic_cast<const Mesh2D &>(*first),
			  dynamic_cast<const Mesh2D &>(*second))
			  .empty());
}

TEST_CASE("geometry split finds a 3D interface", "[geometry][split]")
{
	using namespace polyfem::mesh;
	Eigen::Matrix<double, 5, 3> vertices;
	vertices << 0, 0, 0,
		1, 0, 0,
		0, 1, 0,
		0, 0, 1,
		0, 0, -1;
	Eigen::Matrix<int, 2, 4> cells;
	cells << 0, 1, 2, 3,
		0, 2, 1, 4;
	auto mesh = Mesh::create(MeshData(vertices, cells));
	mesh->set_geometry_ids({2, 3});
	auto pieces = mesh->split();
	REQUIRE(pieces.size() == 2);
	const auto &first = dynamic_cast<const Mesh3D &>(*pieces[0].mesh);
	const auto &second = dynamic_cast<const Mesh3D &>(*pieces[1].mesh);
	const auto interface_pairs = compute_mesh_interface(first, second);
	REQUIRE(interface_pairs.size() == 1);
	CHECK(interface_pairs[0].first.element == 0);
	CHECK(interface_pairs[0].second.element == 0);
}

TEST_CASE("geometry split supports nonconforming mesh storage", "[geometry][split][ncmesh]")
{
	using namespace polyfem::mesh;

	SECTION("2D")
	{
		Eigen::Matrix<double, 4, 2> vertices;
		vertices << 0, 0, 1, 0, 1, 1, 0, 1;
		Eigen::Matrix<int, 2, 3> cells;
		cells << 0, 1, 2, 0, 2, 3;
		auto mesh = Mesh::create(MeshData(vertices, cells))->to_nonconforming();
		mesh->set_geometry_ids({1, 2});
		auto pieces = mesh->split();
		REQUIRE(pieces.size() == 2);
		CHECK(pieces[0].mesh->n_elements() == 1);
		CHECK(pieces[1].mesh->n_elements() == 1);
		const auto interface_pairs = compute_mesh_interface(
			dynamic_cast<const Mesh2D &>(*pieces[0].mesh),
			dynamic_cast<const Mesh2D &>(*pieces[1].mesh));
		CHECK(interface_pairs.size() == 1);
	}

	SECTION("3D")
	{
		Eigen::Matrix<double, 5, 3> vertices;
		vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1;
		Eigen::Matrix<int, 2, 4> cells;
		cells << 0, 1, 2, 3, 0, 2, 1, 4;
		auto mesh = Mesh::create(MeshData(vertices, cells))->to_nonconforming();
		mesh->set_geometry_ids({1, 2});
		auto pieces = mesh->split();
		REQUIRE(pieces.size() == 2);
		CHECK(pieces[0].mesh->n_elements() == 1);
		CHECK(pieces[1].mesh->n_elements() == 1);
		const auto interface_pairs = compute_mesh_interface(
			dynamic_cast<const Mesh3D &>(*pieces[0].mesh),
			dynamic_cast<const Mesh3D &>(*pieces[1].mesh));
		CHECK(interface_pairs.size() == 1);
	}
}

TEST_CASE("geometry split pairs nonconforming interfaces", "[geometry][split][ncmesh]")
{
	using namespace polyfem::mesh;

	SECTION("2D leader edge to follower edges")
	{
		Eigen::Matrix<double, 4, 2> vertices;
		vertices << 0, 0, 1, 0, 1, 1, 0, 1;
		Eigen::Matrix<int, 2, 3> cells;
		cells << 0, 1, 2, 0, 2, 3;
		auto mesh = Mesh::create(MeshData(vertices, cells))->to_nonconforming();
		auto &ncmesh = dynamic_cast<NCMesh2D &>(*mesh);
		ncmesh.refine_elements({0});
		ncmesh.prepare_mesh();
		std::vector<int> geometry_ids(mesh->n_elements());
		for (int e = 0; e < mesh->n_elements(); ++e)
		{
			geometry_ids[e] = 1;
			for (const int vertex : mesh->element_vertices(e))
				if (mesh->point(vertex).x() < mesh->point(vertex).y())
					geometry_ids[e] = 2;
		}
		mesh->set_geometry_ids(geometry_ids);

		auto pieces = mesh->split();
		REQUIRE(pieces.size() == 2);
		const auto interface_pairs = compute_mesh_interface(
			dynamic_cast<const Mesh2D &>(*pieces[0].mesh),
			dynamic_cast<const Mesh2D &>(*pieces[1].mesh));
		CHECK(interface_pairs.size() == 2);
	}

	SECTION("3D leader face to follower faces")
	{
		Eigen::Matrix<double, 5, 3> vertices;
		vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -1;
		Eigen::Matrix<int, 2, 4> cells;
		cells << 0, 1, 2, 3, 0, 2, 1, 4;
		auto mesh = Mesh::create(MeshData(vertices, cells))->to_nonconforming();
		auto &ncmesh = dynamic_cast<NCMesh3D &>(*mesh);
		ncmesh.refine_elements({0});
		ncmesh.prepare_mesh();
		std::vector<int> geometry_ids(mesh->n_elements());
		for (int e = 0; e < mesh->n_elements(); ++e)
		{
			geometry_ids[e] = 1;
			for (const int vertex : mesh->element_vertices(e))
				if (mesh->point(vertex).z() < 0)
					geometry_ids[e] = 2;
		}
		mesh->set_geometry_ids(geometry_ids);

		auto pieces = mesh->split();
		REQUIRE(pieces.size() == 2);
		const auto interface_pairs = compute_mesh_interface(
			dynamic_cast<const Mesh3D &>(*pieces[0].mesh),
			dynamic_cast<const Mesh3D &>(*pieces[1].mesh));
		CHECK(interface_pairs.size() == 4);
	}
}

TEST_CASE("Triangle area", "[geometry]")
{
	using namespace polyfem::utils;

	Eigen::Matrix3d V;
	V << 0, 0, 0,
		1, 0, 0,
		0, 1, 0;

	CHECK(triangle_area(V.leftCols<2>()) == Catch::Approx(0.5));
	CHECK(triangle_area(V) == Catch::Approx(0.5));

	Eigen::Matrix3d V_flipped = V;
	V_flipped.row(1) = V.row(2);
	V_flipped.row(2) = V.row(1);

	CHECK(triangle_area(V_flipped.leftCols<2>()) == Catch::Approx(-0.5));
	CHECK(triangle_area(V_flipped) == Catch::Approx(0.5));
}

TEST_CASE("Tetrahedron volume", "[geometry]")
{
	using namespace polyfem::utils;

	Eigen::Matrix<double, 4, 3> V;
	V << 0, 0, 0,
		1, 0, 0,
		0, 1, 0,
		0, 0, 1;

	CHECK(tetrahedron_volume(V) == Catch::Approx(1 / 6.));

	Eigen::Matrix<double, 4, 3> V_flipped = V;
	V_flipped.row(2) = V.row(3);
	V_flipped.row(3) = V.row(2);

	CHECK(tetrahedron_volume(V_flipped) == Catch::Approx(-1 / 6.));
}

TEST_CASE("geometry loader affine transformations", "[geometry][geometry_loader]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	MatrixNd A;
	VectorNd b;

	VectorNd dims2(2);
	dims2 << 2.0, 4.0;
	json transform2d = identity_transform();
	transform2d["scale"] = json::array({2.0, 3.0});
	transform2d["rotation"] = 90.0;
	transform2d["translation"] = json::array({5.0});
	GeometryLoader::construct_affine_transformation(1.0, transform2d, dims2, A, b);

	Eigen::Matrix2d expected_A2;
	expected_A2 << 0.0, -3.0,
		2.0, 0.0;
	Eigen::Vector2d expected_b2;
	expected_b2 << 5.0, 0.0;
	require_matrix_approx(A, expected_A2, 1e-12);
	require_matrix_approx(b, expected_b2, 1e-12);

	VectorNd dims3(3);
	dims3 << 2.0, 0.0, 4.0;
	json dimensions_transform = identity_transform();
	dimensions_transform["dimensions"] = json::array({4.0, 6.0});
	dimensions_transform["rotation"] = json::array();
	dimensions_transform["translation"] = json::array({1.0, 2.0, 3.0});
	GeometryLoader::construct_affine_transformation(0.5, dimensions_transform, dims3, A, b);

	Eigen::Matrix3d expected_dimensions_A = Eigen::Matrix3d::Zero();
	expected_dimensions_A.diagonal() << 1.0, 3.0, 0.0;
	Eigen::Vector3d expected_b3;
	expected_b3 << 1.0, 2.0, 3.0;
	require_matrix_approx(A, expected_dimensions_A, 1e-12);
	require_matrix_approx(b, expected_b3, 1e-12);

	json axis_angle_transform = identity_transform();
	axis_angle_transform["scale"] = 2.0;
	axis_angle_transform["rotation"] = json::array({90.0, 0.0, 0.0, 1.0});
	axis_angle_transform["rotation_mode"] = "axis_angle";
	axis_angle_transform["translation"] = json::array({0.0, 0.0, 0.0});
	GeometryLoader::construct_affine_transformation(1.0, axis_angle_transform, dims3, A, b);

	Eigen::Matrix3d expected_axis_A;
	expected_axis_A << 0.0, -2.0, 0.0,
		2.0, 0.0, 0.0,
		0.0, 0.0, 2.0;
	require_matrix_approx(A, expected_axis_A, 1e-12);
	CHECK(b.isZero(1e-12));
}

TEST_CASE("geometry loader obstacle mesh extraction modes", "[geometry][geometry_loader]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	const Units units;
	const polyfem::io::FileSystemIO resources(".");
	const GeometryLoader geometry_loader(units, resources);
	const std::filesystem::path line_path = write_geometry_loader_obj(
		"line.obj",
		"v 0 0 0\n"
		"v 1 0 0\n"
		"l 1 2\n");
	const std::filesystem::path tri_path = write_geometry_loader_obj(
		"tri.obj",
		"v 0 0 0\n"
		"v 1 0 0\n"
		"v 0 1 0\n"
		"f 1 2 3\n");

	Eigen::MatrixXd vertices;
	Eigen::VectorXi codim_vertices;
	Eigen::MatrixXi codim_edges;
	Eigen::MatrixXi faces;
	const auto load_surface = [&](const json &entry) {
		SurfaceMesh loaded = geometry_loader.load_surface(entry, 2);
		vertices = std::move(loaded.vertices);
		codim_vertices = std::move(loaded.points);
		codim_edges = std::move(loaded.edges);
		faces = std::move(loaded.faces);
	};

	json points_mesh = obstacle_mesh_json(line_path, "points");
	load_surface(points_mesh);
	REQUIRE(vertices.rows() == 2);
	REQUIRE(vertices.cols() == 2);
	CHECK(codim_vertices.size() == 2);
	CHECK(codim_edges.size() == 0);
	CHECK(faces.size() == 0);

	json refined_edges_mesh = obstacle_mesh_json(line_path, "edges");
	refined_edges_mesh["n_refs"] = 1;
	refined_edges_mesh["advanced"]["refinement_location"] = 0.25;
	refined_edges_mesh["transformation"]["scale"] = 2.0;
	refined_edges_mesh["transformation"]["translation"] = json::array({1.0, 0.0});
	load_surface(refined_edges_mesh);
	REQUIRE(vertices.rows() == 3);
	REQUIRE(codim_edges.rows() == 2);
	CHECK(faces.size() == 0);
	CHECK(vertices(0, 0) == Catch::Approx(1.0));
	CHECK(vertices(1, 0) == Catch::Approx(3.0));
	CHECK(vertices(2, 0) == Catch::Approx(1.5));
	CHECK(codim_edges.row(0).isApprox(Eigen::RowVector2i(0, 2)));
	CHECK(codim_edges.row(1).isApprox(Eigen::RowVector2i(2, 1)));

	json edge_from_surface_mesh = obstacle_mesh_json(tri_path, "edges");
	load_surface(edge_from_surface_mesh);
	CHECK(codim_edges.rows() == 3);
	CHECK(faces.size() == 0);

	json surface_in_2d_mesh = obstacle_mesh_json(tri_path, "surface");
	load_surface(surface_in_2d_mesh);
	CHECK(codim_edges.rows() == 3);
	CHECK(faces.size() == 0);

	json volume_obstacle = obstacle_mesh_json(line_path, "volume");
	load_surface(volume_obstacle);
	CHECK(codim_edges.rows() == 1);
	CHECK(faces.size() == 0);
}

TEST_CASE("geometry loader obstacle geometry arrays and planes", "[geometry][geometry_loader]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	const Units units;
	const io::FileSystemIO resources(".");
	const GeometryLoader geometry_loader(units, resources);
	const std::filesystem::path line_path = write_geometry_loader_obj(
		"array_line.obj",
		"v 0 0 0\n"
		"v 1 0 0\n"
		"l 1 2\n");

	json line_array = obstacle_mesh_json(line_path, "edges");
	line_array["enabled"] = true;
	line_array["is_obstacle"] = true;
	line_array["type"] = "mesh_array";
	line_array["array"] = {{"relative", false}, {"offset", 2.0}, {"size", json::array({2, 1})}};

	Obstacle obstacle = geometry_loader.load_obstacles(json::array({line_array}), {}, {}, 2);
	CHECK(obstacle.dim() == 2);
	CHECK(obstacle.n_vertices() == 4);
	CHECK(obstacle.n_edges() == 2);

	json plane = {
		{"enabled", true},
		{"is_obstacle", true},
		{"type", "plane"},
		{"point", json::array({0.0, 0.0})},
		{"normal", json::array({0.0, 1.0})}};
	json ground = {
		{"enabled", true},
		{"is_obstacle", true},
		{"type", "ground"},
		{"height", 2.0}};
	json disabled = {
		{"enabled", false},
		{"is_obstacle", true},
		{"type", "plane"},
		{"point", json::array({0.0, 0.0})},
		{"normal", json::array({1.0, 0.0})}};

	Obstacle planes = geometry_loader.load_obstacles(json::array({disabled, plane, ground}), {}, {}, 2);
	REQUIRE(planes.planes().size() == 2);
	CHECK(planes.planes()[0].normal().norm() == Catch::Approx(1.0).margin(1e-12));
	CHECK(planes.planes()[1].normal().norm() == Catch::Approx(1.0).margin(1e-12));

	json invalid = {
		{"enabled", true},
		{"is_obstacle", true},
		{"type", "invalid"}};
	REQUIRE_THROWS(geometry_loader.load_obstacles(json::array({invalid}), {}, {}, 2));
	REQUIRE_THROWS(geometry_loader.load_fem(json::array()));
}

TEST_CASE("geometry loader rejects stored point and geometry selections on refinement", "[geometry][hdf5]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;
	namespace fs = std::filesystem;

	const fs::path path = polyfem::test::unique_temp_path("polyfem-refine-stored-labels", ".h5");
	Eigen::MatrixXd vertices(4, 2);
	vertices << 0, 0, 1, 0, 1, 1, 0, 1;
	Eigen::MatrixXi cells(2, 3);
	cells << 0, 1, 2, 0, 2, 3;

	const auto load = [&](const bool node_ids, const bool geometry_ids, const json &extra) {
		MeshData data(vertices, cells);
		if (node_ids)
			data.node_ids = {1, 2, 3, 4};
		if (geometry_ids)
			data.geometry_ids = {5, 6};
		{
			io::CheckpointWriter writer(path, json::object(), io::CheckpointMetadata());
			writer.write_mesh("/checkpoint/meshes/active", data);
			writer.finalize();
		}
		const io::HDF5IO resources(path);
		json args = fem_mesh_json("/checkpoint/meshes/active");
		args["n_refs"] = 1;
		args.merge_patch(extra);
		return GeometryLoader(Units(), resources).load_fem_entry(args);
	};

	REQUIRE_THROWS_WITH(load(true, false, json::object()), Catch::Matchers::ContainsSubstring("stored point selections"));
	REQUIRE_THROWS_WITH(load(false, true, json::object()), Catch::Matchers::ContainsSubstring("stored geometry selections"));

	// With replacement selections, the labels are recomputed on the refined mesh.
	const auto mesh = load(true, true, json{{"point_selection", 3}, {"geometry_selection", 4}});
	REQUIRE(mesh != nullptr);
	CHECK(mesh->n_elements() == 8);
	CHECK(mesh->to_mesh_data().node_ids.size() == mesh->n_vertices());
	CHECK(mesh->get_geometry_ids() == std::vector<int>(8, 4));
	std::error_code ec;
	fs::remove(path, ec);
}

TEST_CASE("refinement keeps the label arrays consistent", "[geometry][mesh_test]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	Eigen::MatrixXd vertices(4, 2);
	vertices << 0, 0, 1, 0, 1, 1, 0, 1;
	Eigen::MatrixXi cells(2, 3);
	cells << 0, 1, 2, 0, 2, 3;

	for (const bool non_conforming : {false, true})
	{
		CAPTURE(non_conforming);
		auto mesh = Mesh::create(MeshData(vertices, cells));
		if (non_conforming)
			mesh = mesh->to_nonconforming();
		mesh->set_body_ids({7, 8});
		mesh->compute_boundary_ids([](const size_t, const std::vector<int> &, const RowVectorNd &, bool boundary) { return boundary ? 3 : -1; });
		mesh->compute_node_ids([](const size_t, const RowVectorNd &, bool) { return 2; });
		mesh->set_geometry_ids({1, 1});

		mesh->refine(1, 0.5);
		mesh->prepare_mesh();
		CHECK(mesh->n_elements() == 8);
		CHECK_FALSE(mesh->has_node_ids());
		CHECK_FALSE(mesh->has_geometry_ids());
		if (!non_conforming)
		{
			// Conforming refinement drops every label.
			CHECK_FALSE(mesh->has_body_ids());
			CHECK_FALSE(mesh->has_boundary_ids());
			continue;
		}

		// Non-conforming children inherit the labels of their parents.
		REQUIRE(mesh->get_body_ids().size() == mesh->n_elements());
		Eigen::MatrixXd barycenters;
		mesh->compute_element_barycenters(barycenters);
		for (int e = 0; e < mesh->n_elements(); ++e)
		{
			const int expected = barycenters(e, 0) > barycenters(e, 1) ? 7 : 8;
			CHECK(mesh->get_body_id(e) == expected);
			CHECK(mesh->get_body_ids()[e] == expected);
		}
		// The exported arrays match the per-entity labels.
		const MeshData data = mesh->to_mesh_data();
		CHECK_NOTHROW(data.validate());
		REQUIRE(data.boundary_ids.size() == mesh->n_edges());
		for (int e = 0; e < mesh->n_edges(); ++e)
		{
			CHECK(mesh->get_boundary_id(e) == (mesh->is_boundary_edge(e) ? 3 : -1));
			CHECK(data.boundary_ids[e] == mesh->get_boundary_id(e));
		}
	}
}

TEST_CASE("conforming 3D refinement drops the labels and the curved geometry", "[geometry][mesh_test]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	for (const bool hex : {false, true})
	{
		CAPTURE(hex);
		Eigen::MatrixXd vertices;
		Eigen::MatrixXi cells;
		if (hex)
		{
			vertices.resize(8, 3);
			vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1;
			cells.resize(1, 8);
			cells << 0, 1, 2, 3, 4, 5, 6, 7;
		}
		else
		{
			vertices.resize(5, 3);
			vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1;
			cells.resize(2, 4);
			cells << 0, 1, 2, 3, 1, 2, 3, 4;
		}
		MeshData data(vertices, cells);
		if (!hex)
		{
			// P2 tets (straight, but stored as curved).
			const int edges[6][2] = {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {2, 3}, {1, 3}};
			data.higher_order_nodes.resize(5 + 12, 3);
			data.higher_order_nodes.topRows(5) = vertices;
			data.higher_order_connectivity.resize(2);
			for (int c = 0; c < 2; ++c)
			{
				for (int j = 0; j < 4; ++j)
					data.higher_order_connectivity[c].push_back(cells(c, j));
				for (int e = 0; e < 6; ++e)
				{
					const int node = 5 + 6 * c + e;
					data.higher_order_nodes.row(node) = (vertices.row(cells(c, edges[e][0])) + vertices.row(cells(c, edges[e][1]))) / 2;
					data.higher_order_connectivity[c].push_back(node);
				}
			}
		}
		auto mesh = Mesh::create(data);
		const int n_cells = mesh->n_cells();
		if (!hex)
			REQUIRE(mesh->orders().maxCoeff() == 2);
		mesh->set_body_ids(std::vector<int>(n_cells, 7));
		mesh->compute_boundary_ids([](const size_t, const std::vector<int> &, const RowVectorNd &, bool boundary) { return boundary ? 3 : -1; });
		mesh->compute_node_ids([](const size_t, const RowVectorNd &, bool) { return 2; });
		mesh->set_geometry_ids(std::vector<int>(n_cells, 1));

		mesh->refine(1, 0.5);
		CHECK(mesh->n_cells() == 8 * n_cells);
		CHECK_FALSE(mesh->has_body_ids());
		CHECK_FALSE(mesh->has_boundary_ids());
		CHECK_FALSE(mesh->has_node_ids());
		CHECK_FALSE(mesh->has_geometry_ids());
		CHECK((mesh->orders().size() == 0 || mesh->orders().maxCoeff() == 1));

		// What is left is consistent: it exports and rebuilds, and new labels
		// cover the refined boundary.
		const MeshData refined = mesh->to_mesh_data();
		REQUIRE_NOTHROW(refined.validate());
		CHECK(refined.body_ids.empty());
		CHECK(refined.boundary_ids.empty());
		CHECK(refined.node_ids.empty());
		CHECK(refined.higher_order_connectivity.empty());
		CHECK(Mesh::create(refined)->n_cells() == mesh->n_cells());
		mesh->compute_boundary_ids([](const size_t, const std::vector<int> &, const RowVectorNd &, bool boundary) { return boundary ? 3 : -1; });
		int n_boundary = 0;
		for (int f = 0; f < mesh->n_faces(); ++f)
		{
			CHECK(mesh->get_boundary_id(f) == (mesh->is_boundary_face(f) ? 3 : -1));
			n_boundary += mesh->is_boundary_face(f);
		}
		CHECK(n_boundary == (hex ? 24 : 4 * 6));
	}
}

TEST_CASE("load_surface rejects faces with invalid vertices", "[geometry][mesh_utils]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;
	namespace fs = std::filesystem;

	const fs::path dir = polyfem::test::unique_temp_path("polyfem-bad-surface");
	fs::create_directories(dir);
	std::ofstream(dir / "bad.obj") << "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n";
	std::ofstream(dir / "bad.off") << "OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 7\n";
	std::ofstream(dir / "good.obj") << "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 5 5 5\nf 1 2 3\n";

	const io::FileSystemIO resources(dir);
	for (const std::string name : {"bad.obj", "bad.off"})
	{
		CAPTURE(name);
		REQUIRE_THROWS_WITH(MeshLoader(resources).load_surface(name), Catch::Matchers::ContainsSubstring("invalid vertex"));
	}
	const SurfaceMesh good = MeshLoader(resources).load_surface("good.obj");
	CHECK(good.faces.rows() == 1);
	CHECK(good.points == Eigen::VectorXi::Constant(1, 3));
	std::error_code ec; // files a reader left open cannot be removed on Windows
	fs::remove_all(dir, ec);
}

TEST_CASE("obstacle displacements stay attached to their meshes", "[geometry][obstacle]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	const io::FileSystemIO resources(".");
	Eigen::MatrixXd vertices(2, 2);
	vertices << 0, 0, 1, 0;
	Eigen::MatrixXi edges(1, 2);
	edges << 0, 1;
	const Eigen::VectorXi no_points;
	const Eigen::MatrixXi no_faces;

	SECTION("an empty obstacle mesh keeps its displacement slot")
	{
		Obstacle obstacle;
		obstacle.append_mesh(Eigen::MatrixXd(0, 2), no_points, Eigen::MatrixXi(0, 2), no_faces, json{{"value", {7, 7}}}, resources);
		obstacle.append_mesh(vertices, no_points, edges, no_faces, json{{"value", {1, 2}}}, resources);
		Eigen::MatrixXd sol = Eigen::MatrixXd::Zero(4, 1);
		obstacle.update_displacement(0, sol);
		CHECK(sol == (Eigen::MatrixXd(4, 1) << 1, 2, 1, 2).finished());
	}

	SECTION("displacement values need one entry per dimension")
	{
		Obstacle obstacle;
		REQUIRE_THROWS_WITH(
			obstacle.append_mesh(vertices, no_points, edges, no_faces, json{{"value", {1}}}, resources),
			Catch::Matchers::ContainsSubstring("one entry per dimension"));
	}

	SECTION("mesh sequences")
	{
		const Eigen::MatrixXd moved = vertices.array() + 1;
		Obstacle obstacle;
		obstacle.append_mesh_sequence({vertices, moved}, no_points, edges, no_faces, 1);
		Eigen::MatrixXd sol = Eigen::MatrixXd::Zero(4, 1);
		obstacle.update_displacement(-0.5, sol); // before the first frame
		CHECK(sol.isZero());
		obstacle.update_displacement(0.5, sol);
		CHECK(sol.isApprox(Eigen::MatrixXd::Constant(4, 1, 0.5)));

		Obstacle mismatched;
		REQUIRE_THROWS_WITH(
			mismatched.append_mesh_sequence({vertices, Eigen::MatrixXd::Zero(3, 2)}, no_points, edges, no_faces, 1),
			Catch::Matchers::ContainsSubstring("frame 1"));
	}
}

TEST_CASE("geometry loader linearizes curved meshes it refines", "[geometry][geometry_loader]")
{
	using namespace polyfem;
	using namespace polyfem::mesh;

	const io::FileSystemIO resources(".");
	json args = fem_mesh_json(std::filesystem::path(POLYFEM_DATA_DIR) / "contact/meshes/3D/simple/sphere/coarse/P2.msh");
	args["n_refs"] = 1;
	const auto mesh = GeometryLoader(Units(), resources).load_fem_entry(args);
	REQUIRE(mesh != nullptr);
	CHECK((mesh->orders().size() == 0 || mesh->orders().maxCoeff() == 1));
}
