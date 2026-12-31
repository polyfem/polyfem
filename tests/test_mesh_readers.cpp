#include <polyfem/mesh/MeshLoader.hpp>
#include <polyfem/mesh/mesh3D/Mesh3D.hpp>
#include <polyfem/io/OBJReader.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/utils/Logger.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <spdlog/sinks/ostream_sink.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>

using namespace polyfem;
using namespace polyfem::mesh;

namespace
{
	/// Writes files into a fresh temporary directory, removed on destruction.
	class TempFiles
	{
	public:
		explicit TempFiles(const std::string &name)
			: dir_(std::filesystem::temp_directory_path() / name)
		{
			std::error_code ec;
			std::filesystem::remove_all(dir_, ec);
			std::filesystem::create_directories(dir_);
		}
		~TempFiles()
		{
			// Never throw here: on Windows a file a reader left open cannot be removed.
			std::error_code ec;
			std::filesystem::remove_all(dir_, ec);
		}

		void write(const std::string &file, const std::string &content) const { std::ofstream(dir_ / file) << content; }
		io::FileSystemIO resources() const { return io::FileSystemIO(dir_); }
		std::string path(const std::string &file) const { return (dir_ / file).string(); }

	private:
		std::filesystem::path dir_;
	};

	const std::string cube_obj =
		"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nv 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n"
		"f 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 2 3 7 6\nf 3 4 8 7\nf 4 1 5 8\n";

	/// Gmsh 2.2 file with consecutive tags.
	/// @param nodes    lines "x y z"
	/// @param elements lines "type n_tags tags... nodes..."
	std::string msh(const std::vector<std::string> &nodes, const std::vector<std::string> &elements)
	{
		std::ostringstream out;
		out << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n"
			<< nodes.size() << "\n";
		for (int i = 0; i < nodes.size(); ++i)
			out << i + 1 << " " << nodes[i] << "\n";
		out << "$EndNodes\n$Elements\n"
			<< elements.size() << "\n";
		for (int i = 0; i < elements.size(); ++i)
			out << i + 1 << " " << elements[i] << "\n";
		out << "$EndElements\n";
		return out.str();
	}
} // namespace

TEST_CASE("OBJ polygon soups in 3D are read as one polyhedron", "[mesh_readers]")
{
	const TempFiles files("polyfem-obj-polyhedron");
	files.write("cube.obj", cube_obj);
	// A free vertex after the faces is the kernel of the polyhedron.
	files.write("cube_kernel.obj", cube_obj + "v 0.25 0.5 0.5\n");

	const auto resources = files.resources();
	const auto cube = MeshLoader(resources).load_fem("cube.obj");
	REQUIRE(cube->is_volume());
	CHECK(cube->n_cells() == 1);
	CHECK(cube->n_faces() == 6);
	CHECK(cube->n_edges() == 12);
	// Without a free vertex, the kernel is the barycenter of the vertices.
	CHECK((dynamic_cast<const Mesh3D &>(*cube).kernel(0) - RowVectorNd::Constant(3, 0.5)).norm() < 1e-14);

	const auto with_kernel = MeshLoader(resources).load_fem("cube_kernel.obj");
	RowVectorNd kernel(3);
	kernel << 0.25, 0.5, 0.5;
	CHECK((dynamic_cast<const Mesh3D &>(*with_kernel).kernel(0) - kernel).norm() < 1e-14);
}

TEST_CASE("OBJ reader handles continuations and blank statements", "[mesh_readers]")
{
	const TempFiles files("polyfem-obj-syntax");
	// A continued face, a whitespace-only line, a tab-led line and other statements.
	files.write("square.obj", "# comment\nv 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n   \n\tjunk\nvt 0 0\nf 1 2 \\\n3\nf 1 3 4\n");
	const auto resources = files.resources();
	const auto mesh = MeshLoader(resources).load_fem("square.obj");
	REQUIRE_FALSE(mesh->is_volume());
	CHECK(mesh->n_elements() == 2);
	CHECK(mesh->n_vertices() == 4);
}

TEST_CASE("OBJ reader reports malformed input", "[mesh_readers]")
{
	const TempFiles files("polyfem-obj-errors");
	files.write("bad_coordinate.obj", "v 0 0 abc\n");
	files.write("bad_corner.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 x\n");
	files.write("bad_vertex.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n");
	files.write("short_face.obj", "v 0 0 0\nf 1\n");
	files.write("no_faces.obj", "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\n");
	const auto resources = files.resources();

	const auto expect_error = [&](const std::string &file, const std::string &message) {
		CAPTURE(file);
		REQUIRE_THROWS_WITH(MeshLoader(resources).load_fem(file), Catch::Matchers::ContainsSubstring(message));
	};
	expect_error("bad_coordinate.obj", "invalid coordinate");
	expect_error("bad_corner.obj", "invalid face corner");
	expect_error("bad_vertex.obj", "references an invalid vertex");
	expect_error("short_face.obj", "fewer than two corners");
	expect_error("no_faces.obj", "neither cells nor facets");
}

TEST_CASE("mesh loader rejects unsupported formats", "[mesh_readers]")
{
	const TempFiles files("polyfem-mesh-formats");
	files.write("mesh.stl", "solid nothing\nendsolid nothing\n");
	files.write("surface.xyz", "not a mesh\n");
	const auto resources = files.resources();

	REQUIRE_THROWS_WITH(MeshLoader(resources).load_fem("mesh.stl"), Catch::Matchers::ContainsSubstring("Unsupported mesh format"));
	REQUIRE_THROWS_WITH(MeshLoader(resources).load_surface("surface.xyz"), Catch::Matchers::ContainsSubstring("Unable to decode surface"));
}

TEST_CASE("triangle .msh files keep their third coordinate", "[mesh_readers]")
{
	const TempFiles files("polyfem-msh-surface");
	// The boundary of a tetrahedron, and two triangles in planes parallel to z = 0
	files.write("tetrahedron.msh", msh({"0 0 0", "1 0 0", "0 1 0", "0 0 1"}, {"2 2 1 1 1 3 2", "2 2 1 1 1 2 4", "2 2 1 1 2 3 4", "2 2 1 1 3 1 4"}));
	files.write("planar.msh", msh({"0 0 0.5", "1 0 0.5", "0 1 0.5"}, {"2 2 1 1 1 2 3"}));
	files.write("flat.msh", msh({"0 0 0", "1 0 0", "0 1 0"}, {"2 2 1 1 1 2 3"}));
	const auto resources = files.resources();
	const MeshLoader loader(resources);

	const SurfaceMesh tetrahedron = loader.load_surface("tetrahedron.msh");
	REQUIRE(tetrahedron.vertices.cols() == 3);
	CHECK(tetrahedron.vertices.row(3) == Eigen::RowVector3d(0, 0, 1));
	CHECK(tetrahedron.faces.rows() == 4);
	CHECK(tetrahedron.points.size() == 0);
	REQUIRE_THROWS_WITH(loader.load_fem("tetrahedron.msh"), Catch::Matchers::ContainsSubstring("is a surface in 3D"));

	const SurfaceMesh planar = loader.load_surface("planar.msh");
	REQUIRE(planar.vertices.cols() == 3);
	CHECK((planar.vertices.col(2).array() == 0.5).all());
	CHECK(loader.load_fem("planar.msh")->dimension() == 2);

	CHECK(loader.load_surface("flat.msh").vertices.cols() == 2);
	CHECK(loader.load_fem("flat.msh")->dimension() == 2);
}

TEST_CASE("MSH reader reports what it cannot read", "[mesh_readers]")
{
	const TempFiles files("polyfem-msh-errors");
	const std::vector<std::string> tet = {"0 0 0", "1 0 0", "0 1 0", "0 0 1"};
	files.write("tet.msh", msh(tet, {"4 2 1 1 1 2 3 4"}));
	// A quadratic prism (type 18) next to a tetrahedron
	std::vector<std::string> nodes = tet;
	for (int i = 0; i < 15; ++i)
		nodes.push_back(std::to_string(i % 3) + " " + std::to_string(i % 5) + " " + std::to_string(2 + i));
	files.write("prism15.msh", msh(nodes, {"4 2 1 1 1 2 3 4", "18 2 1 1 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19"}));
	files.write("only_prism15.msh", msh(nodes, {"18 2 1 1 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19"}));
	files.write("lines.msh", msh(tet, {"1 2 1 1 1 2", "1 2 1 1 2 3"}));
	files.write("missing_node.msh", "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n"
									"$Nodes\n1 4 1 4\n3 1 0 4\n1\n2\n3\n4\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n$EndNodes\n"
									"$Elements\n1 1 1 1\n3 1 4 1\n1 1 2 3 9\n$EndElements\n");
	const auto resources = files.resources();

	CHECK(MeshLoader(resources).load_fem("tet.msh")->n_elements() == 1);
	const auto expect_error = [&](const std::string &file, const std::string &message) {
		CAPTURE(file);
		REQUIRE_THROWS_WITH(MeshLoader(resources).load_fem(file), Catch::Matchers::ContainsSubstring(message));
	};
	expect_error("prism15.msh", "unsupported Gmsh type 18");
	expect_error("only_prism15.msh", "unsupported Gmsh type 18");
	expect_error("lines.msh", "neither surface nor volume elements");
	expect_error("missing_node.msh", "node 9, which is not in the list of nodes");
}

TEST_CASE("MSH reader warns when it straightens curved elements", "[mesh_readers]")
{
	const TempFiles files("polyfem-msh-curved");
	const std::vector<std::string> nodes = {"0 0 0", "1 0 0", "1 1 0", "0 1 0", "0.5 -0.1 0", "1.1 0.5 0", "0.5 1.1 0", "-0.1 0.5 0", "0.5 0.5 0"};
	files.write("quad9.msh", msh(nodes, {"10 2 1 1 1 2 3 4 5 6 7 8 9"}));
	files.write("quad4.msh", msh({nodes.begin(), nodes.begin() + 4}, {"3 2 1 1 1 2 3 4"}));
	const auto resources = files.resources();

	const auto messages = [&](const std::string &file) {
		std::ostringstream text;
		const auto level = logger().level();
		logger().set_level(spdlog::level::warn);
		logger().sinks().push_back(std::make_shared<spdlog::sinks::ostream_sink_mt>(text));
		const auto mesh = MeshLoader(resources).load_fem(file);
		logger().sinks().pop_back();
		logger().set_level(level);
		CHECK(mesh->n_elements() == 1);
		return text.str();
	};
	CHECK_THAT(messages("quad9.msh"), Catch::Matchers::ContainsSubstring("using straight elements"));
	CHECK(messages("quad4.msh").empty());
}

TEST_CASE("surfaces of MEDIT files", "[mesh_readers]")
{
	const TempFiles files("polyfem-medit");
	const std::string header = "MeshVersionFormatted 1\nDimension 3\n";
	// A tetrahedron split at its center
	files.write("tets.mesh", header + "Vertices\n5\n0 0 0 0\n1 0 0 0\n0 1 0 0\n0 0 1 0\n0.25 0.25 0.25 0\n"
									  "Tetrahedra\n4\n1 2 3 5 0\n1 4 2 5 0\n2 4 3 5 0\n1 3 4 5 0\nEnd\n");
	files.write("triangles.mesh", header + "Vertices\n4\n0 0 0 0\n1 0 0 0\n0 1 0 0\n0 0 1 0\nTriangles\n2\n1 2 3 0\n1 2 4 0\nEnd\n");
	const auto resources = files.resources();

	const SurfaceMesh surface = MeshLoader(resources).load_surface("tets.mesh");
	CHECK(surface.vertices.rows() == 4);
	CHECK(surface.faces.rows() == 4);
	CHECK(surface.points.size() == 0);
	CHECK(surface.tets.rows() == 0);

	const SurfaceMesh volume = MeshLoader(resources).load_surface("tets.mesh", /*keep_volume=*/true);
	CHECK(volume.vertices.rows() == 5);
	CHECK(volume.faces.rows() == 4);
	CHECK(volume.points.size() == 0);
	CHECK(volume.tets.rows() == 4);

	const SurfaceMesh triangles = MeshLoader(resources).load_surface("triangles.mesh");
	CHECK(triangles.vertices.rows() == 4);
	CHECK(triangles.faces.rows() == 2);
	CHECK(triangles.points.size() == 0);
}

TEST_CASE("OBJ surfaces with colors, texture indices and long lines", "[mesh_readers]")
{
	const TempFiles files("polyfem-obj-surface");
	const int n = 1000;
	std::ostringstream obj;
	for (int i = 0; i < n; ++i)
		obj << (i % 2 ? "  v " : "v ") << i << " 0.5 -2" << (i % 3 ? " 0.1 0.2 0.3\n" : "\r\n");
	obj << "vt 0 0\nvt 1 0\nvn 0 0 1\n  f 1/1/1 2/2/1 3/1/1\nl 1/1 2/2\nl";
	for (int i = 1; i <= n; ++i)
		obj << " " << i;
	obj << "\nl -1 -2\n";
	files.write("surface.obj", obj.str());

	std::vector<std::vector<double>> V, TC, N;
	std::vector<std::vector<int>> F, FTC, FN, L;
	REQUIRE(io::OBJReader::read(files.path("surface.obj"), V, TC, N, F, FTC, FN, L));
	REQUIRE(V.size() == n);
	for (int i = 0; i < n; ++i)
		CHECK(V[i] == std::vector<double>{double(i), 0.5, -2});
	CHECK(F == std::vector<std::vector<int>>{{0, 1, 2}});
	CHECK(FTC == std::vector<std::vector<int>>{{0, 1, 0}});
	REQUIRE(L.size() == 3);
	CHECK(L[0] == std::vector<int>{0, 1});
	REQUIRE(L[1].size() == n);
	for (int i = 0; i < n; ++i)
		CHECK(L[1][i] == i);
	CHECK(L[2] == std::vector<int>{n - 1, n - 2});
}
