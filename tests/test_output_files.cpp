// Tests for output files, checkpoints and statistics.
#include "SmallScene.hpp"
#include "VarFormTestAccess.hpp"

#include <polyfem/io/Checkpoint.hpp>
#include <polyfem/io/MatrixIO.hpp>
#include <polyfem/io/MshReader.hpp>
#include <polyfem/io/MshWriter.hpp>
#include <polyfem/io/OutData.hpp>
#include <polyfem/io/OutStatsData.hpp>
#include <polyfem/mesh/MeshData.hpp>
#include <polyfem/mesh/mesh3D/Mesh3D.hpp>
#include <polyfem/utils/Logger.hpp>

#include <unsupported/Eigen/SparseExtra>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <regex>
#include <set>
#include <sstream>

using namespace polyfem;
using namespace polyfem::test;

namespace
{
	/// A .vtu file: points, cells and all fields, in double precision.
	struct VtuFile
	{
		Eigen::MatrixXd points;
		std::vector<std::vector<int>> cells;
		std::vector<int> types;
		std::map<std::string, Eigen::MatrixXd> fields;

		const Eigen::MatrixXd &field(const std::string &name) const
		{
			CAPTURE(name);
			REQUIRE(fields.count(name) == 1);
			return fields.at(name);
		}
		bool has(const std::string &name) const { return fields.count(name) == 1; }
	};

	std::string attribute(const std::string &tag, const std::string &name)
	{
		std::smatch match;
		return std::regex_search(tag, match, std::regex(name + "=\"([^\"]*)\"")) ? match[1].str() : "";
	}

	/// Reads a .vtu file with raw appended data.
	VtuFile read_vtu(const std::filesystem::path &path)
	{
		CAPTURE(path.string());
		std::ifstream input(path, std::ios::binary);
		REQUIRE(input.good());
		const std::string bytes{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
		const std::string marker = "<AppendedData encoding=\"raw\">\n_";
		const size_t marker_position = bytes.find(marker);
		REQUIRE(marker_position != std::string::npos);
		const std::string header = bytes.substr(0, marker_position);
		const size_t data = marker_position + marker.size();

		VtuFile file;
		std::vector<int> connectivity, offsets;
		const std::regex array("<(Points|/Points|DataArray)([^>]*)>");
		bool in_points = false;
		for (std::sregex_iterator it(header.begin(), header.end(), array), end; it != end; ++it)
		{
			if ((*it)[1] != "DataArray")
			{
				in_points = (*it)[1] == "Points";
				continue;
			}
			const std::string tag = (*it)[2];
			const std::string type = attribute(tag, "type"), name = attribute(tag, "Name");
			const std::string n_components = attribute(tag, "NumberOfComponents");
			const int cols = n_components.empty() ? 1 : std::stoi(n_components);
			const size_t start = data + std::stoull(attribute(tag, "offset"));
			std::uint64_t size = 0;
			REQUIRE(start + sizeof(size) <= bytes.size());
			std::memcpy(&size, bytes.data() + start, sizeof(size));
			REQUIRE(start + sizeof(size) + size <= bytes.size());
			const char *values = bytes.data() + start + sizeof(size);

			if (type == "Float64")
			{
				Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> matrix(size / sizeof(double) / cols, cols);
				std::memcpy(matrix.data(), values, matrix.size() * sizeof(double));
				if (in_points)
					file.points = matrix;
				else
					file.fields[name] = matrix;
			}
			else if (type == "Int32")
			{
				std::vector<std::int32_t> integers(size / sizeof(std::int32_t));
				std::memcpy(integers.data(), values, size);
				(name == "connectivity" ? connectivity : offsets).assign(integers.begin(), integers.end());
			}
			else
			{
				REQUIRE(type == "UInt8");
				for (std::uint64_t i = 0; i < size; ++i)
					file.types.push_back(static_cast<unsigned char>(values[i]));
			}
		}
		REQUIRE(offsets.size() == file.types.size());
		int begin = 0;
		for (const int offset : offsets)
		{
			REQUIRE(offset <= int(connectivity.size()));
			file.cells.emplace_back(connectivity.begin() + begin, connectivity.begin() + offset);
			begin = offset;
		}
		return file;
	}

	/// The time steps listed in a .pvd file.
	std::vector<std::pair<double, std::string>> read_pvd(const std::filesystem::path &path)
	{
		CAPTURE(path.string());
		std::ifstream input(path);
		REQUIRE(input.good());
		const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
		std::vector<std::pair<double, std::string>> steps;
		const std::regex dataset("<DataSet ([^>]*)>");
		for (std::sregex_iterator it(text.begin(), text.end(), dataset), end; it != end; ++it)
			steps.emplace_back(std::stod(attribute((*it)[1], "timestep")), attribute((*it)[1], "file"));
		return steps;
	}

	/// A JSON list with one entry.
	json list(const json &entry)
	{
		json result = json::array();
		result.push_back(entry);
		return result;
	}

	/// Dirichlet values on all sides of the unit square or cube.
	json on_all_sides(const json &value, const bool is_volume)
	{
		json conditions = json::array();
		for (int side = 1; side <= (is_volume ? 6 : 4); ++side)
			conditions.push_back({{"id", side}, {"value", value}});
		return conditions;
	}

	bool is_mixed(const std::string &material)
	{
		return material == "Stokes" || material == "IncompressibleLinearElasticity" || material == "Bilaplacian";
	}

	/// A scene on the given mesh with prescribed values on the whole boundary; mixed problems
	/// have this order for the first space and order one for a pressure.
	json scene_with_boundary_values(const std::string &mesh_path, const std::string &material, const int order, const json &value)
	{
		json parameters = {{"type", material}};
		if (material.find("Elasticity") != std::string::npos)
			parameters.update({{"E", 100}, {"nu", 0.3}});
		if (material == "Stokes")
			parameters.update({{"viscosity", 1}, {"velocity_space_id", 0}, {"pressure_space_id", 1}});
		if (material == "IncompressibleLinearElasticity")
			parameters.update({{"displacement_space_id", 0}, {"pressure_space_id", 1}});
		if (material == "Bilaplacian")
			parameters.update({{"solution_space_id", 0}, {"auxiliary_space_id", 1}});
		json args = small_scene(mesh_path, parameters);
		json condition = {{"id", "all"}, {"value", value}};
		args["space"]["discr_order"] = order;
		if (is_mixed(material))
		{
			args["space"]["discr_order"] = json::array({{{"fe_space", 0}, {"order", order}}, {{"fe_space", 1}, {"order", material == "Bilaplacian" ? order : 1}}});
			condition["fe_space"] = 0;
		}
		args["boundary_conditions"]["dirichlet_boundary"] = list(condition);
		return args;
	}

	/// A neo-Hookean solid that expands with its temperature, which is the second space.
	json heated_solid(const double lambda, const double mu, const double T0, const json &alpha)
	{
		return {{"type", "ThermoElasticity"}, {"T0", T0}, {"alpha", alpha}, {"displacement_space_id", 0}, {"temperature_space_id", 1}, {"elastic_material", {{"type", "NeoHookean"}, {"lambda", lambda}, {"mu", mu}}}, {"rho", 1}};
	}

	/// The unit cube split into the six pyramids over its faces.
	void write_pyramid_cube(const std::filesystem::path &path)
	{
		std::ofstream out(path);
		out << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n9\n"
			   "1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n5 0 0 1\n6 1 0 1\n7 1 1 1\n8 0 1 1\n9 0.5 0.5 0.5\n"
			   "$EndNodes\n$Elements\n6\n"
			   "1 7 2 1 1 1 2 3 4 9\n"
			   "2 7 2 1 1 5 8 7 6 9\n"
			   "3 7 2 1 1 1 5 6 2 9\n"
			   "4 7 2 1 1 4 3 7 8 9\n"
			   "5 7 2 1 1 1 4 8 5 9\n"
			   "6 7 2 1 1 2 6 7 3 9\n"
			   "$EndElements\n";
		REQUIRE(out.good());
	}

	/// A 3x3x3 grid of hexahedra whose central cell is stored as a general polyhedron.
	mesh::MeshData polyhedral_mesh_data()
	{
		const GridMesh grid = grid_mesh(Cell::Hex, 3);
		Eigen::MatrixXd vertices(grid.vertices.size(), 3);
		for (size_t i = 0; i < grid.vertices.size(); ++i)
			vertices.row(i) = grid.vertices[i];
		Eigen::MatrixXi cells(grid.cells.size(), 8);
		for (size_t c = 0; c < grid.cells.size(); ++c)
			for (int j = 0; j < 8; ++j)
				cells(c, j) = grid.cells[c][j];

		const auto hexes = mesh::Mesh::create(mesh::MeshData(vertices, cells));
		const auto &mesh = dynamic_cast<const mesh::Mesh3D &>(*hexes);
		mesh::MeshData data(vertices, cells);
		data.faces.resize(mesh.n_faces());
		for (int f = 0; f < mesh.n_faces(); ++f)
			for (int j = 0; j < mesh.n_face_vertices(f); ++j)
				data.faces[f].push_back(mesh.face_vertex(f, j));
		data.cell_faces.resize(mesh.n_cells());
		data.cell_face_orientations.resize(mesh.n_cells());
		data.cell_kernel_points.resize(mesh.n_cells(), 3);
		data.cell_is_hex.assign(mesh.n_cells(), true);
		data.cell_is_hex[13] = false;
		for (int c = 0; c < mesh.n_cells(); ++c)
		{
			for (int j = 0; j < mesh.n_cell_faces(c); ++j)
			{
				data.cell_faces[c].push_back(mesh.cell_face(c, j));
				data.cell_face_orientations[c].push_back(mesh.cell_face_orientation(c, j));
			}
			data.cell_kernel_points.row(c) = mesh.kernel(c);
		}
		return data;
	}

	/// Volume of the linear cells of a .vtu file (tetrahedra, hexahedra).
	double volume(const VtuFile &file)
	{
		const auto tet = [&](const int a, const int b, const int c, const int d) {
			const Eigen::RowVector3d ab = file.points.row(b) - file.points.row(a), ac = file.points.row(c) - file.points.row(a), ad = file.points.row(d) - file.points.row(a);
			return std::abs(ab.cross(ac).dot(ad)) / 6;
		};
		double sum = 0;
		for (size_t i = 0; i < file.cells.size(); ++i)
		{
			const std::vector<int> &v = file.cells[i];
			CAPTURE(i, file.types[i], v.size());
			if (v.size() == 4)
				sum += tet(v[0], v[1], v[2], v[3]);
			else
			{
				REQUIRE(v.size() == 8);
				// A hexahedron with planar faces is five tetrahedra.
				sum += tet(v[0], v[1], v[3], v[4]) + tet(v[1], v[2], v[3], v[6]) + tet(v[1], v[4], v[5], v[6])
					   + tet(v[3], v[4], v[6], v[7]) + tet(v[1], v[3], v[4], v[6]);
			}
		}
		return sum;
	}

	/// Area of the triangles of a .vtu file.
	double area(const VtuFile &file)
	{
		double sum = 0;
		for (const std::vector<int> &v : file.cells)
		{
			REQUIRE(v.size() == 3);
			const Eigen::RowVector3d ab = file.points.row(v[1]) - file.points.row(v[0]), ac = file.points.row(v[2]) - file.points.row(v[0]);
			sum += ab.cross(ac).norm() / 2;
		}
		return sum;
	}

	/// All numbers of a text file.
	Eigen::MatrixXd read_table(const std::filesystem::path &path)
	{
		CAPTURE(path.string());
		REQUIRE(std::filesystem::exists(path));
		Eigen::MatrixXd values;
		REQUIRE(io::read_matrix(path.string(), values));
		return values;
	}

	std::string read_text(const std::filesystem::path &path)
	{
		CAPTURE(path.string());
		std::ifstream input(path);
		REQUIRE(input.good());
		return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
	}
} // namespace

TEST_CASE("the maximum gradient error is the maximum over all elements", "[output_files][statistics]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	const bool is_volume = cell == Cell::Tet;
	const int dim = is_volume ? 3 : 2;

	// The gradient is largest in the first element and small in the last one.
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(cell, 3)), {{"type", "Laplacian"}});
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides("exp(-5*(x+y+z))", is_volume);
	const SceneResult result = run_scene(args);
	const auto &form = *result.state->variational_formulation;
	const VarFormDebugData data = VarFormTestAccess::debug_data(form);

	// Linear elements: solve for the gradient from the vertex values.
	double expected = 0;
	for (const basis::ElementBases &element : *data.bases)
	{
		Eigen::MatrixXd system(dim + 1, dim + 1);
		Eigen::VectorXd values(dim + 1);
		REQUIRE(element.bases.size() == dim + 1);
		for (int i = 0; i <= dim; ++i)
		{
			const auto &global = element.bases[i].global();
			REQUIRE(global.size() == 1);
			system.row(i) << 1, global[0].node;
			values(i) = result.solution(global[0].index);
		}
		expected = std::max(expected, Eigen::VectorXd(system.fullPivLu().solve(values)).tail(dim).norm());
	}
	REQUIRE(expected > 1.5 * result.solution.maxCoeff());

	const io::OutStatsData stats = result.state->variational_formulation->compute_errors(result.solution);
	CHECK(stats.grad_max_err == Catch::Approx(expected).epsilon(1e-10));
	CHECK(stats.linf_err <= result.solution.maxCoeff());
}

TEST_CASE("the time series of a continued simulation keeps the physical times", "[output_files][checkpoint]")
{
	const int threads = GENERATE(1, 2); // the time steps are written asynchronously with more than one thread
	const int skip_frame = GENERATE(1, 2);
	CAPTURE(threads, skip_frame);
	const double t0 = 2, dt = 0.25;
	const int steps = 6, checkpoint_step = 2;

	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "Laplacian"}});
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides("x*t", false);
	args["initial_conditions"]["solution"] = list({{"id", 1}, {"value", "2*x"}});
	args["time"] = {{"t0", t0}, {"dt", dt}, {"time_steps", steps}};
	args["solver"]["max_threads"] = threads;
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.pvd"}, {"skip_frame", skip_frame}};
	args["output"]["checkpoint"]["path"] = "checkpoint_{:d}.h5";
	run_scene(args);
	const auto uninterrupted = read_pvd(directory.path() / "result.pvd");

	REQUIRE(uninterrupted.size() == steps / skip_frame + 1);
	for (size_t i = 0; i < uninterrupted.size(); ++i)
		CHECK(uninterrupted[i].first == Catch::Approx(t0 + i * skip_frame * dt));

	std::filesystem::remove(directory.path() / "result.pvd");
	{
		const io::CheckpointReader checkpoint(directory.path() / fmt::format("checkpoint_{:d}.h5", checkpoint_step));
		State state;
		state.init(checkpoint, true);
		state.load_mesh();
		Eigen::MatrixXd solution;
		state.solve(solution);
	}
	const auto continued = read_pvd(directory.path() / "result.pvd");
	REQUIRE(continued.size() == uninterrupted.size());
	for (size_t i = 0; i < continued.size(); ++i)
	{
		CAPTURE(i);
		CHECK(continued[i].first == Catch::Approx(uninterrupted[i].first));
		CHECK(continued[i].second == uninterrupted[i].second);
	}
}

TEST_CASE("cubic and quartic tetrahedra are written in the node order of VTK", "[output_files][paraview]")
{
	// Barycentric indices (order times the reference coordinates) of the points of
	// VTK_LAGRANGE_TETRAHEDRON, from vtkHigherOrderTetra::BarycentricIndex.
	const std::vector<Eigen::RowVector3i> vtk_order_3 = {
		{0, 0, 0}, {3, 0, 0}, {0, 3, 0}, {0, 0, 3}, //
		{1, 0, 0},
		{2, 0, 0},
		{2, 1, 0},
		{1, 2, 0},
		{0, 2, 0},
		{0, 1, 0},
		{0, 0, 1},
		{0, 0, 2},
		{2, 0, 1},
		{1, 0, 2},
		{0, 2, 1},
		{0, 1, 2}, //
		{1, 0, 1},
		{1, 1, 1},
		{0, 1, 1},
		{1, 1, 0}};
	const std::vector<Eigen::RowVector3i> vtk_order_4 = {
		{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}, //
		{1, 0, 0},
		{2, 0, 0},
		{3, 0, 0},
		{3, 1, 0},
		{2, 2, 0},
		{1, 3, 0},
		{0, 3, 0},
		{0, 2, 0},
		{0, 1, 0}, //
		{0, 0, 1},
		{0, 0, 2},
		{0, 0, 3},
		{3, 0, 1},
		{2, 0, 2},
		{1, 0, 3},
		{0, 3, 1},
		{0, 2, 2},
		{0, 1, 3}, //
		{1, 0, 1},
		{2, 0, 1},
		{1, 0, 2},
		{1, 2, 1},
		{1, 1, 2},
		{2, 1, 1},
		{0, 1, 1},
		{0, 1, 2},
		{0, 2, 1},
		{1, 1, 0},
		{1, 2, 0},
		{2, 1, 0}, //
		{1, 1, 1}};

	const int order = GENERATE(3, 4);
	CAPTURE(order);
	const std::vector<Eigen::RowVector3i> &expected = order == 3 ? vtk_order_3 : vtk_order_4;

	GridMesh mesh;
	mesh.type = Cell::Tet;
	mesh.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
	mesh.cells = {{0, 1, 2, 3}};
	mesh.bodies = {1};
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", mesh), {{"type", "Laplacian"}});
	args["space"]["discr_order"] = order;
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", "all"}, {"value", "x*y+2*y*z-z"}});
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"]["file_name"] = "result.vtu";
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const VtuFile file = read_vtu(directory.path() / "result.vtu");
	REQUIRE(file.cells.size() == 1);
	CHECK(file.types[0] == 71);
	REQUIRE(file.cells[0].size() == expected.size());
	const Eigen::MatrixXd &solution = file.field("solution");
	// The first vertex of the cell does not have to be the first one of the input.
	const Eigen::RowVector3d origin = file.points.row(file.cells[0][0]);
	Eigen::Matrix3d edges;
	for (int d = 0; d < 3; ++d)
		edges.row(d) = file.points.row(file.cells[0][d + 1]) - origin;
	REQUIRE(edges.determinant() == Catch::Approx(1));
	for (size_t i = 0; i < expected.size(); ++i)
	{
		CAPTURE(i);
		const Eigen::RowVector3d point = file.points.row(file.cells[0][i]);
		CHECK((point - origin - expected[i].cast<double>() / order * edges).norm() < 1e-10);
		CHECK(solution(file.cells[0][i]) == Catch::Approx(point(0) * point(1) + 2 * point(1) * point(2) - point(2)).margin(1e-10));
	}
}

TEST_CASE("the message about an inverted element names its type", "[output_files][statistics]")
{
	const TempDirectory directory;
	const std::string mesh_path = (directory.path() / "mesh.msh").string();
	const std::string type = GENERATE("Pyramid", "Prism", "RegularBoundaryCube", "RegularInteriorCube");
	CAPTURE(type);
	if (type == "Pyramid")
	{
		std::ofstream(mesh_path) << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n5\n1 0 0 0\n2 1 0 0\n3 1 1 0\n4 0 1 0\n5 0.5 0.5 -1\n$EndNodes\n"
									"$Elements\n1\n1 7 2 1 1 1 2 3 4 5\n$EndElements\n";
	}
	else if (type == "Prism")
	{
		std::ofstream(mesh_path) << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n6\n1 0 0 0\n2 1 0 0\n3 0 1 0\n4 0 0 -1\n5 1 0 -1\n6 0 1 -1\n$EndNodes\n"
									"$Elements\n1\n1 6 2 1 1 1 2 3 4 5 6\n$EndElements\n";
	}
	else
	{
		// Move one corner of a boundary or of the interior cell across the cell.
		const bool interior = type == "RegularInteriorCube";
		GridMesh grid = grid_mesh(Cell::Quad, interior ? 5 : 2);
		if (interior)
			grid.vertices[2 * 6 + 2] = Eigen::Vector3d(0.75, 0.75, 0);
		else
			grid.vertices[4] = Eigen::Vector3d(-0.5, -0.5, 0);
		write_msh(mesh_path, grid);
	}

	json args = small_scene(mesh_path, {{"type", "Laplacian"}});
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", "all"}, {"value", 0}});
	CHECK_THROWS_WITH(run_scene(args), Catch::Matchers::ContainsSubstring("is flipped, type " + type));
}

TEST_CASE("the volume output contains the polyhedral cells", "[output_files][paraview]")
{
	const bool high_order = GENERATE(true, false);
	CAPTURE(high_order);
	const TempDirectory directory;
	json args = small_scene("", {{"type", "Laplacian"}});
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", "all"}, {"value", "1+x-2*y+3*z"}});
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.vtu"}, {"high_order_mesh", high_order}};
	State state;
	state.init(args, true);
	state.variational_formulation->set_mesh(mesh::Mesh::create(polyhedral_mesh_data()));
	Eigen::MatrixXd solution;
	state.solve(solution);
	REQUIRE(VarFormTestAccess::mesh(*state.variational_formulation).is_polytope(13));
	state.variational_formulation->export_data(solution);

	const VtuFile file = read_vtu(directory.path() / "result.vtu");
	CHECK(volume(file) == Catch::Approx(1).epsilon(1e-10));
	const Eigen::MatrixXd &values = file.field("solution");
	REQUIRE(values.rows() == file.points.rows());
	for (const std::vector<int> &cell : file.cells)
	{
		REQUIRE(!cell.empty());
		for (const int v : cell)
			CHECK(values(v) == Catch::Approx(1 + file.points(v, 0) - 2 * file.points(v, 1) + 3 * file.points(v, 2)).margin(1e-6));
	}
}

TEST_CASE("the traction force on every type of face is the stress times the area", "[output_files][paraview]")
{
	const std::string cells = GENERATE("tet", "hex", "prism", "pyramid");
	CAPTURE(cells);
	const TempDirectory directory;
	const std::string mesh_path = (directory.path() / "mesh.msh").string();
	if (cells == "pyramid")
		write_pyramid_cube(mesh_path);
	else
		write_msh(mesh_path, grid_mesh(cells == "tet" ? Cell::Tet : (cells == "hex" ? Cell::Hex : Cell::Prism), 1));

	// The box remains a box, so the normals do not change.
	const double lambda = 3, mu = 2;
	const Eigen::RowVector3d strain(1e-2, -2e-2, 3e-2);
	json args = small_scene(mesh_path, {{"type", "LinearElasticity"}, {"lambda", lambda}, {"mu", mu}});
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides({"0.01*x", "-0.02*y", "0.03*z"}, true);
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.vtu"}, {"volume", false}, {"surface", true}, {"fields", {"traction_force", "normals"}}};
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const Eigen::RowVector3d stress = (lambda * strain.sum() + 2 * mu * strain.array()).matrix();
	const VtuFile file = read_vtu(directory.path() / "result_surf.vtu");
	const Eigen::MatrixXd &traction = file.field("traction_force");
	REQUIRE(traction.rows() == file.points.rows());
	REQUIRE(!file.cells.empty());
	const bool triangles = cells == "tet";
	for (const std::vector<int> &cell : file.cells)
	{
		REQUIRE(cell.size() == 3);
		const Eigen::RowVector3d a = file.points.row(cell[0]), b = file.points.row(cell[1]), c = file.points.row(cell[2]);
		int axis;
		const Eigen::RowVector3d normal = (b - a).cross(c - a);
		normal.cwiseAbs().maxCoeff(&axis);
		const double sign = (a + b + c)(axis) / 3 > 0.5 ? 1 : -1;
		const double area = triangles || (cells == "prism" && axis == 2) ? 0.5 : 1;
		Eigen::RowVector3d expected = Eigen::RowVector3d::Zero();
		expected(axis) = sign * stress(axis) * area;
		for (const int v : cell)
		{
			CAPTURE(axis, sign, traction.row(v));
			CHECK((traction.row(v) - expected).norm() < 1e-10);
		}
	}
}

TEST_CASE("the normals of a deformed surface are those of the deformed faces", "[output_files][paraview]")
{
	// A linear displacement maps planes to planes.
	const Cell cell = GENERATE(Cell::Tet, Cell::Hex);
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(cell, 2)), {{"type", "LinearElasticity"}, {"E", 1}, {"nu", 0.3}});
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides({"0.1*x+0.2*y", "-0.1*y+0.3*z", "0.2*x+0.1*z"}, true);
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.vtu"}, {"volume", false}, {"surface", true}, {"fields", {"displaced_normals", "normals", "solution"}}};
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const VtuFile file = read_vtu(directory.path() / "result_surf.vtu");
	const Eigen::MatrixXd &normals = file.field("normals"), &displaced = file.field("displaced_normals");
	const Eigen::MatrixXd deformed = file.points + file.field("solution");
	REQUIRE(displaced.rows() == file.points.rows());
	REQUIRE(!file.cells.empty());
	for (const std::vector<int> &face : file.cells)
	{
		REQUIRE(face.size() == 3);
		const auto normal = [&face](const Eigen::MatrixXd &points) {
			const Eigen::RowVector3d a = points.row(face[0]), b = points.row(face[1]), c = points.row(face[2]);
			return Eigen::RowVector3d((b - a).cross(c - a).normalized());
		};
		for (const int v : face)
		{
			const double sign = normals.row(v).dot(normal(file.points)) > 0 ? 1 : -1; // orientation of the triangle in the file
			CHECK((displaced.row(v) - sign * normal(deformed)).norm() < 1e-9);
		}
	}
}

TEST_CASE("Gmsh files written by polyfem keep the coordinates and the cells", "[output_files][msh]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Quad, Cell::Tet, Cell::Hex, Cell::Prism);
	const bool binary = GENERATE(true, false);
	const bool is_volume = cell != Cell::Triangle && cell != Cell::Quad;
	CAPTURE(int(cell), binary);

	const GridMesh grid = grid_mesh(cell, 2, [](const Eigen::Vector3d &x) -> Eigen::Vector3d {
		return 1.2345678901234567 * x + Eigen::Vector3d(1000.0 / 3, 1e-7 / 3, 0);
	});
	const int dim = is_volume ? 3 : 2;
	Eigen::MatrixXd vertices(grid.vertices.size(), dim);
	for (size_t i = 0; i < grid.vertices.size(); ++i)
		vertices.row(i) = grid.vertices[i].head(dim);
	Eigen::MatrixXi cells(grid.cells.size(), grid.cells[0].size());
	for (size_t c = 0; c < grid.cells.size(); ++c)
		for (int j = 0; j < cells.cols(); ++j)
			cells(c, j) = grid.cells[c][j];

	// The edges of a cell do not depend on where the vertex order starts.
	const auto edges = [&](const Eigen::RowVectorXi &v) {
		std::vector<std::pair<int, int>> pairs;
		if (cell == Cell::Triangle)
			pairs = {{0, 1}, {1, 2}, {2, 0}};
		else if (cell == Cell::Quad)
			pairs = {{0, 1}, {1, 2}, {2, 3}, {3, 0}};
		else if (cell == Cell::Tet)
			pairs = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};
		else if (cell == Cell::Hex)
			pairs = {{0, 1}, {1, 2}, {2, 3}, {3, 0}, {4, 5}, {5, 6}, {6, 7}, {7, 4}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
		else
			pairs = {{0, 1}, {1, 2}, {2, 0}, {3, 4}, {4, 5}, {5, 3}, {0, 3}, {1, 4}, {2, 5}};
		std::set<std::pair<int, int>> result;
		for (const auto &[a, b] : pairs)
			result.insert(std::minmax(v(a), v(b)));
		return result;
	};

	const TempDirectory directory;
	const std::string path = (directory.path() / "mesh.msh").string();
	const auto check_file = [&](const std::vector<int> &bodies) {
		Eigen::MatrixXd read_vertices;
		Eigen::MatrixXi read_cells;
		std::vector<std::vector<int>> elements;
		std::vector<std::vector<double>> weights;
		std::vector<int> read_bodies;
		REQUIRE(io::MshReader::load(path, read_vertices, read_cells, elements, weights, read_bodies));
		REQUIRE(read_vertices.rows() == vertices.rows());
		REQUIRE(read_vertices.cols() >= dim);
		// Coordinates of size 1000/3; the text format has six digits.
		CHECK((read_vertices.leftCols(dim) - vertices).cwiseAbs().maxCoeff() < (binary ? 4e-13 : 2e-3));
		REQUIRE(read_cells.rows() == cells.rows());
		REQUIRE(read_cells.cols() == cells.cols());
		for (int c = 0; c < cells.rows(); ++c)
			CHECK(edges(read_cells.row(c)) == edges(cells.row(c)));
		CHECK(read_bodies == (bodies.empty() ? std::vector<int>(cells.rows(), 0) : bodies));
	};

	io::MshWriter::write(path, vertices, cells, {}, is_volume, binary);
	check_file({});

	io::MshWriter::write(path, *mesh::Mesh::create(mesh::MeshData(vertices, cells)), binary);
	check_file({});

	// Ids that are not sorted, with gaps and with the default 0.
	std::vector<int> bodies(cells.rows());
	for (int c = 0; c < cells.rows(); ++c)
		bodies[c] = std::array<int, 3>{{7, 0, 3}}[c % 3];
	io::MshWriter::write(path, vertices, cells, bodies, is_volume, binary);
	check_file(bodies);
}

TEST_CASE("a transient simulation with an obstacle continues from a checkpoint", "[output_files][checkpoint]")
{
	const bool reorder = GENERATE(false, true);
	const int order = GENERATE(1, 2);
	CAPTURE(reorder, order);

	const TempDirectory directory;
	const std::string block = directory.write("block.msh", grid_mesh(Cell::Triangle, 2));
	const std::string floor = directory.write("floor.msh", grid_mesh(Cell::Triangle, 1, [](const Eigen::Vector3d &x) -> Eigen::Vector3d {
												  return Eigen::Vector3d(4 * x.x() - 1.5, 0.5 * x.y() - 0.52, 0);
											  }));
	json args = small_scene(block, {{"type", "NeoHookean"}, {"E", 1e4}, {"nu", 0.3}, {"rho", 1000}});
	args["geometry"] = json::array({{{"mesh", block}}, {{"mesh", floor}, {"is_obstacle", true}, {"surface_selection", 7}}});
	args["space"]["discr_order"] = order;
	args["boundary_conditions"]["rhs"] = {0, 9.81};
	args["boundary_conditions"]["obstacle_displacements"] = list({{"id", 7}, {"value", {"0.05*t", "0.2*t"}}});
	args["contact"] = {{"enabled", true}, {"dhat", 1e-2}};
	args["time"] = {{"dt", 0.02}, {"time_steps", 6}};
	args["output"]["directory"] = directory.path().string();
	args["output"]["checkpoint"]["path"] = "checkpoint_{:d}.h5";
	const SceneResult full = run_scene(args);
	const VarFormDebugData full_data = VarFormTestAccess::debug_data(*full.state->variational_formulation);
	const int n_obstacle = full_data.n_obstacle_vertices, n_nodes = full_data.n_bases - n_obstacle;
	REQUIRE(n_obstacle > 0);
	REQUIRE(full_data.mesh_nodes->n_nodes() == n_nodes);

	const std::filesystem::path path = directory.path() / "checkpoint_3.h5";
	const io::CheckpointReader checkpoint(path);
	json continuation = checkpoint.config();
	continuation["input"]["checkpoint"]["reorder"] = reorder;
	SceneResult resumed;
	resumed.state = std::make_unique<State>();
	resumed.state->init(continuation, checkpoint, true);
	resumed.state->load_mesh();
	resumed.state->solve(resumed.solution);
	const VarFormDebugData resumed_data = VarFormTestAccess::debug_data(*resumed.state->variational_formulation);
	REQUIRE(resumed.solution.size() == full.solution.size());
	REQUIRE(resumed_data.n_obstacle_vertices == n_obstacle);

	// Every node of the input mesh is ordered; the obstacle vertices follow.
	const std::vector<int> ordering = checkpoint.read_int_vector("/checkpoint/state/orderings/primary");
	CHECK(ordering.size() == n_nodes);

	const Eigen::MatrixXd expected = full.nodal(2), actual = resumed.nodal(2);
	REQUIRE(expected.topRows(n_nodes).cwiseAbs().maxCoeff() > 1e-3);
	CHECK((expected.bottomRows(n_obstacle).col(1).array() - 0.2 * 0.12).abs().maxCoeff() < 1e-10);
	CHECK((expected - actual).bottomRows(n_obstacle).cwiseAbs().maxCoeff() < 1e-10);
	for (int i = 0; i < n_nodes; ++i)
	{
		const RowVectorNd position = full_data.mesh_nodes->node_position(i);
		for (int j = 0; j < n_nodes; ++j)
			if ((resumed_data.mesh_nodes->node_position(j) - position).norm() < 1e-8)
				CHECK((expected.row(i) - actual.row(j)).norm() < 1e-6);
	}
}

TEST_CASE("the reordered solution has one row per vertex of the input mesh", "[output_files][data]")
{
	const std::string material = GENERATE("Laplacian", "LinearElasticity", "Stokes", "Bilaplacian");
	const int order = GENERATE(1, 2);
	CAPTURE(material, order);
	if (material == "Stokes" && order == 1)
		return; // equal orders are not stable

	// The vertices 0 and 10 do not belong to any cell.
	GridMesh grid = grid_mesh(Cell::Triangle, 2);
	grid.vertices.insert(grid.vertices.begin(), Eigen::Vector3d(0.3, 0.4, 0));
	grid.vertices.emplace_back(0.6, 0.7, 0);
	for (std::vector<int> &cell : grid.cells)
		for (int &v : cell)
			++v;

	const TempDirectory directory;
	const bool is_vector = material == "LinearElasticity" || material == "Stokes";
	// Linear fields that solve the equations, also with zero divergence.
	json args = scene_with_boundary_values(directory.write("mesh.msh", grid), material, order, is_vector ? json{"1+x+2*y", "3+4*x-y"} : json("1+x+2*y"));
	args["output"]["directory"] = directory.path().string();
	args["output"]["data"] = {{"solution", "solution.txt"}, {"nodes", "nodes.txt"}, {"advanced", {{"reorder_nodes", true}}}};
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	// operator>> does not read nan.
	const auto read = [&](const std::string &name, const int cols) {
		std::ifstream input(directory.path() / name);
		std::vector<double> values;
		std::string value;
		while (input >> value)
			values.push_back(std::stod(value));
		REQUIRE(values.size() % cols == 0);
		return Eigen::MatrixXd(Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(values.data(), values.size() / cols, cols));
	};
	const Eigen::MatrixXd solution = read("solution.txt", is_vector ? 2 : 1), nodes = read("nodes.txt", 2);
	REQUIRE(solution.rows() == grid.vertices.size());
	REQUIRE(nodes.rows() == grid.vertices.size());
	for (int i = 0; i < solution.rows(); ++i)
	{
		CAPTURE(i);
		if (i == 0 || i == 10)
		{
			CHECK(solution.row(i).array().isNaN().all());
			CHECK(nodes.row(i).array().isNaN().all());
			continue;
		}
		const Eigen::Vector3d &x = grid.vertices[i];
		CHECK((nodes.row(i) - x.head(2).transpose()).norm() < 1e-12);
		if (material == "Bilaplacian" && x(0) == 0.5 && x(1) == 0.5)
			continue; // the natural condition is a zero normal derivative
		CHECK(solution(i, 0) == Catch::Approx(1 + x(0) + 2 * x(1)).epsilon(1e-8));
		if (is_vector)
			CHECK(solution(i, 1) == Catch::Approx(3 + 4 * x(0) - x(1)).epsilon(1e-8));
	}
}

TEST_CASE("matrix files keep all digits and report errors", "[output_files][data]")
{
	const std::string extension = GENERATE(".txt", ".bin", "");
	CAPTURE(extension);
	const TempDirectory directory;
	const std::string path = (directory.path() / ("matrix" + extension)).string();
	Eigen::MatrixXd values(2, 3);
	values << 0.1 + 0.2, 1.0 / 3, -1e-300 / 7, 123456789.123456789, std::nextafter(1.0, 2.0), 1e300 / 3;
	REQUIRE(io::write_matrix(path, values));
	Eigen::MatrixXd read;
	REQUIRE(io::read_matrix(path, read));
	CHECK(read == values);

	CHECK_FALSE(io::write_matrix((directory.path() / "missing" / ("matrix" + extension)).string(), values));
#ifdef __linux__
	// Opening this device works, every write to it fails.
	CHECK_FALSE(io::write_matrix_ascii("/dev/full", values));
	CHECK_FALSE(io::write_matrix_binary("/dev/full", values));
	CHECK_FALSE(io::write_sparse_matrix_csv("/dev/full", values.sparseView()));
#endif
}

TEST_CASE("the output of the boundary cells leaves out the interior cells", "[output_files][paraview]")
{
	const bool high_order = GENERATE(true, false);
	const Cell cell = GENERATE(Cell::Hex, Cell::Tet);
	CAPTURE(high_order, int(cell));
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(cell, 3)), {{"type", "Laplacian"}});
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", "all"}, {"value", "1+x-2*y+3*z"}});
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.vtu"}, {"high_order_mesh", high_order}, {"vismesh_rel_area", 1}};
	args["output"]["advanced"]["vis_boundary_only"] = true;
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const mesh::Mesh &mesh = VarFormTestAccess::mesh(*result.state->variational_formulation);
	int n_boundary = 0;
	for (int e = 0; e < mesh.n_elements(); ++e)
		n_boundary += mesh.is_boundary_element(e);
	if (cell == Cell::Hex)
		REQUIRE(n_boundary == 26);
	REQUIRE(n_boundary < mesh.n_elements());

	const VtuFile file = read_vtu(directory.path() / "result.vtu");
	CHECK(volume(file) == Catch::Approx(double(n_boundary) / mesh.n_elements()).epsilon(1e-10));
	const Eigen::MatrixXd &values = file.field("solution");
	REQUIRE(values.rows() == file.points.rows());
	for (int i = 0; i < values.rows(); ++i)
		CHECK(values(i) == Catch::Approx(1 + file.points(i, 0) - 2 * file.points(i, 1) + 3 * file.points(i, 2)).margin(1e-8));
}

TEST_CASE("the stress fields have the correct names", "[output_files][paraview]")
{
	const std::vector<std::string> requested = GENERATE(
		std::vector<std::string>{}, std::vector<std::string>{"cauchy_stress", "von_mises"}, std::vector<std::string>{"cauchy_stess", "von_mises"});
	CAPTURE(requested);
	const double lambda = 3, mu = 2;
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "LinearElasticity"}, {"lambda", lambda}, {"mu", mu}});
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides({"0.01*x+0.02*y", "0.03*y"}, false);
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.vtu"}, {"options", {{"tensor_values", true}, {"scalar_values", true}}}};
	if (!requested.empty())
		args["output"]["paraview"]["fields"] = requested;
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const VtuFile file = read_vtu(directory.path() / "result.vtu");
	for (const auto &[name, values] : file.fields)
	{
		CAPTURE(name);
		CHECK(name.find("stess") == std::string::npos);
		if (!requested.empty())
			CHECK((name == "cauchy_stress_1" || name == "cauchy_stress_2" || name == "von_mises"));
	}
	const Eigen::MatrixXd &stress = file.field("cauchy_stress_1");
	REQUIRE(stress.rows() == file.points.rows());
	for (int i = 0; i < stress.rows(); ++i)
	{
		CHECK(stress(i, 0) == Catch::Approx(lambda * 0.04 + 2 * mu * 0.01).epsilon(1e-8));
		CHECK(stress(i, 1) == Catch::Approx(mu * 0.02).epsilon(1e-8));
	}
}

TEST_CASE("the size of curved prisms and pyramids is the length of their edges", "[output_files][statistics]")
{
	const bool pyramid = GENERATE(false, true);
	CAPTURE(pyramid);
	const TempDirectory directory;
	const std::string path = (directory.path() / "mesh.msh").string();
	if (pyramid)
		write_pyramid_cube(path);
	else
		write_msh(path, grid_mesh(Cell::Prism, 1));
	json args = small_scene(path, {{"type", "Laplacian"}});
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", "all"}, {"value", 0}});
	const SceneResult result = run_scene(args);
	const VarFormDebugData data = VarFormTestAccess::debug_data(*result.state->variational_formulation);

	io::OutStatsData stats;
	stats.compute_mesh_size(*data.mesh, *data.geometry_bases, 10, /*use_curved_mesh_size=*/true);
	const double diagonal = std::sqrt(2), lateral = std::sqrt(3) / 2;
	// A prism has two triangles 1, 1, sqrt(2) and three heights, a pyramid four sides and four lateral edges.
	CHECK(stats.mesh_size == Catch::Approx(pyramid ? 1 : diagonal).epsilon(1e-6));
	CHECK(stats.min_edge_length == Catch::Approx(pyramid ? lateral : 1).epsilon(1e-6));
	CHECK(stats.average_edge_length == Catch::Approx(pyramid ? (4 + 4 * lateral) / 8 : (7 + 2 * diagonal) / 9).epsilon(1e-6));
}

TEST_CASE("the output on a grid covers a bar that is thinner than the spacing", "[output_files][data]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	const std::string material = GENERATE("Laplacian", "LinearElasticity", "Stokes");
	const bool is_volume = cell == Cell::Tet, is_scalar = material == "Laplacian";
	CAPTURE(is_volume, material);
	const int dim = is_volume ? 3 : 2;
	const TempDirectory directory;
	const GridMesh bar = grid_mesh(cell, 3, [](const Eigen::Vector3d &x) -> Eigen::Vector3d { return {x.x(), 0.1 * x.y(), 0.1 * x.z()}; });
	// The velocity has zero divergence.
	json value = {"1+x+2*y", "3+4*x-y"};
	if (is_volume)
		value.push_back("x+y");
	json args = scene_with_boundary_values(directory.write("mesh.msh", bar), material, 2, is_scalar ? value[0] : value);
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"]["file_name"] = "result.vtu";
	args["output"]["advanced"]["sol_on_grid"] = 0.25;
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const Eigen::MatrixXd points = read_table(directory.path() / "result.vtu_grid.txt");
	const Eigen::MatrixXd values = read_table(directory.path() / "result.vtu_sol.txt");
	REQUIRE(points.rows() == 5);
	REQUIRE(values.rows() == 5);
	REQUIRE(values.cols() == (is_scalar ? 1 : dim));
	for (int i = 0; i < 5; ++i)
	{
		const double x = points(i, 0), y = points(i, 1);
		CAPTURE(i, x, y);
		CHECK(x == Catch::Approx(0.25 * i).margin(1e-12));
		CHECK((points.row(i).tail(dim - 1).array() - 0.05).abs().maxCoeff() < 1e-12);
		CHECK(values(i, 0) == Catch::Approx(1 + x + 2 * y).epsilon(1e-8));
		if (!is_scalar)
			CHECK(values(i, 1) == Catch::Approx(3 + 4 * x - y).epsilon(1e-8));
	}
}

TEST_CASE("the output on a grid contains the displacement of a heated body", "[output_files][data]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 3)), heated_solid(3, 2, 300, 1e-4));
	// A constant strain at the reference temperature.
	args["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", "all"}, {"fe_space", 0}, {"value", {"0.1*x+0.2*y", "0.05*y"}}},
																	 {{"id", "all"}, {"fe_space", 1}, {"value", 300}}});
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"]["file_name"] = "result.vtu";
	args["output"]["advanced"]["sol_on_grid"] = 0.25;
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const Eigen::MatrixXd points = read_table(directory.path() / "result.vtu_grid.txt");
	const Eigen::MatrixXd values = read_table(directory.path() / "result.vtu_sol.txt"), gradients = read_table(directory.path() / "result.vtu_grad.txt");
	REQUIRE(points.rows() == 25);
	REQUIRE(values.rows() == 25);
	REQUIRE(values.cols() == 2);
	REQUIRE(gradients.rows() == 25);
	for (int i = 0; i < points.rows(); ++i)
	{
		CAPTURE(i, points.row(i));
		CHECK(values(i, 0) == Catch::Approx(0.1 * points(i, 0) + 0.2 * points(i, 1)).margin(1e-8));
		CHECK(values(i, 1) == Catch::Approx(0.05 * points(i, 1)).margin(1e-8));
		CHECK((gradients.row(i) - Eigen::RowVector4d(0.1, 0.2, 0, 0.05)).norm() < 1e-7);
	}
	// The displacement has its own name in the other files.
	const VtuFile file = read_vtu(directory.path() / "result.vtu");
	CHECK(file.has("displacement"));
	CHECK_FALSE(file.has("solution"));
}

TEST_CASE("the stress of a heated body belongs to the elastic part of the deformation", "[output_files][paraview]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Tet);
	const std::string state = GENERATE("free expansion", "uniform temperature", "variable temperature");
	CAPTURE(int(cell), state);
	const bool is_volume = cell == Cell::Tet, is_uniform = state != "variable temperature";
	const int dim = is_volume ? 3 : 2;
	const double lambda = 3, mu = 2;

	// All nodes are on the boundary, so that the displacement and the temperature are prescribed.
	const TempDirectory directory;
	const double free_strain = std::exp(0.1) - 1;
	Eigen::MatrixXd gradient = free_strain * Eigen::MatrixXd::Identity(dim, dim);
	if (state != "free expansion")
	{
		gradient.diagonal().setConstant(0.05);
		gradient(0, 0) = 0.1;
		gradient(0, 1) = 0.2;
	}
	json displacement;
	for (int d = 0; d < dim; ++d)
		displacement.push_back(fmt::format("{:.17g}*x+{:.17g}*y+{:.17g}*z", gradient(d, 0), gradient(d, 1), is_volume ? gradient(d, 2) : 0.));
	json args = small_scene(directory.write("mesh.msh", grid_mesh(cell, 1)), heated_solid(lambda, mu, 300, is_uniform ? json(0.01) : json("0.01*(1+y)")));
	args["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", "all"}, {"fe_space", 0}, {"value", displacement}},
																	 {{"id", 1}, {"fe_space", 1}, {"value", is_uniform ? 310 : 300}},
																	 {{"id", 3}, {"fe_space", 1}, {"value", is_uniform ? 310 : 320}}});
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.vtu"}, {"options", {{"tensor_values", true}, {"scalar_values", true}}}};
	args["output"]["data"] = {{"stress_mat", "stress.txt"}, {"mises", "mises.txt"}};
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	struct Expected
	{
		double energy, von_mises;
		Eigen::MatrixXd cauchy, pk1, pk2;
	};
	const Eigen::MatrixXd F = Eigen::MatrixXd::Identity(dim, dim) + gradient;
	// W(F / theta) per unit of the reference volume and its derivatives.
	const auto expected_at = [&](const Eigen::RowVectorXd &x) {
		const double theta = std::exp(is_uniform ? 0.1 : 0.01 * (1 + x(1)) * 20 * x(0));
		const Eigen::MatrixXd Fe = F / theta, inverse = Fe.inverse().transpose();
		const double log_J = std::log(Fe.determinant());
		Expected res;
		res.energy = mu / 2 * (Fe.squaredNorm() - dim - 2 * log_J) + lambda / 2 * log_J * log_J;
		res.pk1 = (mu * (Fe - inverse) + lambda * log_J * inverse) / theta;
		res.cauchy = res.pk1 * F.transpose() / F.determinant();
		res.pk2 = F.inverse() * res.pk1;
		Eigen::Matrix3d stress = Eigen::Matrix3d::Zero();
		stress.topLeftCorner(dim, dim) = res.cauchy;
		res.von_mises = std::sqrt(1.5) * (stress - stress.trace() / 3 * Eigen::Matrix3d::Identity()).norm();
		return res;
	};

	const VtuFile file = read_vtu(directory.path() / "result.vtu");
	const int n_points = file.points.rows();
	for (const std::string suffix : {"", "_avg"})
	{
		if (!is_uniform && !suffix.empty())
			continue;
		for (int i = 0; i < n_points; ++i)
		{
			CAPTURE(suffix, file.points.row(i));
			const Expected expected = expected_at(file.points.row(i));
			CHECK(file.field("energy" + suffix)(i) == Catch::Approx(expected.energy).margin(1e-8));
			CHECK(file.field("von_mises" + suffix)(i) == Catch::Approx(expected.von_mises).margin(1e-7));
			for (int d = 0; d < dim; ++d)
			{
				const std::string column = suffix + "_" + std::to_string(d + 1);
				CHECK((file.field("cauchy_stress" + column).row(i).head(dim) - expected.cauchy.col(d).transpose()).norm() < 1e-7);
				CHECK((file.field("pk1_stress" + column).row(i).head(dim) - expected.pk1.col(d).transpose()).norm() < 1e-7);
				CHECK((file.field("pk2_stress" + column).row(i).head(dim) - expected.pk2.col(d).transpose()).norm() < 1e-7);
				CHECK((file.field("F" + column).row(i).head(dim) - F.col(d).transpose()).norm() < 1e-7);
			}
		}
	}

	// The files with the values at the quadrature points.
	const Eigen::MatrixXd stress = read_table(directory.path() / "stress.txt"), mises = read_table(directory.path() / "mises.txt");
	REQUIRE(stress.rows() > 0);
	REQUIRE(mises.rows() == stress.rows());
	if (is_uniform)
	{
		const Expected expected = expected_at(Eigen::RowVectorXd::Zero(dim));
		for (int i = 0; i < stress.rows(); ++i)
		{
			CHECK(mises(i) == Catch::Approx(expected.von_mises).margin(1e-7));
			CHECK(stress.row(i).head(dim).sum() == Catch::Approx(expected.cauchy.trace()).margin(1e-7));
		}
	}
}

TEST_CASE("the surface output leaves out the faces of polyhedra", "[output_files][paraview]")
{
	const std::string polyhedra = GENERATE("none", "corner", "all", "no faces");
	CAPTURE(polyhedra);
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Hex, 3)), {{"type", "Laplacian"}});
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", "all"}, {"value", "1+x-2*y+3*z"}});
	args["output"]["paraview"] = {{"volume", false}, {"surface", true}};
	const SceneResult result = run_scene(args);
	const varform::VarForm &form = *result.state->variational_formulation;

	// The solver does not support polyhedra at the boundary: only the list of boundary faces is changed.
	io::OutputSpace space = form.output_space();
	std::vector<mesh::LocalBoundary> boundary;
	for (const mesh::LocalBoundary &hexahedron : *space.total_local_boundary)
	{
		if (polyhedra == "no faces")
			continue;
		if (polyhedra == "none" || (polyhedra == "corner" && hexahedron.element_id() != 0))
		{
			boundary.push_back(hexahedron);
			continue;
		}
		mesh::LocalBoundary polyhedron(hexahedron.element_id(), mesh::BoundaryType::POLYHEDRON);
		for (int i = 0; i < hexahedron.size(); ++i)
			polyhedron.add_boundary_primitive(hexahedron.global_primitive_id(i), hexahedron[i]);
		boundary.push_back(polyhedron);
	}
	space.total_local_boundary = &boundary;

	io::OutGeometryData output;
	output.init_sampler(*space.mesh, 0.1);
	const io::OutGeometryData::ExportOptions options(result.state->args, true, false, true);
	const auto fields = [&](const io::OutputSample &sample) { return form.output_fields(sample, result.solution, {}); };
	output.save_vtu((directory.path() / "result.vtu").string(), space, fields, 0, 1, options);

	// The corner cell has three of the 54 faces.
	const VtuFile file = read_vtu(directory.path() / "result_surf.vtu");
	const double expected = polyhedra == "none" ? 6 : (polyhedra == "corner" ? 51. / 9 : 0);
	CHECK(area(file) == Catch::Approx(expected).margin(1e-10));
	if (expected == 0)
		return;
	const Eigen::MatrixXd &values = file.field("solution");
	REQUIRE(values.rows() == file.points.rows());
	for (int i = 0; i < values.rows(); ++i)
		CHECK(values(i) == Catch::Approx(1 + file.points(i, 0) - 2 * file.points(i, 1) + 3 * file.points(i, 2)).margin(1e-8));
}

TEST_CASE("the averaged fields are zero at the obstacle", "[output_files][paraview]")
{
	// The obstacle has 4 or 9 vertices, a tensor four components.
	const int n = GENERATE(1, 2);
	CAPTURE(n);
	const TempDirectory directory;
	const std::string block = directory.write("block.msh", grid_mesh(Cell::Triangle, 2));
	const std::string floor = directory.write("floor.msh", grid_mesh(Cell::Triangle, n, [](const Eigen::Vector3d &x) -> Eigen::Vector3d {
												  return Eigen::Vector3d(x.x(), x.y() - 3, 0);
											  }));
	json args = small_scene(block, {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}});
	args["geometry"] = json::array({args["geometry"], {{"mesh", floor}, {"is_obstacle", true}}});
	args["contact"] = {{"enabled", true}, {"dhat", 1e-3}};
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides({"0.1*x+0.2*y", "0.05*y"}, false);
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.vtu"}, {"options", {{"tensor_values", true}, {"scalar_values", true}}}};
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const VtuFile file = read_vtu(directory.path() / "result.vtu");
	const int n_obstacle = (n + 1) * (n + 1), n_points = file.points.rows() - n_obstacle;
	REQUIRE(n_points > 0);
	CHECK(file.points.bottomRows(n_obstacle).col(1).maxCoeff() < -1.9);
	CHECK(file.points.topRows(n_points).col(1).minCoeff() > -0.1);
	for (const std::string name : {"von_mises", "cauchy_stress", "pk1_stress"})
		for (const std::string column : {"", "_1", "_2"})
		{
			if ((name == "von_mises") != column.empty())
				continue;
			CAPTURE(name, column);
			const Eigen::MatrixXd &values = file.field(name + column), &average = file.field(name + "_avg" + column);
			REQUIRE(values.rows() == file.points.rows());
			REQUIRE(average.rows() == file.points.rows());
			// The strain is constant.
			REQUIRE(values.topRows(n_points).cwiseAbs().maxCoeff() > 1);
			CHECK((average - values).topRows(n_points).cwiseAbs().maxCoeff() < 1e-6);
			CHECK(average.bottomRows(n_obstacle).cwiseAbs().maxCoeff() == 0);
		}
}

TEST_CASE("the stress of a constant strain is constant on pyramids", "[output_files][paraview]")
{
	const int order = GENERATE(1, 2, 3);
	CAPTURE(order);
	const TempDirectory directory;
	const std::string mesh_path = (directory.path() / "mesh.msh").string();
	write_pyramid_cube(mesh_path);
	const double lambda = 3, mu = 2;
	const Eigen::RowVector3d strain(1e-2, -2e-2, 3e-2);
	json args = small_scene(mesh_path, {{"type", "LinearElasticity"}, {"lambda", lambda}, {"mu", mu}});
	args["space"]["discr_order"] = order;
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides({"0.01*x", "-0.02*y", "0.03*z"}, true);
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.vtu"}, {"options", {{"tensor_values", true}, {"scalar_values", true}}}};
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const Eigen::RowVector3d stress = (lambda * strain.sum() + 2 * mu * strain.array()).matrix();
	const Eigen::RowVector3d deviator = stress.array() - stress.mean();
	const VtuFile file = read_vtu(directory.path() / "result.vtu");
	const double energy = strain.dot(stress) / 2;
	const double tolerance = 1e-5; // the gradients lose digits close to the apex
	for (const std::string suffix : {"", "_avg"})
	{
		CAPTURE(suffix);
		const Eigen::MatrixXd &von_mises = file.field("von_mises" + suffix);
		REQUIRE(von_mises.rows() == file.points.rows());
		for (int i = 0; i < von_mises.rows(); ++i)
		{
			CAPTURE(i, file.points.row(i));
			CHECK(von_mises(i) == Catch::Approx(std::sqrt(1.5) * deviator.norm()).epsilon(tolerance));
			CHECK(file.field("energy" + suffix)(i) == Catch::Approx(energy).epsilon(tolerance));
			for (int d = 0; d < 3; ++d)
			{
				const std::string column = suffix + "_" + std::to_string(d + 1);
				CHECK((file.field("cauchy_stress" + column).row(i) - stress(d) * Eigen::RowVector3d::Unit(d)).norm() < tolerance * stress.norm());
				CHECK((file.field("F" + column).row(i) - (1 + strain(d)) * Eigen::RowVector3d::Unit(d)).norm() < 1e-6);
			}
		}
	}
}

TEST_CASE("the exported matrices are in the output directory", "[output_files][data]")
{
	const std::string material = GENERATE("Laplacian", "LinearElasticity", "IncompressibleLinearElasticity", "Stokes", "Bilaplacian");
	CAPTURE(material);
	const TempDirectory directory;
	const bool is_scalar = material == "Laplacian" || material == "Bilaplacian";
	json args = scene_with_boundary_values(
		directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), material, 2, is_scalar ? json("1+x+2*y") : json{"1+x+2*y", "3+4*x-y"});
	args["output"]["directory"] = directory.path().string();
	args["output"]["data"] = {{"full_mat", "full_matrix.mtx"}, {"stiffness_mat", "stiffness_matrix.mtx"}};
	const SceneResult result = run_scene(args);

	StiffnessMatrix full, stiffness;
	REQUIRE(std::filesystem::exists(directory.path() / "full_matrix.mtx"));
	REQUIRE(std::filesystem::exists(directory.path() / "stiffness_matrix.mtx"));
	REQUIRE(Eigen::loadMarket(full, (directory.path() / "full_matrix.mtx").string()));
	REQUIRE(Eigen::loadMarket(stiffness, (directory.path() / "stiffness_matrix.mtx").string()));
	CHECK(full.rows() >= result.solution.rows());
	CHECK(stiffness.rows() >= result.solution.rows());
	// The energy of 1 + x + 2 y on the unit square.
	if (material == "Laplacian")
		CHECK(result.solution.col(0).dot(full * result.solution.col(0)) == Catch::Approx(5).epsilon(1e-10));
}

TEST_CASE("the solver statistics are written or a warning is given", "[output_files][data]")
{
	const bool transient = GENERATE(true, false);
	CAPTURE(transient);
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "NeoHookean"}, {"E", 1e4}, {"nu", 0.3}, {"rho", 1000}});
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", 2}, {"value", {0, 0}}});
	args["boundary_conditions"]["rhs"] = {0, 9.81};
	if (transient)
		args["time"] = {{"dt", 0.01}, {"time_steps", 2}};
	args["output"]["directory"] = directory.path().string();
	args["output"]["stats"] = true;
	args["output"]["log"] = {{"path", "log.txt"}, {"level", "error"}, {"file_level", "warning"}, {"quiet", true}};
	run_scene(args);
	logger().flush();

	const bool warned = read_text(directory.path() / "log.txt").find("output/stats") != std::string::npos;
	CHECK(warned == !transient);
	for (const std::string name : {"energy.csv", "stats.csv"})
	{
		CAPTURE(name);
		REQUIRE(std::filesystem::exists(directory.path() / name) == transient);
		if (transient)
		{
			const std::string text = read_text(directory.path() / name);
			// A header and one line per time step, the energy also at the start.
			CHECK(std::count(text.begin(), text.end(), '\n') == (name == "energy.csv" ? 4 : 3));
		}
	}
}

TEST_CASE("the fields of a Stokes solution contain the reference solution and the error", "[output_files][paraview]")
{
	const std::vector<std::string> requested = GENERATE(
		std::vector<std::string>{}, std::vector<std::string>{"solution"}, std::vector<std::string>{"velocity", "exact", "error", "nodes"});
	CAPTURE(requested);
	const TempDirectory directory;
	json args = scene_with_boundary_values(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), "Stokes", 2, {"1+x+2*y", "3+4*x-y"});
	args["output"]["directory"] = directory.path().string();
	// The distance of the solution from this field is 5.
	args["output"]["reference"] = {{"solution", {"4+x+2*y", "-1+4*x-y"}}, {"gradient", {"1", "2", "4", "-1"}}};
	args["output"]["paraview"]["file_name"] = "result.vtu";
	if (!requested.empty())
		args["output"]["paraview"]["fields"] = requested;
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);

	const VtuFile file = read_vtu(directory.path() / "result.vtu");
	// The option for the nodes is on by default.
	const auto has = [&](const std::string &name) { return requested.empty() || name == "nodes" || std::find(requested.begin(), requested.end(), name) != requested.end(); };
	for (const std::string name : {"velocity", "exact", "error", "nodes"})
	{
		CAPTURE(name);
		CHECK(file.has(name) == has(name));
	}
	// A copy of the velocity, only on request.
	CHECK(file.has("solution") == (requested.size() == 1));

	const Eigen::MatrixXd x = file.points.col(0), y = file.points.col(1);
	Eigen::MatrixXd velocity = Eigen::MatrixXd::Zero(x.rows(), 2);
	velocity.col(0) = 1 + x.array() + 2 * y.array();
	velocity.col(1) = 3 + 4 * x.array() - y.array();
	for (const std::string name : {"velocity", "solution", "exact"})
	{
		if (!file.has(name))
			continue;
		CAPTURE(name);
		const Eigen::MatrixXd &values = file.field(name);
		REQUIRE(values.rows() == x.rows());
		const Eigen::RowVector2d shift = name == "exact" ? Eigen::RowVector2d(3, -4) : Eigen::RowVector2d(0, 0);
		CHECK((values.leftCols(2) - velocity - shift.replicate(x.rows(), 1)).cwiseAbs().maxCoeff() < 1e-8);
	}
	if (file.has("error"))
		CHECK((file.field("error").array() - 5).abs().maxCoeff() < 1e-8);
	if (file.has("nodes"))
	{
		// The visualization points of quadratic triangles are their nodes.
		const VarFormDebugData data = VarFormTestAccess::debug_data(*result.state->variational_formulation);
		const Eigen::MatrixXd &nodes = file.field("nodes");
		for (int i = 0; i < nodes.rows(); ++i)
			CHECK((data.mesh_nodes->node_position(int(std::lround(nodes(i)))) - file.points.row(i).head(2)).norm() < 1e-8);
	}
}

TEST_CASE("the files of the nonlinear solves have the time and are not overwritten", "[output_files][paraview]")
{
	const double t0 = 2, dt = 0.01;
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "NeoHookean"}, {"E", 1e4}, {"nu", 0.3}, {"rho", "1000*t"}});
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", 2}, {"value", {0, 0}}});
	args["boundary_conditions"]["rhs"] = {0, 9.81};
	args["time"] = {{"t0", t0}, {"dt", dt}, {"time_steps", 2}, {"quasistatic", true}}; // the density changes with time
	args["output"]["directory"] = directory.path().string();
	args["output"]["advanced"]["save_solve_sequence_debug"] = true;
	args["output"]["paraview"]["options"]["material"] = true;
	const SceneResult result = run_scene(args);
	const json &info = VarFormTestAccess::solver_info(*result.state->variational_formulation);
	REQUIRE(info.size() >= 2);
	for (int i = 0; i <= info.size(); ++i)
	{
		CAPTURE(i);
		const int step = i == 0 ? 1 : info[i - 1]["t"].get<int>();
		const VtuFile file = read_vtu(directory.path() / ("solve_" + std::to_string(i) + ".vtu"));
		CHECK((file.field("rho").array() / 1000 - (t0 + step * dt)).abs().maxCoeff() < 1e-10);
		// The first file is the initial state.
		CHECK((file.field("displacement").cwiseAbs().maxCoeff() == 0) == (i == 0));
	}
	REQUIRE(info.back()["t"] == 2);
}

TEST_CASE("the statistics contain the solution at an existing node", "[output_files][statistics]")
{
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "LinearElasticity"}, {"E", 100}, {"nu", 0.3}});
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", "all"}, {"value", {"1+x+2*y", "3+4*x-y"}}});
	const int node = GENERATE(0, 8, 9, 1000);
	CAPTURE(node);
	args["output"]["advanced"]["sol_at_node"] = node;
	const SceneResult result = run_scene(args);
	std::stringstream stream;
	result.state->variational_formulation->save_json(result.solution, stream);
	const json value = json::parse(stream.str())["sol_at_node"];
	if (node >= 9)
	{
		CHECK(value.empty());
		return;
	}
	const VarFormDebugData data = VarFormTestAccess::debug_data(*result.state->variational_formulation);
	const RowVectorNd x = data.mesh_nodes->node_position(node);
	REQUIRE(value.size() == 2);
	CHECK(value[0].get<double>() == Catch::Approx(1 + x(0) + 2 * x(1)).epsilon(1e-8));
	CHECK(value[1].get<double>() == Catch::Approx(3 + 4 * x(0) - x(1)).epsilon(1e-8));
}

TEST_CASE("the surface output has the discretization order only on request", "[output_files][paraview]")
{
	const bool requested = GENERATE(true, false);
	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)), {{"type", "Laplacian"}});
	args["space"]["discr_order"] = 2;
	args["boundary_conditions"]["dirichlet_boundary"] = list({{"id", "all"}, {"value", 0}});
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "result.vtu"}, {"surface", true}, {"options", {{"discretization_order", requested}}}};
	const SceneResult result = run_scene(args);
	result.state->variational_formulation->export_data(result.solution);
	for (const std::string name : {"result.vtu", "result_surf.vtu"})
	{
		const VtuFile file = read_vtu(directory.path() / name);
		CAPTURE(name, requested);
		REQUIRE(file.has("discr") == requested);
		if (requested)
			CHECK((file.field("discr").array() == 2).all());
	}
}

TEST_CASE("the reference solution of a thermoelastic problem is the displacement", "[output_files][statistics]")
{
	const TempDirectory directory;
	const json elastic = {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}};
	json args = small_scene(
		directory.write("mesh.msh", grid_mesh(Cell::Triangle, 2)),
		{{"type", "ThermoElasticity"}, {"T0", 300}, {"alpha", 1e-4}, {"displacement_space_id", 0}, {"temperature_space_id", 1}, {"elastic_material", elastic}, {"rho", 1000}});
	args["space"]["discr_order"] = json::array({{{"fe_space", 0}, {"order", 1}}, {{"fe_space", 1}, {"order", 1}}});
	// A constant strain at the reference temperature.
	args["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", "all"}, {"fe_space", 0}, {"value", {"0.1*x+0.2*y", "0.05*y"}}},
																	 {{"id", "all"}, {"fe_space", 1}, {"value", 300}}});
	args["output"]["reference"] = {{"solution", {"0.1*x+0.2*y+0.3", "0.05*y-0.4"}}, {"gradient", {"0.1", "0.2", "0", "0.05"}}};
	const SceneResult result = run_scene(args);
	const io::OutStatsData stats = result.state->variational_formulation->compute_errors(result.solution);
	// The distance is the shift (0.3, -0.4) on the unit square.
	CHECK(stats.l2_err == Catch::Approx(0.5).epsilon(1e-6));
	CHECK(stats.linf_err == Catch::Approx(0.5).epsilon(1e-6));
	CHECK(stats.h1_semi_err < 1e-6);
	CHECK(stats.grad_max_err < 1e-6);
}
