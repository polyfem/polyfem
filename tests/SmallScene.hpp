#pragma once

#include "TestTempPath.hpp"

#include <polyfem/State.hpp>
#include <polyfem/varforms/VarForm.hpp>

#include <Eigen/Dense>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

/// Small scenes for tests: a structured mesh of the unit square or cube, written to
/// a temporary .msh file, and a JSON input that is solved like in PolyFEM_bin.
namespace polyfem::test
{
	enum class Cell
	{
		Triangle,
		Quad,
		Tet,
		Hex,
		Prism,
		Pyramid
	};

	struct GridMesh
	{
		Cell type;
		std::vector<Eigen::Vector3d> vertices;
		std::vector<std::vector<int>> cells; ///< zero-based, in Gmsh order
		std::vector<int> bodies;             ///< one body id per cell
	};

	/// Grid of the unit square or cube with n cells per side; triangles, tets and
	/// prisms split every quad or hex, pyramids split a hex into one per face.
	/// @param map  deformation applied to the vertices
	/// @param body body id from the centroid of the undeformed cell (default: 1)
	inline GridMesh grid_mesh(
		const Cell type, const int n,
		const std::function<Eigen::Vector3d(const Eigen::Vector3d &)> &map = nullptr,
		const std::function<int(const Eigen::Vector3d &)> &body = nullptr)
	{
		const bool is_volume = type != Cell::Triangle && type != Cell::Quad;
		const int nz = is_volume ? n : 0;

		GridMesh mesh;
		mesh.type = type;
		for (int k = 0; k <= nz; ++k)
			for (int j = 0; j <= n; ++j)
				for (int i = 0; i <= n; ++i)
					mesh.vertices.emplace_back(double(i) / n, double(j) / n, double(k) / n);

		const auto id = [n](const int i, const int j, const int k) { return k * (n + 1) * (n + 1) + j * (n + 1) + i; };
		for (int k = 0; k < std::max(nz, 1); ++k)
			for (int j = 0; j < n; ++j)
				for (int i = 0; i < n; ++i)
				{
					std::vector<int> h = {id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k)};
					if (is_volume)
						for (const int v : {id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)})
							h.push_back(v);

					std::vector<std::vector<int>> split;
					switch (type)
					{
					case Cell::Triangle:
						split = {{0, 1, 2}, {0, 2, 3}};
						break;
					case Cell::Quad:
						split = {{0, 1, 2, 3}};
						break;
					case Cell::Tet:
						split = {{0, 1, 2, 6}, {0, 2, 3, 6}, {0, 3, 7, 6}, {0, 7, 4, 6}, {0, 4, 5, 6}, {0, 5, 1, 6}};
						break;
					case Cell::Hex:
						split = {{0, 1, 2, 3, 4, 5, 6, 7}};
						break;
					case Cell::Prism:
						split = {{0, 1, 2, 4, 5, 6}, {0, 2, 3, 4, 6, 7}};
						break;
					case Cell::Pyramid:
						h.push_back(mesh.vertices.size());
						mesh.vertices.emplace_back((i + 0.5) / n, (j + 0.5) / n, (k + 0.5) / n);
						split = {{0, 1, 2, 3, 8}, {4, 7, 6, 5, 8}, {0, 3, 7, 4, 8}, {1, 5, 6, 2, 8}, {0, 4, 5, 1, 8}, {3, 2, 6, 7, 8}};
						break;
					}
					for (std::vector<int> &cell : split)
					{
						Eigen::Vector3d center = Eigen::Vector3d::Zero();
						for (int &v : cell)
						{
							v = h[v];
							center += mesh.vertices[v] / double(cell.size());
						}
						mesh.cells.push_back(cell);
						mesh.bodies.push_back(body ? body(center) : 1);
					}
				}

		if (map)
			for (Eigen::Vector3d &v : mesh.vertices)
				v = map(v);
		return mesh;
	}

	/// Writes an ASCII Gmsh 2.2 file.
	inline void write_msh(const std::filesystem::path &path, const GridMesh &mesh)
	{
		const int gmsh_type = [&]() {
			switch (mesh.type)
			{
			case Cell::Triangle:
				return 2;
			case Cell::Quad:
				return 3;
			case Cell::Tet:
				return 4;
			case Cell::Hex:
				return 5;
			case Cell::Prism:
				return 6;
			case Cell::Pyramid:
				return 7;
			}
			throw std::runtime_error("unknown cell type");
		}();

		std::ofstream out(path);
		out << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n"
			<< mesh.vertices.size() << "\n"
			<< std::setprecision(17);
		for (size_t i = 0; i < mesh.vertices.size(); ++i)
			out << i + 1 << " " << mesh.vertices[i].transpose() << "\n";
		out << "$EndNodes\n$Elements\n"
			<< mesh.cells.size() << "\n";
		for (size_t i = 0; i < mesh.cells.size(); ++i)
		{
			out << i + 1 << " " << gmsh_type << " 2 " << mesh.bodies[i] << " " << mesh.bodies[i];
			for (const int v : mesh.cells[i])
				out << " " << v + 1;
			out << "\n";
		}
		out << "$EndElements\n";
		if (!out)
			throw std::runtime_error("cannot write " + path.string());
	}

	/// A temporary folder that is removed at the end of the test.
	class TempDirectory
	{
	public:
		TempDirectory()
			: path_(unique_temp_path("polyfem-scene-" + std::to_string(counter()++)))
		{
			std::filesystem::create_directories(path_);
		}
		~TempDirectory()
		{
			std::error_code ignored;
			std::filesystem::remove_all(path_, ignored);
		}
		TempDirectory(const TempDirectory &) = delete;
		TempDirectory &operator=(const TempDirectory &) = delete;

		const std::filesystem::path &path() const { return path_; }
		/// Writes the mesh into this folder and returns its path.
		std::string write(const std::string &name, const GridMesh &mesh) const
		{
			write_msh(path_ / name, mesh);
			return (path_ / name).string();
		}

	private:
		static int &counter()
		{
			static int count = 0;
			return count;
		}
		std::filesystem::path path_;
	};

	/// JSON input for one mesh. The sides of the bounding box get the surface ids
	/// 1: x min, 2: y min, 3: x max, 4: y max, 5: z min, 6: z max.
	inline json small_scene(const std::string &mesh_path, const json &materials)
	{
		json args;
		args["geometry"] = {{"mesh", mesh_path}, {"surface_selection", {{"threshold", 1e-6}}}};
		args["materials"] = materials;
		args["solver"] = {{"linear", {{"solver", "Eigen::SparseLU"}}}, {"max_threads", 1}};
		args["output"] = {{"directory", ""}, {"log", {{"level", "error"}, {"quiet", true}}}};
		return args;
	}

	struct SceneResult
	{
		std::unique_ptr<State> state;
		Eigen::MatrixXd solution;

		/// The solution with one row per node.
		Eigen::MatrixXd nodal(const int components) const
		{
			return Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
				solution.data(), solution.size() / components, components);
		}
	};

	/// Runs init, load_mesh and solve, with strict validation like the command line.
	inline SceneResult run_scene(const json &args, const bool strict = true)
	{
		SceneResult result;
		result.state = std::make_unique<State>();
		result.state->init(args, strict);
		result.state->load_mesh();
		result.state->solve(result.solution);
		return result;
	}
} // namespace polyfem::test
