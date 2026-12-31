#include "MeshReader.hpp"

#include <polyfem/io/MshReader.hpp>
#include <polyfem/io/OBJReader.hpp>
#include <polyfem/mesh/MeshUtils.hpp>
#include <polyfem/utils/Logger.hpp>

#include <igl/readMESH.h>
#include <igl/read_triangle_mesh.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <numeric>
#include <set>
#include <sstream>
#include <string>

namespace polyfem::mesh
{
	namespace
	{
		Eigen::MatrixXi padded_elements(const std::vector<std::vector<int>> &elements)
		{
			int width = 0;
			for (const auto &element : elements)
				width = std::max(width, int(element.size()));
			Eigen::MatrixXi result;
			result.setConstant(elements.size(), width, -1);
			for (int i = 0; i < elements.size(); ++i)
				for (int j = 0; j < elements[i].size(); ++j)
					result(i, j) = elements[i][j];
			return result;
		}

		/// Builds MeshData from a polygon soup with 3D vertex positions. A planar
		/// soup (z extent below 1e-5) is a 2D mesh whose polygons are the
		/// elements; otherwise the polygons are the faces of a single polyhedron.
		MeshData polygon_soup_to_mesh_data(
			const Eigen::MatrixXd &vertices3d, const std::vector<std::vector<int>> &facets)
		{
			if (is_planar(vertices3d))
				return MeshData(vertices3d.leftCols(2), padded_elements(facets));

			if (facets.empty())
				log_and_throw_error("Mesh contains neither cells nor facets.");
			std::set<int> used_vertices;
			for (const auto &face : facets)
				used_vertices.insert(face.begin(), face.end());
			std::vector<std::vector<int>> elements(1);
			elements[0].assign(used_vertices.begin(), used_vertices.end());
			MeshData data(vertices3d, padded_elements(elements));
			data.faces = facets;
			data.cell_faces.resize(1);
			data.cell_faces[0].resize(data.faces.size());
			std::iota(data.cell_faces[0].begin(), data.cell_faces[0].end(), 0);
			data.cell_face_orientations = {std::vector<int>(data.faces.size(), 1)};
			data.cell_is_hex = {false};
			data.cell_kernel_points.resize(1, 3);
			const int last = vertices3d.rows() - 1;
			if (used_vertices.find(last) == used_vertices.end())
				data.cell_kernel_points.row(0) = data.vertices.row(last);
			else
			{
				data.cell_kernel_points.setZero();
				for (const int vertex : elements[0])
					data.cell_kernel_points.row(0) += data.vertices.row(vertex);
				data.cell_kernel_points.row(0) /= elements[0].size();
			}
			return data;
		}

		/// Splits an OBJ line into whitespace-separated fields.
		std::vector<std::string> split_fields(const std::string &line)
		{
			std::vector<std::string> fields;
			size_t begin = line.find_first_not_of(" \t\r\n");
			while (begin != std::string::npos)
			{
				const size_t end = line.find_first_of(" \t\r\n", begin);
				fields.push_back(line.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
				begin = end == std::string::npos ? end : line.find_first_not_of(" \t\r\n", end);
			}
			return fields;
		}

		double parse_obj_double(const std::string &field, const int line, const std::string &description)
		{
			errno = 0;
			char *end = nullptr;
			const double value = std::strtod(field.c_str(), &end);
			if (end == field.c_str() || *end != '\0' || errno != 0)
				log_and_throw_error("{}:{}: invalid coordinate '{}'.", description, line, field);
			return value;
		}

		/// Parses the vertex index of an OBJ face corner ("v", "v/vt", "v/vt/vn"
		/// or "v//vn"). Negative indices are relative to the vertices read so far.
		int parse_obj_corner(const std::string &field, const int n_vertices, const int line, const std::string &description)
		{
			errno = 0;
			char *end = nullptr;
			const long long index = std::strtoll(field.c_str(), &end, 10);
			if (end == field.c_str() || (*end != '\0' && *end != '/') || errno != 0)
				log_and_throw_error("{}:{}: invalid face corner '{}'.", description, line, field);
			const long long vertex = index < 0 ? n_vertices + 1 + index : index;
			if (vertex < 1 || vertex > n_vertices)
				log_and_throw_error("{}:{}: face corner '{}' references an invalid vertex.", description, line, field);
			return int(vertex - 1);
		}

		/// Validates the connectivity and lists the vertices used by no edge or face.
		void finalize_surface(SurfaceMeshData &surface, const std::string &description)
		{
			const int n_vertices = surface.vertices.rows();
			for (const Eigen::MatrixXi *ids : {&surface.edges, &surface.faces})
				if (ids->size() > 0 && (ids->minCoeff() < 0 || ids->maxCoeff() >= n_vertices))
					log_and_throw_error("{} references an invalid vertex: expected indices in [0, {}), got [{}, {}].",
										description, n_vertices, ids->minCoeff(), ids->maxCoeff());

			std::vector<bool> used(n_vertices, false);
			for (int i = 0; i < surface.edges.rows(); ++i)
				for (int j = 0; j < surface.edges.cols(); ++j)
					used[surface.edges(i, j)] = true;
			for (int i = 0; i < surface.faces.rows(); ++i)
				for (int j = 0; j < surface.faces.cols(); ++j)
					used[surface.faces(i, j)] = true;
			const int count = std::count(used.begin(), used.end(), false);
			surface.points.resize(count);
			for (int i = 0, point = 0; i < used.size(); ++i)
				if (!used[i])
					surface.points[point++] = i;
		}

		/// Sets the surface to the boundary of the tets that index surface.vertices.
		/// @param keep_volume keep the tets and all the vertices, also the interior ones
		void set_tet_surface(const Eigen::MatrixXi &tets, const bool keep_volume, const std::string &description, SurfaceMeshData &surface)
		{
			if (keep_volume)
			{
				// Interior vertices belong to the tets, so they are not codimensional
				// points: skip finalize_surface.
				surface.tets = tets;
				find_triangle_surface_from_tets(tets, surface.faces);
				return;
			}

			Eigen::MatrixXd surface_vertices;
			extract_triangle_surface_from_tets(surface.vertices, tets, surface_vertices, surface.faces);
			surface.vertices = std::move(surface_vertices);
			finalize_surface(surface, description);
		}
	} // namespace

	MeshData MeshReader::read_msh(const std::filesystem::path &path)
	{
		Eigen::MatrixXd vertices;
		Eigen::MatrixXi cells;
		std::vector<std::vector<int>> higher_order_connectivity;
		std::vector<std::vector<double>> weights;
		std::vector<int> body_ids;
		std::vector<std::vector<int>> boundary_elements;
		std::vector<int> boundary_ids;
		int cell_dimension;
		if (!io::MshReader::load(
				path.string(), vertices, cells, higher_order_connectivity, weights,
				body_ids, boundary_elements, boundary_ids, &cell_dimension))
			log_and_throw_error("Unable to decode MSH mesh {}.", path.string());

		if (cell_dimension == 2 && vertices.cols() == 3)
		{
			std::vector<int> used_vertices;
			for (const auto &element : higher_order_connectivity)
				used_vertices.insert(used_vertices.end(), element.begin(), element.end());
			if (!is_planar(vertices(used_vertices, Eigen::all)))
				log_and_throw_error(
					"{} is a surface in 3D. It can be an obstacle, but a simulated mesh needs volume elements or has to lie in a plane parallel to z = 0.",
					path.string());
			vertices = vertices.leftCols(2).eval();
		}

		MeshData data(std::move(vertices), std::move(cells));
		data.body_ids = std::move(body_ids);
		data.boundary_elements = std::move(boundary_elements);
		data.boundary_ids = std::move(boundary_ids);
		if ((data.dimension() == 2 && data.elements.cols() == 3)
			|| (data.dimension() == 3 && data.elements.cols() == 4))
		{
			data.higher_order_nodes = data.vertices;
			data.higher_order_connectivity = std::move(higher_order_connectivity);
			data.higher_order_weights = std::move(weights);
		}
		else
		{
			for (int e = 0; e < higher_order_connectivity.size(); ++e)
			{
				const int n_corners = (data.elements.row(e).array() >= 0).count();
				if (higher_order_connectivity[e].size() > n_corners)
				{
					logger().warn(
						"{} contains curved elements, which are supported only in meshes with nothing but triangles or tetrahedra; using straight elements.",
						path.string());
					break;
				}
			}
		}
		return data;
	}

	MeshData MeshReader::read_hybrid(std::istream &input, const std::string &description)
	{
		int vertex_count = 0;
		int face_count = 0;
		int encoded_cell_count = 0;
		if (!(input >> vertex_count >> face_count >> encoded_cell_count)
			|| vertex_count <= 0 || face_count <= 0 || encoded_cell_count <= 0 || encoded_cell_count % 3 != 0)
			log_and_throw_error("Invalid HYBRID header in {}.", description);
		const int cell_count = encoded_cell_count / 3;

		Eigen::MatrixXd vertices(vertex_count, 3);
		for (int i = 0; i < vertex_count; ++i)
			if (!(input >> vertices(i, 0) >> vertices(i, 1) >> vertices(i, 2)))
				log_and_throw_error("HYBRID vertex data ended early in {}.", description);

		std::vector<std::vector<int>> faces(face_count);
		for (auto &face : faces)
		{
			int size = 0;
			if (!(input >> size) || size < 3)
				log_and_throw_error("Invalid HYBRID face in {}.", description);
			face.resize(size);
			for (int &vertex : face)
			{
				if (!(input >> vertex))
					log_and_throw_error("HYBRID face data ended early in {}.", description);
				if (vertex < 0 || vertex >= vertex_count)
					log_and_throw_error("Invalid HYBRID face vertex {} in {}: expected an index in [0, {}).", vertex, description, vertex_count);
			}
		}

		std::vector<std::vector<int>> cell_faces(cell_count);
		std::vector<std::vector<int>> orientations(cell_count);
		std::vector<std::vector<int>> elements(cell_count);
		for (int i = 0; i < cell_count; ++i)
		{
			int face_size = 0;
			if (!(input >> face_size) || face_size <= 0)
				log_and_throw_error("Invalid HYBRID cell in {}.", description);
			cell_faces[i].resize(face_size);
			for (int &face : cell_faces[i])
				if (!(input >> face) || face < 0 || face >= face_count)
					log_and_throw_error("Invalid HYBRID cell face in {}.", description);

			int orientation_size = 0;
			if (!(input >> orientation_size) || orientation_size != face_size)
				log_and_throw_error("Invalid HYBRID face orientations in {}.", description);
			orientations[i].resize(orientation_size);
			for (int &orientation : orientations[i])
				if (!(input >> orientation))
					log_and_throw_error("HYBRID orientation data ended early in {}.", description);

			std::set<int> vertices_in_cell;
			for (const int face : cell_faces[i])
				vertices_in_cell.insert(faces[face].begin(), faces[face].end());
			elements[i].assign(vertices_in_cell.begin(), vertices_in_cell.end());
		}

		std::vector<bool> cell_is_hex(cell_count);
		for (int i = 0; i < cell_count; ++i)
		{
			int value = 0;
			if (!(input >> value))
				log_and_throw_error("HYBRID cell-type data ended early in {}.", description);
			cell_is_hex[i] = value != 0;
		}

		Eigen::MatrixXd kernels(cell_count, 3);
		kernels.setZero();
		std::string marker;
		if (input >> marker)
		{
			int count = 0;
			if (marker != "KERNEL" || !(input >> count) || count != cell_count)
				log_and_throw_error("Invalid HYBRID kernel block in {}.", description);
			for (int i = 0; i < cell_count; ++i)
				if (!(input >> kernels(i, 0) >> kernels(i, 1) >> kernels(i, 2)))
					log_and_throw_error("HYBRID kernel data ended early in {}.", description);
		}
		input.clear();
		// Preserve the established HYBRID decoder semantics: the stored kernel
		// points are validated above, but historically they were replaced by cell
		// barycenters before constructing the runtime mesh.
		kernels.setZero();
		for (int i = 0; i < cell_count; ++i)
		{
			for (const int vertex : elements[i])
				kernels.row(i) += vertices.row(vertex);
			kernels.row(i) /= elements[i].size();
		}

		MeshData data(std::move(vertices), padded_elements(elements));
		data.elements_are_ordered = false;
		data.faces = std::move(faces);
		data.cell_faces = std::move(cell_faces);
		data.cell_face_orientations = std::move(orientations);
		data.cell_is_hex = std::move(cell_is_hex);
		data.cell_kernel_points = std::move(kernels);
		return data;
	}

	MeshData MeshReader::read_obj(std::istream &input, const std::string &description)
	{
		// Same OBJ semantics as the reader previously used (geogram's):
		// "v" lines give three coordinates (missing ones are 0, extra ones are
		// ignored), "f" lines give polygons with at least two corners, and
		// every other statement (vt, vn, l, g, o, #, ...) is ignored. Lines that
		// do not start with a printable character are skipped, and a trailing
		// backslash continues a line.
		std::vector<Eigen::RowVector3d> vertices;
		std::vector<std::vector<int>> facets;
		std::string line, next;
		int line_number = 0;
		while (std::getline(input, line))
		{
			++line_number;
			if (line.empty() || !std::isprint(static_cast<unsigned char>(line[0])))
				continue;
			while (!line.empty() && line.back() == '\\' && std::getline(input, next))
			{
				++line_number;
				line.back() = ' ';
				line += next;
			}

			const std::vector<std::string> fields = split_fields(line);
			if (fields.empty())
				continue;
			if (fields[0] == "v")
			{
				Eigen::RowVector3d p = Eigen::RowVector3d::Zero();
				for (int c = 0; c < 3 && c + 1 < fields.size(); ++c)
					p[c] = parse_obj_double(fields[c + 1], line_number, description);
				vertices.push_back(p);
			}
			else if (fields[0] == "f")
			{
				if (fields.size() < 3)
					log_and_throw_error("{}:{}: facet has fewer than two corners.", description, line_number);
				std::vector<int> facet(fields.size() - 1);
				for (int i = 1; i < fields.size(); ++i)
					facet[i - 1] = parse_obj_corner(fields[i], vertices.size(), line_number, description);
				facets.push_back(std::move(facet));
			}
		}

		Eigen::MatrixXd V(vertices.size(), 3);
		for (int i = 0; i < V.rows(); ++i)
			V.row(i) = vertices[i];
		return polygon_soup_to_mesh_data(V, facets);
	}

	SurfaceMeshData MeshReader::read_msh_surface(const std::filesystem::path &path, const bool keep_volume)
	{
		SurfaceMeshData result;
		Eigen::MatrixXi cells;
		std::vector<std::vector<int>> elements, boundary_elements;
		std::vector<std::vector<double>> weights;
		std::vector<int> body_ids, boundary_ids;
		int cell_dimension;
		if (!io::MshReader::load(
				path.string(), result.vertices, cells, elements, weights,
				body_ids, boundary_elements, boundary_ids, &cell_dimension))
			log_and_throw_error("Unable to decode MSH surface {}.", path.string());

		if (cell_dimension == 3 && cells.cols() == 4)
		{
			set_tet_surface(cells, keep_volume, path.string(), result);
			return result;
		}

		if (cell_dimension != 2 || cells.cols() != 3)
			log_and_throw_error("Unsupported MSH surface cell type in {}.", path.string());
		result.faces = cells;

		finalize_surface(result, path.string());
		return result;
	}

	SurfaceMeshData MeshReader::read_obj_surface(const std::filesystem::path &path)
	{
		SurfaceMeshData result;
		if (!io::OBJReader::read(path.string(), result.vertices, result.edges, result.faces))
			log_and_throw_error("Unable to decode OBJ surface {}.", path.string());
		finalize_surface(result, path.string());
		return result;
	}

	SurfaceMeshData MeshReader::read_medit_surface(const std::filesystem::path &path, const bool keep_volume)
	{
		SurfaceMeshData result;
		Eigen::MatrixXi tets, triangles;
		if (!igl::readMESH(path.string(), result.vertices, tets, triangles))
			log_and_throw_error("Unable to decode MEDIT surface {}.", path.string());

		if (tets.rows() > 0)
		{
			set_tet_surface(tets, keep_volume, path.string(), result);
			return result;
		}

		result.faces = triangles;
		finalize_surface(result, path.string());
		return result;
	}

	bool MeshReader::read_triangle_surface(
		const std::filesystem::path &path,
		SurfaceMeshData &result)
	{
		result = SurfaceMeshData();
		if (!igl::read_triangle_mesh(path.string(), result.vertices, result.faces))
			return false;
		finalize_surface(result, path.string());
		return true;
	}
} // namespace polyfem::mesh
