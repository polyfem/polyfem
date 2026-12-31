#include "CollisionProxy.hpp"

#include <polyfem/mesh/collision_proxy/UpsampleMesh.hpp>
#include <polyfem/mesh/MeshUtils.hpp>
#include <polyfem/mesh/GeometryLoader.hpp>
#include <polyfem/mesh/MeshLoader.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MatrixUtils.hpp>

#include <SimpleBVH/BVH.hpp>
#include <igl/edges.h>
#include <igl/barycentric_coordinates.h>
#include <h5pp/h5pp.h>

#include <charconv>
#include <sstream>
#include <system_error>
// #include <fcpw/fcpw.h>

namespace polyfem::mesh
{
	namespace
	{
		template <typename T>
		using RowMajorMatrixX = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

		/// @brief Convert from 2D barycentric coordinates (BCs) of a triangle to 3D BCs in a tet.
		/// @param uv 2D BCs of a triangular face
		/// @param local_fid which face do the 2D BCs coorespond to
		/// @return 3D BCs in the tet
		Eigen::MatrixXd uv_to_uvw(const Eigen::MatrixXd &uv, const int local_fid)
		{
			assert(uv.cols() == 2);

			Eigen::MatrixXd uvw = Eigen::MatrixXd::Zero(uv.rows(), 3);
			// u * A + v * B + w * C + (1 - u - v - w) * D
			switch (local_fid)
			{
			case 0:
				uvw.col(0) = uv.col(1);
				uvw.col(1) = uv.col(0);
				break;
			case 1:
				uvw.col(0) = uv.col(0);
				uvw.col(2) = uv.col(1);
				break;
			case 2:
				uvw.leftCols(2) = uv;
				uvw.col(2) = 1 - uv.col(0).array() - uv.col(1).array();
				break;
			case 3:
				uvw.col(1) = uv.col(1);
				uvw.col(2) = uv.col(0);
				break;
			default:
				log_and_throw_error("build_collision_proxy(): unknown local_fid={}", local_fid);
			}
			return uvw;
		}

		Eigen::MatrixXd extract_face_vertices(
			const basis::ElementBases &element, const int local_fid)
		{
			Eigen::MatrixXd UV(3, 2);
			// u * A + b * B + (1-u-v) * C
			UV.row(0) << 1, 0;
			UV.row(1) << 0, 1;
			UV.row(2) << 0, 0;
			const Eigen::MatrixXd UVW = uv_to_uvw(UV, local_fid);

			Eigen::MatrixXd V;
			element.eval_geom_mapping(UVW, V);

			return V;
		}
	} // namespace

	void build_collision_proxy(
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &geom_bases,
		const std::vector<LocalBoundary> &total_local_boundary,
		const int n_bases,
		const int dim,
		const double max_edge_length,
		Eigen::MatrixXd &proxy_vertices,
		Eigen::MatrixXi &proxy_faces,
		std::vector<Eigen::Triplet<double>> &displacement_map_entries,
		const CollisionProxyTessellation tessellation)
	{
		// for each boundary element (f):
		//     tessilate f with triangles of max edge length (fₜ)
		//     for each node (x) of fₜ with global index (i):
		//         for each basis (ϕⱼ) in f's parent element:
		//             set Vᵢ = x where Vᵢ is the i-th proxy vertex
		//             set W(i, j) = ϕⱼ(g⁻¹(x)) where g is the geometry mapping of f
		// caveats:
		// • if x is provided in parametric coordinates, we can skip evaluating g⁻¹
		//   - Vᵢ = g(x) instead
		// • the tessellations of all faces need to be stitched together
		//   - this means duplicate weights should be removed

		std::vector<double> proxy_vertices_list;
		std::vector<int> proxy_faces_list;
		std::vector<Eigen::Triplet<double>> displacement_map_entries_tmp;

		Eigen::MatrixXd UV;
		Eigen::MatrixXi F_local;
		if (tessellation == CollisionProxyTessellation::REGULAR)
		{
			// Use the same grid for all faces, so that neighboring faces match
			double longest_edge = 0;
			for (const LocalBoundary &local_boundary : total_local_boundary)
				for (int fi = 0; fi < local_boundary.size(); fi++)
					longest_edge = std::max(
						longest_edge,
						mesh::max_edge_length(
							extract_face_vertices(geom_bases[local_boundary.element_id()], local_boundary.local_primitive_id(fi)),
							Eigen::RowVector3i(0, 1, 2)));

			const int n_segments = std::max(1, int(std::ceil(longest_edge / max_edge_length)));
			regular_grid_triangle_barycentric_coordinates(n_segments + 1, UV, F_local);
		}

		for (const LocalBoundary &local_boundary : total_local_boundary)
		{
			if (local_boundary.type() != BoundaryType::TRI)
				log_and_throw_error("build_collision_proxy() is only implemented for tetrahedra!");

			const basis::ElementBases &elm = bases[local_boundary.element_id()];
			const basis::ElementBases &g = geom_bases[local_boundary.element_id()];
			for (int fi = 0; fi < local_boundary.size(); fi++)
			{
				const int local_fid = local_boundary.local_primitive_id(fi);

				if (tessellation == CollisionProxyTessellation::IRREGULAR)
				{
					// Use the shape of f to determine the tessellation
					const Eigen::MatrixXd node_positions = extract_face_vertices(g, local_fid);
					irregular_triangle_barycentric_coordinates(
						node_positions.row(0), node_positions.row(1), node_positions.row(2),
						max_edge_length, UV, F_local);
				}

				// Convert UV to appropirate UVW based on the local face id
				Eigen::MatrixXd UVW = uv_to_uvw(UV, local_fid);

				Eigen::MatrixXd V_local;
				g.eval_geom_mapping(UVW, V_local);
				assert(V_local.rows() == UV.rows());

				const int offset = proxy_vertices_list.size() / dim;
				for (const double x : V_local.reshaped<Eigen::RowMajor>())
					proxy_vertices_list.push_back(x);
				for (const int i : F_local.reshaped<Eigen::RowMajor>())
					proxy_faces_list.push_back(i + offset);

				for (const basis::Basis &basis : elm.bases)
				{
					const Eigen::MatrixXd basis_values = basis(UVW);

					for (const basis::Local2Global &global : basis.global())
					{
						for (int i = 0; i < basis_values.size(); i++)
						{
							displacement_map_entries_tmp.emplace_back(
								offset + i, global.index, global.val * basis_values(i));
						}
					}
				}
			}
		}

		// stitch collision proxy together
		stitch_mesh(
			Eigen::Map<RowMajorMatrixX<double>>(proxy_vertices_list.data(), proxy_vertices_list.size() / dim, dim),
			Eigen::Map<RowMajorMatrixX<int>>(proxy_faces_list.data(), proxy_faces_list.size() / dim, dim),
			displacement_map_entries_tmp,
			proxy_vertices, proxy_faces, displacement_map_entries);
	}

	// ========================================================================

	void build_collision_proxy_displacement_map(
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &geom_bases,
		const std::vector<mesh::LocalBoundary> &total_local_boundary,
		const int n_bases,
		const int dim,
		const Eigen::MatrixXd &proxy_vertices,
		std::vector<Eigen::Triplet<double>> &displacement_map_entries)
	{
		// for each vᵢ in proxy_vertices:
		//     find closest element (t)
		//     compute v̂ᵢ = g⁻¹(v) where g is the geometry mapping of t
		//     for each basis (ϕⱼ) in t:
		//         set W(i, j) = ϕⱼ(v̂ᵢ)

		// NOTE: this is only implemented for P1 geometry
		for (const basis::ElementBases &element_bases : geom_bases)
		{
			for (const basis::Basis &basis : element_bases.bases)
			{
				if (basis.order() != 1)
					log_and_throw_error("build_collision_proxy_displacement_map() is only implemented for P1 geometry!");
			}
		}

		// --------------------------------------------------------------------
		// build a BVH to find which element each proxy vertex belongs to
		std::vector<std::array<Eigen::Vector3d, 2>> boxes(
			geom_bases.size(), {{Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()}});
		for (int i = 0; i < geom_bases.size(); i++)
		{
			const Eigen::MatrixXd nodes = geom_bases[i].nodes();
			boxes[i][0].head(dim) = nodes.colwise().minCoeff();
			boxes[i][1].head(dim) = nodes.colwise().maxCoeff();
		}

		SimpleBVH::BVH bvh;
		bvh.init(boxes);

		// --------------------------------------------------------------------
		// build wide BVH to find closest point on the surface

		// assert(dim == 3);
		// fcpw::Scene<3> scene;
		// {
		// 	std::vector<Eigen::Vector3d> vertices;
		// 	vertices.reserve(geom_bases.size() * 4);
		// 	std::vector<std::array<int, 3>> faces;
		// 	faces.reserve(geom_bases.size() * 4);
		// 	for (const basis::ElementBases &elm : geom_bases)
		// 	{
		// 		const int offset = vertices.size();
		// 		for (int i = 0; i < 4; i++)
		// 			vertices.push_back(elm.bases[i].global()[0].node);
		// 		faces.push_back({{offset + 0, offset + 1, offset + 2}});
		// 		faces.push_back({{offset + 0, offset + 1, offset + 3}});
		// 		faces.push_back({{offset + 0, offset + 2, offset + 3}});
		// 		faces.push_back({{offset + 1, offset + 2, offset + 3}});
		// 	}

		// 	scene.setObjectTypes({{fcpw::PrimitiveType::Triangle}});
		// 	scene.setObjectVertexCount(vertices.size(), /*object_id=*/0);
		// 	scene.setObjectTriangleCount(faces.size(), /*object_id=*/0);

		// 	for (int i = 0; i < vertices.size(); i++)
		// 	{
		// 		scene.setObjectVertex(vertices[i].cast<float>(), i, /*object_id=*/0);
		// 	}

		// 	// specify the triangle indices
		// 	for (int i = 0; i < faces.size(); i++)
		// 	{
		// 		scene.setObjectTriangle(faces[i].data(), i, 0);
		// 	}

		// 	scene.build(fcpw::AggregateType::Bvh_SurfaceArea, true); // the second boolean argument enables vectorization
		// }

		// --------------------------------------------------------------------

		for (int i = 0; i < proxy_vertices.rows(); i++)
		{
			Eigen::Vector3d v = Eigen::Vector3d::Zero();
			v.head(dim) = proxy_vertices.row(i);

			std::vector<unsigned int> candidates;
			bvh.intersect_box(v, v, candidates);

			// find which element the proxy vertex belongs to
			int closest_element_id = -1;
			VectorNd vhat;
			for (const unsigned int element_id : candidates)
			{
				const Eigen::MatrixXd nodes = geom_bases[element_id].nodes();
				if (dim == 2)
				{
					assert(nodes.rows() == 3);
					Eigen::RowVector3d bc;
					igl::barycentric_coordinates(
						proxy_vertices.row(i), nodes.row(0), nodes.row(1), nodes.row(2), bc);
					// The P1 reference nodes are (0,0), (1,0), (0,1): the reference
					// coordinates are the weights of nodes 1 and 2.
					vhat = bc.tail<2>();
				}
				else
				{
					assert(dim == 3 && nodes.rows() == 4);
					Eigen::RowVector4d bc;
					igl::barycentric_coordinates(
						proxy_vertices.row(i), nodes.row(0), nodes.row(1), nodes.row(2), nodes.row(3), bc);
					// The P1 reference nodes are (0,0,0), (1,0,0), (0,1,0), (0,0,1).
					vhat = bc.tail<3>();
				}
				if (vhat.minCoeff() >= 0 && vhat.maxCoeff() <= 1 && vhat.sum() <= 1)
				{
					closest_element_id = element_id;
					break;
				}
			}

			if (closest_element_id < 0)
			{
				// perform a closest point query
				log_and_throw_error("build_collision_proxy_displacement_map(): closest point query not implemented!");
				// fcpw::Interaction<3> cpq_interaction;
				// scene.findClosestPoint(v.cast<float>(), cpq_interaction);

				// closest_element_id = cpq_interaction.primitiveIndex / 4;

				// const Eigen::MatrixXd nodes = geom_bases[closest_element_id].nodes();

				// assert(dim == 3 && nodes.rows() == 4);
				// Eigen::RowVector4d bc;
				// igl::barycentric_coordinates(
				// 	proxy_vertices.row(i), nodes.row(0), nodes.row(1), nodes.row(2), nodes.row(3), bc);
				// vhat = bc.tail<3>(); // the P1 reference nodes are 0, e_1, e_2, e_3
			}

			// compute the displacement map entries
			for (const basis::Basis &basis : bases[closest_element_id].bases)
			{
				const double basis_value = basis(vhat.transpose())(0);
				for (const basis::Local2Global &global : basis.global())
					displacement_map_entries.emplace_back(i, global.index, global.val * basis_value);
			}
		}
	}

	// ========================================================================

	void load_collision_proxy(
		const io::ResourceIO &resources,
		const std::string &mesh_filename,
		const std::string &weights_filename,
		const Eigen::VectorXi &in_node_to_node,
		const json &transformation,
		Eigen::MatrixXd &vertices,
		Eigen::VectorXi &codim_vertices,
		Eigen::MatrixXi &edges,
		Eigen::MatrixXi &faces,
		std::vector<Eigen::Triplet<double>> &displacement_map_entries)
	{
		load_collision_proxy_mesh(resources, mesh_filename, transformation, vertices, codim_vertices, edges, faces);
		load_collision_proxy_displacement_map(resources, weights_filename, in_node_to_node, vertices.rows(), displacement_map_entries);
	}

	void load_collision_proxy_mesh(
		const io::ResourceIO &resources,
		const std::string &mesh_filename,
		const json &transformation,
		Eigen::MatrixXd &vertices,
		Eigen::VectorXi &codim_vertices,
		Eigen::MatrixXi &edges,
		Eigen::MatrixXi &faces)
	{
		SurfaceMesh surface = MeshLoader(resources).load_surface(mesh_filename);
		vertices = std::move(surface.vertices);
		codim_vertices = std::move(surface.points);
		Eigen::MatrixXi codim_edges = std::move(surface.edges);
		faces = std::move(surface.faces);

		if (faces.size())
			igl::edges(faces, edges);

		utils::append_rows(edges, codim_edges);

		// Transform the collision proxy
		std::array<RowVectorNd, 2> bbox;
		bbox[0] = vertices.colwise().minCoeff();
		bbox[1] = vertices.colwise().maxCoeff();

		if (vertices.cols() > 2 && bbox[0][2] == bbox[1][2] && bbox[0][2] == 0)
		{
			vertices = vertices.leftCols(2).eval();
			bbox[0] = vertices.colwise().minCoeff();
			bbox[1] = vertices.colwise().maxCoeff();
		}

		MatrixNd A;
		VectorNd b;
		// TODO: pass correct unit scale
		GeometryLoader::construct_affine_transformation(
			/*unit_scale=*/1, transformation,
			(bbox[1] - bbox[0]).cwiseAbs().transpose(),
			A, b);
		vertices = (vertices * A.transpose()).rowwise() + b.transpose();
	}

	void load_collision_proxy_displacement_map(
		const io::ResourceIO &resources,
		const std::string &weights_filename,
		const Eigen::VectorXi &in_node_to_node,
		const size_t num_proxy_vertices,
		std::vector<Eigen::Triplet<double>> &displacement_map_entries)
	{
		const size_t num_fe_nodes = in_node_to_node.size();
		auto read_group = [&](const io::ResourceIO &reader, const std::string &root) {
			const auto child = [&](const std::string &path) {
				return (std::filesystem::path(root) / path).lexically_normal().generic_string();
			};
			const std::array<long, 2> shape = reader.read_shape_attribute(child("weight_triplets"), "shape");
			if (shape[0] != long(num_proxy_vertices) || shape[1] != long(num_fe_nodes))
				log_and_throw_error(
					"Collision proxy weights {} are {}x{}, expected {}x{} (proxy vertices x FE nodes).",
					weights_filename, shape[0], shape[1], num_proxy_vertices, num_fe_nodes);
			const std::vector<double> value_data = reader.read_double_vector(child("weight_triplets/values"));
			const std::vector<int> row_data = reader.read_int_vector(child("weight_triplets/rows"));
			const std::vector<int> col_data = reader.read_int_vector(child("weight_triplets/cols"));
			if (row_data.size() != value_data.size() || col_data.size() != value_data.size())
				log_and_throw_error(
					"Collision proxy weights {} have {} values, {} rows and {} columns.",
					weights_filename, value_data.size(), row_data.size(), col_data.size());
			Eigen::Map<const Eigen::VectorXd> values(value_data.data(), value_data.size());
			Eigen::Map<const Eigen::VectorXi> rows(row_data.data(), row_data.size());
			Eigen::Map<const Eigen::VectorXi> cols(col_data.data(), col_data.size());
			if (values.size() > 0
				&& (rows.minCoeff() < 0 || rows.maxCoeff() >= long(num_proxy_vertices)
					|| cols.minCoeff() < 0 || cols.maxCoeff() >= long(num_fe_nodes)))
				log_and_throw_error("Collision proxy weights {} reference an entry outside the {}x{} matrix.",
									weights_filename, num_proxy_vertices, num_fe_nodes);

			// TODO: use these to build the in_node_to_node map

			displacement_map_entries.clear();
			displacement_map_entries.reserve(values.size());

			assert(in_node_to_node.size() == num_fe_nodes);
			for (int i = 0; i < values.size(); i++)
			{
				// Rearrange the columns based on the FEM mesh node order
				const int node = in_node_to_node[cols[i]];
				if (node < 0)
					log_and_throw_error("Collision proxy weights {} reference input node {}, which is not an FE node.",
										weights_filename, cols[i]);
				displacement_map_entries.emplace_back(rows[i], node, values[i]);
			}
		};

		if (resources.is_group(weights_filename))
			read_group(resources, weights_filename);
		else
		{
			const io::HDF5IO weights(resources.materialize(weights_filename));
			read_group(weights, "");
		}
	}

	std::vector<std::set<int>> load_collision_proxy_collision_body_ids(
		const io::ResourceIO &resources,
		const std::string &filename,
		const Eigen::MatrixXi &faces,
		const size_t n_vertices)
	{
		if (!resources.exists(filename))
			log_and_throw_error("Cannot open body IDs file: {}", filename);
		const std::unique_ptr<std::istream> in = resources.open(filename, false);

		std::vector<std::set<int>> vertex_body_ids(n_vertices);
		std::string line, token;
		int f = 0;           // next face
		int line_number = 0; // of the current line, from 1
		int blank_line = 0;  // the first blank line, 0 if there is none
		while (std::getline(*in, line))
		{
			++line_number;
			std::set<int> face_ids;
			std::istringstream tokens(line);
			while (tokens >> token)
			{
				int id;
				const char *const end = token.data() + token.size();
				const auto [parsed_end, error] = std::from_chars(token.data(), end, id);
				if (error != std::errc() || parsed_end != end)
					log_and_throw_error("Body IDs file {}, line {}: \"{}\" is not an integer", filename, line_number, token);
				face_ids.insert(id);
			}

			// Only the end of the file may be blank: a blank line anywhere else is a face without IDs,
			// and skipping it would shift the IDs of all the faces after it.
			if (face_ids.empty())
			{
				if (blank_line == 0)
					blank_line = line_number;
				continue;
			}
			if (blank_line != 0)
				log_and_throw_error("Body IDs file {}, line {}: no IDs", filename, blank_line);

			if (f < faces.rows())
			{
				for (int lv = 0; lv < faces.cols(); lv++)
					vertex_body_ids[faces(f, lv)].insert(face_ids.begin(), face_ids.end());
			}
			f++;
		}
		if (f != faces.rows())
			log_and_throw_error(
				"Body IDs file {} has {} lines, but the collision mesh has {} {}",
				filename, f, faces.rows(), faces.cols() == 2 ? "edges" : "faces");
		return vertex_body_ids;
	}
} // namespace polyfem::mesh
