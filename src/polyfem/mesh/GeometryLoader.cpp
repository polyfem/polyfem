#include "GeometryLoader.hpp"

#include <polyfem/mesh/Mesh.hpp>
#include <polyfem/mesh/MeshLoader.hpp>
#include <polyfem/mesh/MeshUtils.hpp>
#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Selection.hpp>
#include <polyfem/utils/Logger.hpp>

#include <Eigen/Core>

#include <igl/edges.h>
#include <igl/boundary_facets.h>

#include <strnatcmp.h>

#include <map>

namespace polyfem::mesh
{
	using namespace polyfem::utils;

	namespace
	{
		/// Type of a geometry entry. An entry that keeps the default type but has the keys of another one is
		/// not a plain mesh: an array is unambiguous, the other types have to be named.
		std::string geometry_type(const json &geometry)
		{
			const std::string type = geometry["type"];
			if (type != "mesh")
				return type;
			if (is_param_valid(geometry, "array"))
				return "mesh_array";
			for (const auto &[key, other_type] : std::map<std::string, std::string>{{"normal", "plane"}, {"height", "ground"}, {"mesh_sequence", "mesh_sequence"}})
				if (is_param_valid(geometry, key))
					log_and_throw_error("Geometry with \"{}\" needs \"type\": \"{}\".", key, other_type);
			return type;
		}

		/// Warns about the options that are set for an obstacle but only apply to simulated meshes.
		void warn_ignored_obstacle_options(const json &geometry)
		{
			std::vector<std::string> ignored;
			for (const char *key : {"volume_selection", "point_selection", "geometry_selection", "curve_selection"})
				if (is_param_valid(geometry, key))
					ignored.push_back(key);

			const json advanced = geometry.value("advanced", json::object());
			if (advanced.value("normalize_mesh", false))
				ignored.push_back("advanced/normalize_mesh");
			if (advanced.value("force_linear_geometry", false))
				ignored.push_back("advanced/force_linear_geometry");
			if (advanced.value("min_component", -1) != -1)
				ignored.push_back("advanced/min_component");

			if (!ignored.empty())
				logger().warn("Obstacles ignore the option(s) {}.", fmt::join(ignored, ", "));
		}

		/// Appends the meshes in order. Every append rebuilds the topology of the whole result, so that merging
		/// neighbors first takes O(n log n) time instead of O(n^2).
		std::unique_ptr<Mesh> merge_meshes(std::vector<std::unique_ptr<Mesh>> meshes)
		{
			for (size_t step = 1; step < meshes.size(); step *= 2)
			{
				for (size_t i = 0; i + step < meshes.size(); i += 2 * step)
				{
					meshes[i]->append(*meshes[i + step]);
					meshes[i + step].reset();
				}
			}
			return meshes.empty() ? nullptr : std::move(meshes.front());
		}

		/// First boundary condition of the list with the given ID, or null. Entries can be file names, which
		/// have no ID.
		const json *find_displacement(const std::vector<json> &conditions, const int id)
		{
			for (const json &condition : conditions)
			{
				if (!is_param_valid(condition, "id"))
					continue;
				for (const json &condition_id : utils::json_as_array(condition["id"]))
					if (condition_id == "all" || condition_id == id)
						return &condition;
			}
			return nullptr;
		}
	} // namespace

	LoadedGeometry GeometryLoader::load(
		const json &geometry,
		const std::vector<json> &obstacle_displacements,
		const std::vector<json> &dirichlet_conditions,
		const bool non_conforming) const
	{
		LoadedGeometry result;
		result.fem = load_fem(geometry, non_conforming);
		if (!result.fem)
			log_and_throw_error("Configured geometry contains no enabled FEM mesh.");
		result.obstacle = load_obstacles(
			geometry, obstacle_displacements, dirichlet_conditions,
			result.fem->dimension(), non_conforming);
		return result;
	}

	void GeometryLoader::apply_geometry_selection(
		Mesh &mesh,
		const json &geometry_selection) const
	{
		if (geometry_selection.is_object() && geometry_selection.contains("same_as_volume"))
		{
			if (!geometry_selection["same_as_volume"].get<bool>())
				return;

			std::vector<int> geometry_ids(mesh.n_elements());
			for (int e = 0; e < mesh.n_elements(); ++e)
				geometry_ids[e] = mesh.get_body_id(e);
			mesh.set_geometry_ids(geometry_ids);
			return;
		}

		Selection::BBox bbox;
		mesh.bounding_box(bbox[0], bbox[1]);
		const auto selections = Selection::build_selections(geometry_selection, bbox, resources_);

		Eigen::MatrixXd barycenters;
		mesh.compute_element_barycenters(barycenters);
		std::vector<int> geometry_ids(mesh.n_elements(), 0);
		for (int e = 0; e < mesh.n_elements(); ++e)
		{
			const auto vertices = mesh.element_vertices(e);
			for (const auto &selection : selections)
			{
				if (selection->inside(e, vertices, barycenters.row(e)))
				{
					geometry_ids[e] = selection->id(e, vertices, barycenters.row(e));
					break;
				}
			}
		}
		mesh.set_geometry_ids(geometry_ids);
	}

	std::unique_ptr<Mesh> GeometryLoader::load_fem_entry(
		const json &j_mesh,
		const bool non_conforming) const
	{
		if (!is_param_valid(j_mesh, "mesh"))
			log_and_throw_error("Mesh {} is mising a \"mesh\" field!", j_mesh.dump());

		if (j_mesh["extract"].get<std::string>() != "volume")
			log_and_throw_error("Only volumetric elements are implemented for FEM meshes!");

		std::unique_ptr<Mesh> mesh = MeshLoader(resources_).load_fem(j_mesh["mesh"].get<std::string>(), non_conforming);
		// --------------------------------------------------------------------

		// NOTE: Normaliziation is done before transformations are applied and/or any selection operators
		if (j_mesh["advanced"]["normalize_mesh"])
			mesh->normalize();

		// --------------------------------------------------------------------

		Selection::BBox bbox;
		mesh->bounding_box(bbox[0], bbox[1]);

		const std::string unit = j_mesh["unit"];
		double unit_scale = 1;
		if (!unit.empty())
			unit_scale = Units::convert(1, unit, units_.length());

		{
			MatrixNd A;
			VectorNd b;
			construct_affine_transformation(
				unit_scale,
				j_mesh["transformation"],
				(bbox[1] - bbox[0]).cwiseAbs().transpose(),
				A, b);
			if (A.determinant() <= 0)
				log_and_throw_error(
					"The transformation of {} mirrors or flattens the mesh, which inverts its elements; the scale factors of a simulated mesh must be positive.",
					j_mesh["mesh"].get<std::string>());
			mesh->apply_affine_transformation(A, b);
		}

		mesh->bounding_box(bbox[0], bbox[1]);

		// --------------------------------------------------------------------
		std::vector<std::shared_ptr<Selection>> surface_selections =
			is_param_valid(j_mesh, "surface_selection") ? Selection::build_selections(j_mesh["surface_selection"], bbox, resources_) : std::vector<std::shared_ptr<Selection>>();

		// --------------------------------------------------------------------

		const int n_refs = j_mesh["n_refs"];
		const double refinement_location = j_mesh["advanced"]["refinement_location"];
		// TODO: renable this
		// if (n_refs <= 0 && args["poly_bases"] == "MFSHarmonic" && mesh->has_poly())
		// {
		// 	if (args["force_no_ref_for_harmonic"])
		// 		logger().warn("Using harmonic bases without refinement");
		// 	else
		// 		n_refs = 1;
		// }
		// A selection replaces the stored body ids, unless it only offsets them.
		const json &volume_selection = j_mesh["volume_selection"];
		const bool has_volume_selection =
			!volume_selection.is_null() && !(volume_selection.is_array() && volume_selection.empty())
			&& !(volume_selection.is_object() && volume_selection.size() == 1 && volume_selection.contains("id_offset"));

		if (n_refs > 0)
		{
			// The edges, faces, and elements of a refined non-conforming mesh inherit the ids.
			if (mesh->is_conforming() && mesh->has_boundary_ids() && surface_selections.empty())
				log_and_throw_error("Unable to refine a mesh with stored surface selections; provide an explicit surface_selection to recompute them after refinement.");
			if (mesh->has_node_ids() && !is_param_valid(j_mesh, "point_selection"))
				log_and_throw_error("Unable to refine a mesh with stored point selections; provide an explicit point_selection to recompute them after refinement.");
			if (mesh->has_geometry_ids() && !is_param_valid(j_mesh, "geometry_selection"))
				log_and_throw_error("Unable to refine a mesh with stored geometry selections; provide an explicit geometry_selection to recompute them after refinement.");
			if (mesh->orders().size() > 0 && mesh->orders().maxCoeff() > 1)
				logger().warn("Refinement drops the higher-order geometry of the mesh; the refined mesh is linear.");

			// A refined conforming mesh loses the body ids, so they are kept only if they are uniform.
			assert(mesh->n_elements() > 0);
			const int uniform_value = mesh->get_body_id(0);
			bool is_uniform = true;
			for (int i = 1; i < mesh->n_elements(); ++i)
				is_uniform = is_uniform && mesh->get_body_id(i) == uniform_value;
			if (!is_uniform && mesh->is_conforming())
			{
				if (!has_volume_selection)
					log_and_throw_error("Unable to refine a mesh with several stored body ids (n_refs={}); provide an explicit volume_selection to recompute them after refinement.", n_refs);
				logger().warn("Refinement drops the stored body ids; the elements that volume_selection does not select get the id 0.");
			}

			if (refinement_location != 0.5 && (mesh->is_volume() || !mesh->has_poly()))
				logger().warn("refinement_location is only used for polygons with more than four sides, all other cells are split in the middle.");

			logger().info("Performing global h-refinement with {} refinements", n_refs);
			mesh->refine(n_refs, refinement_location);
			if (is_uniform)
				mesh->set_body_ids(std::vector<int>(mesh->n_elements(), uniform_value));
		}

		// --------------------------------------------------------------------

		if (j_mesh["advanced"]["min_component"].get<int>() != -1)
			log_and_throw_error("Option \"min_component\" in geometry not implement yet!");
		// TODO:
		// if (args["min_component"] > 0) {
		// 	Eigen::SparseMatrix<int> adj;
		// 	igl::facet_adjacency_matrix(boundary_triangles, adj);
		// 	Eigen::MatrixXi C, counts;
		// 	igl::connected_components(adj, C, counts);
		// 	std::vector<int> valid;
		// 	const int min_count = args["min_component"];
		// 	for (int i = 0; i < counts.size(); ++i) {
		// 		if (counts(i) >= min_count) {
		// 			valid.push_back(i);
		// 		}
		// 	}
		// 	tris.clear();
		// 	for (int i = 0; i < C.size(); ++i) {
		// 		for (int v : valid) {
		// 			if (v == C(i)) {
		// 				tris.emplace_back(boundary_triangles(i, 0), boundary_triangles(i, 1), boundary_triangles(i, 2));
		// 				break;
		// 			}
		// 		}
		// 	}
		// 	boundary_triangles.resize(tris.size(), 3);
		// 	for (int i = 0; i < tris.size(); ++i) {
		// 		boundary_triangles.row(i) << std::get<0>(tris[i]), std::get<1>(tris[i]), std::get<2>(tris[i]);
		// 	}
		// }

		// --------------------------------------------------------------------

		if (j_mesh["advanced"]["force_linear_geometry"].get<bool>())
			log_and_throw_error("Option \"force_linear_geometry\" in geometry not implement yet!");
		// TODO:
		// if (!iso_parametric()) {
		// 	if (args["force_linear_geometry"] || mesh->orders().size() <= 0) {
		// 		geom_disc_orders.resizeLike(disc_orders);
		// 		geom_disc_orders.setConstant(1);
		// 	} else {
		// 		geom_disc_orders = mesh->orders();
		// 	}
		// }

		// --------------------------------------------------------------------

		const std::vector<std::shared_ptr<Selection>> node_selections =
			is_param_valid(j_mesh, "point_selection") ? Selection::build_selections(j_mesh["point_selection"], bbox, resources_) : std::vector<std::shared_ptr<Selection>>();

		if (!node_selections.empty())
		{
			bool boundary_only = true;
			for (const auto &selection : node_selections)
			{
				if (!selection->boundary_only())
				{
					boundary_only = false;
					break;
				}
			}

			mesh->compute_node_ids([&](const size_t n_id, const RowVectorNd &p, bool is_boundary) {
				if (boundary_only && !is_boundary)
					return -1;

				const std::vector<int> tmp = {int(n_id)};
				for (const auto &selection : node_selections)
				{
					if (selection->boundary_only() && !is_boundary)
						continue;

					if (selection->inside(n_id, tmp, p))
						return selection->id(n_id, tmp, p);
				}
				return is_boundary ? std::numeric_limits<int>::max() : -1; // not selected
			});
		}

		if (!j_mesh["curve_selection"].is_null())
			log_and_throw_error("Geometry curve selections are not implemented!");

		// --------------------------------------------------------------------

		if (!surface_selections.empty())
		{
			bool boundary_only = true;
			for (const auto &selection : surface_selections)
			{
				if (!selection->boundary_only())
				{
					boundary_only = false;
					break;
				}
			}

			mesh->compute_boundary_ids([&](const size_t p_id, const std::vector<int> &vs, const RowVectorNd &p, bool is_boundary) {
				if (boundary_only && !is_boundary)
					return -1;

				for (const auto &selection : surface_selections)
				{
					if (selection->boundary_only() && !is_boundary)
						continue;

					if (selection->inside(p_id, vs, p))
						return selection->id(p_id, vs, p);
				}
				return is_boundary ? std::numeric_limits<int>::max() : -1; // not selected
			});
		}

		// --------------------------------------------------------------------

		// If the selection is of the form {"id_offset": ...}
		if (volume_selection.is_object()
			&& volume_selection.size() == 1
			&& volume_selection.contains("id_offset"))
		{
			const int id_offset = volume_selection["id_offset"].get<int>();
			if (id_offset != 0)
			{
				const int n_body_ids = mesh->n_elements();
				std::vector<int> body_ids(n_body_ids);
				for (int i = 0; i < n_body_ids; ++i)
					body_ids[i] = mesh->get_body_id(i) + id_offset;
				mesh->set_body_ids(body_ids);
			}
		}
		else
		{
			// Specified volume selection has priority over mesh's stored ids
			std::vector<std::shared_ptr<Selection>> volume_selections =
				Selection::build_selections(volume_selection, bbox, resources_);

			// Append the mesh's stored ids to the volume selection as a lowest priority selection
			if (mesh->has_body_ids())
				volume_selections.push_back(std::make_shared<SpecifiedSelection>(mesh->get_body_ids()));

			mesh->compute_body_ids([&](const size_t cell_id, const std::vector<int> &vs, const RowVectorNd &p) -> int {
				for (const auto &selection : volume_selections)
				{
					// TODO: add vs to compute_body_ids
					if (selection->inside(cell_id, vs, p))
						return selection->id(cell_id, vs, p);
				}
				return 0;
			});
		}

		// --------------------------------------------------------------------

		if (is_param_valid(j_mesh, "geometry_selection"))
			apply_geometry_selection(*mesh, j_mesh["geometry_selection"]);

		// --------------------------------------------------------------------

		return mesh;
	}

	// ========================================================================

	std::unique_ptr<Mesh> GeometryLoader::load_fem(
		const json &geometry,
		const bool non_conforming) const
	{
		// --------------------------------------------------------------------

		if (geometry.empty())
			log_and_throw_error("Provided geometry is empty!");

		std::vector<json> geometries = utils::json_as_array(geometry);

		// --------------------------------------------------------------------

		std::vector<std::unique_ptr<Mesh>> meshes;

		for (const json &geometry : geometries)
		{
			if (!geometry["enabled"].get<bool>() || geometry["is_obstacle"].get<bool>())
				continue;

			const std::string type = geometry_type(geometry);
			if (type != "mesh" && type != "mesh_array")
				log_and_throw_error("Invalid geometry type \"{}\" for FEM mesh!", type);

			meshes.push_back(load_fem_entry(geometry, non_conforming));
			const Mesh &mesh = *meshes.back();
			if (mesh.dimension() != meshes.front()->dimension())
				log_and_throw_error(
					"{} is a {}D mesh, but the geometries before it are {}D.",
					geometry["mesh"].get<std::string>(), mesh.dimension(), meshes.front()->dimension());

			if (type == "mesh_array")
			{
				Selection::BBox bbox;
				mesh.bounding_box(bbox[0], bbox[1]);

				const long dim = mesh.dimension();
				const bool is_offset_relative = geometry["array"]["relative"];
				const double offset = geometry["array"]["offset"];
				const VectorNd dimensions = (bbox[1] - bbox[0]);
				const VectorNi size = geometry["array"]["size"];
				if (size.size() != dim)
					log_and_throw_error("mesh_array: \"array/size\" needs one entry per dimension ({}), got {}.", dim, size.size());

				for (int i = 0; i < size[0]; ++i)
				{
					for (int j = 0; j < size[1]; ++j)
					{
						for (int k = 0; k < (size.size() > 2 ? size[2] : 1); ++k)
						{
							if (i == 0 && j == 0 && k == 0)
								continue;

							RowVectorNd translation = offset * Eigen::RowVector3d(i, j, k).head(dim);
							if (is_offset_relative)
								translation.array() *= dimensions.array();

							std::unique_ptr<Mesh> copy_mesh = mesh.copy();
							copy_mesh->apply_affine_transformation(MatrixNd::Identity(dim, dim), translation);
							meshes.push_back(std::move(copy_mesh));
						}
					}
				}
			}
		}

		// --------------------------------------------------------------------

		return merge_meshes(std::move(meshes));
	}

	// ========================================================================

	SurfaceMesh GeometryLoader::load_surface(
		const json &j_mesh,
		const int dim,
		VectorNd *reference_dimensions) const
	{
		if (!is_param_valid(j_mesh, "mesh"))
			log_and_throw_error("Mesh obstacle {} is mising a \"mesh\" field!", j_mesh.dump());

		SurfaceMesh result = MeshLoader(resources_).load_surface(j_mesh["mesh"].get<std::string>(), /*keep_volume=*/true);
		auto &vertices = result.vertices;
		auto &codim_vertices = result.points;
		auto &codim_edges = result.edges;
		auto &faces = result.faces;
		auto &tets = result.tets;

		const int prev_dim = vertices.cols();
		vertices.conservativeResize(vertices.rows(), dim);
		if (prev_dim < dim)
			vertices.rightCols(dim - prev_dim).setZero();

		// --------------------------------------------------------------------

		{
			const std::string unit = j_mesh["unit"];
			double unit_scale = 1;
			if (!unit.empty())
				unit_scale = Units::convert(1, unit, units_.length());

			VectorNd mesh_dimensions = (vertices.colwise().maxCoeff() - vertices.colwise().minCoeff()).cwiseAbs();
			if (reference_dimensions != nullptr)
			{
				if (reference_dimensions->size() == 0)
					*reference_dimensions = mesh_dimensions;
				else
					mesh_dimensions = *reference_dimensions;
			}
			MatrixNd A;
			VectorNd b;
			construct_affine_transformation(unit_scale, j_mesh["transformation"], mesh_dimensions, A, b);
			vertices = vertices * A.transpose();
			vertices.rowwise() += b.transpose();
		}

		// Preserve volumetric (2D triangle) connectivity for optional volumetric paraview export.
		// In 3D a tet mesh's tets come from load_surface with keep_volume.
		if (dim == 2 && tets.rows() == 0 && faces.rows() > 0 && faces.cols() == 3)
			tets = faces;

		std::string extract = j_mesh["extract"];
		// Default: "volume" clashes with defaults for non obstacle, here assume volume is suface
		if (extract == "volume")
			extract = "surface";

		if (extract == "points")
		{
			// points -> vertices (drop edges and faces)
			codim_edges.resize(0, 0);
			faces.resize(0, 0);
			codim_vertices.resize(vertices.rows());
			for (int i = 0; i < codim_vertices.size(); ++i)
				codim_vertices[i] = i;
		}
		else if (extract == "edges" && faces.size() != 0)
		{
			// edges -> edges (drop faces)
			Eigen::MatrixXi edges;
			igl::edges(faces, edges);
			faces.resize(0, 0);
			codim_edges.conservativeResize(codim_edges.rows() + edges.rows(), 2);
			codim_edges.bottomRows(edges.rows()) = edges;
		}
		else if (extract == "surface" && dim == 2 && faces.size() != 0)
		{
			// surface (2D) -> boundary edges (drop faces and interior edges)
			Eigen::MatrixXi boundary_edges;
			igl::boundary_facets(faces, boundary_edges);
			codim_edges.conservativeResize(codim_edges.rows() + boundary_edges.rows(), 2);
			codim_edges.bottomRows(boundary_edges.rows()) = boundary_edges;
			faces.resize(0, 0); // Clear faces
		}
		// surface (3D) -> boundary faces
		// Surface extraction in 3D already has the desired faces from MeshLoader.
		else if (extract == "volume")
		{
			// volume -> undefined
			log_and_throw_error("Volumetric elements not supported for collision obstacles!");
		}

		if (j_mesh["n_refs"].get<int>() != 0)
		{
			if (faces.size() != 0)
				log_and_throw_error("Option \"n_refs\" for triangle obstacles not implement yet!");

			const int n_refs = j_mesh["n_refs"];
			const double refinement_location = j_mesh["advanced"]["refinement_location"];
			for (int i = 0; i < n_refs; i++)
			{
				const size_t n_vertices = vertices.rows();
				const size_t n_edges = codim_edges.rows();
				vertices.conservativeResize(n_vertices + n_edges, vertices.cols());
				codim_edges.conservativeResize(2 * n_edges, codim_edges.cols());
				for (size_t ei = 0; ei < n_edges; ei++)
				{
					const int v0i = codim_edges(ei, 0);
					const int v1i = codim_edges(ei, 1);
					const int v2i = n_vertices + ei;
					vertices.row(v2i) = (vertices.row(v1i) - vertices.row(v0i)) * refinement_location + vertices.row(v0i);
					codim_edges.row(ei) << v0i, v2i;
					codim_edges.row(n_edges + ei) << v2i, v1i;
				}
			}
		}
		return result;
	}

	// ========================================================================

	Obstacle GeometryLoader::load_obstacles(
		const json &geometry,
		const std::vector<json> &displacements,
		const std::vector<json> &dirichlets,
		const int dim,
		const bool) const
	{
		Obstacle obstacle;

		if (geometry.empty())
			return obstacle;

		std::vector<json> geometries = utils::json_as_array(geometry);

		for (const json &geometry : geometries)
		{

			if (!geometry["is_obstacle"].get<bool>())
				continue;

			if (!geometry["enabled"].get<bool>())
				continue;

			const std::string type = geometry_type(geometry);
			warn_ignored_obstacle_options(geometry);
			if (type == "mesh" || type == "mesh_array")
			{
				SurfaceMesh loaded = load_surface(geometry, dim);
				Eigen::MatrixXd &vertices = loaded.vertices;
				Eigen::VectorXi &codim_vertices = loaded.points;
				Eigen::MatrixXi &codim_edges = loaded.edges;
				Eigen::MatrixXi &faces = loaded.faces;
				Eigen::MatrixXi &tets = loaded.tets;

				if (type == "mesh_array")
				{
					const Selection::BBox bbox{{vertices.colwise().minCoeff(), vertices.colwise().maxCoeff()}};

					const bool is_offset_relative = geometry["array"]["relative"];
					const double offset = geometry["array"]["offset"];
					const VectorNd dimensions = (bbox[1] - bbox[0]);
					const VectorNi size = geometry["array"]["size"];
					if (size.size() != dim)
						log_and_throw_error("mesh_array: \"array/size\" needs one entry per dimension ({}), got {}.", dim, size.size());

					const int N = size.head(dim).prod();
					const int nV = vertices.rows(), nCV = codim_vertices.rows(), nCE = codim_edges.rows(), nF = faces.rows(), nT = tets.rows();

					vertices.conservativeResize(N * nV, Eigen::NoChange);
					codim_vertices.conservativeResize(N * nCV, Eigen::NoChange);
					codim_edges.conservativeResize(N * nCE, Eigen::NoChange);
					faces.conservativeResize(N * nF, Eigen::NoChange);
					tets.conservativeResize(N * nT, tets.cols());

					for (int i = 0; i < size[0]; ++i)
					{
						for (int j = 0; j < size[1]; ++j)
						{
							for (int k = 0; k < (size.size() > 2 ? size[2] : 1); ++k)
							{
								RowVectorNd translation = offset * Eigen::RowVector3d(i, j, k).head(vertices.cols());
								if (is_offset_relative)
									translation.array() *= dimensions.array();

								int n = i * size[1] + j;
								if (size.size() > 2)
									n = n * size[2] + k;
								if (n == 0)
									continue;

								vertices.middleRows(n * nV, nV) = vertices.topRows(nV).rowwise() + translation;
								if (nCV)
									codim_vertices.segment(n * nCV, nCV) = codim_vertices.head(nCV).array() + n * nV;
								if (nCE)
									codim_edges.middleRows(n * nCE, nCE) = codim_edges.topRows(nCE).array() + n * nV;
								if (nF)
									faces.middleRows(n * nF, nF) = faces.topRows(nF).array() + n * nV;
								if (nT)
									tets.middleRows(n * nT, nT) = tets.topRows(nT).array() + n * nV;
							}
						}
					}
				}

				json displacement = "{\"value\":[0, 0, 0]}"_json;
				if (is_param_valid(geometry, "surface_selection"))
				{
					if (!geometry["surface_selection"].is_number())
						log_and_throw_error("Invalid surface_selection for obstacle, needs to be an integer!");

					const int id = geometry["surface_selection"];
					const json *condition = find_displacement(displacements, id);
					if (condition == nullptr)
						condition = find_displacement(dirichlets, id);
					if (condition != nullptr)
						displacement = *condition;
				}

				obstacle.append_mesh(
					vertices, codim_vertices, codim_edges, faces, displacement, resources_, tets);
			}
			else if (type == "plane")
			{
				const VectorNd point = geometry["point"], normal = geometry["normal"];
				if (point.size() != dim || normal.size() != dim)
					log_and_throw_error(
						"plane: \"point\" and \"normal\" need one entry per dimension ({}), got {} and {}.",
						dim, point.size(), normal.size());
				if (normal.isZero())
					log_and_throw_error("plane: \"normal\" is zero.");
				obstacle.append_plane(point, normal);
			}
			else if (type == "ground")
			{
				const VectorNd up = VectorNd::Unit(dim, 1);
				obstacle.append_plane(geometry["height"].get<double>() * up, up);
			}
			else if (type == "mesh_sequence")
			{
				std::vector<std::string> mesh_files;
				if (geometry["mesh_sequence"].is_array())
				{
					mesh_files = geometry["mesh_sequence"].get<std::vector<std::string>>();
				}
				else
				{
					assert(geometry["mesh_sequence"].is_string());
					const std::string sequence = geometry["mesh_sequence"].get<std::string>();
					mesh_files = resources_.is_group(sequence) ? resources_.list(sequence) : resources_.glob(sequence);
					// Sort the file names naturally
					std::sort(mesh_files.begin(), mesh_files.end(), [](const std::string &p1, const std::string &p2) {
						return strnatcmp(p1.c_str(), p2.c_str()) < 0;
					});
				}

				if (mesh_files.empty())
					log_and_throw_error("mesh_sequence {} contains no files.", geometry["mesh_sequence"].dump());

				std::vector<Eigen::MatrixXd> vertices(mesh_files.size());
				Eigen::VectorXi codim_vertices;
				Eigen::MatrixXi codim_edges;
				Eigen::MatrixXi faces;
				Eigen::MatrixXi tets;

				const auto is_equal = [](const auto &a, const auto &b) {
					return a.rows() == b.rows() && a.cols() == b.cols() && a == b;
				};

				// "dimensions" fixes the size of the first frame; the same map applies to the others.
				VectorNd first_dimensions;
				for (int i = 0; i < mesh_files.size(); ++i)
				{
					json jmesh = geometry;
					jmesh["mesh"] = mesh_files[i];

					SurfaceMesh loaded = load_surface(jmesh, dim, &first_dimensions);
					vertices[i] = std::move(loaded.vertices);
					Eigen::VectorXi &tmp_codim_vertices = loaded.points;
					Eigen::MatrixXi &tmp_codim_edges = loaded.edges;
					Eigen::MatrixXi &tmp_faces = loaded.faces;
					Eigen::MatrixXi &tmp_tets = loaded.tets;
					if (i == 0)
					{
						codim_vertices = tmp_codim_vertices;
						codim_edges = tmp_codim_edges;
						faces = tmp_faces;
						tets = tmp_tets;
					}
					else if (
						vertices[i].rows() != vertices[0].rows() || !is_equal(codim_vertices, tmp_codim_vertices)
						|| !is_equal(codim_edges, tmp_codim_edges) || !is_equal(faces, tmp_faces) || !is_equal(tets, tmp_tets))
					{
						log_and_throw_error(
							"mesh_sequence: {} and {} have different vertices or connectivity; all frames must be the same mesh with moved vertices.",
							mesh_files[0], mesh_files[i]);
					}
				}

				obstacle.append_mesh_sequence(
					vertices, codim_vertices, codim_edges, faces, geometry["fps"], tets);
			}
			else
			{
				log_and_throw_error("Invalid geometry type \"{}\" for obstacle!", type);
			}
		}

		obstacle.set_units(units_);
		return obstacle;
	}

	// ========================================================================

	void GeometryLoader::construct_affine_transformation(
		const double unit_scale,
		const json &transform,
		const VectorNd &mesh_dimensions,
		MatrixNd &A,
		VectorNd &b)
	{
		const int dim = mesh_dimensions.size();

		// -----
		// Scale
		// -----

		// One entry per dimension; the third entry of a 3D value is ignored in 2D.
		const auto read_factors = [&](const std::string &key) {
			if (transform[key].size() < dim || transform[key].size() > 3)
				log_and_throw_error(
					"Geometry transformation: \"{}\" needs one entry per dimension ({}), got {}.", key, dim, transform[key].dump());
			RowVectorNd factors = transform[key];
			factors.conservativeResize(dim);
			return factors;
		};

		RowVectorNd scale;
		if (transform["dimensions"].is_number())
		{
			// Inputs written by older versions contain the former default, 1, which had no effect.
			if (transform["dimensions"] != 1)
				log_and_throw_error(
					"Geometry transformation: \"dimensions\" needs one entry per dimension ({}), got {}.", dim, transform["dimensions"].dump());
			logger().warn("Geometry transformation: ignoring \"dimensions\": 1, it needs one entry per dimension.");
		}

		if (transform["dimensions"].is_array() && !transform["dimensions"].empty())
		{
			const VectorNd modified_dimensions =
				(mesh_dimensions.array() == 0).select(1, mesh_dimensions);

			scale = read_factors("dimensions");
			scale.array() /= modified_dimensions.transpose().array();
		}
		else if (transform["scale"].is_number())
		{
			scale.setConstant(dim, transform["scale"].get<double>());
		}
		else if (transform["scale"].empty())
		{
			scale.setOnes(dim);
		}
		else
		{
			scale = read_factors("scale");
		}

		A = (unit_scale * scale).asDiagonal();

		// ------
		// Rotate
		// ------

		// Rotate around the models origin NOT the bodies center of mass.
		// We could expose this choice as a "rotate_around" field.
		MatrixNd R = MatrixNd::Identity(dim, dim);
		if (!transform["rotation"].is_null())
		{
			if (dim == 2)
			{
				const std::vector<json> rotation = utils::json_as_array(transform["rotation"]);
				if (rotation.size() > 1 || (rotation.size() == 1 && !rotation[0].is_number()))
					log_and_throw_error("Invalid 2D rotation {}; 2D rotations can only be a angle in degrees.", transform["rotation"].dump());
				if (rotation.size() == 1)
					R = Eigen::Rotation2Dd(deg2rad(rotation[0].get<double>())).toRotationMatrix();
			}
			else if (dim == 3)
			{
				R = to_rotation_matrix(transform["rotation"], transform["rotation_mode"]);
			}
		}

		A = R * A; // Scale first, then rotate

		// ---------
		// Translate
		// ---------

		b = transform["translation"];
		const int translation_size = b.size();
		b.conservativeResize(dim);
		if (translation_size < dim)
			b.tail(dim - translation_size).setZero();
	}

} // namespace polyfem::mesh
