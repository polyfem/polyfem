#include <polyfem/optimization/forms/SurfaceCollisionMesh.hpp>

#include <polyfem/io/OutData.hpp>
#include <polyfem/utils/Logger.hpp>

#include <Eigen/Core>

#include <algorithm>
#include <memory>

namespace polyfem::solver
{
	std::vector<std::vector<int>> selected_boundary_ids_of_nodes(
		const varform::DifferentiableVarForm &varform,
		const std::vector<basis::ElementBases> &bases,
		const int n_nodes,
		const std::set<int> &boundary_ids)
	{
		const mesh::Mesh &mesh = varform.get_mesh();

		std::vector<std::set<int>> ids(n_nodes);
		for (const auto &lb : varform.boundary_state().total_local_boundary)
		{
			const basis::ElementBases &bs = bases[lb.element_id()];
			for (int i = 0; i < lb.size(); ++i)
			{
				const int primitive_global_id = lb.global_primitive_id(i);
				const int boundary_id = mesh.get_boundary_id(primitive_global_id);
				if (boundary_ids.count(boundary_id) == 0)
					continue;

				for (const int n : bs.local_nodes_for_primitive(primitive_global_id, mesh))
				{
					for (const auto &g : bs.bases[n].global())
					{
						if (g.index >= n_nodes)
							log_and_throw_adjoint_error("The nodes of the selected surfaces are not vertices of the collision mesh.");
						ids[g.index].insert(boundary_id);
					}
				}
			}
		}

		std::vector<std::vector<int>> sorted_ids;
		sorted_ids.reserve(ids.size());
		for (const std::set<int> &s : ids)
			sorted_ids.emplace_back(s.begin(), s.end());
		return sorted_ids;
	}

	bool have_common_id(const std::vector<int> &a, const std::vector<int> &b)
	{
		for (auto i = a.begin(), j = b.begin(); i != a.end() && j != b.end();)
		{
			if (*i == *j)
				return true;
			if (*i < *j)
				++i;
			else
				++j;
		}
		return false;
	}

	ipc::CollisionMesh build_surface_collision_mesh(
		const varform::DifferentiableVarForm &varform,
		const std::vector<basis::ElementBases> &bases,
		const int n_bases,
		const std::set<int> &boundary_ids)
	{
		Eigen::MatrixXd node_positions;
		Eigen::MatrixXi boundary_edges, boundary_triangles;
		std::vector<Eigen::Triplet<double>> displacement_map_entries;
		io::OutGeometryData::extract_boundary_mesh(
			varform.get_mesh(), n_bases, bases, varform.boundary_state().total_local_boundary,
			node_positions, boundary_edges, boundary_triangles, displacement_map_entries);

		std::vector<std::vector<int>> vertex_ids = selected_boundary_ids_of_nodes(varform, bases, node_positions.rows(), boundary_ids);
		// The faces of hexahedra are split at their center, an additional vertex after the nodes.
		for (const auto &lb : varform.boundary_state().total_local_boundary)
		{
			for (int i = 0; i < lb.size(); ++i)
			{
				const size_t center = size_t(n_bases) + lb.global_primitive_id(i);
				const int boundary_id = varform.get_mesh().get_boundary_id(lb.global_primitive_id(i));
				if (center < vertex_ids.size() && boundary_ids.count(boundary_id) > 0)
					vertex_ids[center] = {boundary_id};
			}
		}

		// Shared because ipc-toolkit copies can_collide at every collision search.
		const auto ids = std::make_shared<const std::vector<std::vector<int>>>(std::move(vertex_ids));

		std::vector<bool> is_on_surface(ids->size());
		for (size_t i = 0; i < ids->size(); ++i)
			is_on_surface[i] = !(*ids)[i].empty();
		if (std::none_of(is_on_surface.begin(), is_on_surface.end(), [](const bool b) { return b; }))
			log_and_throw_adjoint_error("No boundary face of the mesh has one of the selected surface ids {}.", fmt::join(boundary_ids, ", "));

		// Keep only the edges and triangles with all vertices on the selected sides.
		const auto on_surface = [&is_on_surface](const Eigen::MatrixXi &primitives) -> Eigen::MatrixXi {
			std::vector<int> rows;
			for (int i = 0; i < primitives.rows(); ++i)
			{
				const Eigen::VectorXi vertices = primitives.row(i);
				if (std::all_of(vertices.begin(), vertices.end(), [&](const int v) { return is_on_surface[v]; }))
					rows.push_back(i);
			}
			return primitives(rows, Eigen::all);
		};

		Eigen::SparseMatrix<double> displacement_map;
		if (!displacement_map_entries.empty())
		{
			displacement_map.resize(node_positions.rows(), n_bases);
			displacement_map.setFromTriplets(displacement_map_entries.begin(), displacement_map_entries.end());
		}

		ipc::CollisionMesh collision_mesh(
			is_on_surface, std::vector<bool>(is_on_surface.size(), false), node_positions,
			on_surface(boundary_edges), on_surface(boundary_triangles), displacement_map);

		collision_mesh.can_collide = [ids, full_id = Eigen::VectorXi(collision_mesh.to_full_vertex_id())](size_t vi, size_t vj) {
			return !have_common_id((*ids)[full_id[vi]], (*ids)[full_id[vj]]);
		};

		collision_mesh.init_area_jacobians();
		return collision_mesh;
	}
} // namespace polyfem::solver
