#include <polyfem/optimization/NodeSelectionUtils.hpp>

#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>
#include <polyfem/mesh/Mesh.hpp>
#include <polyfem/utils/Logger.hpp>

#include <cassert>
#include <algorithm>
#include <iterator>
#include <set>
#include <vector>

namespace polyfem
{
	namespace
	{
		template <typename T>
		Eigen::VectorXi eigen_vec_from_iterable(const T &iterable)
		{
			Eigen::VectorXi out;
			out.resize(iterable.size());

			int counter = 0;
			for (int v : iterable)
			{
				out[counter] = v;
				++counter;
			}
			return out;
		}

		/// True if id is in selection. Empty selection implies all.
		bool is_selected(const std::vector<int> &selection, int id)
		{
			if (selection.empty())
			{
				return true;
			}
			return (std::find(selection.begin(), selection.end(), id) != selection.end());
		}

		/// Number of vertices of an edge (2D) or a face (3D)
		int n_boundary_element_vertices(const mesh::Mesh &mesh, const int primitive_id)
		{
			return mesh.is_volume() ? mesh.n_face_vertices(primitive_id) : 2;
		}
	} // namespace

	Eigen::VectorXi select_interior_nodes(
		const varform::DifferentiableVarForm &varform,
		const std::vector<int> &volume_selection)
	{
		const auto *mesh = &varform.get_mesh();

		std::set<int> node_ids{};
		for (int e = 0; e < mesh->n_elements(); ++e)
		{
			int body_id = mesh->get_body_id(e);
			if (!is_selected(volume_selection, body_id))
			{
				continue;
			}

			for (const int vid : mesh->element_vertices(e))
			{
				if (!mesh->is_boundary_vertex(vid))
				{
					node_ids.insert(vid);
				}
			}
		}

		Eigen::VectorXi nodes = eigen_vec_from_iterable(node_ids);
		std::sort(nodes.begin(), nodes.end());
		return nodes;
	}

	Eigen::VectorXi select_boundary_nodes(
		const varform::DifferentiableVarForm &varform,
		const std::vector<int> &surface_selection)
	{
		const auto *mesh = &varform.get_mesh();

		std::set<int> node_ids{};
		for (const auto &lb : varform.boundary_state().total_local_boundary)
		{
			for (int i = 0; i < lb.size(); ++i)
			{
				int primitive_global_id = lb.global_primitive_id(i);
				int boundary_id = mesh->get_boundary_id(primitive_global_id);

				if (!is_selected(surface_selection, boundary_id))
				{
					continue;
				}

				for (int n = 0; n < n_boundary_element_vertices(*mesh, primitive_global_id); ++n)
				{
					node_ids.insert(mesh->boundary_element_vertex(primitive_global_id, n));
				}
			}
		}

		Eigen::VectorXi nodes = eigen_vec_from_iterable(node_ids);
		std::sort(nodes.begin(), nodes.end());
		return nodes;
	}

	Eigen::VectorXi select_boundary_nodes_excluding_surfaces(
		const varform::DifferentiableVarForm &varform,
		const std::vector<int> &exclude_surface_selections)
	{
		const auto *mesh = &varform.get_mesh();

		std::set<int> excluded_node_ids{};
		std::set<int> all_node_ids{};
		for (const auto &lb : varform.boundary_state().total_local_boundary)
		{
			for (int i = 0; i < lb.size(); ++i)
			{
				int primitive_global_id = lb.global_primitive_id(i);
				int boundary_id = mesh->get_boundary_id(primitive_global_id);

				if (std::count(exclude_surface_selections.begin(), exclude_surface_selections.end(), boundary_id) != 0)
				{
					for (int n = 0; n < n_boundary_element_vertices(*mesh, primitive_global_id); ++n)
					{
						excluded_node_ids.insert(mesh->boundary_element_vertex(primitive_global_id, n));
					}
				}

				for (int n = 0; n < n_boundary_element_vertices(*mesh, primitive_global_id); ++n)
				{
					all_node_ids.insert(mesh->boundary_element_vertex(primitive_global_id, n));
				}
			}
		}

		std::vector<int> node_ids;
		std::set_difference(all_node_ids.begin(), all_node_ids.end(),
							excluded_node_ids.begin(), excluded_node_ids.end(),
							std::back_inserter(node_ids));

		std::sort(node_ids.begin(), node_ids.end());
		return eigen_vec_from_iterable(node_ids);
	}

} // namespace polyfem
