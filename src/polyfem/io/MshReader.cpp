#include "MshReader.hpp"

#include <polyfem/utils/Logger.hpp>

#include <mshio/mshio.h>

#include <string>
#include <unordered_map>
#include <vector>

#include <filesystem> // filesystem

namespace polyfem::io
{
	namespace
	{
		int num_corner_nodes(const int type)
		{
			if (type == 1 || type == 8 || type == 26 || type == 27 || type == 28) // line
				return 2;
			if (type == 2 || type == 9 || type == 21 || type == 23 || type == 25) // triangle
				return 3;
			if (type == 3 || type == 10) // quad
				return 4;
			return -1;
		}
	} // namespace

	template <typename Entity>
	void map_entity_tag_to_physical_tag(const std::vector<Entity> &entities, std::unordered_map<int, int> &entity_tag_to_physical_tag)
	{
		for (int i = 0; i < entities.size(); i++)
		{
			entity_tag_to_physical_tag[entities[i].tag] =
				entities[i].physical_group_tags.size() > 0
					? entities[i].physical_group_tags.front()
					: 0;
		}
	}

	bool MshReader::load(const std::string &path, Eigen::MatrixXd &vertices, Eigen::MatrixXi &cells, std::vector<std::vector<int>> &elements, std::vector<std::vector<double>> &weights, std::vector<int> &body_ids)
	{
		std::vector<std::vector<int>> boundary_elements;
		std::vector<int> boundary_ids;

		return load(path, vertices, cells, elements, weights, body_ids, boundary_elements, boundary_ids);
	}

	bool MshReader::load(const std::string &path, Eigen::MatrixXd &vertices, Eigen::MatrixXi &cells, std::vector<std::vector<int>> &elements, std::vector<std::vector<double>> &weights, std::vector<int> &body_ids, std::vector<std::vector<int>> &boundary_elements, std::vector<int> &boundary_ids, int *cell_dimension)
	{
		if (!std::filesystem::exists(path))
		{
			logger().error("Msh file does not exist: {}", path);
			return false;
		}

		mshio::MshSpec spec;
		try
		{
			spec = mshio::load_msh(path);
		}
		catch (const std::exception &err)
		{
			logger().error("{}", err.what());
			return false;
		}
		catch (...)
		{
			logger().error("Unknown error while reading MSH file: {}", path);
			return false;
		}

		const auto &nodes = spec.nodes;
		const auto &els = spec.elements;
		const int n_vertices = nodes.num_nodes;
		const int max_tag = nodes.max_node_tag;
		int dim = -1;

		for (const auto &e : els.entity_blocks)
		{
			dim = std::max(dim, e.entity_dim);
		}
		if (dim != 2 && dim != 3)
			log_and_throw_error("{} contains neither surface nor volume elements.", path);
		if (cell_dimension != nullptr)
			*cell_dimension = dim;

		// Surface elements are a 2D mesh or a surface in 3D, which needs z.
		bool is_3d = dim == 3;
		for (const auto &n : nodes.entity_blocks)
			for (int i = 2; i < n.num_nodes_in_block * 3; i += 3)
				is_3d = is_3d || n.data[i] != 0;

		vertices.resize(n_vertices, is_3d ? 3 : 2);
		std::vector<int> tag_to_index = std::vector<int>(max_tag + 1, -1);
		if (n_vertices != max_tag)
			logger().warn("MSH file contains more node tags than nodes, condensing nodes which will break input node ordering.");

		int index = 0;
		for (const auto &n : nodes.entity_blocks)
		{
			for (int i = 0; i < n.num_nodes_in_block * 3; i += 3)
			{
				const int node_id = n_vertices != max_tag ? (index++) : (n.tags[i / 3] - 1);

				for (int d = 0; d < vertices.cols(); ++d)
					vertices(node_id, d) = n.data[i + d];

				assert(n.tags[i / 3] < tag_to_index.size());
				tag_to_index[n.tags[i / 3]] = node_id;
			}
		}

		int cells_cols = -1;
		int num_els = 0;
		for (const auto &e : els.entity_blocks)
		{
			if (e.entity_dim != dim)
				continue;
			const int type = e.element_type;
			// https://shipengcheng1230.github.io/GmshTools.jl/stable/element_types/
			if (type == 2 || type == 9 || type == 21 || type == 23 || type == 25) // tri
			{
				cells_cols = std::max(cells_cols, 3);
				num_els += e.num_elements_in_block;
			}
			else if (type == 3 || type == 10) // quad
			{
				cells_cols = std::max(cells_cols, 4);
				num_els += e.num_elements_in_block;
			}
			else if (type == 4 || type == 11 || type == 29 || type == 30 || type == 31) // tet
			{
				cells_cols = std::max(cells_cols, 4);
				num_els += e.num_elements_in_block;
			}
			else if (type == 5 || type == 12) // hex
			{
				cells_cols = std::max(cells_cols, 8);
				num_els += e.num_elements_in_block;
			}
			else if (type == 6) // prism
			{
				cells_cols = std::max(cells_cols, 6);
				num_els += e.num_elements_in_block;
			}
			else if (type == 7) // pyramid
			{
				cells_cols = std::max(cells_cols, 5);
				num_els += e.num_elements_in_block;
			}
			else
			{
				log_and_throw_error("{} contains elements of the unsupported Gmsh type {} ({} nodes).",
									path, type, mshio::nodes_per_element(type));
			}
		}

		const auto node_index = [&](const size_t tag) {
			if (tag >= tag_to_index.size() || tag_to_index[tag] < 0)
				log_and_throw_error("{} contains an element with node {}, which is not in the list of nodes.", path, tag);
			return tag_to_index[tag];
		};

		std::unordered_map<int, int> entity_tag_to_physical_tag;
		std::unordered_map<int, int> boundary_entity_tag_to_physical_tag;
		if (dim == 2)
		{
			map_entity_tag_to_physical_tag(spec.entities.surfaces, entity_tag_to_physical_tag);
			map_entity_tag_to_physical_tag(spec.entities.curves, boundary_entity_tag_to_physical_tag);
		}
		else
		{
			map_entity_tag_to_physical_tag(spec.entities.volumes, entity_tag_to_physical_tag);
			map_entity_tag_to_physical_tag(spec.entities.surfaces, boundary_entity_tag_to_physical_tag);
		}

		boundary_elements.clear();
		boundary_ids.clear();
		for (const auto &e : els.entity_blocks)
		{
			if (e.entity_dim != dim - 1)
				continue;

			const auto physical_tag = boundary_entity_tag_to_physical_tag.find(e.entity_tag);
			if (physical_tag == boundary_entity_tag_to_physical_tag.end() || physical_tag->second == 0)
				continue;

			const int n_corners = num_corner_nodes(e.element_type);
			if (n_corners < 0)
			{
				logger().warn("Ignoring unsupported tagged codimension-one Gmsh element type {}.", e.element_type);
				continue;
			}

			const size_t n_nodes = mshio::nodes_per_element(e.element_type);
			for (int i = 0; i < e.data.size(); i += n_nodes + 1)
			{
				std::vector<int> corners(n_corners);
				for (int j = 0; j < n_corners; ++j)
					corners[j] = node_index(e.data[i + j + 1]);
				boundary_elements.emplace_back(std::move(corners));
				boundary_ids.push_back(physical_tag->second);
			}
		}

		cells.resize(num_els, cells_cols);
		cells.setConstant(-1);
		body_ids.resize(num_els);
		elements.resize(num_els);
		weights.resize(num_els);
		int cell_index = 0;
		for (const auto &e : els.entity_blocks)
		{
			if (e.entity_dim != dim)
				continue;
			const int type = e.element_type;
			if (type == 2 || type == 9 || type == 21 || type == 23 || type == 25 || type == 3 || type == 10 || type == 4 || type == 11 || type == 29 || type == 30 || type == 31 || type == 5 || type == 12 || type == 6 || type == 7)
			{
				const size_t n_nodes = mshio::nodes_per_element(type);
				int local_cells_cols = -1;

				if (type == 2 || type == 9 || type == 21 || type == 23 || type == 25) // tri
					local_cells_cols = 3;
				else if (type == 3 || type == 10) // quad
					local_cells_cols = 4;
				else if (type == 4 || type == 11 || type == 29 || type == 30 || type == 31) // tet
					local_cells_cols = 4;
				else if (type == 5 || type == 12) // hex
					local_cells_cols = 8;
				else if (type == 6) // prism
					local_cells_cols = 6;
				else if (type == 7) // pyramid
					local_cells_cols = 5;

				for (int i = 0; i < e.data.size(); i += (n_nodes + 1))
				{
					int index = 0;
					for (int j = i + 1; j <= i + local_cells_cols; ++j)
						cells(cell_index, index++) = node_index(e.data[j]);

					for (int j = i + 1; j < i + 1 + n_nodes; ++j)
						elements[cell_index].push_back(node_index(e.data[j]));

					const auto &it = entity_tag_to_physical_tag.find(e.entity_tag);
					body_ids[cell_index] =
						it != entity_tag_to_physical_tag.end() ? it->second : 0;

					++cell_index;
				}
			}
		}

		return true;
	}
} // namespace polyfem::io
