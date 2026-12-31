#include "MshWriter.hpp"

#include <polyfem/utils/Logger.hpp>

#include <mshio/mshio.h>

#include <algorithm>
#include <fstream>
#include <map>
#include <sstream>

namespace polyfem::io
{
	namespace
	{
		/// Gmsh type of a linear element
		int gmsh_element_type(const bool is_volume, const int n_vertices)
		{
			if (!is_volume && n_vertices == 3)
				return 2; // triangle
			if (!is_volume && n_vertices == 4)
				return 3; // quad
			if (is_volume && n_vertices == 4)
				return 4; // tet
			if (is_volume && n_vertices == 8)
				return 5; // hex
			if (is_volume && n_vertices == 6)
				return 6; // prism
			if (is_volume && n_vertices == 5)
				return 7; // pyramid
			log_and_throw_error("Cannot write a {} element with {} vertices to a Gmsh file.", is_volume ? "3D" : "2D", n_vertices);
		}

		/// The section with the surfaces and volumes of a binary file. The library writes 8 bytes for every
		/// physical group, but the format has 4 bytes.
		std::string binary_entities(const mshio::Entities &entities)
		{
			std::string section = "$Entities\n";
			const auto append = [&](const auto &value) { section.append(reinterpret_cast<const char *>(&value), sizeof(value)); };
			const auto append_all = [&](const auto &list) {
				for (const auto &entity : list)
				{
					append(entity.tag);
					for (const double bound : {entity.min_x, entity.min_y, entity.min_z, entity.max_x, entity.max_y, entity.max_z})
						append(bound);
					append(entity.physical_group_tags.size());
					for (const int tag : entity.physical_group_tags)
						append(tag);
					append(size_t(0)); // boundaries
				}
			};
			append(size_t(0)); // points
			append(size_t(0)); // curves
			append(entities.surfaces.size());
			append(entities.volumes.size());
			append_all(entities.surfaces);
			append_all(entities.volumes);
			return section + "\n$EndEntities\n";
		}
	} // namespace

	void MshWriter::write(
		const std::string &path,
		const mesh::Mesh &mesh,
		const bool binary)
	{
		Eigen::MatrixXd points(mesh.n_vertices(), mesh.dimension());
		for (int i = 0; i < mesh.n_vertices(); ++i)
			points.row(i) = mesh.point(i);

		std::vector<std::vector<int>> cells(mesh.n_elements());
		for (int i = 0; i < mesh.n_elements(); ++i)
		{
			cells[i].resize(mesh.n_cell_vertices(i));
			for (int j = 0; j < cells[i].size(); ++j)
				cells[i][j] = mesh.cell_vertex(i, j);
		}

		return write(path, points, cells, mesh.get_body_ids(), mesh.is_volume(), binary);
	}

	void MshWriter::write(
		const std::string &path,
		const Eigen::MatrixXd &points,
		const Eigen::MatrixXi &cells,
		const std::vector<int> &body_ids,
		const bool is_volume,
		const bool binary)
	{
		std::vector<std::vector<int>> cells_vector(cells.rows(), std::vector<int>(cells.cols()));
		for (int i = 0; i < cells.rows(); ++i)
			for (int j = 0; j < cells.cols(); ++j)
				cells_vector[i][j] = cells(i, j);

		return write(path, points, cells_vector, body_ids, is_volume, binary);
	}

	void MshWriter::write(
		const std::string &path,
		const Eigen::MatrixXd &points,
		const std::vector<std::vector<int>> &cells,
		const std::vector<int> &body_ids,
		const bool is_volume,
		const bool binary)
	{
		assert(body_ids.size() == 0 || body_ids.size() == cells.size());

		mshio::MshSpec out;

		auto &format = out.mesh_format;
		format.version = "4.1";            // Only version "2.2" and "4.1" are supported.
		format.file_type = binary ? 1 : 0; // 0: ASCII, 1: binary.
		format.data_size = sizeof(size_t); // Size of data, defined as sizeof(size_t) = 8.

		// One entity per body, whose physical group is the body id. Without a physical group the id is 0.
		const bool has_ids = std::any_of(body_ids.begin(), body_ids.end(), [](const int id) { return id != 0; });
		std::map<int, int> entity_tags;
		if (has_ids)
		{
			for (const int id : body_ids)
				entity_tags.emplace(id, 0);
			const Eigen::RowVectorXd min = points.colwise().minCoeff(), max = points.colwise().maxCoeff();
			const auto add_entity = [&](auto &entities, const int tag, const int id) {
				entities.emplace_back();
				auto &entity = entities.back();
				entity.tag = tag;
				entity.min_x = min(0);
				entity.min_y = min(1);
				entity.min_z = is_volume ? min(2) : 0;
				entity.max_x = max(0);
				entity.max_y = max(1);
				entity.max_z = is_volume ? max(2) : 0;
				if (id != 0)
					entity.physical_group_tags.push_back(id);
			};
			int n_entities = 0;
			for (auto &[id, tag] : entity_tags)
			{
				tag = ++n_entities;
				if (points.cols() == 3)
					add_entity(out.entities.volumes, tag, id);
				else
					add_entity(out.entities.surfaces, tag, id);
			}
		}

		auto &nodes = out.nodes;
		nodes.num_entity_blocks = 1;     // Number of node blocks.
		nodes.num_nodes = points.rows(); // Total number of nodes.
		nodes.min_node_tag = 1;
		nodes.max_node_tag = points.rows();
		nodes.entity_blocks.resize(1); // A std::vector of node blocks.
		{
			auto &block = nodes.entity_blocks[0];
			block.entity_dim = points.cols();         // The dimension of the entity.
			block.entity_tag = 1;                     // The entity these nodes belongs to.
			block.parametric = 0;                     // 0: non-parametric, 1: parametric.
			block.num_nodes_in_block = points.rows(); // The number of nodes in block.

			for (int i = 0; i < points.rows(); ++i)
			{
				block.tags.push_back(i + 1); // A std::vector of unique, positive node tags.
				const auto p = points.row(i);
				block.data.push_back(p(0));
				block.data.push_back(p(1)); // A std::vector of coordinates (x,y,z,<u>,<points>,<w>,...)
				block.data.push_back(is_volume ? p(2) : 0);
			}
		}

		auto &elements = out.elements;
		elements.num_entity_blocks = cells.size(); // Number of element blocks.
		elements.num_elements = cells.size();      // Total number of elmeents.
		elements.min_element_tag = 1;
		elements.max_element_tag = cells.size();
		elements.entity_blocks.resize(cells.size()); // A std::vector of element blocks.

		for (int i = 0; i < cells.size(); ++i)
		{
			auto &block = elements.entity_blocks[i];
			block.entity_dim = points.cols();                             // The dimension of the elements.
			block.entity_tag = has_ids ? entity_tags.at(body_ids[i]) : 1; // The entity these elements belongs to.
			const int n_local_v = cells[i].size();

			block.element_type = gmsh_element_type(is_volume, n_local_v);
			block.num_elements_in_block = 1; // The number of elements in this block.
			block.data.push_back(i + 1);
			for (int j = 0; j < n_local_v; ++j)
				block.data.push_back(cells[i][j] + 1); // See more detail below.
		}

		if (!binary || !has_ids)
		{
			mshio::save_msh(path, out);
			return;
		}

		// The entities are between the format and the nodes.
		const std::string entities = binary_entities(out.entities);
		out.entities = mshio::Entities();
		std::ostringstream content;
		mshio::save_msh(content, out);
		mshio::MshSpec format_only;
		format_only.mesh_format = out.mesh_format;
		std::ostringstream header;
		mshio::save_msh(header, format_only);

		std::ofstream file(path, std::ios::binary);
		file << header.str() << entities << content.str().substr(header.str().size());
		if (!file.good())
			log_and_throw_error("Unable to write the mesh {}", path);
	}
} // namespace polyfem::io
