#include "GenericProblem.hpp"

#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/StringUtils.hpp>

#include <algorithm>

namespace polyfem
{
	using namespace utils;

	namespace assembler
	{
		namespace
		{
			bool matches_fe_space(const int entry_fe_space_id, const int fe_space_id)
			{
				return entry_fe_space_id < 0 || fe_space_id < 0 || entry_fe_space_id == fe_space_id;
			}

			int fe_space_id(const json &entry)
			{
				return entry.value("fe_space", -1);
			}

			bool is_body_value_entry(const json &entry)
			{
				if (!entry.is_object() || !entry.contains("id") || !entry.contains("value"))
					return false;

				const json &id = entry["id"];
				if (id.is_array())
				{
					for (const json &value : id)
						if (value.is_number_integer() && value.get<int>() != -1)
							return true;
					return false;
				}

				return id.is_number_integer() && id.get<int>() != -1;
			}

			bool has_body_value_entries(const json &value)
			{
				return is_body_value_entry(value) || (value.is_array() && std::any_of(value.begin(), value.end(), is_body_value_entry));
			}

			/// Entry of the body, or the entry for all bodies (id -1).
			template <typename Entry>
			const Entry *find_for_body(const std::vector<Entry> &entries, const int body_id, const int fe_space_id)
			{
				const Entry *general = nullptr;
				for (const Entry &entry : entries)
				{
					if (!matches_fe_space(entry.fe_space_id, fe_space_id))
						continue;
					if (entry.body_id == body_id)
						return &entry;
					if (entry.body_id < 0 && general == nullptr)
						general = &entry;
				}
				return general;
			}

			template <typename Map>
			const typename Map::mapped_type *find_for_fe_space(const Map &values, const int fe_space_id)
			{
				if (const auto it = values.find(fe_space_id); it != values.end())
					return &it->second;
				if (const auto it = values.find(-1); it != values.end())
					return &it->second;
				if (fe_space_id < 0 && values.size() == 1)
					return &values.begin()->second;
				return nullptr;
			}

			/// Point load of a selection id in an FE space, null if there is none.
			template <typename Value>
			const Value *find_nodal_neumann(const std::map<int, std::map<int, Value>> &values, const int tag, const int fe_space_id)
			{
				const auto it = values.find(tag);
				return it == values.end() ? nullptr : find_for_fe_space(it->second, fe_space_id);
			}

			/// Scalar problems also accept a value as a list with one entry.
			/// Longer lists can belong to another finite element space of a mixed problem.
			const json &scalar_value(const json &value)
			{
				return value.is_array() && value.size() == 1 ? value.front() : value;
			}

			std::vector<json> flatten_ids(const json &p_j_boundary_tmp)
			{
				const std::vector<json> j_boundary_tmp = utils::json_as_array(p_j_boundary_tmp);

				std::vector<json> j_boundary;

				for (size_t i = 0; i < j_boundary_tmp.size(); ++i)
				{
					const auto &tmp = j_boundary_tmp[i];

					if (tmp.is_string())
					{
						j_boundary.push_back(tmp);
						continue;
					}
					if (!tmp.contains("id"))
						continue;

					if (tmp["id"].is_array())
					{
						for (size_t j = 0; j < tmp["id"].size(); ++j)
						{
							json newj = tmp;
							newj["id"] = tmp["id"][j].get<int>();
							j_boundary.push_back(newj);
						}
					}
					else
						j_boundary.push_back(tmp);
				}

				return j_boundary;
			}

			/// Values for selected bodies, entries without an id apply to all other bodies.
			std::vector<json> body_value_entries(const json &value)
			{
				std::vector<json> entries = utils::json_as_array(value);
				for (json &entry : entries)
				{
					if (!entry.is_object() || !entry.contains("value"))
						log_and_throw_error("Invalid entry {} in a list of right-hand sides, 'id' and 'value' are needed.", entry.dump());
					if (!entry.contains("id"))
						entry["id"] = -1;
				}
				return flatten_ids(entries);
			}

			/// Boundary id of a condition, -1 for "all".
			int boundary_id(const json &condition)
			{
				return condition["id"] == "all" ? -1 : condition["id"].get<int>();
			}

			void read_interpolations(json interpolation, TensorBCValue &condition)
			{
				for (const json &entry : utils::json_as_array(interpolation))
					condition.interpolation.push_back(Interpolation::build(entry));
				if (condition.interpolation.size() > 1 && condition.interpolation.size() < condition.size)
					log_and_throw_error("A boundary condition with {} components has {} interpolations; use one for all or one for each component.", condition.size, condition.interpolation.size());
			}

			void warn_missing_gradient(const bool has_exact, const bool has_exact_grad)
			{
				if (has_exact && !has_exact_grad)
					logger().warn("The reference solution has no gradient, the errors of the gradient (H1) compare with 0.");
			}

			/// Only the first of the Dirichlet conditions on a boundary and FE space is used.
			/// Fails if the second one fixes components that the first one leaves free.
			void check_repeated_dirichlet(const std::vector<int> &ids, const std::vector<TensorBCValue> &values)
			{
				for (size_t i = 0; i < ids.size(); ++i)
				{
					for (size_t j = 0; j < i; ++j)
					{
						const bool same_boundary = ids[j] < 0 || ids[i] == ids[j];
						if (!same_boundary || !matches_fe_space(values[i].fe_space_id, values[j].fe_space_id))
							continue;
						const std::string name = ids[i] < 0 ? "all" : std::to_string(ids[i]);
						if ((values[i].dirichlet_dimension.array() && !values[j].dirichlet_dimension.array()).any())
							log_and_throw_error("Two Dirichlet conditions on the boundary {} fix different components; use one condition with all components.", name);
						logger().warn("Two Dirichlet conditions on the boundary {}, only the first one is used.", name);
					}
				}
			}

			/// Reads the files with nodal values in a list of conditions and removes them from the list.
			void read_nodal_files(std::vector<json> &conditions, const io::ResourceIO &resources, std::vector<NodalValues> &nodal_values)
			{
				std::vector<json> others;
				for (const json &condition : conditions)
				{
					if (condition.is_string())
						nodal_values.emplace_back(resources.read_matrix(condition.get<std::string>()));
					else
						others.push_back(condition);
				}
				conditions = others;
			}
		} // namespace

		NodalValues::NodalValues(const Eigen::MatrixXd &table)
			: table_(table)
		{
			update_lookup();
		}

		int NodalValues::row(const int node) const
		{
			const auto it = rows_.find(node);
			return it == rows_.end() ? -1 : it->second;
		}

		double NodalValues::operator()(const int row, const int component) const
		{
			if (component >= n_components())
				log_and_throw_error("A file with nodal values has {} components, but the problem needs at least {}.", n_components(), component + 1);
			return table_(row, component + 1);
		}

		void NodalValues::update_nodes(const Eigen::VectorXi &in_node_to_node)
		{
			for (int i = 0; i < table_.rows(); ++i)
			{
				const int node = table_(i, 0);
				if (node < 0 || node >= in_node_to_node.size())
					log_and_throw_error("The node {} in a file with nodal values is not in the mesh with {} nodes.", node, in_node_to_node.size());
				table_(i, 0) = in_node_to_node[node];
			}
			update_lookup();
		}

		void NodalValues::update_values(const int node, const Eigen::RowVectorXd &values)
		{
			if (const int i = row(node); i >= 0)
				table_.row(i).tail(n_components()) = values.head(n_components());
		}

		void NodalValues::update_lookup()
		{
			rows_.clear();
			has_free_components_ = false;
			for (int i = 0; i < table_.rows(); ++i)
				if (rows_.emplace(int(table_(i, 0)), i).second && table_.row(i).tail(n_components()).hasNaN())
					has_free_components_ = true;
		}

		double TensorBCValue::eval(const RowVectorNd &pts, const int dim, const double t, const int el_id) const
		{
			double x = pts(0);
			double y = pts(1);
			double z = pts.size() == 2 ? 0 : pts(2);

			double val = value[dim](x, y, z, t, el_id);

			if (interpolation.empty())
			{
			}
			else if (interpolation.size() == 1)
				val *= interpolation[0]->eval(t);
			else
			{
				assert(dim < interpolation.size());
				val *= interpolation[dim]->eval(t);
			}

			return val;
		}

		double ScalarBCValue::eval(const RowVectorNd &pts, const double t) const
		{
			assert(pts.size() == 2 || pts.size() == 3);
			double x = pts(0), y = pts(1), z = pts.size() == 3 ? pts(2) : 0.0;
			return value(x, y, z, t) * interpolation->eval(t);
		}

		GenericTensorProblem::GenericTensorProblem(const std::string &name)
			: Problem(name), is_all_(false)
		{
		}

		void GenericTensorProblem::set_units(const assembler::Assembler &assembler, const Units &units)
		{
			// The rhs is multiplied by the density.
			for (TensorInitialValue &entry : body_rhs_)
				for (ExpressionValue &value : entry.value)
					value.set_unit_type(units.acceleration());

			if (assembler.is_fluid())
			{
				for (int i = 0; i < 3; ++i)
				{
					for (auto &[fe_space_id, rhs] : rhs_)
						rhs[i].set_unit_type(units.acceleration());
					exact_[i].set_unit_type(units.velocity());
				}
				for (int i = 0; i < 3; ++i)
					exact_grad_[i].set_unit_type("");

				for (auto &v : displacements_)
					v.set_unit_type(units.velocity());

				for (auto &v : forces_)
					v.set_unit_type(units.stress());

				for (auto &v : normal_aligned_forces_)
					v.set_unit_type(units.pressure());

				for (auto &v : pressures_)
					v.set_unit_type(units.pressure());

				for (auto &v : cavity_pressures_)
					v.second.set_unit_type(units.pressure());

				for (auto &v : initial_position_)
					for (int i = 0; i < 3; ++i)
						v.value[i].set_unit_type(units.velocity());

				for (auto &v : initial_velocity_)
					for (int i = 0; i < 3; ++i)
						v.value[i].set_unit_type(units.velocity());

				for (auto &v : initial_acceleration_)
					for (int i = 0; i < 3; ++i)
						v.value[i].set_unit_type(units.acceleration());

				for (auto &v : nodal_dirichlet_)
					v.second.set_unit_type(units.velocity());

				for (auto &[id, values] : nodal_neumann_)
					for (auto &v : values)
						v.second.set_unit_type(units.force());
			}
			else
			{
				for (int i = 0; i < 3; ++i)
				{
					for (auto &[fe_space_id, rhs] : rhs_)
						rhs[i].set_unit_type(units.acceleration());
					exact_[i].set_unit_type(units.length());
				}
				for (int i = 0; i < 3; ++i)
					exact_grad_[i].set_unit_type("");

				for (auto &v : displacements_)
					v.set_unit_type(units.length());

				for (auto &v : forces_)
					v.set_unit_type(units.stress());

				for (auto &v : normal_aligned_forces_)
					v.set_unit_type(units.pressure());

				for (auto &v : pressures_)
					v.set_unit_type(units.pressure());

				for (auto &v : cavity_pressures_)
					v.second.set_unit_type(units.pressure());

				for (auto &v : initial_position_)
					for (int i = 0; i < 3; ++i)
						v.value[i].set_unit_type(units.length());

				for (auto &v : initial_velocity_)
					for (int i = 0; i < 3; ++i)
						v.value[i].set_unit_type(units.velocity());

				for (auto &v : initial_acceleration_)
					for (int i = 0; i < 3; ++i)
						v.value[i].set_unit_type(units.acceleration());

				for (auto &v : nodal_dirichlet_)
					v.second.set_unit_type(units.length());

				for (auto &[id, values] : nodal_neumann_)
					for (auto &v : values)
						v.second.set_unit_type(units.force());
			}
		}

		void GenericTensorProblem::rhs(const assembler::Assembler &assembler, const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			const auto *rhs = find_for_fe_space(rhs_, fe_space_id);
			const auto *rhs_size = find_for_fe_space(rhs_size_, fe_space_id);
			const int size = rhs_size == nullptr ? pts.cols() : *rhs_size;
			val.resize(pts.rows(), size);

			if (rhs == nullptr || is_rhs_zero(fe_space_id))
			{
				val.setZero();
				return;
			}

			const bool planar = pts.cols() == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				for (int j = 0; j < size; ++j)
				{
					double x = pts(i, 0), y = pts(i, 1), z = planar ? 0 : pts(i, 2);
					val(i, j) = (*rhs)[j](x, y, z, t);
				}
			}
		}

		void GenericTensorProblem::rhs(const assembler::Assembler &assembler, const mesh::Mesh &mesh, const int element_id, const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			if (body_rhs_.empty())
			{
				rhs(assembler, pts, t, val, fe_space_id);
				return;
			}

			int value_size = pts.cols();
			for (const TensorInitialValue &entry : body_rhs_)
			{
				if (matches_fe_space(entry.fe_space_id, fe_space_id))
				{
					value_size = entry.size;
					break;
				}
			}

			val.resize(pts.rows(), value_size);
			val.setZero();

			const TensorInitialValue *body_rhs = find_for_body(body_rhs_, mesh.get_body_id(element_id), fe_space_id);
			if (body_rhs == nullptr)
				return;

			const bool planar = pts.cols() == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				for (int j = 0; j < val.cols(); ++j)
				{
					const double x = pts(i, 0), y = pts(i, 1), z = planar ? 0 : pts(i, 2);
					val(i, j) = body_rhs->value[j](x, y, z, t);
				}
			}
		}

		bool GenericTensorProblem::is_rhs_time_dependent(const int fe_space_id) const
		{
			if (body_rhs_.empty())
			{
				const auto *rhs = find_for_fe_space(rhs_, fe_space_id);
				const auto *size = find_for_fe_space(rhs_size_, fe_space_id);
				if (rhs && size)
					for (int i = 0; i < *size; ++i)
						if ((*rhs)[i].is_time_dependent())
							return true;
			}
			for (const auto &entry : body_rhs_)
				if (matches_fe_space(entry.fe_space_id, fe_space_id))
					for (int i = 0; i < entry.size; ++i)
						if (entry.value[i].is_time_dependent())
							return true;
			return false;
		}

		bool GenericTensorProblem::is_rhs_zero(const int fe_space_id) const
		{
			const auto *rhs = find_for_fe_space(rhs_, fe_space_id);
			const auto *rhs_size = find_for_fe_space(rhs_size_, fe_space_id);
			if (rhs != nullptr && rhs_size != nullptr)
			{
				for (int i = 0; i < *rhs_size; ++i)
					if (!(*rhs)[i].is_zero())
						return false;
			}

			for (const TensorInitialValue &entry : body_rhs_)
			{
				if (!matches_fe_space(entry.fe_space_id, fe_space_id))
					continue;
				for (int i = 0; i < entry.size; ++i)
					if (!entry.value[i].is_zero())
						return false;
			}

			return true;
		}

		bool GenericTensorProblem::has_boundary(const BoundaryKind kind, const int tag, const int fe_space_id)
		{
			if (kind != BoundaryKind::Dirichlet && kind != BoundaryKind::Neumann)
				return Problem::has_boundary(kind, tag, fe_space_id);

			if (tag < 0)
				return false;

			if (kind == BoundaryKind::Dirichlet)
			{
				for (size_t i = 0; i < boundary_ids_.size(); ++i)
					if ((boundary_ids_[i] < 0 || boundary_ids_[i] == tag) && matches_fe_space(displacements_[i].fe_space_id, fe_space_id))
						return true;
				return false;
			}

			for (size_t i = 0; i < neumann_boundary_ids_.size(); ++i)
				if ((neumann_boundary_ids_[i] < 0 || neumann_boundary_ids_[i] == tag) && matches_fe_space(forces_[i].fe_space_id, fe_space_id))
					return true;
			for (size_t i = 0; i < normal_aligned_neumann_boundary_ids_.size(); ++i)
				if (normal_aligned_neumann_boundary_ids_[i] == tag && matches_fe_space(normal_aligned_forces_[i].fe_space_id, fe_space_id))
					return true;
			return false;
		}

		bool GenericTensorProblem::is_dimension_dirichet(const int tag, const int dim, const int fe_space_id) const
		{
			if (all_dimensions_dirichlet(fe_space_id))
				return true;

			for (size_t b = 0; b < boundary_ids_.size(); ++b)
			{
				if ((boundary_ids_[b] < 0 || tag == boundary_ids_[b]) && matches_fe_space(displacements_[b].fe_space_id, fe_space_id))
				{
					auto &tmp = displacements_[b].dirichlet_dimension;
					return tmp[dim];
				}
			}

			assert(false);
			return true;
		}

		bool GenericTensorProblem::all_dimensions_dirichlet(const int fe_space_id) const
		{
			for (const TensorBCValue &displacement : displacements_)
			{
				if (!matches_fe_space(displacement.fe_space_id, fe_space_id))
					continue;

				for (int d = 0; d < displacement.dirichlet_dimension.size(); ++d)
				{
					if (!displacement.dirichlet_dimension(d))
						return false;
				}
			}

			for (const auto &n_dirichlet : nodal_dirichlet_mat_)
				if (n_dirichlet.has_free_components())
					return false;

			return true;
		}

		void GenericTensorProblem::dirichlet_bc(const mesh::Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &uv, const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			int value_size = mesh.dimension();
			for (const TensorBCValue &displacement : displacements_)
			{
				if (displacement.size > 0 && matches_fe_space(displacement.fe_space_id, fe_space_id))
				{
					value_size = displacement.size;
					break;
				}
			}
			val = Eigen::MatrixXd::Zero(pts.rows(), value_size);

			for (long i = 0; i < pts.rows(); ++i)
			{
				const int id = mesh.get_boundary_id(global_ids(i));
				for (size_t b = 0; b < boundary_ids_.size(); ++b)
				{
					if ((boundary_ids_[b] < 0 || id == boundary_ids_[b]) && matches_fe_space(displacements_[b].fe_space_id, fe_space_id))
					{
						for (int d = 0; d < std::min<int>(val.cols(), displacements_[b].size); ++d)
						{
							val(i, d) = displacements_[b].eval(pts.row(i), d, t);
						}
						break;
					}
				}
			}
		}

		void GenericTensorProblem::neumann_bc(const mesh::Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &uv, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &normals, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			val = Eigen::MatrixXd::Zero(pts.rows(), mesh.dimension());

			for (long i = 0; i < pts.rows(); ++i)
			{
				const int id = mesh.get_boundary_id(global_ids(i));

				for (size_t b = 0; b < neumann_boundary_ids_.size(); ++b)
				{
					if ((neumann_boundary_ids_[b] < 0 || id == neumann_boundary_ids_[b]) && matches_fe_space(forces_[b].fe_space_id, fe_space_id))
					{
						for (int d = 0; d < std::min<int>(val.cols(), forces_[b].size); ++d)
						{
							val(i, d) = forces_[b].eval(pts.row(i), d, t);
						}

						break;
					}
				}

				for (size_t b = 0; b < normal_aligned_neumann_boundary_ids_.size(); ++b)
				{
					if (id == normal_aligned_neumann_boundary_ids_[b] && matches_fe_space(normal_aligned_forces_[b].fe_space_id, fe_space_id))
					{
						for (int d = 0; d < val.cols(); ++d)
						{
							val(i, d) = normal_aligned_forces_[b].eval(pts.row(i), t) * normals(i, d);
						}
						break;
					}
				}
			}
		}

		void GenericTensorProblem::pressure_bc(const mesh::Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &uv, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &normals, const double t, Eigen::MatrixXd &val) const
		{
			val = Eigen::MatrixXd::Zero(pts.rows(), 1);

			for (long i = 0; i < pts.rows(); ++i)
			{
				const int id = mesh.get_boundary_id(global_ids(i));

				for (size_t b = 0; b < pressure_boundary_ids_.size(); ++b)
				{
					if (id == pressure_boundary_ids_[b])
					{
						val(i) = pressures_[b].eval(pts.row(i), t);
						break;
					}
				}
			}
		}

		bool GenericTensorProblem::is_boundary_normal_aligned(const int boundary_id, const int fe_space_id) const
		{
			for (size_t i = 0; i < normal_aligned_neumann_boundary_ids_.size(); ++i)
				if (normal_aligned_neumann_boundary_ids_[i] == boundary_id && matches_fe_space(normal_aligned_forces_[i].fe_space_id, fe_space_id))
					return true;
			return false;
		}

		double GenericTensorProblem::pressure_cavity_bc(const int boundary_id, const double t) const
		{
			Eigen::VectorXd pt;
			pt.setZero(3);
			return cavity_pressures_.at(boundary_id).eval(pt, t);
		}

		void GenericTensorProblem::exact(const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val) const
		{
			assert(has_exact_sol());
			const bool planar = pts.cols() == 2;
			val.resize(pts.rows(), pts.cols());

			for (int i = 0; i < pts.rows(); ++i)
			{
				for (int j = 0; j < pts.cols(); ++j)
				{
					double x = pts(i, 0), y = pts(i, 1), z = planar ? 0 : pts(i, 2);
					val(i, j) = exact_[j](x, y, z, t);
				}
			}
		}

		void GenericTensorProblem::exact_grad(const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val) const
		{
			const int size = pts.cols();
			val.setZero(pts.rows(), pts.cols() * size);
			if (!has_exact_grad_)
				return;

			const bool planar = size == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				for (int j = 0; j < pts.cols() * size; ++j)
				{
					double x = pts(i, 0), y = pts(i, 1), z = planar ? 0 : pts(i, 2);
					val(i, j) = exact_grad_[j](x, y, z, t);
				}
			}
		}

		void GenericTensorProblem::dirichlet_nodal_value(const mesh::Mesh &mesh, const int node_id, const int tag, const RowVectorNd &pt, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			val = Eigen::MatrixXd::Zero(1, mesh.dimension());

			for (size_t i = 0; i < boundary_ids_.size(); ++i)
			{
				if (boundary_ids_[i] >= 0 && boundary_ids_[i] == tag && matches_fe_space(displacements_[i].fe_space_id, fe_space_id))
				{
					val = Eigen::MatrixXd::Zero(1, displacements_[i].size);
					for (int d = 0; d < val.cols(); ++d)
						val(d) = displacements_[i].eval(pt, d, t);
					return;
				}
			}

			for (const auto &n_dirichlet : nodal_dirichlet_mat_)
			{
				if (const int i = n_dirichlet.row(node_id); i >= 0)
				{
					for (int d = 0; d < val.cols(); ++d)
						val(d) = n_dirichlet(i, d);
					return;
				}
			}

			assert(false);
		}

		void GenericTensorProblem::neumann_nodal_value(const mesh::Mesh &mesh, const int node_id, const int tag, const RowVectorNd &pt, const Eigen::MatrixXd &normal, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			val = Eigen::MatrixXd::Zero(1, mesh.dimension());

			if (const TensorBCValue *load = find_nodal_neumann(nodal_neumann_, tag, fe_space_id))
			{
				val = Eigen::MatrixXd::Zero(1, load->size);
				for (int d = 0; d < val.cols(); ++d)
					val(d) = load->eval(pt, d, t);
				return;
			}

			for (const auto &n_neumann : nodal_neumann_mat_)
			{
				if (const int i = n_neumann.row(node_id); i >= 0)
				{
					for (int d = 0; d < val.cols(); ++d)
						val(d) = n_neumann(i, d);
					return;
				}
			}

			assert(false);
		}

		bool GenericTensorProblem::is_nodal_dirichlet_boundary(const int n_id, const int tag, const int fe_space_id)
		{
			// The id "all" selects the sides, not the points.
			for (size_t i = 0; i < boundary_ids_.size(); ++i)
				if (boundary_ids_[i] >= 0 && boundary_ids_[i] == tag && matches_fe_space(displacements_[i].fe_space_id, fe_space_id))
					return true;

			for (const auto &n_dirichlet : nodal_dirichlet_mat_)
				if (n_dirichlet.row(n_id) >= 0)
					return true;

			return false;
		}

		bool GenericTensorProblem::is_nodal_neumann_boundary(const int n_id, const int tag, const int fe_space_id)
		{
			if (find_nodal_neumann(nodal_neumann_, tag, fe_space_id))
				return true;

			for (const auto &n_neumann : nodal_neumann_mat_)
				if (n_neumann.row(n_id) >= 0)
					return true;

			return false;
		}

		bool GenericTensorProblem::has_nodal_dirichlet(const int fe_space_id)
		{
			return !nodal_dirichlet_mat_.empty();
		}

		bool GenericTensorProblem::has_nodal_neumann(const int fe_space_id)
		{
			if (!nodal_neumann_mat_.empty())
				return true;

			for (const auto &[id, forces] : nodal_neumann_)
				if (find_for_fe_space(forces, fe_space_id))
					return true;
			return false;
		}

		bool GenericTensorProblem::is_nodal_dimension_dirichlet(const int n_id, const int tag, const int dim, const int fe_space_id) const
		{
			for (size_t i = 0; i < boundary_ids_.size(); ++i)
				if (boundary_ids_[i] >= 0 && boundary_ids_[i] == tag && matches_fe_space(displacements_[i].fe_space_id, fe_space_id))
					return displacements_[i].dirichlet_dimension(dim);

			for (const auto &n_dirichlet : nodal_dirichlet_mat_)
				if (const int i = n_dirichlet.row(n_id); i >= 0)
					return !std::isnan(n_dirichlet(i, dim));

			assert(false);
			return true;
		}

		void GenericTensorProblem::update_nodes(const Eigen::VectorXi &in_node_to_node)
		{
			if (updated_dirichlet_node_ordering_)
			{
				if (!nodal_dirichlet_mat_.empty() || !nodal_neumann_mat_.empty())
					logger().debug("Skipping updating in nodes to nodes in problem, already done once...");
				return;
			}
			for (auto &n_dirichlet : nodal_dirichlet_mat_)
				n_dirichlet.update_nodes(in_node_to_node);
			for (auto &n_neumann : nodal_neumann_mat_)
				n_neumann.update_nodes(in_node_to_node);
			updated_dirichlet_node_ordering_ = true;
		}

		void GenericTensorProblem::set_parameters(const json &params, const io::ResourceIO &resources)
		{
			if (is_param_valid(params, "is_time_dependent"))
			{
				is_time_dept_ = params["is_time_dependent"];
			}

			if (is_param_valid(params, "rhs"))
			{
				const json &rr = params["rhs"];
				const bool has_fe_spaces = rr.is_array() && !rr.empty() && rr.front().is_object() && rr.front().contains("fe_space") && rr.front().contains("value");
				const bool has_body_ids = has_body_value_entries(rr);
				if (has_body_ids)
				{
					const std::vector<json> entries = body_value_entries(rr);
					body_rhs_.resize(entries.size());
					for (size_t k = 0; k < entries.size(); ++k)
					{
						body_rhs_[k].body_id = entries[k]["id"];
						body_rhs_[k].fe_space_id = fe_space_id(entries[k]);
						const auto &value = entries[k]["value"];
						body_rhs_[k].size = value.is_array() ? int(value.size()) : 1;
						if (body_rhs_[k].size > 3)
							log_and_throw_error("RHS for body {} and FE space {} has {} components; at most 3 are supported.", body_rhs_[k].body_id, body_rhs_[k].fe_space_id, body_rhs_[k].size);
						for (int d = 0; d < body_rhs_[k].size; ++d)
							body_rhs_[k].value[d].init(value.is_array() ? value[d] : value, resources);
					}
				}
				else if (has_fe_spaces)
				{
					for (const json &entry : rr)
					{
						const int id = fe_space_id(entry);
						const json &value = entry["value"];
						const int size = value.is_array() ? int(value.size()) : 1;
						if (size > 3)
							log_and_throw_error("RHS for FE space {} has {} components; at most 3 are supported.", id, size);
						rhs_size_[id] = size;
						for (int k = 0; k < size; ++k)
							rhs_[id][k].init(value.is_array() ? value[k] : value, resources);
					}
				}
				else if (rr.is_array() && !rr.empty())
				{
					if (rr.size() > 3)
						log_and_throw_error("RHS has {} components; at most 3 are supported.", rr.size());
					rhs_size_[-1] = int(rr.size());
					for (size_t k = 0; k < rr.size(); ++k)
						rhs_[-1][k].init(rr[k], resources);
				}
				else if (!rr.is_array())
					log_and_throw_error("Invalid tensor problem RHS: expected an array.");
			}

			if (is_param_valid(params, "reference") && is_param_valid(params["reference"], "solution"))
			{
				auto ex = params["reference"]["solution"];
				has_exact_ = ex.size() > 0;
				if (ex.is_array())
				{
					if (ex.size() > exact_.size())
						log_and_throw_error("The reference solution has {} components; at most {} are supported.", ex.size(), exact_.size());
					for (size_t k = 0; k < ex.size(); ++k)
						exact_[k].init(ex[k], resources);
				}
				else
				{
					assert(false);
				}
			}

			if (is_param_valid(params, "reference") && is_param_valid(params["reference"], "gradient"))
			{
				auto ex = params["reference"]["gradient"];
				has_exact_grad_ = ex.size() > 0;
				if (ex.is_array())
				{
					if (ex.size() > exact_grad_.size())
						log_and_throw_error("The gradient of the reference solution has {} components; at most {} are supported.", ex.size(), exact_grad_.size());
					for (size_t k = 0; k < ex.size(); ++k)
						exact_grad_[k].init(ex[k], resources);
				}
				else
				{
					assert(false);
				}
			}

			if (is_param_valid(params, "reference"))
				warn_missing_gradient(has_exact_, has_exact_grad_);

			if (is_param_valid(params, "dirichlet_boundary"))
			{
				// boundary_ids_.clear();
				int offset = boundary_ids_.size();
				std::vector<json> j_boundary = flatten_ids(params["dirichlet_boundary"]);
				read_nodal_files(j_boundary, resources, nodal_dirichlet_mat_);

				boundary_ids_.resize(offset + j_boundary.size());
				displacements_.resize(offset + j_boundary.size());

				for (size_t i = offset; i < boundary_ids_.size(); ++i)
				{
					int current_id = -1;
					displacements_[i].fe_space_id = fe_space_id(j_boundary[i - offset]);

					if (j_boundary[i - offset]["id"] == "all")
					{
						boundary_ids_[i] = -1;
						is_all_ = true;
						nodal_dirichlet_[current_id] = TensorBCValue();
					}
					else
					{
						boundary_ids_[i] = j_boundary[i - offset]["id"];
						current_id = boundary_ids_[i];
						nodal_dirichlet_[current_id] = TensorBCValue();
					}
					nodal_dirichlet_[current_id].fe_space_id = displacements_[i].fe_space_id;

					auto ff = j_boundary[i - offset]["value"];
					if (ff.is_array())
					{
						if (ff.size() > 3)
							log_and_throw_error("Dirichlet condition for FE space {} has {} components; at most 3 are supported.", displacements_[i].fe_space_id, ff.size());
						displacements_[i].size = int(ff.size());
						for (size_t k = 0; k < ff.size(); ++k)
						{
							displacements_[i].value[k].init(ff[k], resources);
							if (j_boundary[i - offset].contains("time_reference") && j_boundary[i - offset]["time_reference"].size() > 0)
								displacements_[i].value[k].set_t(j_boundary[i - offset]["time_reference"]);
							nodal_dirichlet_[current_id].value[k].init(ff[k], resources);
						}
					}
					else
					{
						displacements_[i].size = 1;
						displacements_[i].value[0].init(ff, resources);
						nodal_dirichlet_[current_id].value[0].init(ff, resources);
					}
					nodal_dirichlet_[current_id].size = displacements_[i].size;

					displacements_[i].dirichlet_dimension.setConstant(true);
					nodal_dirichlet_[current_id].dirichlet_dimension.setConstant(true);
					if (j_boundary[i - offset].contains("dimension"))
					{
						auto &tmp = j_boundary[i - offset]["dimension"];
						assert(tmp.is_array());
						if (tmp.size() > 3)
							log_and_throw_error("The option 'dimension' of a Dirichlet condition has {} entries; at most 3 are supported.", tmp.size());
						for (size_t k = 0; k < tmp.size(); ++k)
						{
							displacements_[i].dirichlet_dimension[k] = tmp[k];
							nodal_dirichlet_[current_id].dirichlet_dimension[k] = tmp[k];
						}
					}

					read_interpolations(j_boundary[i - offset]["interpolation"], displacements_[i]);

					nodal_dirichlet_[current_id].interpolation = displacements_[i].interpolation;
				}
				check_repeated_dirichlet(boundary_ids_, displacements_);
			}

			if (is_param_valid(params, "neumann_boundary"))
			{
				// neumann_boundary_ids_.clear();
				const int offset = neumann_boundary_ids_.size();

				auto j_boundary_tmp = params["neumann_boundary"];
				std::vector<json> j_boundary = flatten_ids(j_boundary_tmp);

				neumann_boundary_ids_.resize(offset + j_boundary.size());
				forces_.resize(offset + j_boundary.size());

				for (size_t i = offset; i < neumann_boundary_ids_.size(); ++i)
				{
					neumann_boundary_ids_[i] = boundary_id(j_boundary[i - offset]);
					forces_[i].fe_space_id = fe_space_id(j_boundary[i - offset]);

					auto ff = j_boundary[i - offset]["value"];
					forces_[i].size = ff.is_array() ? int(ff.size()) : 1;
					if (forces_[i].size > 3)
						log_and_throw_error("Neumann condition for FE space {} has {} components; at most 3 are supported.", forces_[i].fe_space_id, forces_[i].size);
					for (int k = 0; k < forces_[i].size; ++k)
						forces_[i].value[k].init(ff.is_array() ? ff[k] : ff, resources);

					read_interpolations(j_boundary[i - offset]["interpolation"], forces_[i]);
				}
			}

			if (is_param_valid(params, "nodal_neumann_boundary"))
			{
				std::vector<json> j_boundary = flatten_ids(params["nodal_neumann_boundary"]);

				for (size_t i = 0; i < j_boundary.size(); ++i)
				{
					if (j_boundary[i].is_string())
					{
						const std::string path = j_boundary[i].get<std::string>();
						nodal_neumann_mat_.emplace_back(resources.read_matrix(path));

						continue;
					}

					const int id = boundary_id(j_boundary[i]);
					if (id < 0)
						log_and_throw_error("The id \"all\" is not supported in nodal_neumann_boundary, use the ids of point selections.");
					TensorBCValue nodal_neumann;
					nodal_neumann.fe_space_id = fe_space_id(j_boundary[i]);

					auto ff = j_boundary[i]["value"];
					nodal_neumann.size = ff.is_array() ? int(ff.size()) : 1;
					if (nodal_neumann.size > 3)
						log_and_throw_error("Nodal Neumann condition for FE space {} has {} components; at most 3 are supported.", nodal_neumann.fe_space_id, nodal_neumann.size);
					for (int k = 0; k < nodal_neumann.size; ++k)
						nodal_neumann.value[k].init(ff.is_array() ? ff[k] : ff, resources);

					read_interpolations(j_boundary[i]["interpolation"], nodal_neumann);

					nodal_neumann_[id][nodal_neumann.fe_space_id] = nodal_neumann;
				}
			}

			if (is_param_valid(params, "normal_aligned_neumann_boundary"))
			{
				const int offset = normal_aligned_neumann_boundary_ids_.size();

				auto j_boundary_tmp = params["normal_aligned_neumann_boundary"];
				std::vector<json> j_boundary = flatten_ids(j_boundary_tmp);

				normal_aligned_neumann_boundary_ids_.resize(offset + j_boundary.size());
				normal_aligned_forces_.resize(offset + j_boundary.size());

				for (size_t i = offset; i < normal_aligned_neumann_boundary_ids_.size(); ++i)
				{
					normal_aligned_neumann_boundary_ids_[i] = j_boundary[i - offset]["id"];
					normal_aligned_forces_[i].fe_space_id = fe_space_id(j_boundary[i - offset]);

					auto ff = j_boundary[i - offset]["value"];
					normal_aligned_forces_[i].value.init(ff, resources);

					if (j_boundary[i - offset].contains("interpolation"))
						normal_aligned_forces_[i].interpolation = Interpolation::build(j_boundary[i - offset]["interpolation"]);
					else
						normal_aligned_forces_[i].interpolation = std::make_shared<NoInterpolation>();
				}
			}

			if (is_param_valid(params, "pressure_boundary"))
			{
				// pressure_boundary_ids_.clear();
				const int offset = pressure_boundary_ids_.size();

				auto j_boundary_tmp = params["pressure_boundary"];
				std::vector<json> j_boundary = flatten_ids(j_boundary_tmp);

				pressure_boundary_ids_.resize(offset + j_boundary.size());
				pressures_.resize(offset + j_boundary.size());

				for (size_t i = offset; i < pressure_boundary_ids_.size(); ++i)
				{
					pressure_boundary_ids_[i] = j_boundary[i - offset]["id"];

					auto ff = j_boundary[i - offset]["value"];
					pressures_[i].value.init(ff, resources);
					if (j_boundary[i - offset].contains("time_reference") && j_boundary[i - offset]["time_reference"].size() > 0)
						pressures_[i].value.set_t(j_boundary[i - offset]["time_reference"]);

					pressures_[i].interpolation = std::make_shared<NoInterpolation>();
				}
			}

			if (is_param_valid(params, "pressure_cavity"))
			{
				const int offset = pressure_cavity_ids_.size();

				auto j_boundary_tmp = params["pressure_cavity"];
				std::vector<json> j_boundary = flatten_ids(j_boundary_tmp);

				pressure_cavity_ids_.resize(offset + j_boundary.size());

				for (size_t i = offset; i < pressure_cavity_ids_.size(); ++i)
				{
					int boundary_id = j_boundary[i - offset]["id"];
					pressure_cavity_ids_[i] = boundary_id;

					if (cavity_pressures_.find(boundary_id) != cavity_pressures_.end())
						log_and_throw_error("The boundary {} has two entries in pressure_cavity.", boundary_id);
					cavity_pressures_[boundary_id] = ScalarBCValue();

					auto ff = j_boundary[i - offset]["value"];
					cavity_pressures_[boundary_id].value.init(ff, resources);

					cavity_pressures_[boundary_id].interpolation = std::make_shared<NoInterpolation>();
				}
			}

			if (is_param_valid(params, "solution"))
			{
				auto rr = params["solution"];
				initial_position_.resize(rr.size());
				assert(rr.is_array());

				for (size_t k = 0; k < rr.size(); ++k)
				{
					initial_position_[k].body_id = rr[k]["id"];
					initial_position_[k].fe_space_id = fe_space_id(rr[k]);
					const auto v = rr[k]["value"];
					initial_position_[k].size = v.is_array() ? int(v.size()) : 1;
					if (initial_position_[k].size > 3)
						log_and_throw_error("Initial solution for FE space {} has {} components; at most 3 are supported.", initial_position_[k].fe_space_id, initial_position_[k].size);
					for (int d = 0; d < initial_position_[k].size; ++d)
						initial_position_[k].value[d].init(v.is_array() ? v[d] : v, resources);
				}
			}

			if (is_param_valid(params, "velocity"))
			{
				auto rr = params["velocity"];
				initial_velocity_.resize(rr.size());
				assert(rr.is_array());

				for (size_t k = 0; k < rr.size(); ++k)
				{
					initial_velocity_[k].body_id = rr[k]["id"];
					initial_velocity_[k].fe_space_id = fe_space_id(rr[k]);
					const auto v = rr[k]["value"];
					initial_velocity_[k].size = v.is_array() ? int(v.size()) : 1;
					if (initial_velocity_[k].size > 3)
						log_and_throw_error("Initial velocity for FE space {} has {} components; at most 3 are supported.", initial_velocity_[k].fe_space_id, initial_velocity_[k].size);
					for (int d = 0; d < initial_velocity_[k].size; ++d)
						initial_velocity_[k].value[d].init(v.is_array() ? v[d] : v, resources);
				}
			}

			if (is_param_valid(params, "acceleration"))
			{
				auto rr = params["acceleration"];
				initial_acceleration_.resize(rr.size());
				assert(rr.is_array());

				for (size_t k = 0; k < rr.size(); ++k)
				{
					initial_acceleration_[k].body_id = rr[k]["id"];
					initial_acceleration_[k].fe_space_id = fe_space_id(rr[k]);
					const auto v = rr[k]["value"];
					initial_acceleration_[k].size = v.is_array() ? int(v.size()) : 1;
					if (initial_acceleration_[k].size > 3)
						log_and_throw_error("Initial acceleration for FE space {} has {} components; at most 3 are supported.", initial_acceleration_[k].fe_space_id, initial_acceleration_[k].size);
					for (int d = 0; d < initial_acceleration_[k].size; ++d)
						initial_acceleration_[k].value[d].init(v.is_array() ? v[d] : v, resources);
				}
			}
		}

		void GenericTensorProblem::check_components(const int size, const int fe_space_id) const
		{
			const auto check = [&](const std::string &name, const int entry_size, const int entry_fe_space_id) {
				if (entry_size < size && matches_fe_space(entry_fe_space_id, fe_space_id))
					log_and_throw_error("A value in {} has {} components, but the solution has {}.", name, entry_size, size);
			};

			for (const auto &[id, rhs_size] : rhs_size_)
				check("rhs", rhs_size, id);
			for (const auto &entry : body_rhs_)
				check("rhs", entry.size, entry.fe_space_id);
			for (const auto &entry : displacements_)
				check("dirichlet_boundary", entry.size, entry.fe_space_id);
			for (const auto &entry : forces_)
				check("neumann_boundary", entry.size, entry.fe_space_id);
			for (const auto &[id, forces] : nodal_neumann_)
				for (const auto &[entry_fe_space_id, force] : forces)
					check("nodal_neumann_boundary", force.size, entry_fe_space_id);
			for (const auto &entry : initial_position_)
				check("the initial solution", entry.size, entry.fe_space_id);
			for (const auto &entry : initial_velocity_)
				check("the initial velocity", entry.size, entry.fe_space_id);
			for (const auto &entry : initial_acceleration_)
				check("the initial acceleration", entry.size, entry.fe_space_id);
		}

		void GenericTensorProblem::initial_solution(const mesh::Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &pts, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			int value_size = pts.cols();
			for (const TensorInitialValue &entry : initial_position_)
				if (matches_fe_space(entry.fe_space_id, fe_space_id))
				{
					value_size = entry.size;
					break;
				}
			val.resize(pts.rows(), value_size);
			if (initial_position_.empty())
			{
				val.setZero();
				return;
			}

			const bool planar = pts.cols() == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				const int id = mesh.get_body_id(global_ids(i));
				int index = -1;
				for (int j = 0; j < initial_position_.size(); ++j)
				{
					if (initial_position_[j].body_id == id && matches_fe_space(initial_position_[j].fe_space_id, fe_space_id))
					{
						index = j;
						break;
					}
				}
				if (index < 0)
				{
					val.row(i).setZero();
					continue;
				}

				for (int j = 0; j < val.cols(); ++j)
					val(i, j) = planar ? initial_position_[index].value[j](pts(i, 0), pts(i, 1)) : initial_position_[index].value[j](pts(i, 0), pts(i, 1), pts(i, 2));
			}
		}

		void GenericTensorProblem::initial_velocity(const mesh::Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &pts, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			int value_size = pts.cols();
			for (const TensorInitialValue &entry : initial_velocity_)
				if (matches_fe_space(entry.fe_space_id, fe_space_id))
				{
					value_size = entry.size;
					break;
				}
			val.resize(pts.rows(), value_size);
			if (initial_velocity_.empty())
			{
				val.setZero();
				return;
			}

			const bool planar = pts.cols() == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				const int id = mesh.get_body_id(global_ids(i));
				int index = -1;
				for (int j = 0; j < initial_velocity_.size(); ++j)
				{
					if (initial_velocity_[j].body_id == id && matches_fe_space(initial_velocity_[j].fe_space_id, fe_space_id))
					{
						index = j;
						break;
					}
				}
				if (index < 0)
				{
					val.row(i).setZero();
					continue;
				}

				for (int j = 0; j < val.cols(); ++j)
					val(i, j) = planar ? initial_velocity_[index].value[j](pts(i, 0), pts(i, 1)) : initial_velocity_[index].value[j](pts(i, 0), pts(i, 1), pts(i, 2));
			}
		}

		void GenericTensorProblem::initial_acceleration(const mesh::Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &pts, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			int value_size = pts.cols();
			for (const TensorInitialValue &entry : initial_acceleration_)
				if (matches_fe_space(entry.fe_space_id, fe_space_id))
				{
					value_size = entry.size;
					break;
				}
			val.resize(pts.rows(), value_size);
			if (initial_acceleration_.empty())
			{
				val.setZero();
				return;
			}

			const bool planar = pts.cols() == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				const int id = mesh.get_body_id(global_ids(i));
				int index = -1;
				for (int j = 0; j < initial_acceleration_.size(); ++j)
				{
					if (initial_acceleration_[j].body_id == id && matches_fe_space(initial_acceleration_[j].fe_space_id, fe_space_id))
					{
						index = j;
						break;
					}
				}
				if (index < 0)
				{
					val.row(i).setZero();
					continue;
				}

				for (int j = 0; j < val.cols(); ++j)
					val(i, j) = planar ? initial_acceleration_[index].value[j](pts(i, 0), pts(i, 1)) : initial_acceleration_[index].value[j](pts(i, 0), pts(i, 1), pts(i, 2));
			}
		}

		void GenericTensorProblem::clear()
		{
			has_exact_ = false;
			has_exact_grad_ = false;
			is_time_dept_ = false;

			boundary_ids_.clear();
			neumann_boundary_ids_.clear();
			normal_aligned_neumann_boundary_ids_.clear();
			pressure_boundary_ids_.clear();
			pressure_cavity_ids_.clear();

			forces_.clear();
			displacements_.clear();
			normal_aligned_forces_.clear();
			pressures_.clear();
			cavity_pressures_.clear();

			nodal_dirichlet_.clear();
			nodal_neumann_.clear();
			nodal_dirichlet_mat_.clear();
			nodal_neumann_mat_.clear();

			initial_position_.clear();
			initial_velocity_.clear();
			initial_acceleration_.clear();

			rhs_.clear();
			rhs_size_.clear();
			body_rhs_.clear();
			for (int i = 0; i < exact_.size(); ++i)
				exact_[i].clear();
			for (int i = 0; i < exact_grad_.size(); ++i)
				exact_grad_[i].clear();
			is_all_ = false;
			updated_dirichlet_node_ordering_ = false;
		}

		GenericScalarProblem::GenericScalarProblem(const std::string &name)
			: Problem(name), is_all_(false)
		{
		}

		void GenericScalarProblem::set_units(const assembler::Assembler &assembler, const Units &units)
		{
			// The heat equation is the only scalar problem with known units.
			const bool is_heat = assembler.parameters().count("conductivity") > 0;
			const std::string solution_unit = is_heat ? units.temperature() : "";
			const std::string rhs_unit = is_heat ? units.heat_source() : "";

			for (auto &v : neumann_)
				v.set_unit_type(is_heat ? units.heat_flux() : "");

			for (auto &v : dirichlet_)
				v.set_unit_type(solution_unit);

			for (auto &v : nodal_dirichlet_)
				v.second.set_unit_type(solution_unit);

			for (auto &[id, values] : nodal_neumann_)
				for (auto &v : values)
					v.second.set_unit_type(is_heat ? units.heat_power() : "");

			for (auto &v : initial_solution_)
				v.value.set_unit_type(solution_unit);

			for (auto &[fe_space_id, rhs] : rhs_)
				rhs.set_unit_type(rhs_unit);
			for (auto &v : body_rhs_)
				v.value.set_unit_type(rhs_unit);
			exact_.set_unit_type(solution_unit);

			for (int i = 0; i < 3; ++i)
				exact_grad_[i].set_unit_type("");
		}

		void GenericScalarProblem::rhs(const assembler::Assembler &assembler, const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			val.resize(pts.rows(), 1);
			const auto *rhs = find_for_fe_space(rhs_, fe_space_id);
			if (rhs == nullptr || rhs->is_zero())
			{
				val.setZero();
				return;
			}
			const bool planar = pts.cols() == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				double x = pts(i, 0), y = pts(i, 1), z = planar ? 0 : pts(i, 2);
				val(i) = (*rhs)(x, y, z, t);
			}
		}

		void GenericScalarProblem::rhs(const assembler::Assembler &assembler, const mesh::Mesh &mesh, const int element_id, const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			if (body_rhs_.empty())
			{
				rhs(assembler, pts, t, val, fe_space_id);
				return;
			}

			val.resize(pts.rows(), 1);
			val.setZero();

			const ScalarInitialValue *body_rhs = find_for_body(body_rhs_, mesh.get_body_id(element_id), fe_space_id);
			if (body_rhs == nullptr)
				return;

			const bool planar = pts.cols() == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				const double x = pts(i, 0), y = pts(i, 1), z = planar ? 0 : pts(i, 2);
				val(i) = body_rhs->value(x, y, z, t);
			}
		}

		bool GenericScalarProblem::is_rhs_time_dependent(const int fe_space_id) const
		{
			if (body_rhs_.empty())
			{
				const auto *rhs = find_for_fe_space(rhs_, fe_space_id);
				if (rhs && rhs->is_time_dependent())
					return true;
			}
			for (const auto &entry : body_rhs_)
				if (matches_fe_space(entry.fe_space_id, fe_space_id) && entry.value.is_time_dependent())
					return true;
			return false;
		}

		bool GenericScalarProblem::is_rhs_zero(const int fe_space_id) const
		{
			const auto *rhs = find_for_fe_space(rhs_, fe_space_id);
			if (rhs != nullptr && !rhs->is_zero())
				return false;

			for (const ScalarInitialValue &entry : body_rhs_)
				if (matches_fe_space(entry.fe_space_id, fe_space_id) && !entry.value.is_zero())
					return false;

			return true;
		}

		bool GenericScalarProblem::has_boundary(const BoundaryKind kind, const int tag, const int fe_space_id)
		{
			if (kind != BoundaryKind::Dirichlet && kind != BoundaryKind::Neumann)
				return Problem::has_boundary(kind, tag, fe_space_id);

			if (tag < 0)
				return false;
			if (kind == BoundaryKind::Dirichlet)
			{
				for (size_t i = 0; i < boundary_ids_.size(); ++i)
					if ((boundary_ids_[i] < 0 || boundary_ids_[i] == tag) && matches_fe_space(dirichlet_[i].fe_space_id, fe_space_id))
						return true;
				return false;
			}
			for (size_t i = 0; i < neumann_boundary_ids_.size(); ++i)
				if ((neumann_boundary_ids_[i] < 0 || neumann_boundary_ids_[i] == tag) && matches_fe_space(neumann_[i].fe_space_id, fe_space_id))
					return true;
			return false;
		}

		void GenericScalarProblem::dirichlet_bc(const mesh::Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &uv, const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			val = Eigen::MatrixXd::Zero(pts.rows(), 1);

			for (long i = 0; i < pts.rows(); ++i)
			{
				const int id = mesh.get_boundary_id(global_ids(i));
				for (size_t b = 0; b < boundary_ids_.size(); ++b)
				{
					if ((boundary_ids_[b] < 0 || id == boundary_ids_[b]) && matches_fe_space(dirichlet_[b].fe_space_id, fe_space_id))
					{
						val(i) = dirichlet_[b].eval(pts.row(i), t);
						break;
					}
				}
			}
		}

		void GenericScalarProblem::neumann_bc(const mesh::Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &uv, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &normals, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			val = Eigen::MatrixXd::Zero(pts.rows(), 1);

			for (long i = 0; i < pts.rows(); ++i)
			{
				const int id = mesh.get_boundary_id(global_ids(i));

				for (size_t b = 0; b < neumann_boundary_ids_.size(); ++b)
				{
					if ((neumann_boundary_ids_[b] < 0 || id == neumann_boundary_ids_[b]) && matches_fe_space(neumann_[b].fe_space_id, fe_space_id))
					{
						double x = pts(i, 0), y = pts(i, 1), z = pts.cols() == 2 ? 0 : pts(i, 2);
						val(i) = neumann_[b].eval(pts.row(i), t);
						break;
					}
				}
			}
		}

		void GenericScalarProblem::initial_solution(const mesh::Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &pts, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			val.resize(pts.rows(), 1);
			if (initial_solution_.empty())
			{
				val.setZero();
				return;
			}

			const bool planar = pts.cols() == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				const int id = mesh.get_body_id(global_ids(i));
				int index = -1;
				for (int j = 0; j < initial_solution_.size(); ++j)
				{
					if (initial_solution_[j].body_id == id && matches_fe_space(initial_solution_[j].fe_space_id, fe_space_id))
					{
						index = j;
						break;
					}
				}
				if (index < 0)
				{
					val(i) = 0;
					continue;
				}

				val(i) = planar ? initial_solution_[index].value(pts(i, 0), pts(i, 1)) : initial_solution_[index].value(pts(i, 0), pts(i, 1), pts(i, 2));
			}
		}

		void GenericScalarProblem::exact(const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val) const
		{
			assert(has_exact_sol());
			const bool planar = pts.cols() == 2;
			val.resize(pts.rows(), 1);

			for (int i = 0; i < pts.rows(); ++i)
			{
				double x = pts(i, 0), y = pts(i, 1), z = pts.cols() == 2 ? 0 : pts(i, 2);
				val(i) = exact_(x, y, z, t);
			}
		}

		void GenericScalarProblem::exact_grad(const Eigen::MatrixXd &pts, const double t, Eigen::MatrixXd &val) const
		{
			val.setZero(pts.rows(), pts.cols());
			if (!has_exact_grad_)
				return;

			const bool planar = pts.cols() == 2;
			for (int i = 0; i < pts.rows(); ++i)
			{
				for (int j = 0; j < pts.cols(); ++j)
				{
					double x = pts(i, 0), y = pts(i, 1), z = pts.cols() == 2 ? 0 : pts(i, 2);
					val(i, j) = exact_grad_[j](x, y, z, t);
				}
			}
		}

		namespace
		{
			/// Store a constant value once per time step, such that each time step can be changed.
			void expand_over_time_steps(const int id, const std::vector<double> &times, utils::ExpressionValue &value)
			{
				if (value.is_mat())
					return;
				if (!value.is_constant())
					log_and_throw_error("The value of boundary {} must be a constant or a list with one number per time step to be changed in each time step.", id);
				const double constant = value(0, 0);
				value.init(Eigen::MatrixXd(Eigen::MatrixXd::Constant(times.size(), 1, constant)));
				value.set_t(times);
			}
		} // namespace

		void GenericTensorProblem::update_pressure_boundary(const int id, const int time_step, const double val, const std::vector<double> &times)
		{
			int index = -1;
			for (int i = 0; i < pressure_boundary_ids_.size(); ++i)
			{
				if (pressure_boundary_ids_[i] == id)
				{
					index = i;
					break;
				}
			}
			if (index == -1)
			{
				log_and_throw_error("Invalid boundary id {} for pressure update.", id);
			}

			if (!times.empty())
				expand_over_time_steps(id, times, pressures_[index].value);
			if (pressures_[index].value.is_mat())
			{
				Eigen::MatrixXd curr_val = pressures_[index].value.get_mat();
				if (time_step < 0 || time_step >= curr_val.size())
					log_and_throw_error("Invalid time step {} for the update of {} pressures.", time_step, curr_val.size());
				assert(curr_val.cols() == 1);
				curr_val(time_step) = val;
				pressures_[index].value.set_mat(curr_val);
			}
			else
			{
				pressures_[index].value.init(val);
			}
		}

		void GenericTensorProblem::update_dirichlet_boundary(const int id, const int time_step, const Eigen::VectorXd &val, const std::vector<double> &times)
		{
			int index = -1;
			for (int i = 0; i < boundary_ids_.size(); ++i)
			{
				if (boundary_ids_[i] == id)
				{
					index = i;
					break;
				}
			}
			if (index == -1)
			{
				log_and_throw_error("Invalid boundary id {} for Dirichlet update.", id);
			}

			for (int i = 0; i < val.size(); ++i)
			{
				if (!times.empty())
					expand_over_time_steps(id, times, displacements_[index].value[i]);
				if (displacements_[index].value[i].is_mat())
				{
					Eigen::MatrixXd curr_val = displacements_[index].value[i].get_mat();
					if (time_step < 0 || time_step >= curr_val.size())
						log_and_throw_error("Invalid time step {} for the update of {} Dirichlet values.", time_step, curr_val.size());
					assert(curr_val.cols() == 1);
					curr_val(time_step) = val(i);
					displacements_[index].value[i].set_mat(curr_val);
				}
				else
				{
					displacements_[index].value[i].init(val(i));
				}
			}
		}

		void GenericTensorProblem::update_dirichlet_nodes(const Eigen::VectorXi &in_node_to_node, const Eigen::VectorXi &node_ids, const Eigen::MatrixXd &nodal_dirichlet)
		{
			assert(node_ids.size() == nodal_dirichlet.rows());
			// NOTE!!! Update nodes called in `State::build_basis()` so the first row of this mat
			// must be set to input node ordering if `build_basis` will be called, like in optimization
			for (auto &n_dirichlet : nodal_dirichlet_mat_)
			{
				for (int i = 0; i < node_ids.size(); ++i)
					n_dirichlet.update_values(in_node_to_node(node_ids(i)), nodal_dirichlet.row(i));
				n_dirichlet.update_lookup();
			}
		}

		void GenericScalarProblem::dirichlet_nodal_value(const mesh::Mesh &mesh, const int node_id, const int tag, const RowVectorNd &pt, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			val = Eigen::MatrixXd::Zero(1, 1);

			for (size_t i = 0; i < boundary_ids_.size(); ++i)
			{
				if (boundary_ids_[i] >= 0 && boundary_ids_[i] == tag && matches_fe_space(dirichlet_[i].fe_space_id, fe_space_id))
				{
					val(0) = dirichlet_[i].eval(pt, t);
					return;
				}
			}

			for (const auto &n_dirichlet : nodal_dirichlet_mat_)
			{
				if (const int i = n_dirichlet.row(node_id); i >= 0)
				{
					val(0) = n_dirichlet(i, 0);
					return;
				}
			}

			assert(false);
		}

		void GenericScalarProblem::neumann_nodal_value(const mesh::Mesh &mesh, const int node_id, const int tag, const RowVectorNd &pt, const Eigen::MatrixXd &normal, const double t, Eigen::MatrixXd &val, const int fe_space_id) const
		{
			val = Eigen::MatrixXd::Zero(1, 1);

			if (const ScalarBCValue *load = find_nodal_neumann(nodal_neumann_, tag, fe_space_id))
			{
				val(0) = load->eval(pt, t);
				return;
			}

			for (const auto &n_neumann : nodal_neumann_mat_)
			{
				if (const int i = n_neumann.row(node_id); i >= 0)
				{
					val(0) = n_neumann(i, 0);
					return;
				}
			}

			assert(false);
		}

		bool GenericScalarProblem::is_nodal_dirichlet_boundary(const int n_id, const int tag, const int fe_space_id)
		{
			// The id "all" selects the sides, not the points.
			for (size_t i = 0; i < boundary_ids_.size(); ++i)
				if (boundary_ids_[i] >= 0 && boundary_ids_[i] == tag && matches_fe_space(dirichlet_[i].fe_space_id, fe_space_id))
					return true;

			for (const auto &n_dirichlet : nodal_dirichlet_mat_)
				if (n_dirichlet.row(n_id) >= 0)
					return true;

			return false;
		}

		bool GenericScalarProblem::is_nodal_neumann_boundary(const int n_id, const int tag, const int fe_space_id)
		{
			if (find_nodal_neumann(nodal_neumann_, tag, fe_space_id))
				return true;

			for (const auto &n_neumann : nodal_neumann_mat_)
				if (n_neumann.row(n_id) >= 0)
					return true;

			return false;
		}

		bool GenericScalarProblem::has_nodal_dirichlet(const int fe_space_id)
		{
			return nodal_dirichlet_mat_.size() > 0;
		}

		bool GenericScalarProblem::has_nodal_neumann(const int fe_space_id)
		{
			if (!nodal_neumann_mat_.empty())
				return true;

			for (const auto &[id, values] : nodal_neumann_)
				if (find_for_fe_space(values, fe_space_id))
					return true;
			return false;
		}

		void GenericScalarProblem::update_nodes(const Eigen::VectorXi &in_node_to_node)
		{
			if (updated_dirichlet_node_ordering_)
				return;
			for (auto &n_dirichlet : nodal_dirichlet_mat_)
				n_dirichlet.update_nodes(in_node_to_node);
			for (auto &n_neumann : nodal_neumann_mat_)
				n_neumann.update_nodes(in_node_to_node);
			updated_dirichlet_node_ordering_ = true;
		}

		void GenericScalarProblem::set_parameters(const json &params, const io::ResourceIO &resources)
		{
			if (is_param_valid(params, "is_time_dependent"))
			{
				is_time_dept_ = params["is_time_dependent"];
			}

			if (is_param_valid(params, "rhs"))
			{
				const json &rr = params["rhs"];
				const bool has_fe_spaces = rr.is_array() && !rr.empty() && rr.front().is_object() && rr.front().contains("fe_space") && rr.front().contains("value");
				const bool has_body_ids = has_body_value_entries(rr);
				if (has_body_ids)
				{
					const std::vector<json> entries = body_value_entries(rr);
					body_rhs_.resize(entries.size());
					for (size_t k = 0; k < entries.size(); ++k)
					{
						body_rhs_[k].body_id = entries[k]["id"];
						body_rhs_[k].fe_space_id = fe_space_id(entries[k]);
						body_rhs_[k].value.init(scalar_value(entries[k]["value"]), resources);
					}
				}
				else if (has_fe_spaces)
				{
					for (const json &entry : rr)
						rhs_[fe_space_id(entry)].init(scalar_value(entry["value"]), resources);
				}
				else if (!rr.is_array() || !rr.empty())
					rhs_[-1].init(scalar_value(rr), resources);
			}

			if (is_param_valid(params, "reference") && is_param_valid(params["reference"], "solution"))
			{
				has_exact_ = !params["reference"]["solution"].empty();
				if (has_exact_)
					exact_.init(scalar_value(params["reference"]["solution"]), resources);
			}

			if (is_param_valid(params, "reference") && is_param_valid(params["reference"], "gradient"))
			{
				auto ex = params["reference"]["gradient"];
				has_exact_grad_ = ex.size() > 0;
				if (ex.is_array())
				{
					if (ex.size() > exact_grad_.size())
						log_and_throw_error("The gradient of the reference solution has {} components; at most {} are supported.", ex.size(), exact_grad_.size());
					for (size_t k = 0; k < ex.size(); ++k)
						exact_grad_[k].init(ex[k], resources);
				}
				else
				{
					assert(false);
				}
			}

			if (is_param_valid(params, "reference"))
				warn_missing_gradient(has_exact_, has_exact_grad_);

			if (is_param_valid(params, "dirichlet_boundary"))
			{
				// boundary_ids_.clear();
				const int offset = boundary_ids_.size();
				std::vector<json> j_boundary = flatten_ids(params["dirichlet_boundary"]);
				read_nodal_files(j_boundary, resources, nodal_dirichlet_mat_);

				boundary_ids_.resize(offset + j_boundary.size());
				dirichlet_.resize(offset + j_boundary.size());

				for (size_t i = offset; i < boundary_ids_.size(); ++i)
				{
					int current_id = -1;
					dirichlet_[i].fe_space_id = fe_space_id(j_boundary[i - offset]);

					if (j_boundary[i - offset]["id"] == "all")
					{
						boundary_ids_[i] = -1;
						is_all_ = true;
						nodal_dirichlet_[current_id] = ScalarBCValue();
					}
					else
					{
						boundary_ids_[i] = j_boundary[i - offset]["id"];
						current_id = boundary_ids_[i];
						nodal_dirichlet_[current_id] = ScalarBCValue();
					}
					nodal_dirichlet_[current_id].fe_space_id = dirichlet_[i].fe_space_id;

					const json &entry = j_boundary[i - offset];
					if (entry.contains("time_reference") && !entry["time_reference"].empty())
					{
						// One value for every time, possibly inside the list of components.
						const json &values = entry["value"];
						dirichlet_[i].value.init(values.is_array() && values.size() == 1 ? values.front() : values, resources);
						dirichlet_[i].value.set_t(entry["time_reference"]);
					}
					else
						dirichlet_[i].value.init(scalar_value(entry["value"]), resources);
					nodal_dirichlet_[current_id].value = dirichlet_[i].value;

					if (j_boundary[i - offset]["interpolation"].is_array())
					{
						if (j_boundary[i - offset]["interpolation"].size() == 0)
							dirichlet_[i].interpolation = std::make_shared<NoInterpolation>();
						else if (j_boundary[i - offset]["interpolation"].size() == 1)
							dirichlet_[i].interpolation = Interpolation::build(j_boundary[i - offset]["interpolation"][0]);
						else
							log_and_throw_error("Only one Dirichlet interpolation supported");
					}
					else
						dirichlet_[i].interpolation = Interpolation::build(j_boundary[i - offset]["interpolation"]);

					nodal_dirichlet_[current_id].interpolation = dirichlet_[i].interpolation;
				}
			}

			if (is_param_valid(params, "neumann_boundary"))
			{
				// neumann_boundary_ids_.clear();
				const int offset = neumann_boundary_ids_.size();
				auto j_boundary_tmp = params["neumann_boundary"];
				std::vector<json> j_boundary = flatten_ids(j_boundary_tmp);

				neumann_boundary_ids_.resize(offset + j_boundary.size());
				neumann_.resize(offset + j_boundary.size());

				for (size_t i = offset; i < neumann_boundary_ids_.size(); ++i)
				{
					neumann_boundary_ids_[i] = boundary_id(j_boundary[i - offset]);
					neumann_[i].fe_space_id = fe_space_id(j_boundary[i - offset]);

					neumann_[i].value.init(scalar_value(j_boundary[i - offset]["value"]), resources);

					if (j_boundary[i - offset]["interpolation"].is_array())
					{
						if (j_boundary[i - offset]["interpolation"].size() == 0)
							neumann_[i].interpolation = std::make_shared<NoInterpolation>();
						else if (j_boundary[i - offset]["interpolation"].size() == 1)
							neumann_[i].interpolation = Interpolation::build(j_boundary[i - offset]["interpolation"][0]);
						else
							log_and_throw_error("Only one Neumann interpolation supported");
					}
					else
						neumann_[i].interpolation = Interpolation::build(j_boundary[i - offset]["interpolation"]);
				}
			}

			if (is_param_valid(params, "nodal_neumann_boundary"))
			{
				std::vector<json> j_boundary = flatten_ids(params["nodal_neumann_boundary"]);

				for (size_t i = 0; i < j_boundary.size(); ++i)
				{
					if (j_boundary[i].is_string())
					{
						const std::string path = j_boundary[i].get<std::string>();
						nodal_neumann_mat_.emplace_back(resources.read_matrix(path));

						continue;
					}

					const int id = boundary_id(j_boundary[i]);
					if (id < 0)
						log_and_throw_error("The id \"all\" is not supported in nodal_neumann_boundary, use the ids of point selections.");
					ScalarBCValue nodal_neumann;
					nodal_neumann.fe_space_id = fe_space_id(j_boundary[i]);
					nodal_neumann.value.init(scalar_value(j_boundary[i]["value"]), resources);

					if (j_boundary[i]["interpolation"].is_array())
					{
						if (j_boundary[i]["interpolation"].size() == 0)
							nodal_neumann.interpolation = std::make_shared<NoInterpolation>();
						else if (j_boundary[i]["interpolation"].size() == 1)
							nodal_neumann.interpolation = Interpolation::build(j_boundary[i]["interpolation"][0]);
						else
							log_and_throw_error("Only one nodal Neumann interpolation supported");
					}
					else
						nodal_neumann.interpolation = Interpolation::build(j_boundary[i]["interpolation"]);

					nodal_neumann_[id][nodal_neumann.fe_space_id] = nodal_neumann;
				}
			}

			if (is_param_valid(params, "solution"))
			{
				auto rr = params["solution"];
				initial_solution_.resize(rr.size());
				assert(rr.is_array());

				for (size_t k = 0; k < rr.size(); ++k)
				{
					initial_solution_[k].body_id = rr[k]["id"];
					initial_solution_[k].fe_space_id = fe_space_id(rr[k]);
					initial_solution_[k].value.init(scalar_value(rr[k]["value"]), resources);
				}
			}
		}

		void GenericScalarProblem::check_components(const int size, const int fe_space_id) const
		{
			assert(size == 1);
			const auto check = [&](const std::string &name, const utils::ExpressionValue &value, const int entry_fe_space_id) {
				if (value.needs_index() && matches_fe_space(entry_fe_space_id, fe_space_id))
					log_and_throw_error("A value in {} is a list, but the solution has a single component.", name);
			};

			for (const auto &[id, rhs] : rhs_)
				check("rhs", rhs, id);
			for (const auto &entry : body_rhs_)
				check("rhs", entry.value, entry.fe_space_id);
			for (const auto &entry : dirichlet_)
				check("dirichlet_boundary", entry.value, entry.fe_space_id);
			for (const auto &entry : neumann_)
				check("neumann_boundary", entry.value, entry.fe_space_id);
			for (const auto &[id, sources] : nodal_neumann_)
				for (const auto &[entry_fe_space_id, source] : sources)
					check("nodal_neumann_boundary", source.value, entry_fe_space_id);
			for (const auto &entry : initial_solution_)
				check("the initial solution", entry.value, entry.fe_space_id);
		}

		void GenericScalarProblem::clear()
		{
			boundary_ids_.clear();
			neumann_boundary_ids_.clear();

			neumann_.clear();
			dirichlet_.clear();

			nodal_dirichlet_.clear();
			nodal_neumann_.clear();
			nodal_dirichlet_mat_.clear();
			nodal_neumann_mat_.clear();

			rhs_.clear();
			body_rhs_.clear();
			exact_.clear();
			for (int i = 0; i < exact_grad_.size(); ++i)
				exact_grad_[i].clear();
			is_all_ = false;
			has_exact_ = false;
			has_exact_grad_ = false;
			is_time_dept_ = false;
			updated_dirichlet_node_ordering_ = false;
		}
	} // namespace assembler
} // namespace polyfem
