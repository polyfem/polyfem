#include "PressureAssembler.hpp"

#include <polyfem/assembler/Mass.hpp>
#include <polyfem/utils/BoundarySampler.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include <ipc/utils/eigen_ext.hpp>
#include <polysolve/linear/Solver.hpp>

#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/io/Evaluator.hpp>

#include <algorithm>
#include <map>

namespace polyfem
{
	using namespace polysolve;
	using namespace mesh;
	using namespace quadrature;
	using namespace utils;

	namespace assembler
	{
		namespace
		{
			class LocalThreadScalarStorage
			{
			public:
				double val;

				LocalThreadScalarStorage()
				{
					val = 0;
				}
			};

			class LocalThreadVecStorage
			{
			public:
				Eigen::MatrixXd vec;

				LocalThreadVecStorage(const int size)
				{
					vec.resize(size, 1);
					vec.setZero();
				}
			};

			class LocalThreadMatStorage
			{
			public:
				std::vector<Eigen::Triplet<double>> entries;
			};

			Eigen::Matrix3d wedge_product(const Eigen::Vector3d &a, const Eigen::Vector3d &b)
			{
				return a * b.transpose() - b * a.transpose();
			}

			void g_dual(const Eigen::Vector3d &g1, const Eigen::Vector3d &g2, Eigen::Vector3d &g1_up, Eigen::Vector3d &g2_up)
			{
				g1_up = (wedge_product(g1, g2) * g2) / (g1.dot(wedge_product(g1, g2) * g2));
				g2_up = (wedge_product(g2, g1) * g1) / (g2.dot(wedge_product(g2, g1) * g1));
			}

			/// Size of a boundary primitive over the size of its reference primitive (unit segment,
			/// unit right triangle or unit square): the factor in the weights of the BoundarySampler.
			double weight_scaling(const Mesh &mesh, const int primitive_id)
			{
				if (!mesh.is_volume())
					return mesh.edge_length(primitive_id);
				return mesh.n_face_vertices(primitive_id) == 3 ? 2 * mesh.tri_area(primitive_id) : mesh.quad_area(primitive_id);
			}

			/// Corners of the i-th primitive of lb in the reference element, in cyclic order
			Eigen::MatrixXd reference_corners(const LocalBoundary &lb, const int i)
			{
				switch (lb.type())
				{
				case BoundaryType::TRI_LINE:
					return BoundarySampler::tri_local_node_coordinates_from_edge(lb[i]);
				case BoundaryType::QUAD_LINE:
					return BoundarySampler::quad_local_node_coordinates_from_edge(lb[i]);
				case BoundaryType::TRI:
					return BoundarySampler::tet_local_node_coordinates_from_face(lb[i]);
				case BoundaryType::QUAD:
					return BoundarySampler::hex_local_node_coordinates_from_face(lb[i]);
				case BoundaryType::PRISM:
					return BoundarySampler::prism_local_node_coordinates_from_face(lb[i]);
				case BoundaryType::PYRAMID:
					return BoundarySampler::pyramid_local_node_coordinates_from_face(lb[i]);
				default:
					log_and_throw_error("pressure_boundary and pressure_cavity do not support polygonal or polyhedral elements.");
				}
			}

			/// Tangents of the i-th primitive of lb in the reference element, one per column: the edge in
			/// 2D, two sides of the triangle or parallelogram in 3D. The normal computed from them (their
			/// cross product, or the edge turned by 90 degrees) points out of the element.
			Eigen::MatrixXd reference_tangents(const LocalBoundary &lb, const int i)
			{
				const Eigen::MatrixXd corners = reference_corners(lb, i);
				if (corners.cols() == 2)
					return (corners.row(0) - corners.row(1)).transpose();

				Eigen::Vector3d t1 = (corners.row(0) - corners.row(1)).transpose();
				const Eigen::Vector3d t2 = (corners.row(0) - corners.row(corners.rows() - 1)).transpose();
				// this point is inside of all reference elements
				const Eigen::Vector3d interior = Eigen::Vector3d::Constant(0.2);
				if (t1.cross(t2).dot(corners.row(0).transpose() - interior) < 0)
					t1 *= -1;

				Eigen::MatrixXd tangents(3, 2);
				tangents << t1, t2;
				return tangents;
			}

			bool are_nodes_fixed(const std::set<int> &nodes, const std::set<int> &fixed_dofs, const int dim)
			{
				for (const int node : nodes)
					for (int d = 0; d < dim; ++d)
						if (fixed_dofs.count(node * dim + d) == 0)
							return false;
				return true;
			}

			/// Positive semidefinite part of sign * hessian, multiplied by sign. The non-symmetric parts of
			/// neighboring faces cancel each other, so only the symmetric part is used.
			Eigen::MatrixXd project_with_sign(const Eigen::MatrixXd &hessian, const int sign)
			{
				const Eigen::MatrixXd symmetric = 0.5 * sign * (hessian + hessian.transpose());
				return sign * ipc::project_to_psd(symmetric);
			}
		} // namespace

		double PressureAssembler::compute_volume(
			const Eigen::MatrixXd &displacement,
			const std::vector<mesh::LocalBoundary> &local_boundary,
			const QuadratureOrders &resolution,
			const double t,
			const bool multiply_pressure) const
		{
			double res = 0;

			auto storage = utils::create_thread_storage(LocalThreadScalarStorage());

			utils::maybe_parallel_for(local_boundary.size(), [&](int start, int end, int thread_id) {
				LocalThreadScalarStorage &local_storage = utils::get_local_thread_storage(storage, thread_id);

				Eigen::MatrixXd pressure_vals, g_3;
				ElementAssemblyValues vals;
				Eigen::MatrixXd points, uv, normals, deform_mat, trafo;
				Eigen::VectorXd weights;
				Eigen::VectorXi global_primitive_ids;
				for (int lb_id = start; lb_id < end; ++lb_id)
				{
					const auto &lb = local_boundary[lb_id];
					const int e = lb.element_id();
					const basis::ElementBases &gbs = gbases_[e];
					const basis::ElementBases &bs = bases_[e];

					for (int i = 0; i < lb.size(); ++i)
					{
						const int primitive_global_id = lb.global_primitive_id(i);
						const auto nodes = bs.local_nodes_for_primitive(primitive_global_id, mesh_);

						bool has_samples = utils::BoundarySampler::boundary_quadrature(lb, resolution, mesh_, i, false, uv, points, normals, weights);
						weights /= weight_scaling(mesh_, primitive_global_id);
						const Eigen::MatrixXd tangents = reference_tangents(lb, i);
						g_3.setZero(normals.rows(), normals.cols());

						if (!has_samples)
							continue;

						global_primitive_ids.setConstant(weights.size(), primitive_global_id);

						vals.compute(e, mesh_.is_volume(), points, bs, gbs);

						for (int n = 0; n < vals.jac_it.size(); ++n)
						{
							trafo = vals.jac_it[n].inverse();

							if (displacement.size() > 0)
							{
								assert(size_ == 2 || size_ == 3);
								deform_mat.resize(size_, size_);
								deform_mat.setZero();
								for (const auto &b : vals.basis_values)
								{
									for (const auto &g : b.global)
									{
										for (int d = 0; d < size_; ++d)
										{
											deform_mat.row(d) += g.val * displacement(g.index * size_ + d) * b.grad.row(n);
										}
									}
								}

								trafo += deform_mat;
							}

							normals.row(n) = normals.row(n) * trafo.inverse();
							normals.row(n).normalize();

							if (mesh_.is_volume())
							{
								const Eigen::Vector3d g1 = trafo * tangents.col(0);
								const Eigen::Vector3d g2 = trafo * tangents.col(1);
								g_3.row(n) = g1.cross(g2).transpose();
							}
							else
							{
								const Eigen::Vector2d g1 = trafo * tangents.col(0);
								g_3(n, 0) = -g1(1);
								g_3(n, 1) = g1(0);
							}
						}

						if (multiply_pressure)
							problem_.pressure_bc(mesh_, global_primitive_ids, uv, vals.val, normals, t, pressure_vals);
						else
							pressure_vals = Eigen::MatrixXd::Ones(weights.size(), 1);

						Eigen::MatrixXd u, grad_u;
						if (displacement.size() > 0)
							io::Evaluator::interpolate_at_local_vals(mesh_, problem_.is_scalar(), bases_, gbases_, e, points, displacement, u, grad_u);
						else
							u.setZero(weights.size(), size_);
						u += vals.val;

						for (long p = 0; p < weights.size(); ++p)
							for (int d = 0; d < size_; ++d)
								local_storage.val += pressure_vals(p) * g_3(p, d) * u(p, d) * weights(p);
					}
				}
			});

			for (const LocalThreadScalarStorage &local_storage : storage)
				res += local_storage.val;

			res *= 1. / size_;

			return res;
		}

		void PressureAssembler::compute_grad_volume(
			const Eigen::MatrixXd &displacement,
			const std::vector<mesh::LocalBoundary> &local_boundary,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			Eigen::VectorXd &grad,
			const double t,
			const bool multiply_pressure) const
		{
			grad.setZero(n_basis_ * size_);

			auto storage = utils::create_thread_storage(LocalThreadVecStorage(grad.size()));

			utils::maybe_parallel_for(local_boundary.size(), [&](int start, int end, int thread_id) {
				LocalThreadVecStorage &local_storage = utils::get_local_thread_storage(storage, thread_id);

				Eigen::MatrixXd pressure_vals, g_3;
				ElementAssemblyValues vals;
				Eigen::MatrixXd points, uv, normals, deform_mat, trafo;
				Eigen::VectorXd weights;
				Eigen::VectorXi global_primitive_ids;
				for (int lb_id = start; lb_id < end; ++lb_id)
				{
					const auto &lb = local_boundary[lb_id];
					const int e = lb.element_id();
					const basis::ElementBases &gbs = gbases_[e];
					const basis::ElementBases &bs = bases_[e];

					for (int i = 0; i < lb.size(); ++i)
					{
						const int primitive_global_id = lb.global_primitive_id(i);
						const auto nodes = bs.local_nodes_for_primitive(primitive_global_id, mesh_);

						bool has_samples = utils::BoundarySampler::boundary_quadrature(lb, resolution, mesh_, i, false, uv, points, normals, weights);
						weights /= weight_scaling(mesh_, primitive_global_id);
						const Eigen::MatrixXd tangents = reference_tangents(lb, i);
						g_3.setZero(normals.rows(), normals.cols());

						if (!has_samples)
							continue;

						global_primitive_ids.setConstant(weights.size(), primitive_global_id);

						vals.compute(e, mesh_.is_volume(), points, bs, gbs);
						for (int n = 0; n < vals.jac_it.size(); ++n)
						{
							trafo = vals.jac_it[n].inverse();

							if (displacement.size() > 0)
							{
								assert(size_ == 2 || size_ == 3);
								deform_mat.resize(size_, size_);
								deform_mat.setZero();
								for (const auto &b : vals.basis_values)
								{
									for (const auto &g : b.global)
									{
										for (int d = 0; d < size_; ++d)
										{
											deform_mat.row(d) += g.val * displacement(g.index * size_ + d) * b.grad.row(n);
										}
									}
								}

								trafo += deform_mat;
							}

							normals.row(n) = normals.row(n) * trafo.inverse();
							normals.row(n).normalize();

							if (mesh_.is_volume())
							{
								const Eigen::Vector3d g1 = trafo * tangents.col(0);
								const Eigen::Vector3d g2 = trafo * tangents.col(1);
								g_3.row(n) = g1.cross(g2).transpose();
							}
							else
							{
								const Eigen::Vector2d g1 = trafo * tangents.col(0);
								g_3(n, 0) = -g1(1);
								g_3(n, 1) = g1(0);
							}
						}

						if (multiply_pressure)
							problem_.pressure_bc(mesh_, global_primitive_ids, uv, vals.val, normals, t, pressure_vals);
						else
							pressure_vals = Eigen::MatrixXd::Ones(weights.size(), 1);

						for (long n = 0; n < nodes.size(); ++n)
						{
							const AssemblyValues &v = vals.basis_values[nodes(n)];
							for (int d = 0; d < size_; ++d)
							{
								for (size_t g = 0; g < v.global.size(); ++g)
								{
									const int g_index = v.global[g].index * size_ + d;
									const bool is_dof_dirichlet = std::find(dirichlet_nodes.begin(), dirichlet_nodes.end(), g_index) != dirichlet_nodes.end();
									if (is_dof_dirichlet)
										continue;

									for (long p = 0; p < weights.size(); ++p)
									{
										local_storage.vec(g_index) += v.global[g].val * pressure_vals(p) * g_3(p, d) * v.val(p) * weights(p);
									}
								}
							}
						}
					}
				}
			});
			for (const LocalThreadVecStorage &local_storage : storage)
				grad += local_storage.vec;
		}

		void PressureAssembler::compute_grad_volume_id(
			const Eigen::MatrixXd &displacement,
			const int boundary_id,
			const std::vector<mesh::LocalBoundary> &local_boundary,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			Eigen::VectorXd &grad,
			const double t,
			const bool multiply_pressure) const
		{
			grad.setZero(n_basis_ * size_);

			auto storage = utils::create_thread_storage(LocalThreadVecStorage(grad.size()));

			utils::maybe_parallel_for(local_boundary.size(), [&](int start, int end, int thread_id) {
				LocalThreadVecStorage &local_storage = utils::get_local_thread_storage(storage, thread_id);

				Eigen::MatrixXd pressure_vals, g_3;
				ElementAssemblyValues vals;
				Eigen::MatrixXd points, uv, normals, deform_mat, trafo;
				Eigen::VectorXd weights;
				Eigen::VectorXi global_primitive_ids;
				for (int lb_id = start; lb_id < end; ++lb_id)
				{
					const auto &lb = local_boundary[lb_id];
					const int e = lb.element_id();
					const basis::ElementBases &gbs = gbases_[e];
					const basis::ElementBases &bs = bases_[e];

					for (int i = 0; i < lb.size(); ++i)
					{
						const int primitive_global_id = lb.global_primitive_id(i);
						const auto nodes = bs.local_nodes_for_primitive(primitive_global_id, mesh_);
						const int curr_boundary_id = mesh_.get_boundary_id(primitive_global_id);

						if (curr_boundary_id != boundary_id)
							continue;

						bool has_samples = utils::BoundarySampler::boundary_quadrature(lb, resolution, mesh_, i, false, uv, points, normals, weights);
						weights /= weight_scaling(mesh_, primitive_global_id);
						const Eigen::MatrixXd tangents = reference_tangents(lb, i);
						g_3.setZero(normals.rows(), normals.cols());

						if (!has_samples)
							continue;

						global_primitive_ids.setConstant(weights.size(), primitive_global_id);

						vals.compute(e, mesh_.is_volume(), points, bs, gbs);
						for (int n = 0; n < vals.jac_it.size(); ++n)
						{
							trafo = vals.jac_it[n].inverse();

							if (displacement.size() > 0)
							{
								assert(size_ == 2 || size_ == 3);
								deform_mat.resize(size_, size_);
								deform_mat.setZero();
								for (const auto &b : vals.basis_values)
								{
									for (const auto &g : b.global)
									{
										for (int d = 0; d < size_; ++d)
										{
											deform_mat.row(d) += g.val * displacement(g.index * size_ + d) * b.grad.row(n);
										}
									}
								}

								trafo += deform_mat;
							}

							normals.row(n) = normals.row(n) * trafo.inverse();
							normals.row(n).normalize();

							if (mesh_.is_volume())
							{
								const Eigen::Vector3d g1 = trafo * tangents.col(0);
								const Eigen::Vector3d g2 = trafo * tangents.col(1);
								g_3.row(n) = g1.cross(g2).transpose();
							}
							else
							{
								const Eigen::Vector2d g1 = trafo * tangents.col(0);
								g_3(n, 0) = -g1(1);
								g_3(n, 1) = g1(0);
							}
						}

						if (multiply_pressure)
							problem_.pressure_bc(mesh_, global_primitive_ids, uv, vals.val, normals, t, pressure_vals);
						else
							pressure_vals = Eigen::MatrixXd::Ones(weights.size(), 1);

						for (long n = 0; n < nodes.size(); ++n)
						{
							const AssemblyValues &v = vals.basis_values[nodes(n)];
							for (int d = 0; d < size_; ++d)
							{
								for (size_t g = 0; g < v.global.size(); ++g)
								{
									const int g_index = v.global[g].index * size_ + d;
									const bool is_dof_dirichlet = std::find(dirichlet_nodes.begin(), dirichlet_nodes.end(), g_index) != dirichlet_nodes.end();
									if (is_dof_dirichlet)
										continue;

									for (long p = 0; p < weights.size(); ++p)
									{
										local_storage.vec(g_index) += v.global[g].val * pressure_vals(p) * g_3(p, d) * v.val(p) * weights(p);
									}
								}
							}
						}
					}
				}
			});
			for (const LocalThreadVecStorage &local_storage : storage)
				grad += local_storage.vec;
		}

		void PressureAssembler::compute_hess_volume_3d(
			const Eigen::MatrixXd &displacement,
			const std::vector<mesh::LocalBoundary> &local_boundary,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			StiffnessMatrix &hess,
			const double t,
			const bool multiply_pressure,
			const int psd_sign) const
		{
			hess.resize(n_basis_ * size_, n_basis_ * size_);

			auto storage = create_thread_storage(LocalThreadMatStorage());

			utils::maybe_parallel_for(local_boundary.size(), [&](int start, int end, int thread_id) {
				LocalThreadMatStorage &local_storage = utils::get_local_thread_storage(storage, thread_id);

				Eigen::MatrixXd pressure_vals, g_1, g_2, g_3, local_hessian;
				ElementAssemblyValues vals;
				Eigen::MatrixXd points, uv, normals, deform_mat, trafo;
				Eigen::VectorXd weights;
				Eigen::VectorXi global_primitive_ids;
				for (int lb_id = start; lb_id < end; ++lb_id)
				{
					const auto &lb = local_boundary[lb_id];
					const int e = lb.element_id();
					const basis::ElementBases &gbs = gbases_[e];
					const basis::ElementBases &bs = bases_[e];

					for (int i = 0; i < lb.size(); ++i)
					{
						const int primitive_global_id = lb.global_primitive_id(i);
						const auto nodes = bs.local_nodes_for_primitive(primitive_global_id, mesh_);

						bool has_samples = utils::BoundarySampler::boundary_quadrature(lb, resolution, mesh_, i, false, uv, points, normals, weights);
						assert(mesh_.is_volume());
						weights /= weight_scaling(mesh_, primitive_global_id);
						g_1.setZero(normals.rows(), normals.cols());
						g_2.setZero(normals.rows(), normals.cols());
						g_3.setZero(normals.rows(), normals.cols());
						const Eigen::MatrixXd tangents = reference_tangents(lb, i);

						if (!has_samples)
							continue;

						global_primitive_ids.setConstant(weights.size(), primitive_global_id);

						vals.compute(e, mesh_.is_volume(), points, bs, gbs);
						for (int n = 0; n < vals.jac_it.size(); ++n)
						{
							trafo = vals.jac_it[n].inverse();

							if (displacement.size() > 0)
							{
								assert(size_ == 3);
								deform_mat.resize(size_, size_);
								deform_mat.setZero();
								for (const auto &b : vals.basis_values)
								{
									for (const auto &g : b.global)
									{
										for (int d = 0; d < size_; ++d)
										{
											deform_mat.row(d) += g.val * displacement(g.index * size_ + d) * b.grad.row(n);
										}
									}
								}

								trafo += deform_mat;
							}

							normals.row(n) = normals.row(n) * trafo.inverse();
							normals.row(n).normalize();

							const Eigen::Vector3d g1 = trafo * tangents.col(0);
							const Eigen::Vector3d g2 = trafo * tangents.col(1);
							g_1.row(n) = g1.transpose();
							g_2.row(n) = g2.transpose();
							g_3.row(n) = g1.cross(g2).transpose();
						}

						if (multiply_pressure)
							problem_.pressure_bc(mesh_, global_primitive_ids, uv, vals.val, normals, t, pressure_vals);
						else
							pressure_vals = Eigen::MatrixXd::Ones(weights.size(), 1);

						local_hessian.setZero(vals.basis_values.size() * size_, vals.basis_values.size() * size_);

						for (long p = 0; p < weights.size(); ++p)
						{
							Eigen::Vector3d g_up_1, g_up_2;
							g_dual(g_1.row(p).transpose(), g_2.row(p).transpose(), g_up_1, g_up_2);
							std::vector<Eigen::MatrixXd> g_3_wedge_g_up = {wedge_product(g_3.row(p), g_up_1), wedge_product(g_3.row(p), g_up_2)};

							for (long ni = 0; ni < nodes.size(); ++ni)
							{
								const AssemblyValues &vi = vals.basis_values[nodes(ni)];
								for (int di = 0; di < size_; ++di)
								{
									Eigen::MatrixXd grad_phi_i;
									grad_phi_i.setZero(3, 3);
									grad_phi_i.row(di) = vi.grad.row(p);

									for (long nj = 0; nj < nodes.size(); ++nj)
									{
										const AssemblyValues &vj = vals.basis_values[nodes(nj)];
										for (int dj = 0; dj < size_; ++dj)
										{
											Eigen::MatrixXd grad_phi_j;
											grad_phi_j.setZero(3, 3);
											grad_phi_j.row(dj) = vj.grad.row(p);

											double value = 0;
											for (int alpha = 0; alpha < size_ - 1; ++alpha)
											{
												auto a = vj.val(p) * g_3_wedge_g_up[alpha].row(di) * (grad_phi_i * tangents.col(alpha));
												auto b = (g_3_wedge_g_up[alpha] * (grad_phi_j * tangents.col(alpha))).row(di) * vi.val(p);
												value += pressure_vals(p) * (a(0) + b(0)) * weights(p);
											}
											local_hessian(nodes(ni) * size_ + di, nodes(nj) * size_ + dj) += value;
										}
									}
								}
							}
						}

						if (psd_sign != 0)
							local_hessian = project_with_sign(local_hessian, psd_sign);

						for (long ni = 0; ni < nodes.size(); ++ni)
						{
							const AssemblyValues &vi = vals.basis_values[nodes(ni)];
							for (const auto &gi : vi.global)
							{
								for (int di = 0; di < size_; ++di)
								{
									const int gi_index = gi.index * size_ + di;
									const bool is_dof_i_dirichlet = std::find(dirichlet_nodes.begin(), dirichlet_nodes.end(), gi_index) != dirichlet_nodes.end();
									if (is_dof_i_dirichlet)
										continue;

									for (long nj = 0; nj < nodes.size(); ++nj)
									{
										const AssemblyValues &vj = vals.basis_values[nodes(nj)];
										for (const auto &gj : vj.global)
										{
											for (int dj = 0; dj < size_; ++dj)
											{
												const int gj_index = gj.index * size_ + dj;
												const bool is_dof_j_dirichlet = std::find(dirichlet_nodes.begin(), dirichlet_nodes.end(), gj_index) != dirichlet_nodes.end();
												if (is_dof_j_dirichlet)
													continue;

												local_storage.entries.emplace_back(gi_index, gj_index, gi.val * gj.val * local_hessian(nodes(ni) * size_ + di, nodes(nj) * size_ + dj));
											}
										}
									}
								}
							}
						}
					}
				}
			});

			std::vector<Eigen::Triplet<double>> all_entries;
			// Serially merge local storages
			for (LocalThreadMatStorage &local_storage : storage)
			{
				all_entries.insert(all_entries.end(), local_storage.entries.begin(), local_storage.entries.end());
			}

			hess.setFromTriplets(all_entries.begin(), all_entries.end());
		}

		void PressureAssembler::compute_hess_volume_2d(
			const Eigen::MatrixXd &displacement,
			const std::vector<mesh::LocalBoundary> &local_boundary,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			StiffnessMatrix &hess,
			const double t,
			const bool multiply_pressure,
			const int psd_sign) const
		{
			hess.resize(n_basis_ * size_, n_basis_ * size_);

			auto storage = create_thread_storage(LocalThreadMatStorage());

			utils::maybe_parallel_for(local_boundary.size(), [&](int start, int end, int thread_id) {
				LocalThreadMatStorage &local_storage = utils::get_local_thread_storage(storage, thread_id);

				Eigen::MatrixXd pressure_vals, g_3_grad, local_hessian;
				ElementAssemblyValues vals;
				Eigen::MatrixXd points, uv, normals, deform_mat, trafo;
				Eigen::VectorXd weights;
				Eigen::VectorXi global_primitive_ids;
				for (int lb_id = start; lb_id < end; ++lb_id)
				{
					const auto &lb = local_boundary[lb_id];
					const int e = lb.element_id();
					const basis::ElementBases &gbs = gbases_[e];
					const basis::ElementBases &bs = bases_[e];

					for (int i = 0; i < lb.size(); ++i)
					{
						const int primitive_global_id = lb.global_primitive_id(i);
						const auto nodes = bs.local_nodes_for_primitive(primitive_global_id, mesh_);

						bool has_samples = utils::BoundarySampler::boundary_quadrature(lb, resolution, mesh_, i, false, uv, points, normals, weights);
						if (!has_samples)
							continue;

						assert(!mesh_.is_volume());
						weights /= weight_scaling(mesh_, primitive_global_id);
						const Eigen::VectorXd tangent = reference_tangents(lb, i);

						global_primitive_ids.setConstant(weights.size(), primitive_global_id);

						vals.compute(e, mesh_.is_volume(), points, bs, gbs);
						g_3_grad.setZero(normals.rows(), size_ * vals.basis_values.size() * size_);

						for (int n = 0; n < vals.jac_it.size(); ++n)
						{
							trafo = vals.jac_it[n].inverse();

							if (displacement.size() > 0)
							{
								assert(size_ == 2);
								deform_mat.resize(size_, size_);
								deform_mat.setZero();
								for (const auto &b : vals.basis_values)
								{
									for (const auto &g : b.global)
									{
										for (int d = 0; d < size_; ++d)
										{
											deform_mat.row(d) += g.val * displacement(g.index * size_ + d) * b.grad.row(n);
										}
									}
								}

								trafo += deform_mat;
							}

							normals.row(n) = normals.row(n) * trafo.inverse();
							normals.row(n).normalize();

							if (mesh_.is_volume())
								assert(false);
							else
							{
								Eigen::MatrixXd g_3_grad_local(size_, vals.basis_values.size() * size_);
								g_3_grad_local.setZero();
								int b_count = 0;
								for (const auto &b : vals.basis_values)
								{
									for (int d = 0; d < size_; ++d)
										for (int k = 0; k < size_; ++k)
											g_3_grad_local(1 - d, b_count * size_ + d) += b.grad(n, k) * tangent(k);
									++b_count;
								}
								g_3_grad_local.row(0) *= -1;

								for (int k = 0; k < size_; ++k)
									for (int l = 0; l < vals.basis_values.size() * size_; ++l)
										g_3_grad(n, k * (vals.basis_values.size() * size_) + l) = g_3_grad_local(k, l);
							}
						}

						if (multiply_pressure)
							problem_.pressure_bc(mesh_, global_primitive_ids, uv, vals.val, normals, t, pressure_vals);
						else
							pressure_vals = Eigen::MatrixXd::Ones(weights.size(), 1);

						local_hessian.setZero(vals.basis_values.size() * size_, vals.basis_values.size() * size_);

						for (long p = 0; p < weights.size(); ++p)
						{
							for (long ni = 0; ni < nodes.size(); ++ni)
							{
								const AssemblyValues &vi = vals.basis_values[nodes(ni)];
								for (int di = 0; di < size_; ++di)
								{
									for (long nj = 0; nj < nodes.size(); ++nj)
									{
										const AssemblyValues &vj = vals.basis_values[nodes(nj)];
										for (int dj = 0; dj < size_; ++dj)
										{
											double value = pressure_vals(p) * g_3_grad(p, (di * vals.basis_values.size() * size_) + nodes(nj) * size_ + dj) * vi.val(p) * weights(p);
											local_hessian(nodes(ni) * size_ + di, nodes(nj) * size_ + dj) += value;
										}
									}
								}
							}
						}

						if (psd_sign != 0)
							local_hessian = project_with_sign(local_hessian, psd_sign);

						for (long ni = 0; ni < nodes.size(); ++ni)
						{
							const AssemblyValues &vi = vals.basis_values[nodes(ni)];
							for (const auto &gi : vi.global)
							{
								for (int di = 0; di < size_; ++di)
								{
									const int gi_index = gi.index * size_ + di;
									const bool is_dof_i_dirichlet = std::find(dirichlet_nodes.begin(), dirichlet_nodes.end(), gi_index) != dirichlet_nodes.end();
									if (is_dof_i_dirichlet)
										continue;

									for (long nj = 0; nj < nodes.size(); ++nj)
									{
										const AssemblyValues &vj = vals.basis_values[nodes(nj)];
										for (const auto &gj : vj.global)
										{
											for (int dj = 0; dj < size_; ++dj)
											{
												const int gj_index = gj.index * size_ + dj;
												const bool is_dof_j_dirichlet = std::find(dirichlet_nodes.begin(), dirichlet_nodes.end(), gj_index) != dirichlet_nodes.end();
												if (is_dof_j_dirichlet)
													continue;

												local_storage.entries.emplace_back(gi_index, gj_index, gi.val * gj.val * local_hessian(nodes(ni) * size_ + di, nodes(nj) * size_ + dj));
											}
										}
									}
								}
							}
						}
					}
				}
			});

			std::vector<Eigen::Triplet<double>> all_entries;
			// Serially merge local storages
			for (LocalThreadMatStorage &local_storage : storage)
			{
				all_entries.insert(all_entries.end(), local_storage.entries.begin(), local_storage.entries.end());
			}

			hess.setFromTriplets(all_entries.begin(), all_entries.end());
		}

		std::vector<std::set<int>> PressureAssembler::rim_nodes(const mesh::LocalBoundary &lb, const int i) const
		{
			// On an edge any point is good that is not a node of some order. The points are not at the
			// corners, because the apex of a pyramid is singular.
			const Eigen::MatrixXd corners = reference_corners(lb, i);
			Eigen::MatrixXd points = corners;
			if (corners.cols() == 3)
				for (int k = 0; k < corners.rows(); ++k)
					points.row(k) = 0.7 * corners.row(k) + 0.3 * corners.row((k + 1) % corners.rows());

			std::vector<AssemblyValues> values;
			const basis::ElementBases &bs = bases_[lb.element_id()];
			bs.evaluate_bases(points, values);

			std::vector<std::set<int>> rims(points.rows());
			for (int k = 0; k < points.rows(); ++k)
				for (size_t b = 0; b < bs.bases.size(); ++b)
					if (std::abs(values[b].val(k)) > 1e-10)
						for (const auto &g : bs.bases[b].global())
							rims[k].insert(g.index);
			return rims;
		}

		bool PressureAssembler::is_closed_or_boundary_fixed(
			const std::vector<mesh::LocalBoundary> &local_boundary,
			const std::vector<int> &dirichlet_nodes) const
		{
			// The two sides of an edge with hanging nodes have different nodes
			if (local_boundary.empty() || !mesh_.is_conforming())
				return true;

			// The rims that belong to an odd number of primitives are not closed
			std::set<std::set<int>> open_rims;
			for (const mesh::LocalBoundary &lb : local_boundary)
				for (int i = 0; i < lb.size(); ++i)
					for (const std::set<int> &rim : rim_nodes(lb, i))
						if (!open_rims.insert(rim).second)
							open_rims.erase(rim);

			const std::set<int> fixed_dofs(dirichlet_nodes.begin(), dirichlet_nodes.end());
			return std::all_of(open_rims.begin(), open_rims.end(), [&](const std::set<int> &rim) {
				return are_nodes_fixed(rim, fixed_dofs, size_);
			});
		}

		bool PressureAssembler::has_potential(
			const std::vector<mesh::LocalBoundary> &local_pressure_boundary,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			const double t) const
		{
			if (local_pressure_boundary.empty())
				return true;

			const std::set<int> fixed_dofs(dirichlet_nodes.begin(), dirichlet_nodes.end());
			const auto differ = [](const double a, const double b) {
				return std::abs(a - b) > 1e-10 * std::max(std::abs(a), std::abs(b));
			};

			std::map<std::set<int>, double> rim_pressure;
			ElementAssemblyValues vals;
			Eigen::MatrixXd uv, points, normals, pressure_vals;
			Eigen::VectorXd weights;
			Eigen::VectorXi global_primitive_ids;
			for (const mesh::LocalBoundary &lb : local_pressure_boundary)
			{
				const int e = lb.element_id();
				for (int i = 0; i < lb.size(); ++i)
				{
					if (!utils::BoundarySampler::boundary_quadrature(lb, resolution, mesh_, i, false, uv, points, normals, weights))
						continue;
					global_primitive_ids.setConstant(weights.size(), lb.global_primitive_id(i));
					vals.compute(e, mesh_.is_volume(), points, bases_[e], gbases_[e]);
					problem_.pressure_bc(mesh_, global_primitive_ids, uv, vals.val, normals, t, pressure_vals);

					const double pressure = pressure_vals(0);
					if (differ(pressure_vals.minCoeff(), pressure_vals.maxCoeff()))
						return false;
					for (const std::set<int> &rim : rim_nodes(lb, i))
					{
						const auto [it, inserted] = rim_pressure.emplace(rim, pressure);
						if (!inserted && differ(it->second, pressure) && !are_nodes_fixed(rim, fixed_dofs, size_))
							return false;
					}
				}
			}
			return true;
		}

		PressureAssembler::PressureAssembler(const Assembler &assembler, const Mesh &mesh, const Obstacle &obstacle,
											 const std::vector<mesh::LocalBoundary> &local_pressure_boundary,
											 const std::unordered_map<int, std::vector<mesh::LocalBoundary>> &local_pressure_cavity,
											 const std::vector<int> &dirichlet_nodes,
											 const int n_basis, const int size,
											 const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases,
											 const Problem &problem,
											 const double atmospheric_pressure)
			: assembler_(assembler),
			  mesh_(mesh),
			  obstacle_(obstacle),
			  n_basis_(n_basis),
			  size_(size),
			  bases_(bases),
			  gbases_(gbases),
			  problem_(problem)
		{
			// TODO: fix me hardcoded resolution
			const QuadratureOrders resolution{{5, 5}};
			for (const auto &v : local_pressure_cavity)
				starting_volumes_[v.first] = compute_volume(Eigen::VectorXd(), v.second, resolution, 0, false);

			if (!is_closed_or_boundary_fixed(local_pressure_boundary, dirichlet_nodes))
				logger().error("Pressure boundary condition must be applied to a closed volume or have dirichlet fixed boundary.");

			for (const auto &b : local_pressure_cavity)
				if (!is_closed_or_boundary_fixed(b.second, dirichlet_nodes))
					logger().error("Pressure cavity boundary condition must be applied to a closed volume or have dirichlet fixed boundary.");

			cavity_thermodynamics_ = std::make_unique<AdiabaticProcess>(atmospheric_pressure);
			// cavity_thermodynamics_ = std::make_unique<IsothermalProcess>(atmospheric_pressure);
		}

		double PressureAssembler::compute_cavity_energy(
			const Eigen::MatrixXd &displacement,
			const std::unordered_map<int, std::vector<mesh::LocalBoundary>> &local_pressure_cavity,
			const QuadratureOrders &resolution,
			const double t) const
		{
			double energy_ = 0;
			for (const auto &v : local_pressure_cavity)
			{
				const double start_pressure = problem_.pressure_cavity_bc(v.first, t);
				const double start_volume = starting_volumes_.at(v.first);
				const double curr_volume = compute_volume(displacement, v.second, resolution, t, false);

				energy_ += cavity_thermodynamics_->energy(-start_pressure, -start_volume, -curr_volume);
			}
			return energy_;
		}

		void PressureAssembler::compute_cavity_energy_grad(
			const Eigen::MatrixXd &displacement,
			const std::unordered_map<int, std::vector<mesh::LocalBoundary>> &local_pressure_cavity,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			const double t,
			Eigen::VectorXd &grad) const
		{
			grad.setZero(displacement.size());
			for (const auto &v : local_pressure_cavity)
			{
				double start_pressure = problem_.pressure_cavity_bc(v.first, t);
				double start_volume = starting_volumes_.at(v.first);
				double curr_volume = compute_volume(displacement, v.second, resolution, t, false);
				Eigen::VectorXd g;

				compute_grad_volume(displacement, v.second, dirichlet_nodes, resolution, g, t, false);

				double p = -cavity_thermodynamics_->pressure(
					-start_pressure, -start_volume, -curr_volume);

				grad += p * g;
			}
		}

		void PressureAssembler::compute_cavity_energy_hess(
			const Eigen::MatrixXd &displacement,
			const std::unordered_map<int, std::vector<mesh::LocalBoundary>> &local_pressure_cavity,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			const double t,
			const bool project_to_psd,
			StiffnessMatrix &hess) const
		{
			hess.resize(displacement.size(), displacement.size());
			for (const auto &v : local_pressure_cavity)
			{
				double start_pressure = problem_.pressure_cavity_bc(v.first, t);
				double start_volume = starting_volumes_.at(v.first);
				double curr_volume = compute_volume(displacement, v.second, resolution, t, false);
				Eigen::VectorXd g;
				StiffnessMatrix h;

				double p = -cavity_thermodynamics_->pressure(
					-start_pressure, -start_volume, -curr_volume);
				double dp_dv = cavity_thermodynamics_->first_derivative(
					-start_pressure, -start_volume, -curr_volume);

				// The form subtracts this Hessian, so -p * h has to be positive semidefinite
				const int psd_sign = project_to_psd ? (p > 0 ? -1 : 1) : 0;
				compute_grad_volume(displacement, v.second, dirichlet_nodes, resolution, g, t, false);
				if (size_ == 2)
					compute_hess_volume_2d(displacement, v.second, dirichlet_nodes, resolution, h, t, false, psd_sign);
				else if (size_ == 3)
					compute_hess_volume_3d(displacement, v.second, dirichlet_nodes, resolution, h, t, false, psd_sign);

				hess += p * h;

				// Subtracting this term is positive semidefinite, since the pressure of a gas decreases with
				// the volume. g is nonzero only on the surface of the cavity.
				using SparseVector = Eigen::SparseVector<double, Eigen::ColMajor, StiffnessMatrix::StorageIndex>;
				const SparseVector sparse_g = g.sparseView();
				hess += dp_dv * StiffnessMatrix(sparse_g * sparse_g.transpose());
			}
		}

		double PressureAssembler::compute_energy(
			const Eigen::MatrixXd &displacement,
			const std::vector<mesh::LocalBoundary> &local_pressure_boundary,
			const QuadratureOrders &resolution,
			const double t) const
		{
			return compute_volume(displacement, local_pressure_boundary, resolution, t, true);
		}

		void PressureAssembler::compute_energy_grad(
			const Eigen::MatrixXd &displacement,
			const std::vector<mesh::LocalBoundary> &local_pressure_boundary,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			const double t,
			Eigen::VectorXd &grad) const
		{
			compute_grad_volume(displacement, local_pressure_boundary, dirichlet_nodes, resolution, grad, t, true);
		}

		void PressureAssembler::compute_energy_hess(
			const Eigen::MatrixXd &displacement,
			const std::vector<mesh::LocalBoundary> &local_pressure_boundary,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			const double t,
			const bool project_to_psd,
			StiffnessMatrix &hess) const
		{
			const int psd_sign = project_to_psd ? -1 : 0; // the form subtracts this Hessian
			if (size_ == 2)
				compute_hess_volume_2d(displacement, local_pressure_boundary, dirichlet_nodes, resolution, hess, t, true, psd_sign);
			else if (size_ == 3)
				compute_hess_volume_3d(displacement, local_pressure_boundary, dirichlet_nodes, resolution, hess, t, true, psd_sign);
		}

		void PressureAssembler::compute_force_jacobian(
			const Eigen::MatrixXd &displacement,
			const std::vector<mesh::LocalBoundary> &local_pressure_boundary,
			const std::vector<int> &dirichlet_nodes,
			const QuadratureOrders &resolution,
			const double t,
			const int n_vertices,
			StiffnessMatrix &hess) const
		{
			compute_energy_hess(displacement, local_pressure_boundary, dirichlet_nodes, resolution, t, false, hess);
		}

	} // namespace assembler
} // namespace polyfem
