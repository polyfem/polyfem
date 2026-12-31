#include "RhsAssembler.hpp"

#include <polyfem/assembler/Mass.hpp>
#include <polyfem/utils/BoundarySampler.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include <ipc/utils/eigen_ext.hpp>
#include <polysolve/linear/Solver.hpp>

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
				ElementAssemblyValues vals;

				LocalThreadScalarStorage()
				{
					val = 0;
				}
			};
		} // namespace

		RhsAssembler::RhsAssembler(const Assembler &assembler, const Mesh &mesh, const MeshNodes *mesh_nodes, const Obstacle *obstacle,
								   const std::vector<int> &dirichlet_nodes, const std::vector<int> &neumann_nodes,
								   const std::vector<RowVectorNd> &dirichlet_nodes_position, const std::vector<RowVectorNd> &neumann_nodes_position,
								   const int n_basis, const int size,
								   const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases, const AssemblyValsCache &ass_vals_cache,
								   const Problem &problem,
								   const io::ResourceIO &resources,
								   const std::string bc_method,
								   const json &solver_params,
								   const int fe_space_id)
			: assembler_(assembler),
			  mesh_(mesh),
			  mesh_nodes_(mesh_nodes),
			  obstacle_(obstacle),
			  n_basis_(n_basis),
			  size_(size),
			  bases_(bases),
			  gbases_(gbases),
			  ass_vals_cache_(ass_vals_cache),
			  problem_(problem),
			  resources_(resources),
			  bc_method_(bc_method),
			  solver_params_(solver_params),
			  fe_space_id_(fe_space_id),
			  dirichlet_nodes_(dirichlet_nodes),
			  dirichlet_nodes_position_(dirichlet_nodes_position),
			  neumann_nodes_(neumann_nodes),
			  neumann_nodes_position_(neumann_nodes_position)
		{
			assert(!ass_vals_cache_.is_initialized() || ass_vals_cache_.is_mass());
			problem_.check_components(size_, fe_space_id_);
		}

		void RhsAssembler::assemble(const Density &density, Eigen::MatrixXd &rhs, const double t) const
		{
			// set size of rhs to the number of basis functions * the dimension of the problem
			rhs = Eigen::MatrixXd::Zero(n_basis_ * size_, 1);
			if (!problem_.is_rhs_zero(fe_space_id_))
			{
				Eigen::MatrixXd rhs_fun;

				const int n_elements = int(bases_.size());
				ElementAssemblyValues scratch;
				for (int e = 0; e < n_elements; ++e)
				{
					const ElementAssemblyValues &vals = ass_vals_cache_.get_or_compute(e, mesh_.is_volume(), bases_[e], gbases_[e], scratch);

					const Quadrature &quadrature = vals.quadrature;

					// compute rhs values in physical space
					problem_.rhs(assembler_, mesh_, vals.element_id, vals.val, t, rhs_fun, fe_space_id_);

					for (int d = 0; d < size_; ++d)
					{
						// rhs_fun.col(d) = rhs_fun.col(d).array() * vals.det.array() * quadrature.weights.array();
						for (int q = 0; q < quadrature.weights.size(); ++q)
						{
							// const double rho = problem_.is_time_dependent() ? density(vals.quadrature.points.row(q), vals.val.row(q), vals.element_id) : 1;
							const double rho = density(vals.quadrature.points.row(q), vals.val.row(q), t, vals.element_id);
							// prepare for integration by weighing rhs by determinant and quadrature weights
							rhs_fun(q, d) *= vals.det(q) * quadrature.weights(q) * rho;
						}
					}

					const int n_loc_bases_ = int(vals.basis_values.size());
					for (int i = 0; i < n_loc_bases_; ++i)
					{
						const AssemblyValues &v = vals.basis_values[i];

						for (int d = 0; d < size_; ++d)
						{
							// integrate rhs function times the given local basis
							const double rhs_value = (rhs_fun.col(d).array() * v.val.array()).sum();
							for (std::size_t ii = 0; ii < v.global.size(); ++ii)
								// add local contribution to the global rhs vector (with some weight for non-conforming bases)
								rhs(v.global[ii].index * size_ + d) += rhs_value * v.global[ii].val;
						}
					}
				}
			}
		}

		void RhsAssembler::initial_solution(Eigen::MatrixXd &sol) const
		{
			time_bc([&](const Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &pts, Eigen::MatrixXd &val) {
				problem_.initial_solution(mesh, global_ids, pts, val, fe_space_id_);
			},
					sol);
		}

		void RhsAssembler::initial_velocity(Eigen::MatrixXd &sol) const
		{
			time_bc([&](const Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &pts, Eigen::MatrixXd &val) {
				problem_.initial_velocity(mesh, global_ids, pts, val, fe_space_id_);
			},
					sol);
		}

		void RhsAssembler::initial_acceleration(Eigen::MatrixXd &sol) const
		{
			time_bc([&](const Mesh &mesh, const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &pts, Eigen::MatrixXd &val) {
				problem_.initial_acceleration(mesh, global_ids, pts, val, fe_space_id_);
			},
					sol);
		}

		void RhsAssembler::time_bc(const std::function<void(const Mesh &, const Eigen::MatrixXi &, const Eigen::MatrixXd &, Eigen::MatrixXd &)> &fun, Eigen::MatrixXd &sol) const
		{
			sol = Eigen::MatrixXd::Zero(n_basis_ * size_, 1);
			Eigen::MatrixXd loc_sol;

			const int n_elements = int(bases_.size());
			ElementAssemblyValues scratch;
			Eigen::MatrixXi ids;

			if (bc_method_ == "sample")
			{
				for (int e = 0; e < n_elements; ++e)
				{
					const basis::ElementBases &bs = bases_[e];
					ids.resize(1, 1);
					ids.setConstant(e);

					for (long i = 0; i < bs.bases.size(); ++i)
					{
						const auto &b = bs.bases[i];
						const auto &glob = b.global();
						// assert(glob.size() == 1);
						for (size_t ii = 0; ii < glob.size(); ++ii)
						{
							fun(mesh_, ids, glob[ii].node, loc_sol);

							// The value at a node does not depend on its weight in this basis.
							for (int d = 0; d < size_; ++d)
							{
								sol(glob[ii].index * size_ + d) = loc_sol(d);
							}
						}
					}
				}
			}
			else
			{

				for (int e = 0; e < n_elements; ++e)
				{
					const ElementAssemblyValues &vals = ass_vals_cache_.get_or_compute(e, mesh_.is_volume(), bases_[e], gbases_[e], scratch);
					ids.resize(vals.val.rows(), 1);
					ids.setConstant(e);

					const Quadrature &quadrature = vals.quadrature;
					// problem_.initial_solution(vals.val, loc_sol);
					fun(mesh_, ids, vals.val, loc_sol);

					for (int d = 0; d < size_; ++d)
						loc_sol.col(d) = loc_sol.col(d).array() * vals.det.array() * quadrature.weights.array();

					const int n_loc_bases_ = int(vals.basis_values.size());
					for (int i = 0; i < n_loc_bases_; ++i)
					{
						const AssemblyValues &v = vals.basis_values[i];

						for (int d = 0; d < size_; ++d)
						{
							const double sol_value = (loc_sol.col(d).array() * v.val.array()).sum();
							for (std::size_t ii = 0; ii < v.global.size(); ++ii)
								sol(v.global[ii].index * size_ + d) += sol_value * v.global[ii].val;
						}
					}
				}

				Eigen::MatrixXd b = sol;
				sol.setZero();

				// b are integrals, their size depends on the size of the elements.
				if (!b.isZero(0))
				{
					assembler::Mass mass_mat_assembler;
					mass_mat_assembler.set_size(assembler_.size());
					mass_mat_assembler.add_multimaterial(0, json({}), Units(), resources_);
					StiffnessMatrix mass;
					const int n_fe_basis = n_basis_ - (obstacle_ ? obstacle_->n_vertices() : 0);
					mass_mat_assembler.assemble(mesh_.is_volume(), n_fe_basis, bases_, gbases_, ass_vals_cache_, 0, mass, true);
					assert(mass.rows() == n_basis_ * size_ - (obstacle_ ? obstacle_->ndof() : 0) && mass.cols() == n_basis_ * size_ - (obstacle_ ? obstacle_->ndof() : 0));

					auto solver = linear::Solver::create(solver_params_, logger());
					logger().info("Solve RHS using {} linear solver", solver->name());
					solver->analyze_pattern(mass, mass.rows());
					solver->factorize(mass);

					for (long i = 0; i < b.cols(); ++i)
					{
						solver->solve(b.block(0, i, mass.rows(), 1), sol.block(0, i, mass.rows(), 1));
					}
					logger().trace("mass matrix error {}", (mass * sol - b).norm());
				}
			}
		}

		void RhsAssembler::lsq_bc(const std::function<void(const Eigen::MatrixXi &, const Eigen::MatrixXd &, const Eigen::MatrixXd &, Eigen::MatrixXd &)> &df,
								  const std::vector<LocalBoundary> &local_boundary,
								  const std::vector<int> &bounday_nodes,
								  const int resolution,
								  Eigen::MatrixXd &rhs) const
		{
			const int n_el = int(bases_.size());

			Eigen::MatrixXd uv, samples, gtmp, rhs_fun;
			Eigen::VectorXi global_primitive_ids;

			const int actual_dim = size_;

			Eigen::Matrix<bool, Eigen::Dynamic, 1> is_boundary(n_basis_);
			is_boundary.setConstant(false);
			int skipped_count = 0;
			for (int b : bounday_nodes)
			{
				int bindex = b / actual_dim;

				if (bindex < is_boundary.size())
					is_boundary[bindex] = true;
				else
					skipped_count++;
			}
			assert(skipped_count <= 1);

			for (int d = 0; d < size_; ++d)
			{
				int index = 0;
				std::vector<int> indices;
				indices.reserve(n_el * 10);
				std::vector<int> tags;
				tags.reserve(n_el * 10);

				long total_size = 0;

				Eigen::VectorXi global_index_to_col(n_basis_);
				global_index_to_col.setConstant(-1);

				std::vector<AssemblyValues> tmp_val;

				for (const auto &lb : local_boundary)
				{
					const int e = lb.element_id();
					bool has_samples = utils::BoundarySampler::sample_boundary(lb, resolution, mesh_, true, uv, samples, global_primitive_ids);

					if (!has_samples)
						continue;

					const basis::ElementBases &bs = bases_[e];
					bs.evaluate_bases(samples, tmp_val);
					const int n_local_bases = int(bs.bases.size());
					assert(global_primitive_ids.size() == samples.rows());

					for (int s = 0; s < samples.rows(); ++s)
					{
						const int tag = mesh_.get_boundary_id(global_primitive_ids(s));
						if (!problem_.all_dimensions_dirichlet(fe_space_id_) && !problem_.is_dimension_dirichet(tag, d, fe_space_id_))
							continue;

						total_size++;

						for (int j = 0; j < n_local_bases; ++j)
						{
							const basis::Basis &b = bs.bases[j];
							const double tmp = tmp_val[j].val(s);

							if (fabs(tmp) < 1e-10)
								continue;

							for (std::size_t ii = 0; ii < b.global().size(); ++ii)
							{
								// pt found
								if (is_boundary[b.global()[ii].index])
								{
									if (global_index_to_col(b.global()[ii].index) == -1)
									{
										global_index_to_col(b.global()[ii].index) = index++;
										indices.push_back(b.global()[ii].index);
										tags.push_back(tag);
										assert(indices.size() == size_t(index));
									}
								}
							}
						}
					}
				}

				Eigen::MatrixXd global_rhs = Eigen::MatrixXd::Zero(total_size, 1);

				const long buffer_size = total_size * long(indices.size());
				std::vector<Eigen::Triplet<double>> entries, entries_t;

				index = 0;

				int global_counter = 0;
				Eigen::MatrixXd mapped;

				for (const auto &lb : local_boundary)
				{
					const int e = lb.element_id();
					bool has_samples = utils::BoundarySampler::sample_boundary(lb, resolution, mesh_, false, uv, samples, global_primitive_ids);

					if (!has_samples)
						continue;

					const basis::ElementBases &bs = bases_[e];
					const basis::ElementBases &gbs = gbases_[e];
					const int n_local_bases = int(bs.bases.size());

					gbs.eval_geom_mapping(samples, mapped);

					bs.evaluate_bases(samples, tmp_val);
					df(global_primitive_ids, uv, mapped, rhs_fun);

					for (int s = 0; s < samples.rows(); ++s)
					{
						const int tag = mesh_.get_boundary_id(global_primitive_ids(s));
						if (!problem_.all_dimensions_dirichlet(fe_space_id_) && !problem_.is_dimension_dirichet(tag, d, fe_space_id_))
							continue;

						for (int j = 0; j < n_local_bases; ++j)
						{
							const basis::Basis &b = bs.bases[j];
							const double tmp = tmp_val[j].val(s);

							for (std::size_t ii = 0; ii < b.global().size(); ++ii)
							{
								auto item = global_index_to_col(b.global()[ii].index);
								if (item != -1)
								{
									entries.push_back(Eigen::Triplet<double>(global_counter, item, tmp * b.global()[ii].val));
									entries_t.push_back(Eigen::Triplet<double>(item, global_counter, tmp * b.global()[ii].val));
								}
							}
						}

						global_rhs(global_counter) = rhs_fun(s, d);
						global_counter++;
					}
				}

				assert(global_counter == total_size);

				if (total_size > 0)
				{
					if (global_rhs.isZero(0))
					{
						for (size_t i = 0; i < indices.size(); ++i)
						{
							const int tag = tags[i];
							if (problem_.all_dimensions_dirichlet(fe_space_id_) || problem_.is_dimension_dirichet(tag, d, fe_space_id_))
								rhs(indices[i] * size_ + d) = 0;
						}
					}
					else
					{
						StiffnessMatrix mat(int(total_size), int(indices.size()));
						mat.setFromTriplets(entries.begin(), entries.end());

						StiffnessMatrix mat_t(int(indices.size()), int(total_size));
						mat_t.setFromTriplets(entries_t.begin(), entries_t.end());

						StiffnessMatrix A = mat_t * mat;
						Eigen::VectorXd b = mat_t * global_rhs;

						Eigen::VectorXd coeffs(b.rows(), 1);
						auto solver = linear::Solver::create(solver_params_, logger());
						logger().info("Solve RHS using {} linear solver", solver->name());
						solver->analyze_pattern(A, A.rows());
						solver->factorize(A);
						coeffs.setZero();
						solver->solve(b, coeffs);

						logger().trace("RHS solve error {}", (A * coeffs - b).norm());

						for (long i = 0; i < coeffs.rows(); ++i)
						{
							const int tag = tags[i];
							if (problem_.all_dimensions_dirichlet(fe_space_id_) || problem_.is_dimension_dirichet(tag, d, fe_space_id_))
								rhs(indices[i] * size_ + d) = coeffs(i);
						}
					}
				}
			}
		}

		void RhsAssembler::sample_bc(const std::function<void(const Eigen::MatrixXi &, const Eigen::MatrixXd &, const Eigen::MatrixXd &, Eigen::MatrixXd &)> &df,
									 const std::vector<LocalBoundary> &local_boundary, const std::vector<int> &bounday_nodes, Eigen::MatrixXd &rhs) const
		{
			const int n_el = int(bases_.size());

			Eigen::MatrixXd rhs_fun;
			Eigen::VectorXi global_primitive_ids(1);
			Eigen::MatrixXd nans(1, 1);
			nans(0) = std::nan("");

#ifndef NDEBUG
			Eigen::Matrix<bool, Eigen::Dynamic, 1> is_boundary(n_basis_);
			is_boundary.setConstant(false);

			const int actual_dim = size_;

			int skipped_count = 0;
			for (int b : bounday_nodes)
			{
				int bindex = b / actual_dim;

				if (bindex < is_boundary.size())
					is_boundary[bindex] = true;
				else
					skipped_count++;
			}
			assert(skipped_count <= 1);
#endif

			for (const auto &lb : local_boundary)
			{
				const int e = lb.element_id();
				const basis::ElementBases &bs = bases_[e];

				for (int i = 0; i < lb.size(); ++i)
				{
					global_primitive_ids(0) = lb.global_primitive_id(i);
					const auto nodes = bs.local_nodes_for_primitive(global_primitive_ids(0), mesh_);
					assert(global_primitive_ids.size() == 1);
					const int tag = mesh_.get_boundary_id(global_primitive_ids(0));

					for (long n = 0; n < nodes.size(); ++n)
					{
						const auto &b = bs.bases[nodes(n)];
						const auto &glob = b.global();

						for (size_t ii = 0; ii < glob.size(); ++ii)
						{
							assert(is_boundary[glob[ii].index]);

							// TODO, missing UV!!!!
							df(global_primitive_ids, nans, glob[ii].node, rhs_fun);

							for (int d = 0; d < size_; ++d)
							{
								if (problem_.all_dimensions_dirichlet(fe_space_id_) || problem_.is_dimension_dirichet(tag, d, fe_space_id_))
								{
									assert(problem_.all_dimensions_dirichlet(fe_space_id_) || std::find(bounday_nodes.begin(), bounday_nodes.end(), glob[ii].index * size_ + d) != bounday_nodes.end());
									rhs(glob[ii].index * size_ + d) = rhs_fun(0, d);
								}
							}
						}
					}
				}
			}
		}

		void RhsAssembler::set_bc(
			const std::function<void(const Eigen::MatrixXi &, const Eigen::MatrixXd &, const Eigen::MatrixXd &, Eigen::MatrixXd &)> &df,
			const std::function<void(const Eigen::MatrixXi &, const Eigen::MatrixXd &, const Eigen::MatrixXd &, const Eigen::MatrixXd &, Eigen::MatrixXd &)> &nf,
			const std::vector<LocalBoundary> &local_boundary,
			const std::vector<int> &bounday_nodes,
			const QuadratureOrders &resolution,
			const std::vector<LocalBoundary> &local_neumann_boundary,
			const Eigen::MatrixXd &displacement,
			const double t,
			Eigen::MatrixXd &rhs) const
		{
			if (bc_method_ == "sample")
				sample_bc(df, local_boundary, bounday_nodes, rhs);
			else
				lsq_bc(df, local_boundary, bounday_nodes, resolution[0], rhs);

			if (bounday_nodes.size() > 0)
			{
				Eigen::MatrixXd tmp_val;
				for (int n = 0; n < dirichlet_nodes_.size(); ++n)
				{
					const auto &n_id = dirichlet_nodes_[n];
					const auto &pt = dirichlet_nodes_position_[n];

					const int tag = mesh_nodes_ ? mesh_nodes_->node_tag(n_id) : -1;
					problem_.dirichlet_nodal_value(mesh_, n_id, tag, pt, t, tmp_val, fe_space_id_);
					assert(tmp_val.size() >= size_);

					for (int d = 0; d < size_; ++d)
					{
						if (!problem_.is_nodal_dimension_dirichlet(n_id, tag, d, fe_space_id_))
							continue;
						const int g_index = n_id * size_ + d;
						rhs(g_index) = tmp_val(d);
					}
				}
			}

			// Neumann
			Eigen::MatrixXd uv, samples, gtmp, rhs_fun, deform_mat, trafo;
			Eigen::VectorXi global_primitive_ids;
			Eigen::MatrixXd points, normals;
			Eigen::VectorXd weights;

			ElementAssemblyValues vals, displacement_vals;

			for (const auto &lb : local_neumann_boundary)
			{
				const int e = lb.element_id();
				const basis::ElementBases &gbs = gbases_[e];
				const basis::ElementBases &bs = bases_[e];

				for (int i = 0; i < lb.size(); ++i)
				{
					const int primitive_global_id = lb.global_primitive_id(i);
					bool has_samples = utils::BoundarySampler::boundary_quadrature(lb, resolution, mesh_, i, false, uv, points, normals, weights);
					global_primitive_ids.setConstant(weights.size(), primitive_global_id);

					vals.compute(e, mesh_.is_volume(), points, bs, gbs);
					utils::BoundarySampler::apply_surface_measure(lb, global_primitive_ids, normals, vals.jac_it, weights);
					if (displacement_bases_ && displacement.size() > 0)
						displacement_vals.compute(e, mesh_.is_volume(), points, (*displacement_bases_)[e], gbs);

					for (int n = 0; n < vals.jac_it.size(); ++n)
					{
						trafo = vals.jac_it[n].inverse();

						// Only a displacement moves the normals, not a scalar solution.
						if (displacement.size() > 0 && size_ == mesh_.dimension())
						{
							deform_mat.resize(size_, size_);
							deform_mat.setZero();
							for (const auto &b : (displacement_bases_ ? displacement_vals : vals).basis_values)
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
					}

					// problem_.neumann_bc(mesh_, global_primitive_ids, vals.val, t, rhs_fun);
					nf(global_primitive_ids, uv, vals.val, normals, rhs_fun);

					// UIState::ui_state().debug_data().add_points(vals.val, Eigen::RowVector3d(0,1,0));

					for (int d = 0; d < size_; ++d)
						rhs_fun.col(d) = rhs_fun.col(d).array() * weights.array();

					const auto nodes = bs.local_nodes_for_primitive(primitive_global_id, mesh_);

					for (long n = 0; n < nodes.size(); ++n)
					{
						// const auto &b = bs.bases[nodes(n)];
						const AssemblyValues &v = vals.basis_values[nodes(n)];
						for (int d = 0; d < size_; ++d)
						{
							const double rhs_value = (rhs_fun.col(d).array() * v.val.array()).sum();

							for (size_t g = 0; g < v.global.size(); ++g)
							{
								const int g_index = v.global[g].index * size_ + d;
								const bool is_neumann = std::find(bounday_nodes.begin(), bounday_nodes.end(), g_index) == bounday_nodes.end();

								if (is_neumann)
								{
									rhs(g_index) += rhs_value * v.global[g].val;
								}
							}
						}
					}
				}
			}

			if (!neumann_nodes_.empty())
			{
				assert(neumann_nodes_.size() == neumann_nodes_position_.size());

				Eigen::MatrixXd tmp_val;
				Eigen::MatrixXd empty_normal;
				for (int n = 0; n < neumann_nodes_.size(); ++n)
				{
					const int n_id = neumann_nodes_[n];
					const RowVectorNd &pt = neumann_nodes_position_[n];

					problem_.neumann_nodal_value(mesh_, n_id, mesh_nodes_ ? mesh_nodes_->node_tag(n_id) : -1, pt, empty_normal, t, tmp_val, fe_space_id_);
					assert(tmp_val.size() >= size_);

					for (int d = 0; d < size_; ++d)
					{
						const int g_index = n_id * size_ + d;
						const bool is_neumann = std::find(bounday_nodes.begin(), bounday_nodes.end(), g_index) == bounday_nodes.end();

						if (is_neumann)
							rhs(g_index) += tmp_val(d);
					}
				}
			}
		}

		void RhsAssembler::set_bc(const std::vector<LocalBoundary> &local_boundary,
								  const std::vector<int> &bounday_nodes,
								  const QuadratureOrders &resolution,
								  const std::vector<LocalBoundary> &local_neumann_boundary,
								  Eigen::MatrixXd &rhs,
								  const Eigen::MatrixXd &displacement,
								  const double t) const
		{
			set_bc(
				[&](const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &uv, const Eigen::MatrixXd &pts, Eigen::MatrixXd &val) {
					problem_.dirichlet_bc(mesh_, global_ids, uv, pts, t, val, fe_space_id_);
				},
				[&](const Eigen::MatrixXi &global_ids, const Eigen::MatrixXd &uv, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &normals, Eigen::MatrixXd &val) {
					problem_.neumann_bc(mesh_, global_ids, uv, pts, normals, t, val, fe_space_id_);
				},
				local_boundary, bounday_nodes, resolution, local_neumann_boundary, displacement, t, rhs);

			if (obstacle_)
				obstacle_->update_displacement(t, rhs);
		}

		void RhsAssembler::compute_energy_grad(const std::vector<LocalBoundary> &local_boundary,
											   const std::vector<int> &bounday_nodes,
											   const Density &density,
											   const QuadratureOrders &resolution,
											   const std::vector<LocalBoundary> &local_neumann_boundary,
											   const Eigen::MatrixXd &final_rhs,
											   const double t,
											   Eigen::MatrixXd &rhs) const
		{
			if (problem_.is_constant_in_time() || !is_rhs_time_dependent(density))
			{
				rhs = final_rhs;
			}
			else
			{
				assemble(density, rhs, t);
				rhs *= -1;

				if (rhs.size() != final_rhs.size())
				{
					const int prev_size = rhs.size();
					rhs.conservativeResize(final_rhs.size(), rhs.cols());
					// Zero initial pressure
					rhs.block(prev_size, 0, final_rhs.size() - prev_size, rhs.cols()).setZero();
					rhs(rhs.size() - 1) = 0;
				}

				assert(rhs.size() == final_rhs.size());
			}
		}

		double RhsAssembler::compute_energy_from_rhs(
			const Eigen::VectorXd &displacement,
			const Eigen::MatrixXd &rhs) const
		{
			const int n_obstacle_vertices = obstacle_ ? obstacle_->n_vertices() : 0;
			const Eigen::Index ndof = (n_basis_ - n_obstacle_vertices) * size_;
			assert(ndof >= 0 && ndof <= displacement.size());
			assert(rhs.cols() == 1 && ndof <= rhs.rows());
			return -displacement.head(ndof).dot(rhs.col(0).head(ndof));
		}

		double RhsAssembler::compute_energy(const Eigen::MatrixXd &displacement,
											const Eigen::MatrixXd &displacement_prev,
											const std::vector<LocalBoundary> &local_neumann_boundary,
											const Density &density,
											const QuadratureOrders &resolution,
											const double t) const
		{

			double res = 0;

			if (!problem_.is_rhs_zero(fe_space_id_))
			{
				auto storage = create_thread_storage(LocalThreadScalarStorage());
				const int n_bases = int(bases_.size());

				maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
					LocalThreadScalarStorage &local_storage = get_local_thread_storage(storage, thread_id);
					VectorNd local_displacement(size_);
					Eigen::MatrixXd forces;

					for (int e = start; e < end; ++e)
					{
						const ElementAssemblyValues &vals = ass_vals_cache_.get_or_compute(e, mesh_.is_volume(), bases_[e], gbases_[e], local_storage.vals);

						const Quadrature &quadrature = vals.quadrature;
						const Eigen::VectorXd da = vals.det.array() * quadrature.weights.array();

						problem_.rhs(assembler_, mesh_, vals.element_id, vals.val, t, forces, fe_space_id_);
						assert(forces.rows() == da.size());
						assert(forces.cols() >= size_);

						for (long p = 0; p < da.size(); ++p)
						{
							local_displacement.setZero();

							for (size_t i = 0; i < vals.basis_values.size(); ++i)
							{
								const auto &bs = vals.basis_values[i];
								assert(bs.val.size() == da.size());
								const double b_val = bs.val(p);

								for (int d = 0; d < size_; ++d)
								{
									for (std::size_t ii = 0; ii < bs.global.size(); ++ii)
									{
										local_displacement(d) += (bs.global[ii].val * b_val) * displacement(bs.global[ii].index * size_ + d);
									}
								}
							}
							// const double rho = problem_.is_time_dependent() ? density(vals.quadrature.points.row(p), vals.val.row(p), vals.element_id) : 1;
							const double rho = density(vals.quadrature.points.row(p), vals.val.row(p), t, vals.element_id);

							for (int d = 0; d < size_; ++d)
							{
								local_storage.val += forces(p, d) * local_displacement(d) * da(p) * rho;
								// res += forces(p, d) * local_displacement(d) * da(p);
							}
						}
					}
				});

				// Serially merge local storages
				for (const LocalThreadScalarStorage &local_storage : storage)
					res += local_storage.val;
			}

			VectorNd local_displacement(size_);
			Eigen::MatrixXd forces;

			ElementAssemblyValues vals;
			// Neumann
			Eigen::MatrixXd points, uv, normals, deform_mat, trafo;
			Eigen::VectorXd weights;
			Eigen::VectorXi global_primitive_ids;
			for (const auto &lb : local_neumann_boundary)
			{
				const int e = lb.element_id();
				const basis::ElementBases &gbs = gbases_[e];
				const basis::ElementBases &bs = bases_[e];

				for (int i = 0; i < lb.size(); ++i)
				{
					const int primitive_global_id = lb.global_primitive_id(i);

					bool has_samples = utils::BoundarySampler::boundary_quadrature(lb, resolution, mesh_, i, false, uv, points, normals, weights);
					global_primitive_ids.setConstant(weights.size(), primitive_global_id);

					if (!has_samples)
						continue;

					const basis::ElementBases &gbs = gbases_[e];
					const basis::ElementBases &bs = bases_[e];

					vals.compute(e, mesh_.is_volume(), points, bs, gbs);
					utils::BoundarySampler::apply_surface_measure(lb, global_primitive_ids, normals, vals.jac_it, weights);

					for (int n = 0; n < vals.jac_it.size(); ++n)
					{
						trafo = vals.jac_it[n].inverse();

						if (displacement_prev.size() > 0 && size_ == mesh_.dimension())
						{
							deform_mat.resize(size_, size_);
							deform_mat.setZero();
							for (const auto &b : vals.basis_values)
							{
								for (const auto &g : b.global)
								{
									for (int d = 0; d < size_; ++d)
									{
										deform_mat.row(d) += g.val * displacement_prev(g.index * size_ + d) * b.grad.row(n);
									}
								}
							}

							trafo += deform_mat;
						}

						normals.row(n) = normals.row(n) * trafo.inverse();
						normals.row(n).normalize();
					}
					problem_.neumann_bc(mesh_, global_primitive_ids, uv, vals.val, normals, t, forces, fe_space_id_);

					// UIState::ui_state().debug_data().add_points(vals.val, Eigen::RowVector3d(1,0,0));

					for (long p = 0; p < weights.size(); ++p)
					{
						local_displacement.setZero();

						for (size_t i = 0; i < vals.basis_values.size(); ++i)
						{
							const auto &vv = vals.basis_values[i];
							assert(vv.val.size() == weights.size());
							const double b_val = vv.val(p);

							for (int d = 0; d < size_; ++d)
							{
								for (std::size_t ii = 0; ii < vv.global.size(); ++ii)
								{
									local_displacement(d) += (vv.global[ii].val * b_val) * displacement(vv.global[ii].index * size_ + d);
								}
							}
						}

						for (int d = 0; d < size_; ++d)
							res -= forces(p, d) * local_displacement(d) * weights(p);
					}
				}
			}

			if (!neumann_nodes_.empty())
			{
				assert(neumann_nodes_.size() == neumann_nodes_position_.size());

				Eigen::MatrixXd nodal_force;
				Eigen::MatrixXd empty_normal;
				for (int n = 0; n < neumann_nodes_.size(); ++n)
				{
					const int n_id = neumann_nodes_[n];
					const RowVectorNd &pt = neumann_nodes_position_[n];

					problem_.neumann_nodal_value(mesh_, n_id, mesh_nodes_ ? mesh_nodes_->node_tag(n_id) : -1, pt, empty_normal, t, nodal_force, fe_space_id_);
					assert(nodal_force.size() >= size_);

					for (int d = 0; d < size_; ++d)
						res -= nodal_force(d) * displacement(n_id * size_ + d);
				}
			}

			return res;
		}

		void RhsAssembler::compute_energy_hess(
			const std::vector<int> &bounday_nodes,
			const QuadratureOrders &resolution,
			const std::vector<mesh::LocalBoundary> &local_neumann_boundary,
			const Eigen::MatrixXd &displacement,
			const double t,
			const bool project_to_psd,
			StiffnessMatrix &hess) const
		{
			hess.resize(n_basis_ * size_, n_basis_ * size_);
			if (displacement.size() == 0)
				return;

			std::vector<Eigen::Triplet<double>> entries, entries_t;

			ElementAssemblyValues vals;
			Eigen::MatrixXd uv, samples, gtmp, rhs_fun, deform_mat, jac_mat, trafo;
			Eigen::VectorXi global_primitive_ids;
			Eigen::MatrixXd points, normals;
			Eigen::VectorXd weights;
			Eigen::MatrixXd local_hessian;

			// There are no loads at the dofs with Dirichlet conditions.
			std::vector<bool> is_dirichlet(hess.rows(), false);
			for (const int dof : bounday_nodes)
				if (dof < is_dirichlet.size())
					is_dirichlet[dof] = true;

			for (const auto &lb : local_neumann_boundary)
			{
				const int e = lb.element_id();
				const basis::ElementBases &gbs = gbases_[e];
				const basis::ElementBases &bs = bases_[e];

				for (int i = 0; i < lb.size(); ++i)
				{
					const int primitive_global_id = lb.global_primitive_id(i);
					if (!problem_.is_boundary_normal_aligned(mesh_.get_boundary_id(primitive_global_id), fe_space_id_))
						continue;

					bool has_samples = utils::BoundarySampler::boundary_quadrature(lb, resolution, mesh_, i, false, uv, points, normals, weights);
					global_primitive_ids.setConstant(weights.size(), primitive_global_id);

					if (!has_samples)
						continue;

					Eigen::MatrixXd reference_normals = normals;

					vals.compute(e, mesh_.is_volume(), points, bs, gbs);
					utils::BoundarySampler::apply_surface_measure(lb, global_primitive_ids, normals, vals.jac_it, weights);

					std::vector<std::vector<Eigen::MatrixXd>> grad_normal;
					for (int n = 0; n < vals.jac_it.size(); ++n)
					{
						trafo = vals.jac_it[n].inverse();

						assert(size_ == 2 || size_ == 3);
						deform_mat.resize(size_, size_);
						deform_mat.setZero();
						jac_mat.resize(size_, vals.basis_values.size());
						int b_idx = 0;
						for (const auto &b : vals.basis_values)
						{
							jac_mat.col(b_idx++) = b.grad.row(n);

							for (const auto &g : b.global)
								for (int d = 0; d < size_; ++d)
									deform_mat.row(d) += g.val * displacement(g.index * size_ + d) * b.grad.row(n);
						}

						trafo += deform_mat;
						trafo = trafo.inverse();

						Eigen::VectorXd displaced_normal = normals.row(n) * trafo;
						normals.row(n) = displaced_normal / displaced_normal.norm();

						std::vector<Eigen::MatrixXd> grad;
						{
							Eigen::MatrixXd vec = -(jac_mat.transpose() * trafo * reference_normals.row(n).transpose());
							// Gradient of the displaced normal computation
							for (int k = 0; k < size_; ++k)
							{
								Eigen::MatrixXd grad_i(jac_mat.rows(), jac_mat.cols());
								grad_i.setZero();
								for (int m = 0; m < jac_mat.rows(); ++m)
									for (int l = 0; l < jac_mat.cols(); ++l)
										grad_i(m, l) = -(reference_normals.row(n) * trafo)(m) * (jac_mat.transpose() * trafo)(l, k);
								grad.push_back(grad_i);
							}
						}

						{
							Eigen::MatrixXd normalization_chain_rule = (normals.row(n).transpose() * normals.row(n));
							normalization_chain_rule = Eigen::MatrixXd::Identity(size_, size_) - normalization_chain_rule;
							normalization_chain_rule /= displaced_normal.norm();

							Eigen::VectorXd vec(size_);
							b_idx = 0;
							for (const auto &b : vals.basis_values)
							{
								for (int d = 0; d < size_; ++d)
								{
									for (int k = 0; k < size_; ++k)
										vec(k) = grad[k](d, b_idx);
									vec = normalization_chain_rule * vec;
									for (int k = 0; k < size_; ++k)
										grad[k](d, b_idx) = vec(k);
								}
								b_idx++;
							}
						}

						grad_normal.push_back(grad);
					}
					Eigen::MatrixXd rhs_fun;
					problem_.neumann_bc(mesh_, global_primitive_ids, uv, vals.val, normals, t, rhs_fun, fe_space_id_);

					const auto nodes = bs.local_nodes_for_primitive(primitive_global_id, mesh_);

					local_hessian.setZero(vals.basis_values.size() * size_, vals.basis_values.size() * size_);

					// Derivative of the load on the basis n with respect to the coefficient of the basis ni.
					for (long n = 0; n < nodes.size(); ++n)
					{
						const AssemblyValues &v = vals.basis_values[nodes(n)];
						for (int d = 0; d < size_; ++d)
						{
							for (long ni = 0; ni < nodes.size(); ++ni)
							{
								for (int di = 0; di < size_; ++di)
								{
									double value = 0;
									for (int q = 0; q < vals.jac_it.size(); ++q)
									{
										const double traction = rhs_fun.row(q).dot(normals.row(q));
										value += grad_normal[q][d](di, nodes(ni)) * traction * weights(q) * v.val(q);
									}
									local_hessian(nodes(n) * size_ + d, nodes(ni) * size_ + di) = value;
								}
							}
						}
					}

					if (project_to_psd)
						local_hessian = ipc::project_to_psd(local_hessian);

					for (long n = 0; n < nodes.size(); ++n)
					{
						const AssemblyValues &v = vals.basis_values[nodes(n)];
						for (int d = 0; d < size_; ++d)
						{
							for (size_t g = 0; g < v.global.size(); ++g)
							{
								const int g_index = v.global[g].index * size_ + d;
								if (is_dirichlet[g_index])
									continue;

								for (long ni = 0; ni < nodes.size(); ++ni)
								{
									const AssemblyValues &vi = vals.basis_values[nodes(ni)];
									for (int di = 0; di < size_; ++di)
									{
										for (size_t gi = 0; gi < vi.global.size(); ++gi)
										{
											const int gi_index = vi.global[gi].index * size_ + di;
											entries.emplace_back(g_index, gi_index, v.global[g].val * vi.global[gi].val * local_hessian(nodes(n) * size_ + d, nodes(ni) * size_ + di));
										}
									}
								}
							}
						}
					}
				}
			}

			hess.setFromTriplets(entries.begin(), entries.end());
		}
	} // namespace assembler
} // namespace polyfem
