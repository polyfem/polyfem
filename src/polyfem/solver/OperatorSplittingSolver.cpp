#include "OperatorSplittingSolver.hpp"
#include <unsupported/Eigen/SparseExtra>

#include <polysolve/linear/FEMSolver.hpp>

namespace polyfem::solver
{
	using namespace assembler;

	void OperatorSplittingSolver::initialize_mesh(const mesh::Mesh &mesh,
												  const int shape, const int n_el,
												  const std::vector<mesh::LocalBoundary> &local_boundary)
	{
		dim = mesh.dimension();
		mesh.bounding_box(min_domain, max_domain);

		const int size = local_boundary.size();
		boundary_elem_id.reserve(size);
		for (int e = 0; e < size; e++)
		{
			boundary_elem_id.push_back(local_boundary[e].element_id());
		}

		T.resize(n_el, shape);
		for (int e = 0; e < n_el; e++)
		{
			for (int i = 0; i < shape; i++)
			{
				T(e, i) = mesh.cell_vertex(e, i);
			}
		}
		V = Eigen::MatrixXd::Zero(mesh.n_vertices(), 3);
		for (int i = 0; i < V.rows(); i++)
		{
			auto p = mesh.point(i);
			for (int d = 0; d < dim; d++)
			{
				V(i, d) = p(d);
			}
			if (dim == 2)
				V(i, 2) = 0;
		}
	}

	void OperatorSplittingSolver::initialize_hashtable(const mesh::Mesh &mesh)
	{
		Eigen::MatrixXd p0, p1, p;
		mesh.get_edges(p0, p1);
		p = p0 - p1;
		double avg_edge_length = p.rowwise().norm().mean();

		long total_cell_num = 1;
		hash_table_cell_num.setZero(dim);
		for (int d = 0; d < dim; d++)
		{
			hash_table_cell_num(d) = std::max(1l, std::lround((max_domain(d) - min_domain(d)) / avg_edge_length)) * 4;
			logger().debug("hash grid in {} dimension: {}", d, hash_table_cell_num(d));
			total_cell_num *= hash_table_cell_num(d);
		}
		hash_table.resize(total_cell_num);
		for (int e = 0; e < T.rows(); e++)
		{
			Eigen::VectorXd min_ = V.row(T(e, 0));
			Eigen::VectorXd max_ = min_;

			for (int i = 1; i < T.cols(); i++)
			{
				Eigen::VectorXd p = V.row(T(e, i));
				min_ = min_.cwiseMin(p);
				max_ = max_.cwiseMax(p);
			}

			Eigen::Matrix<long, Eigen::Dynamic, 1, Eigen::ColMajor, 3, 1> min_int(dim), max_int(dim);

			for (int d = 0; d < dim; d++)
			{
				double temp = hash_table_cell_num(d) / (max_domain(d) - min_domain(d));
				min_int(d) = floor((min_(d) * (1 - 1e-14) - min_domain(d)) * temp);
				max_int(d) = ceil((max_(d) * (1 + 1e-14) - min_domain(d)) * temp);

				min_int = min_int.cwiseMax(0);
				max_int = max_int.cwiseMin(hash_table_cell_num);
			}

			for (long x = min_int(0); x < max_int(0); x++)
			{
				for (long y = min_int(1); y < max_int(1); y++)
				{
					if (dim == 2)
					{
						long idx = x + y * hash_table_cell_num(0);
						hash_table[idx].push_back(e);
					}
					else
					{
						for (long z = min_int(2); z < max_int(2); z++)
						{
							long idx = x + (y + z * hash_table_cell_num(1)) * hash_table_cell_num(0);
							hash_table[idx].push_back(e);
						}
					}
				}
			}
		}

		float average_intersection_num = 0;
		int max_intersection_num = 0;
		for (int i = 0; i < hash_table.size(); i++)
		{
			average_intersection_num += hash_table[i].size();
			(hash_table[i].size() > max_intersection_num) ? (max_intersection_num = hash_table[i].size()) : 1;
		}
		average_intersection_num /= hash_table.size();
		logger().debug("average intersection number for hash grid: {}", average_intersection_num);
		logger().debug("max intersection number for hash grid: {}", max_intersection_num);
	}

	void OperatorSplittingSolver::initialize_solver(const mesh::Mesh &mesh,
													const int shape_, const int n_el_,
													const std::vector<mesh::LocalBoundary> &local_boundary,
													const std::vector<int> &bnd_nodes)
	{
		shape = shape_;
		n_el = n_el_;
		boundary_nodes = bnd_nodes;

		initialize_mesh(mesh, shape, n_el, local_boundary);
		initialize_hashtable(mesh);
	}

	OperatorSplittingSolver::OperatorSplittingSolver(const mesh::Mesh &mesh,
													 const int shape, const int n_el,
													 const std::vector<mesh::LocalBoundary> &local_boundary,
													 const std::vector<int> &bnd_nodes)
	{
		initialize_solver(mesh, shape, n_el, local_boundary, bnd_nodes);
	}

	OperatorSplittingSolver::OperatorSplittingSolver(const mesh::Mesh &mesh,
													 const int shape, const int n_el,
													 const std::vector<mesh::LocalBoundary> &local_boundary,
													 const std::vector<int> &pressure_boundary_nodes,
													 const std::vector<int> &bnd_nodes,
													 const StiffnessMatrix &mass,
													 const StiffnessMatrix &stiffness_viscosity,
													 const StiffnessMatrix &stiffness_velocity,
													 const double &dt,
													 const json &params)
	{
		initialize_solver(mesh, shape, n_el, local_boundary, bnd_nodes);

		logger().info("Prefactorization begins...");

		set_diffusion(mass, stiffness_viscosity, bnd_nodes, dt, params);

		if (pressure_boundary_nodes.size() == 0)
			mat_projection.resize(stiffness_velocity.rows() + 1, stiffness_velocity.cols() + 1);
		else
			mat_projection.resize(stiffness_velocity.rows(), stiffness_velocity.cols());

		std::vector<Eigen::Triplet<double>> coefficients;
		coefficients.reserve(stiffness_velocity.nonZeros() + 2 * stiffness_velocity.rows());

		for (int i = 0; i < stiffness_velocity.outerSize(); i++)
		{
			for (StiffnessMatrix::InnerIterator it(stiffness_velocity, i); it; ++it)
			{
				coefficients.emplace_back(it.row(), it.col(), it.value());
			}
		}

		if (pressure_boundary_nodes.size() == 0)
		{
			const double val = 1. / (mat_projection.rows() - 1);
			for (int i = 0; i < mat_projection.rows() - 1; i++)
			{
				coefficients.emplace_back(i, mat_projection.cols() - 1, val);
				coefficients.emplace_back(mat_projection.rows() - 1, i, val);
			}
			coefficients.emplace_back(mat_projection.rows() - 1, mat_projection.cols() - 1, 2);
		}

		mat_projection.setFromTriplets(coefficients.begin(), coefficients.end());
		solver_projection = polysolve::linear::Solver::create(params, logger());
		logger().info("{}...", solver_projection->name());
		// if (solver_type == "Pardiso" || solver_type == "Eigen::SimplicialLDLT" || solver_type == "Eigen::SparseLU")
		{
			StiffnessMatrix mat2 = mat_projection;
			prefactorize(*solver_projection, mat2, pressure_boundary_nodes, mat2.rows(), "");
		}
		logger().info("Prefactorization ends!");
	}

	void OperatorSplittingSolver::set_diffusion(const StiffnessMatrix &mass,
												const StiffnessMatrix &stiffness_viscosity,
												const std::vector<int> &bnd_nodes,
												const double dt,
												const json &params)
	{
		mat_diffusion = mass + dt * stiffness_viscosity;

		solver_diffusion = polysolve::linear::Solver::create(params, logger());
		// if (solver_type == "Pardiso" || solver_type == "Eigen::SimplicialLDLT" || solver_type == "Eigen::SparseLU")
		{
			StiffnessMatrix mat1 = mat_diffusion;
			prefactorize(*solver_diffusion, mat1, bnd_nodes, mat1.rows(), "");
		}
	}

	int OperatorSplittingSolver::handle_boundary_advection(RowVectorNd &pos)
	{
		double dist = 1e10;
		int idx = -1, local_idx = -1;
		for (const int elem_idx : boundary_elem_id)
		{
			for (int i = 0; i < shape; i++)
			{
				double dist_ = 0;
				for (int d = 0; d < dim; d++)
				{
					dist_ += pow(pos(d) - V(T(elem_idx, i), d), 2);
				}
				dist_ = sqrt(dist_);
				if (dist_ < dist)
				{
					dist = dist_;
					idx = elem_idx;
					local_idx = i;
				}
			}
		}
		for (int d = 0; d < dim; d++)
			pos(d) = V(T(idx, local_idx), d);
		return idx;
	}

	int OperatorSplittingSolver::trace_back(const std::vector<basis::ElementBases> &gbases,
											const std::vector<basis::ElementBases> &bases,
											const RowVectorNd &pos_1,
											const RowVectorNd &vel_1,
											RowVectorNd &pos_2,
											RowVectorNd &vel_2,
											Eigen::MatrixXd &local_pos,
											const Eigen::MatrixXd &sol,
											const double dt)
	{
		pos_2 = pos_1 - vel_1 * dt;

		return interpolator(gbases, bases, pos_2, vel_2, local_pos, sol);
	}

	int OperatorSplittingSolver::interpolator(const std::vector<basis::ElementBases> &gbases,
											  const std::vector<basis::ElementBases> &bases,
											  const RowVectorNd &pos,
											  RowVectorNd &vel,
											  Eigen::MatrixXd &local_pos,
											  const Eigen::MatrixXd &sol)
	{
		bool insideDomain = true;

		int new_elem;
		if ((new_elem = search_cell(gbases, pos, local_pos)) == -1)
		{
			insideDomain = false;
			RowVectorNd pos_ = pos;
			new_elem = handle_boundary_advection(pos_);
			calculate_local_pts(gbases[new_elem], new_elem, pos_, local_pos);
		}

		// interpolation
		vel = RowVectorNd::Zero(dim);
		assembler::ElementAssemblyValues vals;
		vals.compute(new_elem, dim == 3, local_pos, bases[new_elem], gbases[new_elem]);
		for (int d = 0; d < dim; d++)
		{
			for (int i = 0; i < vals.basis_values.size(); i++)
			{
				vel(d) += vals.basis_values[i].val(0) * sol(bases[new_elem].bases[i].global()[0].index * dim + d);
			}
		}
		if (insideDomain)
			return new_elem;
		else
			return -1;
	}

	void OperatorSplittingSolver::advection(const mesh::Mesh &mesh,
											const std::vector<basis::ElementBases> &gbases,
											const std::vector<basis::ElementBases> &bases,
											Eigen::MatrixXd &sol,
											const double dt,
											const Eigen::MatrixXd &local_pts)
	{
		// to store new velocity
		Eigen::MatrixXd new_sol = Eigen::MatrixXd::Zero(sol.size(), 1);
		// number of FEM nodes
		const int n_vert = sol.size() / dim;
		// the first element of every node computes its velocity
		Eigen::VectorXi first_element = Eigen::VectorXi::Constant(n_vert, -1);
		for (int e = 0; e < n_el; ++e)
			for (int i = 0; i < local_pts.rows(); i++)
				if (int &first = first_element(bases[e].bases[i].global()[0].index); first < 0)
					first = e;

#ifdef POLYFEM_WITH_TBB
		tbb::parallel_for(0, n_el, 1, [&](int e)
#else
		for (int e = 0; e < n_el; ++e)
#endif
						  {
							  // to compute global position with barycentric coordinate
							  Eigen::MatrixXd mapped;
							  gbases[e].eval_geom_mapping(local_pts, mapped);

							  for (int i = 0; i < local_pts.rows(); i++)
							  {
								  // global index of this FEM node
								  int global = bases[e].bases[i].global()[0].index;

								  if (first_element(global) != e)
									  continue;

								  // velocity of this FEM node
								  RowVectorNd vel_ = sol.block(global * dim, 0, dim, 1).transpose();

								  // global position of this FEM node
								  RowVectorNd pos_ = RowVectorNd::Zero(1, dim);
								  for (int d = 0; d < dim; d++)
									  pos_(d) = mapped(i, d) - vel_(d) * dt;

								  Eigen::MatrixXd local_pos;
								  interpolator(gbases, bases, pos_, vel_, local_pos, sol);

								  new_sol.block(global * dim, 0, dim, 1) = vel_.transpose();
							  }
						  }
#ifdef POLYFEM_WITH_TBB
		);
#endif
		sol.swap(new_sol);
	}

	Eigen::MatrixXd OperatorSplittingSolver::sample_reference_points(const int n)
	{
		std::uniform_real_distribution<double> uniform(0, 1);
		Eigen::MatrixXd points(n, dim);
		for (int i = 0; i < n; ++i)
		{
			for (int d = 0; d < dim; ++d)
				points(i, d) = uniform(particle_generator);

			// the gaps between sorted uniform numbers are uniformly distributed in the simplex
			if (shape == dim + 1)
			{
				RowVectorNd sorted = points.row(i);
				std::sort(sorted.data(), sorted.data() + dim);
				points(i, 0) = sorted(0);
				for (int d = 1; d < dim; ++d)
					points(i, d) = sorted(d) - sorted(d - 1);
			}
		}
		return points;
	}

	void OperatorSplittingSolver::advection_FLIP(const mesh::Mesh &mesh, const std::vector<basis::ElementBases> &gbases, const std::vector<basis::ElementBases> &bases, Eigen::MatrixXd &sol, const double dt, const Eigen::MatrixXd &local_pts)
	{
		const int ppe = shape; // particle per element
		const double FLIPRatio = 1;
		// initialize or resample particles and update velocity via g2p
		if (position_particle.empty())
		{
			// initialize particles
			position_particle.resize(n_el * ppe);
			velocity_particle.resize(n_el * ppe);
			cellI_particle.resize(n_el * ppe);
			const Eigen::MatrixXd samples = sample_reference_points(n_el * ppe);
#ifdef POLYFEM_WITH_TBB
			tbb::parallel_for(0, n_el, 1, [&](int e)
#else
			for (int e = 0; e < n_el; ++e)
#endif
							  {
								  // sample particle in element e
								  const Eigen::MatrixXd local_pts_particle = samples.middleRows(e * ppe, ppe);

								  for (int i = 0; i < shape; ++i)
									  cellI_particle[e * ppe + i] = e;

								  // compute global position and velocity of particles
								  // construct interpolant (linear for position)
								  Eigen::MatrixXd mapped;
								  gbases[e].eval_geom_mapping(local_pts_particle, mapped);
								  // construct interpolant (for velocity)
								  assembler::ElementAssemblyValues vals;
								  vals.compute(e, dim == 3, local_pts_particle, bases[e], gbases[e]); // possibly higher-order
								  for (int j = 0; j < ppe; ++j)
								  {
									  position_particle[ppe * e + j].setZero(1, dim);
									  for (int d = 0; d < dim; d++)
									  {
										  position_particle[ppe * e + j](d) = mapped(j, d);
									  }

									  velocity_particle[e * ppe + j].setZero(1, dim);
									  for (int i = 0; i < vals.basis_values.size(); ++i)
									  {
										  velocity_particle[e * ppe + j] += vals.basis_values[i].val(j) * sol.block(bases[e].bases[i].global()[0].index * dim, 0, dim, 1).transpose();
									  }
								  }
							  }
#ifdef POLYFEM_WITH_TBB
			);
#endif
		}
		else
		{
			// resample particles
			// count particle per cell
			std::vector<int> counter(n_el, 0);
			std::vector<int> redundantPI;
			std::vector<bool> isRedundant(cellI_particle.size(), false);
			for (int pI = 0; pI < cellI_particle.size(); ++pI)
			{
				if (cellI_particle[pI] < 0)
				{
					redundantPI.emplace_back(pI);
					isRedundant[pI] = true;
				}
				else
				{
					++counter[cellI_particle[pI]];
					if (counter[cellI_particle[pI]] > ppe)
					{
						redundantPI.emplace_back(pI);
						isRedundant[pI] = true;
					}
				}
			}
			// g2p -- update velocity
#ifdef POLYFEM_WITH_TBB
			tbb::parallel_for(0, (int)cellI_particle.size(), 1, [&](int pI)
#else
			for (int pI = 0; pI < cellI_particle.size(); ++pI)
#endif
							  {
								  if (!isRedundant[pI])
								  {
									  int e = cellI_particle[pI];
									  Eigen::MatrixXd local_pts_particle;
									  calculate_local_pts(gbases[e], e, position_particle[pI], local_pts_particle);

									  assembler::ElementAssemblyValues vals;
									  vals.compute(e, dim == 3, local_pts_particle, bases[e], gbases[e]); // possibly higher-order
									  RowVectorNd FLIPdVel, PICVel;
									  FLIPdVel.setZero(1, dim);
									  PICVel.setZero(1, dim);
									  for (int i = 0; i < vals.basis_values.size(); ++i)
									  {
										  FLIPdVel += vals.basis_values[i].val(0) * (sol.block(bases[e].bases[i].global()[0].index * dim, 0, dim, 1) - new_sol.block(bases[e].bases[i].global()[0].index * dim, 0, dim, 1)).transpose();
										  PICVel += vals.basis_values[i].val(0) * sol.block(bases[e].bases[i].global()[0].index * dim, 0, dim, 1).transpose();
									  }
									  velocity_particle[pI] = (1.0 - FLIPRatio) * PICVel + FLIPRatio * (velocity_particle[pI] + FLIPdVel);
								  }
							  }
#ifdef POLYFEM_WITH_TBB
			);
#endif
			// resample
			for (int e = 0; e < n_el; ++e)
			{
				if (counter[e] >= ppe)
				{
					continue;
				}

				while (counter[e] < ppe)
				{
					int pI = redundantPI.back();
					redundantPI.pop_back();

					cellI_particle[pI] = e;

					// sample particle in element e
					const Eigen::MatrixXd local_pts_particle = sample_reference_points(1);

					// compute global position and velocity of particles
					// construct interpolant (linear for position)
					Eigen::MatrixXd mapped;
					gbases[e].eval_geom_mapping(local_pts_particle, mapped);
					for (int d = 0; d < dim; d++)
						position_particle[pI](d) = mapped(0, d);

					// construct interpolant (for velocity)
					assembler::ElementAssemblyValues vals;
					vals.compute(e, dim == 3, local_pts_particle, bases[e], gbases[e]); // possibly higher-order
					velocity_particle[pI].setZero(1, dim);
					for (int i = 0; i < vals.basis_values.size(); ++i)
					{
						velocity_particle[pI] += vals.basis_values[i].val(0) * sol.block(bases[e].bases[i].global()[0].index * dim, 0, dim, 1).transpose();
					}

					++counter[e];
				}
			}
		}

		// advect
		std::vector<assembler::ElementAssemblyValues> velocity_interpolator(ppe * n_el);
#ifdef POLYFEM_WITH_TBB
		tbb::parallel_for(0, (int)(ppe * n_el), 1, [&](int pI)
#else
		for (int pI = 0; pI < ppe * n_el; ++pI)
#endif
						  {
							  // update particle position via advection
							  RowVectorNd newvel;
							  Eigen::MatrixXd local_pos;
							  cellI_particle[pI] = trace_back(gbases, bases, position_particle[pI], velocity_particle[pI],
															  position_particle[pI], newvel, local_pos, sol, -dt);

							  // RK3:
							  // RowVectorNd bypass, vel2, vel3;
							  // trace_back( gbases, bases, position_particle[pI], velocity_particle[pI],
							  //     bypass, vel2, sol, -0.5 * dt);
							  // trace_back( gbases, bases, position_particle[pI], vel2,
							  //     bypass, vel3, sol, -0.75 * dt);
							  // trace_back( gbases, bases, position_particle[pI],
							  //     2 * velocity_particle[pI] + 3 * vel2 + 4 * vel3,
							  //     position_particle[pI], bypass, sol, -dt / 9);

							  // prepare P2G
							  if (cellI_particle[pI] >= 0)
							  {
								  // construct interpolator (always linear for P2G, can use gaussian or bspline later)
								  velocity_interpolator[pI].compute(cellI_particle[pI], dim == 3, local_pos,
																	gbases[cellI_particle[pI]], gbases[cellI_particle[pI]]);
							  }
						  }
#ifdef POLYFEM_WITH_TBB
		);
#endif

		// P2G
		new_sol = Eigen::MatrixXd::Zero(sol.size(), 1);
		new_sol_w = Eigen::MatrixXd::Zero(sol.size() / dim, 1);
		new_sol_w.array() += 1e-13;
		for (int pI = 0; pI < ppe * n_el; ++pI)
		{
			int cellI = cellI_particle[pI];
			if (cellI == -1)
			{
				continue;
			}
			assembler::ElementAssemblyValues &vals = velocity_interpolator[pI];
			for (int i = 0; i < vals.basis_values.size(); ++i)
			{
				new_sol.block(bases[cellI].bases[i].global()[0].index * dim, 0, dim, 1) +=
					vals.basis_values[i].val(0) * velocity_particle[pI].transpose();
				new_sol_w(bases[cellI].bases[i].global()[0].index) += vals.basis_values[i].val(0);
			}
		}
		// TODO: need to add up boundary velocities and weights because of perodic BC

#ifdef POLYFEM_WITH_TBB
		tbb::parallel_for(0, (int)new_sol.rows() / dim, 1, [&](int i)
#else
		for (int i = 0; i < new_sol.rows() / dim; ++i)
#endif
						  {
							  // a node without particles keeps its velocity
							  if (new_sol_w(i, 0) > 1e-10)
								  new_sol.block(i * dim, 0, dim, 1) /= new_sol_w(i, 0);
							  else
								  new_sol.block(i * dim, 0, dim, 1) = sol.block(i * dim, 0, dim, 1);
							  sol.block(i * dim, 0, dim, 1) = new_sol.block(i * dim, 0, dim, 1);
						  }
#ifdef POLYFEM_WITH_TBB
		);
#endif
	}

	void OperatorSplittingSolver::solve_diffusion_1st(const StiffnessMatrix &mass, const std::vector<int> &bnd_nodes, Eigen::MatrixXd &sol)
	{
		Eigen::VectorXd rhs;

		for (int d = 0; d < dim; d++)
		{
			Eigen::VectorXd x(sol.size() / dim);
			for (int j = 0; j < x.size(); j++)
			{
				x(j) = sol(j * dim + d);
			}
			rhs = mass * x;

			// keep dirichlet bc
			for (int i = 0; i < bnd_nodes.size(); i++)
			{
				rhs(bnd_nodes[i]) = x(bnd_nodes[i]);
			}

			// if (solver_type == "Pardiso" || solver_type == "Eigen::SimplicialLDLT" || solver_type == "Eigen::SparseLU")
			{
				dirichlet_solve_prefactorized(*solver_diffusion, mat_diffusion, rhs, bnd_nodes, x);
			}
			// else
			// {
			// dirichlet_solve(*solver_diffusion, mat_diffusion, rhs, bnd_nodes, x, mat_diffusion.rows(), "", false, false, false);
			// }

			for (int j = 0; j < x.size(); j++)
			{
				sol(j * dim + d) = x(j);
			}
		}
	}

	void OperatorSplittingSolver::external_force(const mesh::Mesh &mesh,
												 const assembler::Assembler &assembler,
												 const std::vector<basis::ElementBases> &gbases,
												 const std::vector<basis::ElementBases> &bases,
												 const double dt,
												 Eigen::MatrixXd &sol,
												 const Eigen::MatrixXd &local_pts,
												 const assembler::Problem &problem,
												 const double time,
												 const int fe_space_id)
	{
		// A node between bodies with different values gets the average over its elements
		Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(sol.size() / dim, dim);
		Eigen::VectorXi n_elements = Eigen::VectorXi::Zero(rhs.rows());

		Eigen::MatrixXd mapped, val;
		for (int e = 0; e < n_el; e++)
		{
			gbases[e].eval_geom_mapping(local_pts, mapped);
			problem.rhs(assembler, mesh, e, mapped, time, val, fe_space_id);

			for (int i = 0; i < bases[e].bases.size(); i++)
			{
				const int node = bases[e].bases[i].global()[0].index;
				rhs.row(node) += val.row(i);
				n_elements(node)++;
			}
		}

		for (int node = 0; node < rhs.rows(); node++)
			for (int d = 0; d < dim; d++)
				sol(node * dim + d) -= dt * rhs(node, d) / n_elements(node);
	}

	void OperatorSplittingSolver::solve_pressure(const StiffnessMatrix &mixed_stiffness, const std::vector<int> &pressure_boundary_nodes, Eigen::MatrixXd &sol, Eigen::MatrixXd &pressure)
	{
		Eigen::VectorXd rhs;
		if (pressure_boundary_nodes.size() == 0)
			rhs = Eigen::VectorXd::Zero(mixed_stiffness.rows() + 1); // mixed_stiffness * sol;
		else
			rhs = Eigen::VectorXd::Zero(mixed_stiffness.rows()); // mixed_stiffness * sol;

		Eigen::VectorXd temp = mixed_stiffness * sol;
		for (int i = 0; i < temp.rows(); i++)
		{
			rhs(i) = temp(i);
		}

		Eigen::VectorXd x = Eigen::VectorXd::Zero(rhs.size());
		for (int i = 0; i < pressure.size(); i++)
		{
			x(i) = pressure(i);
		}

		for (int i = 0; i < pressure_boundary_nodes.size(); i++)
		{
			rhs(pressure_boundary_nodes[i]) = 0;
			x(pressure_boundary_nodes[i]) = 0;
		}
		// if (solver_type == "Pardiso" || solver_type == "Eigen::SimplicialLDLT" || solver_type == "Eigen::SparseLU")
		// {
		dirichlet_solve_prefactorized(*solver_projection, mat_projection, rhs, pressure_boundary_nodes, x);
		// }
		// else
		// {
		// dirichlet_solve(*solver_projection, mat_projection, rhs, std::vector<int>(), x, mat_projection.rows() - 1, "", false, false, false);
		// }

		if (pressure_boundary_nodes.size() == 0)
			pressure = x.head(x.size() - 1);
		else
			pressure = x;
	}

	void OperatorSplittingSolver::projection(int n_bases,
											 const std::vector<basis::ElementBases> &gbases,
											 const std::vector<basis::ElementBases> &bases,
											 const std::vector<basis::ElementBases> &pressure_bases,
											 const Eigen::MatrixXd &local_pts,
											 Eigen::MatrixXd &pressure,
											 Eigen::MatrixXd &sol)
	{
		Eigen::VectorXd grad_pressure = Eigen::VectorXd::Zero(n_bases * dim);
		Eigen::VectorXi traversed = Eigen::VectorXi::Zero(n_bases);

		assembler::ElementAssemblyValues vals;
		for (int e = 0; e < n_el; ++e)
		{
			vals.compute(e, dim == 3, local_pts, pressure_bases[e], gbases[e]);
			for (int j = 0; j < local_pts.rows(); j++)
			{
				int global_ = bases[e].bases[j].global()[0].index;
				for (int i = 0; i < vals.basis_values.size(); i++)
				{
					for (int d = 0; d < dim; d++)
					{
						assert(pressure_bases[e].bases[i].global().size() == 1);
						grad_pressure(global_ * dim + d) += vals.basis_values[i].grad_t_m(j, d) * pressure(pressure_bases[e].bases[i].global()[0].index);
					}
				}
				traversed(global_)++;
			}
		}
		for (int i = 0; i < traversed.size(); i++)
		{
			for (int d = 0; d < dim; d++)
			{
				sol(i * dim + d) -= grad_pressure(i * dim + d) / traversed(i);
			}
		}
	}

	long OperatorSplittingSolver::search_cell(const std::vector<basis::ElementBases> &gbases, const RowVectorNd &pos, Eigen::MatrixXd &local_pts)
	{
		Eigen::Matrix<long, Eigen::Dynamic, 1> pos_int(dim);
		for (int d = 0; d < dim; d++)
		{
			pos_int(d) = floor((pos(d) - min_domain(d)) / (max_domain(d) - min_domain(d)) * hash_table_cell_num(d));
			if (pos(d) < min_domain(d) || pos(d) > max_domain(d))
				return -1;
			// the upper side of the domain belongs to the last cell
			pos_int(d) = std::min(pos_int(d), hash_table_cell_num(d) - 1);
		}

		long idx = 0, dim_num = 1;
		for (int d = 0; d < dim; d++)
		{
			idx += pos_int(d) * dim_num;
			dim_num *= hash_table_cell_num(d);
		}

		const std::vector<long> &list = hash_table[idx];
		for (auto it = list.begin(); it != list.end(); it++)
		{
			calculate_local_pts(gbases[*it], *it, pos, local_pts);

			if (shape == dim + 1)
			{
				if (local_pts.minCoeff() > -1e-13 && local_pts.sum() < 1 + 1e-13)
					return *it;
			}
			else
			{
				if (local_pts.minCoeff() > -1e-13 && local_pts.maxCoeff() < 1 + 1e-13)
					return *it;
			}
		}
		return -1; // not inside any elem
	}

	void OperatorSplittingSolver::calculate_local_pts(const basis::ElementBases &gbase,
													  const int elem_idx,
													  const RowVectorNd &pos,
													  Eigen::MatrixXd &local_pos)
	{
		local_pos = Eigen::MatrixXd::Zero(1, dim);

		Eigen::MatrixXd res;
		int iter_times = 0;
		int max_iter = 20;
		do
		{
			res = -pos;

			Eigen::MatrixXd mapped;
			gbase.eval_geom_mapping(local_pos, mapped);
			for (int d = 0; d < dim; d++)
				res(d) += mapped(0, d);

			std::vector<Eigen::MatrixXd> grads;
			gbase.eval_geom_mapping_grads(local_pos, grads);
			Eigen::MatrixXd jacobi = grads[0].transpose();

			Eigen::VectorXd delta = jacobi.colPivHouseholderQr().solve(res.transpose());
			for (int d = 0; d < dim; d++)
			{
				local_pos(d) -= delta(d);
			}
			iter_times++;
			if (shape == dim + 1)
				break;
		} while (res.norm() > 1e-12 && iter_times < max_iter);

		if (iter_times >= max_iter)
		{
			for (int d = 0; d < dim; d++)
				local_pos(d) = -1;
		}
	}
} // namespace polyfem::solver