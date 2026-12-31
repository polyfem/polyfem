#include <polyfem/optimization/VarFormDiff.hpp>

#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>

#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MatrixUtils.hpp>
#include <polyfem/utils/Types.hpp>

#include <polyfem/time_integrator/BDF.hpp>
#include <polyfem/time_integrator/ImplicitEuler.hpp>

#include <polysolve/linear/FEMSolver.hpp>

#include <polyfem/solver/CachedLinearSolver.hpp>
#include <polyfem/solver/NLProblem.hpp>
#include <polyfem/solver/NLHomoProblem.hpp>
#include <polyfem/solver/forms/BarrierContactForm.hpp>
#include <polyfem/solver/forms/GCPContactForm.hpp>
// Below types in SolverData are forward declared, include them explicitly.
#include <polyfem/solver/forms/BodyForm.hpp>
#include <polyfem/solver/forms/FrictionForm.hpp>
#include <polyfem/solver/forms/NormalAdhesionForm.hpp>
#include <polyfem/solver/forms/TangentialAdhesionForm.hpp>
#include <polyfem/assembler/ViscousDamping.hpp>

#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/force_derivatives/PressureForceDerivative.hpp>

#include <ipc/ipc.hpp>
#include <ipc/potentials/friction_potential.hpp>

#include <Eigen/Dense>

#include <algorithm>
#include <vector>
#include <cassert>
#include <memory>
#include <unordered_set>

using namespace polyfem::basis;

namespace polyfem
{
	namespace
	{
		void replace_rows_by_identity(StiffnessMatrix &reduced_mat, const StiffnessMatrix &mat, const std::vector<int> &rows)
		{
			reduced_mat.resize(mat.rows(), mat.cols());

			std::vector<bool> mask(mat.rows(), false);
			for (int i : rows)
				mask[i] = true;

			std::vector<Eigen::Triplet<double>> coeffs;
			for (int k = 0; k < mat.outerSize(); ++k)
			{
				for (StiffnessMatrix::InnerIterator it(mat, k); it; ++it)
				{
					if (mask[it.row()])
					{
						if (it.row() == it.col())
							coeffs.emplace_back(it.row(), it.col(), 1.0);
					}
					else
						coeffs.emplace_back(it.row(), it.col(), it.value());
				}
			}
			reduced_mat.setFromTriplets(coeffs.begin(), coeffs.end());
		}

		void compute_force_jacobian_prev(const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache, const int force_step, const int sol_step, StiffnessMatrix &hessian_prev)
		{
			assert(force_step > 0);
			assert(force_step > sol_step);

			if (varform.is_problem_linear())
			{
				hessian_prev = StiffnessMatrix(varform.primary_space().ndof(), varform.primary_space().ndof());
			}
			else
			{
				const Eigen::MatrixXd u = diff_cache.u(force_step);
				const Eigen::MatrixXd u_prev = diff_cache.u(sol_step);
				const int bdf_order = diff_cache.bdf_order(force_step);
				const double beta = time_integrator::BDF::betas(bdf_order - 1);
				const double dt = varform.solve_data()->time_integrator->dt();
				// derivative of the velocity at force_step with respect to the solution at sol_step
				const double dv_dut = -time_integrator::BDF::alphas(bdf_order - 1)[force_step - sol_step - 1] / (beta * dt);

				hessian_prev = StiffnessMatrix(u.size(), u.size());
				if (varform.get_problem().is_time_dependent())
				{
					if (varform.solve_data()->friction_form || varform.solve_data()->tangential_adhesion_form)
					{
						const ipc::CollisionMesh &collision_mesh = varform.collision_mesh();
						const Eigen::MatrixXd surface_velocities = collision_mesh.map_displacements(utils::unflatten(diff_cache.v(force_step), collision_mesh.dim()));

						// The force depends on the previous solutions through the velocity, and on the last one also through the lagging.
						auto add_force_jacobian = [&](const ipc::TangentialPotential &potential, const ipc::TangentialCollisions &collisions, const ipc::NormalPotential &normal_potential) {
							const Eigen::MatrixXd lagged_displacements = collision_mesh.map_displacements(utils::unflatten(diff_cache.u(force_step - 1), collision_mesh.dim()));
							StiffnessMatrix jacobian = potential.force_jacobian(
														   collisions, collision_mesh, collision_mesh.rest_positions(),
														   lagged_displacements, surface_velocities, normal_potential,
														   ipc::TangentialPotential::DiffWRT::VELOCITIES)
													   * dv_dut;
							if (sol_step == force_step - 1)
								jacobian += potential.force_jacobian(
									collisions, collision_mesh, collision_mesh.rest_positions(),
									lagged_displacements, surface_velocities, normal_potential,
									ipc::TangentialPotential::DiffWRT::LAGGED_DISPLACEMENTS);
							hessian_prev -= collision_mesh.to_full_dof(jacobian);
						};

						if (varform.solve_data()->friction_form)
						{
							if (const auto barrier_contact = dynamic_cast<const solver::BarrierContactForm *>(varform.solve_data()->contact_form.get()))
							{
								ipc::BarrierPotential bp = barrier_contact->barrier_potential();
								bp.set_stiffness(barrier_contact->barrier_stiffness());
								add_force_jacobian(
									varform.solve_data()->friction_form->friction_potential(),
									diff_cache.friction_collision_set(force_step), bp);
							}
						}

						if (varform.solve_data()->tangential_adhesion_form)
						{
							add_force_jacobian(
								varform.solve_data()->tangential_adhesion_form->tangential_adhesion_potential(),
								diff_cache.tangential_adhesion_collision_set(force_step),
								varform.solve_data()->normal_adhesion_form->normal_adhesion_potential());
						}
					}

					if (varform.damping_assembler() && varform.damping_assembler()->is_valid() && sol_step == force_step - 1) // velocity in damping uses BDF1
					{
						utils::SparseMatrixCache mat_cache;
						StiffnessMatrix damping_hessian_prev(u.size(), u.size());
						varform.damping_prev_assembler()->assemble_hessian(varform.get_mesh().is_volume(), varform.primary_space().n_bases, false, varform.primary_space().basis_list(), varform.primary_space().geometry_basis_list(), varform.assembly_cache(), force_step * varform.get_args()["time"]["dt"].get<double>() + varform.get_args()["time"]["t0"].get<double>(), dt, u, u_prev, mat_cache, damping_hessian_prev);

						hessian_prev += damping_hessian_prev;
					}
				}
			}

			// Normal-aligned loads use the normals of the previous step, also in linear problems.
			if (varform.solve_data()->body_form && varform.get_problem().is_time_dependent() && sol_step == force_step - 1)
			{
				const json &time = varform.get_args()["time"];
				StiffnessMatrix body_force_hessian;
				varform.solve_data()->body_form->hessian_wrt_u_prev(
					diff_cache.u(sol_step), time["t0"].get<double>() + force_step * time["dt"].get<double>(), body_force_hessian);
				hessian_prev += body_force_hessian;
			}
		}

		/// Solves the systems of an adjoint. The solver is kept for all time steps and right-hand sides,
		/// so that a matrix that stays the same is factorized once.
		class AdjointSolver
		{
		public:
			explicit AdjointSolver(const varform::DifferentiableVarForm &varform)
				: params_(varform.get_args()["solver"]["adjoint_linear"]), solver_(make_solver(params_))
			{
			}

			/// Solve A x = b with the values of b at the fixed rows.
			/// The tangent of a pressure without a potential is not symmetric. Solvers that need a symmetric matrix
			/// return a wrong solution of such a system without an error, then an LU factorization is used from there on.
			void solve(StiffnessMatrix &A, Eigen::VectorXd &b, const std::vector<int> &fixed_rows, Eigen::VectorXd &x)
			{
				dirichlet_solve(*solver_, A, b, fixed_rows, x, A.rows(), "", false, false, false);

				// A and b contain the system with the fixed rows
				if (uses_lu_ || (A * x - b).norm() <= 1e-6 * b.norm())
					return;
				const StiffnessMatrix A_transpose = A.transpose();
				if ((A - A_transpose).norm() <= 1e-10 * A.norm())
					return;

				json lu_params = params_;
				lu_params["solver"] = {"Eigen::PardisoLU", "Eigen::UmfPackLU", "Eigen::SparseLU"};
				polysolve::linear::Solver::select_valid_solver(lu_params, adjoint_logger());
				adjoint_logger().warn(
					"The linear solver {} does not solve the adjoint system, its matrix is not symmetric. Using {}; select another solver with /solver/adjoint_linear.",
					params_["solver"].dump(), lu_params["solver"].dump());

				solver_ = make_solver(lu_params);
				uses_lu_ = true;
				solver_->analyze_pattern(A, A.rows());
				solver_->factorize(A);
				solver_->solve(b, x);
			}

		private:
			static std::unique_ptr<polysolve::linear::Solver> make_solver(const json &params)
			{
				return std::make_unique<solver::CachedLinearSolver>(polysolve::linear::Solver::create(params, adjoint_logger()));
			}

			const json params_;
			std::unique_ptr<polysolve::linear::Solver> solver_;
			bool uses_lu_ = false;
		};

		Eigen::MatrixXd solve_static_adjoint(const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache, const Eigen::MatrixXd &adjoint_rhs)
		{

			Eigen::MatrixXd b = adjoint_rhs;

			Eigen::MatrixXd adjoint;
			{
				StiffnessMatrix A = diff_cache.gradu_h(0).transpose(); // not symmetric with a pressure boundary

				/*
				For non-periodic problems, the adjoint solution p's size is the full size in NLProblem
				For periodic problems, the adjoint solution p's size is the reduced size in NLProblem
				*/
				if (!varform.is_homogenization())
				{
					AdjointSolver adjoint_solver(varform);
					adjoint.setZero(varform.primary_space().ndof(), adjoint_rhs.cols());
					for (int i = 0; i < b.cols(); i++)
					{
						Eigen::VectorXd tmp = b.col(i);
						tmp(varform.boundary_state().boundary_nodes).setZero();

						Eigen::VectorXd x;
						x.setZero(tmp.size());
						adjoint_solver.solve(A, tmp, varform.boundary_state().boundary_nodes, x);

						adjoint.col(i) = x;
						adjoint(varform.boundary_state().boundary_nodes, i) = -b(varform.boundary_state().boundary_nodes, i);
					}
				}
				else
				{
					auto solver = polysolve::linear::Solver::create(varform.get_args()["solver"]["adjoint_linear"], adjoint_logger());
					solver->analyze_pattern(A, A.rows());
					solver->factorize(A);

					adjoint.setZero(adjoint_rhs.rows(), adjoint_rhs.cols());
					for (int i = 0; i < b.cols(); i++)
					{
						Eigen::MatrixXd tmp = b.col(i);

						Eigen::VectorXd x;
						x.setZero(tmp.size());
						solver->solve(tmp, x);
						x.conservativeResize(adjoint.rows());

						adjoint.col(i) = x;
					}
				}
			}

			return adjoint;
		}

		Eigen::MatrixXd solve_transient_adjoint(const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache, const Eigen::MatrixXd &adjoint_rhs)
		{

			const double dt = varform.get_args()["time"]["dt"];
			const int time_steps = varform.get_args()["time"]["time_steps"];

			// The order grows until it is the one of the input, with a given history it is reached earlier.
			const int bdf_order = diff_cache.bdf_order(time_steps);

			assert(adjoint_rhs.cols() == time_steps + 1);

			const int cols_per_adjoint = time_steps + 1;
			Eigen::MatrixXd adjoints;
			adjoints.setZero(varform.primary_space().ndof(), cols_per_adjoint * 2);

			// set dirichlet rows of mass to identity
			StiffnessMatrix reduced_mass;
			replace_rows_by_identity(reduced_mass, varform.mass_matrix(), varform.boundary_state().boundary_nodes);

			AdjointSolver adjoint_solver(varform); // all steps of a linear problem have the same matrix

			Eigen::MatrixXd sum_alpha_p, sum_alpha_nu;
			for (int i = time_steps; i >= 0; --i)
			{
				{
					sum_alpha_p.setZero(varform.primary_space().ndof(), 1);
					sum_alpha_nu.setZero(varform.primary_space().ndof(), 1);

					const int num = std::min(bdf_order, time_steps - i);

					Eigen::VectorXd bdf_coeffs = Eigen::VectorXd::Zero(num);
					for (int j = 0; j < bdf_order && i + j < time_steps; ++j)
						bdf_coeffs(j) = -time_integrator::BDF::alphas(diff_cache.bdf_order(i + j + 1) - 1)[j];

					sum_alpha_p = adjoints.middleCols(i + 1, num) * bdf_coeffs;
					sum_alpha_nu = adjoints.middleCols(cols_per_adjoint + i + 1, num) * bdf_coeffs;
				}

				if (i == 0)
				{
					// The prescribed values of the later steps do not depend on the initial values.
					sum_alpha_p(varform.boundary_state().boundary_nodes, Eigen::all).setZero();
					sum_alpha_nu(varform.boundary_state().boundary_nodes, Eigen::all).setZero();
				}

				Eigen::VectorXd rhs_ = -reduced_mass.transpose() * sum_alpha_nu - adjoint_rhs.col(i);
				for (int j = 1; j <= bdf_order; j++)
				{
					if (i + j > time_steps)
						break;

					StiffnessMatrix gradu_h_prev;
					compute_force_jacobian_prev(varform, diff_cache, i + j, i, gradu_h_prev);
					Eigen::VectorXd tmp = adjoints.col(i + j) * (time_integrator::BDF::betas(diff_cache.bdf_order(i + j) - 1) * dt);
					tmp(varform.boundary_state().boundary_nodes).setZero();
					rhs_ += -gradu_h_prev.transpose() * tmp;
				}

				if (i > 0)
				{
					double beta_dt = time_integrator::BDF::betas(diff_cache.bdf_order(i) - 1) * dt;

					rhs_ += (1. / beta_dt) * (diff_cache.gradu_h(i) - reduced_mass).transpose() * sum_alpha_p;

					{
						StiffnessMatrix A = diff_cache.gradu_h(i).transpose();
						Eigen::VectorXd b_ = rhs_;
						b_(varform.boundary_state().boundary_nodes).setZero();

						Eigen::VectorXd x;
						adjoint_solver.solve(A, b_, varform.boundary_state().boundary_nodes, x);
						adjoints.col(i + cols_per_adjoint) = x;
					}

					// The rows of the prescribed values contain their Lagrange multiplier: adjoints.col(i) is beta_dt times the multiplier.
					Eigen::VectorXd tmp = (rhs_ + sum_alpha_nu + sum_alpha_p / beta_dt)(varform.boundary_state().boundary_nodes);
					tmp -= (diff_cache.gradu_h(i).transpose() * adjoints.col(i + cols_per_adjoint))(varform.boundary_state().boundary_nodes);
					if (const auto &pressure_form = varform.solve_data()->pressure_form)
					{
						// The Hessian of the pressure form has no columns for the prescribed values.
						const double t = varform.get_args()["time"]["t0"].get<double>() + i * dt;
						Eigen::VectorXd pressure_term;
						solver::PressureForceDerivative::force_dirichlet_derivative(*pressure_form, varform.primary_space().geometry->n_bases, t, diff_cache.u(i), beta_dt * adjoints.col(i + cols_per_adjoint) - sum_alpha_p, pressure_term);
						tmp -= beta_dt * pressure_term(varform.boundary_state().boundary_nodes);
					}
					adjoints(varform.boundary_state().boundary_nodes, i + cols_per_adjoint) = tmp;
					adjoints.col(i) = beta_dt * adjoints.col(i + cols_per_adjoint) - sum_alpha_p;
				}
				else
				{
					adjoints.col(i) = -reduced_mass.transpose() * sum_alpha_p;
					adjoints.col(i + cols_per_adjoint) = rhs_; // adjoint_nu[0] actually stores adjoint_mu[0]
				}
			}
			return adjoints;
		}

		Eigen::MatrixXd solve_adjoint(const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache, const Eigen::MatrixXd &rhs)
		{
			if (varform.get_problem().is_time_dependent())
				return solve_transient_adjoint(varform, diff_cache, rhs);
			else
				return solve_static_adjoint(varform, diff_cache, rhs);
		}
	} // namespace

	void solve_adjoint_cached(const varform::DifferentiableVarForm &varform, DiffCache &diff_cache, const Eigen::MatrixXd &rhs)
	{
		diff_cache.cache_adjoints(solve_adjoint(varform, diff_cache, rhs));
	}

	/// @brief Get adjoint parameter nu or p.
	///
	/// See Eq.12 in arXiv:2205.13643.
	///
	/// @param[in] varform Forward simulation varform.
	/// @param[in] diff_cache Cache for differential specific data.
	/// @param[in] type Return adjoint parameter p if type == 0. Return nu if type == 1.
	Eigen::MatrixXd get_adjoint_mat(const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache, int type)
	{
		assert(diff_cache.adjoint_mat().size() > 0);

		if (varform.get_problem().is_time_dependent())
		{
			if (type == 0)
				return diff_cache.adjoint_mat().leftCols(diff_cache.adjoint_mat().cols() / 2);
			else if (type == 1)
				return diff_cache.adjoint_mat().middleCols(diff_cache.adjoint_mat().cols() / 2, diff_cache.adjoint_mat().cols() / 2);
			else
				log_and_throw_adjoint_error("Invalid adjoint type!");
		}

		return diff_cache.adjoint_mat();
	}

	void compute_surface_node_ids(const varform::DifferentiableVarForm &varform, const int surface_selection, std::vector<int> &node_ids)
	{

		node_ids = {};
		std::unordered_set<int> visited;

		const auto &gbases = varform.primary_space().geometry_basis_list();
		for (const auto &lb : varform.boundary_state().total_local_boundary)
		{
			const int e = lb.element_id();
			for (int i = 0; i < lb.size(); ++i)
			{
				const int primitive_global_id = lb.global_primitive_id(i);
				const int boundary_id = varform.get_mesh().get_boundary_id(primitive_global_id);
				const auto nodes = gbases[e].local_nodes_for_primitive(primitive_global_id, varform.get_mesh());

				if (boundary_id == surface_selection)
				{
					for (long n = 0; n < nodes.size(); ++n)
					{
						const int g_id = gbases[e].bases[nodes(n)].global()[0].index;

						if (visited.insert(g_id).second)
							node_ids.push_back(g_id);
					}
				}
			}
		}
	}

	void compute_total_surface_node_ids(const varform::DifferentiableVarForm &varform, std::vector<int> &node_ids)
	{

		node_ids = {};
		std::unordered_set<int> visited;

		const auto &gbases = varform.primary_space().geometry_basis_list();
		for (const auto &lb : varform.boundary_state().total_local_boundary)
		{
			const int e = lb.element_id();
			for (int i = 0; i < lb.size(); ++i)
			{
				const int primitive_global_id = lb.global_primitive_id(i);
				const auto nodes = gbases[e].local_nodes_for_primitive(primitive_global_id, varform.get_mesh());

				for (long n = 0; n < nodes.size(); ++n)
				{
					const int g_id = gbases[e].bases[nodes(n)].global()[0].index;

					if (visited.insert(g_id).second)
						node_ids.push_back(g_id);
				}
			}
		}
	}

	void compute_volume_node_ids(const varform::DifferentiableVarForm &varform, const int volume_selection, std::vector<int> &node_ids)
	{

		node_ids = {};

		const auto &gbases = varform.primary_space().geometry_basis_list();
		for (int e = 0; e < gbases.size(); e++)
		{
			const int body_id = varform.get_mesh().get_body_id(e);
			if (body_id == volume_selection)
				for (const auto &gbs : gbases[e].bases)
					for (const auto &g : gbs.global())
						node_ids.push_back(g.index);
		}
	}

} // namespace polyfem
