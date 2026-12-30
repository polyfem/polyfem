#pragma once

#include <polyfem/solver/NLProblem.hpp>
#include <polysolve/nonlinear/Solver.hpp>
#include <polyfem/solver/forms/lagrangian/AugmentedLagrangianForm.hpp>
#include <polyfem/Common.hpp>

#include <Eigen/Core>

#include <functional>
#include <vector>

namespace polyfem::solver
{
	class ALSolver
	{
		using NLSolver = polysolve::nonlinear::Solver;

	public:
		ALSolver(
			const std::vector<std::shared_ptr<AugmentedLagrangianForm>> &alagr_form,
			const double initial_al_weight,
			const double scaling,
			const double max_al_weight,
			const double eta_tol,
			const std::function<void(const Eigen::VectorXd &)> &update_barrier_stiffness);
		virtual ~ALSolver() = default;

		void solve_al(NLProblem &nl_problem, Eigen::MatrixXd &sol,
					  std::shared_ptr<polysolve::nonlinear::Solver> nl_solver)
		{
			solve_al(nl_problem, sol, json{}, json{}, 1, nl_solver);
		}

		void solve_al(NLProblem &nl_problem, Eigen::MatrixXd &sol,
					  const json &nl_solver_params,
					  const json &linear_solver,
					  const double characteristic_length,
					  std::shared_ptr<polysolve::nonlinear::Solver> nl_solver = nullptr);

		void solve_reduced(NLProblem &nl_problem, Eigen::MatrixXd &sol,
						   std::shared_ptr<polysolve::nonlinear::Solver> nl_solver)
		{
			solve_reduced(nl_problem, sol, json{}, json{}, 1, nl_solver);
		}

		void solve_reduced(NLProblem &nl_problem, Eigen::MatrixXd &sol,
						   const json &nl_solver_params,
						   const json &linear_solver,
						   const double characteristic_length,
						   std::shared_ptr<polysolve::nonlinear::Solver> nl_solver = nullptr);

		std::function<void(const double)> post_subsolve = [](const double) {};

		/// @brief info() of the nonlinear solver behind the latest subsolve, including its termination
		/// "status"; set just before each post_subsolve call. When no solver is passed in, every
		/// subsolve creates its own and discards it, so this is the only record of the solver that ran.
		const json &last_solver_info() const { return nl_solver_info; }

	protected:
		std::vector<std::shared_ptr<AugmentedLagrangianForm>> alagr_forms;
		const double initial_al_weight;
		const double scaling;
		const double max_al_weight;
		const double eta_tol;

		// TODO: replace this with a member function
		std::function<void(const Eigen::VectorXd &)> update_barrier_stiffness;

		void record_solver_info(const std::shared_ptr<polysolve::nonlinear::Solver> &nl_solver);
		json nl_solver_info;
	};
} // namespace polyfem::solver