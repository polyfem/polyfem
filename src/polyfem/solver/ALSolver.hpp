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
		/// Solves with the same weight after which the constraints count as impossible to apply
		static constexpr int max_steps_with_same_weight = 100;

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
			solve_al(nl_problem, sol, json{}, json{}, 1, nl_solver);
		}

		void solve_reduced(NLProblem &nl_problem, Eigen::MatrixXd &sol,
						   const json &nl_solver_params,
						   const json &linear_solver,
						   const double characteristic_length,
						   std::shared_ptr<polysolve::nonlinear::Solver> nl_solver = nullptr);

		/// @brief Repeat solve_reduced with updated lagged fields (friction, damping, regularization) until they converge
		/// @param sol solution of solve_reduced with the initial lagged fields
		/// @param lagging_tol tolerance on the norm of the gradient with the updated lagged fields
		void solve_lagging(NLProblem &nl_problem, Eigen::MatrixXd &sol,
						   const json &nl_solver_params,
						   const json &linear_solver,
						   const double characteristic_length,
						   const double lagging_tol);

		/// @brief The loop of solve_lagging for any problem
		/// @param x solution with the initial lagged fields, in the current variables of the problem
		/// @param solve solves the problem again starting from x; its argument is the lagging iteration
		static void iterate_lagging(FullNLProblem &nl_problem, Eigen::VectorXd &x,
									const double lagging_tol,
									const std::function<void(const int)> &solve);

		/// @brief Lagging iteration of the latest subsolve, 0 for the initial lagged fields
		int lagging_iteration() const { return lagging_iteration_; }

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

		int lagging_iteration_ = 0;
	};
} // namespace polyfem::solver