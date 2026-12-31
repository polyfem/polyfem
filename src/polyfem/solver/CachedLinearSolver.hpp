#pragma once

#include <polyfem/Common.hpp>
#include <polyfem/utils/Types.hpp>

#include <polysolve/linear/Solver.hpp>

#include <memory>

namespace polyfem::solver
{
	/// Linear solver that keeps the factorization of the last matrix, for sequences of systems that often have
	/// the same matrix, such as the steps of a linear transient problem with a constant time step.
	///
	/// The factorization is used again only if the new matrix has the same size, pattern, and values. Every
	/// change of the time step, the coefficients of the time integrator, the materials, or the Dirichlet nodes
	/// changes the matrix, so it needs no other check.
	///
	/// Only the calls for sparse systems are passed on. Set the parameters of the solver before it is wrapped.
	class CachedLinearSolver : public polysolve::linear::Solver
	{
	public:
		explicit CachedLinearSolver(std::unique_ptr<polysolve::linear::Solver> solver);

		void analyze_pattern(const StiffnessMatrix &A, const int precond_num) override;
		void factorize(const StiffnessMatrix &A) override;
		void solve(const Ref<const VectorXd> b, Ref<VectorXd> x) override { solver_->solve(b, x); }

		void get_info(json &params) const override { solver_->get_info(params); }
		std::string name() const override { return solver_->name(); }

	private:
		bool is_factorized(const StiffnessMatrix &A) const;

		std::unique_ptr<polysolve::linear::Solver> solver_;
		StiffnessMatrix matrix_; ///< matrix of the factorization in solver_, empty if there is none
		int precond_num_ = -1;
	};
} // namespace polyfem::solver
