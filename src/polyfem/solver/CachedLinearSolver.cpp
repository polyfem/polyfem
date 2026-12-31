#include "CachedLinearSolver.hpp"

#include <algorithm>
#include <cassert>

namespace polyfem::solver
{
	CachedLinearSolver::CachedLinearSolver(std::unique_ptr<polysolve::linear::Solver> solver)
		: solver_(std::move(solver))
	{
		assert(solver_);
	}

	bool CachedLinearSolver::is_factorized(const StiffnessMatrix &A) const
	{
		assert(matrix_.isCompressed());
		return A.isCompressed() && A.rows() > 0
			   && A.rows() == matrix_.rows() && A.cols() == matrix_.cols() && A.nonZeros() == matrix_.nonZeros()
			   && std::equal(A.outerIndexPtr(), A.outerIndexPtr() + A.outerSize() + 1, matrix_.outerIndexPtr())
			   && std::equal(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros(), matrix_.innerIndexPtr())
			   && std::equal(A.valuePtr(), A.valuePtr() + A.nonZeros(), matrix_.valuePtr());
	}

	void CachedLinearSolver::analyze_pattern(const StiffnessMatrix &A, const int precond_num)
	{
		if (precond_num == precond_num_ && is_factorized(A))
			return;

		matrix_.resize(0, 0);
		precond_num_ = precond_num;
		solver_->analyze_pattern(A, precond_num);
	}

	void CachedLinearSolver::factorize(const StiffnessMatrix &A)
	{
		if (is_factorized(A))
			return;

		matrix_.resize(0, 0); // stays empty if the factorization fails
		solver_->factorize(A);
		matrix_ = A;
		matrix_.makeCompressed();
	}
} // namespace polyfem::solver
