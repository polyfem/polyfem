#include "QuadraticPenaltyForm.hpp"

#include <polyfem/utils/MatrixUtils.hpp>

namespace polyfem::solver
{

	QuadraticPenaltyForm::QuadraticPenaltyForm(const StiffnessMatrix &A,
											   const Eigen::MatrixXd &b,
											   const double weight,
											   const std::string &energy_name)
		: A_(A), b_(b), penalty_weight_(weight), energy_name_(energy_name)
	{
		assert(A.rows() == b.rows());

		AtA_ = A_.transpose() * A_;
		Atb_ = A_.transpose() * b_;
	}

	double QuadraticPenaltyForm::value_unweighted(const Eigen::VectorXd &x) const
	{
		const Eigen::VectorXd val = A_ * x - b_;
		return val.squaredNorm() / 2;
	}

	void QuadraticPenaltyForm::first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		gradv = (AtA_ * x - Atb_);
	}

	void QuadraticPenaltyForm::second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const
	{
		hessian = AtA_;
	}
} // namespace polyfem::solver
