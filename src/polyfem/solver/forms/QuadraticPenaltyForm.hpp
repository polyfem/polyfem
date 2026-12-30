#pragma once

#include "Form.hpp"

#include <polyfem/utils/Types.hpp>
#include <vector>

namespace polyfem::solver
{
	/// @brief Form for quadratic soft constraints
	class QuadraticPenaltyForm : public Form
	{
	public:
		/// @brief Construct a new QuadraticPenaltyForm object for the constraints Ax = b
		/// @param A Constraints matrix
		/// @param b Constraints value
		/// @param weigth weigth of the penalty
		QuadraticPenaltyForm(const StiffnessMatrix &A,
							 const Eigen::MatrixXd &b,
							 const double weight,
							 const std::string &energy_name = "");

		std::string name() const override { return "quadratic-penalty"; }
		std::string energy_name() const override { return energy_name_.empty() ? name() : energy_name_; }

		double weight() const override { return weight_ * penalty_weight_; }
		double penalty_weight() const { return penalty_weight_; }
		void enable_incremental_fitting(double tolerance, const std::vector<double> &sample_weights);
		bool incremental_fitting() const { return tolerance_ > 0; }
		double fitting_tolerance() const { return tolerance_; }
		double fitting_distance() const { return distance_; }
		size_t fitting_steps() const { return steps_; }
		bool check_fitting(const Eigen::VectorXd &x, size_t iteration, size_t limit);

		const StiffnessMatrix &matrix() const { return A_; }

		/// @brief Compute the value of the form
		/// @param x Current solution
		/// @return Computed value
		double value_unweighted(const Eigen::VectorXd &x) const override;

		/// @brief Compute the first derivative of the value wrt x
		/// @param[in] x Current solution
		/// @param[out] gradv Output gradient of the value wrt x
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;

		/// @brief Compute the second derivative of the value wrt x
		/// @param[in] x Current solution
		/// @param[out] hessian Output Hessian of the value wrt x
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const override;

	private:
		StiffnessMatrix A_; ///< Constraints matrix
		Eigen::MatrixXd b_; ///< Constraints value

		StiffnessMatrix AtA_;
		Eigen::VectorXd Atb_;

		double penalty_weight_;
		double tolerance_ = 0;
		double distance_ = 0;
		size_t steps_ = 0;
		Eigen::VectorXd inverse_row_scale_;
		const std::string energy_name_;
	};
} // namespace polyfem::solver
