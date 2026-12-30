#include "QuadraticPenaltyForm.hpp"

#include <algorithm>
#include <cmath>
#include <polyfem/utils/Logger.hpp>

namespace polyfem::solver
{
	constexpr double max_incremental_fitting_weight = 1e12;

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

	void QuadraticPenaltyForm::enable_incremental_fitting(double tolerance, const std::vector<double> &sample_weights)
	{
		if (energy_name_ != "fitting" || !(tolerance > 0) || !std::isfinite(tolerance)
			|| !(penalty_weight_ > 0) || !std::isfinite(penalty_weight_)
			|| !A_.rows() || A_.rows() % 3 || b_.cols() != 1)
			log_and_throw_error("Invalid incremental fitting term, weight or tolerance");

		penalty_weight_ = std::min(penalty_weight_, max_incremental_fitting_weight);
		tolerance_ = tolerance;
		inverse_row_scale_ = Eigen::VectorXd::Ones(A_.rows() / 3);
		if (!sample_weights.empty())
		{
			if (sample_weights.size() != size_t(inverse_row_scale_.size()))
				log_and_throw_error("Expected one fitting sample weight per xyz triplet");
			for (size_t i = 0; i < sample_weights.size(); ++i)
			{
				if (!(sample_weights[i] > 0) || !std::isfinite(sample_weights[i]))
					log_and_throw_error("Invalid fitting sample weight");
				inverse_row_scale_(i) = 1 / std::sqrt(sample_weights[i]);
			}
		}
	}

	bool QuadraticPenaltyForm::check_fitting(const Eigen::VectorXd &x, size_t iteration, size_t limit)
	{
		// scatter_matrix interleaves xyz. Undo area scaling only for the physical distance.
		const Eigen::VectorXd residual = A_ * x - b_;
		const Eigen::Map<const Eigen::Matrix3Xd> xyz(residual.data(), 3, inverse_row_scale_.size());
		const Eigen::VectorXd distances = xyz.colwise().norm().transpose().cwiseProduct(inverse_row_scale_);
		if (!distances.allFinite())
			log_and_throw_error("Non-finite fitting distance");
		distance_ = distances.maxCoeff();
		steps_ = iteration;
		logger().info("Incremental fitting step {}: max_distance={:.12g} tolerance={:.12g} weight={:.12g}",
					  iteration, distance_, tolerance_, penalty_weight_);
		if (distance_ < tolerance_)
			return true;
		if (iteration > 0 && iteration < limit && iteration % 10 == 0 && penalty_weight_ < max_incremental_fitting_weight)
		{
			penalty_weight_ = std::min(10 * penalty_weight_, max_incremental_fitting_weight);
			logger().info("Incremental fitting weight for step {}: {:.12g}", iteration + 1, penalty_weight_);
		}
		return false;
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
