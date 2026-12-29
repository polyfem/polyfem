#include "InversionCheckForm.hpp"

#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/Timer.hpp>

#include <tuple>

namespace polyfem::solver
{
	using namespace polyfem::utils;

	InversionCheckForm::InversionCheckForm(const int n_bases,
										   const std::vector<basis::ElementBases> &bases,
										   const std::vector<basis::ElementBases> &geom_bases,
										   const bool is_volume,
										   const double jacobian_threshold,
										   const unsigned max_depth,
										   const unsigned max_iter)
		: n_bases_(n_bases), bases_(bases), geom_bases_(geom_bases), is_volume_(is_volume),
		  jacobian_threshold_(jacobian_threshold), max_depth_(max_depth), max_iter_(max_iter)
	{
		control_points_ = utils::element_control_points(dim(), bases_, geom_bases_);
	}

	void InversionCheckForm::set_degenerate(std::shared_ptr<const utils::DegenerateMesh> degenerate)
	{
		degenerate_ = std::move(degenerate);
		rest_validated_ = false;
	}

	void InversionCheckForm::validate_rest() const
	{
		if (rest_validated_)
			return;
		const auto [isvalid, id] = is_valid(
			dim(), bases_, geom_bases_, Eigen::VectorXd::Zero(n_bases_ * dim()),
			jacobian_threshold_, max_depth_, max_iter_, &control_points_, degenerate_.get());
		if (!isvalid)
			log_and_throw_error("Initial state has inverted elements (element {})!", id);
		rest_validated_ = true;
	}

	double InversionCheckForm::max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const
	{
		validate_rest();

		// The largest gap allowed between the certified step and the first
		// inversion, as a fraction of the step.
		constexpr double precision = 1e-2;

		double step, invalid_step, check_time = 0;
		int id;
		{
			POLYFEM_SCOPED_TIMER("Transient Jacobian Check", check_time);
			std::tie(step, id, invalid_step) = max_time_step(
				dim(), bases_, geom_bases_, x0, x1, precision, jacobian_threshold_, max_depth_, max_iter_, &control_points_, degenerate_.get());
		}
		check_time_ += check_time;
		++check_calls_;
		if (step < 1)
			++capped_;

		logger().log(step == 0 ? spdlog::level::err : (step == 1. ? spdlog::level::trace : spdlog::level::debug),
					 "Jacobian max step size: {} at element {}, invalid step size: {}, runtime {} sec",
					 step, id, invalid_step, check_time);

		// Stop short of the certified step: a step taken all the way to it can
		// leave det J within rounding of zero.
		constexpr double margin = 0.9;
		return step < 1 ? margin * step : step;
	}

	bool InversionCheckForm::is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const
	{
		// Whole configurations (the augmented Lagrangian solver's projections).
		validate_rest();
		const auto [isvalid, id] = is_valid(
			dim(), bases_, geom_bases_, x1, jacobian_threshold_, max_depth_, max_iter_, &control_points_, degenerate_.get());
		return isvalid;
	}

	Eigen::VectorXd InversionCheckForm::value_per_element_unweighted(const Eigen::VectorXd &x) const
	{
		return Eigen::VectorXd::Zero(bases_.size());
	}

	void InversionCheckForm::finish()
	{
		if (check_calls_ > 0)
			logger().debug(
				"Inversion check: {} calls, {} capped steps, {:.3f}s total ({:.3f} ms/call)",
				check_calls_, capped_, check_time_, 1e3 * check_time_ / check_calls_);
		check_time_ = 0;
		check_calls_ = capped_ = 0;
	}
} // namespace polyfem::solver
