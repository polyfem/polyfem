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
										   const ElementInversionCheck check,
										   const double jacobian_threshold,
										   const unsigned max_iter)
		: n_bases_(n_bases), bases_(bases), geom_bases_(geom_bases), is_volume_(is_volume), check_(check),
		  jacobian_threshold_(jacobian_threshold), max_iter_(max_iter)
	{
		if (!is_conservative(check_))
			log_and_throw_error("InversionCheckForm needs a conservative check, not \"Discrete\"");
		// fail here, not in the line search, where the error counts as a rejected step
		utils::check_conservative_support(dim(), bases_, geom_bases_);
		rest_nodes_ = utils::rest_nodes(dim(), bases_, geom_bases_);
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
		const auto [isvalid, id, tree] = is_valid(
			dim(), bases_, geom_bases_, Eigen::VectorXd::Zero(n_bases_ * dim()),
			jacobian_threshold_, max_iter_, &rest_nodes_, degenerate_.get());
		if (!isvalid)
			log_and_throw_error("Initial state has inverted elements (element {})!", id);
		rest_validated_ = true;
	}

	bool InversionCheckForm::is_step_acceptable(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const
	{
		// Runs only on steps that already passed the line search's descent
		// criteria, as the elastic form's static check does.
		if (check_ != ElementInversionCheck::ConservativeStatic)
			return true;
		validate_rest();

		double check_time = 0;
		bool isvalid = false;
		int id = -1;
		Tree witness;
		{
			POLYFEM_SCOPED_TIMER("Static Jacobian Check", check_time);
			std::tie(isvalid, id, witness) = is_valid(
				dim(), bases_, geom_bases_, x1, jacobian_threshold_, max_iter_, &rest_nodes_, degenerate_.get());
		}
		check_time_ += check_time;
		++check_calls_;
		if (isvalid)
			return true;

		// Also when the check could not decide (id < 0): stay on the safe side.
		++rejections_;
		kept_ = true;
		logger().debug("Static Jacobian check rejected step at element {} (witness depth {}); backtracking", id, witness.depth());
		return false;
	}

	double InversionCheckForm::max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const
	{
		if (check_ != ElementInversionCheck::ConservativeContinuous)
			return 1;
		validate_rest();

		// As in ElasticForm::max_step_size(): the largest gap allowed between
		// the certified step and the first inversion, as a fraction of the step.
		constexpr double precision = 1e-2;

		double step, invalid_step, check_time = 0;
		int id;
		Tree tree;
		{
			POLYFEM_SCOPED_TIMER("Transient Jacobian Check", check_time);
			std::tie(step, id, invalid_step, tree) = max_time_step(
				dim(), bases_, geom_bases_, x0, x1, precision, jacobian_threshold_, max_iter_, &rest_nodes_, degenerate_.get());
		}
		check_time_ += check_time;
		++check_calls_;
		if (step < 1)
			++rejections_;

		logger().log(step == 0 ? spdlog::level::err : (step == 1. ? spdlog::level::trace : spdlog::level::debug),
					 "Jacobian max step size: {} at element {}, invalid step size: {}, runtime {} sec, tree depth {}",
					 step, id, invalid_step, check_time, tree.depth());

		// Stop short of the certified step, as ElasticForm does: a step taken all
		// the way to it can leave det J within rounding of zero.
		constexpr double margin = 0.9;
		return step < 1 ? margin * step : step;
	}

	bool InversionCheckForm::is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const
	{
		// Whole configurations (the augmented Lagrangian solver's projections).
		validate_rest();
		const auto [isvalid, id, tree] = is_valid(
			dim(), bases_, geom_bases_, x1, jacobian_threshold_, max_iter_, &rest_nodes_, degenerate_.get());
		return isvalid;
	}

	bool InversionCheckForm::rejection_kept_problem()
	{
		const bool r = kept_;
		kept_ = false;
		return r;
	}

	Eigen::VectorXd InversionCheckForm::value_per_element_unweighted(const Eigen::VectorXd &x) const
	{
		return Eigen::VectorXd::Zero(bases_.size());
	}

	void InversionCheckForm::finish()
	{
		if (check_calls_ > 0)
			logger().debug(
				"Inversion check ({}): {} calls, {} {}, {:.3f}s total ({:.3f} ms/call)",
				check_ == ElementInversionCheck::ConservativeStatic ? "static" : "continuous",
				check_calls_, rejections_,
				check_ == ElementInversionCheck::ConservativeStatic ? "rejected steps" : "capped steps",
				check_time_, 1e3 * check_time_ / check_calls_);
		check_time_ = 0;
		check_calls_ = rejections_ = 0;
		kept_ = false;
	}
} // namespace polyfem::solver
