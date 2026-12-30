#include "FullNLProblem.hpp"
#include <polyfem/utils/Logger.hpp>

#include <polysolve/nonlinear/Criteria.hpp>

#include <spdlog/sinks/sink.h>

#include <algorithm>
#include <iterator>

namespace polyfem::solver
{
	namespace
	{
		/// True if some output of the logger writes this level. The logger's own
		/// level is always trace (see State::init_logger); its sinks filter.
		bool is_logged(const spdlog::level::level_enum level)
		{
			const auto &sinks = logger().sinks();
			return logger().should_log(level)
				   && std::any_of(sinks.begin(), sinks.end(), [&](const auto &sink) { return sink->should_log(level); });
		}
	} // namespace

	FullNLProblem::FullNLProblem(const std::vector<std::shared_ptr<Form>> &forms, const bool is_residual)
		: forms_(forms),
		  is_residual_(is_residual)
	{
	}

	double FullNLProblem::normalize_forms()
	{
		double total_weight = 0;
		for (const auto &f : forms_)
			total_weight += f->weight();

		logger().debug("Normalizing forms with scale: {}", total_weight);

		for (auto &f : forms_)
			f->set_scale(total_weight);

		return total_weight;
	}

	void FullNLProblem::init(const TVector &x)
	{
		for (auto &f : forms_)
			f->init(x);
	}

	void FullNLProblem::set_project_to_psd(bool project_to_psd)
	{
		for (auto &f : forms_)
			f->set_project_to_psd(project_to_psd);
	}

	void FullNLProblem::init_lagging(const TVector &x)
	{
		for (auto &f : forms_)
			f->init_lagging(x);
	}

	void FullNLProblem::update_lagging(const TVector &x, const int iter_num)
	{
		for (auto &f : forms_)
			f->update_lagging(x, iter_num);
	}

	int FullNLProblem::max_lagging_iterations() const
	{
		int max_lagging_iterations = 1;
		for (auto &f : forms_)
			max_lagging_iterations = std::max(max_lagging_iterations, f->max_lagging_iterations());
		return max_lagging_iterations;
	}

	bool FullNLProblem::uses_lagging() const
	{
		for (auto &f : forms_)
			if (f->uses_lagging())
				return true;
		return false;
	}

	void FullNLProblem::line_search_begin(const TVector &x0, const TVector &x1)
	{
		for (auto &f : forms_)
			f->line_search_begin(x0, x1);
	}

	void FullNLProblem::line_search_end()
	{
		for (auto &f : forms_)
			f->line_search_end();
	}

	double FullNLProblem::max_step_size(const TVector &x0, const TVector &x1)
	{
		double step = 1;
		for (auto &f : forms_)
			if (f->enabled())
				step = std::min(step, f->max_step_size(x0, x1));
		return step;
	}

	bool FullNLProblem::is_step_valid(const TVector &x0, const TVector &x1)
	{
		for (auto &f : forms_)
			if (f->enabled() && !f->is_step_valid(x0, x1))
				return false;
		return true;
	}

	bool FullNLProblem::is_step_acceptable(const TVector &x0, const TVector &x1)
	{
		for (auto &f : forms_)
			if (f->enabled() && !f->is_step_acceptable(x0, x1))
				return false;
		return true;
	}

	bool FullNLProblem::is_step_collision_free(const TVector &x0, const TVector &x1)
	{
		for (auto &f : forms_)
			if (f->enabled() && !f->is_step_collision_free(x0, x1))
				return false;
		return true;
	}

	double FullNLProblem::value(const TVector &x)
	{
		return energy(x, nullptr);
	}

	double FullNLProblem::energy(const TVector &x, EnergyComponents *components)
	{
		return sum_energies(forms_, x, components);
	}

	double FullNLProblem::sum_energies(const std::vector<std::shared_ptr<Form>> &forms, const TVector &x, EnergyComponents *components, double total)
	{
		for (const auto &form : forms)
		{
			if (!form->enabled())
				continue;
			const double term = form->value(x);
			total += term;
			if (components)
				components->emplace_back(form->energy_name(), term);
		}
		return total;
	}

	bool FullNLProblem::callback(const polysolve::nonlinear::Criteria &state, const TVector &x)
	{
		// Costs an energy evaluation, so only when it is written: with log level
		// trace, or in a log file (whose level is trace by default).
		if (!is_residual() && is_logged(spdlog::level::trace))
		{
			EnergyComponents components;
			const double total = energy(x, &components);
			fmt::memory_buffer terms;
			for (const auto &[name, term] : components)
				fmt::format_to(std::back_inserter(terms), ", {}={:.12g}", name, term);
			logger().trace("Energy after iteration {}: total={:.12g}{}", state.iterations, total, fmt::to_string(terms));
		}
		return true;
	}

	void FullNLProblem::gradient(const TVector &x, TVector &grad)
	{
		grad = TVector::Zero(x.size());
		for (auto &f : forms_)
		{
			if (!f->enabled())
				continue;
			TVector tmp;
			f->first_derivative(x, tmp);
			grad += tmp;
		}
	}

	void FullNLProblem::hessian(const TVector &x, THessian &hessian)
	{
		hessian.resize(x.size(), x.size());
		for (auto &f : forms_)
		{
			// second_derivative scales by weight(), so a form with weight 0 only adds zeros, and
			// merging them into the sum costs as much as a real term (e.g. soft terms switched
			// off during the AL phase)
			if (!f->enabled() || f->weight() == 0)
				continue;
			THessian tmp;
			f->second_derivative(x, tmp);
			if (tmp.nonZeros() == 0)
				continue;
			if (hessian.nonZeros() == 0)
				hessian.swap(tmp);
			else
				hessian += tmp;
		}
	}

	bool FullNLProblem::direction_needs_recompute()
	{
		bool r = false;
		for (auto &f : forms_)
			r = f->direction_needs_recompute() || r; // read every flag, so all reset
		return r;
	}

	bool FullNLProblem::rejection_kept_problem()
	{
		bool r = false;
		for (auto &f : forms_)
			r = f->rejection_kept_problem() || r; // read every flag, so all reset
		return r;
	}

	void FullNLProblem::solution_changed(const TVector &x)
	{
		for (auto &f : forms_)
			f->solution_changed(x);
	}

	void FullNLProblem::line_search_failed_after_rejection()
	{
		for (const auto &form : forms_)
			if (form->enabled())
				form->line_search_failed_after_rejection();
	}

	void FullNLProblem::post_step(const polysolve::nonlinear::PostStepData &data)
	{
		for (auto &f : forms_)
			f->post_step(data);
	}
} // namespace polyfem::solver
