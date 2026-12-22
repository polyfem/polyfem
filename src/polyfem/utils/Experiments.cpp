#include "Experiments.hpp"

#include <polyfem/utils/Logger.hpp>

namespace polyfem::experiments
{
	Settings &settings()
	{
		static Settings s;
		return s;
	}

	void set_from_json(const json &args)
	{
		Settings s;
		if (args.contains("experiments") && args["experiments"].is_object())
		{
			const json &e = args["experiments"];
			s.robust_jacobian = e.value("robust_jacobian", s.robust_jacobian);
			s.softening_eps = e.value("softening_eps", s.softening_eps);
			s.subtract_rest_value = e.value("subtract_rest_value", s.subtract_rest_value);
			if (e.contains("adaptive_elastic_stiffness") && e["adaptive_elastic_stiffness"].is_object())
			{
				const json &a = e["adaptive_elastic_stiffness"];
				auto &t = s.adaptive_elastic_stiffness;
				t.enabled = a.value("enabled", t.enabled);
				t.max_scale = a.value("max_scale", t.max_scale);
				t.det_threshold = a.value("det_threshold", t.det_threshold);
			}
			if (e.contains("check_inversion_retry") && e["check_inversion_retry"].is_object())
			{
				const json &r = e["check_inversion_retry"];
				auto &t = s.check_inversion_retry;
				t.enabled = r.value("enabled", t.enabled);
				t.max_retries = r.value("max_retries", t.max_retries);
			}
			s.energy_trace = e.value("energy_trace", s.energy_trace);
			s.deep_leaf_depth = e.value("deep_leaf_depth", s.deep_leaf_depth);
			s.al_soft_scale = e.value("al_soft_scale", s.al_soft_scale);
		}
		settings() = s;

		if (s.subtract_rest_value)
			logger().info("Experiments: AMIPS rest value subtracted");
		if (s.al_soft_scale != 1)
			logger().info("Experiments: soft constraint weights scaled by {} during the augmented Lagrangian phase", s.al_soft_scale);
		if (s.adaptive_elastic_stiffness.enabled)
			logger().info("Experiments: adaptive elastic stiffness, kappa in [1, {}], doubling below det F {}",
						  s.adaptive_elastic_stiffness.max_scale, s.adaptive_elastic_stiffness.det_threshold);
		if (s.deep_leaf_depth > 0)
			logger().info("Experiments: deep-leaf quadrature, refinement to depth {} then directional nodes at degenerate corners", s.deep_leaf_depth);
		if (s.check_inversion_retry.enabled)
			logger().info("Experiments: recompute the direction when the inversion check cuts a step (at most {} times per step)",
						  s.check_inversion_retry.max_retries);

		if (s.robust_jacobian)
			logger().info("Experiments: robust det J in AMIPS");
		if (s.softening_eps > 0)
		{
			if (s.robust_jacobian)
				logger().info("Experiments: AMIPS softening, eps = {}", s.softening_eps);
			else
				logger().warn("Experiments: softening_eps is ignored without robust_jacobian");
		}
	}
} // namespace polyfem::experiments
