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
			if (e.contains("bernstein_validity") && e["bernstein_validity"].is_object())
			{
				const json &b = e["bernstein_validity"];
				auto &t = s.bernstein_validity;
				t.enabled = b.value("enabled", t.enabled);
				t.mode = b.value("mode", t.mode);
				t.kappa = b.value("kappa", t.kappa);
				t.s_hat = b.value("s_hat", t.s_hat);
				t.tau = b.value("tau", t.tau);
				t.max_depth = b.value("max_depth", t.max_depth);
				t.certify_depth = b.value("certify_depth", t.certify_depth);
				t.rough_ratio = b.value("rough_ratio", t.rough_ratio);
				t.rel_tol = b.value("rel_tol", t.rel_tol);
				t.refine = b.value("refine", t.refine);
				t.project_hessian = b.value("project_hessian", t.project_hessian);
				t.quadrature_order = b.value("quadrature_order", t.quadrature_order);
				t.sync_elastic_quadrature = b.value("sync_elastic_quadrature", t.sync_elastic_quadrature);
				t.final_check = b.value("final_check", t.final_check);
				t.adaptive_kappa = b.value("adaptive_kappa", t.adaptive_kappa);
				t.kappa_max = b.value("kappa_max", t.kappa_max);
				t.kappa_threshold = b.value("kappa_threshold", t.kappa_threshold);
				t.leaf_weight = b.value("leaf_weight", t.leaf_weight);
				t.element_weight = b.value("element_weight", t.element_weight);
				t.diagnostics = b.value("diagnostics", t.diagnostics);
			}
			if (e.contains("penalty_continuation") && e["penalty_continuation"].is_object())
			{
				const json &c = e["penalty_continuation"];
				auto &t = s.penalty_continuation;
				t.enabled = c.value("enabled", t.enabled);
				t.initial_scale = c.value("initial_scale", t.initial_scale);
				t.factor = c.value("factor", t.factor);
				t.max_iterations = c.value("max_iterations", t.max_iterations);
				t.rel_grad_norm_tol = c.value("rel_grad_norm_tol", t.rel_grad_norm_tol);
			}
			s.energy_trace = e.value("energy_trace", s.energy_trace);
			s.deep_leaf_depth = e.value("deep_leaf_depth", s.deep_leaf_depth);
		}
		settings() = s;

		if (s.subtract_rest_value)
			logger().info("Experiments: AMIPS rest value subtracted");
		if (s.adaptive_elastic_stiffness.enabled)
			logger().info("Experiments: adaptive elastic stiffness, kappa in [1, {}], doubling below det F {}",
						  s.adaptive_elastic_stiffness.max_scale, s.adaptive_elastic_stiffness.det_threshold);
		if (s.deep_leaf_depth > 0)
			logger().info("Experiments: deep-leaf quadrature, refinement to depth {} then directional nodes at degenerate corners", s.deep_leaf_depth);
		if (s.check_inversion_retry.enabled)
			logger().info("Experiments: recompute the direction when the inversion check cuts a step (at most {} times per step)",
						  s.check_inversion_retry.max_retries);

		if (s.bernstein_validity.enabled)
			logger().info("Experiments: Bernstein validity certificate, mode {}", s.bernstein_validity.mode);
		if (s.penalty_continuation.enabled)
			logger().info("Experiments: penalty continuation from scale {} by factor {} ({} iterations per stage, relative gradient tolerance {})",
						  s.penalty_continuation.initial_scale, s.penalty_continuation.factor, s.penalty_continuation.max_iterations, s.penalty_continuation.rel_grad_norm_tol);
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
