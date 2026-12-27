#pragma once

#include <polyfem/Common.hpp>

#include <string>

namespace polyfem::experiments
{
	/// Experimental options from the "experiments" section of the input JSON.
	/// They are read once when a variational form is initialized and apply to
	/// the whole process. All of them are off by default.
	struct Settings
	{
		/// AMIPS takes det F from the robust (certified) evaluation the
		/// conservative inversion checks use, as the ratio of the reference
		/// dets of the deformed and rest maps, instead of from F in floating
		/// point. Only with a conservative inversion check.
		bool robust_jacobian = false;

		/// Softening of AMIPS: tr(F^T F) is replaced by
		/// S(T) = T + eps (1 - T / eps)^3 for T < eps (C2, S >= T, so the
		/// energy keeps its minimum). 0 = off. Robust path only, so it needs
		/// robust_jacobian.
		double softening_eps = 0;

		/// AMIPS energy minus its pointwise minimum (d/n)^power (the value at
		/// the rest pose, or any similarity), so the energy is 0 at rest
		/// instead of a large constant. Value only: gradient and Hessian are
		/// unchanged.
		bool subtract_rest_value = false;

		/// Adaptive elastic stiffness, the strategy of IPC's adaptive barrier
		/// stiffness applied to the elastic form's weight kappa (a multiplier
		/// on the configured material weight): at the start of each nonlinear
		/// solve, kappa = -(g_E . g_B) / |g_B|^2 (g_B the elastic gradient at
		/// kappa = 1, g_E the sum of the other forms' gradients), clamped to
		/// [1, max_scale] (1 if g_B = 0); after each accepted step, kappa is
		/// doubled (up to max_scale) if the smallest det F over the elastic
		/// form's quadrature points is below det_threshold and decreasing.
		struct AdaptiveElasticStiffness
		{
			bool enabled = false;
			double max_scale = 100;
			double det_threshold = 1e-9;
		} adaptive_elastic_stiffness;

		/// When the continuous inversion check cuts a step, refine the blocking
		/// element's quadrature at x0 (as an accepted capped step would) and,
		/// if that changed the quadrature, have the solver recompute the
		/// direction at x0 instead of taking the truncated step; at most
		/// max_retries times between accepted steps. With the static check, a
		/// rejected step that refined the quadrature likewise recomputes the
		/// direction instead of counting as a failed line search (which moves
		/// on to the next descent strategy; past max_retries it still does),
		/// and a rejection that changes nothing (the check gave up, or nothing
		/// left to refine) lets the line search back off along the current
		/// direction, as the continuous check would cap the step. Needs
		/// polysolve with Problem::direction_needs_recompute and
		/// Problem::rejection_kept_problem (cmake/patches/
		/// polysolve_direction_recompute.patch).
		struct CheckInversionRetry
		{
			bool enabled = false;
			int max_retries = 5;
		} check_inversion_retry;

		/// Deep-leaf quadrature, 0 = off. When the continuous inversion check
		/// caps a step (or the static one rejects it), the element's quadrature
		/// follows the check's witness in full down to this depth (instead of
		/// two levels per capped step); a witness deeper than that gives its
		/// leaf a single point with the leaf's whole mass at the minimum of
		/// det F in the leaf: in a leaf touching a degenerate corner, a
		/// directional node (the limit of F at the corner along the direction
		/// within the leaf that minimizes its determinant).
		int deep_leaf_depth = 0;

		/// Directory for the energy trace CSV files (solver/EnergyTrace.hpp);
		/// empty = off.
		std::string energy_trace;

		/// Factor on the weights of the soft constraints (QuadraticPenaltyForm)
		/// during the augmented Lagrangian phase; the weights are restored for
		/// the solve in the reduced space. 0 = the AL phase sees only the
		/// elastic energy and the hard constraints, so the soft terms cannot
		/// pull against them.
		double al_soft_scale = 1;
	};

	/// The process-wide settings.
	Settings &settings();

	/// Set settings() from the "experiments" section (missing keys keep their defaults).
	void set_from_json(const json &args);
} // namespace polyfem::experiments
