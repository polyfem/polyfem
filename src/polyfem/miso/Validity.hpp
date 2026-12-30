#pragma once

// The conservative Jacobian checks formulated on miso, for one simplex element at a time:
// triangles and tetrahedra of order 1 to 4, given by Lagrange values or by Bernstein
// coefficients at the nodes of autogen::p_nodes_2d/3d (polyfem's node order). This header
// shows only Eigen and standard types; Validity.cpp is the one translation unit that includes
// miso (C++20, the SIMD flags of its interval library tight, directed rounding), see the
// CMakeLists.txt next to it. polyfem::utils::Jacobian wraps these per mesh.
//
// Every check runs under miso's own rounding regions, so the caller's rounding mode is
// untouched on return, on every path.

#include <Eigen/Core>

#include <limits>
#include <utility>

namespace polyfem::validity
{
	/// Default cap on the subdivision depth of a search, in Maubach rounds (miso's
	/// Parameters::maxDepth: a box this deep has had every edge halved that many times).
	constexpr unsigned default_max_depth = 40;
	/// The largest depth miso accepts (vertex coordinates stay exact in doubles).
	constexpr unsigned largest_max_depth = 52;

	/// The static check of one configuration.
	struct StaticResult
	{
		/// det J <= threshold somewhere, or the search gave up (gave_up): the element is
		/// not certified.
		bool invalid = false;
		/// The search hit its depth cap, its memory cap (1 GiB of boxes) or its iteration
		/// cap (max_iterations) before deciding; counts as invalid.
		bool gave_up = false;
		/// The cap that stopped it was the iteration cap (max_iterations).
		bool iteration_cap = false;
	};

	/// One set of control points of an element, its rest positions or a displacement: enclosures
	/// [lo, hi] of their coordinates at the nodes of autogen::p_nodes_*d(order) (polyfem's node
	/// order, one row per node, one column per coordinate), Lagrange values unless `bernstein`,
	/// Bernstein coefficients then; the rest and the displacements of one check may differ in
	/// basis. The rest set also carries the known zero of det J declared for the element, if any:
	/// det J vanishes to order zero_order > 0 at the local node `vertex`, a vertex of the simplex,
	/// because zero_order edge control points next to it coincide with it, a trusted identity of
	/// the Bernstein coefficients of the rest and of the displacements (so both need `bernstein`).
	/// The searches then certify det J > 0 on the rest of the element (miso's degenerateAt: the
	/// vertex is never sampled) and the threshold must be 0. zero_order 0 (vertex ignored) is no
	/// known zero: det J is compared with the threshold on the whole element. The known zero of a
	/// displacement set is ignored.
	struct ControlPoints
	{
		const Eigen::MatrixXd &lo;
		const Eigen::MatrixXd &hi;
		bool bernstein = false;
		int vertex = -1;
		unsigned zero_order = 0;
	};

	/// Certify det J > threshold over the whole element with control points rest + disp (each in
	/// its basis), the sum formed in interval arithmetic. max_iterations caps the boxes the search
	/// pops (0: no cap); a search that reaches it gives up (gave_up, iteration_cap).
	StaticResult static_check(
		int dim, int order,
		const Eigen::MatrixXd &local_nodes,
		const ControlPoints &rest,
		const ControlPoints &disp,
		double threshold,
		unsigned max_depth = default_max_depth,
		unsigned max_iterations = 0);

	/// The continuous check of a step: the first time t in [0, 1] at which det J <= threshold.
	struct ContinuousResult
	{
		/// det J > threshold is certified for every t < lower; infinite when the whole step
		/// is certified.
		double lower = std::numeric_limits<double>::infinity();
		/// A time at which det J <= threshold is certified at a vertex; infinite if none was
		/// found. At most lower + gap unless the search gave up.
		double upper = std::numeric_limits<double>::infinity();
		/// The search gave up (depth, memory or iteration cap) before deciding: lower is
		/// still certified, upper still a certified inversion.
		bool unresolved = false;
		/// The cap that stopped it was the iteration cap (max_iterations).
		bool iteration_cap = false;
	};

	/// Control points rest + disp0 at t = 0 and rest + disp1 at t = 1, the displacements in one
	/// basis, given as boxes [lo, hi] (every segment between the boxes is certified, which is how
	/// the check covers the rounding of the step the solver takes), the sums formed in interval
	/// arithmetic. gap is the width allowed for [lower, upper], except that a bracket containing
	/// t = 0 never settles (miso's requiredMinimum 0): lower ends positive, the step the solver
	/// can take, unless an inversion at t = 0 is certified (upper = 0) or the search gives up. A
	/// step valid throughout gives lower = upper = infinity. max_iterations caps the boxes the
	/// search pops (0: no cap); a search that reaches it gives up (iteration_cap).
	ContinuousResult continuous_check(
		int dim, int order,
		const Eigen::MatrixXd &local_nodes,
		const ControlPoints &rest,
		const ControlPoints &disp0,
		const ControlPoints &disp1,
		double threshold,
		double gap,
		unsigned max_depth = default_max_depth,
		unsigned max_iterations = 0);

	/// Bernstein coefficients of order target_order (at least `order`), as enclosures [lo, hi],
	/// of the map of order `order` with control points coeffs (the known zero unused): Lagrange
	/// values unless coeffs.bernstein, converted exactly up to rounding and degree-elevated to
	/// target_order. Rows of the result follow polyfem's node order of target_order
	/// (local_nodes_target).
	std::pair<Eigen::MatrixXd, Eigen::MatrixXd> bernstein_enclosure(
		int dim, int order, int target_order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &local_nodes_target,
		const ControlPoints &coeffs);
} // namespace polyfem::validity
