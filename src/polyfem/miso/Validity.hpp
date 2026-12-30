#pragma once

// The conservative Jacobian checks formulated on miso, for one simplex element at a time:
// triangles and tetrahedra of order 1 to 4 (the Lagrange node order of
// autogen::p_nodes_2d/3d). This header shows only Eigen and standard types; Validity.cpp is
// the one translation unit that includes miso (C++20, the SIMD flags of its interval library
// tight, directed rounding), see the CMakeLists.txt next to it. polyfem::utils::Jacobian wraps these per mesh.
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

	/// Whether the checks cover elements of this dimension and order: triangles (dim 2)
	/// and tetrahedra (dim 3) of order 1 to 4.
	bool supported(int dim, int order);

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
		/// Reference coordinates of a vertex where det J <= threshold is certified, or,
		/// when the search gave up, the newest vertex (never the known zero) of the deepest
		/// box a shallow search leaves undecided; empty when valid, or when nothing is known
		/// (order 1: a constant det J).
		Eigen::RowVectorXd witness;
		/// Boxes the search looked at.
		unsigned boxes = 0;
	};

	/// Certify det J > threshold over the whole element with control points rest + disp
	/// (polyfem node order, one row per node, as local_nodes = autogen::p_nodes_*d(order)),
	/// the sum formed in interval arithmetic. max_iterations caps the boxes the search pops
	/// (0: no cap); a search that reaches it gives up (gave_up, iteration_cap).
	StaticResult static_check(
		int dim, int order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest,
		const Eigen::MatrixXd &disp,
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
		/// Reference coordinates of the vertex where upper is certified; empty if none.
		Eigen::RowVectorXd witness;
		/// Boxes the search looked at.
		unsigned boxes = 0;
	};

	/// Control points rest + d0 at t = 0 and rest + d1 at t = 1, the displacements given as
	/// boxes [lo, hi] (every segment between the boxes is certified, which is how the check
	/// covers the rounding of the step the solver takes), the sums formed in interval
	/// arithmetic. gap is the width allowed for [lower, upper], except that a bracket containing
	/// t = 0 never settles (miso's requiredMinimum 0): lower ends positive, the step the solver
	/// can take, unless an inversion at t = 0 is certified (upper = 0) or the search gives up. A
	/// step valid throughout gives lower = upper = infinity. max_iterations caps the boxes the
	/// search pops (0: no cap); a search that reaches it gives up (iteration_cap).
	ContinuousResult continuous_check(
		int dim, int order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest,
		const Eigen::MatrixXd &disp0_lo, const Eigen::MatrixXd &disp0_hi,
		const Eigen::MatrixXd &disp1_lo, const Eigen::MatrixXd &disp1_hi,
		double threshold,
		double gap,
		unsigned max_depth = default_max_depth,
		unsigned max_iterations = 0);

	/// The checks of a cubic element given by Bernstein coefficients, as polyfem::utils'
	/// DegenerateMesh holds them (polyfem's cubic node order, local_nodes =
	/// autogen::p_nodes_*d(3)): coefficients in [rest_lo, rest_hi] plus the displacement, the
	/// sums formed in interval arithmetic, det J compared with 0. A marked element (order > 0)
	/// has a known zero of det J at its local node `vertex`, a vertex of the simplex: `order`
	/// edge control points next to that vertex coincide with it (a trusted identity of the
	/// coefficients given here), so det J vanishes there to order `order`, and the search
	/// certifies det J > 0 on the rest of the element (miso's degenerateAt: the vertex is never
	/// sampled, never a witness). order 0 (vertex ignored): no known zero, the same search as
	/// static_check / continuous_check on these control points.
	///@{
	StaticResult static_check_bernstein(
		int dim,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest_lo, const Eigen::MatrixXd &rest_hi,
		const Eigen::MatrixXd &disp,
		int vertex, unsigned order,
		unsigned max_depth = default_max_depth,
		unsigned max_iterations = 0);

	/// The displacements at t = 0 and t = 1 as boxes, as in continuous_check.
	ContinuousResult continuous_check_bernstein(
		int dim,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest_lo, const Eigen::MatrixXd &rest_hi,
		const Eigen::MatrixXd &disp0_lo, const Eigen::MatrixXd &disp0_hi,
		const Eigen::MatrixXd &disp1_lo, const Eigen::MatrixXd &disp1_hi,
		int vertex, unsigned order,
		double gap,
		unsigned max_depth = default_max_depth,
		unsigned max_iterations = 0);
	///@}

	/// Cubic Bernstein coefficients, as enclosures [lo, hi], of the map of order `order`
	/// (at most 3) whose coefficients are in [coeffs_lo, coeffs_hi] (polyfem node order of
	/// that order, local_nodes): Lagrange values unless `bernstein`, converted exactly up to
	/// rounding and degree-elevated to 3. Rows of the result follow polyfem's cubic node
	/// order (local_nodes3).
	std::pair<Eigen::MatrixXd, Eigen::MatrixXd> degenerate_bernstein_enclosure(
		int dim, int order, bool bernstein,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &local_nodes3,
		const Eigen::MatrixXd &coeffs_lo, const Eigen::MatrixXd &coeffs_hi);
} // namespace polyfem::validity
