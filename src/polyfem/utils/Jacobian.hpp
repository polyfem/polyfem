#pragma once

#include <polyfem/basis/ElementBases.hpp>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace polyfem::utils
{
	/// @brief An element allowed a zero of det J at one corner: the edge
	/// control points listed in @p near_nodes (local indices, one per incident
	/// edge, next to the corner) coincide with the corner's control point, so
	/// det J vanishes at the corner to order near_nodes.size(). vertex < 0
	/// means none.
	struct DegenerateCorner
	{
		int vertex = -1;
		std::vector<int> near_nodes;
	};

	/// @brief Vertices of child @p i of the reference simplex under the
	/// regular 1:2^dim split used for quadrature refinement, in the
	/// parent's reference coordinates. Rows are vertices.
	Eigen::MatrixXd refined_nodes(const int dim, const int i);

	/// @brief Read degenerate corners from a file of directed edges, one pair
	/// "corner adjacent" of zero-based input mesh point rows per line: the
	/// corner, and the control point next to it on an incident edge that
	/// collapses onto it. Elements must be cubic simplices (P3 triangles: one
	/// collapsed control point per corner; P3 tetrahedra: one or two) with
	/// unconstrained node numbering, and every listed edge must belong to
	/// some element.
	/// @param input_to_node input mesh point row to polyfem node
	/// @return one entry per element
	std::vector<DegenerateCorner> read_degenerate_edges(
		const std::string &path,
		const Eigen::VectorXi &input_to_node,
		const std::vector<basis::ElementBases> &bases);

	/// @brief Data for the degenerate conservative checks.
	///
	/// When these are given, every element is checked with the degenerate
	/// checks (P3, Bernstein control points, det J compared with 0, the known
	/// zero of a marked element's corner declared to the search, which never
	/// samples that corner and certifies det J > 0 on the rest of the element),
	/// whether marked or not, so that all elements are treated the same way: an
	/// unmarked element goes through the same search with no known zero.
	///
	/// The solver entry points (is_valid, count_invalid, max_time_step) read
	/// the displacement of each control point from its dof, require the
	/// collapse to hold in it (a collapsed control point has exactly the
	/// displacement of its corner, else they throw), and accept only the
	/// threshold 0, since det J vanishes at a collapsed corner.
	struct DegenerateMesh
	{
		int dim = 0;
		/// Control points per element (10 or 20).
		int n_per = 0;
		/// One per element.
		std::vector<DegenerateCorner> corners;
		/// Bernstein coefficients of the rest geometry, of order 3, as
		/// enclosures [rest_lo, rest_hi]: row e * n_per + i is local control
		/// point i of element e, in polyfem's node order.
		Eigen::MatrixXd rest_lo, rest_hi;
		/// Displacement dof of each of those control points: the global node
		/// whose displacement is that Bernstein coefficient.
		std::vector<int> dofs;

		bool empty() const { return corners.empty(); }
	};

	/// @brief Validate the discretization for the degenerate checks and build
	/// their data. The displacement must be a Bernstein basis of order 3 with
	/// one global node of weight 1 per local basis function; the geometry
	/// may be Lagrange or Bernstein of order at most 3 (its Bernstein
	/// coefficients are computed in interval arithmetic and degree-elevated).
	/// Declared corners are TRUSTED exact geometric identities, not checked:
	/// each adjacent control receives the corner's interval after conversion.
	/// Incorrect declarations change the geometry that is certified.
	DegenerateMesh make_degenerate_mesh(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		std::vector<DegenerateCorner> corners);

	/// @brief Default cap on the subdivision depth of the conservative checks,
	/// in Maubach rounds (miso's Parameters::maxDepth: a box this deep has had
	/// every edge halved that many times; at most 52). A search that reaches it
	/// gives up on the box, which counts as a violation.
	constexpr unsigned conservative_default_max_depth = 40;
	/// Default iteration cap of the conservative checks: the boxes one element's search may
	/// pop (miso's Parameters::maxIterations) before it gives up, 0 for no cap. The static
	/// check then counts the element as invalid, as at the depth cap; the continuous check
	/// caps the step at what is certified by then.
	constexpr unsigned conservative_default_max_iter = 100000;

	/// @brief Elements whose validity is not certified in configuration @p u
	/// (det J <= 0 somewhere, or the search gave up). Diagnostics only.
	/// @param rest Rest positions from rest_nodes(); computed here if null.
	std::vector<int> count_invalid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const unsigned max_depth = conservative_default_max_depth,
		const unsigned max_iter = conservative_default_max_iter,
		const Eigen::MatrixXd *rest = nullptr,
		const DegenerateMesh *degenerate = nullptr);

	/// @brief Certify that no element of configuration @p u is inverted
	/// (det J > @p threshold everywhere on every element).
	/// @return (valid, id of the lowest invalid element or -1). When the
	///         search gives up (depth, memory or iteration cap), the element
	///         counts as invalid.
	/// @param max_depth Depth cap, see conservative_default_max_depth.
	/// @param max_iter Iteration cap, see conservative_default_max_iter.
	/// @param rest Rest positions from rest_nodes(); computed here if null.
	/// @param degenerate If given, use the degenerate checks (DegenerateMesh)
	///        for every element; @p rest is then unused, and @p threshold must
	///        be 0.
	std::pair<bool, int> is_valid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const double threshold = 0,
		const unsigned max_depth = conservative_default_max_depth,
		const unsigned max_iter = conservative_default_max_iter,
		const Eigen::MatrixXd *rest = nullptr,
		const DegenerateMesh *degenerate = nullptr);

	/// The status of check_cubic_tet_static().
	enum class StaticJacobianStatus
	{
		Valid,
		Invalid,
		Inconclusive,
	};

	/// @brief The static check of is_valid() on one cubic tetrahedron (for tools).
	/// @param rest Rest positions of the 20 Lagrange nodes, in the order of
	///        autogen::p_nodes_3d(3), one row per node.
	/// @param displacement Displacements of the same nodes.
	/// @param threshold As in is_valid().
	/// @param max_iter Iteration cap of the search, see conservative_default_max_iter;
	///        the depth cap is conservative_default_max_depth.
	/// @return The status (Inconclusive when the search gave up).
	StaticJacobianStatus check_cubic_tet_static(
		const Eigen::MatrixXd &rest, const Eigen::MatrixXd &displacement,
		double threshold, unsigned max_iter);

	/// @brief Rest positions of every element's control points: the nodes of
	/// order max(displacement, geometry), mapped by the geometry. Compute it
	/// once (in round-to-nearest) and pass it to the checks below, so they all
	/// see the same numbers.
	Eigen::MatrixXd rest_nodes(const int dim, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases);

	/// @brief Displacement of every element's control points. When the
	/// displacement basis is nodal at those points (conforming, of the
	/// control-point order) each is an entry of @p u, copied; otherwise it is
	/// evaluated there, which rounds. @p exact reports which.
	Eigen::MatrixXd displacement_nodes(const int dim, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases, const Eigen::VectorXd &u, bool *exact = nullptr);

	/// @brief [lo, hi] with each entry of @p x widened by @p n representable
	/// values on each side (hocgv-miso fix.pdf, steps 2-3).
	std::pair<Eigen::MatrixXd, Eigen::MatrixXd> fatten(const Eigen::MatrixXd &x, const int n);

	/// @brief Largest fraction of the step u1 -> u2 over which no element
	/// inverts. The displacements are widened as in hocgv-miso fix.pdf (u1 by
	/// one representable value, u2 by two), so the certificate also covers the
	/// correctly rounded configuration the solver takes after capping the
	/// step, not just the exact segment.
	/// @return (step, id of the element that caps it or -1, time at which that
	///         element is certified inverted).
	///         step is 1 when the whole step is certified; it is certified for
	///         every fraction below it, and lies within @p precision of the
	///         inversion time unless the search gave up.
	/// @param precision Width allowed for the bracket around the first
	///        inversion time (miso's Parameters::gap).
	/// @param max_depth Depth cap, see conservative_default_max_depth.
	/// @param max_iter Iteration cap of each element's search, see conservative_default_max_iter.
	/// @param rest Rest positions from rest_nodes(); computed here if null.
	/// @param degenerate As in is_valid().
	std::tuple<double, int, double> max_time_step(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u1,
		const Eigen::VectorXd &u2,
		double precision = .25,
		double threshold = 0,
		const unsigned max_depth = conservative_default_max_depth,
		const unsigned max_iter = conservative_default_max_iter,
		const Eigen::MatrixXd *rest = nullptr,
		const DegenerateMesh *degenerate = nullptr);

} // namespace polyfem::utils
