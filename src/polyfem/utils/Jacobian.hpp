#pragma once

#include <polyfem/basis/ElementBases.hpp>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace polyfem::io
{
	class ResourceIO;
}

namespace polyfem::utils
{
	/// @brief The reference nodes of a triangle (@p dim 2) or tetrahedron (@p dim 3)
	/// of @p order 1 to 4, in polyfem's node order (autogen::p_nodes_*d), computed
	/// once; throws for any other element, the only ones the conservative checks
	/// cover.
	const Eigen::MatrixXd &control_point_nodes(const int dim, const int order);

	/// @brief One element's control points, as the conservative checks see
	/// them: the nodes of order max(displacement, geometry). The displacement
	/// is given at them in its own basis, Lagrange values (the displacement
	/// polynomial at the nodes) or, for a Bernstein displacement basis of at
	/// least the geometry's order, its Bernstein coefficients (its dofs as
	/// they are). The rest is always the geometry's Bernstein coefficients of
	/// that order, converted and degree-elevated in interval arithmetic, so
	/// that every rounding of the conversion is enclosed; the checks take both
	/// as they are.
	struct ElementControlPoints
	{
		int order = 0;
		/// The lower end of the enclosure [rest, rest_hi] of the geometry's
		/// Bernstein coefficients, one row per control point (without miso,
		/// the geometry's positions at the nodes, and rest_hi = rest).
		Eigen::MatrixXd rest;
		/// Global node whose displacement each control point copies: the
		/// displacement basis is nodal there (a conforming Lagrange basis of
		/// the control point order) or Bernstein with unconstrained nodes;
		/// empty when the displacement has to be evaluated instead.
		std::vector<int> nodes;
		/// The displacement's control points are Bernstein coefficients.
		bool bernstein = false;
		/// The upper end of the rest enclosure.
		Eigen::MatrixXd rest_hi;
	};

	ElementControlPoints element_control_points(const int dim, const basis::ElementBases &basis, const basis::ElementBases &gbasis);

	/// @brief Control points of every element, to compute once and reuse.
	std::vector<ElementControlPoints> element_control_points(const int dim, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases);

	/// @brief Displacement of one element's control points in configuration
	/// @p u: an entry of @p u per control point when the displacement basis
	/// is nodal or Bernstein there (ElementControlPoints::nodes), copied;
	/// otherwise evaluated there, which rounds. The same numbers the checks
	/// certify.
	Eigen::MatrixXd control_point_displacement(const int dim, const ElementControlPoints &cp, const basis::ElementBases &basis, const basis::ElementBases &gbasis, const Eigen::Ref<const Eigen::VectorXd> &u);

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

	/// @brief Read degenerate corners from the resource @p path of @p resources,
	/// a matrix of two integer columns, one directed edge "corner adjacent" of
	/// zero-based input mesh point rows per row: the corner, and the control
	/// point next to it on an incident edge that collapses onto it. Elements
	/// must be simplices of one order (triangles: one collapsed control point
	/// per corner; tetrahedra: one or two) with unconstrained node numbering,
	/// and every listed edge must belong to some element.
	/// @param input_to_node input mesh point row to polyfem node
	/// @return one entry per element
	std::vector<DegenerateCorner> read_degenerate_edges(
		const io::ResourceIO &resources,
		const std::string &path,
		const Eigen::VectorXi &input_to_node,
		const int dim,
		const std::vector<basis::ElementBases> &bases);

	/// @brief Data for the degenerate conservative checks.
	///
	/// When these are given, every element is checked on its Bernstein control
	/// points with det J compared with 0, the known zero of a marked element's
	/// corner declared to the search, which never samples that corner and
	/// certifies det J > 0 on the rest of the element, whether marked or not,
	/// so that all elements are treated the same way: an unmarked element goes
	/// through the same search with no known zero.
	///
	/// The solver entry points (is_valid, count_invalid, max_time_step) read
	/// the displacement of each control point from its dof, require the
	/// collapse to hold in it (a collapsed control point has exactly the
	/// displacement of its corner, else they throw), and accept only the
	/// threshold 0, since det J vanishes at a collapsed corner.
	struct DegenerateMesh
	{
		int dim = 0;
		/// The order of every element.
		int order = 0;
		/// One per element.
		std::vector<DegenerateCorner> corners;
		/// The Bernstein control points of every element (bernstein set, the
		/// rest enclosure of the geometry, the displacement dofs as nodes),
		/// with a collapsed control point given its corner's rest enclosure.
		std::vector<ElementControlPoints> control_points;

		bool empty() const { return corners.empty(); }
	};

	/// @brief Validate the discretization for the degenerate checks and build
	/// their data. The displacement must be a Bernstein basis of one order with
	/// one global node of weight 1 per local basis function; the geometry
	/// may be Lagrange or Bernstein of at most that order (its Bernstein
	/// coefficients are computed in interval arithmetic and degree-elevated).
	/// Declared corners are TRUSTED exact geometric identities, not checked:
	/// each adjacent control receives the corner's interval after conversion.
	/// Incorrect declarations change the geometry that is certified.
	DegenerateMesh make_degenerate_mesh(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		std::vector<DegenerateCorner> corners);

	/// @brief The displacement dofs a degenerate mesh identifies, as pairs
	/// (corner dof, collapsed dof) for NLProblem::set_dof_identifications:
	/// a collapsed control point moves with its corner.
	std::vector<std::pair<int, int>> dof_identifications(const DegenerateMesh &m);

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
	/// @param control_points Control points from element_control_points();
	///        computed here if null.
	std::vector<int> count_invalid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const unsigned max_depth = conservative_default_max_depth,
		const unsigned max_iter = conservative_default_max_iter,
		const std::vector<ElementControlPoints> *control_points = nullptr,
		const DegenerateMesh *degenerate = nullptr);

	/// @brief Certify that no element of configuration @p u is inverted
	/// (det J > @p threshold everywhere on every element).
	/// @return (valid, id of the lowest invalid element or -1). When the
	///         search gives up (depth, memory or iteration cap), the element
	///         counts as invalid.
	/// @param max_depth Depth cap, see conservative_default_max_depth.
	/// @param max_iter Iteration cap, see conservative_default_max_iter.
	/// @param control_points Control points from element_control_points();
	///        computed here if null.
	/// @param degenerate If given, use the degenerate checks (DegenerateMesh)
	///        for every element; @p control_points is then unused, and
	///        @p threshold must be 0.
	std::pair<bool, int> is_valid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const double threshold = 0,
		const unsigned max_depth = conservative_default_max_depth,
		const unsigned max_iter = conservative_default_max_iter,
		const std::vector<ElementControlPoints> *control_points = nullptr,
		const DegenerateMesh *degenerate = nullptr);

	/// The status of check_element_static().
	enum class StaticJacobianStatus
	{
		Valid,
		Invalid,
		Inconclusive,
	};

	/// @brief The static check of is_valid() on one simplex element of any
	/// supported dimension and order (for tools).
	/// @param order The element's order, 1 to 4.
	/// @param rest Rest positions of the Lagrange nodes, in the order of
	///        control_point_nodes(dim, order), one row per node: the dimension is
	///        the number of columns.
	/// @param displacement Displacements of the same nodes.
	/// @param threshold As in is_valid().
	/// @param max_iter Iteration cap of the search, see conservative_default_max_iter;
	///        the depth cap is conservative_default_max_depth.
	/// @return The status (Inconclusive when the search gave up).
	StaticJacobianStatus check_element_static(
		const int order, const Eigen::MatrixXd &rest, const Eigen::MatrixXd &displacement,
		double threshold, unsigned max_iter);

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
	/// @param control_points Control points from element_control_points();
	///        computed here if null.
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
		const std::vector<ElementControlPoints> *control_points = nullptr,
		const DegenerateMesh *degenerate = nullptr);

} // namespace polyfem::utils
