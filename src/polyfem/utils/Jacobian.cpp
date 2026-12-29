#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/par_for.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include "Jacobian.hpp"
#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/io/Evaluator.hpp>

#include <fstream>
#include <map>
#include <set>
#include <sstream>

#ifdef POLYFEM_WITH_MISO
// The checks themselves, formulated on miso one element at a time; this file
// maps polyfem's meshes and control points onto them.
#include <polyfem/miso/Validity.hpp>
#endif

using namespace polyfem::assembler;

namespace polyfem::utils
{
	namespace
	{
		/// The reference nodes of a simplex of this order, in polyfem's order,
		/// computed once per (dim, order): the checks read them for every
		/// element.
		const Eigen::MatrixXd &control_point_nodes(const int dim, const int order)
		{
			static std::mutex mutex;
			static std::map<std::pair<int, int>, Eigen::MatrixXd> cache;
			const std::lock_guard<std::mutex> lock(mutex);
			auto it = cache.find({dim, order});
			if (it == cache.end())
			{
				Eigen::MatrixXd local_pts;
				if (dim == 3)
					autogen::p_nodes_3d(order, local_pts);
				else
					autogen::p_nodes_2d(order, local_pts);
				it = cache.emplace(std::make_pair(dim, order), std::move(local_pts)).first;
			}
			return it->second;
		}

		/// Global node whose displacement each control point copies, or empty
		/// if the displacement basis is not nodal there. @p vals holds the
		/// element's bases evaluated at its @p n_per control points.
		std::vector<int> nodal_nodes(const ElementAssemblyValues &vals, const int n_per)
		{
			// A conforming Lagrange basis of the control-point order is 1 at
			// its own node and 0 at the others (up to the rounding of nodes
			// like 1/3), with a single global of weight 1: each control point
			// is then one entry of u, copied rather than computed.
			constexpr double tol = 1e-10;
			std::vector<int> owner(n_per, -1);
			bool nodal = true;
			for (int j = 0; j < (int)vals.basis_values.size(); ++j)
			{
				const auto &global = vals.basis_values[j].global;
				if (global.size() != 1 || global.front().val != 1)
					nodal = false;
				const Eigen::VectorXd &val = vals.basis_values[j].val;
				for (int k = 0; k < n_per; ++k)
				{
					if (std::abs(val(k) - 1) <= tol)
					{
						nodal = nodal && owner[k] < 0;
						owner[k] = j;
					}
					else if (std::abs(val(k)) > tol)
						nodal = false;
				}
			}
			nodal = nodal && std::find(owner.begin(), owner.end(), -1) == owner.end();
			if (!nodal)
				return {};

			std::vector<int> nodes(n_per);
			for (int k = 0; k < n_per; ++k)
				nodes[k] = vals.basis_values[owner[k]].global.front().index;
			return nodes;
		}

		/// Add the displacement at the control points to @p out, evaluating
		/// the basis there, which rounds: for geometry of higher order than the
		/// displacement, or a basis neither nodal nor Bernstein there.
		void evaluate_displacement(const ElementAssemblyValues &vals, const Eigen::Ref<const Eigen::VectorXd> &u, const int dim, Eigen::Ref<Eigen::MatrixXd> out)
		{
			for (std::size_t j = 0; j < vals.basis_values.size(); ++j)
				for (const auto &g : vals.basis_values[j].global)
					out += g.val * vals.basis_values[j].val * u.segment(g.index * dim, dim).transpose();
		}

		/// The displacement of control points that name their nodes
		/// (ElementControlPoints::nodes): one row of @p u per node, copied.
		Eigen::MatrixXd copied_displacement(const int dim, const ElementControlPoints &cp, const Eigen::Ref<const Eigen::VectorXd> &u)
		{
			Eigen::MatrixXd disp(cp.nodes.size(), dim);
			for (std::size_t k = 0; k < cp.nodes.size(); ++k)
				disp.row(k) = u.segment(cp.nodes[k] * dim, dim).transpose();
			return disp;
		}
	} // namespace

#ifdef POLYFEM_WITH_MISO
	namespace
	{
		static_assert(conservative_default_max_depth == validity::default_max_depth, "one default depth cap");

		/// @brief Report an element type/order the conservative check cannot handle.
		///
		/// The checks cover simplices only: triangles and tetrahedra up to P4.
		/// Anything else (quads, hexahedra, prisms, pyramids, or a higher
		/// order) lands here.
		void check_supported(const int dim, const int order)
		{
			if (!validity::supported(dim, order))
				log_and_throw_error(
					"Conservative Jacobian check does not support {} of order {}; "
					"supported: triangles and tetrahedra of order 1 to 4. Use "
					"\"check_inversion\": \"Discrete\" for this mesh.",
					dim == 2 ? "2D elements" : "3D elements", order);
		}

		void check_max_depth(const unsigned max_depth)
		{
			if (max_depth > validity::largest_max_depth)
				log_and_throw_error("Conservative Jacobian check: the depth cap {} exceeds {} (solver/advanced/conservative_max_depth)", max_depth, validity::largest_max_depth);
		}

		/// Whether every local basis function has one global node of weight 1,
		/// so that its coefficient is one entry of the solver's vector.
		bool unconstrained(const basis::ElementBases &bs)
		{
			for (const auto &b : bs.bases)
				if (b.global().size() != 1 || b.global().front().val != 1)
					return false;
			return true;
		}

		/// Whether the basis functions evaluated at the nodes of order @p p
		/// (@p values, one per function, at control_point_nodes(dim, p)) are
		/// the Bernstein polynomials of that order, function i the one of
		/// node i.
		bool is_bernstein(const std::vector<AssemblyValues> &values, const int dim, const int p)
		{
			const Eigen::MatrixXd &x = control_point_nodes(dim, p);
			if (static_cast<Eigen::Index>(values.size()) != x.rows())
				return false;
			for (int i = 0; i < x.rows(); ++i)
			{
				Eigen::MatrixXd expected;
				if (dim == 3)
					autogen::p_basis_value_3d(true, p, i, x, expected);
				else
					autogen::p_basis_value_2d(true, p, i, x, expected);
				if (!values[i].val.isApprox(expected, 1e-12))
					return false;
			}
			return true;
		}

		/// Whether the basis functions evaluated at the nodes of their order
		/// (@p values) are Lagrange: function i is 1 at node i and 0 at the
		/// others.
		bool is_lagrange(const std::vector<AssemblyValues> &values)
		{
			for (std::size_t i = 0; i < values.size(); ++i)
			{
				Eigen::MatrixXd unit = Eigen::MatrixXd::Zero(values.size(), 1);
				unit(i, 0) = 1;
				if (!values[i].val.isApprox(unit, 1e-12))
					return false;
			}
			return true;
		}

		/// Enclosures of the Bernstein coefficients of order @p target of the
		/// geometry of one element: its coefficients (Lagrange values or
		/// Bernstein coefficients, each a sum of weighted nodes, enclosed),
		/// converted and degree-elevated by miso in interval arithmetic. The
		/// geometry's order is at most @p target.
		std::pair<Eigen::MatrixXd, Eigen::MatrixXd> rest_bernstein_enclosure(const basis::ElementBases &gbs, const int dim, const int target)
		{
			const int q = gbs.bases.front().order();
			if (q > target)
				log_and_throw_error("Bernstein control points: geometry of order {} above the displacement's order {}", q, target);
			const Eigen::MatrixXd &nodes = control_point_nodes(dim, q);
			if (nodes.rows() != (Eigen::Index)gbs.bases.size())
				log_and_throw_error("Bernstein control points require simplex geometry");
			std::vector<AssemblyValues> values;
			gbs.evaluate_bases(nodes, values);
			const bool bernstein = is_bernstein(values, dim, q);
			if (!bernstein && !is_lagrange(values))
				log_and_throw_error("Bernstein control points: the geometry basis is neither Bernstein nor Lagrange");
			Eigen::MatrixXd lo(nodes.rows(), dim), hi(nodes.rows(), dim);
			for (Eigen::Index i = 0; i < nodes.rows(); ++i)
			{
				const auto &globals = gbs.bases[i].global();
				for (int d = 0; d < dim; ++d)
				{
					// sum of val * node over the globals: exact for one node of
					// weight 1, otherwise k roundings of products and sums, each
					// at most half an ulp of a partial result bounded by the
					// sum of the terms' magnitudes
					double s = 0, magnitude = 0;
					for (const auto &g : globals)
					{
						s += g.val * g.node[d];
						magnitude += std::abs(g.val * g.node[d]);
					}
					if (globals.size() == 1 && globals.front().val == 1)
						lo(i, d) = hi(i, d) = globals.front().node[d];
					else
					{
						const double width = std::nextafter(2 * globals.size() * std::numeric_limits<double>::epsilon() * magnitude, std::numeric_limits<double>::infinity()) + std::numeric_limits<double>::denorm_min();
						lo(i, d) = s - width;
						hi(i, d) = s + width;
					}
				}
			}
			return validity::bernstein_enclosure(dim, q, target, bernstein, nodes, control_point_nodes(dim, target), lo, hi);
		}

		/// The control points of an element whose displacement is a Bernstein
		/// basis of order @p p with unconstrained nodes: its dofs as they are,
		/// the geometry (of at most that order) converted to them
		/// (rest_bernstein_enclosure).
		ElementControlPoints bernstein_control_points(const int dim, const basis::ElementBases &basis, const basis::ElementBases &gbasis, const int p)
		{
			ElementControlPoints cp;
			cp.order = p;
			cp.bernstein = true;
			cp.nodes.resize(basis.bases.size());
			for (std::size_t i = 0; i < basis.bases.size(); ++i)
				cp.nodes[i] = basis.bases[i].global().front().index;
			std::tie(cp.rest, cp.rest_hi) = rest_bernstein_enclosure(gbasis, dim, p);
			return cp;
		}
	} // namespace
#endif // POLYFEM_WITH_MISO

	ElementControlPoints element_control_points(const int dim, const basis::ElementBases &basis, const basis::ElementBases &gbasis)
	{
		const int p = basis.bases.front().order();
		ElementControlPoints cp;
		cp.order = std::max(p, gbasis.bases.front().order());
		const Eigen::MatrixXd &local_pts = control_point_nodes(dim, cp.order);
		ElementAssemblyValues vals;
		vals.compute(0, dim == 3, local_pts, basis, gbasis);
		cp.nodes = nodal_nodes(vals, local_pts.rows());
#ifdef POLYFEM_WITH_MISO
		// A Bernstein displacement of at least the geometry's order is not
		// nodal: its dofs are the control points as they are, the geometry is
		// converted to them.
		if (cp.nodes.empty() && cp.order == p && is_bernstein(vals.basis_values, dim, p) && unconstrained(basis))
			return bernstein_control_points(dim, basis, gbasis, p);
#endif
		gbasis.eval_geom_mapping(local_pts, cp.rest);
		return cp;
	}

	Eigen::MatrixXd refined_nodes(const int dim, const int i)
	{
		Eigen::MatrixXd A(dim + 1, dim);
		if (dim == 2)
		{
			A << 0., 0.,
				1., 0.,
				0., 1.;
			switch (i)
			{
			case 0:
				break;
			case 1:
				A.col(0).array() += 1;
				break;
			case 2:
				A.col(1).array() += 1;
				break;
			case 3:
				A.array() -= 1;
				A *= -1;
				break;
			default:
				throw std::runtime_error("Invalid node index");
			}
		}
		else
		{
			A << 0, 0, 0,
				1, 0, 0,
				0, 1, 0,
				0, 0, 1;
			switch (i)
			{
			case 0:
				break;
			case 1:
				A.col(0).array() += 1;
				break;
			case 2:
				A.col(1).array() += 1;
				break;
			case 3:
				A.col(2).array() += 1;
				break;
			case 4:
			{
				Eigen::VectorXd tmp = 1. - A.col(0).array() - A.col(1).array();
				A.col(2) += A.col(1);
				A.col(1) = A.col(0);
				A.col(0) = tmp;
				break;
			}
			case 5:
			{
				Eigen::VectorXd tmp = 1. - A.col(0).array();
				A.col(1) += A.col(0);
				A.col(0) = tmp;
				break;
			}
			case 6:
			{
				Eigen::VectorXd tmp0 = A.col(0);
				Eigen::VectorXd tmp1 = A.col(1);
				A.col(0) = tmp1;
				A.col(1) = 1. - tmp0.array() - tmp1.array();
				A.col(2) += tmp0 + tmp1;
				break;
			}
			case 7:
			{
				Eigen::VectorXd tmp = A.col(1);
				A.col(0) += tmp;
				A.col(1) = 1. - tmp.array();
				A.col(2) += tmp;
				break;
			}
			default:
				throw std::runtime_error("Invalid node index");
			}
		}
		return A / 2;
	}

	std::vector<ElementControlPoints> element_control_points(const int dim, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases)
	{
		std::vector<ElementControlPoints> cps(bases.size());
		maybe_parallel_for(bases.size(), [&](int start, int end, int /*thread_id*/) {
			for (int e = start; e < end; ++e)
				cps[e] = element_control_points(dim, bases[e], gbases[e]);
		});
		return cps;
	}

	Eigen::MatrixXd control_point_displacement(const int dim, const ElementControlPoints &cp, const basis::ElementBases &basis, const basis::ElementBases &gbasis, const Eigen::Ref<const Eigen::VectorXd> &u)
	{
		if (!cp.nodes.empty())
			return copied_displacement(dim, cp, u);
		Eigen::MatrixXd disp = Eigen::MatrixXd::Zero(cp.rest.rows(), dim);
		ElementAssemblyValues vals;
		vals.compute(0, dim == 3, control_point_nodes(dim, cp.order), basis, gbasis);
		evaluate_displacement(vals, u, dim, disp);
		return disp;
	}

	std::pair<Eigen::MatrixXd, Eigen::MatrixXd> fatten(const Eigen::MatrixXd &x, const int n)
	{
		constexpr double inf = std::numeric_limits<double>::infinity();
		Eigen::MatrixXd lo = x, hi = x;
		for (Eigen::Index i = 0; i < x.size(); ++i)
			for (int k = 0; k < n; ++k)
			{
				lo(i) = std::nextafter(lo(i), -inf);
				hi(i) = std::nextafter(hi(i), inf);
			}
		return {lo, hi};
	}

#ifdef POLYFEM_WITH_MISO
	namespace
	{
		/// The order of a mesh of simplices of one order, which the degenerate
		/// checks require.
		int mesh_order(const int dim, const std::vector<basis::ElementBases> &bases)
		{
			if (bases.empty())
				log_and_throw_error("Degenerate checks: empty mesh");
			const int order = bases.front().bases.front().order();
			check_supported(dim, order);
			const Eigen::Index n_per = control_point_nodes(dim, order).rows();
			for (const auto &bs : bases)
				if (static_cast<Eigen::Index>(bs.bases.size()) != n_per || bs.bases.front().order() != order)
					log_and_throw_error("Degenerate checks require simplices of one order");
			return order;
		}

		/// Local indices, in polyfem's node order of one order, of the
		/// element's vertices and of the edge control point next to vertex v on
		/// the edge to vertex w (at v + (w - v) / order), the one a degenerate
		/// corner collapses onto v.
		struct CornerLayout
		{
			std::vector<int> vertex;
			std::vector<std::vector<int>> near;
		};

		CornerLayout corner_layout(const int dim, const int order)
		{
			// At order 1 the control point next to v on the edge to w is w itself.
			if (order < 2)
				log_and_throw_error("Degenerate corners need elements of order at least 2, not {}", order);
			const Eigen::MatrixXd &x = control_point_nodes(dim, order);
			const auto find = [&](const Eigen::RowVectorXd &q) {
				for (int i = 0; i < x.rows(); ++i)
					if ((x.row(i) - q).cwiseAbs().maxCoeff() < 1e-12)
						return i;
				log_and_throw_error("Node layout of order {}: no node at the expected position", order);
			};
			Eigen::MatrixXd ref = Eigen::MatrixXd::Zero(dim + 1, dim);
			for (int k = 1; k <= dim; ++k)
				ref(k, k - 1) = 1;
			CornerLayout layout;
			layout.vertex.resize(dim + 1);
			layout.near.assign(dim + 1, std::vector<int>(dim + 1, -1));
			for (int v = 0; v <= dim; ++v)
			{
				layout.vertex[v] = find(ref.row(v));
				for (int w = 0; w <= dim; ++w)
					if (w != v)
						layout.near[v][w] = find(ref.row(v) + (ref.row(w) - ref.row(v)) / order);
			}
			return layout;
		}

		/// The single global node of local basis @p i, which must have weight 1.
		int unconstrained_node(const basis::ElementBases &bs, const int i)
		{
			const auto &g = bs.bases[i].global();
			if (g.size() != 1 || g[0].val != 1)
				log_and_throw_error("Degenerate checks require unconstrained node numbering");
			return g[0].index;
		}
	} // namespace
#endif

	std::vector<DegenerateCorner> read_degenerate_edges(
		const std::string &path,
		const Eigen::VectorXi &input_to_node,
		const int dim,
		const std::vector<basis::ElementBases> &bases)
	{
#ifdef POLYFEM_WITH_MISO
		if (path.empty())
			return {};
		std::ifstream file(path);
		if (!file)
			log_and_throw_error("Cannot read degenerate edges: {}", path);
		std::set<std::pair<int, int>> edges;
		std::string line;
		int number = 0;
		while (std::getline(file, line))
		{
			++number;
			if (line.find_first_not_of(" \t\r") == std::string::npos)
				continue;
			std::istringstream row(line);
			int a, b;
			std::string extra;
			if (!(row >> a >> b) || (row >> extra) || a < 0 || b < 0 || a == b
				|| a >= input_to_node.size() || b >= input_to_node.size())
				log_and_throw_error("Invalid degenerate edge at {}:{}", path, number);
			a = input_to_node[a];
			b = input_to_node[b];
			if (a < 0 || b < 0 || a == b)
				log_and_throw_error("Degenerate edge at {}:{} has no distinct PolyFEM node mapping", path, number);
			edges.emplace(a, b);
		}
		if (edges.empty())
			return {};

		const int order = mesh_order(dim, bases);
		const int max_order = dim - 1;
		const CornerLayout layout = corner_layout(dim, order);

		std::set<std::pair<int, int>> found;
		std::vector<DegenerateCorner> result(bases.size());
		for (size_t e = 0; e < bases.size(); ++e)
		{
			const auto &bs = bases[e];
			for (int v = 0; v <= dim; ++v)
			{
				for (int w = 0; w <= dim; ++w)
				{
					if (v == w)
						continue;
					const auto pair = std::make_pair(unconstrained_node(bs, layout.vertex[v]), unconstrained_node(bs, layout.near[v][w]));
					if (!edges.count(pair))
						continue;
					auto &c = result[e];
					if (c.vertex >= 0 && c.vertex != v)
						log_and_throw_error("Element {}: degenerate corners at more than one vertex are unsupported", e);
					c.vertex = v;
					c.near_nodes.push_back(layout.near[v][w]);
					found.insert(pair);
				}
			}
			if (int(result[e].near_nodes.size()) > max_order)
				log_and_throw_error("Element {}: {} collapsed control points at one corner; at most {} supported in {}D",
									e, result[e].near_nodes.size(), max_order, dim);
		}
		if (found != edges)
			log_and_throw_error("A degenerate edge is not a corner-to-adjacent-control-point edge of an element");
		return result;
#else
		log_and_throw_error("Enable the Miso library to allow the degenerate Jacobian check!");
#endif
	}

	DegenerateMesh make_degenerate_mesh(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		std::vector<DegenerateCorner> corners)
	{
		DegenerateMesh m;
#ifdef POLYFEM_WITH_MISO
		m.dim = dim;
		m.order = mesh_order(dim, bases);
		if (gbases.size() != bases.size())
			log_and_throw_error("Degenerate checks: {} geometry elements for {} elements", gbases.size(), bases.size());
		if (corners.empty())
			corners.resize(bases.size());
		if (corners.size() != bases.size())
			log_and_throw_error("Degenerate checks: {} corner entries for {} elements", corners.size(), bases.size());
		m.corners = std::move(corners);
		m.control_points.resize(bases.size());
		const Eigen::MatrixXd &nodes = control_point_nodes(dim, m.order);

		for (size_t e = 0; e < bases.size(); ++e)
		{
			const auto &bs = bases[e];
			std::vector<AssemblyValues> values;
			bs.evaluate_bases(nodes, values);
			if (!is_bernstein(values, dim, m.order))
				log_and_throw_error("Degenerate checks require a Bernstein displacement of order {} (element {})", m.order, e);
			if (!unconstrained(bs))
				log_and_throw_error("Degenerate checks require unconstrained node numbering (element {})", e);
			ElementControlPoints &cp = m.control_points[e];
			cp = bernstein_control_points(dim, bs, gbases[e], m.order);
			// Trusted declarations assert exact equality of these Bernstein
			// coefficients. Use one enclosure for the shared geometric value;
			// independent Lagrange conversions need not produce equal bounds.
			const auto &corner = m.corners[e];
			if (corner.vertex < 0)
				continue;
			if (corner.vertex > dim)
				log_and_throw_error("Element {}: degenerate corner at local node {}, not a vertex", e, corner.vertex);
			for (const int near : corner.near_nodes)
			{
				if (near < 0 || near >= nodes.rows())
					log_and_throw_error("Element {}: collapsed control point {} outside the element's {} nodes", e, near, nodes.rows());
				cp.rest.row(near) = cp.rest.row(corner.vertex);
				cp.rest_hi.row(near) = cp.rest_hi.row(corner.vertex);
			}
		}
#else
		log_and_throw_error("Enable the Miso library to allow the degenerate Jacobian check!");
#endif
		return m;
	}

#ifdef POLYFEM_WITH_MISO
	namespace
	{
		/// The control points the checks run on: the degenerate mesh's when
		/// @p marked, else the given ones, else computed into @p storage.
		const std::vector<ElementControlPoints> &checked_control_points(
			const int dim,
			const std::vector<basis::ElementBases> &bases,
			const std::vector<basis::ElementBases> &gbases,
			const std::vector<ElementControlPoints> *control_points,
			const DegenerateMesh *marked,
			std::vector<ElementControlPoints> &storage)
		{
			if (marked)
				return marked->control_points;
			if (control_points)
				return *control_points;
			storage = element_control_points(dim, bases, gbases);
			return storage;
		}

		/// The control points of every element checked against the mesh (@p
		/// n_bases and @p n_gbases elements, 0 when not given) and the dofs of
		/// @p u before any check runs, so that malformed data is refused before
		/// any rounding region is entered.
		/// @return whether some element's displacement has to be evaluated
		///         (ElementControlPoints::nodes empty), which needs the bases.
		bool check_control_points(const int dim, const std::vector<ElementControlPoints> &cps, const size_t n_bases, const size_t n_gbases, const Eigen::VectorXd &u, const unsigned max_depth)
		{
			check_max_depth(max_depth);
			const size_t n = cps.size();
			if ((n_bases != 0 && n_bases != n) || (n_gbases != 0 && n_gbases != n))
				log_and_throw_error("Jacobian check: control points of {} elements for a mesh of {}", n, n_bases != 0 ? n_bases : n_gbases);
			bool evaluated = false;
			for (size_t e = 0; e < n; ++e)
			{
				const ElementControlPoints &cp = cps[e];
				check_supported(dim, cp.order);
				const Eigen::Index n_per = control_point_nodes(dim, cp.order).rows();
				if (cp.rest.rows() != n_per || cp.rest.cols() != dim || (cp.bernstein && (cp.rest_hi.rows() != n_per || cp.rest_hi.cols() != dim)))
					log_and_throw_error("Jacobian check: element {} has {} x {} rest control points, not the {} x {} of its order {}", e, cp.rest.rows(), cp.rest.cols(), n_per, dim, cp.order);
				if (cp.nodes.empty())
				{
					if (n_bases != n || n_gbases != n)
						log_and_throw_error("Jacobian check: element {} needs its bases to evaluate the displacement", e);
					evaluated = true;
					continue;
				}
				if (cp.nodes.size() != static_cast<size_t>(n_per))
					log_and_throw_error("Jacobian check: element {} names {} nodes for {} control points", e, cp.nodes.size(), n_per);
				for (const int node : cp.nodes)
					if (node < 0 || static_cast<Eigen::Index>(node + 1) * dim > u.size())
						log_and_throw_error("Jacobian check: node {} of element {} outside a vector of {} entries", node, e, u.size());
			}
			return evaluated;
		}

		/// The displacement of every element's control points in @p u
		/// (control_point_displacement), a matrix per element, in parallel:
		/// evaluating the bases at the control points, where it is needed, is
		/// most of a check's time. The bases are read only for such elements
		/// (check_control_points).
		std::vector<Eigen::MatrixXd> displacements(const int dim, const std::vector<ElementControlPoints> &cps, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases, const Eigen::VectorXd &u)
		{
			std::vector<Eigen::MatrixXd> d(cps.size());
			maybe_parallel_for(cps.size(), [&](int start, int end, int /*thread_id*/) {
				for (int e = start; e < end; ++e)
					d[e] = cps[e].nodes.empty() ? control_point_displacement(dim, cps[e], bases[e], gbases[e], u) : copied_displacement(dim, cps[e], u);
			});
			return d;
		}

		/// The DegenerateMesh @p m checked before any search runs on it: its
		/// dimension and order, Bernstein control points of that order for
		/// every element, the corners' geometry, the threshold.
		void check_degenerate_mesh(const DegenerateMesh &m, const int dim, const double threshold)
		{
			if (m.dim != dim)
				log_and_throw_error("Degenerate checks: a {}D DegenerateMesh for a {}D mesh", m.dim, dim);
			check_supported(dim, m.order);
			const size_t n = m.corners.size();
			if (m.control_points.size() != n)
				log_and_throw_error("Degenerate checks: {} corner entries for the control points of {} elements", n, m.control_points.size());
			// A marked corner is a vertex of the simplex (local nodes 0 to dim)
			// with at most dim collapsed control points, each the edge control
			// point next to it (at v + (w - v) / order for another vertex w):
			// with k of them, J at the corner has rank at most dim - k and det J
			// vanishes there to order k, the known zero declared to miso.
			const Eigen::MatrixXd &nodes = control_point_nodes(dim, m.order);
			for (size_t e = 0; e < n; ++e)
			{
				const ElementControlPoints &cp = m.control_points[e];
				if (!cp.bernstein || cp.order != m.order || cp.nodes.empty())
					log_and_throw_error("Degenerate checks: element {} has no Bernstein control points of order {} with their nodes", e, m.order);
				const auto &c = m.corners[e];
				if (c.vertex < 0)
				{
					if (!c.near_nodes.empty())
						log_and_throw_error("Element {}: collapsed control points without a corner", e);
					continue;
				}
				if (m.order < 2)
					log_and_throw_error("Element {}: a degenerate corner on an element of order {}", e, m.order);
				if (c.vertex > dim || c.near_nodes.size() > static_cast<size_t>(dim))
					log_and_throw_error("Element {}: degenerate corner at local node {} with {} collapsed control points", e, c.vertex, c.near_nodes.size());
				for (const int near : c.near_nodes)
				{
					if (near < 0 || near >= nodes.rows() || near == c.vertex || std::count(c.near_nodes.begin(), c.near_nodes.end(), near) != 1)
						log_and_throw_error("Element {}: collapsed control point {} is not a distinct local node", e, near);
					const Eigen::RowVectorXd w = m.order * nodes.row(near) - (m.order - 1) * nodes.row(c.vertex);
					bool adjacent = false;
					for (int v = 0; v <= dim; ++v)
						adjacent = adjacent || (w - nodes.row(v)).cwiseAbs().maxCoeff() < 1e-12;
					if (!adjacent)
						log_and_throw_error("Element {}: collapsed control point {} is not next to vertex {} on an edge", e, near, c.vertex);
				}
			}
			// A marked leaf is compared with 0 (miso's degenerateAt), and at a
			// collapsed corner det J is 0, so no other threshold can hold there.
			if (threshold != 0)
				log_and_throw_error("Degenerate checks compare det J with 0, not with the threshold {}: det J vanishes at a collapsed corner", threshold);
		}

		/// The collapse of every marked corner of @p m must hold in the
		/// displacements @p d (one matrix per element): each collapsed control
		/// point has the displacement of its corner, entry by entry (the rest
		/// enclosures are already one, make_degenerate_mesh), so that det J's
		/// known zero there is exact.
		void require_collapse(const DegenerateMesh &m, const std::vector<Eigen::MatrixXd> &d)
		{
			for (size_t e = 0; e < m.corners.size(); ++e)
			{
				const auto &c = m.corners[e];
				if (c.vertex < 0)
					continue;
				for (const int near : c.near_nodes)
					if (!(d[e].row(near).array() == d[e].row(c.vertex).array()).all())
						log_and_throw_error("Element {}: the control point {} collapsed onto local vertex {} does not move with it", e, near, c.vertex);
			}
		}

		/// The known zero of element @p e declared to its search: the vertex
		/// of its marked corner and the order of the zero (the number of
		/// collapsed control points), or none (-1, 0).
		std::pair<int, unsigned> known_zero(const DegenerateMesh *marked, const int e)
		{
			if (!marked || marked->corners[e].vertex < 0)
				return {-1, 0};
			return {marked->corners[e].vertex, static_cast<unsigned>(marked->corners[e].near_nodes.size())};
		}

		/// The static check of every element of configuration @p u, in parallel
		/// (each element is an independent search), on the element's own
		/// control points (Lagrange values or Bernstein coefficients), the
		/// known zero of a marked corner declared.
		std::vector<validity::StaticResult> static_checks(
			const int dim,
			const std::vector<basis::ElementBases> &bases,
			const std::vector<basis::ElementBases> &gbases,
			const Eigen::VectorXd &u,
			const double threshold,
			const unsigned max_depth,
			const unsigned max_iter,
			const std::vector<ElementControlPoints> *control_points,
			const DegenerateMesh *degenerate)
		{
			const DegenerateMesh *marked = degenerate && !degenerate->empty() ? degenerate : nullptr;
			if (marked)
				check_degenerate_mesh(*marked, dim, threshold);
			std::vector<ElementControlPoints> storage;
			const std::vector<ElementControlPoints> &cps = checked_control_points(dim, bases, gbases, control_points, marked, storage);
			check_control_points(dim, cps, bases.size(), gbases.size(), u, max_depth);
			const std::vector<Eigen::MatrixXd> d = displacements(dim, cps, bases, gbases, u);
			if (marked)
				require_collapse(*marked, d);

			const int n_elem = static_cast<int>(cps.size());
			std::vector<validity::StaticResult> results(n_elem);
			maybe_parallel_for(n_elem, [&](int start, int end, int /*thread_id*/) {
				for (int e = start; e < end; ++e)
				{
					const ElementControlPoints &cp = cps[e];
					const Eigen::MatrixXd &nodes = control_point_nodes(dim, cp.order);
					const auto [vertex, zero_order] = known_zero(marked, e);
					results[e] = cp.bernstein
									 ? validity::static_check_bernstein(dim, cp.order, nodes, cp.rest, cp.rest_hi, d[e], threshold, vertex, zero_order, max_depth, max_iter)
									 : validity::static_check(dim, cp.order, nodes, cp.rest, d[e], threshold, max_depth, max_iter);
				}
			});
			return results;
		}

		/// The continuous check of every element over the step @p u1 -> @p u2,
		/// in parallel, on the element's own control points as static_checks.
		std::vector<validity::ContinuousResult> continuous_checks(
			const int dim,
			const std::vector<basis::ElementBases> &bases,
			const std::vector<basis::ElementBases> &gbases,
			const Eigen::VectorXd &u1,
			const Eigen::VectorXd &u2,
			const double precision,
			const double threshold,
			const unsigned max_depth,
			const unsigned max_iter,
			const std::vector<ElementControlPoints> *control_points,
			const DegenerateMesh *degenerate)
		{
			const DegenerateMesh *marked = degenerate && !degenerate->empty() ? degenerate : nullptr;
			if (marked)
				check_degenerate_mesh(*marked, dim, threshold);
			std::vector<ElementControlPoints> storage;
			const std::vector<ElementControlPoints> &cps = checked_control_points(dim, bases, gbases, control_points, marked, storage);
			const bool evaluated = check_control_points(dim, cps, bases.size(), gbases.size(), u1, max_depth);
			if (u2.size() != u1.size())
				log_and_throw_error("Continuous Jacobian check: the step's endpoints have {} and {} entries", u1.size(), u2.size());
			if (evaluated)
			{
				static std::once_flag warned;
				std::call_once(warned, [] {
					logger().warn("Continuous Jacobian check: the displacement is evaluated at the control points rather than "
								  "read from the solver's vector (geometry of higher order than the displacement, or a basis "
								  "neither nodal nor Bernstein), so the certificate does not strictly cover the rounding of the step");
				});
			}
			const std::vector<Eigen::MatrixXd> d1 = displacements(dim, cps, bases, gbases, u1);
			const std::vector<Eigen::MatrixXd> d2 = displacements(dim, cps, bases, gbases, u2);
			if (marked)
			{
				require_collapse(*marked, d1);
				require_collapse(*marked, d2);
			}

			const int n_elem = static_cast<int>(cps.size());
			std::vector<validity::ContinuousResult> results(n_elem);
			maybe_parallel_for(n_elem, [&](int start, int end, int /*thread_id*/) {
				for (int e = start; e < end; ++e)
				{
					const ElementControlPoints &cp = cps[e];
					const Eigen::MatrixXd &nodes = control_point_nodes(dim, cp.order);
					// Erratum (hocgv-miso fix.pdf), steps 2-3, on the solver's own vector:
					// u2 = u1 + T dx was computed with one rounding (step_along in
					// polysolve), so one representable value on each side contains the
					// exact endpoint, and one more on both endpoints covers any correctly
					// rounded point in between, which is what the solver takes once the
					// step is capped. The rest goes in as the control points hold it:
					// Bernstein coefficients as an enclosure, Lagrange values as
					// eval_geom_mapping computed them (exact at the geometry's own nodes,
					// rounded at the other control points).
					const auto [d1_lo, d1_hi] = fatten(d1[e], 1);
					const auto [d2_lo, d2_hi] = fatten(d2[e], 2);
					const auto [vertex, zero_order] = known_zero(marked, e);
					results[e] = cp.bernstein
									 ? validity::continuous_check_bernstein(dim, cp.order, nodes, cp.rest, cp.rest_hi, d1_lo, d1_hi, d2_lo, d2_hi, threshold, vertex, zero_order, precision, max_depth, max_iter)
									 : validity::continuous_check(dim, cp.order, nodes, cp.rest, d1_lo, d1_hi, d2_lo, d2_hi, threshold, precision, max_depth, max_iter);
				}
			});
			return results;
		}
	} // namespace
#endif

	// Debug utility: counts elements with invalid Jacobian in a given configuration.
	// Not used in the solve loop; called for diagnostics and visualization.
	std::vector<int> count_invalid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const unsigned max_depth,
		const unsigned max_iter,
		const std::vector<ElementControlPoints> *control_points,
		const DegenerateMesh *degenerate)
	{
		std::vector<int> invalidList;
#ifdef POLYFEM_WITH_MISO
		const auto results = static_checks(dim, bases, gbases, u, 0., max_depth, max_iter, control_points, degenerate);
		int gave_up = 0;
		for (int e = 0; e < (int)results.size(); ++e)
		{
			if (results[e].invalid)
				invalidList.push_back(e);
			gave_up += results[e].gave_up;
		}
		if (gave_up > 0)
			logger().warn("Jacobian check gave up on {} elements at the depth cap {}, the iteration cap {} or the memory cap; they count as invalid", gave_up, max_depth, max_iter);
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian check!");
#endif
		return invalidList;
	}

	std::pair<bool, int>
	is_valid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const double threshold,
		const unsigned max_depth,
		const unsigned max_iter,
		const std::vector<ElementControlPoints> *control_points,
		const DegenerateMesh *degenerate)
	{
#ifdef POLYFEM_WITH_MISO
		const auto results = static_checks(dim, bases, gbases, u, threshold, max_depth, max_iter, control_points, degenerate);
		for (int e = 0; e < (int)results.size(); ++e)
		{
			if (!results[e].invalid)
				continue;
			if (results[e].gave_up)
			{
				if (results[e].iteration_cap)
					logger().warn("Jacobian check gave up at element {} at the iteration cap {}", e, max_iter);
				else
					logger().warn("Jacobian check gave up at element {} at the depth cap {} or the memory cap", e, max_depth);
			}
			return {false, e};
		}
		return {true, -1};
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian check!");
		return {false, -1};
#endif
	}

	StaticJacobianStatus check_element_static(
		const Eigen::MatrixXd &rest, const Eigen::MatrixXd &displacement,
		const double threshold, const unsigned max_iter)
	{
#ifdef POLYFEM_WITH_MISO
		const int dim = rest.cols();
		int order = 0;
		if (dim == 2 || dim == 3)
			for (int p = 1; p <= 4 && order == 0; ++p)
				if (control_point_nodes(dim, p).rows() == rest.rows())
					order = p;
		if (order == 0 || displacement.rows() != rest.rows() || displacement.cols() != dim)
			log_and_throw_error("check_element_static: the {} x {} rest and {} x {} displacement matrices are not the nodes of a triangle or tetrahedron of order 1 to 4", rest.rows(), rest.cols(), displacement.rows(), displacement.cols());
		const validity::StaticResult result = validity::static_check(
			dim, order, control_point_nodes(dim, order), rest, displacement, threshold, conservative_default_max_depth, max_iter);
		const StaticJacobianStatus status = result.gave_up ? StaticJacobianStatus::Inconclusive
											: result.invalid ? StaticJacobianStatus::Invalid
															 : StaticJacobianStatus::Valid;
		return status;
#else
		log_and_throw_error("Enable the Miso library to allow the static element check!");
#endif
	}

	std::tuple<double, int, double> max_time_step(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u1,
		const Eigen::VectorXd &u2,
		double precision,
		double threshold,
		const unsigned max_depth,
		const unsigned max_iter,
		const std::vector<ElementControlPoints> *control_points,
		const DegenerateMesh *degenerate)
	{
#ifdef POLYFEM_WITH_MISO
		const std::vector<validity::ContinuousResult> results = continuous_checks(dim, bases, gbases, u1, u2, precision, threshold, max_depth, max_iter, control_points, degenerate);
		const int n_elem = static_cast<int>(results.size());

		double step = 1.0;
		int invalid_id = -1;
		double invalid_step = 1.0;
		int gave_up = 0, stopped = 0, iteration_capped = 0;
		for (int e = 0; e < n_elem; ++e)
		{
			const auto &res = results[e];
			if (res.unresolved)
			{
				++gave_up;
				stopped += res.lower <= 0;
				iteration_capped += res.iteration_cap;
			}
			if (res.lower < step)
			{
				step = res.lower;
				invalid_id = e;
				invalid_step = res.upper;
			}
		}
		if (stopped > 0)
			logger().error("Continuous Jacobian check gave up with step size 0 on {} elements ({} at the iteration cap {}, the rest at the depth cap {} or the memory cap)", stopped, iteration_capped, max_iter, max_depth);
		else if (gave_up > 0)
			logger().warn("Continuous Jacobian check gave up on {} elements ({} at the iteration cap {}, the rest at the depth cap {} or the memory cap); the step {} is still certified", gave_up, iteration_capped, max_iter, max_depth, step);

		return {step, invalid_id, invalid_step};
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian check!");
		return {1.0, -1, 1.0};
#endif
	}
} // namespace polyfem::utils
