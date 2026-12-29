// The conservative Jacobian checks formulated on miso (see Validity.hpp). One element at a
// time: its map is built with miso's map component from the control points
// (polynomialMap, from nodal values or from Bernstein coefficients, with polyfem's node
// order), the map over a step is the lerp of the maps at its ends (time a last factor of
// degree 1), det J is jacobianDeterminant, and then
//  - static: solve(det J <= threshold) with findOne over the reference simplex;
//  - continuous: minimize t subject to det J <= threshold on simplex x [0, 1], the
//    t-elimination (the map is linear in t).
// Both run through miso's build entries (Relaunch.hpp): the formulation is a build function
// from its inputs (the nodal values or Bernstein coefficients, and the displacements) to the
// leaves, so a box whose precision runs out in doubles can be rebuilt in block floating point
// and decided there (max_relaunches times, below; at the default 0 such a box is reported
// unresolved). This is the same formulation as miso's examples/cgv.cpp, with polyfem's
// node order mapped onto miso's Bernstein lattice from the node coordinates (miso's
// NodeOrder). An element with a collapsed corner declares det J's known zero there
// (degenerateAt) and runs the same searches.
#include <polyfem/miso/Validity.hpp>

#include <miso2/Degenerate.hpp>
#include <miso2/NodeOrder.hpp>
#include <miso2/PolynomialMap.hpp>
#include <miso2/Relaunch.hpp>
#include <miso2/miso2.hpp>

#include <array>
#include <span>
#include <utility>
#include <vector>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

namespace polyfem::validity
{
	namespace
	{
		using miso2::Interval;


/// The maximum number of relaunches of the checks (POLYFEM_MISO_MAX_RELAUNCHES, a CMake cache
/// variable): how many times a box whose precision runs out in doubles is rebuilt in block
/// floating point, the precision doubled each time (miso's precision relaunch, at most
/// relaunch::limbLevels). At 0 such a box is reported unresolved. Every relaunch lengthens
/// this unit's compile considerably.
#ifndef POLYFEM_MISO_MAX_RELAUNCHES
#define POLYFEM_MISO_MAX_RELAUNCHES 0
#endif
		constexpr unsigned max_relaunches = POLYFEM_MISO_MAX_RELAUNCHES;

		std::string element_name(const int dim, const int order)
		{
			return (dim == 2 ? "triangle" : dim == 3 ? "tetrahedron"
													 : "element of dimension " + std::to_string(dim))
				   + std::string(" of order ") + std::to_string(order);
		}

		/// Number of nodes of a simplex element of this dimension and degree.
		template <unsigned Dim, unsigned Deg>
		constexpr unsigned n_nodes = miso2::binomial(Deg + Dim, Dim);

		/// polyfem's order of the nodes of a (Dim, Deg) simplex element as a miso NodeOrder, from
		/// the node coordinates (each node is rounded to the lattice node it sits on, and the
		/// nodes are checked to map onto the lattice one to one), computed once: polyfem's nodes
		/// of one order never change, which is checked against the coordinates of the first call.
		template <unsigned Dim, unsigned Deg>
		const miso2::NodeOrder<miso2::Domain<Dim>, Deg> &node_order(const Eigen::MatrixXd &nodes)
		{
			using Order = miso2::NodeOrder<miso2::Domain<Dim>, Deg>;
			if (nodes.rows() != Order::size || nodes.cols() != Dim)
				throw std::invalid_argument("validity: " + std::to_string(nodes.rows()) + "x" + std::to_string(nodes.cols()) + " node coordinates for a " + element_name(Dim, Deg));
			static const Eigen::MatrixXd first = nodes;
			static const Order ordering = [] {
				std::array<std::array<double, Dim>, Order::size> points{};
				for (unsigned i = 0; i < Order::size; ++i)
					for (unsigned c = 0; c < Dim; ++c)
						points[i][c] = first(i, c);
				try
				{
					return Order::fromCartesian(points);
				}
				catch (const std::invalid_argument &e)
				{
					throw std::invalid_argument("validity: the nodes of a " + element_name(Dim, Deg) + " do not map onto the lattice one to one (" + e.what() + ")");
				}
			}();
			if (!(nodes.array() == first.array()).all())
				throw std::invalid_argument("validity: the node coordinates of a " + element_name(Dim, Deg) + " differ from an earlier call");
			return ordering;
		}

		/// A simplex element of dimension Dim and order Deg, and the problems formulated on it. Every
		/// search runs through miso's build entries (Relaunch.hpp): the formulation is a build
		/// function from its inputs (the nodal values or Bernstein coefficients and the
		/// displacements, one std::array<Interval, N> per coordinate each) to the leaves, generic in
		/// the inputs' type, so a box whose precision runs out in doubles can be rebuilt in block
		/// floating point (max_relaunches times at most) and decided there, the sums of the inputs
		/// exact.
		template <unsigned Dim, unsigned Deg>
		struct Element
		{
			static constexpr unsigned N = n_nodes<Dim, Deg>;
			/// The order, for a dispatch on two elements (bernstein_enclosure).
			static constexpr unsigned degree = Deg;
			/// The reference simplex.
			using Space = miso2::Domain<Dim>;
			/// polyfem's order of the nodes on miso's lattice (node_order).
			using Order = miso2::NodeOrder<Space, Deg>;
			/// One coordinate of the map, and of the dynamic map over a step, the nodes following
			/// linear trajectories (miso's lerp: time is a last factor of degree 1).
			using Map = miso2::Polynomial<Space, Deg>;
			using DynamicMap = decltype(miso2::lerp(std::declval<Map>(), std::declval<Map>()));
			/// The reference simplex times [0, 1], the dynamic map's domain.
			using SpaceTime = typename DynamicMap::domain;
			/// The values of the map's coordinates at the nodes (nodal values, or Bernstein
			/// coefficients): per coordinate, in polyfem's node order.
			using Values = std::array<miso2::IntervalVector<N>, Dim>;

			/// Throws unless every matrix has a row per node and a column per coordinate.
			template <typename... M>
			static void check_sizes(const char *what, const M &...m)
			{
				if (((m.rows() != N || m.cols() != Dim) || ...))
					throw std::invalid_argument("validity: " + std::string(what) + " of the wrong size for a " + element_name(Dim, Deg));
			}

			/// The enclosures [lo, hi] at the nodes (rows) per coordinate (columns).
			static Values values(const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi)
			{
				Values v;
				miso2::roundUpward([&] {
					for (unsigned c = 0; c < Dim; ++c)
						for (unsigned i = 0; i < N; ++i)
							v[c][i] = Interval(lo(i, c), hi(i, c));
				});
				return v;
			}

			/// The inputs of a build: the coordinate arrays of these sets of values, in order (a
			/// tuple of std::array<Interval, N>, as miso's build entries take them).
			template <typename... V>
			static auto inputs(const V &...v)
			{
				return std::tuple_cat(std::apply([](const auto &...coordinate) { return std::tuple{coordinate...}; }, v)...);
			}

			/// A build's arguments, which miso passes flat (K sets of Dim coordinate arrays, one
			/// std::array per coordinate, of intervals or of miso's BlockInput, the values a
			/// relaunch rebuilds in block floating point; all of one type), regrouped as K
			/// arrays of Dim.
			template <unsigned K, typename... A>
			static auto coordinate_sets(const A &...a)
			{
				static_assert(sizeof...(A) == K * Dim, "a build takes Dim coordinate arrays per set of values");
				using Array = std::common_type_t<A...>;
				const std::array<Array, K * Dim> all{a...};
				std::array<std::array<Array, Dim>, K> sets;
				for (unsigned k = 0; k < K; ++k)
					for (unsigned c = 0; c < Dim; ++c)
						sets[k][c] = all[k * Dim + c];
				return sets;
			}

			/// The map with these values at polyfem's nodes, one array per coordinate (intervals, or
			/// miso's BlockInput, whose type picks the storage: block floating point at a relaunch
			/// level): the Lagrange interpolant of nodal values,
			/// or the polynomial with these Bernstein coefficients (miso's polynomialMap, which
			/// permutes the values onto its lattice with the node order).
			template <miso2::Basis B = miso2::Basis::Lagrange, typename V>
			static auto map(const Order &ordering, const std::array<V, Dim> &v)
			{
				return miso2::polynomialMap<Map, B>(v, ordering);
			}

			/// The sum of two maps, per coordinate.
			template <typename P, typename Q>
			static auto sum(const std::array<P, Dim> &a, const std::array<Q, Dim> &b)
			{
				std::array<decltype(a[0] + b[0]), Dim> r;
				for (unsigned c = 0; c < Dim; ++c)
					r[c] = a[c] + b[c];
				return r;
			}

			/// det J of the map with values a + d at the nodes, a and d the two sets of a build's
			/// arguments (values and displacements), in their storage.
			template <miso2::Basis B = miso2::Basis::Lagrange, typename... A>
			static auto static_det(const Order &ordering, const A &...a)
			{
				const auto v = coordinate_sets<2>(a...);
				return miso2::jacobianDeterminant(sum(map<B>(ordering, v[0]), map<B>(ordering, v[1])));
			}

			/// det J of the map following linear trajectories from a + d0 at t = 0 to a + d1 at
			/// t = 1 (miso's lerp), a, d0 and d1 the three sets of a build's arguments.
			template <miso2::Basis B = miso2::Basis::Lagrange, typename... A>
			static auto dynamic_det(const Order &ordering, const A &...a)
			{
				const auto v = coordinate_sets<3>(a...);
				const auto rest = map<B>(ordering, v[0]);
				return miso2::jacobianDeterminant(miso2::lerp(sum(rest, map<B>(ordering, v[1])), sum(rest, map<B>(ordering, v[2]))));
			}

			/// Is there a point with det J <= threshold? solve with findOne through miso's build
			/// entry on det (a build's arguments -> det J, or degenerateAt(det J, ...) for a known
			/// zero at a corner of the simplex) and its inputs: a vertex found with det J <=
			/// threshold decides invalid; rejecting every box certifies the element; the depth cap
			/// (per frame of the precision relaunch), the memory cap (Parameters::maxMemory, 1 GiB
			/// of regions and stack, so a det J flat at the threshold over a region cannot grow
			/// without bound) and the iteration cap (Parameters::maxIterations, the boxes popped)
			/// make it give up, which counts as invalid.
			template <typename Det, typename Inputs>
			static StaticResult static_search(const Det &det, const Inputs &inputs, const double threshold, const unsigned max_depth, const unsigned max_iterations)
			{
				const auto build = [&det](const auto &...a) { return miso2::leaves(det(a...)); };
				const auto h = std::get<1>(std::apply(build, inputs)); // the handle of det J, for the comparison
				StaticResult r;
				miso2::Parameters params;
				params.findOne = true;
				params.maxDepth = max_depth;
				params.maxIterations = max_iterations;
				const auto s = miso2::solve<max_relaunches>(build, inputs, params, h <= threshold);
				r.boxes = s.boxes;
				if (s.found)
				{
					r.invalid = true;
					return r;
				}
				if (!s.unresolved)
					return r; // every box rejected: det J > threshold throughout
				r.invalid = r.gave_up = true; // given up: ambiguous counts as invalid
				r.iteration_cap = s.iterationCapReached;
				return r;
			}

			static StaticResult static_check(const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &rest, const Eigen::MatrixXd &disp, const double threshold, const unsigned max_depth, const unsigned max_iterations)
			{
				const auto &ordering = node_order<Dim, Deg>(nodes);
				const auto det = [&ordering](const auto &...a) { return static_det(ordering, a...); };
				return static_search(det, inputs(values(rest, rest), values(disp, disp)), threshold, max_depth, max_iterations);
			}

			/// The corner of the known zero of det J declared for an element given by Bernstein
			/// coefficients (Validity.hpp): miso's corner index of polyfem node `vertex`, which must
			/// be a vertex of the simplex (NodeOrder::whichVertex: the index of the barycentric
			/// coordinate that is 1 there, c < Dim the Cartesian vertex e_c, c = Dim the origin),
			/// when zero_order > 0, and then det J is compared with 0, so the threshold must be 0;
			/// zero_order 0 is no known zero, whatever `vertex` (degenerateAt with order 0 runs the
			/// same search unmarked).
			static unsigned known_zero_corner(const Eigen::MatrixXd &nodes, const int vertex, const unsigned zero_order, const double threshold)
			{
				if (zero_order == 0)
					return 0;
				if (threshold != 0)
					throw std::invalid_argument("validity: det J with a known zero is compared with 0, not with the threshold " + std::to_string(threshold));
				if (vertex < 0 || static_cast<unsigned>(vertex) >= n_nodes<Dim, Deg>)
					throw std::invalid_argument("validity: no node " + std::to_string(vertex) + " in a " + element_name(Dim, Deg) + " to carry the known zero");
				const unsigned corner = node_order<Dim, Deg>(nodes).whichVertex(static_cast<unsigned>(vertex));
				if (corner == ~0u)
					throw std::invalid_argument("validity: node " + std::to_string(vertex) + " of a " + element_name(Dim, Deg) + " is not a vertex, so it cannot carry a known zero");
				return corner;
			}

			static StaticResult static_check_bernstein(const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi, const Eigen::MatrixXd &disp, const double threshold, const int vertex, const unsigned zero_order, const unsigned max_depth, const unsigned max_iterations)
			{
				const unsigned corner = known_zero_corner(nodes, vertex, zero_order, threshold);
				check_sizes("control points", lo, hi, disp);
				const auto &ordering = node_order<Dim, Deg>(nodes);
				const auto det = [&ordering, corner, zero_order](const auto &...a) {
					return miso2::degenerateAt(static_det<miso2::Basis::Bernstein>(ordering, a...), 0, corner, zero_order);
				};
				return static_search(det, inputs(values(lo, hi), values(disp, disp)), threshold, max_depth, max_iterations);
			}

			/// The first t with det J <= threshold: minimize t through miso's build entry on det (a
			/// build's arguments -> det J over simplex x [0, 1], marked with its known zero or not)
			/// and its inputs, the leaves det J and t (variable on the last factor): the objective
			/// is the coordinate of the last factor, which minimize eliminates.
			template <typename Det, typename Inputs>
			static ContinuousResult continuous_search(const Det &det, const Inputs &inputs, const double threshold, const double gap, const unsigned max_depth, const unsigned max_iterations)
			{
				const auto build = [&det](const auto &...a) {
					using I = typename std::common_type_t<std::remove_cvref_t<decltype(a)>...>::value_type; // the inputs' scalar: intervals, or miso's BlockInput
					return miso2::leaves(det(a...), miso2::variable<SpaceTime, 1, 0, I>());
				};
				const auto handles = std::apply(build, inputs); // the leaves, then the handles of det J and of t
				const auto &h = std::get<1>(handles);
				const auto &t = std::get<2>(handles);
				miso2::Parameters params;
				params.gap = gap;
				params.maxDepth = max_depth;
				params.maxIterations = max_iterations;
				// A bracket containing t = 0 never settles on the gap: the search goes on until
				// lower > 0 (the step the solver can take, however small), or upper = 0 (inverted at
				// t = 0 already), or a cap. An infeasible query, the step valid throughout, answers
				// lower = upper = infinity.
				params.requiredMinimum = 0;
				const miso2::Result res = miso2::minimize<max_relaunches>(build, inputs, params, t, h <= threshold);
				ContinuousResult r;
				r.lower = res.lower;
				r.upper = res.upper;
				r.unresolved = res.unresolved;
				r.iteration_cap = res.iterationCapReached;
				r.boxes = res.boxes;
				return r;
			}

			static void check_gap(const double gap)
			{
				if (!(gap > 0))
					throw std::invalid_argument("validity: the gap of the continuous check must be positive");
			}

			static ContinuousResult continuous_check(
				const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &rest,
				const Eigen::MatrixXd &d0_lo, const Eigen::MatrixXd &d0_hi,
				const Eigen::MatrixXd &d1_lo, const Eigen::MatrixXd &d1_hi,
				const double threshold, const double gap, const unsigned max_depth, const unsigned max_iterations)
			{
				check_gap(gap);
				const auto &ordering = node_order<Dim, Deg>(nodes);
				const auto det = [&ordering](const auto &...a) { return dynamic_det(ordering, a...); };
				return continuous_search(det, inputs(values(rest, rest), values(d0_lo, d0_hi), values(d1_lo, d1_hi)), threshold, gap, max_depth, max_iterations);
			}

			static ContinuousResult continuous_check_bernstein(
				const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi,
				const Eigen::MatrixXd &d0_lo, const Eigen::MatrixXd &d0_hi,
				const Eigen::MatrixXd &d1_lo, const Eigen::MatrixXd &d1_hi,
				const double threshold, const int vertex, const unsigned zero_order, const double gap, const unsigned max_depth, const unsigned max_iterations)
			{
				check_gap(gap);
				const unsigned corner = known_zero_corner(nodes, vertex, zero_order, threshold);
				check_sizes("control points", lo, hi, d0_lo, d0_hi, d1_lo, d1_hi);
				const auto &ordering = node_order<Dim, Deg>(nodes);
				const auto det = [&ordering, corner, zero_order](const auto &...a) {
					return miso2::degenerateAt(dynamic_det<miso2::Basis::Bernstein>(ordering, a...), 0, corner, zero_order);
				};
				return continuous_search(det, inputs(values(lo, hi), values(d0_lo, d0_hi), values(d1_lo, d1_hi)), threshold, gap, max_depth, max_iterations);
			}

			/// Bernstein enclosures of order Target (at least this order) of a map of this order
			/// with coefficients in [lo, hi]: Lagrange values unless bernstein, converted and
			/// degree-elevated by miso in interval arithmetic. Rows of the result follow polyfem's
			/// node order of order Target (nodes_target).
			template <unsigned Target>
			static std::pair<Eigen::MatrixXd, Eigen::MatrixXd> bernstein_enclosure(
				const Eigen::MatrixXd &nodes, const Eigen::MatrixXd &nodes_target, const bool bernstein,
				const Eigen::MatrixXd &lo, const Eigen::MatrixXd &hi)
			{
				static_assert(Target >= Deg, "a map is elevated to an order at least its own");
				using Elevated = miso2::Polynomial<Space, Target>;
				constexpr unsigned N_target = n_nodes<Dim, Target>;
				const auto &ordering = node_order<Dim, Deg>(nodes);
				const auto &ordering_target = node_order<Dim, Target>(nodes_target);
				check_sizes("coefficient enclosures", lo, hi);
				const Values v = values(lo, hi);
				const std::array<Map, Dim> p = bernstein ? map<miso2::Basis::Bernstein>(ordering, v) : map(ordering, v);
				Eigen::MatrixXd out_lo(N_target, Dim), out_hi(N_target, Dim);
				for (unsigned c = 0; c < Dim; ++c)
				{
					const Elevated q = miso2::elevate<Target>(p[c]);
					const auto b = ordering_target.toNodeOrder(q.bernstein());
					for (unsigned i = 0; i < N_target; ++i)
					{
						out_lo(i, c) = lower(b[i]);
						out_hi(i, c) = upper(b[i]);
					}
				}
				return {out_lo, out_hi};
			}
		};

		/// Calls f(Element<Dim, Deg>{}) for the element of this dimension and order.
		template <typename F>
		auto dispatch(const int dim, const int order, F &&f)
		{
			switch (dim * 10 + order)
			{
			case 21:
				return f(Element<2, 1>{});
			case 22:
				return f(Element<2, 2>{});
			case 23:
				return f(Element<2, 3>{});
			case 24:
				return f(Element<2, 4>{});
			case 31:
				return f(Element<3, 1>{});
			case 32:
				return f(Element<3, 2>{});
			case 33:
				return f(Element<3, 3>{});
			case 34:
				return f(Element<3, 4>{});
			default:
				throw std::invalid_argument("validity: no check for a " + element_name(dim, order) + "; triangles and tetrahedra of order 1 to 4 are supported");
			}
		}

		void check_depth(const unsigned max_depth)
		{
			if (max_depth > largest_max_depth)
				throw std::invalid_argument("validity: max_depth " + std::to_string(max_depth) + " exceeds " + std::to_string(largest_max_depth));
		}
	} // namespace

	bool supported(const int dim, const int order)
	{
		return (dim == 2 || dim == 3) && order >= 1 && order <= 4;
	}

	StaticResult static_check(
		const int dim, const int order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest,
		const Eigen::MatrixXd &disp,
		const double threshold,
		const unsigned max_depth,
		const unsigned max_iterations)
	{
		check_depth(max_depth);
		return dispatch(dim, order, [&](auto element) {
			return decltype(element)::static_check(local_nodes, rest, disp, threshold, max_depth, max_iterations);
		});
	}

	ContinuousResult continuous_check(
		const int dim, const int order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest,
		const Eigen::MatrixXd &disp0_lo, const Eigen::MatrixXd &disp0_hi,
		const Eigen::MatrixXd &disp1_lo, const Eigen::MatrixXd &disp1_hi,
		const double threshold,
		const double gap,
		const unsigned max_depth,
		const unsigned max_iterations)
	{
		check_depth(max_depth);
		return dispatch(dim, order, [&](auto element) {
			return decltype(element)::continuous_check(local_nodes, rest, disp0_lo, disp0_hi, disp1_lo, disp1_hi, threshold, gap, max_depth, max_iterations);
		});
	}

	StaticResult static_check_bernstein(
		const int dim, const int order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest_lo, const Eigen::MatrixXd &rest_hi,
		const Eigen::MatrixXd &disp,
		const double threshold,
		const int vertex, const unsigned zero_order,
		const unsigned max_depth,
		const unsigned max_iterations)
	{
		check_depth(max_depth);
		return dispatch(dim, order, [&](auto element) {
			return decltype(element)::static_check_bernstein(local_nodes, rest_lo, rest_hi, disp, threshold, vertex, zero_order, max_depth, max_iterations);
		});
	}

	ContinuousResult continuous_check_bernstein(
		const int dim, const int order,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &rest_lo, const Eigen::MatrixXd &rest_hi,
		const Eigen::MatrixXd &disp0_lo, const Eigen::MatrixXd &disp0_hi,
		const Eigen::MatrixXd &disp1_lo, const Eigen::MatrixXd &disp1_hi,
		const double threshold,
		const int vertex, const unsigned zero_order,
		const double gap,
		const unsigned max_depth,
		const unsigned max_iterations)
	{
		check_depth(max_depth);
		return dispatch(dim, order, [&](auto element) {
			return decltype(element)::continuous_check_bernstein(local_nodes, rest_lo, rest_hi, disp0_lo, disp0_hi, disp1_lo, disp1_hi, threshold, vertex, zero_order, gap, max_depth, max_iterations);
		});
	}

	std::pair<Eigen::MatrixXd, Eigen::MatrixXd> bernstein_enclosure(
		const int dim, const int order, const int target_order, const bool bernstein,
		const Eigen::MatrixXd &local_nodes,
		const Eigen::MatrixXd &local_nodes_target,
		const Eigen::MatrixXd &coeffs_lo, const Eigen::MatrixXd &coeffs_hi)
	{
		if (target_order < order)
			throw std::invalid_argument("validity: a " + element_name(dim, order) + " cannot be elevated to order " + std::to_string(target_order));
		// Two dispatches, on the order and on the target: the pairs with the target below the
		// order are refused above and never instantiated.
		return dispatch(dim, order, [&](auto element) {
			return dispatch(dim, target_order, [&](auto target) -> std::pair<Eigen::MatrixXd, Eigen::MatrixXd> {
				using E = decltype(element);
				constexpr unsigned Target = decltype(target)::degree;
				if constexpr (Target >= E::degree)
					return E::template bernstein_enclosure<Target>(local_nodes, local_nodes_target, bernstein, coeffs_lo, coeffs_hi);
				else
					throw std::logic_error("validity: a target order below the order passed the check above");
			});
		});
	}
} // namespace polyfem::validity
