#ifdef POLYFEM_WITH_MISO

////////////////////////////////////////////////////////////////////////////////
#include <polyfem/utils/Jacobian.hpp>
#include <polyfem/utils/par_for.hpp>
#include <polysolve/Utils.hpp>
#include "EigenAdapters.hpp"
#include <polyfem/autogen/auto_p_bases.hpp>

#include <iomanip>
#include <iostream>
#include <cmath>
#include <limits>
#include <random>
#include <algorithm>

#include <Eigen/Dense>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <polyfem/State.hpp>
#include <polyfem/quadrature/Quadrature.hpp>
#include <polyfem/solver/forms/ElasticForm.hpp>
#include <polyfem/solver/NLProblem.hpp>
#include <polyfem/solver/forms/lagrangian/MatrixLagrangianForm.hpp>
#include <polysolve/linear/Solver.hpp>
#include <polyfem/varforms/VarForm.hpp>

#include "VarFormTestAccess.hpp"
////////////////////////////////////////////////////////////////////////////////

using namespace polyfem;
using namespace polyfem::utils;
using namespace polyfem::autogen;

namespace
{
	/// Deformed control points (rest + displacement) at the nodes of order
	/// max(displacement, geometry), as the checks see them.
	Eigen::MatrixXd deformed_nodes(const int dim, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases, const Eigen::VectorXd &u)
	{
		return rest_nodes(dim, bases, gbases) + displacement_nodes(dim, bases, gbases, u);
	}

	Eigen::MatrixXd deformed_nodes(const int dim, const basis::ElementBases &basis, const basis::ElementBases &gbasis, const Eigen::VectorXd &u)
	{
		return deformed_nodes(dim, std::vector<basis::ElementBases>{basis}, std::vector<basis::ElementBases>{gbasis}, u);
	}
} // namespace
namespace
{
	// det J of the map with control points cp (rows in p_nodes order) at the
	// reference points uv, in plain double arithmetic: a signed reference for
	// the tests, unlike robust_evaluate_jacobian(), which is NaN where J < 0.
	Eigen::VectorXd evaluate_jacobian(const int order, const Eigen::MatrixXd &cp, const Eigen::MatrixXd &uv)
	{
		const int dim = cp.cols();
		std::vector<Eigen::MatrixXd> grads(cp.rows(), Eigen::MatrixXd::Zero(uv.rows(), dim));
		for (int bid = 0; bid < cp.rows(); bid++)
		{
			if (dim == 2)
				p_grad_basis_value_2d(false, order, bid, uv, grads[bid]);
			else
				p_grad_basis_value_3d(false, order, bid, uv, grads[bid]);
		}
		Eigen::VectorXd result(uv.rows());
		for (int k = 0; k < uv.rows(); k++)
		{
			Eigen::MatrixXd jac_mat = Eigen::MatrixXd::Zero(dim, dim);
			for (int bid = 0; bid < cp.rows(); bid++)
				jac_mat += cp.row(bid).transpose() * grads[bid].row(k);
			result(k) = jac_mat.determinant();
		}
		return result;
	}

	std::shared_ptr<State> get_state(int dim, const std::string &material_type = "NeoHookean", const int discr_order = 1, const std::string &check_inversion = "Discrete")
	{
		const std::string path = POLYFEM_DATA_DIR;

		json material;
		material = R"(
        {
            "type": "NeoHookean",
            "E": 20000,
            "nu": 0.3,
            "rho": 1000,
            "phi": 1,
            "psi": 1
        }
        )"_json;

		json in_args = R"(
		{
			"time": {
				"dt": 0.001,
				"tend": 1.0
			},

			"output": {
				"log": {
					"level": "error"
				}
			}

		})"_json;
		in_args["materials"] = material;
		if (discr_order != 1)
			in_args["space"]["discr_order"] = discr_order;
		in_args["solver"]["advanced"]["check_inversion"] = check_inversion;
		if (dim == 2)
		{
			in_args["geometry"] = R"([{
				"enabled": true,
				"surface_selection": 7
			}])"_json;
			in_args["geometry"][0]["mesh"] = path + "/contact/meshes/2D/simple/circle/circle36.obj";
			in_args["boundary_conditions"] = R"({
				"dirichlet_boundary": [{
					"id": "all",
					"value": [0, 0]
				}],
				"rhs": [10, 10]
			})"_json;
		}
		else
		{
			in_args["geometry"] = R"([{
				"transformation": {
					"scale": [0.1, 1, 1]
				},
				"surface_selection": [
					{
						"id": 1,
						"axis": "z",
						"position": 0.8,
						"relative": true
					},
					{
						"id": 2,
						"axis": "-z",
						"position": 0.2,
						"relative": true
					},
					{
						"id": 3,
						"box": [[0, 0, 0.2], [1, 1, 0.8]],
						"relative": true
					}
				],
				"n_refs": 1
			}])"_json;
			in_args["geometry"][0]["mesh"] = path + "/contact/meshes/3D/simple/bar/bar-6.msh";
			in_args["boundary_conditions"] = R"({
				"neumann_boundary": [{
					"id": 1,
					"value": [1000, 1000, 1000]
				}],
				"pressure_boundary": [{
					"id": 1,
					"value": -2000
				},
				{
					"id": 2,
					"value": -2000
				},
				{
					"id": 3,
					"value": -2000
				}],
				"rhs": [0, 0, 0]
			})"_json;
		}

		auto state = std::make_shared<State>();
		state->init(in_args, true);
		state->set_max_threads(1);

		state->load_mesh();

		test::VarFormTestAccess::prepare(*state->variational_formulation);

		return state;
	}

	template <int N>
	constexpr Eigen::Matrix<double, ((N + 1) * (N + 2)) / 2, 3> upsample_triangle()
	{
		constexpr int num = ((N + 1) * (N + 2)) / 2;

		Eigen::Matrix<double, num, 3> out;
		for (int i = 0, k = 0; i <= N; i++)
			for (int j = 0; i + j <= N; j++, k++)
			{
				std::array<int, 3> arr = {{i, j, N - i - j}};
				std::sort(arr.begin(), arr.end());

				out.row(k) << i, j, N - i - j;
			}

		out.template leftCols<3>() /= N;
		return out;
	}

	template <int N>
	constexpr Eigen::Matrix<double, ((N + 1) * (N + 2) * (N + 3)) / 6, 4> upsample_tetrahedron()
	{
		constexpr int num = ((N + 1) * (N + 2) * (N + 3)) / 6;

		Eigen::Matrix<double, num, 4> out;
		for (int i = 0, k = 0; i <= N; i++)
			for (int j = 0; j <= N; j++)
				for (int l = 0; i + j + l <= N; l++, k++)
				{
					std::array<int, 4> arr = {{i, j, l, N - i - j - l}};
					std::sort(arr.begin(), arr.end());

					out.row(k) << i, j, l, N - i - j - l;
				}

		out.template leftCols<4>() /= N;
		return out;
	}
} // namespace

TEST_CASE("jacobian-evaluate", "[jacobian]")
{
	// The energy's det J comes from the generated evaluator, in intervals, on
	// rest positions and displacements given separately. Where J is clearly
	// positive it must agree with the plain formula on rest + displacement;
	// where it is clearly negative the whole interval is, so it is NaN.
	const double tol = 1e-8;
	constexpr int N = 7;
	for (int dim = 2; dim <= 3; dim++)
	{
		for (int order = 1; order <= (dim == 2 ? 4 : 3); order++)
		{
			Eigen::MatrixXd rest;
			if (dim == 2)
				autogen::p_nodes_2d(order, rest);
			else
				autogen::p_nodes_3d(order, rest);
			rest += Eigen::MatrixXd::Random(rest.rows(), rest.cols()) * 0.1;
			const Eigen::MatrixXd disp = Eigen::MatrixXd::Random(rest.rows(), rest.cols()) * 0.2;

			Eigen::MatrixXd uv;
			if (dim == 2)
				uv = upsample_triangle<N>().leftCols<2>();
			else
				uv = upsample_tetrahedron<N>().leftCols<3>();

			const Eigen::VectorXd jac = robust_evaluate_jacobian(order, rest, disp, uv);
			const Eigen::VectorXd ref = evaluate_jacobian(order, rest + disp, uv);
			const double scale = ref.cwiseAbs().maxCoeff();

			int n_pos = 0, n_neg = 0;
			for (int k = 0; k < uv.rows(); k++)
			{
				CAPTURE(dim, order, k, ref(k), jac(k));
				if (ref(k) > tol * scale)
				{
					CHECK(std::abs(jac(k) - ref(k)) <= tol * scale);
					++n_pos;
				}
				else if (ref(k) < -tol * scale)
				{
					CHECK(std::isnan(jac(k)));
					++n_neg;
				}
			}
			CHECK(n_pos > 0);
		}
	}
}

TEST_CASE("jacobian-tree", "[jacobian]")
{
	// Leaf node
	Tree t;
	REQUIRE(!t.has_children());
	REQUIRE(t.depth() == 0);
	REQUIRE(t.n_leaves() == 1);

	// One level of children
	t.add_children(4);
	REQUIRE(t.has_children());
	REQUIRE(t.n_children() == 4);
	REQUIRE(t.depth() == 1);
	REQUIRE(t.n_leaves() == 4);

	// merge a two-level source: child(0) has 4 grandchildren
	Tree src;
	src.add_children(4);
	src.child(0).add_children(4);

	const bool changed = t.merge(src, 3);
	REQUIRE(changed);
	// child(0) expanded to depth 2; children 1-3 remain leaves
	REQUIRE(t.depth() == 2);
	REQUIRE(t.n_leaves() == 7); // 4 from child(0) + 1 each from 1,2,3

	// Second merge: no new structure → no change
	const bool changed2 = t.merge(src, 3);
	REQUIRE(!changed2);
}

// Helper: invert one element by dragging a single node far in +x.
// Uses local node 1 of element 1; among the 3 nodes, partition-of-unity
// guarantees at least one has a positive n_x, and node 1 does for this mesh.
static Eigen::VectorXd make_x_flip(const test::VarFormDebugData &debug, const int dim)
{
	Eigen::VectorXd u = Eigen::VectorXd::Zero(debug.n_bases * dim);
	const int dof = (*debug.bases)[1].bases[1].global()[0].index;
	u(dof * dim) = 10.0;
	return u;
}

TEST_CASE("jacobian-is-valid", "[jacobian]")
{
	for (const int dim : {2, 3})
	{
		auto state = get_state(dim);
		const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
		const int ndof = debug.n_bases * dim;

		// Zero displacement → all elements valid
		{
			const Eigen::VectorXd u = Eigen::VectorXd::Zero(ndof);
			auto [valid, inv_id, tree] = is_valid(dim, *debug.bases, *debug.geometry_bases, u);
			REQUIRE(valid);
			REQUIRE(inv_id == -1);
		}

		// x-flip → det F = -1 everywhere → all elements invalid
		{
			const Eigen::VectorXd u_inv = make_x_flip(debug, dim);
			auto [valid, inv_id, tree] = is_valid(dim, *debug.bases, *debug.geometry_bases, u_inv);
			REQUIRE(!valid);
			REQUIRE(inv_id >= 0);
		}
	}
}

TEST_CASE("jacobian-count-invalid", "[jacobian]")
{
	for (const int dim : {2, 3})
	{
		auto state = get_state(dim);
		const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
		const int ndof = debug.n_bases * dim;

		// Zero displacement → no invalid elements
		const Eigen::VectorXd u_valid = Eigen::VectorXd::Zero(ndof);
		REQUIRE(count_invalid(dim, *debug.bases, *debug.geometry_bases, u_valid).empty());

		// x-flip → all elements invalid
		const Eigen::VectorXd u_inv = make_x_flip(debug, dim);
		REQUIRE(!count_invalid(dim, *debug.bases, *debug.geometry_bases, u_inv).empty());
	}
}

TEST_CASE("jacobian-max-time-step", "[jacobian]")
{
	for (const int dim : {2, 3})
	{
		auto state = get_state(dim);
		const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
		const int ndof = debug.n_bases * dim;
		const Eigen::VectorXd u_zero = Eigen::VectorXd::Zero(ndof);
		const Eigen::VectorXd u_inv = make_x_flip(debug, dim);

		// Same start and end (valid → valid) → step = 1
		{
			auto [step, id, inv_s, tree] = max_time_step(dim, *debug.bases, *debug.geometry_bases, u_zero, u_zero);
			REQUIRE(step == Catch::Approx(1.0));
		}

		// Valid → inverted → step ∈ (0, 1)
		auto [step, id, inv_s, tree] = max_time_step(dim, *debug.bases, *debug.geometry_bases, u_zero, u_inv);
		REQUIRE(step > 0.0);
		REQUIRE(step < 1.0);

		// Certified endpoint must be valid: u0 + step*(u_inv - u0) = step*u_inv
		const Eigen::VectorXd u_cert = step * u_inv;
		auto [cert_valid, cert_id, cert_tree] = is_valid(dim, *debug.bases, *debug.geometry_bases, u_cert);
		REQUIRE(cert_valid);
	}
}

// Refinement only lands in the right place if miso's child q is the same
// sub-simplex as polyfem's child q -- with the same vertex order, since each
// child's own children are defined relative to it. That is an assumption about
// generated code, so check it: split real miso subdomains along random paths,
// read each child's corners (its coordinate functions are affine, so their
// control points are the vertex positions), and compare them with what
// extract_subelement() produces for the same path.
namespace
{
	struct IntervalGuard
	{
		IntervalGuard() { miso::RealInterval::init(); }
		~IntervalGuard() { miso::RealInterval::deinit(); }
	};

	// Spatial child indices of a path -> the leaf simplex polyfem refines to.
	Eigen::MatrixXd polyfem_leaf(const Eigen::MatrixXd &ref, const std::vector<int> &spatial_path, const int n_children)
	{
		utils::Tree tree;
		utils::Tree *node = &tree;
		for (const int q : spatial_path)
		{
			node->add_children(n_children);
			node = &node->child(q);
		}
		const auto [leaves, levels] = extract_subelement(ref, tree);
		const int dim = ref.cols();
		// The deepest leaves are the last split's children, contiguous and in
		// child order, so the path's leaf is the one at its final index.
		int seen = 0;
		for (int l = 0; l < static_cast<int>(levels.size()); ++l)
			if (levels[l] == static_cast<int>(spatial_path.size()) && seen++ == spatial_path.back())
				return leaves.middleRows(l * (dim + 1), dim + 1);
		return Eigen::MatrixXd();
	}

	// Corners of a miso subdomain, as polyfem-ordered rows. Space-time
	// subdomains have each spatial corner twice (t0, t1): vertex 2k is corner k.
	template <typename Sub>
	Eigen::MatrixXd miso_corners(const Sub &s, const int dim, const int *perm, const bool space_time)
	{
		Eigen::MatrixXd out(dim + 1, dim);
		for (int j = 0; j <= dim; ++j)
		{
			const auto v = s.getVertex(space_time ? 2 * j : j);
			for (int d = 0; d < dim; ++d)
				out(perm[j], d) = lower(v[d]);
			if (space_time)
			{
				// Tensor split: both time copies of a corner share its position.
				const auto w = s.getVertex(2 * j + 1);
				for (int d = 0; d < dim; ++d)
					REQUIRE(lower(w[d]) == lower(v[d]));
			}
		}
		return out;
	}

	template <typename Sub>
	void check_child_numbering(Sub root, const int dim, const int *perm, const bool space_time)
	{
		const int n_spatial = dim == 2 ? 4 : 8;
		const int n_children = space_time ? 2 * n_spatial : n_spatial;
		Eigen::MatrixXd ref(dim + 1, dim);
		if (dim == 2)
			ref << 0, 0, 1, 0, 0, 1;
		else
			ref << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;

		std::mt19937 rng(42);
		for (int trial = 0; trial < 20; ++trial)
		{
			Sub cur = root;
			std::vector<int> spatial_path;
			for (int level = 0; level < 5; ++level)
			{
				const unsigned q = rng() % n_children;
				Sub next;
				// Scheme 0 is the spatial (Val) or space-time (CGV) split;
				// the time-only scheme never moves the spatial corners.
				cur.split(0, [&](Sub &&c) {
					if (c.history->index == q)
						next = std::move(c);
				});
				REQUIRE(next.history);
				REQUIRE(next.history->index == q);
				cur = std::move(next);
				// build_tree() maps space-time child i to spatial child i/2.
				spatial_path.push_back(space_time ? q / 2 : q);
			}
			CAPTURE(dim, space_time, trial, spatial_path);
			const Eigen::MatrixXd expected = polyfem_leaf(ref, spatial_path, n_spatial);
			REQUIRE(expected.size() > 0);
			CHECK(miso_corners(cur, dim, perm, space_time) == expected);
		}
	}
} // namespace

TEST_CASE("jacobian-subdivision-matches-miso", "[jacobian]")
{
	const IntervalGuard guard;

	// The coordinate functions do not depend on the element's nodes, so any
	// node matrix of the right size will do; here the nodes at rest.
	Eigen::MatrixXd tri, tet;
	p_nodes_2d(2, tri);
	p_nodes_3d(2, tet);
	const Eigen::MatrixXd tri0 = Eigen::MatrixXd::Zero(tri.rows(), tri.cols());
	const Eigen::MatrixXd tet0 = Eigen::MatrixXd::Zero(tet.rows(), tet.cols());

	SECTION("static triangle") { check_child_numbering(miso::make_p2tri_val(tri, tri0, 0), 2, miso::tri1_perm, false); }
	SECTION("static tetrahedron") { check_child_numbering(miso::make_p2tet_val(tet, tet0, 0), 3, miso::tet1_perm, false); }
	SECTION("continuous triangle") { check_child_numbering(miso::make_p2tri_cgv(tri, tri0, tri0, 0), 2, miso::tri1_perm, true); }
	SECTION("continuous tetrahedron") { check_child_numbering(miso::make_p2tet_cgv(tet, tet0, tet0, 0), 3, miso::tet1_perm, true); }
}

// is_valid() reports *where* inside the element it found the violation, as a
// subdivision path in the same child numbering the quadrature refinement uses.
// Walking that path with the refinement's own geometry (extract_subelement)
// must land on a simplex with a vertex where the Jacobian is not positive;
// otherwise refining towards it would sample the wrong place.
TEST_CASE("jacobian-is-valid-witness-tree", "[jacobian]")
{
	for (const int dim : {2, 3})
	{
		// P3: the triangle's interior node and the tet's face nodes have basis
		// functions ~ l_i l_j l_k, whose gradient vanishes at every vertex.
		// Moving one leaves the Jacobian at the corners untouched, so any
		// inversion it causes is strictly inside the element and can only be
		// found by subdividing -- which is what the tree has to record.
		auto state = get_state(dim, "NeoHookean", /*discr_order=*/3);
		const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
		const auto &bases = *debug.bases;
		const auto &gbases = *debug.geometry_bases;
		const int order = std::max(bases[0].bases.front().order(), gbases[0].bases.front().order());
		const Eigen::VectorXd zero = Eigen::VectorXd::Zero(debug.n_bases * dim);

		Eigen::MatrixXd ref(dim + 1, dim);
		if (dim == 2)
			ref << 0, 0, 1, 0, 0, 1;
		else
			ref << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;

		// A valid configuration has nothing to point at.
		{
			const auto [valid, id, tree] = is_valid(dim, bases, gbases, zero);
			REQUIRE(valid);
			REQUIRE(!tree.has_children());
		}

		// Find such a node on element 0 by the property itself rather than by
		// assuming a local node ordering. Its basis gradient must vanish at the
		// corners, so the corners must not move for a push in *any* direction:
		// checking one direction is not enough, since on this axis-aligned
		// mesh an edge node can leave them unchanged along a single axis.
		const auto corner_jac = [&](const Eigen::VectorXd &u) {
			return evaluate_jacobian(order, deformed_nodes(dim, bases[0], gbases[0], u), ref);
		};
		const Eigen::VectorXd j_rest = corner_jac(zero);
		const double tol = 1e-12 * j_rest.cwiseAbs().maxCoeff();
		Eigen::VectorXd dir;
		for (const auto &b : bases[0].bases)
		{
			const int node = b.global()[0].index;
			bool corners_fixed = true;
			for (int d = 0; d < dim && corners_fixed; ++d)
			{
				Eigen::VectorXd u = zero;
				u(node * dim + d) = 1;
				corners_fixed = (corner_jac(u) - j_rest).cwiseAbs().maxCoeff() < tol;
			}
			if (corners_fixed)
			{
				dir = zero;
				dir(node * dim) = 1;
				break;
			}
		}
		REQUIRE(dir.size() == zero.size());

		// The Jacobian is affine in the displacement of that node, and its
		// gradient changes sign across the element, so a large enough push
		// inverts the interior. Bracket, then bisect to the onset.
		double hi = 1;
		while (std::get<0>(is_valid(dim, bases, gbases, hi * dir)))
			hi *= 2;
		double lo = 0;
		for (int it = 0; it < 30; ++it)
		{
			const double mid = 0.5 * (lo + hi);
			(std::get<0>(is_valid(dim, bases, gbases, mid * dir)) ? lo : hi) = mid;
		}

		for (const double s : {1.001, 1.1, 2.0})
		{
			const Eigen::VectorXd u = s * hi * dir;
			const auto [valid, id, tree] = is_valid(dim, bases, gbases, u);
			REQUIRE(!valid);
			REQUIRE(id >= 0);

			// Corners are still valid, so the violation cannot have been
			// found at the root.
			REQUIRE(tree.has_children());

			const auto [leaves, levels] = extract_subelement(ref, tree);
			const int depth = *std::max_element(levels.begin(), levels.end());

			// The witness is one of the deepest leaves (its siblings are added
			// alongside it), so the smallest Jacobian over their vertices must
			// be non-positive. The scale is the rest Jacobian, for a relative
			// tolerance that absorbs double rounding of an interval certificate.
			const Eigen::MatrixXd cp = deformed_nodes(dim, bases[id], gbases[id], u);
			const Eigen::MatrixXd rest_cp = deformed_nodes(dim, bases[id], gbases[id], zero);
			double min_j = std::numeric_limits<double>::infinity();
			double scale = 0;
			for (int l = 0; l < static_cast<int>(levels.size()); ++l)
			{
				const Eigen::MatrixXd v = leaves.middleRows(l * (dim + 1), dim + 1);
				scale = std::max(scale, evaluate_jacobian(order, rest_cp, v).cwiseAbs().maxCoeff());
				if (levels[l] == depth)
					min_j = std::min(min_j, evaluate_jacobian(order, cp, v).minCoeff());
			}
			CAPTURE(dim, s, id, depth, min_j, scale);
			CHECK(min_j <= 1e-10 * scale);
		}
	}
}

namespace
{
	// Exact sign of a sum of doubles: Shewchuk's grow-expansion keeps the sum
	// as a non-overlapping expansion, whose largest component has its sign.
	int exact_sign(const std::vector<double> &terms)
	{
		std::vector<double> e;
		for (const double b : terms)
		{
			std::vector<double> h;
			double q = b;
			for (const double ei : e)
			{
				const double sum = q + ei;
				const double bv = sum - q;
				const double err = (q - (sum - bv)) + (ei - bv);
				if (err != 0)
					h.push_back(err);
				q = sum;
			}
			h.push_back(q);
			e = std::move(h);
		}
		for (auto it = e.rbegin(); it != e.rend(); ++it)
			if (*it != 0)
				return *it > 0 ? 1 : -1;
		return 0;
	}

	// Exactly: with t = s / T (T > 0), does c lie in
	// [(1-t) lo0 + t lo1, (1-t) hi0 + t hi1]? Multiplied through by T, so no
	// division is needed: compare c T with (T - s) v0 + s v1.
	bool in_segment_box(const double c, const double s, const double T, const double lo0, const double hi0, const double lo1, const double hi1)
	{
		// T - s = a + b exactly (TwoSum), then every product exactly (TwoProd).
		const double a = T - s, bv = a - T, b = (T - (a - bv)) + (-s - bv);
		const auto two_prod = [](std::vector<double> &terms, const double x, const double y, const double sign) {
			const double p = x * y;
			terms.push_back(sign * p);
			terms.push_back(sign * std::fma(x, y, -p));
		};
		const auto sign_of_cT_minus = [&](const double v0, const double v1) {
			std::vector<double> terms;
			two_prod(terms, c, T, 1);
			two_prod(terms, a, v0, -1);
			two_prod(terms, b, v0, -1);
			two_prod(terms, s, v1, -1);
			return exact_sign(terms);
		};
		return sign_of_cT_minus(lo0, lo1) >= 0 && sign_of_cT_minus(hi0, hi1) <= 0;
	}
} // namespace

// hocgv-miso fix.pdf: the continuous check certifies every segment between
// the endpoint displacements widened by one representable value (x0) and two
// (x1), with the rest positions added inside miso's interval arithmetic; the
// solver then takes x = fl(x0 + s dx) with s = T t* rounded down, which is not
// on the segment between the rounded endpoints. The erratum states the
// widening covers it but leaves the proof open, so check it exactly on the
// displacements the check actually receives -- and, as a control, that
// without widening the taken step is missed.
TEST_CASE("jacobian-fattening-covers-taken-step", "[jacobian]")
{
	std::mt19937 rng(7);
	std::uniform_real_distribution<double> unit(-1, 1), frac(0, 1);

	for (const int dim : {2, 3})
		for (const int discr_order : {2, 3})
		{
			auto state = get_state(dim, "NeoHookean", discr_order);
			const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
			const auto &bases = *debug.bases;
			const auto &gbases = *debug.geometry_bases;
			const int order = std::max(bases[0].bases.front().order(), gbases[0].bases.front().order());
			const int ndof = debug.n_bases * dim;
			const Eigen::VectorXd zero = Eigen::VectorXd::Zero(ndof);

			const Eigen::MatrixXd rest = rest_nodes(dim, bases, gbases);

			// Rest position of each node, to build cancelling displacements.
			Eigen::VectorXd rest_dof = zero;
			const int n_per = rest.rows() / bases.size();
			for (int e = 0; e < (int)bases.size(); ++e)
				for (int k = 0; k < n_per; ++k)
					rest_dof.segment(bases[e].bases[k].global()[0].index * dim, dim) = rest.row(e * n_per + k).transpose();

			long covered = 0, missed_unfattened = 0, total = 0;
			for (int trial = 0; trial < 20; ++trial)
			{
				Eigen::VectorXd x0(ndof), dx(ndof);
				for (int i = 0; i < ndof; ++i)
				{
					x0[i] = 0.01 * unit(rng);
					dx[i] = 0.3 * unit(rng);
					// Sometimes send a node to (almost) the origin: rest + x
					// then cancels, the worst case for rounding.
					if (trial % 2 && i % 7 == 0)
						dx[i] = -(rest_dof[i] + x0[i]) * (1 + 1e-9 * unit(rng));
				}
				const double T = trial % 3 ? 1.0 : 0.6180339887498949;
				const double t = trial % 4 ? frac(rng) : 1 - 1e-12 * frac(rng);

				// Exactly what polysolve does: endpoint, capped step, taken step.
				const Eigen::VectorXd x1 = polysolve::step_along(x0, T, dx);
				const double s = polysolve::product_rounded_down(T, t);
				const Eigen::VectorXd xs = polysolve::step_along(x0, s, dx);

				// Same-order conforming elements: each displacement the check
				// receives is an entry of the solver's vector, not computed.
				bool exact = false;
				const Eigen::MatrixXd cp0 = displacement_nodes(dim, bases, gbases, x0, &exact);
				REQUIRE(exact);
				const Eigen::MatrixXd cp1 = displacement_nodes(dim, bases, gbases, x1);
				const Eigen::MatrixXd cps = displacement_nodes(dim, bases, gbases, xs);
				const auto [lo0, hi0] = fatten(cp0, 1);
				const auto [lo1, hi1] = fatten(cp1, 2);

				// The taken point is at parameter s / T of the certified segment.
				for (Eigen::Index i = 0; i < cps.size(); ++i)
				{
					++total;
					covered += in_segment_box(cps(i), s, T, lo0(i), hi0(i), lo1(i), hi1(i));
					missed_unfattened += !in_segment_box(cps(i), s, T, cp0(i), cp0(i), cp1(i), cp1(i));
				}
			}
			CAPTURE(dim, discr_order, total, covered, missed_unfattened);
			// Every coordinate of the taken step is covered once widened...
			CHECK(covered == total);
			// ...and the widening is not decorative: the rounded endpoints
			// alone miss the taken step.
			CHECK(missed_unfattened > 0);
		}
}

// End to end: the continuous check caps a step toward inversion, polysolve
// takes the capped step (rounded down, one rounding per coordinate), and the
// static check -- which certifies the configuration itself, no widening --
// accepts what was taken (the property fix.pdf is after).
TEST_CASE("jacobian-continuous-certifies-taken-step", "[jacobian]")
{
	std::mt19937 rng(11);
	std::uniform_real_distribution<double> unit(-1, 1);
	for (const int dim : {2, 3})
		for (const int discr_order : {2, 3})
		{
			auto state = get_state(dim, "NeoHookean", discr_order);
			const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
			const auto &bases = *debug.bases;
			const auto &gbases = *debug.geometry_bases;
			const int ndof = debug.n_bases * dim;
			const Eigen::VectorXd x0 = Eigen::VectorXd::Zero(ndof);

			std::vector<Eigen::VectorXd> directions{make_x_flip(debug, dim)};
			for (int k = 0; k < 3; ++k)
			{
				Eigen::VectorXd d(ndof);
				for (int i = 0; i < ndof; ++i)
					d[i] = unit(rng);
				directions.push_back(d);
			}

			int capped = 0;
			for (const auto &dir : directions)
			{
				// Scale up until the full step inverts something.
				double scale = 0.1;
				while (std::get<0>(is_valid(dim, bases, gbases, polysolve::step_along(x0, scale, dir))) && scale < 1e4)
					scale *= 2;
				const Eigen::VectorXd dx = scale * dir;

				const double T = 0.6180339887498949;
				const Eigen::VectorXd x1 = polysolve::step_along(x0, T, dx);
				const auto [t, id, inv_t, tree] = max_time_step(dim, bases, gbases, x0, x1);
				CAPTURE(dim, discr_order, scale, t);
				REQUIRE(t >= 0);
				if (t >= 1)
					continue;
				++capped;

				const Eigen::VectorXd xs = polysolve::step_along(x0, polysolve::product_rounded_down(T, t), dx);
				CHECK(std::get<0>(is_valid(dim, bases, gbases, xs)));
			}
			CHECK(capped > 0);
		}
}

// is_valid()/max_time_step() flip the FPU into round-up mode for interval
// arithmetic and must restore it on every exit path, including the throw for an
// unsupported order. A leak here is invisible locally but silently changes the
// rounding of every later floating-point operation on this thread.
TEST_CASE("jacobian-fpu-rounding-restored", "[jacobian]")
{
	// 0.1 is not representable: under round-to-nearest the sum lands just below
	// 1, under round-up strictly above it. Cheap way to observe the mode.
	const auto sum_tenths = []() {
		volatile double acc = 0.0;
		for (int i = 0; i < 10; ++i)
			acc = acc + 0.1;
		return static_cast<double>(acc);
	};

	const double before = sum_tenths();

	auto state = get_state(3);
	const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
	const Eigen::VectorXd u = Eigen::VectorXd::Zero(debug.n_bases * 3);

	// Normal (non-throwing) path.
	{
		auto [valid, id, tree] = is_valid(3, *debug.bases, *debug.geometry_bases, u);
		REQUIRE(valid);
		REQUIRE(sum_tenths() == before);
	}

	// Throwing path: an order the generated solvers do not cover must still
	// leave the rounding mode as it found it. Tetrahedra stop at P3, so a P4
	// tet basis reaches the unsupported-order branch inside the guard's scope.
	{
		auto p4_state = get_state(3, "NeoHookean", /*discr_order=*/4);
		const auto p4 = test::VarFormTestAccess::debug_data(*p4_state->variational_formulation);
		const Eigen::VectorXd u4 = Eigen::VectorXd::Zero(p4.n_bases * 3);

		REQUIRE_THROWS(is_valid(3, *p4.bases, *p4.geometry_bases, u4));
		REQUIRE(sum_tenths() == before);
	}
}

// The static check must not depend on how many threads it runs across: the
// rounding mode it relies on is per-thread state, so a parallel implementation
// that established it only on the calling thread would silently lose the
// conservative guarantee on every worker.
TEST_CASE("jacobian-is-valid-thread-independent", "[jacobian]")
{
	const size_t n_threads_before = utils::NThread::get().num_threads();

	for (const int dim : {2, 3})
	{
		auto state = get_state(dim);
		const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
		const int ndof = debug.n_bases * dim;

		for (const Eigen::VectorXd &u : {Eigen::VectorXd(Eigen::VectorXd::Zero(ndof)),
										 Eigen::VectorXd(make_x_flip(debug, dim))})
		{
			utils::NThread::get().set_num_threads(1);
			const auto [serial_valid, serial_id, serial_tree] =
				is_valid(dim, *debug.bases, *debug.geometry_bases, u);

			utils::NThread::get().set_num_threads(8);
			const auto [par_valid, par_id, par_tree] =
				is_valid(dim, *debug.bases, *debug.geometry_bases, u);

			CHECK(serial_valid == par_valid);
			// Which element is reported must be deterministic too, otherwise
			// logs and quadrature refinement drift run to run.
			CHECK(serial_id == par_id);
		}
	}

	utils::NThread::get().set_num_threads(static_cast<int>(n_threads_before));
}

// Conservative modes switch the elastic energy to a corner quadrature. A
// negative weight where J -> 0 makes the energy unbounded below: P4 triangles
// on the order-6 rule (negative at the corners) diverged on the first time
// step, and P3 tets on the order-4 rule (negative at the centroid) stalled on
// twist-bar. Every corner must be present, and every weight positive.
//
// At P1 the Jacobian is constant per element, so the check never refines and
// the standard one-point rule must be kept: the corner rule costs 3-4x the
// assembly for the same energy.
TEST_CASE("jacobian-conservative-quadrature", "[jacobian]")
{
	for (const auto [dim, max_order] : {std::pair{2, 4}, std::pair{3, 3}})
	{
		for (int order = 1; order <= max_order; ++order)
		{
			CAPTURE(dim, order);
			auto state = get_state(dim, "NeoHookean", order, "ConservativeStatic");
			const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
			CHECK(state->args["space"]["advanced"]["use_corner_quadrature"] == (order > 1));

			std::vector<basis::ElementBases> bases = *debug.bases;
			assembler::AssemblyValsCache cache;
			const solver::ElasticForm form(
				debug.n_bases, bases, *debug.geometry_bases, *debug.assembler, cache,
				/*t=*/0, /*dt=*/0.001, /*is_volume=*/dim == 3, /*jacobian_threshold=*/0,
				solver::ElementInversionCheck::ConservativeStatic);

			const double volume = dim == 2 ? 1. / 2 : 1. / 6;
			for (const basis::ElementBases &b : bases)
			{
				quadrature::Quadrature quad;
				b.compute_quadrature(quad);
				REQUIRE(quad.weights.sum() == Catch::Approx(volume).epsilon(1e-12));
				if (order == 1)
				{
					// Constant Jacobian: one sample, no corner rule.
					REQUIRE(quad.size() == 1);
					continue;
				}
				REQUIRE(quad.weights.minCoeff() > 0);
				int n_corners = 0;
				for (Eigen::Index i = 0; i < quad.points.rows(); ++i)
				{
					const auto p = quad.points.row(i);
					if ((p.array() == 0 || p.array() == 1).all() && p.sum() <= 1)
						++n_corners;
				}
				REQUIRE(n_corners == dim + 1);
			}
		}
	}
}

TEST_CASE("jacobian-energy-sees-checked-control-points", "[jacobian]")
{
	// The energy's det J is evaluated on the control points the checks
	// certify, bit for bit, whether the elastic form cached them or they are
	// computed on the fly. Where the check accepts, the energy's J is then
	// positive (at P1 it is the check's own interval).
	for (const auto [dim, max_order] : {std::pair{2, 4}, std::pair{3, 3}})
	{
		for (int order = 1; order <= max_order; ++order)
		{
			CAPTURE(dim, order);
			auto state = get_state(dim, "NeoHookean", order, "ConservativeStatic");
			const auto debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
			std::vector<basis::ElementBases> bases = *debug.bases;
			const std::vector<basis::ElementBases> &gbases = *debug.geometry_bases;
			assembler::AssemblyValsCache cache;
			cache.init(dim == 3, bases, gbases);
			const solver::ElasticForm form(
				debug.n_bases, bases, gbases, *debug.assembler, cache,
				/*t=*/0, /*dt=*/0.001, /*is_volume=*/dim == 3, /*jacobian_threshold=*/0,
				solver::ElementInversionCheck::ConservativeStatic);

			std::mt19937 gen(42);
			std::uniform_real_distribution<double> dist(-1, 1);
			Eigen::VectorXd u(debug.n_bases * dim);
			for (Eigen::Index i = 0; i < u.size(); ++i)
				u(i) = 0.05 * dist(gen);

			// Shrink the perturbation until the check accepts it.
			const Eigen::MatrixXd rest = rest_nodes(dim, bases, gbases);
			while (!std::get<0>(is_valid(dim, bases, gbases, u, 0, 1'000'000, &rest)))
				u /= 2;
			const Eigen::MatrixXd disp = displacement_nodes(dim, bases, gbases, u);
			const int n_per = rest.rows() / bases.size();

			assembler::ElementAssemblyValues vals;
			for (int e = 0; e < (int)bases.size(); ++e)
			{
				CAPTURE(e);
				cache.compute(e, dim == 3, bases[e], gbases[e], vals);
				REQUIRE(vals.control_points);
				const ElementControlPoints &cp = *vals.control_points;
				REQUIRE(cp.rest == rest.middleRows(e * n_per, n_per));
				REQUIRE(control_point_displacement(dim, cp, bases[e], gbases[e], u) == disp.middleRows(e * n_per, n_per));

				const Eigen::VectorXd cached = vals.eval_deformed_jacobian_determinant(u);
				vals.control_points = nullptr;
				const Eigen::VectorXd computed = vals.eval_deformed_jacobian_determinant(u);
				REQUIRE(cached == computed);
				REQUIRE((cached.array() > 0).all());
			}
		}
	}
}

#endif

#include <polyfem/utils/Jacobian.hpp>
#include <polyfem/autogen/auto_p_bases.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

namespace
{
	polyfem::basis::ElementBases make_linear_simplex_basis(
		const int dim,
		const int global_offset = 0,
		const Eigen::RowVectorXd &translation = Eigen::RowVectorXd())
	{
		Eigen::MatrixXd nodes;
		if (dim == 2)
			polyfem::autogen::p_nodes_2d(1, nodes);
		else
			polyfem::autogen::p_nodes_3d(1, nodes);

		if (translation.size() == dim)
			nodes.rowwise() += translation;

		polyfem::basis::ElementBases element;
		element.bases.resize(nodes.rows());
		for (int i = 0; i < nodes.rows(); ++i)
		{
			polyfem::RowVectorNd node = nodes.row(i);
			element.bases[i].init(1, global_offset + i, i, node);
			element.bases[i].set_basis([dim, i](const Eigen::MatrixXd &uv, Eigen::MatrixXd &val) {
				if (dim == 2)
					polyfem::autogen::p_basis_value_2d(false, 1, i, uv, val);
				else
					polyfem::autogen::p_basis_value_3d(false, 1, i, uv, val);
			});
			element.bases[i].set_grad([dim, i](const Eigen::MatrixXd &uv, Eigen::MatrixXd &val) {
				if (dim == 2)
					polyfem::autogen::p_grad_basis_value_2d(false, 1, i, uv, val);
				else
					polyfem::autogen::p_grad_basis_value_3d(false, 1, i, uv, val);
			});
		}

		return element;
	}

} // namespace

TEST_CASE("The former name of the continuous inversion check is still read", "[jacobian]")
{
	using polyfem::solver::ElementInversionCheck;
	CHECK(json("Conservative").get<ElementInversionCheck>() == ElementInversionCheck::ConservativeContinuous);
	CHECK(json("ConservativeContinuous").get<ElementInversionCheck>() == ElementInversionCheck::ConservativeContinuous);
	CHECK(json("ConservativeStatic").get<ElementInversionCheck>() == ElementInversionCheck::ConservativeStatic);
	CHECK(json("Discrete").get<ElementInversionCheck>() == ElementInversionCheck::Discrete);
	CHECK(json(ElementInversionCheck::ConservativeContinuous) == "ConservativeContinuous");
}

#ifdef POLYFEM_WITH_MISO
#include <fstream>
#include <filesystem>
#include <polyfem/assembler/AMIPSEnergy.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/assembler/AssemblyValsCache.hpp>
#include <polyfem/quadrature/TetQuadrature.hpp>

namespace
{
	// One cubic Bernstein simplex with control points @p cp (polyfem node order).
	polyfem::basis::ElementBases bernstein_p3_basis(const Eigen::MatrixXd &cp)
	{
		const int dim = cp.cols();
		const int n = dim == 3 ? 20 : 10;
		polyfem::basis::ElementBases result;
		result.bases.resize(n);
		for (int i = 0; i < n; ++i)
		{
			result.bases[i].init(3, i, i, cp.row(i));
			result.bases[i].set_basis([i, dim](const Eigen::MatrixXd &uv, Eigen::MatrixXd &v) {
				if (dim == 3)
					polyfem::autogen::p_basis_value_3d(true, 3, i, uv, v);
				else
					polyfem::autogen::p_basis_value_2d(true, 3, i, uv, v);
			});
			result.bases[i].set_grad([i, dim](const Eigen::MatrixXd &uv, Eigen::MatrixXd &v) {
				if (dim == 3)
					polyfem::autogen::p_grad_basis_value_3d(true, 3, i, uv, v);
				else
					polyfem::autogen::p_grad_basis_value_2d(true, 3, i, uv, v);
			});
		}
		return result;
	}

	Eigen::MatrixXd p3_nodes(const int dim)
	{
		Eigen::MatrixXd x;
		if (dim == 3)
			polyfem::autogen::p_nodes_3d(3, x);
		else
			polyfem::autogen::p_nodes_2d(3, x);
		return x;
	}

	// Index of the P3 node at v + (w - v) / 3, with v, w vertex indices.
	int near_node(const int dim, const int v, const int w)
	{
		const Eigen::MatrixXd x = p3_nodes(dim);
		Eigen::MatrixXd ref = Eigen::MatrixXd::Zero(dim + 1, dim);
		for (int k = 1; k <= dim; ++k)
			ref(k, k - 1) = 1;
		const Eigen::RowVectorXd q = ref.row(v) + (ref.row(w) - ref.row(v)) / 3.;
		for (int i = 0; i < x.rows(); ++i)
			if ((x.row(i) - q).cwiseAbs().maxCoeff() < 1e-12)
				return i;
		return -1;
	}

	const polyfem::io::ResourceIO &degenerate_test_resources()
	{
		static const polyfem::io::FileSystemIO resources(".");
		return resources;
	}

	struct TempFile
	{
		std::filesystem::path path;
		explicit TempFile(const std::string &name) : path(std::filesystem::temp_directory_path() / name) {}
		~TempFile() { std::filesystem::remove(path); }
		void write(const std::string &text) const { std::ofstream(path) << text; }
	};
} // namespace

TEST_CASE("degenerate edges remap input ids and validate directed edges", "[jacobian][degenerate]")
{
	const Eigen::MatrixXd cp = p3_nodes(3);
	const std::vector<polyfem::basis::ElementBases> bs{bernstein_p3_basis(cp)};
	Eigen::VectorXi mapping(20);
	for (int i = 0; i < 20; ++i)
		mapping[i] = 19 - i;
	const TempFile file("polyfem_degenerate_edges_test.txt");
	file.write("19 15\n19 10\n19 15\n");
	const auto corners = read_degenerate_edges(file.path.string(), mapping, bs);
	REQUIRE(corners.size() == 1);
	CHECK(corners[0].vertex == 0);
	CHECK(corners[0].near_nodes == std::vector<int>{4, 9});
	for (const std::string bad : {"-1 3\n", "0 40\n", "19 18\n", "19 15 extra\n", "15 19\n"})
	{
		file.write(bad);
		CHECK_THROWS(read_degenerate_edges(file.path.string(), mapping, bs));
	}
}

TEST_CASE("degenerate corners are allowed at every vertex and order", "[jacobian][degenerate]")
{
	for (const int dim : {2, 3})
		for (int vertex = 0; vertex <= dim; ++vertex)
			for (int order = 1; order <= (dim == 3 ? 2 : 1); ++order)
			{
				CAPTURE(dim, vertex, order);
				Eigen::MatrixXd cp = p3_nodes(dim);
				std::vector<DegenerateCorner> corners(1);
				corners[0].vertex = vertex;
				for (int w = 0; w <= dim && (int)corners[0].near_nodes.size() < order; ++w)
				{
					if (w == vertex)
						continue;
					const int node = near_node(dim, vertex, w);
					cp.row(node) = cp.row(vertex);
					corners[0].near_nodes.push_back(node);
				}
				const std::vector<polyfem::basis::ElementBases> bs{bernstein_p3_basis(cp)};
				const Eigen::VectorXd zero = Eigen::VectorXd::Zero(cp.size());
				const DegenerateMesh unmarked = make_degenerate_mesh(dim, bs, bs, {});
				const DegenerateMesh marked = make_degenerate_mesh(dim, bs, bs, corners);
				// Unmarked, the zero at the corner cannot be certified.
				CHECK_FALSE(std::get<0>(is_valid(dim, bs, bs, zero, 0, 1000, nullptr, &unmarked)));
				CHECK(std::get<0>(is_valid(dim, bs, bs, zero, 0, 1000, nullptr, &marked)));
				CHECK(count_invalid(dim, bs, bs, zero, 1000, nullptr, &marked).empty());
				const Eigen::VectorXd translation = Eigen::VectorXd::Constant(cp.size(), 0.125);
				CHECK(std::get<0>(max_time_step(dim, bs, bs, zero, translation, 1e-3, 0, 100000, nullptr, &marked)) >= 1.0);
			}
}

TEST_CASE("initial flipped element check supports declared collapsed corners", "[jacobian][degenerate]")
{
	for (const int dim : {2, 3})
	{
		Eigen::MatrixXd cp = p3_nodes(dim);
		Eigen::MatrixXi cells(1, dim + 1);
		for (int i = 0; i <= dim; ++i)
			cells(0, i) = i;
		auto mesh = mesh::Mesh::create(mesh::MeshData(cp.topRows(dim + 1), cells));
		const int near_v = near_node(dim, 0, 1);
		cp.row(near_v) = cp.row(0);
		std::vector<DegenerateCorner> corners(1);
		corners[0].vertex = 0;
		corners[0].near_nodes = {near_v};

		// valid collapse passes only with metadata
		{
			auto bs = std::vector<basis::ElementBases>{bernstein_p3_basis(cp)};
			bs[0].has_parameterization = true;
			bs[0].set_quadrature([dim](quadrature::Quadrature &q) {
				q.points = p3_nodes(dim).topRows(dim + 1);
				q.weights = Eigen::VectorXd::Ones(dim + 1);
			});
			const auto marked = make_degenerate_mesh(dim, bs, bs, corners);
			io::OutStatsData stats;
			CHECK_NOTHROW(stats.count_flipped_elements(*mesh, bs, &marked));
			CHECK(stats.n_flipped == 0);
			CHECK_THROWS(stats.count_flipped_elements(*mesh, bs));
		}
		// inverted cone fails
		{
			cp.col(0) *= -1;
			const std::vector<basis::ElementBases> bs{bernstein_p3_basis(cp)};
			const auto marked = make_degenerate_mesh(dim, bs, bs, corners);
			io::OutStatsData stats;
			CHECK_THROWS(stats.count_flipped_elements(*mesh, bs, &marked));
			CHECK(stats.n_flipped == 1);
		}
		// Rest declarations are trusted and canonicalized, not re-verified.
		{
			cp = p3_nodes(dim);
			const std::vector<basis::ElementBases> bs{bernstein_p3_basis(cp)};
			const auto marked = make_degenerate_mesh(dim, bs, bs, corners);
			io::OutStatsData stats;
			CHECK_NOTHROW(stats.count_flipped_elements(*mesh, bs, &marked));
		}
	}
}

TEST_CASE("degenerate checks detect inversion and require the collapse", "[jacobian][degenerate]")
{
	Eigen::MatrixXd cp = p3_nodes(3);
	cp.row(4) = cp.row(0);
	cp.row(9) = cp.row(0);
	const std::vector<polyfem::basis::ElementBases> bs{bernstein_p3_basis(cp)};
	const Eigen::VectorXd zero = Eigen::VectorXd::Zero(60);
	std::vector<DegenerateCorner> corners(1);
	corners[0].vertex = 0;
	corners[0].near_nodes = {4, 9};
	const DegenerateMesh m = make_degenerate_mesh(3, bs, bs, corners);

	// A reflection keeps the collapse but reverses the orientation.
	Eigen::VectorXd inverted = zero;
	for (int i = 0; i < 20; ++i)
		inverted[3 * i] = -2 * cp(i, 0);
	CHECK_FALSE(std::get<0>(is_valid(3, bs, bs, inverted, 0, 100000, nullptr, &m)));
	const double t = std::get<0>(max_time_step(3, bs, bs, zero, inverted, 1e-3, 0, 100000, nullptr, &m));
	CHECK(t <= 0.5);
	CHECK(t > 0.4);

	// The collapse has to hold: a marked control point moved off its corner is an error.
	Eigen::VectorXd separated = zero;
	separated[4 * 3] = -0.25;
	CHECK_THROWS(is_valid(3, bs, bs, separated, 0, 1000, nullptr, &m));
	CHECK_THROWS(max_time_step(3, bs, bs, zero, separated, 1e-3, 0, 1000, nullptr, &m));
}

TEST_CASE("degenerate checks convert Lagrange and lower-order geometry exactly", "[jacobian][degenerate]")
{
	// Curved cubic Lagrange geometry with a Bernstein displacement.
	const Eigen::MatrixXd uv = p3_nodes(3);
	Eigen::MatrixXd x = uv;
	x.col(0).array() += 0.25 * uv.col(0).array() * uv.col(1).array();
	auto geometry = bernstein_p3_basis(x);
	for (int i = 0; i < 20; ++i)
	{
		geometry.bases[i].set_basis([i](const Eigen::MatrixXd &p, Eigen::MatrixXd &v) { polyfem::autogen::p_basis_value_3d(false, 3, i, p, v); });
		geometry.bases[i].set_grad([i](const Eigen::MatrixXd &p, Eigen::MatrixXd &v) { polyfem::autogen::p_grad_basis_value_3d(false, 3, i, p, v); });
	}
	const std::vector<polyfem::basis::ElementBases> gbs{geometry};
	const std::vector<polyfem::basis::ElementBases> bs{bernstein_p3_basis(uv)};
	const DegenerateMesh m = make_degenerate_mesh(3, bs, gbs, {});
	CHECK(std::get<0>(is_valid(3, bs, gbs, Eigen::VectorXd::Zero(60), 0, 1000, nullptr, &m)));
	Eigen::VectorXd flip = Eigen::VectorXd::Zero(60);
	for (int i = 0; i < 20; ++i)
		flip[3 * i] = -2 * x(i, 0);
	CHECK_FALSE(std::get<0>(is_valid(3, bs, gbs, flip, 0, 1000, nullptr, &m)));

	// Linear geometry: its Bernstein coefficients are degree-elevated.
	const std::vector<polyfem::basis::ElementBases> linear{make_linear_simplex_basis(3)};
	const DegenerateMesh ml = make_degenerate_mesh(3, bs, linear, {});
	for (int i = 0; i < 20; ++i)
		for (int d = 0; d < 3; ++d)
		{
			CHECK(ml.rest_lo(i, d) <= uv(i, d));
			CHECK(ml.rest_hi(i, d) >= uv(i, d));
			CHECK(ml.rest_hi(i, d) - ml.rest_lo(i, d) < 1e-14);
		}
}

TEST_CASE("trusted Lagrange collapse uses one coefficient enclosure", "[jacobian][degenerate][trusted-collapse]")
{
	const auto uv = p3_nodes(3);
	auto geometry = bernstein_p3_basis(uv);
	for (int i = 0; i < 20; ++i)
	{
		geometry.bases[i].set_basis([i](const Eigen::MatrixXd &p, Eigen::MatrixXd &v) { p_basis_value_3d(false, 3, i, p, v); });
		geometry.bases[i].set_grad([i](const Eigen::MatrixXd &p, Eigen::MatrixXd &v) { p_grad_basis_value_3d(false, 3, i, p, v); });
	}
	const std::vector<basis::ElementBases> bs{bernstein_p3_basis(uv)}, gbs{geometry};
	std::vector<DegenerateCorner> corners(1);
	corners[0].vertex = 0;
	corners[0].near_nodes = {4, 9};
	const auto m = make_degenerate_mesh(3, bs, gbs, corners);
	CHECK((m.rest_lo.row(4).array() == m.rest_lo.row(0).array()).all());
	CHECK((m.rest_hi.row(9).array() == m.rest_hi.row(0).array()).all());
	const Eigen::VectorXd zero = Eigen::VectorXd::Zero(60);
	CHECK(std::get<0>(is_valid(3, bs, gbs, zero, 0, 10000, nullptr, &m)));
	Eigen::VectorXd separated = zero;
	separated[12] = 1e-12;
	CHECK_THROWS(is_valid(3, bs, gbs, separated, 0, 10000, nullptr, &m));
}

namespace
{
	class SharedDofQuadratic : public solver::Form
	{
	public:
		std::string name() const override { return "shared-dof-test"; }
		double value_unweighted(const Eigen::VectorXd &x) const override { return .5 * x.squaredNorm(); }
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &g) const override { g = x; }
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &h) const override
		{
			h.resize(x.size(), x.size());
			h.setIdentity();
		}
	};
} // namespace

TEST_CASE("structural displacements remain shared in AL and reduced coordinates", "[degenerate][trusted-collapse]")
{
	for (const bool constrained : {false, true})
	{
		CAPTURE(constrained);
		std::vector<std::shared_ptr<solver::AugmentedLagrangianForm>> constraints;
		if (constrained)
		{
			StiffnessMatrix A(1, 4);
			A.insert(0, 0) = 1.;
			auto f = std::make_shared<solver::MatrixLagrangianForm>(A, Eigen::MatrixXd::Constant(1, 1, .25));
			f->set_initial_weight(3.);
			constraints.push_back(f);
		}
		StiffnessMatrix mass(4, 4);
		mass.setIdentity();
		solver::NLProblem problem(4, 0, {std::make_shared<SharedDofQuadratic>()}, constraints,
								  polysolve::linear::Solver::create(json{{"solver", "Eigen::SparseLU"}}, logger()), 1, 1, mass, 1);
		problem.set_dof_identifications({{0, 1}, {1, 2}});
		CHECK(problem.reduced_size() == (constrained ? 1 : 2));
		for (const bool al : {true, false})
		{
			if (al)
				problem.use_full_size();
			else
				problem.use_reduced_size();
			Eigen::VectorXd full(4);
			full << .2, .2, .2, -.3;
			const Eigen::VectorXd x = problem.full_to_reduced(full);
			CHECK(x.size() == (al ? 2 : problem.reduced_size()));
			const auto expanded = problem.reduced_to_full(x);
			CHECK(expanded[0] == expanded[1]);
			CHECK(expanded[0] == expanded[2]);
			if (constrained && !al)
				CHECK(expanded[0] == Catch::Approx(.25));
			Eigen::VectorXd grad;
			StiffnessMatrix hessian;
			problem.gradient(x, grad);
			problem.hessian(x, hessian);
			const double eps = 1e-6;
			for (int i = 0; i < x.size(); ++i)
			{
				Eigen::VectorXd xp = x, xm = x, gp, gm;
				xp[i] += eps;
				xm[i] -= eps;
				CHECK(grad[i] == Catch::Approx((problem.value(xp) - problem.value(xm)) / (2 * eps)).margin(1e-8));
				problem.gradient(xp, gp);
				problem.gradient(xm, gm);
				CHECK((Eigen::VectorXd(hessian.col(i)) - (gp - gm) / (2 * eps)).norm() < 1e-8);
			}
		}
	}
}

namespace
{
	/// x^T K x / 2 for a symmetric K the test can change between Hessian calls.
	class CoupledQuadratic : public solver::Form
	{
	public:
		StiffnessMatrix K;
		std::string name() const override { return "coupled-quadratic-test"; }
		double value_unweighted(const Eigen::VectorXd &x) const override { return .5 * x.dot(K * x); }
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &g) const override { g = K * x; }
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &h) const override { h = K; }
	};

	StiffnessMatrix random_symmetric(const int n, const int pairs, std::mt19937 &gen)
	{
		std::uniform_int_distribution<int> index(0, n - 1);
		std::uniform_real_distribution<double> value(-1, 1);
		std::vector<Eigen::Triplet<double>> entries;
		for (int i = 0; i < n; ++i)
			entries.emplace_back(i, i, 4 + value(gen));
		for (int k = 0; k < pairs; ++k)
		{
			const int i = index(gen), j = index(gen);
			const double v = value(gen);
			entries.emplace_back(i, j, v);
			entries.emplace_back(j, i, v);
		}
		StiffnessMatrix K(n, n);
		K.setFromTriplets(entries.begin(), entries.end());
		return K;
	}
} // namespace

TEST_CASE("AL Hessian with shared displacements is S^T H S", "[degenerate][trusted-collapse]")
{
	const int n = 12;
	std::mt19937 gen(5);
	auto coupled = std::make_shared<CoupledQuadratic>();
	auto switched_off = std::make_shared<CoupledQuadratic>();
	switched_off->K = random_symmetric(n, 30, gen);
	switched_off->set_weight(0);
	StiffnessMatrix mass(n, n);
	mass.setIdentity();
	solver::NLProblem problem(n, 0, {coupled, switched_off}, {},
							  polysolve::linear::Solver::create(json{{"solver", "Eigen::SparseLU"}}, logger()), 1, 1, mass, 1);
	problem.set_dof_identifications({{0, 5}, {5, 7}, {2, 9}, {3, 4}, {10, 11}});
	problem.use_full_size();

	// S from the problem itself: column j is the full displacement of the j-th shared dof
	const int m = problem.full_to_reduced(Eigen::VectorXd::Zero(n)).size();
	REQUIRE(m == 7);
	Eigen::MatrixXd S(n, m);
	for (int j = 0; j < m; ++j)
		S.col(j) = problem.reduced_to_full(Eigen::VectorXd::Unit(m, j));

	const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(m, -1, 1);
	// each new pattern rebuilds the cached index plan; new values on the same pattern reuse it
	for (const int pairs : {20, 35, 5})
	{
		coupled->K = random_symmetric(n, pairs, gen);
		for (const bool same_pattern : {false, true})
		{
			CAPTURE(pairs, same_pattern);
			if (same_pattern)
				coupled->K *= -.5;
			StiffnessMatrix hessian;
			problem.hessian(x, hessian);
			const Eigen::MatrixXd expected = S.transpose() * Eigen::MatrixXd(coupled->K) * S;
			CHECK((Eigen::MatrixXd(hessian) - expected).norm() < 1e-12 * expected.norm());
		}
	}
}

TEST_CASE("supplied constraint projections preserve trusted shared displacements", "[degenerate][trusted-collapse]")
{
	StiffnessMatrix A(2, 4), Q(4, 2), mass(4, 4);
	A.insert(0, 0) = -1.;
	A.insert(0, 1) = 1.;
	A.insert(1, 0) = -1.;
	A.insert(1, 2) = 1.;
	Q.insert(0, 0) = 2.;
	Q.insert(1, 0) = 2. + 4e-16;
	Q.insert(2, 0) = 2.;
	Q.insert(3, 1) = 1.;
	mass.setIdentity();
	auto f = std::make_shared<solver::MatrixLagrangianForm>(A, Eigen::MatrixXd::Zero(2, 1), Q, Eigen::MatrixXd::Zero(4, 1));
	f->set_initial_weight(1.);
	solver::NLProblem problem(4, 0, {std::make_shared<SharedDofQuadratic>()}, {f},
							  polysolve::linear::Solver::create(json{{"solver", "Eigen::SparseLU"}}, logger()), 1, 1, mass, 1);
	problem.set_dof_identifications({{0, 1}, {0, 2}});
	Eigen::VectorXd x(2);
	x << .123, .456;
	const auto full = problem.reduced_to_full(x);
	CHECK(full[0] == full[1]);
	CHECK(full[0] == full[2]);
	CHECK(full[0] == 2. * x[0]);
	CHECK((problem.full_to_reduced(full) - x).norm() < 1e-12);
	Eigen::VectorXd grad;
	StiffnessMatrix hessian;
	problem.gradient(x, grad);
	problem.hessian(x, hessian);
	CHECK(grad[0] == Catch::Approx(12. * x[0]));
	CHECK(hessian.coeff(0, 0) == Catch::Approx(12.));
	problem.use_full_size();
	const auto al = problem.full_to_reduced(full);
	CHECK(al[0] == full[0]);
	CHECK((problem.reduced_to_full(al).array() == full.array()).all());
}

TEST_CASE("structural ties intersect a supplied constraint nullspace", "[degenerate][trusted-collapse]")
{
	StiffnessMatrix A(1, 4), Q(4, 3), mass(4, 4);
	A.insert(0, 0) = 1.;
	for (int i = 1; i < 4; ++i)
		Q.insert(i, i - 1) = 1.;
	mass.setIdentity();
	Eigen::VectorXd offset = Eigen::VectorXd::Zero(4);
	offset[0] = .25;
	auto f = std::make_shared<solver::MatrixLagrangianForm>(A, Eigen::MatrixXd::Constant(1, 1, .25), Q, offset);
	f->set_initial_weight(1.);
	solver::NLProblem problem(4, 0, {std::make_shared<SharedDofQuadratic>()}, {f},
							  polysolve::linear::Solver::create(json{{"solver", "Eigen::SparseLU"}}, logger()), 1, 1, mass, 1);
	problem.set_dof_identifications({{0, 1}, {0, 2}});
	CHECK(problem.reduced_size() == 1);
	const auto full = problem.reduced_to_full(Eigen::VectorXd::Zero(1));
	CHECK(full[0] == Catch::Approx(.25));
	CHECK(full[0] == full[1]);
	CHECK(full[0] == full[2]);
}

TEST_CASE("cone split children", "[jacobian][degenerate]")
{
	for (int v = 0; v < 4; ++v)
	{
		double volume = 0;
		for (int i = 0; i < 4; ++i)
		{
			const Eigen::MatrixXd c = cone_nodes(3, v, i);
			// The cut vertex keeps its row in every child.
			Eigen::RowVector3d expected = Eigen::RowVector3d::Zero();
			if (v > 0)
				expected(v - 1) = 1;
			CHECK(c.row(v) == expected);
			Eigen::Matrix3d e;
			for (int k = 0; k < 3; ++k)
				e.row(k) = c.row(k + 1) - c.row(0);
			volume += std::abs(e.determinant()) / 6;
		}
		CHECK(volume == Catch::Approx(1. / 6));
	}

	// A node split one way does not take a branch split another way.
	Tree a, b;
	a.add_children(8, subdivision::Uniform);
	b.add_children(4, subdivision::cone(2));
	b.child(0).add_children(8);
	CHECK_FALSE(a.merge(b, 10));
	CHECK(a.child(0).n_children() == 0);
}

TEST_CASE("degenerate witness is a quadrature point of the refined element", "[jacobian][degenerate]")
{
	// An inversion the check only finds after subdividing; the energy's
	// quadrature refined along its witness must then have a point where det J
	// is certainly non-positive (robust_evaluate_jacobian_bernstein gives NaN).
	std::mt19937 rng(7);
	std::uniform_real_distribution<double> U(-1, 1);
	const Eigen::MatrixXd x = p3_nodes(3);
	int checked = 0;
	for (int trial = 0; trial < 200 && checked < 5; ++trial)
	{
		Eigen::MatrixXd cp = x;
		for (int i = 4; i < 20; ++i)
			for (int d = 0; d < 3; ++d)
				cp(i, d) += 0.12 * U(rng);
		const std::vector<polyfem::basis::ElementBases> bs{bernstein_p3_basis(cp)};
		const DegenerateMesh m = make_degenerate_mesh(3, bs, bs, {});
		const auto [valid, id, witness] = is_valid(3, bs, bs, Eigen::VectorXd::Zero(60), 0, 100000, nullptr, &m);
		if (valid || witness.depth() < 2)
			continue;
		++checked;

		Eigen::MatrixXd pts = Eigen::MatrixXd::Zero(4, 3);
		for (int k = 1; k <= 3; ++k)
			pts(k, k - 1) = 1;
		const auto [leaves, exponents] = extract_subelement_volumes(pts, witness);
		const auto rule = degenerate_quadrature(3);
		Eigen::MatrixXd q(rule.size() * exponents.size(), 3);
		for (size_t l = 0; l < exponents.size(); ++l)
			for (int k = 0; k < rule.size(); ++k)
			{
				const Eigen::RowVectorXd mu = rule.points.row(k);
				Eigen::RowVectorXd p = (1. - mu.sum()) * leaves.row(l * 4);
				for (int j = 0; j < 3; ++j)
					p += mu(j) * leaves.row(l * 4 + j + 1);
				q.row(l * rule.size() + k) = p;
			}
		const ElementControlPoints c = degenerate_control_points(m, 0);
		const Eigen::VectorXd j = robust_evaluate_jacobian_bernstein(c.rest, c.rest_hi, Eigen::MatrixXd::Zero(20, 3), q);
		CAPTURE(trial, witness.depth());
		CHECK(j.array().isNaN().any());
	}
	CHECK(checked > 0);
}

TEST_CASE("ElasticForm integrates degenerate elements with interior quadrature", "[jacobian][degenerate]")
{
	const Eigen::MatrixXd cp = p3_nodes(3);
	std::vector<polyfem::basis::ElementBases> bs{bernstein_p3_basis(cp)};
	const auto geometry = bs;
	polyfem::assembler::AMIPSEnergy amips;
	amips.set_size(3);
	amips.add_multimaterial(0, json{{"use_rest_pose", true}}, polyfem::Units(), degenerate_test_resources());
	polyfem::assembler::AssemblyValsCache cache;
	cache.init_empty(false);
	polyfem::solver::ElasticForm form(20, bs, geometry, amips, cache, 0, 1, true, 0,
									  polyfem::solver::ElementInversionCheck::ConservativeContinuous, 100000);
	cache.init(true, bs, geometry);
	// Collapse two edge control points onto vertex 0 through the displacement.
	Eigen::VectorXd u = Eigen::VectorXd::Zero(60);
	u.segment<3>(12) = -cp.row(4).transpose();
	u.segment<3>(27) = -cp.row(9).transpose();
	// The corner rule samples det J at the corner, where it vanishes.
	CHECK_FALSE(std::isfinite(form.value(u)));

	const TempFile file("polyfem_degenerate_quadrature_test.txt");
	file.write("0 4\n0 9\n");
	const Eigen::VectorXi mapping = Eigen::VectorXi::LinSpaced(20, 0, 19);
	form.load_degenerate_edges(file.path.string(), mapping);
	REQUIRE(form.degenerate() != nullptr);
	StiffnessMatrix mass(60, 60);
	mass.setIdentity();
	// NLProblem discovers the structural ties from the loaded elastic form.
	std::shared_ptr<solver::Form> shared_form(&form, [](solver::Form *) {});
	solver::NLProblem problem(60, 0, {shared_form}, {},
							  polysolve::linear::Solver::create(json{{"solver", "Eigen::SparseLU"}}, logger()), 1, 1, mass, 3);
	CHECK(problem.reduced_size() == 54);
	const auto shared = problem.reduced_to_full(Eigen::VectorXd::LinSpaced(54, -.1, .1));
	CHECK((shared.segment<3>(0).array() == shared.segment<3>(12).array()).all());
	CHECK((shared.segment<3>(0).array() == shared.segment<3>(27).array()).all());

	polyfem::quadrature::Quadrature before;
	bs[0].compute_quadrature(before);
	CHECK(before.points.minCoeff() > 0);
	CHECK(before.points.rowwise().sum().maxCoeff() < 1);
	CHECK(before.weights.minCoeff() > 0);
	const Eigen::VectorXd zero = Eigen::VectorXd::Zero(60);
	CHECK(std::isfinite(form.value(zero)));
	Eigen::VectorXd gradient;
	form.first_derivative(zero, gradient);
	CHECK(gradient.allFinite());

	// The trusted rest collapse is canonicalized; unequal displacements
	// must still be rejected at motion endpoints.
	CHECK_THROWS(form.max_step_size(Eigen::VectorXd::Zero(60), u));
}

TEST_CASE("ElasticForm refines degenerate elements along the continuous check", "[jacobian][degenerate]")
{
	Eigen::MatrixXd cp = p3_nodes(3);
	cp.row(4) = cp.row(0);
	cp.row(9) = cp.row(0);
	std::vector<polyfem::basis::ElementBases> bs{bernstein_p3_basis(cp)};
	const auto geometry = bs;
	polyfem::assembler::AMIPSEnergy amips;
	amips.set_size(3);
	amips.add_multimaterial(0, json{{"use_rest_pose", true}}, polyfem::Units(), degenerate_test_resources());
	polyfem::assembler::AssemblyValsCache cache;
	cache.init_empty(false);
	polyfem::solver::ElasticForm form(20, bs, geometry, amips, cache, 0, 1, true, 0,
									  polyfem::solver::ElementInversionCheck::ConservativeContinuous, 100000);
	cache.init(true, bs, geometry);
	const TempFile file("polyfem_degenerate_refinement_test.txt");
	file.write("0 4\n0 9\n");
	form.load_degenerate_edges(file.path.string(), Eigen::VectorXi::LinSpaced(20, 0, 19));

	const Eigen::VectorXd zero = Eigen::VectorXd::Zero(60);
	CHECK(std::isfinite(form.value(zero)));
	CHECK(form.is_step_collision_free(zero, zero));

	polyfem::quadrature::Quadrature before, after;
	bs[0].compute_quadrature(before);
	Eigen::VectorXd trial = zero;
	trial[16 * 3 + 2] += 3;
	CHECK(form.max_step_size(zero, trial) < 1);
	const json info = json::object();
	form.post_step(polysolve::nonlinear::PostStepData(0, info, zero, zero));
	bs[0].compute_quadrature(after);
	CHECK(after.size() > before.size());
	CHECK(after.weights.minCoeff() > 0);
	CHECK(after.weights.sum() == Catch::Approx(before.weights.sum()));
	CHECK(std::isfinite(form.value(zero)));
}
#endif
