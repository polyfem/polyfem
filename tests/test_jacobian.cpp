#ifdef POLYFEM_WITH_MISO

////////////////////////////////////////////////////////////////////////////////
#include <polyfem/utils/Jacobian.hpp>
#include <polyfem/utils/par_for.hpp>
#include <polysolve/Utils.hpp>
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
} // namespace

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
			auto [valid, inv_id] = is_valid(dim, *debug.bases, *debug.geometry_bases, u);
			REQUIRE(valid);
			REQUIRE(inv_id == -1);
		}

		// x-flip → det F = -1 everywhere → all elements invalid
		{
			const Eigen::VectorXd u_inv = make_x_flip(debug, dim);
			auto [valid, inv_id] = is_valid(dim, *debug.bases, *debug.geometry_bases, u_inv);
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
			auto [step, id, inv_s] = max_time_step(dim, *debug.bases, *debug.geometry_bases, u_zero, u_zero);
			REQUIRE(step == Catch::Approx(1.0));
		}

		// Valid → inverted → step ∈ (0, 1)
		auto [step, id, inv_s] = max_time_step(dim, *debug.bases, *debug.geometry_bases, u_zero, u_inv);
		REQUIRE(step > 0.0);
		REQUIRE(step < 1.0);

		// A tiny iteration cap makes the search give up at once: what it returns is still
		// certified, so its bracket of the first inversion time overlaps the full search's.
		{
			auto [step_c, id_c, inv_c] = max_time_step(dim, *debug.bases, *debug.geometry_bases, u_zero, u_inv, 1e-2, 0., conservative_default_max_depth, 1);
			CAPTURE(step, inv_s, step_c, inv_c);
			REQUIRE(step_c >= 0.0);
			REQUIRE(step_c <= inv_s);
			REQUIRE(step <= inv_c);
		}

		// Certified endpoint must be valid: u0 + step*(u_inv - u0) = step*u_inv
		const Eigen::VectorXd u_cert = step * u_inv;
		auto [cert_valid, cert_id] = is_valid(dim, *debug.bases, *debug.geometry_bases, u_cert);
		REQUIRE(cert_valid);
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
				const auto [t, id, inv_t] = max_time_step(dim, bases, gbases, x0, x1);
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

// is_valid()/max_time_step() run interval arithmetic in directed rounding
// modes (miso's rounding regions) and must restore the caller's mode on every
// exit path, including throws. A leak here is invisible locally but silently
// changes the rounding of every later floating-point operation on this thread.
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
		auto [valid, id] = is_valid(3, *debug.bases, *debug.geometry_bases, u);
		REQUIRE(valid);
		REQUIRE(sum_tenths() == before);
	}

	// Throwing paths must leave the rounding mode as they found it too: an
	// element the checks do not cover (a depth cap miso refuses), and a
	// malformed DegenerateMesh (refused before any rounding region).
	{
		REQUIRE_THROWS(is_valid(3, *debug.bases, *debug.geometry_bases, u, 0, 60));
		REQUIRE(sum_tenths() == before);
		DegenerateMesh degenerate;
		degenerate.corners.resize(debug.bases->size());
		REQUIRE_THROWS(is_valid(3, *debug.bases, *debug.geometry_bases, u, 0, 40, conservative_default_max_iter, nullptr, &degenerate));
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
			const auto [serial_valid, serial_id] =
				is_valid(dim, *debug.bases, *debug.geometry_bases, u);

			utils::NThread::get().set_num_threads(8);
			const auto [par_valid, par_id] =
				is_valid(dim, *debug.bases, *debug.geometry_bases, u);

			CHECK(serial_valid == par_valid);
			// Which element is reported must be deterministic too, otherwise
			// logs drift run to run.
			CHECK(serial_id == par_id);
		}
	}

	utils::NThread::get().set_num_threads(static_cast<int>(n_threads_before));
}

#endif

#include <polyfem/utils/Jacobian.hpp>
#include <polyfem/autogen/auto_p_bases.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

namespace
{
	/// One Lagrange simplex of this order with nodes @p nodes (polyfem node order).
	polyfem::basis::ElementBases make_lagrange_simplex_basis(const int dim, const int order, const Eigen::MatrixXd &nodes, const int global_offset = 0)
	{
		polyfem::basis::ElementBases element;
		element.bases.resize(nodes.rows());
		for (int i = 0; i < nodes.rows(); ++i)
		{
			polyfem::RowVectorNd node = nodes.row(i);
			element.bases[i].init(order, global_offset + i, i, node);
			element.bases[i].set_basis([dim, order, i](const Eigen::MatrixXd &uv, Eigen::MatrixXd &val) {
				if (dim == 2)
					polyfem::autogen::p_basis_value_2d(false, order, i, uv, val);
				else
					polyfem::autogen::p_basis_value_3d(false, order, i, uv, val);
			});
			element.bases[i].set_grad([dim, order, i](const Eigen::MatrixXd &uv, Eigen::MatrixXd &val) {
				if (dim == 2)
					polyfem::autogen::p_grad_basis_value_2d(false, order, i, uv, val);
				else
					polyfem::autogen::p_grad_basis_value_3d(false, order, i, uv, val);
			});
		}
		return element;
	}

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

		return make_lagrange_simplex_basis(dim, 1, nodes, global_offset);
	}

} // namespace


#ifdef POLYFEM_WITH_MISO
#include <fstream>
#include <filesystem>
#include <polyfem/io/ResourceIO.hpp>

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
				CHECK(marked.corners[0].vertex == vertex);
				CHECK((marked.rest_lo.row(corners[0].near_nodes[0]).array() == marked.rest_lo.row(vertex).array()).all());
				// Unmarked, det J = 0 at the corner is an inversion: not certified.
				// Marked, the zero there is known and the rest of the element is
				// certified; a translation keeps it so.
				{
					const auto [valid, id] = is_valid(dim, bs, bs, zero, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &unmarked);
					CHECK_FALSE(valid);
					CHECK(id == 0);
				}
				CHECK(std::get<0>(is_valid(dim, bs, bs, zero, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &marked)));
				CHECK(count_invalid(dim, bs, bs, zero, conservative_default_max_depth, conservative_default_max_iter, nullptr, &marked).empty());
				const Eigen::VectorXd translation = Eigen::VectorXd::Constant(cp.size(), 0.125);
				const auto [t, id, inv_t] = max_time_step(dim, bs, bs, zero, translation, 1e-3, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &marked);
				CHECK(t == 1);
				CHECK(id == -1);
				// The checks compare det J with 0 only: at the corner it is 0.
				CHECK_THROWS(is_valid(dim, bs, bs, zero, 1e-3, conservative_default_max_depth, conservative_default_max_iter, nullptr, &marked));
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
		const int near = near_node(dim, 0, 1);
		cp.row(near) = cp.row(0);
		std::vector<DegenerateCorner> corners(1);
		corners[0].vertex = 0;
		corners[0].near_nodes = {near};

		// A collapsed corner fails the plain check (det J is 0 there); with the
		// metadata the degenerate check accepts it.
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
			CHECK_THROWS(stats.count_flipped_elements(*mesh, bs));
		}
		// Rest declarations are trusted and canonicalized, not re-verified.
		{
			cp = p3_nodes(dim);
			const std::vector<basis::ElementBases> bs{bernstein_p3_basis(cp)};
			const auto marked = make_degenerate_mesh(dim, bs, bs, corners);
			CHECK((marked.rest_lo.row(near).array() == marked.rest_lo.row(0).array()).all());
			CHECK((marked.rest_hi.row(near).array() == marked.rest_hi.row(0).array()).all());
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

	// A reflection keeps the collapse but reverses the orientation: invalid,
	// and the step towards it (det J affine in t, 0 at t = 1/2 everywhere)
	// is capped in (0.4, 0.5].
	Eigen::VectorXd inverted = zero;
	for (int i = 0; i < 20; ++i)
		inverted[3 * i] = -2 * cp(i, 0);
	{
		const auto [valid, id] = is_valid(3, bs, bs, inverted, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m);
		CHECK_FALSE(valid);
		CHECK(id == 0);
	}
	{
		const auto [t, id, inv_t] = max_time_step(3, bs, bs, zero, inverted, 1e-3, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m);
		CAPTURE(t, inv_t);
		CHECK(id == 0);
		CHECK(t > 0.4);
		CHECK(t <= 0.5);
		CHECK(inv_t >= 0.5);
		CHECK(inv_t <= t + 1e-3);
	}

	// The collapse has to hold: a marked control point moved off its corner is an error.
	Eigen::VectorXd separated = zero;
	separated[4 * 3] = -0.25;
	CHECK_THROWS(is_valid(3, bs, bs, separated, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m));
	CHECK_THROWS(max_time_step(3, bs, bs, zero, separated, 1e-3, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m));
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
	// The converted coefficients enclose the exact ones: the map is
	// x + 0.25 x y e_0 on the nodes, whose cubic Bernstein coefficients are
	// those of the Lagrange interpolant; the enclosures are tight.
	for (int i = 0; i < 20; ++i)
		for (int c = 0; c < 3; ++c)
			CHECK(m.rest_hi(i, c) - m.rest_lo(i, c) < 1e-12);
	// The degenerate check certifies the map from these enclosures.
	CHECK(std::get<0>(is_valid(3, bs, gbs, Eigen::VectorXd::Zero(60), 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m)));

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
	// The declared collapse is what the check certifies: valid at rest, and a
	// displacement that separates a collapsed control point from its corner,
	// however slightly, is refused.
	const Eigen::VectorXd zero = Eigen::VectorXd::Zero(60);
	CHECK(std::get<0>(is_valid(3, bs, gbs, zero, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m)));
	Eigen::VectorXd separated = zero;
	separated[12] = 1e-12;
	CHECK_THROWS(is_valid(3, bs, gbs, separated, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m));
}

// The checks cover order 4 on both simplices (the API, apart from the quadrature
// rules the energy needs): a single element at rest is valid, its reflection is
// not, the step towards the reflection is capped at the time det J vanishes,
// and an interior node pushed far enough inverts the element strictly inside,
// where only subdivision finds it.
TEST_CASE("jacobian-p4-elements", "[jacobian]")
{
	for (const int dim : {2, 3})
	{
		Eigen::MatrixXd cp;
		if (dim == 2)
			p_nodes_2d(4, cp);
		else
			p_nodes_3d(4, cp);
		const int n = cp.rows();
		const std::vector<basis::ElementBases> bs{make_lagrange_simplex_basis(dim, 4, cp)};
		const Eigen::VectorXd zero = Eigen::VectorXd::Zero(n * dim);
		CAPTURE(dim);
		CHECK(std::get<0>(is_valid(dim, bs, bs, zero)));
		CHECK(count_invalid(dim, bs, bs, zero).empty());

		// the reflection x -> -x: det J = -1 everywhere; along the step towards it
		// det J is affine in t and vanishes at t = 1/2
		Eigen::VectorXd flip = zero;
		for (int i = 0; i < n; ++i)
			flip[i * dim] = -2 * cp(i, 0);
		CHECK_FALSE(std::get<0>(is_valid(dim, bs, bs, flip)));
		{
			const auto [t, id, inv_t] = max_time_step(dim, bs, bs, zero, flip, 1e-3);
			CAPTURE(t, inv_t);
			CHECK(id == 0);
			CHECK(t <= 0.5);
			CHECK(t >= 0.5 - 2e-3);
			CHECK(inv_t >= 0.5);
			CHECK(inv_t <= 0.5 + 2e-3);
		}
		// a step that stays valid: a translation
		{
			const auto [t, id, inv_t] = max_time_step(dim, bs, bs, zero, Eigen::VectorXd::Constant(n * dim, 0.3), 1e-2);
			CHECK(t == 1);
			CHECK(id == -1);
		}

		// an interior node (its basis vanishes to second order at the corners, so
		// the corners' det J never changes) pushed along x
		int interior = -1;
		for (int i = 0; i < n && interior < 0; ++i)
			if ((cp.row(i).array() > 1e-9).all() && cp.row(i).sum() < 1 - 1e-9)
				interior = i;
		REQUIRE(interior >= 0);
		Eigen::VectorXd dir = zero;
		dir[interior * dim] = 1;
		double s = 0.25;
		while (std::get<0>(is_valid(dim, bs, bs, s * dir)) && s < 1e3)
			s *= 2;
		REQUIRE(s < 1e3);
		const Eigen::VectorXd u = s * dir;
		const auto [valid, id] = is_valid(dim, bs, bs, u);
		REQUIRE(!valid);
		CHECK(id == 0);
		// and the step from rest towards it is capped before the inversion
		const auto [t, cap_id, inv_t] = max_time_step(dim, bs, bs, zero, u, 1e-3);
		CHECK(cap_id == 0);
		CHECK(t < 1);
		CHECK(t <= inv_t);
		CHECK(std::get<0>(is_valid(dim, bs, bs, (0.99 * t) * u)));
	}
}
#endif
