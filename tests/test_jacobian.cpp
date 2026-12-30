////////////////////////////////////////////////////////////////////////////////
#include <polyfem/utils/Jacobian.hpp>
#include <polyfem/utils/MatrixUtils.hpp>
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
#include <polyfem/solver/NLProblem.hpp>
#include <polyfem/solver/forms/lagrangian/MatrixLagrangianForm.hpp>
#include <polysolve/linear/Solver.hpp>
#include <polyfem/varforms/VarForm.hpp>

#include "VarFormTestAccess.hpp"
////////////////////////////////////////////////////////////////////////////////

using namespace polyfem;
using namespace polyfem::utils;
using namespace polyfem::autogen;

#ifdef POLYFEM_WITH_MISO

// NFG, the exact arithmetic of miso2's interval library tight, linked to the tests
#include <numerics.h>

namespace
{
	/// The displacement of every element's control points (control_point_displacement),
	/// stacked: one block of rows per element, as the checks see them.
	Eigen::MatrixXd stacked_displacement(const int dim, const std::vector<ElementControlPoints> &control_points, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases, const Eigen::VectorXd &u)
	{
		Eigen::MatrixXd result(0, dim);
		for (size_t e = 0; e < control_points.size(); ++e)
		{
			const Eigen::MatrixXd d = control_point_displacement(dim, control_points[e], bases[e], gbases[e], u);
			result.conservativeResize(result.rows() + d.rows(), dim);
			result.bottomRows(d.rows()) = d;
		}
		return result;
	}
} // namespace
namespace
{
	std::shared_ptr<State> get_state(int dim, const std::string &material_type = "NeoHookean", const int discr_order = 1, const std::string &check_inversion = "Discrete", const json &overrides = json::object())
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

		in_args.merge_patch(overrides);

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
	// Exactly: with t = s / T (T > 0), does c lie in
	// [(1-t) lo0 + t lo1, (1-t) hi0 + t hi1]? Multiplied through by T, so no
	// division is needed: compare c T with (T - s) v0 + s v1, on NFG's bigfloat
	// (a mantissa of any length: sums and products of doubles are exact).
	bool in_segment_box(const double c, const double s, const double T, const double lo0, const double hi0, const double lo1, const double hi1)
	{
		using NFG::bigfloat;
		const bigfloat cT = bigfloat(c) * bigfloat(T);
		const bigfloat a = bigfloat(T) - bigfloat(s), b(s);
		const bigfloat lo = a * bigfloat(lo0) + b * bigfloat(lo1);
		const bigfloat hi = a * bigfloat(hi0) + b * bigfloat(hi1);
		return NFG::sgn(cT - lo) >= 0 && NFG::sgn(hi - cT) >= 0;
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

			const std::vector<ElementControlPoints> control_points = element_control_points(dim, bases, gbases);

			// Rest position of each node, to build cancelling displacements.
			Eigen::VectorXd rest_dof = zero;
			for (int e = 0; e < (int)bases.size(); ++e)
			{
				// Same-order conforming elements: each displacement the check
				// receives is an entry of the solver's vector, not computed.
				REQUIRE(!control_points[e].nodes.empty());
				Eigen::MatrixXd positions;
				gbases[e].eval_geom_mapping(control_point_nodes(dim, control_points[e].order), positions);
				for (int k = 0; k < (int)control_points[e].nodes.size(); ++k)
					rest_dof.segment(control_points[e].nodes[k] * dim, dim) = positions.row(k).transpose();
			}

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

				const Eigen::MatrixXd cp0 = stacked_displacement(dim, control_points, bases, gbases, x0);
				const Eigen::MatrixXd cp1 = stacked_displacement(dim, control_points, bases, gbases, x1);
				const Eigen::MatrixXd cps = stacked_displacement(dim, control_points, bases, gbases, xs);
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

namespace
{
	/// One simplex element of this order with control points @p nodes (polyfem node
	/// order, one row per node, global index = offset + local index): Lagrange values
	/// or, with @p bernstein, Bernstein coefficients.
	polyfem::basis::ElementBases make_simplex_basis(const int dim, const int order, const Eigen::MatrixXd &nodes, const bool bernstein, const int global_offset = 0)
	{
		polyfem::basis::ElementBases element;
		element.bases.resize(nodes.rows());
		for (int i = 0; i < nodes.rows(); ++i)
		{
			polyfem::RowVectorNd node = nodes.row(i);
			element.bases[i].init(order, global_offset + i, i, node);
			element.bases[i].set_basis([dim, order, i, bernstein](const Eigen::MatrixXd &uv, Eigen::MatrixXd &val) {
				if (dim == 2)
					polyfem::autogen::p_basis_value_2d(bernstein, order, i, uv, val);
				else
					polyfem::autogen::p_basis_value_3d(bernstein, order, i, uv, val);
			});
			element.bases[i].set_grad([dim, order, i, bernstein](const Eigen::MatrixXd &uv, Eigen::MatrixXd &val) {
				if (dim == 2)
					polyfem::autogen::p_grad_basis_value_2d(bernstein, order, i, uv, val);
				else
					polyfem::autogen::p_grad_basis_value_3d(bernstein, order, i, uv, val);
			});
		}
		return element;
	}

	polyfem::basis::ElementBases make_lagrange_simplex_basis(const int dim, const int order, const Eigen::MatrixXd &nodes, const int global_offset = 0)
	{
		return make_simplex_basis(dim, order, nodes, false, global_offset);
	}

	polyfem::basis::ElementBases make_linear_simplex_basis(
		const int dim,
		const int global_offset = 0,
		const Eigen::RowVectorXd &translation = Eigen::RowVectorXd())
	{
		Eigen::MatrixXd nodes = control_point_nodes(dim, 1);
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
	// One Bernstein simplex of this order with control points @p cp (polyfem node order).
	polyfem::basis::ElementBases bernstein_simplex_basis(const int order, const Eigen::MatrixXd &cp)
	{
		return make_simplex_basis(cp.cols(), order, cp, true);
	}

	// Index of the node of this order at v + (w - v) / order, with v, w vertex indices.
	int near_node(const int dim, const int order, const int v, const int w)
	{
		const Eigen::MatrixXd &x = control_point_nodes(dim, order);
		const Eigen::MatrixXd &ref = control_point_nodes(dim, 1);
		const Eigen::RowVectorXd q = ref.row(v) + (ref.row(w) - ref.row(v)) / order;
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
	// A tetrahedron of order 3 (20 nodes) and of order 2 (10 nodes), the input
	// ids reversed: the edges name vertex 0 and the control points next to it
	// on the edges to vertices 1 and 2 (local nodes 4 and 9 at order 3, 4 and 6
	// at order 2).
	for (const int order : {3, 2})
	{
		CAPTURE(order);
		const Eigen::MatrixXd cp = control_point_nodes(3, order);
		const int n = cp.rows();
		const std::vector<polyfem::basis::ElementBases> bs{bernstein_simplex_basis(order, cp)};
		Eigen::VectorXi mapping(n);
		for (int i = 0; i < n; ++i)
			mapping[i] = n - 1 - i;
		const int near1 = near_node(3, order, 0, 1), near2 = near_node(3, order, 0, 2);
		const auto edge = [&](const int a, const int b) { return std::to_string(n - 1 - a) + " " + std::to_string(n - 1 - b) + "\n"; };
		const TempFile file("polyfem_degenerate_edges_test.txt");
		const polyfem::io::FileSystemIO resources(file.path.parent_path());
		file.write(edge(0, near1) + edge(0, near2) + edge(0, near1));
		const auto corners = read_degenerate_edges(resources, file.path.string(), mapping, 3, bs);
		REQUIRE(corners.size() == 1);
		CHECK(corners[0].vertex == 0);
		CHECK(corners[0].near_nodes == std::vector<int>{near1, near2});
		// an invalid id, an id past the mesh, an edge between two control points,
		// a third entry, the reversed direction
		const std::string e01 = edge(0, near1);
		for (const std::string &bad : {std::string("-1 3\n"), std::string("0 40\n"), edge(near1, near2), e01.substr(0, e01.size() - 1) + " extra\n", edge(near1, 0)})
		{
			file.write(bad);
			CHECK_THROWS(read_degenerate_edges(resources, file.path.string(), mapping, 3, bs));
		}
	}
}

TEST_CASE("degenerate corners are allowed at every vertex, zero order and element order", "[jacobian][degenerate]")
{
	for (const int dim : {2, 3})
		for (const int element_order : {2, 3})
			for (int vertex = 0; vertex <= dim; ++vertex)
				for (int order = 1; order <= (dim == 3 ? 2 : 1); ++order)
				{
					CAPTURE(dim, element_order, vertex, order);
					Eigen::MatrixXd cp = control_point_nodes(dim, element_order);
					std::vector<DegenerateCorner> corners(1);
					corners[0].vertex = vertex;
					for (int w = 0; w <= dim && (int)corners[0].near_nodes.size() < order; ++w)
					{
						if (w == vertex)
							continue;
						const int node = near_node(dim, element_order, vertex, w);
						cp.row(node) = cp.row(vertex);
						corners[0].near_nodes.push_back(node);
					}
					const std::vector<polyfem::basis::ElementBases> bs{bernstein_simplex_basis(element_order, cp)};
					const Eigen::VectorXd zero = Eigen::VectorXd::Zero(cp.size());
					const DegenerateMesh unmarked = make_degenerate_mesh(dim, bs, bs, {});
					const DegenerateMesh marked = make_degenerate_mesh(dim, bs, bs, corners);
					CHECK(marked.order == element_order);
					CHECK(marked.corners[0].vertex == vertex);
					CHECK((marked.control_points[0].rest.row(corners[0].near_nodes[0]).array() == marked.control_points[0].rest.row(vertex).array()).all());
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
		for (const int order : {2, 3})
		{
			CAPTURE(dim, order);
			Eigen::MatrixXd cp = control_point_nodes(dim, order);
			Eigen::MatrixXi cells(1, dim + 1);
			for (int i = 0; i <= dim; ++i)
				cells(0, i) = i;
			auto mesh = mesh::Mesh::create(mesh::MeshData(cp.topRows(dim + 1), cells));
			const int collapsed = near_node(dim, order, 0, 1);
			cp.row(collapsed) = cp.row(0);
			std::vector<DegenerateCorner> corners(1);
			corners[0].vertex = 0;
			corners[0].near_nodes = {collapsed};

			// A collapsed corner fails the plain check (det J is 0 there); with the
			// metadata the degenerate check accepts it.
			{
				auto bs = std::vector<basis::ElementBases>{bernstein_simplex_basis(order, cp)};
				bs[0].has_parameterization = true;
				bs[0].set_quadrature([dim](quadrature::Quadrature &q) {
					q.points = control_point_nodes(dim, 1);
					q.weights = Eigen::VectorXd::Ones(dim + 1);
				});
				const auto marked = make_degenerate_mesh(dim, bs, bs, corners);
				io::OutStatsData stats;
				CHECK_NOTHROW(stats.count_flipped_elements(*mesh, bs, &marked));
				CHECK_THROWS(stats.count_flipped_elements(*mesh, bs));
			}
			// Rest declarations are trusted and canonicalized, not re-verified.
			{
				cp = control_point_nodes(dim, order);
				const std::vector<basis::ElementBases> bs{bernstein_simplex_basis(order, cp)};
				const auto marked = make_degenerate_mesh(dim, bs, bs, corners);
				CHECK((marked.control_points[0].rest.row(collapsed).array() == marked.control_points[0].rest.row(0).array()).all());
				CHECK((marked.control_points[0].rest_hi.row(collapsed).array() == marked.control_points[0].rest_hi.row(0).array()).all());
			}
		}
}

TEST_CASE("degenerate checks detect inversion and require the collapse", "[jacobian][degenerate]")
{
	// A tetrahedron of order 3 with two control points collapsed onto vertex 0.
	Eigen::MatrixXd cp = control_point_nodes(3, 3);
	cp.row(4) = cp.row(0);
	cp.row(9) = cp.row(0);
	const std::vector<polyfem::basis::ElementBases> bs{bernstein_simplex_basis(3, cp)};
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
	// Curved Lagrange geometry of order 3 with a Bernstein displacement of order 3.
	const Eigen::MatrixXd uv = control_point_nodes(3, 3);
	Eigen::MatrixXd x = uv;
	x.col(0).array() += 0.25 * uv.col(0).array() * uv.col(1).array();
	const std::vector<polyfem::basis::ElementBases> gbs{make_lagrange_simplex_basis(3, 3, x)};
	const std::vector<polyfem::basis::ElementBases> bs{bernstein_simplex_basis(3, uv)};
	const DegenerateMesh m = make_degenerate_mesh(3, bs, gbs, {});
	// The converted coefficients enclose the exact ones: the map is
	// x + 0.25 x y e_0 on the nodes, whose Bernstein coefficients of order 3 are
	// those of the Lagrange interpolant; the enclosures are tight.
	const ElementControlPoints &cp = m.control_points[0];
	for (int i = 0; i < 20; ++i)
		for (int c = 0; c < 3; ++c)
			CHECK(cp.rest_hi(i, c) - cp.rest(i, c) < 1e-12);
	// The degenerate check certifies the map from these enclosures.
	CHECK(std::get<0>(is_valid(3, bs, gbs, Eigen::VectorXd::Zero(60), 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m)));

	// Lower-order geometry: its Bernstein coefficients are degree-elevated to the
	// displacement's order; the identity map's are the nodes themselves.
	for (const int q : {1, 2})
	{
		CAPTURE(q);
		const std::vector<polyfem::basis::ElementBases> lower{make_lagrange_simplex_basis(3, q, control_point_nodes(3, q))};
		const DegenerateMesh ml = make_degenerate_mesh(3, bs, lower, {});
		for (int i = 0; i < 20; ++i)
			for (int c = 0; c < 3; ++c)
			{
				CHECK(ml.control_points[0].rest(i, c) <= uv(i, c));
				CHECK(ml.control_points[0].rest_hi(i, c) >= uv(i, c));
				CHECK(ml.control_points[0].rest_hi(i, c) - ml.control_points[0].rest(i, c) < 1e-14);
			}
	}
	// Geometry above the displacement's order is refused.
	const std::vector<polyfem::basis::ElementBases> p2{bernstein_simplex_basis(2, control_point_nodes(3, 2))};
	CHECK_THROWS(make_degenerate_mesh(3, p2, gbs, {}));
}

TEST_CASE("trusted Lagrange collapse uses one coefficient enclosure", "[jacobian][degenerate][trusted-collapse]")
{
	// A tetrahedron of order 3: Lagrange geometry, Bernstein displacement.
	const auto uv = control_point_nodes(3, 3);
	const std::vector<basis::ElementBases> bs{bernstein_simplex_basis(3, uv)}, gbs{make_lagrange_simplex_basis(3, 3, uv)};
	std::vector<DegenerateCorner> corners(1);
	corners[0].vertex = 0;
	corners[0].near_nodes = {4, 9};
	const auto m = make_degenerate_mesh(3, bs, gbs, corners);
	CHECK((m.control_points[0].rest.row(4).array() == m.control_points[0].rest.row(0).array()).all());
	CHECK((m.control_points[0].rest_hi.row(9).array() == m.control_points[0].rest_hi.row(0).array()).all());
	// The declared collapse is what the check certifies: valid at rest, and a
	// displacement that separates a collapsed control point from its corner,
	// however slightly, is refused.
	const Eigen::VectorXd zero = Eigen::VectorXd::Zero(60);
	CHECK(std::get<0>(is_valid(3, bs, gbs, zero, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m)));
	Eigen::VectorXd separated = zero;
	separated[12] = 1e-12;
	CHECK_THROWS(is_valid(3, bs, gbs, separated, 0, conservative_default_max_depth, conservative_default_max_iter, nullptr, &m));
}

// A Bernstein displacement basis on the plain path (no degenerate mesh): the
// element's control points are its Bernstein coefficients, the geometry
// converted to them, and the checks agree with the same element given in
// Lagrange form.
TEST_CASE("bernstein and lagrange forms of one element agree", "[jacobian][bernstein]")
{
	std::mt19937 gen(7);
	std::uniform_real_distribution<double> dist(-1, 1);
	for (const int dim : {2, 3})
		for (const int order : {2, 3})
		{
			CAPTURE(dim, order);
			const Eigen::MatrixXd uv = control_point_nodes(dim, order);
			const int n = uv.rows();
			// a curved Lagrange geometry, shared by both forms
			Eigen::MatrixXd x = uv;
			x.col(0).array() += 0.2 * uv.col(0).array() * uv.col(1).array();
			const std::vector<basis::ElementBases> gbs{make_lagrange_simplex_basis(dim, order, x)};
			const std::vector<basis::ElementBases> lagrange{make_lagrange_simplex_basis(dim, order, x)};
			const std::vector<basis::ElementBases> bernstein{bernstein_simplex_basis(order, x)};

			// Bernstein coefficients as they are, Lagrange values at the nodes
			const std::vector<ElementControlPoints> cp_b = element_control_points(dim, bernstein, gbs);
			const std::vector<ElementControlPoints> cp_l = element_control_points(dim, lagrange, gbs);
			REQUIRE(cp_b.size() == 1);
			CHECK(cp_b[0].bernstein);
			CHECK(cp_b[0].order == order);
			REQUIRE((int)cp_b[0].nodes.size() == n);
			for (int i = 0; i < n; ++i)
				CHECK(cp_b[0].nodes[i] == i);
			CHECK_FALSE(cp_l[0].bernstein);
			CHECK(cp_l[0].order == order);
			REQUIRE((int)cp_l[0].nodes.size() == n);
			// the geometry's Bernstein coefficients enclose the Lagrange interpolant's
			for (int i = 0; i < n; ++i)
				for (int c = 0; c < dim; ++c)
					CHECK(cp_b[0].rest_hi(i, c) - cp_b[0].rest(i, c) < 1e-12);
			// the rest is the geometry's in both forms: one enclosure
			CHECK(cp_l[0].rest == cp_b[0].rest);
			CHECK(cp_l[0].rest_hi == cp_b[0].rest_hi);

			// One displacement field in both forms: Bernstein coefficients b, and
			// its values at the nodes for the Lagrange element.
			Eigen::VectorXd u_b(n * dim);
			for (Eigen::Index i = 0; i < u_b.size(); ++i)
				u_b(i) = 0.02 * dist(gen);
			Eigen::VectorXd u_l = Eigen::VectorXd::Zero(n * dim);
			for (int i = 0; i < n; ++i)
			{
				Eigen::MatrixXd val;
				if (dim == 3)
					p_basis_value_3d(true, order, i, uv, val);
				else
					p_basis_value_2d(true, order, i, uv, val);
				for (int k = 0; k < n; ++k)
					u_l.segment(k * dim, dim) += val(k) * u_b.segment(i * dim, dim);
			}
			CHECK(control_point_displacement(dim, cp_b[0], bernstein[0], gbs[0], u_b) == utils::unflatten(u_b, dim));

			// same verdicts: valid at rest and under the small displacement
			CHECK(std::get<0>(is_valid(dim, bernstein, gbs, Eigen::VectorXd::Zero(n * dim), 0, conservative_default_max_depth, conservative_default_max_iter, &cp_b)));
			CHECK(std::get<0>(is_valid(dim, bernstein, gbs, u_b, 0, conservative_default_max_depth, conservative_default_max_iter, &cp_b)));
			CHECK(std::get<0>(is_valid(dim, lagrange, gbs, u_l, 0, conservative_default_max_depth, conservative_default_max_iter, &cp_l)));
			// the reflection of the first coordinate, x0 -> -x0, in each form's own
			// coefficients (the Bernstein ones are the geometry's, to the rounding of
			// its enclosure): det J changes sign at t = 1/2 over the whole element
			Eigen::VectorXd flip_b = Eigen::VectorXd::Zero(n * dim), flip_l = flip_b;
			for (int i = 0; i < n; ++i)
			{
				flip_b[i * dim] = -2 * cp_b[0].rest(i, 0);
				flip_l[i * dim] = -2 * x(i, 0);
			}
			CHECK_FALSE(std::get<0>(is_valid(dim, bernstein, gbs, flip_b, 0, conservative_default_max_depth, conservative_default_max_iter, &cp_b)));
			CHECK_FALSE(std::get<0>(is_valid(dim, lagrange, gbs, flip_l, 0, conservative_default_max_depth, conservative_default_max_iter, &cp_l)));
			const auto [t_b, id_b, inv_b] = max_time_step(dim, bernstein, gbs, u_b, flip_b, 1e-3, 0, conservative_default_max_depth, conservative_default_max_iter, &cp_b);
			const auto [t_l, id_l, inv_l] = max_time_step(dim, lagrange, gbs, u_l, flip_l, 1e-3, 0, conservative_default_max_depth, conservative_default_max_iter, &cp_l);
			CAPTURE(t_b, t_l, inv_b, inv_l);
			CHECK(id_b == 0);
			CHECK(id_l == 0);
			CHECK(t_b < 1);
			CHECK(t_l < 1);
			CHECK(std::abs(t_b - t_l) < 2e-3);
			CHECK(std::abs(inv_b - inv_l) < 2e-3);
			const auto [t2_b, id2_b, inv2_b] = max_time_step(dim, bernstein, gbs, Eigen::VectorXd::Zero(n * dim), u_b, 1e-3, 0, conservative_default_max_depth, conservative_default_max_iter, &cp_b);
			CHECK(t2_b == 1);
			CHECK(id2_b == -1);

			// the static check of one element of this dimension and order (the tool)
			const Eigen::MatrixXd d_l = control_point_displacement(dim, cp_l[0], lagrange[0], gbs[0], u_l);
			CHECK(check_element_static(order, x, d_l, 0, conservative_default_max_iter) == StaticJacobianStatus::Valid);
			CHECK(check_element_static(order, x, utils::unflatten(flip_l, dim), 0, conservative_default_max_iter) == StaticJacobianStatus::Invalid);
		}
}

// Geometry of lower order than a Bernstein displacement on the plain path: the
// geometry's coefficients are degree-elevated to the displacement's order.
TEST_CASE("bernstein displacement on linear geometry", "[jacobian][bernstein]")
{
	for (const int dim : {2, 3})
	{
		CAPTURE(dim);
		const Eigen::MatrixXd uv = control_point_nodes(dim, 3);
		const int n = uv.rows();
		const std::vector<basis::ElementBases> gbs{make_linear_simplex_basis(dim)};
		const std::vector<basis::ElementBases> bs{bernstein_simplex_basis(3, uv)};
		const std::vector<ElementControlPoints> cps = element_control_points(dim, bs, gbs);
		REQUIRE(cps.size() == 1);
		const ElementControlPoints &cp = cps[0];
		CHECK(cp.bernstein);
		CHECK(cp.order == 3);
		CHECK((int)cp.nodes.size() == n);
		// the identity's coefficients of order 3 are the nodes
		for (int i = 0; i < n; ++i)
			for (int c = 0; c < dim; ++c)
			{
				CHECK(cp.rest(i, c) <= uv(i, c));
				CHECK(cp.rest_hi(i, c) >= uv(i, c));
				CHECK(cp.rest_hi(i, c) - cp.rest(i, c) < 1e-14);
			}
		const Eigen::VectorXd zero = Eigen::VectorXd::Zero(n * dim);
		CHECK(std::get<0>(is_valid(dim, bs, gbs, zero, 0, conservative_default_max_depth, conservative_default_max_iter, &cps)));
		CHECK(std::get<0>(is_valid(dim, bs, gbs, zero)));
		Eigen::VectorXd flip = zero;
		for (int i = 0; i < n; ++i)
			flip[i * dim] = -2 * uv(i, 0);
		CHECK_FALSE(std::get<0>(is_valid(dim, bs, gbs, flip, 0, conservative_default_max_depth, conservative_default_max_iter, &cps)));
		const auto [t, id, inv_t] = max_time_step(dim, bs, gbs, zero, flip, 1e-3, 0, conservative_default_max_depth, conservative_default_max_iter, &cps);
		CAPTURE(t, inv_t);
		CHECK(id == 0);
		CHECK(t <= 0.5);
		CHECK(t >= 0.5 - 2e-3);
		CHECK(inv_t >= 0.5);
		// geometry above the displacement's order is not a Bernstein element:
		// the Lagrange path evaluates the displacement at the geometry's nodes
		const std::vector<basis::ElementBases> p2{bernstein_simplex_basis(2, control_point_nodes(dim, 2))};
		const std::vector<basis::ElementBases> g3{make_lagrange_simplex_basis(dim, 3, uv)};
		const ElementControlPoints mixed = element_control_points(dim, p2[0], g3[0]);
		CHECK_FALSE(mixed.bernstein);
		CHECK(mixed.order == 3);
		CHECK(mixed.nodes.empty());
		CHECK(std::get<0>(is_valid(dim, p2, g3, Eigen::VectorXd::Zero(p2[0].bases.size() * dim))));
	}
}

// A Lagrange displacement above the geometry's order (a linear mesh with
// higher-order elements, the common case): the displacement enters as the
// Lagrange values it is, the rest as the enclosure of the geometry's Bernstein
// coefficients of the displacement's order.
TEST_CASE("lagrange displacement on lower-order geometry encloses the rest", "[jacobian]")
{
	for (const int dim : {2, 3})
		for (const int q : {1, 2})
		{
			CAPTURE(dim, q);
			const Eigen::MatrixXd uv = control_point_nodes(dim, 3);
			const int n = uv.rows();
			const std::vector<basis::ElementBases> gbs{make_lagrange_simplex_basis(dim, q, control_point_nodes(dim, q))};
			const std::vector<basis::ElementBases> bs{make_lagrange_simplex_basis(dim, 3, uv)};
			const std::vector<ElementControlPoints> cps = element_control_points(dim, bs, gbs);
			REQUIRE(cps.size() == 1);
			const ElementControlPoints &cp = cps[0];
			CHECK_FALSE(cp.bernstein);
			CHECK(cp.order == 3);
			REQUIRE((int)cp.nodes.size() == n);
			// the identity's coefficients of order 3 are the nodes
			for (int i = 0; i < n; ++i)
				for (int c = 0; c < dim; ++c)
				{
					CHECK(cp.rest(i, c) <= uv(i, c));
					CHECK(cp.rest_hi(i, c) >= uv(i, c));
					CHECK(cp.rest_hi(i, c) - cp.rest(i, c) < 1e-14);
				}
			const Eigen::VectorXd zero = Eigen::VectorXd::Zero(n * dim);
			CHECK(std::get<0>(is_valid(dim, bs, gbs, zero, 0, conservative_default_max_depth, conservative_default_max_iter, &cps)));
			Eigen::VectorXd flip = zero;
			for (int i = 0; i < n; ++i)
				flip[cp.nodes[i] * dim] = -2 * uv(i, 0);
			CHECK_FALSE(std::get<0>(is_valid(dim, bs, gbs, flip, 0, conservative_default_max_depth, conservative_default_max_iter, &cps)));
			const auto [t, id, inv_t] = max_time_step(dim, bs, gbs, zero, flip, 1e-3, 0, conservative_default_max_depth, conservative_default_max_iter, &cps);
			CAPTURE(t, inv_t);
			CHECK(id == 0);
			CHECK(t <= 0.5);
			CHECK(t >= 0.5 - 2e-3);
			CHECK(inv_t >= 0.5);
		}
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
		const Eigen::MatrixXd &cp = control_point_nodes(dim, 4);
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

#ifdef POLYFEM_WITH_MISO
TEST_CASE("a declared collapsed corner moves with its corner through a solve", "[degenerate][trusted-collapse][solve]")
{
	// One tetrahedron of order 2. The node of the edge from vertex 0 to vertex 2
	// sits a quarter of the way from vertex 0, so that edge's Bernstein control
	// point is vertex 0: det J = l1 + 2 l2 + l3 (barycentric coordinates of
	// vertices 1 to 3), 0 only at vertex 0. The face z = 0 is lifted by 1.5,
	// past vertex 0, so the projected start is inverted and the augmented
	// Lagrangian phase runs; a body force bends the element.
	const TempFile mesh("polyfem_collapsed_corner_solve.msh");
	mesh.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n10\n"
			   "1 0 0 1\n2 1 0 0\n3 0 0 0\n4 0 1 0\n"
			   "5 0.5 0 0.5\n6 0.5 0 0\n7 0 0 0.75\n8 0 0.5 0.5\n9 0 0.5 0\n10 0.5 0.5 0\n"
			   "$EndNodes\n$Elements\n1\n1 11 2 0 0 1 2 3 4 5 6 7 8 9 10\n$EndElements\n");
	const TempFile edges("polyfem_collapsed_corner_solve_edges.txt");
	edges.write("0 6\n");

	json args = R"({
		"geometry": [{"surface_selection": [{"id": 1, "axis": "-z", "position": 0.001}]}],
		"space": {"discr_order": 2, "basis_type": "Bernstein"},
		"materials": {"type": "NeoHookean", "E": 100, "nu": 0.3},
		"boundary_conditions": {"dirichlet_boundary": [{"id": 1, "value": [0, 0, 1.5]}], "rhs": [1, 0, 0]},
		"solver": {"linear": {"solver": "Eigen::SparseLU"}, "advanced": {"check_inversion": "Conservative"}},
		"output": {"log": {"level": "warning"}}
	})"_json;
	args["geometry"][0]["mesh"] = mesh.path.string();
	args["solver"]["advanced"]["degenerate_edges"] = edges.path.string();

	State state;
	state.init(args, true);
	state.set_max_threads(1);
	state.load_mesh();
	Eigen::MatrixXd sol;
	REQUIRE_NOTHROW(state.solve(sol));

	const auto form = std::dynamic_pointer_cast<varform::ElasticVarForm>(state.variational_formulation);
	REQUIRE(form);
	const auto data = test::VarFormTestAccess::elastic_form_data(*form);
	const Eigen::VectorXi &input_to_node = data.space.space_in_node_to_node;
	REQUIRE(input_to_node.size() == 10);
	const Eigen::VectorXd u = sol.col(0);
	const int corner = input_to_node[0], collapsed = input_to_node[6];
	// The collapsed control point moved with its corner, exactly.
	for (int d = 0; d < 3; ++d)
		CHECK(u(collapsed * 3 + d) == u(corner * 3 + d));
	CHECK(u(corner * 3 + 2) > 1);
	// The body force is -rhs, so the free corner moves toward -x.
	CHECK(u(corner * 3) < 0);
}
#endif
