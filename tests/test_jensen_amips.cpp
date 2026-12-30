// JensenAMIPS (solver::BernsteinValidityForm) at every simplex order polyfem has
// bases for (P1-P4), in 2D and 3D, and the conical product quadrature it falls
// back to when polyfem's rule of the order it needs has non-positive weights.

#include "TestTempPath.hpp"
#include "VarFormTestAccess.hpp"

#include <polyfem/State.hpp>
#include <polyfem/quadrature/ConicalProductQuadrature.hpp>
#include <polyfem/solver/forms/BernsteinIsometricForm.hpp>
#include <polyfem/solver/forms/BernsteinValidityForm.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <string>

using namespace polyfem;

namespace
{
	/// The unit square cut into n x n squares of two triangles, or the unit cube cut
	/// into n^3 cubes of six tetrahedra around the diagonal; positively oriented.
	void unit_grid(const int dim, const int n, Eigen::MatrixXd &V, Eigen::MatrixXi &F)
	{
		const int m = n + 1;
		V.resize(dim == 2 ? m * m : m * m * m, 3);
		F.resize(dim == 2 ? 2 * n * n : 6 * n * n * n, dim + 1);
		int r = 0;
		if (dim == 2)
		{
			for (int j = 0; j < m; ++j)
				for (int i = 0; i < m; ++i)
					V.row(r++) << i / double(n), j / double(n), 0;
			int f = 0;
			for (int j = 0; j < n; ++j)
				for (int i = 0; i < n; ++i)
				{
					const int a = j * m + i, b = a + 1, c = a + m, d = c + 1;
					F.row(f++) << a, b, d;
					F.row(f++) << a, d, c;
				}
			return;
		}
		for (int k = 0; k < m; ++k)
			for (int j = 0; j < m; ++j)
				for (int i = 0; i < m; ++i)
					V.row(r++) << i / double(n), j / double(n), k / double(n);
		const std::array<std::array<int, 3>, 6> perms = {{{{0, 1, 2}}, {{0, 2, 1}}, {{1, 0, 2}}, {{1, 2, 0}}, {{2, 0, 1}}, {{2, 1, 0}}}};
		int f = 0;
		for (int k = 0; k < n; ++k)
			for (int j = 0; j < n; ++j)
				for (int i = 0; i < n; ++i)
					for (const auto &p : perms)
					{
						// path from corner 0 to corner 7 of the cube, one axis at a time
						Eigen::Vector4i t;
						int bits = 0;
						for (int s = 0; s <= 3; ++s)
						{
							t(s) = ((k + (bits >> 2 & 1)) * m + j + (bits >> 1 & 1)) * m + i + (bits & 1);
							if (s < 3)
								bits |= 1 << p[s];
						}
						Eigen::Matrix3d E;
						for (int s = 0; s < 3; ++s)
							E.col(s) = (V.row(t(s + 1)) - V.row(t(0))).transpose();
						if (E.determinant() < 0)
							std::swap(t(2), t(3));
						F.row(f++) = t.transpose();
					}
	}

	/// Writes the grid as a Gmsh 2.2 ASCII mesh and returns its path.
	std::string write_grid(const int dim, const int n)
	{
		Eigen::MatrixXd V;
		Eigen::MatrixXi F;
		unit_grid(dim, n, V, F);
		const auto path = test::unique_temp_path("jensen_amips_grid_" + std::to_string(dim) + "d", ".msh");
		std::ofstream out(path);
		out.precision(17);
		out << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n"
			<< V.rows() << "\n";
		for (int i = 0; i < V.rows(); ++i)
			out << i + 1 << " " << V(i, 0) << " " << V(i, 1) << " " << V(i, 2) << "\n";
		out << "$EndNodes\n$Elements\n"
			<< F.rows() << "\n";
		for (int i = 0; i < F.rows(); ++i)
		{
			out << i + 1 << " " << (dim == 2 ? 2 : 4) << " 2 0 0";
			for (int c = 0; c <= dim; ++c)
				out << " " << F(i, c) + 1;
			out << "\n";
		}
		out << "$EndElements\n";
		return path.string();
	}

	/// x = 0 fixed, x = 1 moved by (-0.2, 0.2[, 0]).
	json jensen_args(const int dim, const int order, const std::string &basis, const std::string &check)
	{
		json args = R"({
			"geometry": [{
				"surface_selection": [
					{"id": 1, "axis": "-x", "position": 0.001},
					{"id": 2, "axis": "+x", "position": 0.999}
				]
			}],
			"materials": {"type": "JensenAMIPS"},
			"solver": {"linear": {"solver": "Eigen::SimplicialLDLT"}, "nonlinear": {"max_iterations": 100}},
			"output": {"log": {"level": "warning"}}
		})"_json;
		args["geometry"][0]["mesh"] = write_grid(dim, dim == 2 ? 3 : 2);
		args["space"] = {{"discr_order", order}, {"basis_type", basis}};
		args["solver"]["advanced"]["check_inversion"] = check;
		json zero = json::array(), moved = json::array();
		for (int d = 0; d < dim; ++d)
		{
			zero.push_back(0.);
			moved.push_back(d == 0 ? -0.2 : (d == 1 ? 0.2 : 0.));
		}
		args["boundary_conditions"]["dirichlet_boundary"] = json::array({{{"id", 1}, {"value", zero}}, {{"id", 2}, {"value", moved}}});
		return args;
	}

	/// Conservative checks exist for triangles up to P4 and tetrahedra up to P3.
	std::string supported_check(const int dim, const int order)
	{
		return dim == 3 && order > 3 ? "Discrete" : "ConservativeStatic";
	}

	std::shared_ptr<varform::ElasticVarForm> prepared_form(State &state)
	{
		auto form = std::dynamic_pointer_cast<varform::ElasticVarForm>(state.variational_formulation);
		REQUIRE(form);
		test::VarFormTestAccess::prepare(*form);
		return form;
	}

	void check_self_test(const solver::BernsteinValidityForm::SelfTestResult &r)
	{
		CHECK(r.n_elements > 0);
		CHECK(r.exact_rel < 1e-11);
		CHECK(r.lower_bound_ok);
		CHECK(r.gradient_rel < 1e-5);
		CHECK(r.hessian_rel < 1e-5);
		CHECK(r.step_margin >= 1 - 1e-8);
		CHECK(r.jensen_ok);
		CHECK(r.assembly_rel <= 1e-12);
	}
} // namespace

TEST_CASE("conical product quadrature", "[quadrature][jensen]")
{
	const int dim = GENERATE(2, 3);
	const int order = GENERATE(1, 2, 5, 15, 20);
	quadrature::Quadrature q;
	quadrature::conical_product_quadrature(dim, order, q);
	const int n = (order + 2) / 2;
	REQUIRE(q.size() == (dim == 2 ? n * n : n * n * n));
	CHECK((q.weights.array() > 0).all());
	CHECK((q.points.array() > 0).all());
	CHECK((q.points.rowwise().sum().array() < 1).all());

	// int x^a y^b (z^c) over the reference simplex = a! b! (c!) / (a + b (+ c) + dim)!
	double worst = 0;
	for (int a = 0; a <= order; ++a)
		for (int b = 0; a + b <= order; ++b)
			for (int c = 0; a + b + c <= order && (dim == 3 || c == 0); ++c)
			{
				const double exact = std::tgamma(a + 1) * std::tgamma(b + 1) * std::tgamma(c + 1) / std::tgamma(a + b + c + dim + 1);
				Eigen::ArrayXd f = q.points.col(0).array().pow(a) * q.points.col(1).array().pow(b);
				if (dim == 3)
					f *= q.points.col(2).array().pow(c);
				worst = std::max(worst, std::abs(q.weights.dot(f.matrix()) - exact) / exact);
			}
	CHECK(worst < 1e-12);
}

TEST_CASE("JensenAMIPS form at any order", "[jensen][form]")
{
	const int dim = GENERATE(2, 3);
	const int order = GENERATE(1, 2, 3, 4);
	const std::string basis = GENERATE("Bernstein", "Lagrange");
	CAPTURE(dim, order, basis);

	State state;
	state.init(jensen_args(dim, order, basis, "Discrete"), true);
	state.load_mesh();
	const auto form = prepared_form(state);
	auto data = test::VarFormTestAccess::elastic_form_data(*form);
	const Eigen::VectorXd x = Eigen::VectorXd::Zero(data.space.n_bases * dim);

	// The default rule (P4 tetrahedra need order 15, whose polyfem rule has negative weights).
	{
		solver::BernsteinValidityForm jensen(data.space.n_bases, data.bases, data.space.geometry_basis_list(), data.assembler, dim == 3, {});
		jensen.init(x);
		check_self_test(jensen.self_test(x));
	}
	// A rule of order 15 chosen by the user, whatever the element order.
	if (order <= 2)
	{
		solver::BernsteinValidityForm::Params params;
		params.quadrature_order = 15;
		solver::BernsteinValidityForm jensen(data.space.n_bases, data.bases, data.space.geometry_basis_list(), data.assembler, dim == 3, params);
		jensen.init(x);
		check_self_test(jensen.self_test(x));
	}
}

TEST_CASE("JensenAMIPS solve at any order", "[jensen][solve]")
{
	const int dim = GENERATE(2, 3);
	const int order = GENERATE(1, 2, 3, 4);
	const std::string basis = GENERATE("Bernstein", "Lagrange");
	const std::string check = supported_check(dim, order);
	CAPTURE(dim, order, basis, check);

	State state;
	state.init(jensen_args(dim, order, basis, check), true);
	state.load_mesh();
	Eigen::MatrixXd sol;
	REQUIRE_NOTHROW(state.solve(sol));

	const auto form = prepared_form(state);
	auto data = test::VarFormTestAccess::elastic_form_data(*form);
	REQUIRE(sol.rows() == data.space.n_bases * dim);
	const Eigen::VectorXd u = sol.col(0);

	// Dirichlet values: every node on x = 0 is fixed, every node on x = 1 is moved.
	int n_fixed = 0, n_moved = 0;
	for (const auto &eb : data.bases)
		for (const auto &b : eb.bases)
			for (const auto &g : b.global())
			{
				const double px = g.node(0);
				if (std::abs(px) > 1e-9 && std::abs(px - 1) > 1e-9)
					continue;
				const bool moved = std::abs(px - 1) <= 1e-9;
				(moved ? n_moved : n_fixed)++;
				for (int d = 0; d < dim; ++d)
				{
					const double expected = moved ? (d == 0 ? -0.2 : (d == 1 ? 0.2 : 0.)) : 0.;
					CHECK(std::abs(u(g.index * dim + d) - expected) < 1e-8);
				}
			}
	CHECK(n_fixed > 0);
	CHECK(n_moved > 0);

	// The result is certified valid by the Jensen form's certificate and, where
	// one exists, by the conservative check.
	solver::BernsteinValidityForm jensen(data.space.n_bases, data.bases, data.space.geometry_basis_list(), data.assembler, dim == 3, {});
	REQUIRE_NOTHROW(jensen.init(u));
	CHECK(jensen.min_relative_coefficient(u) > 0);
	if (check != "Discrete")
	{
		const auto [valid, id, tree] = utils::is_valid(dim, data.bases, data.space.geometry_basis_list(), u);
		CHECK(valid);
	}
}

TEST_CASE("JensenAMIPS: unsupported conservative check fails at setup", "[jensen][solve]")
{
	// No conservative check exists for P4 tetrahedra: the error must stop the
	// solve, not be taken for a rejected line-search step.
	State state;
	state.init(jensen_args(3, 4, "Bernstein", "ConservativeStatic"), true);
	state.load_mesh();
	Eigen::MatrixXd sol;
	REQUIRE_THROWS_WITH(state.solve(sol), Catch::Matchers::ContainsSubstring("does not support 3D elements of order 4"));
}

TEST_CASE("JensenAMIPS time-dependent solve", "[jensen][solve]")
{
	// On linear elements the energy is AMIPS exactly, so both materials must move the same way.
	const int dim = GENERATE(2, 3);
	CAPTURE(dim);

	const auto solve = [dim](const std::string &material, const bool damped) {
		json args = jensen_args(dim, 1, "Lagrange", "Discrete");
		args["materials"] = {{"type", material}, {"weight", 1e5}, {"rho", 1000}};
		if (material == "AMIPS")
			args["materials"].update({{"power", 1}, {"use_rest_pose", true}});
		json zero = json::array(), force = json::array();
		for (int d = 0; d < dim; ++d)
		{
			zero.push_back(0.);
			force.push_back(d == 1 ? 1. : 0.);
		}
		args["boundary_conditions"] = {{"rhs", force}, {"dirichlet_boundary", json::array({{{"id", 1}, {"value", zero}}})}};
		args["time"] = {{"tend", 0.5}, {"dt", 0.1}};
		args["solver"]["advanced"]["bernstein_validity"]["element_weight"] = "volume";
		if (damped)
			args["solver"]["rayleigh_damping"] = json::array({{{"form", "elasticity"}, {"stiffness_ratio", 0.5}}});
		args["output"]["advanced"]["save_time_sequence"] = false;

		State state;
		state.init(args, true);
		state.load_mesh();
		Eigen::MatrixXd sol;
		state.solve(sol);
		return Eigen::VectorXd(sol.col(0));
	};

	const bool damping = GENERATE(false, true);
	CAPTURE(damping);
	const Eigen::VectorXd expected = solve("AMIPS", damping), u = solve("JensenAMIPS", damping);
	REQUIRE(u.size() == expected.size());
	REQUIRE(expected.lpNorm<Eigen::Infinity>() > 1e-3);
	const double error = (u - expected).lpNorm<Eigen::Infinity>() / expected.lpNorm<Eigen::Infinity>();
	CHECK(error < 1e-3);
}

// ---- The smooth AMIPS bound and the isometric bound (JensenIsometric) at every order

namespace
{
	struct BoundVariant
	{
		std::string material; // JensenAMIPS (smooth bound) or JensenIsometric
		std::string barrier;  // JensenIsometric only
	};

	json bound_args(const int dim, const int order, const std::string &basis, const std::string &check, const BoundVariant &v)
	{
		json args = jensen_args(dim, order, basis, check);
		if (v.material == "JensenAMIPS")
			args["solver"]["advanced"]["bernstein_validity"]["bound"] = "smooth";
		else
			args["materials"] = {{"type", "JensenIsometric"}, {"barrier", v.barrier}};
		return args;
	}

	std::unique_ptr<solver::BernsteinValidityForm> make_bound_form(const test::ElasticFormDebugData &data, const int dim, const BoundVariant &v)
	{
		solver::BernsteinValidityForm::Params params;
		if (v.material == "JensenAMIPS")
		{
			params.bound = solver::BernsteinValidityForm::Bound::Smooth;
			return std::make_unique<solver::BernsteinValidityForm>(data.space.n_bases, data.bases, data.space.geometry_basis_list(), data.assembler, dim == 3, params);
		}
		return std::make_unique<solver::BernsteinIsometricForm>(data.space.n_bases, data.bases, data.space.geometry_basis_list(), data.assembler, dim == 3, params);
	}

	/// int density(F) dV over element e (unscaled), conical product rule of order 40.
	double fine_integral(const basis::ElementBases &b, const basis::ElementBases &g, const Eigen::MatrixXd &U, const int dim, const std::function<double(const Eigen::MatrixXd &)> &density)
	{
		quadrature::Quadrature q;
		quadrature::conical_product_quadrature(dim, 40, q);
		std::vector<Eigen::MatrixXd> W;
		g.eval_geom_mapping_grads(q.points, W); // row i = d x / d xi_i
		for (auto &w : W)
			w.transposeInPlace(); // J(a, i) = d x_a / d xi_i, as the form
		double sum = 0;
		for (int k = 0; k < q.points.rows(); ++k)
		{
			Eigen::MatrixXd J = W[k], gr;
			for (size_t j = 0; j < b.bases.size(); ++j)
			{
				b.bases[j].eval_grad(q.points.row(k), gr);
				J.noalias() += U.row(j).transpose() * gr.row(0);
			}
			const Eigen::MatrixXd F = J * W[k].inverse();
			if (!(F.determinant() > 0))
				return std::numeric_limits<double>::infinity();
			sum += q.weights(k) * std::abs(W[k].determinant()) * density(F);
		}
		return sum;
	}
} // namespace

TEST_CASE("Smooth and isometric bounds form at any order", "[jensen][form][bounds_any_order]")
{
	const int dim = GENERATE(2, 3);
	const int order = GENERATE(1, 2, 3, 4);
	const std::string basis = GENERATE("Bernstein", "Lagrange");
	const BoundVariant v = GENERATE(BoundVariant{"JensenAMIPS", ""}, BoundVariant{"JensenIsometric", "log"}, BoundVariant{"JensenIsometric", "inverse"});
	CAPTURE(dim, order, basis, v.material, v.barrier);

	State state;
	state.init(bound_args(dim, order, basis, "Discrete", v), true);
	state.load_mesh();
	const auto form = prepared_form(state);
	auto data = test::VarFormTestAccess::elastic_form_data(*form);
	const int ndof = data.space.n_bases * dim;
	const Eigen::VectorXd x0 = Eigen::VectorXd::Zero(ndof);

	auto bound = make_bound_form(data, dim, v);
	bound->init(x0);
	// at rest, and at a random valid displacement (finite differences, certified step, smooth bound >= AMIPS)
	check_self_test(bound->self_test(x0));
	std::srand(7);
	Eigen::VectorXd x = 0.03 * Eigen::VectorXd::Random(ndof);
	// Lagrange nodes at P3-P4 amplify random displacements in the Bernstein form: shrink until valid
	for (int i = 0; i < 20 && !(bound->min_relative_coefficient(x) > 0.05); ++i)
		x /= 2;
	REQUIRE(bound->min_relative_coefficient(x) > 0.05);
	check_self_test(bound->self_test(x));

	if (v.material == "JensenAMIPS")
		return; // the smooth bound >= AMIPS is checked by self_test

	// the isometric bound >= |F|^2 + h(det F) by fine quadrature, per element
	const bool inverse = v.barrier == "inverse";
	const auto density = [inverse](const Eigen::MatrixXd &F) {
		const double J = F.determinant();
		return F.squaredNorm() + (inverse ? 2 / J : -2 * std::log(J));
	};
	const auto geom = data.space.geometry_basis_list();
	double worst_gap = std::numeric_limits<double>::infinity(), worst_rest = 0;
	for (size_t e = 0; e < data.bases.size(); ++e)
	{
		const Eigen::MatrixXd U0 = bound->local_displacement(e, x0), U = bound->local_displacement(e, x);
		const double E0 = bound->element_energy(e, U0, nullptr, nullptr), E = bound->element_energy(e, U, nullptr, nullptr);
		const double f0 = fine_integral(data.bases[e], geom[e], U0, dim, density), f = fine_integral(data.bases[e], geom[e], U, dim, density);
		REQUIRE(std::isfinite(E0));
		REQUIRE(std::isfinite(E));
		const double scale = E0 / f0; // straight elements at rest: the bound is exact
		worst_rest = std::max(worst_rest, std::abs(E0 - scale * f0) / E0);
		worst_gap = std::min(worst_gap, (E - scale * f) / (scale * f));
	}
	CAPTURE(worst_gap);
	CHECK(worst_gap >= -1e-9);
}

TEST_CASE("Smooth and isometric bounds solve at any order", "[jensen][solve][bounds_any_order]")
{
	const int dim = GENERATE(2, 3);
	const int order = GENERATE(1, 2, 3, 4);
	const std::string basis = GENERATE("Bernstein", "Lagrange");
	const BoundVariant v = GENERATE(BoundVariant{"JensenAMIPS", ""}, BoundVariant{"JensenIsometric", "log"}, BoundVariant{"JensenIsometric", "inverse"});
	const std::string check = supported_check(dim, order);
	CAPTURE(dim, order, basis, v.material, v.barrier, check);

	State state;
	state.init(bound_args(dim, order, basis, check, v), true);
	state.load_mesh();
	Eigen::MatrixXd sol;
	REQUIRE_NOTHROW(state.solve(sol));

	const auto form = prepared_form(state);
	auto data = test::VarFormTestAccess::elastic_form_data(*form);
	const Eigen::VectorXd u = sol.col(0);
	double worst_bc = 0;
	for (const auto &eb : data.bases)
		for (const auto &b : eb.bases)
			for (const auto &g : b.global())
			{
				const double px = g.node(0);
				if (std::abs(px) > 1e-9 && std::abs(px - 1) > 1e-9)
					continue;
				const bool moved = std::abs(px - 1) <= 1e-9;
				for (int d = 0; d < dim; ++d)
					worst_bc = std::max(worst_bc, std::abs(u(g.index * dim + d) - (moved ? (d == 0 ? -0.2 : (d == 1 ? 0.2 : 0.)) : 0.)));
			}
	CHECK(worst_bc < 1e-8);

	auto bound = make_bound_form(data, dim, v);
	REQUIRE_NOTHROW(bound->init(u));
	CHECK(bound->min_relative_coefficient(u) > 0);
	CHECK(std::isfinite(bound->value(u)));
	if (check != "Discrete")
	{
		const auto [valid, id, tree] = utils::is_valid(dim, data.bases, data.space.geometry_basis_list(), u);
		CHECK(valid);
	}
}
