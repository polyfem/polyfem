////////////////////////////////////////////////////////////////////////////////
#include <polyfem/solver/forms/BernsteinValidityForm.hpp>
#include <polyfem/solver/forms/BernsteinIsometricForm.hpp>
#include <polyfem/assembler/AMIPSEnergy.hpp>
#include <polyfem/assembler/JensenIsometricEnergy.hpp>
#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/quadrature/TetQuadrature.hpp>
#include <polyfem/quadrature/TriQuadrature.hpp>
#include <polyfem/utils/Jacobian.hpp>
#include <polyfem/Units.hpp>

#include <polysolve/nonlinear/PostStepData.hpp>

#include <finitediff.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <Eigen/Eigenvalues>

#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>
////////////////////////////////////////////////////////////////////////////////

using namespace polyfem;
using solver::BernsteinIsometricForm;
using solver::BernsteinValidityForm;
using Params = BernsteinValidityForm::Params;
using Bound = BernsteinValidityForm::Bound;
using SmoothHessian = BernsteinValidityForm::SmoothHessian;

namespace
{
	constexpr double inf = std::numeric_limits<double>::infinity();

	/// One cubic Bernstein simplex with control points @p cp (polyfem node order);
	/// local basis i is global node i with weight 1.
	basis::ElementBases bernstein_p3(const Eigen::MatrixXd &cp)
	{
		const int dim = cp.cols();
		const int n = dim == 3 ? 20 : 10;
		basis::ElementBases result;
		result.bases.resize(n);
		for (int i = 0; i < n; ++i)
		{
			result.bases[i].init(3, i, i, cp.row(i));
			result.bases[i].set_basis([i, dim](const Eigen::MatrixXd &uv, Eigen::MatrixXd &v) {
				if (dim == 3)
					autogen::p_basis_value_3d(true, 3, i, uv, v);
				else
					autogen::p_basis_value_2d(true, 3, i, uv, v);
			});
			result.bases[i].set_grad([i, dim](const Eigen::MatrixXd &uv, Eigen::MatrixXd &v) {
				if (dim == 3)
					autogen::p_grad_basis_value_3d(true, 3, i, uv, v);
				else
					autogen::p_grad_basis_value_2d(true, 3, i, uv, v);
			});
		}
		return result;
	}

	Eigen::MatrixXd p3_nodes(const int dim)
	{
		Eigen::MatrixXd x;
		if (dim == 3)
			autogen::p_nodes_3d(3, x);
		else
			autogen::p_nodes_2d(3, x);
		return x;
	}

	/// Index of the P3 node at v + (w - v) / 3, v and w vertex indices.
	int near_node(const int dim, const int v, const int w)
	{
		const Eigen::MatrixXd x = p3_nodes(dim);
		const Eigen::MatrixXd ref = x.topRows(dim + 1);
		const Eigen::RowVectorXd q = ref.row(v) + (ref.row(w) - ref.row(v)) / 3.;
		for (int i = 0; i < x.rows(); ++i)
			if ((x.row(i) - q).cwiseAbs().maxCoeff() < 1e-12)
				return i;
		return -1;
	}

	const io::ResourceIO &test_resources()
	{
		static const io::FileSystemIO resources(".");
		return resources;
	}

	/// vec of an n x dim matrix in node-major order (index i * dim + d).
	Eigen::VectorXd node_major(const Eigen::MatrixXd &M)
	{
		const Eigen::MatrixXd T = M.transpose();
		return Eigen::Map<const Eigen::VectorXd>(T.data(), T.size());
	}

	Eigen::MatrixXd from_node_major(const Eigen::VectorXd &x, const int dim)
	{
		return Eigen::Map<const Eigen::MatrixXd>(x.data(), dim, x.size() / dim).transpose();
	}

	/// Rest control points of the test elements.
	enum class Rest
	{
		Straight,  ///< an affine image of the reference simplex
		Curved,    ///< curved cubic element
		Collapsed1, ///< one control point collapsed onto corner 0
		Collapsed2  ///< two control points collapsed onto corner 0 (3D only)
	};

	Eigen::MatrixXd rest_nodes(const int dim, const Rest kind, std::vector<utils::DegenerateCorner> &corners)
	{
		Eigen::MatrixXd x = p3_nodes(dim);
		Eigen::MatrixXd M(dim, dim);
		if (dim == 3)
			M << 1.0, 0.3, 0.1,
				0.2, 0.8, 0.0,
				0.0, 0.1, 1.2;
		else
			M << 1.0, 0.3,
				0.2, 0.8;
		corners.clear();
		if (kind == Rest::Curved)
		{
			const Eigen::MatrixXd u = x;
			x.col(0).array() += 0.25 * u.col(0).array() * u.col(1).array();
			x.col(1).array() += 0.15 * u.col(0).array().square();
		}
		else if (kind == Rest::Collapsed1 || kind == Rest::Collapsed2)
		{
			corners.resize(1);
			corners[0].vertex = 0;
			const int k = kind == Rest::Collapsed1 ? 1 : 2;
			for (int w = 1; w <= k; ++w)
			{
				const int node = near_node(dim, 0, w);
				x.row(node) = x.row(0);
				corners[0].near_nodes.push_back(node);
			}
		}
		return x * M.transpose();
	}

	/// The isometric energy's barrier ("" for AMIPS) and Hessian.
	struct Isometric
	{
		std::string barrier;
		BernsteinIsometricForm::Hessian hessian = BernsteinIsometricForm::Hessian::Projected;
	};

	/// One P3 Bernstein simplex, its material (JensenAMIPS, or JensenIsometric) and the form on it.
	struct OneElement
	{
		int dim, n;
		std::vector<basis::ElementBases> bases, geom;
		assembler::JensenAMIPSEnergy amips_material;
		assembler::JensenIsometricEnergy isometric_material;
		Isometric isometric;
		utils::DegenerateMesh degenerate;
		std::vector<utils::DegenerateCorner> corners;
		std::unique_ptr<BernsteinValidityForm> form;

		OneElement(const int dim_, const Rest kind, const Params &params, const Isometric &iso = {})
			: dim(dim_), isometric(iso)
		{
			const Eigen::MatrixXd rest = rest_nodes(dim, kind, corners);
			n = rest.rows();
			bases = {bernstein_p3(rest)};
			geom = bases;
			if (!corners.empty())
			{
				degenerate.dim = dim;
				degenerate.n_per = n;
				degenerate.corners = corners;
			}
			amips_material.set_size(dim);
			amips_material.add_multimaterial(0, json{{"type", "JensenAMIPS"}, {"weight", 1}, {"normalized", false}}, Units(), test_resources());
			if (!isometric.barrier.empty())
			{
				isometric_material.set_size(dim);
				isometric_material.add_multimaterial(0, json{{"type", "JensenIsometric"}, {"weight", 1}, {"normalized", false}, {"barrier", isometric.barrier}}, Units(), test_resources());
			}
			form = make_form(params);
			form->init(Eigen::VectorXd::Zero(n * dim));
		}

		/// A form on the element, not initialized.
		std::unique_ptr<BernsteinValidityForm> make_form(const Params &params) const
		{
			auto &b = const_cast<std::vector<basis::ElementBases> &>(bases);
			std::unique_ptr<BernsteinValidityForm> f;
			if (isometric.barrier.empty())
				f = std::make_unique<BernsteinValidityForm>(n, b, geom, amips_material, dim == 3, params);
			else
				f = std::make_unique<BernsteinIsometricForm>(n, b, geom, isometric_material, dim == 3, params, isometric.hessian);
			if (!corners.empty())
				f->set_degenerate(&degenerate);
			return f;
		}

		double energy(const Eigen::MatrixXd &U, Eigen::VectorXd *g = nullptr, Eigen::MatrixXd *H = nullptr) const
		{
			return form->element_energy(0, U, g, H);
		}

		/// A random direction that keeps collapsed control points on their corner.
		Eigen::MatrixXd direction(std::mt19937 &rng) const
		{
			std::normal_distribution<double> normal(0., 1.);
			Eigen::MatrixXd D(n, dim);
			for (int i = 0; i < n; ++i)
				for (int d = 0; d < dim; ++d)
					D(i, d) = normal(rng);
			for (const auto &c : corners)
				for (const int near_v : c.near_nodes)
					D.row(near_v) = D.row(c.vertex);
			return D / D.norm() * std::sqrt(double(n));
		}

		/// A valid displacement along a random direction, at fraction @p f of the step where
		/// the smallest coefficient falls to @p margin of its rest value (form with tau = margin).
		Eigen::MatrixXd displacement(std::mt19937 &rng, const double margin, const double f = 1) const
		{
			Params p = form->params();
			p.tau = margin;
			const auto probe = make_form(p);
			probe->init(Eigen::VectorXd::Zero(n * dim));
			const Eigen::MatrixXd D = 3 * direction(rng); // large enough to invert the element
			const double t = probe->max_step_size(Eigen::VectorXd::Zero(n * dim), node_major(D));
			return f * t * D;
		}

		/// AMIPS (int |F|^2 det(F)^(-2/dim) dV) by fine quadrature.
		double amips(const Eigen::MatrixXd &U) const
		{
			const int d = dim;
			return fine_integral(U, [d](const Eigen::MatrixXd &F) { return F.squaredNorm() / std::pow(F.determinant(), 2. / d); });
		}

		/// The isometric energy (int |F|^2 + h(det F) dV) by fine quadrature.
		double isometric_energy(const Eigen::MatrixXd &U) const
		{
			const bool inverse = isometric.barrier == "inverse";
			return fine_integral(U, [inverse](const Eigen::MatrixXd &F) {
				const double J = F.determinant();
				return F.squaredNorm() + (inverse ? 2 / J : -2 * std::log(J));
			});
		}

		/// int |F|^2 dV by fine quadrature.
		double dirichlet(const Eigen::MatrixXd &U) const
		{
			return fine_integral(U, [](const Eigen::MatrixXd &F) { return F.squaredNorm(); }, false);
		}

		/// int density(F) dV by fine quadrature: two uniform splits, order 15; infinite if
		/// det F <= 0 at a point (with @p barrier).
		template <typename Density>
		double fine_integral(const Eigen::MatrixXd &U, const Density &density, const bool barrier = true) const
		{
			quadrature::Quadrature q;
			if (dim == 3)
				quadrature::TetQuadrature().get_quadrature(15, q);
			else
				quadrature::TriQuadrature().get_quadrature(15, q);
			std::vector<Eigen::MatrixXd> simplices{p3_nodes(dim).topRows(dim + 1)};
			for (int level = 0; level < 2; ++level)
			{
				std::vector<Eigen::MatrixXd> next;
				for (const auto &V : simplices)
					for (int c = 0; c < (1 << dim); ++c)
					{
						const Eigen::MatrixXd child = utils::refined_nodes(dim, c); // parent reference coordinates
						Eigen::MatrixXd bary(dim + 1, dim + 1);
						bary.col(0) = 1. - child.rowwise().sum().array();
						bary.rightCols(dim) = child;
						next.push_back(bary * V);
					}
				simplices = std::move(next);
			}
			double E = 0;
			Eigen::MatrixXd g;
			for (const auto &V : simplices)
			{
				const Eigen::MatrixXd E0 = (V.bottomRows(dim).rowwise() - V.row(0)).transpose(); // d xi / d eta
				const double vol = std::abs(E0.determinant());
				for (int k = 0; k < q.points.rows(); ++k)
				{
					const Eigen::RowVectorXd P = V.row(0) + q.points.row(k) * E0.transpose();
					Eigen::MatrixXd W = Eigen::MatrixXd::Zero(dim, dim), J;
					for (int j = 0; j < n; ++j)
					{
						geom[0].bases[j].eval_grad(P, g);
						W += geom[0].bases[j].global()[0].node.transpose() * g.row(0);
					}
					J = W;
					for (int j = 0; j < n; ++j)
					{
						bases[0].bases[j].eval_grad(P, g);
						J += U.row(j).transpose() * g.row(0);
					}
					const Eigen::MatrixXd F = J * W.inverse();
					if (barrier && !(F.determinant() > 0))
						return inf;
					E += q.weights(k) * vol * W.determinant() * density(F);
				}
			}
			return E;
		}
	};

	Params test_params(const Bound bound)
	{
		Params p;
		p.bound = bound;
		p.mean_element_weight = false; // the element's own volume: the energy bounds AMIPS
		p.final_check = false;
		p.refine = false;
		return p;
	}

	/// Directional finite differences of the element energy and gradient at U along dU,
	/// the best of several steps; errors relative to |g| |dU| and |H| |dU|.
	std::pair<double, double> fd_errors(const OneElement &el, const Eigen::MatrixXd &U, const Eigen::MatrixXd &dU)
	{
		Eigen::VectorXd g, gp, gm;
		Eigen::MatrixXd H;
		const double E = el.energy(U, &g, &H);
		REQUIRE(std::isfinite(E));
		const Eigen::VectorXd d = node_major(dU);
		double err_g = inf, err_h = inf;
		for (const double h : {1e-3, 1e-4, 1e-5, 1e-6, 1e-7})
		{
			const double Ep = el.energy(U + h * dU, &gp, nullptr);
			const double Em = el.energy(U - h * dU, &gm, nullptr);
			if (!std::isfinite(Ep) || !std::isfinite(Em))
				continue;
			err_g = std::min(err_g, std::abs((Ep - Em) / (2 * h) - g.dot(d)) / (g.norm() * d.norm()));
			err_h = std::min(err_h, ((gp - gm) / (2 * h) - H * d).norm() / (H.norm() * d.norm()));
		}
		return {err_g, err_h};
	}

	std::string rest_name(const Rest r)
	{
		switch (r)
		{
		case Rest::Straight:
			return "straight";
		case Rest::Curved:
			return "curved";
		case Rest::Collapsed1:
			return "one collapsed control point";
		default:
			return "two collapsed control points";
		}
	}

	std::vector<Rest> rests(const int dim)
	{
		if (dim == 3)
			return {Rest::Straight, Rest::Curved, Rest::Collapsed1, Rest::Collapsed2};
		return {Rest::Straight, Rest::Curved, Rest::Collapsed1};
	}
} // namespace

TEST_CASE("Bernstein validity form element derivatives", "[form][form_derivatives][bernstein_validity]")
{
	const int dim = GENERATE(2, 3);
	const auto bound = GENERATE(Bound::Jensen, Bound::Smooth);
	std::mt19937 rng(42);
	for (const Rest rest : rests(dim))
	{
		Params p = test_params(bound);
		p.project_hessian = false; // exact Hessian
		const OneElement el(dim, rest, p);
		// moderate (coefficients >= 0.5 of rest) and near-degenerate (>= 1e-3) configurations
		for (const double margin : {0.5, 1e-2, 1e-3})
			for (int r = 0; r < 3; ++r)
			{
				CAPTURE(dim, rest_name(rest), int(bound), margin, r);
				const Eigen::MatrixXd U = el.displacement(rng, margin);
				const Eigen::MatrixXd dU = el.direction(rng);
				const auto [err_g, err_h] = fd_errors(el, U, dU);
				CHECK(err_g < 1e-6);
				CHECK(err_h < 1e-5);
			}
	}
}

TEST_CASE("Bernstein validity form derivatives", "[form][form_derivatives][bernstein_validity]")
{
	// Through the form's interface (value, gradient and assembled Hessian), all dofs free.
	const int dim = GENERATE(2, 3);
	const auto bound = GENERATE(Bound::Jensen, Bound::Smooth);
	Params p = test_params(bound);
	p.project_hessian = false;
	OneElement el(dim, Rest::Curved, p);
	std::mt19937 rng(7);
	for (int r = 0; r < 3; ++r)
	{
		const Eigen::VectorXd x = node_major(el.displacement(rng, 0.2));
		auto &form = *el.form;
		Eigen::VectorXd grad, fgrad;
		form.first_derivative(x, grad);
		fd::finite_gradient(x, [&form](const Eigen::VectorXd &y) { return form.value(y); }, fgrad, fd::AccuracyOrder::FOURTH, 1e-5);
		CHECK(fd::compare_gradient(grad, fgrad, 1e-5));

		StiffnessMatrix hess;
		form.second_derivative(x, hess);
		Eigen::MatrixXd fhess;
		fd::finite_jacobian(
			x, [&form](const Eigen::VectorXd &y) { Eigen::VectorXd g; form.first_derivative(y, g); return g; }, fhess,
			fd::AccuracyOrder::FOURTH, 1e-5);
		CHECK(fd::compare_hessian(Eigen::MatrixXd(hess), fhess, 1e-4));

		// the assembled Hessian is the element's
		Eigen::VectorXd g;
		Eigen::MatrixXd H;
		el.energy(from_node_major(x, dim), &g, &H);
		CHECK((Eigen::MatrixXd(hess) - H).norm() <= 1e-12 * H.norm());
		CHECK((grad - g).norm() <= 1e-12 * g.norm());
	}
}

TEST_CASE("Inverted elements are rejected at any depth", "[bernstein_validity]")
{
	const int dim = GENERATE(2, 3);
	const Params p; // the default depth: visiting every leaf of an inverted element would not end
	const OneElement el(dim, Rest::Curved, p);
	Eigen::MatrixXd U = Eigen::MatrixXd::Zero(el.n, dim);
	for (int i = 0; i < el.n; ++i)
		U(i, 0) = -2 * el.geom[0].bases[i].global()[0].node(0); // x -> -x
	const auto form = el.make_form(p);
	CHECK_THROWS(form->init(node_major(U)));
	CHECK_NOTHROW(el.make_form(p)->init(Eigen::VectorXd::Zero(el.n * dim)));
}

TEST_CASE("Smooth AMIPS bound Hessians", "[bernstein_validity]")
{
	const int dim = GENERATE(2, 3);
	std::mt19937 rng(3);
	for (const Rest rest : rests(dim))
	{
		Params pe = test_params(Bound::Smooth), ps = pe, pp = pe;
		pe.project_hessian = false;
		ps.smooth_hessian = SmoothHessian::Semidefinite;
		pp.smooth_hessian = SmoothHessian::Projected;
		const OneElement exact(dim, rest, pe), semidefinite(dim, rest, ps), projected(dim, rest, pp);
		for (const double margin : {0.5, 1e-2, 1e-4})
			for (int r = 0; r < 3; ++r)
			{
				CAPTURE(dim, rest_name(rest), margin, r);
				const Eigen::MatrixXd U = exact.displacement(rng, margin);
				Eigen::VectorXd ge, gs, gp;
				Eigen::MatrixXd He, Hs, Hp;
				const double Ee = exact.energy(U, &ge, &He);
				const double Es = semidefinite.energy(U, &gs, &Hs);
				const double Ep = projected.energy(U, &gp, &Hp);
				// same energy and gradient whatever the Hessian
				CHECK(Ee == Es);
				CHECK(Ee == Ep);
				CHECK((ge - gs).norm() <= 1e-14 * ge.norm());
				CHECK((ge - gp).norm() <= 1e-14 * ge.norm());

				// the semidefinite Hessian is PSD without a projection
				const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(0.5 * (Hs + Hs.transpose())).eigenvalues();
				CHECK(ev.minCoeff() >= -1e-10 * ev.cwiseAbs().maxCoeff());
				const Eigen::VectorXd evp = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Hp).eigenvalues();
				CHECK(evp.minCoeff() >= -1e-10 * evp.cwiseAbs().maxCoeff());
				// and it is a descent metric close to the exact Hessian along the gradient
				CHECK(ge.dot(Hs * ge) > 0);
			}
	}
}

TEST_CASE("AMIPS bounds hold on valid and nearly degenerate elements", "[bernstein_validity]")
{
	const int dim = GENERATE(2, 3);
	std::mt19937 rng(11);
	for (const Rest rest : rests(dim))
	{
		const OneElement jensen(dim, rest, test_params(Bound::Jensen));
		const OneElement smooth(dim, rest, test_params(Bound::Smooth));
		// at rest
		{
			const Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(jensen.n, dim);
			const double E = jensen.amips(Z);
			CHECK(jensen.energy(Z) >= E * (1 - 1e-9));
			CHECK(smooth.energy(Z) >= E * (1 - 1e-9));
		}
		for (const double margin : {0.5, 1e-1, 1e-2, 1e-3, 1e-4})
			for (int r = 0; r < 4; ++r)
			{
				CAPTURE(dim, rest_name(rest), margin, r);
				const Eigen::MatrixXd U = smooth.displacement(rng, margin);
				const double E = smooth.amips(U);
				REQUIRE(std::isfinite(E));
				CHECK(smooth.energy(U) >= E * (1 - 1e-9));
				CHECK(jensen.energy(U) >= E * (1 - 1e-9));
			}
	}
}

TEST_CASE("Smooth AMIPS bound properties", "[bernstein_validity]")
{
	const int dim = GENERATE(2, 3);
	std::mt19937 rng(5);
	std::normal_distribution<double> normal(0., 1.);
	const Params p = test_params(Bound::Smooth);

	SECTION("exact for affine maps of straight elements")
	{
		const OneElement el(dim, Rest::Straight, p);
		const OneElement jensen(dim, Rest::Straight, test_params(Bound::Jensen));
		Eigen::MatrixXd X(el.n, dim);
		for (int i = 0; i < el.n; ++i)
			X.row(i) = el.geom[0].bases[i].global()[0].node.leftCols(dim);
		const double volume = el.amips(Eigen::MatrixXd::Zero(el.n, dim)) / dim; // AMIPS at rest = dim |T|
		for (int r = 0; r < 5; ++r)
		{
			Eigen::MatrixXd M(dim, dim);
			do
			{
				for (int i = 0; i < dim; ++i)
					for (int j = 0; j < dim; ++j)
						M(i, j) = (i == j) + 0.4 * normal(rng);
			} while (M.determinant() < 0.2);
			Eigen::RowVectorXd t(dim);
			for (int d = 0; d < dim; ++d)
				t(d) = normal(rng);
			const Eigen::MatrixXd U = (X * M.transpose()).rowwise() + t - X;
			const double E = volume * M.squaredNorm() / std::pow(M.determinant(), 2. / dim);
			CHECK(std::abs(el.energy(U) - E) <= 1e-10 * E);
			CHECK(std::abs(jensen.energy(U) - E) <= 1e-10 * E);
		}
	}

	SECTION("invariant under rigid motions and uniform scaling")
	{
		for (const Rest rest : rests(dim))
		{
			const OneElement el(dim, rest, p);
			Eigen::MatrixXd X(el.n, dim);
			for (int i = 0; i < el.n; ++i)
				X.row(i) = el.geom[0].bases[i].global()[0].node.leftCols(dim);
			for (int r = 0; r < 3; ++r)
			{
				CAPTURE(dim, rest_name(rest), r);
				const Eigen::MatrixXd U = el.displacement(rng, 1e-2);
				Eigen::MatrixXd A(dim, dim);
				for (int i = 0; i < dim; ++i)
					for (int j = 0; j < dim; ++j)
						A(i, j) = normal(rng);
				Eigen::HouseholderQR<Eigen::MatrixXd> qr(A);
				Eigen::MatrixXd R = qr.householderQ();
				if (R.determinant() < 0)
					R.col(0) *= -1;
				const double s = 0.5 + std::abs(normal(rng));
				Eigen::RowVectorXd t(dim);
				for (int d = 0; d < dim; ++d)
					t(d) = normal(rng);
				const Eigen::MatrixXd Y = X + U;
				const Eigen::MatrixXd U2 = (s * Y * R.transpose()).rowwise() + t - X;
				const double E = el.energy(U), E2 = el.energy(U2);
				CHECK(std::abs(E - E2) <= 1e-9 * E);
			}
		}
	}

	SECTION("subdivision never increases the bound")
	{
		for (const Rest rest : rests(dim))
		{
			Params pr = p;
			pr.refine = true;
			pr.rel_tol = 0; // split every leaf
			pr.max_depth = 2;
			for (int r = 0; r < 3; ++r)
			{
				CAPTURE(dim, rest_name(rest), r);
				OneElement el(dim, rest, pr);
				const Eigen::MatrixXd U = el.displacement(rng, 1e-2);
				const Eigen::VectorXd x = node_major(U), g = Eigen::VectorXd::Zero(x.size());
				const json info = json::object();
				const double amips = el.amips(U);
				double previous = el.energy(U);
				for (int level = 1; level <= 2; ++level)
				{
					const int before = el.form->n_leaves();
					el.form->post_step(polysolve::nonlinear::PostStepData(level, info, x, g));
					CHECK(el.form->n_leaves() > before);
					const double E = el.energy(U);
					CHECK(E <= previous * (1 + 1e-12));
					CHECK(E >= amips * (1 - 1e-9));
					previous = E;
				}
			}
		}
	}

	SECTION("barrier: the bound blows up as a coefficient tends to zero")
	{
		for (const Rest rest : rests(dim))
		{
			const OneElement el(dim, rest, p);
			const Eigen::MatrixXd D = el.displacement(rng, 1e-8); // smallest coefficient ~1e-8 of its rest value
			CAPTURE(dim, rest_name(rest));
			const double E_half = el.energy(0.5 * D);
			const double E_near = el.energy(0.9999 * D);
			const double E_nearer = el.energy(0.999999 * D);
			REQUIRE(std::isfinite(E_half));
			REQUIRE(std::isfinite(E_near));
			REQUIRE(std::isfinite(E_nearer));
			// the smallest coefficient goes from ~1/2 to ~1e-4 and ~1e-6 of its rest value
			CHECK(E_near > E_half);
			CHECK(E_nearer > E_near);
			CHECK(E_nearer > 100 * E_half);
		}
	}
}

namespace
{
	Isometric isometric(const std::string &barrier, const BernsteinIsometricForm::Hessian hessian = BernsteinIsometricForm::Hessian::Projected)
	{
		return Isometric{barrier, hessian};
	}

	/// Rest positions of the control points.
	Eigen::MatrixXd rest_positions(const OneElement &el)
	{
		Eigen::MatrixXd X(el.n, el.dim);
		for (int i = 0; i < el.n; ++i)
			X.row(i) = el.geom[0].bases[i].global()[0].node.leftCols(el.dim);
		return X;
	}
} // namespace

TEST_CASE("JensenIsometric material", "[bernstein_validity]")
{
	const int dim = GENERATE(2, 3);
	const std::string barrier = GENERATE("log", "inverse");
	const bool normalized = GENERATE(false, true);
	assembler::JensenIsometricEnergy material;
	material.set_size(dim);
	material.add_multimaterial(0, json{{"type", "JensenIsometric"}, {"weight", 2.5}, {"normalized", normalized}, {"barrier", barrier}}, Units(), test_resources());
	CHECK(material.name() == "JensenIsometric");
	CHECK(material.parameters().at("barrier")(RowVectorNd::Zero(dim), RowVectorNd::Zero(dim), 0, 0) == (barrier == "inverse" ? 1 : 0));
	std::mt19937 rng(9);
	std::normal_distribution<double> normal(0., 1.);
	const double n = normalized ? dim + (barrier == "inverse" ? 2 : 0) : 1;
	for (int r = 0; r < 5; ++r)
	{
		assembler::DefGradMatrix<double> F(dim, dim);
		do
		{
			for (int i = 0; i < dim; ++i)
				for (int j = 0; j < dim; ++j)
					F(i, j) = (i == j) + 0.3 * normal(rng);
		} while (F.determinant() < 0.2);
		const double J = F.determinant();
		const double expected = 2.5 / n * (F.squaredNorm() + (barrier == "inverse" ? 2 / J : -2 * std::log(J)));
		CHECK(std::abs(material.elastic_energy<double>(RowVectorNd::Zero(dim), 0, 0, F) - expected) <= 1e-12 * std::abs(expected));
	}
	// minimum at the rotations: 1 if normalized
	const assembler::DefGradMatrix<double> I = assembler::DefGradMatrix<double>::Identity(dim, dim);
	CHECK(std::abs(material.elastic_energy<double>(RowVectorNd::Zero(dim), 0, 0, I) - 2.5 * (dim + (barrier == "inverse" ? 2 : 0)) / n) < 1e-12);
	// inverted: not a number
	assembler::DefGradMatrix<double> Finv = I;
	Finv(0, 0) = -1;
	CHECK(std::isnan(material.elastic_energy<double>(RowVectorNd::Zero(dim), 0, 0, Finv)));
	CHECK_THROWS(material.add_multimaterial(1, json{{"type", "JensenIsometric"}, {"barrier", "cubic"}}, Units(), test_resources()));
}

TEST_CASE("Isometric bound element derivatives", "[form][form_derivatives][bernstein_validity]")
{
	const int dim = GENERATE(2, 3);
	const std::string barrier = GENERATE("log", "inverse");
	std::mt19937 rng(43);
	for (const Rest rest : rests(dim))
	{
		Params p = test_params(Bound::Jensen);
		p.project_hessian = false; // exact Hessian
		const OneElement el(dim, rest, p, isometric(barrier));
		for (const double margin : {0.5, 1e-2, 1e-3})
			for (int r = 0; r < 3; ++r)
			{
				CAPTURE(dim, rest_name(rest), barrier, margin, r);
				const Eigen::MatrixXd U = el.displacement(rng, margin);
				const Eigen::MatrixXd dU = el.direction(rng);
				const auto [err_g, err_h] = fd_errors(el, U, dU);
				CHECK(err_g < 1e-6);
				CHECK(err_h < 1e-5);
			}
	}
}

TEST_CASE("Isometric bound form derivatives", "[form][form_derivatives][bernstein_validity]")
{
	// Through the form's interface (value, gradient and assembled Hessian), all dofs free.
	const int dim = GENERATE(2, 3);
	const std::string barrier = GENERATE("log", "inverse");
	Params p = test_params(Bound::Jensen);
	p.project_hessian = false;
	OneElement el(dim, Rest::Curved, p, isometric(barrier));
	CHECK(el.form->name() == "jensen_isometric");
	std::mt19937 rng(8);
	for (int r = 0; r < 3; ++r)
	{
		const Eigen::VectorXd x = node_major(el.displacement(rng, 0.2));
		auto &form = *el.form;
		Eigen::VectorXd grad, fgrad;
		form.first_derivative(x, grad);
		fd::finite_gradient(x, [&form](const Eigen::VectorXd &y) { return form.value(y); }, fgrad, fd::AccuracyOrder::FOURTH, 1e-5);
		CHECK(fd::compare_gradient(grad, fgrad, 1e-5));

		StiffnessMatrix hess;
		form.second_derivative(x, hess);
		Eigen::MatrixXd fhess;
		fd::finite_jacobian(
			x, [&form](const Eigen::VectorXd &y) { Eigen::VectorXd g; form.first_derivative(y, g); return g; }, fhess,
			fd::AccuracyOrder::FOURTH, 1e-5);
		CHECK(fd::compare_hessian(Eigen::MatrixXd(hess), fhess, 1e-4));

		// the assembled Hessian and the gradient are the element's
		Eigen::VectorXd g;
		Eigen::MatrixXd H;
		el.energy(from_node_major(x, dim), &g, &H);
		CHECK((Eigen::MatrixXd(hess) - H).norm() <= 1e-12 * H.norm());
		CHECK((grad - g).norm() <= 1e-12 * g.norm());
	}
}

TEST_CASE("Isometric bound Hessians", "[bernstein_validity]")
{
	using Hessian = BernsteinIsometricForm::Hessian;
	const int dim = GENERATE(2, 3);
	const std::string barrier = GENERATE("log", "inverse");
	std::mt19937 rng(4);
	for (const Rest rest : rests(dim))
	{
		Params pe = test_params(Bound::Jensen), pp = pe;
		pe.project_hessian = false;
		const OneElement exact(dim, rest, pe, isometric(barrier));
		const OneElement semidefinite(dim, rest, pp, isometric(barrier, Hessian::Semidefinite));
		const OneElement projected(dim, rest, pp, isometric(barrier, Hessian::Projected));
		for (const double margin : {0.5, 1e-2, 1e-4})
			for (int r = 0; r < 3; ++r)
			{
				CAPTURE(dim, rest_name(rest), barrier, margin, r);
				const Eigen::MatrixXd U = exact.displacement(rng, margin);
				Eigen::VectorXd ge, gs, gp;
				Eigen::MatrixXd He, Hs, Hp;
				const double Ee = exact.energy(U, &ge, &He);
				const double Es = semidefinite.energy(U, &gs, &Hs);
				const double Ep = projected.energy(U, &gp, &Hp);
				// same energy and gradient whatever the Hessian
				CHECK(Ee == Es);
				CHECK(Ee == Ep);
				CHECK((ge - gs).norm() <= 1e-14 * ge.norm());
				CHECK((ge - gp).norm() <= 1e-14 * ge.norm());

				// the semidefinite Hessian is PSD without a projection, the projected one after it
				const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(0.5 * (Hs + Hs.transpose())).eigenvalues();
				CHECK(ev.minCoeff() >= -1e-10 * ev.cwiseAbs().maxCoeff());
				const Eigen::VectorXd evp = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Hp).eigenvalues();
				CHECK(evp.minCoeff() >= -1e-10 * evp.cwiseAbs().maxCoeff());

				// the semidefinite Hessian is at least the Hessian of int |F|^2 (a quadratic:
				// d^T H d = D(U + d) + D(U - d) - 2 D(U))
				for (int k = 0; k < 3; ++k)
				{
					const Eigen::MatrixXd d = exact.direction(rng);
					const double dHd = node_major(d).dot(Hs * node_major(d));
					const double dDd = exact.dirichlet(U + d) + exact.dirichlet(U - d) - 2 * exact.dirichlet(U);
					CHECK(dHd >= dDd * (1 - 1e-6));
				}
			}
	}
}

TEST_CASE("Isometric bound holds on valid and nearly degenerate elements", "[bernstein_validity]")
{
	const int dim = GENERATE(2, 3);
	const std::string barrier = GENERATE("log", "inverse");
	std::mt19937 rng(12);
	for (const Rest rest : rests(dim))
	{
		const OneElement el(dim, rest, test_params(Bound::Jensen), isometric(barrier));
		{
			const Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(el.n, dim);
			const double E = el.isometric_energy(Z);
			CAPTURE(dim, rest_name(rest), barrier);
			CHECK(el.energy(Z) >= E - 1e-9 * std::abs(E));
		}
		for (const double margin : {0.5, 1e-1, 1e-2, 1e-3, 1e-4})
			for (int r = 0; r < 4; ++r)
			{
				CAPTURE(dim, rest_name(rest), barrier, margin, r);
				const Eigen::MatrixXd U = el.displacement(rng, margin);
				const double E = el.isometric_energy(U);
				REQUIRE(std::isfinite(E));
				CHECK(el.energy(U) >= E - 1e-9 * std::abs(E));
			}
	}
}

TEST_CASE("Isometric bound properties", "[bernstein_validity]")
{
	const int dim = GENERATE(2, 3);
	const std::string barrier = GENERATE("log", "inverse");
	const bool inverse = barrier == "inverse";
	std::mt19937 rng(6);
	std::normal_distribution<double> normal(0., 1.);
	const Params p = test_params(Bound::Jensen);

	SECTION("exact for affine maps of straight elements")
	{
		const OneElement el(dim, Rest::Straight, p, isometric(barrier));
		const Eigen::MatrixXd X = rest_positions(el);
		const double volume = el.dirichlet(Eigen::MatrixXd::Zero(el.n, dim)) / dim; // int |I|^2 = dim |T|
		// at rest: (dim + h(1)) |T|
		CHECK(std::abs(el.energy(Eigen::MatrixXd::Zero(el.n, dim)) - (dim + (inverse ? 2 : 0)) * volume) <= 1e-10 * volume);
		for (int r = 0; r < 5; ++r)
		{
			Eigen::MatrixXd M(dim, dim);
			do
			{
				for (int i = 0; i < dim; ++i)
					for (int j = 0; j < dim; ++j)
						M(i, j) = (i == j) + 0.4 * normal(rng);
			} while (M.determinant() < 0.2);
			Eigen::RowVectorXd t(dim);
			for (int d = 0; d < dim; ++d)
				t(d) = normal(rng);
			const Eigen::MatrixXd U = (X * M.transpose()).rowwise() + t - X;
			const double J = M.determinant();
			const double E = volume * (M.squaredNorm() + (inverse ? 2 / J : -2 * std::log(J)));
			CHECK(std::abs(el.energy(U) - E) <= 1e-10 * E);
		}
	}

	SECTION("invariant under rigid motions, not under scaling")
	{
		for (const Rest rest : rests(dim))
		{
			const OneElement el(dim, rest, p, isometric(barrier));
			const Eigen::MatrixXd X = rest_positions(el);
			for (int r = 0; r < 3; ++r)
			{
				CAPTURE(dim, rest_name(rest), barrier, r);
				const Eigen::MatrixXd U = el.displacement(rng, 1e-2);
				Eigen::MatrixXd A(dim, dim);
				for (int i = 0; i < dim; ++i)
					for (int j = 0; j < dim; ++j)
						A(i, j) = normal(rng);
				Eigen::HouseholderQR<Eigen::MatrixXd> qr(A);
				Eigen::MatrixXd R = qr.householderQ();
				if (R.determinant() < 0)
					R.col(0) *= -1;
				Eigen::RowVectorXd t(dim);
				for (int d = 0; d < dim; ++d)
					t(d) = normal(rng);
				const Eigen::MatrixXd Y = X + U;
				const Eigen::MatrixXd U2 = (Y * R.transpose()).rowwise() + t - X;
				const double E = el.energy(U), E2 = el.energy(U2);
				CHECK(std::abs(E - E2) <= 1e-9 * std::abs(E));
			}
			// the rest pose is the minimum: scaling it up or down costs energy
			const Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(el.n, dim);
			const double E0 = el.energy(Z);
			for (const double s : {0.8, 1.25})
				CHECK(el.energy((s - 1) * X) > E0 * (1 + 1e-3));
		}
	}

	SECTION("subdivision never increases the bound")
	{
		for (const Rest rest : rests(dim))
		{
			Params pr = p;
			pr.refine = true;
			pr.rel_tol = 0; // split every leaf
			pr.max_depth = 2;
			pr.project_hessian = false; // exact Hessian, for the finite differences
			for (int r = 0; r < 3; ++r)
			{
				CAPTURE(dim, rest_name(rest), barrier, r);
				OneElement el(dim, rest, pr, isometric(barrier));
				const Eigen::MatrixXd U = el.displacement(rng, 1e-2);
				const Eigen::VectorXd x = node_major(U), g = Eigen::VectorXd::Zero(x.size());
				const json info = json::object();
				const double fine = el.isometric_energy(U);
				double previous = el.energy(U);
				{
					// the leaf weights cached by init are those computed on the fly by a form without them
					const auto uncached = el.make_form(pr);
					CHECK(uncached->element_energy(0, U, nullptr, nullptr) == previous);
				}
				for (int level = 1; level <= 2; ++level)
				{
					const int before = el.form->n_leaves();
					el.form->post_step(polysolve::nonlinear::PostStepData(level, info, x, g));
					CHECK(el.form->n_leaves() > before);
					const double E = el.energy(U);
					CHECK(E <= previous + 1e-12 * std::abs(previous));
					CHECK(E >= fine - 1e-9 * std::abs(fine));
					// derivatives on the refined leaves (cached weights)
					const auto [err_g, err_h] = fd_errors(el, U, el.direction(rng));
					CHECK(err_g < 1e-6);
					CHECK(err_h < 1e-4);
					previous = E;
				}
			}
		}
	}

	SECTION("barrier: the bound blows up as a coefficient tends to zero")
	{
		for (const Rest rest : rests(dim))
		{
			const OneElement el(dim, rest, p, isometric(barrier));
			const Eigen::MatrixXd D = el.displacement(rng, 1e-8); // smallest coefficient ~1e-8 of its rest value
			CAPTURE(dim, rest_name(rest), barrier);
			Eigen::VectorXd g_half, g_nearer;
			const double E_half = el.energy(0.5 * D, &g_half, nullptr);
			const double E_near = el.energy(0.9999 * D);
			const double E_nearer = el.energy(0.999999 * D, &g_nearer, nullptr);
			REQUIRE(std::isfinite(E_half));
			REQUIRE(std::isfinite(E_near));
			REQUIRE(std::isfinite(E_nearer));
			CHECK(E_near > E_half);
			CHECK(E_nearer > E_near);
			// the smallest coefficient goes from ~1/2 to ~1e-6 of its rest value: h' grows like 1/b (log) or 1/b^2 (inverse)
			CHECK(g_nearer.norm() > 1e3 * g_half.norm());
			if (inverse)
				CHECK(E_nearer > 100 * E_half);
		}
	}
}
