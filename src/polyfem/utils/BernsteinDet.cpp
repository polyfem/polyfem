#include "BernsteinDet.hpp"

#include <polyfem/utils/Logger.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>

namespace polyfem::utils
{
	namespace
	{
		double factorial(const int n)
		{
			double f = 1;
			for (int i = 2; i <= n; ++i)
				f *= i;
			return f;
		}

		void enumerate(const int n_parts, const int total, std::vector<int> &cur, std::vector<std::vector<int>> &out)
		{
			if ((int)cur.size() == n_parts - 1)
			{
				cur.push_back(total);
				out.push_back(cur);
				cur.pop_back();
				return;
			}
			for (int k = total; k >= 0; --k)
			{
				cur.push_back(k);
				enumerate(n_parts, total - k, cur, out);
				cur.pop_back();
			}
		}

		double horner(const double *c, const int degree, const double t)
		{
			double v = c[degree];
			for (int k = degree - 1; k >= 0; --k)
				v = v * t + c[k];
			return v;
		}
	} // namespace

	SimplexBernstein::SimplexBernstein(const int dim, const int degree)
		: dim_(dim), degree_(degree)
	{
		std::vector<std::vector<int>> alphas;
		std::vector<int> cur;
		enumerate(dim + 1, degree, cur, alphas);

		const int n = alphas.size();
		alpha_.resize(n, dim + 1);
		lattice_.resize(n, dim + 1);
		multinomial_.resize(n);
		for (int i = 0; i < n; ++i)
		{
			double denom = 1;
			for (int k = 0; k <= dim; ++k)
			{
				alpha_(i, k) = alphas[i][k];
				lattice_(i, k) = double(alphas[i][k]) / degree;
				denom *= factorial(alphas[i][k]);
				if (alphas[i][k] == degree)
					corners_.push_back(i);
			}
			multinomial_(i) = factorial(degree) / denom;
		}
		// order corners by vertex
		std::sort(corners_.begin(), corners_.end(), [&](int a, int b) {
			int va = 0, vb = 0;
			for (int k = 0; k <= dim; ++k)
			{
				if (alpha_(a, k) == degree)
					va = k;
				if (alpha_(b, k) == degree)
					vb = k;
			}
			return va < vb;
		});

		Eigen::MatrixXd V(n, n);
		for (int m = 0; m < n; ++m)
			V.row(m) = eval(lattice_.row(m).transpose()).transpose();
		Eigen::FullPivLU<Eigen::MatrixXd> lu(V);
		vinv_ = lu.inverse();
		assert((vinv_ * V - Eigen::MatrixXd::Identity(n, n)).norm() < 1e-8);
	}

	Eigen::VectorXd SimplexBernstein::eval(const Eigen::Ref<const Eigen::VectorXd> &lambda) const
	{
		Eigen::VectorXd B(size());
		for (int i = 0; i < size(); ++i)
		{
			double v = multinomial_(i);
			for (int k = 0; k <= dim_; ++k)
				for (int p = 0; p < alpha_(i, k); ++p)
					v *= lambda(k);
			B(i) = v;
		}
		return B;
	}

	Eigen::MatrixXd cofactor(const Eigen::MatrixXd &J)
	{
		if (J.rows() == 2)
		{
			Eigen::MatrixXd C(2, 2);
			C << J(1, 1), -J(1, 0),
				-J(0, 1), J(0, 0);
			return C;
		}
		assert(J.rows() == 3);
		Eigen::MatrixXd C(3, 3);
		const Eigen::Vector3d u = J.col(0), v = J.col(1), w = J.col(2);
		C.col(0) = v.cross(w);
		C.col(1) = w.cross(u);
		C.col(2) = u.cross(v);
		return C;
	}

	std::vector<Eigen::MatrixXd> det_second_derivatives(const Eigen::MatrixXd &J)
	{
		const int dim = J.rows();
		std::vector<Eigen::MatrixXd> M(dim * dim, Eigen::MatrixXd::Zero(dim, dim));
		if (dim == 2)
		{
			// det = J00 J11 - J01 J10; d2/dJ(a,d)dJ(b,e) = eps_ab eps_de
			const auto eps = [](int i, int j) { return i == j ? 0. : (i < j ? 1. : -1.); };
			for (int a = 0; a < 2; ++a)
				for (int b = 0; b < 2; ++b)
					for (int d = 0; d < 2; ++d)
						for (int e = 0; e < 2; ++e)
							M[a * 2 + b](d, e) = eps(a, b) * eps(d, e);
			return M;
		}
		const auto eps = [](int i, int j, int k) {
			return double((i - j) * (j - k) * (k - i)) / 2.;
		};
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b)
			{
				if (a == b)
					continue;
				const int c = 3 - a - b;
				const double sabc = eps(a, b, c);
				for (int d = 0; d < 3; ++d)
					for (int e = 0; e < 3; ++e)
					{
						if (d == e)
							continue;
						const int f = 3 - d - e;
						M[a * 3 + b](d, e) = sabc * eps(d, e, f) * J(c, f);
					}
			}
		return M;
	}

	Eigen::VectorXd det_polynomial(const Eigen::MatrixXd &J, const Eigen::MatrixXd &D)
	{
		const int dim = J.rows();
		Eigen::VectorXd c(dim + 1);
		if (dim == 2)
		{
			c(0) = J.determinant();
			c(1) = J(0, 0) * D(1, 1) + D(0, 0) * J(1, 1) - J(0, 1) * D(1, 0) - D(0, 1) * J(1, 0);
			c(2) = D.determinant();
			return c;
		}
		c(0) = J.determinant();
		c(1) = (cofactor(J).array() * D.array()).sum();
		c(2) = (cofactor(D).array() * J.array()).sum();
		c(3) = D.determinant();
		return c;
	}

	double smallest_root_in_unit_interval(const double *c, const int degree)
	{
		if (!(c[0] > 0))
			return 0;

		// Breakpoints: zeros of p' in (0, 1). Between consecutive breakpoints p
		// is monotone, so the first interval whose right end has p <= 0
		// brackets the smallest root.
		std::vector<double> bp{0.};
		const auto add = [&bp](const double t) {
			if (t > 0 && t < 1 && std::isfinite(t))
				bp.push_back(t);
		};
		if (degree == 2)
		{
			// p' = c1 + 2 c2 t
			if (c[2] != 0)
				add(-c[1] / (2 * c[2]));
		}
		else if (degree == 3)
		{
			// p' = c1 + 2 c2 t + 3 c3 t^2
			const double A = 3 * c[3], B = 2 * c[2], C = c[1];
			if (A == 0)
			{
				if (B != 0)
					add(-C / B);
			}
			else
			{
				const double disc = B * B - 4 * A * C;
				if (disc >= 0)
				{
					const double sq = std::sqrt(disc);
					const double q = -0.5 * (B + std::copysign(sq, B));
					if (q != 0)
					{
						add(q / A);
						add(C / q);
					}
					else
						add(-B / (2 * A));
				}
			}
		}
		std::sort(bp.begin(), bp.end());
		bp.push_back(1.);

		for (size_t i = 0; i + 1 < bp.size(); ++i)
		{
			double lo = bp[i], hi = bp[i + 1];
			if (horner(c, degree, hi) > 0)
				continue;
			// p(lo) > 0 >= p(hi), p monotone on [lo, hi]: bisect.
			for (int it = 0; it < 200 && hi - lo > 1e-16 * std::max(1., hi); ++it)
			{
				const double mid = 0.5 * (lo + hi);
				if (mid <= lo || mid >= hi)
					break;
				if (horner(c, degree, mid) > 0)
					lo = mid;
				else
					hi = mid;
			}
			return lo;
		}
		return std::numeric_limits<double>::infinity();
	}
} // namespace polyfem::utils
