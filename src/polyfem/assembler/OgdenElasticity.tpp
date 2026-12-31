#pragma once
#include "OgdenElasticity.hpp"

#include <Eigen/Eigenvalues>

#include <cmath>

namespace polyfem::assembler
{
	/// Sums of powers of the principal stretches of a deformation gradient, with
	/// derivatives that are also exact for equal stretches, e.g., at rest.
	///
	/// With C = F^T F = C0 + D, where C0 is the value of C and D carries its derivatives,
	/// and g(x) = x^(alpha / 2), up to the second order in D
	///   sum_i lambda_i^alpha = sum_i g(m_i) + g'(m_i) E_ii + 1/2 sum_ij g'[m_i, m_j] E_ij^2,
	/// where m_i, N are the eigenvalues and eigenvectors of C0, E = N^T D N, and
	/// g'[a, b] = (g'(a) - g'(b)) / (a - b) is the divided difference.
	template <typename T>
	class StretchPowers
	{
	public:
		explicit StretchPowers(const DefGradMatrix<T> &def_grad)
			: E_(def_grad.rows(), def_grad.rows())
		{
			const int dim = def_grad.rows();
			const DefGradMatrix<T> C = def_grad.transpose() * def_grad;
			DefGradMatrix<double> C0(dim, dim);
			for (int i = 0; i < C.size(); ++i)
				C0(i) = value_of(C(i));

			const Eigen::SelfAdjointEigenSolver<DefGradMatrix<double>> solver(C0);
			m_ = solver.eigenvalues();
			const DefGradMatrix<double> N = solver.eigenvectors();

			for (int i = 0; i < dim; ++i)
				for (int j = 0; j < dim; ++j)
				{
					E_(i, j) = T(0);
					for (int k = 0; k < dim; ++k)
						for (int l = 0; l < dim; ++l)
							E_(i, j) += (N(k, i) * N(l, j)) * (C(k, l) - T(C0(k, l)));
				}
		}

		T sum(const double alpha) const
		{
			const double r = alpha / 2;
			T res = T(0);
			for (int i = 0; i < m_.size(); ++i)
			{
				res += T(std::pow(m_(i), r)) + (r * std::pow(m_(i), r - 1)) * E_(i, i);
				for (int j = 0; j < m_.size(); ++j)
					res += (0.5 * r * divided_difference(m_(i), m_(j), r - 1)) * (E_(i, j) * E_(i, j));
			}
			return res;
		}

	private:
		static double value_of(const double x) { return x; }
		template <typename Scalar>
		static double value_of(const Scalar &x) { return x.getValue(); }

		/// (a^q - b^q) / (a - b)
		static double divided_difference(const double a, const double b, const double q)
		{
			const double d = (a - b) / b;
			return std::pow(b, q - 1) * (d == 0 ? q : std::expm1(q * std::log1p(d)) / d);
		}

		Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 3, 1> m_;
		DefGradMatrix<T> E_;
	};

	template <typename T>
	T UnconstrainedOgdenElasticity::elastic_energy(
		const RowVectorNd &p,
		const double t,
		const int el_id,
		const DefGradMatrix<T> &def_grad) const
	{
		const T J = utils::determinant(def_grad);
		const StretchPowers<T> stretches(def_grad);

		auto val = T(0);
		for (long N = 0; N < alphas_.size(); ++N)
		{
			const double alpha = alphas_[N](p, t, el_id);
			const double mu = mus_[N](p, t, el_id);

			val += 2 * mu / (alpha * alpha) * (pow(J, -alpha / size()) * stretches.sum(alpha) - T(size()));
		}

		for (long N = 0; N < Ds_.size(); ++N)
		{
			const double D = Ds_[N](p, t, el_id);

			val += 1. / D * pow(J - T(1), 2 * (N + 1));
		}

		return val;
	}

	template <typename T>
	T IncompressibleOgdenElasticity::elastic_energy(
		const RowVectorNd &p,
		const double t,
		const int el_id,
		const DefGradMatrix<T> &def_grad) const
	{
		const T J = polyfem::utils::determinant(def_grad);
		const T log_J = log(J);
		const StretchPowers<T> stretches(def_grad);

		T val = T(0);
		for (long i = 0; i < num_terms(); ++i)
		{
			const double c = coefficients_[i](p, t, el_id);
			const double m = expoenents_[i](p, t, el_id);

			val += c / (m * m) * (pow(J, -m / size()) * stretches.sum(m) - T(size()));
		}
		val += 0.5 * bulk_modulus_(p, t, el_id) * log_J * log_J;

		return val;
	}
} // namespace polyfem::assembler
