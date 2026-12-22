#include "ConicalProductQuadrature.hpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace polyfem::quadrature
{
	namespace
	{
		/// n-point Gauss rule on [0, 1] for the weight (1 - x)^alpha, by Golub-Welsch
		/// on the monic Jacobi polynomials of [-1, 1] (weight (1 - t)^alpha, beta = 0).
		void gauss_jacobi_01(const int n, const int alpha, Eigen::VectorXd &x, Eigen::VectorXd &w)
		{
			const double a = alpha;
			Eigen::VectorXd diag(n), sub(std::max(n - 1, 0));
			diag(0) = -a / (a + 2);
			for (int k = 1; k < n; ++k)
			{
				const double s = 2 * k + a;
				diag(k) = -a * a / (s * (s + 2));
				sub(k - 1) = std::sqrt(4 * k * (k + a) * k * (k + a) / (s * s * (s + 1) * (s - 1)));
			}
			Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es;
			es.computeFromTridiagonal(diag, sub, Eigen::ComputeEigenvectors);
			// mu0 = int_{-1}^{1} (1 - t)^alpha dt = 2^(alpha + 1) / (alpha + 1); x = (1 + t) / 2
			// turns the weight into 2^alpha (1 - x)^alpha and dt into 2 dx
			const double mu0 = std::ldexp(1., alpha + 1) / (a + 1);
			x = (es.eigenvalues().array() + 1) / 2;
			w = mu0 * std::ldexp(1., -alpha - 1) * es.eigenvectors().row(0).transpose().array().square();
		}
	} // namespace

	void conical_product_quadrature(const int dim, const int order, Quadrature &quad)
	{
		if (dim != 2 && dim != 3)
			throw std::invalid_argument("conical_product_quadrature: dimension " + std::to_string(dim) + " is not 2 or 3");
		const int n = std::max(1, (order + 2) / 2); // ceil((order + 1) / 2): exact to 2 n - 1 >= order

		// Collapsed coordinates xi in [0, 1]^dim:
		//   2D: x = (xi0 (1 - xi1), xi1),                          Jacobian (1 - xi1)
		//   3D: x = (xi0 (1 - xi1) (1 - xi2), xi1 (1 - xi2), xi2),  Jacobian (1 - xi1) (1 - xi2)^2
		// A polynomial of degree p in x has degree <= p in each xi; the Jacobian
		// goes into the Jacobi weights (1 - xi_i)^i.
		Eigen::VectorXd x[3], w[3];
		for (int i = 0; i < dim; ++i)
			gauss_jacobi_01(n, i, x[i], w[i]);

		const int np = dim == 2 ? n * n : n * n * n;
		quad.points.resize(np, dim);
		quad.weights.resize(np);
		int k = 0;
		if (dim == 2)
		{
			for (int i = 0; i < n; ++i)
				for (int j = 0; j < n; ++j, ++k)
				{
					quad.points(k, 0) = x[0](i) * (1 - x[1](j));
					quad.points(k, 1) = x[1](j);
					quad.weights(k) = w[0](i) * w[1](j);
				}
		}
		else
		{
			for (int i = 0; i < n; ++i)
				for (int j = 0; j < n; ++j)
					for (int l = 0; l < n; ++l, ++k)
					{
						quad.points(k, 0) = x[0](i) * (1 - x[1](j)) * (1 - x[2](l));
						quad.points(k, 1) = x[1](j) * (1 - x[2](l));
						quad.points(k, 2) = x[2](l);
						quad.weights(k) = w[0](i) * w[1](j) * w[2](l);
					}
		}
	}
} // namespace polyfem::quadrature
