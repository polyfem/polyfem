#pragma once

#include <Eigen/Dense>

#include <limits>
#include <vector>

namespace polyfem::utils
{
	/// @brief Bernstein basis of one degree on the reference simplex, used to
	/// write det J of a polynomial element map in Bernstein form.
	///
	/// Barycentric coordinates are (1 - sum xi, xi_1, ..., xi_dim). det J of a
	/// map of order p lives in P_{dim (p - 1)}, so its Bernstein coefficients
	/// are b = vinv() * (det J at the lattice points), exactly. They bound det J
	/// from below on the simplex (convex combination), the corner ones equal
	/// det J at the vertices, and on a sub-simplex the same formula, applied to
	/// the sub-simplex's own lattice, gives its (tighter) coefficients.
	class SimplexBernstein
	{
	public:
		SimplexBernstein() = default;
		SimplexBernstein(const int dim, const int degree);

		int dim() const { return dim_; }
		int degree() const { return degree_; }
		int size() const { return static_cast<int>(alpha_.rows()); }

		/// Multi-indices, one row per coefficient (dim + 1 entries summing to degree).
		const Eigen::MatrixXi &alpha() const { return alpha_; }
		/// Barycentric coordinates of the lattice points alpha / degree, one row each.
		const Eigen::MatrixXd &lattice() const { return lattice_; }
		/// Inverse of V(m, a) = B_a(lattice point m).
		const Eigen::MatrixXd &vinv() const { return vinv_; }
		/// Rows of the dim + 1 corner coefficients.
		const std::vector<int> &corners() const { return corners_; }

		/// All basis functions at barycentric point @p lambda (dim + 1 entries).
		Eigen::VectorXd eval(const Eigen::Ref<const Eigen::VectorXd> &lambda) const;

	private:
		int dim_ = 0;
		int degree_ = 0;
		Eigen::MatrixXi alpha_;
		Eigen::MatrixXd lattice_;
		Eigen::VectorXd multinomial_;
		Eigen::MatrixXd vinv_;
		std::vector<int> corners_;
	};

	/// @brief Cofactor matrix of a 2x2 or 3x3 matrix: d det(J) / dJ.
	Eigen::MatrixXd cofactor(const Eigen::MatrixXd &J);

	/// @brief Second derivatives of det at J: entry (a * dim + b) is the
	/// dim x dim matrix M with M(d, e) = d^2 det / dJ(a, d) dJ(b, e).
	std::vector<Eigen::MatrixXd> det_second_derivatives(const Eigen::MatrixXd &J);

	/// @brief Coefficients c[0..dim] of det(J + t D) = sum_k c_k t^k.
	Eigen::VectorXd det_polynomial(const Eigen::MatrixXd &J, const Eigen::MatrixXd &D);

	/// @brief Smallest t in (0, 1] with p(t) = 0 for p(t) = sum_k c[k] t^k of
	/// degree at most 3, given p(0) > 0. Returns +inf when p > 0 on [0, 1]
	/// and 0 when p(0) <= 0. The value returned has p > 0 on [0, t) and is
	/// the lower end of a bracket of the root, so it never overshoots it.
	double smallest_root_in_unit_interval(const double *c, const int degree);
} // namespace polyfem::utils
