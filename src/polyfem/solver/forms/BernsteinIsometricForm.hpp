#pragma once

#include "BernsteinValidityForm.hpp"

#include <vector>

namespace polyfem::solver
{
	/// @brief The isometric energy E = int |F|^2 + h(det F) dV (material
	/// JensenIsometric; h(y) = -2 log y or 2 / y) replaced by an upper bound on
	/// the Bernstein coefficients of det J, on the trees, certificate and step
	/// limit of BernsteinValidityForm.
	///
	/// The two terms are bounded separately. D = int |F|^2 dV is a quadratic in the
	/// displacement, integrated by quadrature over the element. The barrier term is
	/// bounded by Jensen's inequality for the convex h: on a leaf s, with det J =
	/// sum_a b_a B_a and the weights B_a / sigma (sigma = sum of the B_a that are not
	/// structural zeros, 1 away from degenerate corners),
	///   int_s h(det F) dV <= sum_a c_a h(b_a) + K_s,
	/// - inverse, h(y) = 2 / y: c_a = int_s B_a det(W)^2 / sigma^2 dxi, K_s = 0;
	/// - log, h(y) = -2 log y: c_a = int_s B_a det(W) / sigma dxi and
	///   K_s = 2 int_s det(W) log(det(W) / sigma) dxi.
	/// On a straight element (det W constant, no degenerate corner) this is
	/// D + |T| / n sum_a h(b_a / det W), n the number of coefficients; it is exact when
	/// det F is constant, subdivision never increases it, and it is infinite unless
	/// every coefficient is positive. The weights c_a and K_s depend on the rest
	/// geometry only and are cached per leaf.
	///
	/// The exact Hessian is hess D + DB^T diag(c h'') DB + sum_a c_a h'(b_a) hess b_a,
	/// DB the gradients of the coefficients. With project_hessian it is either
	/// projected to PSD per element (Hessian::Projected, default) or taken without the
	/// last sum, which leaves a PSD matrix with no projection (Hessian::Semidefinite).
	///
	/// Unlike AMIPS the energy is not invariant under scaling: it penalizes changes
	/// of size with respect to the rest mesh as well as changes of shape.
	class BernsteinIsometricForm : public BernsteinValidityForm
	{
	public:
		enum class Barrier
		{
			Log,    ///< h(y) = -2 log y
			Inverse ///< h(y) = 2 / y
		};

		/// How the Hessian is made PSD when Params::project_hessian is set.
		enum class Hessian
		{
			Semidefinite, ///< drop the second derivatives of the coefficients: PSD by construction
			Projected     ///< exact Hessian, projected to PSD per element (default)
		};

		/// @p assembler must be the JensenIsometric material, which gives the barrier.
		BernsteinIsometricForm(const int n_bases,
							   std::vector<basis::ElementBases> &bases,
							   const std::vector<basis::ElementBases> &geom_bases,
							   const assembler::Assembler &assembler,
							   const bool is_volume,
							   const Params &params,
							   const Hessian hessian = Hessian::Projected);

		std::string name() const override { return "jensen_isometric"; }

		void init(const Eigen::VectorXd &x) override;
		void post_step(const polysolve::nonlinear::PostStepData &data) override;

		double element_energy(const int e, const Eigen::MatrixXd &U, Eigen::VectorXd *grad, Eigen::MatrixXd *hess) const override;

		// Static C0 fitting. The legacy coefficients are both one (h = -2 log).
		void set_log_weights(double elasticity, double k);
		double volume() const { return mean_volume_ * elements_.size(); }
		json log_metrics(const Eigen::VectorXd &x, const std::vector<int> &fixed, double k, double S) const;

		Barrier barrier() const { return barrier_; }
		Hessian hessian_mode() const { return hessian_; }

	protected:
		double leaf_gap(const ElementData &ed, const Leaf &leaf, const Eigen::MatrixXd &Jc, double &estimate) const override;

	private:
		double quadratic_scale_ = 1, log_scale_ = 1;
		Barrier barrier_ = Barrier::Log;
		Hessian hessian_ = Hessian::Projected;

		/// At degenerate corners, at the quadrature points, [kind - 1][leaf vertex]:
		/// sigma^-1 (log) or sigma^-2 (inverse), and log(sigma).
		std::vector<Eigen::VectorXd> zero_sigma_pow_[2];
		std::vector<Eigen::VectorXd> zero_log_sigma_[2];

		struct LeafWeights
		{
			Eigen::VectorXd c;   ///< c_a (0 at structural zeros)
			double constant = 0; ///< K_s
		};
		/// Per element, per leaf (in the order of the element's leaves).
		std::vector<std::vector<LeafWeights>> weights_;

		/// c_a and K_s of a leaf.
		void leaf_weights(const ElementData &ed, const Leaf &leaf, Eigen::VectorXd &c, double &constant) const;
		/// Recompute the cached weights of the elements whose leaves changed.
		void update_weights();
		/// h(b) and, if not null, h'(b) and h''(b).
		double barrier_value(const double b, double *d1, double *d2) const;
	};
} // namespace polyfem::solver
