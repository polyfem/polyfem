#pragma once

#include "BernsteinValidityForm.hpp"

#include <vector>

namespace polyfem::solver
{
	/// @brief Elastic energy of the JensenIsometric material, on the trees,
	/// certificate and step limit of BernsteinValidityForm.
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

		/// @p assembler must be the JensenIsometric material, which gives the barrier.
		BernsteinIsometricForm(const int n_bases,
							   std::vector<basis::ElementBases> &bases,
							   const std::vector<basis::ElementBases> &geom_bases,
							   const assembler::Assembler &assembler,
							   assembler::AssemblyValsCache &ass_vals_cache,
							   const double t, const double dt,
							   const bool is_volume,
							   const Params &params);

		std::string name() const override { return "jensen_isometric"; }

		void init(const Eigen::VectorXd &x) override;
		void post_step(const polysolve::nonlinear::PostStepData &data) override;

		double element_energy(const int e, const Eigen::MatrixXd &U, Eigen::VectorXd *grad, Eigen::MatrixXd *hess) const override;

		Barrier barrier() const { return barrier_; }

	protected:
		double leaf_gap(const ElementData &ed, const Leaf &leaf, const Eigen::MatrixXd &Jc, double &estimate) const override;

	private:
		Barrier barrier_ = Barrier::Log;

		struct LeafWeights
		{
			Eigen::VectorXd c; ///< one per coefficient
			double constant = 0;
		};
		/// Per element, per leaf (in the order of the element's leaves).
		std::vector<std::vector<LeafWeights>> weights_;

		/// Weights of the barrier term on a leaf; they depend on the rest geometry only.
		void leaf_weights(const ElementData &ed, const Leaf &leaf, Eigen::VectorXd &c, double &constant) const;
		/// Recompute the cached weights of the elements whose leaves changed.
		void update_weights();
		/// h(b) and, if not null, h'(b) and h''(b).
		double barrier_value(const double b, double *d1, double *d2) const;
	};
} // namespace polyfem::solver
