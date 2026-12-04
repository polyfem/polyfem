#pragma once

#include "Form.hpp"
#include "ElasticForm.hpp" // ElementInversionCheck

#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <memory>
#include <vector>

namespace polyfem::solver
{
	/// @brief The conservative inversion check of solver/advanced/check_inversion,
	/// as a form with no energy, for energies that do not come from the elastic
	/// form (the JensenAMIPS material, solver::BernsteinValidityForm).
	///
	/// - ConservativeStatic: is_step_acceptable() certifies the configuration the
	///   line search is about to accept (MiSo static check). A rejection leaves the
	///   objective unchanged (there is no quadrature to refine), so the line search
	///   backtracks along the same direction (rejection_kept_problem()).
	/// - ConservativeContinuous: max_step_size() certifies the whole segment and
	///   caps the step short of the first inversion.
	///
	/// Both also check whole configurations through is_step_collision_free(), which
	/// the augmented Lagrangian solver calls on its projections.
	class InversionCheckForm : public Form
	{
	public:
		/// @param check ConservativeStatic or ConservativeContinuous
		InversionCheckForm(const int n_bases,
						   const std::vector<basis::ElementBases> &bases,
						   const std::vector<basis::ElementBases> &geom_bases,
						   const bool is_volume,
						   const ElementInversionCheck check,
						   const double jacobian_threshold,
						   const unsigned max_iter);

		std::string name() const override { return "inversion_check"; }

		/// Degenerate corners (solver/advanced/degenerate_edges), checked with the
		/// degenerate solvers; call before the first solve.
		void set_degenerate(std::shared_ptr<const utils::DegenerateMesh> degenerate);

		ElementInversionCheck check() const { return check_; }

		bool is_step_acceptable(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		bool is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		bool rejection_kept_problem() override;

		/// Logs what the check cost over the solve.
		void finish() override;

	protected:
		double value_unweighted(const Eigen::VectorXd &x) const override { return 0; }
		Eigen::VectorXd value_per_element_unweighted(const Eigen::VectorXd &x) const override;
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override { gradv.setZero(x.size()); }
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const override { hessian.resize(x.size(), x.size()); }

	private:
		/// Certifies the rest state once (throws if it is inverted).
		void validate_rest() const;

		int dim() const { return is_volume_ ? 3 : 2; }

		const int n_bases_;
		const std::vector<basis::ElementBases> &bases_;
		const std::vector<basis::ElementBases> &geom_bases_;
		const bool is_volume_;
		const ElementInversionCheck check_;
		const double jacobian_threshold_;
		const unsigned max_iter_;

		Eigen::MatrixXd rest_nodes_;
		std::shared_ptr<const utils::DegenerateMesh> degenerate_;
		mutable bool rest_validated_ = false;
		mutable bool kept_ = false; ///< see rejection_kept_problem()

		mutable double check_time_ = 0;
		mutable long check_calls_ = 0;
		mutable long rejections_ = 0; ///< static: rejected steps; continuous: capped steps
	};
} // namespace polyfem::solver
