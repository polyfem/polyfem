#pragma once

#include "Form.hpp"

#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <memory>
#include <vector>

namespace polyfem::solver
{
	/// @brief The conservative inversion check of solver/advanced/check_inversion,
	/// as a form with no energy: the single validity check of every material.
	///
	/// max_step_size() certifies the whole segment between two configurations
	/// (utils::max_time_step) and caps the step short of the first inversion.
	/// Whole configurations are checked through is_step_collision_free(), which
	/// the augmented Lagrangian solver calls on its projections, and the rest
	/// state once, before the first check.
	class InversionCheckForm : public Form
	{
	public:
		/// @param jacobian_threshold det J an element must keep (0 forbids only inversion)
		/// @param max_iter the search's iteration cap (its depth cap is
		///        utils::conservative_default_max_depth); an element past a cap counts as invalid
		InversionCheckForm(const int n_bases,
						   const std::vector<basis::ElementBases> &bases,
						   const std::vector<basis::ElementBases> &geom_bases,
						   const bool is_volume,
						   const double jacobian_threshold,
						   const unsigned max_iter);

		std::string name() const override { return "inversion_check"; }

		/// Degenerate corners (solver/advanced/degenerate_edges), checked with the
		/// degenerate solvers; call before the first solve.
		void set_degenerate(std::shared_ptr<const utils::DegenerateMesh> degenerate);
		/// The degenerate corners, or nullptr.
		const utils::DegenerateMesh *degenerate() const { return degenerate_.get(); }

		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		bool is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;

		/// Certifies the rest state once, throwing if it is inverted. The checks call it
		/// before the first of them; a solve that takes no step to check calls it itself.
		void validate_rest() const;

		/// Logs what the check cost over the solve.
		void finish() override;

	protected:
		double value_unweighted(const Eigen::VectorXd &x) const override { return 0; }
		Eigen::VectorXd value_per_element_unweighted(const Eigen::VectorXd &x) const override;
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override { gradv.setZero(x.size()); }
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const override { hessian.resize(x.size(), x.size()); }

	private:
		int dim() const { return is_volume_ ? 3 : 2; }

		const int n_bases_;
		const std::vector<basis::ElementBases> &bases_;
		const std::vector<basis::ElementBases> &geom_bases_;
		const bool is_volume_;
		const double jacobian_threshold_;
		const unsigned max_iter_;

		/// The control points of every element (utils::element_control_points), computed once:
		/// the checks read the displacement from the solver's vector at their nodes.
		std::vector<utils::ElementControlPoints> control_points_;
		std::shared_ptr<const utils::DegenerateMesh> degenerate_;
		mutable bool rest_validated_ = false;

		mutable double check_time_ = 0;
		mutable long check_calls_ = 0;
		mutable long capped_ = 0; ///< steps the check shortened
	};
} // namespace polyfem::solver
