#pragma once

#include "Form.hpp"

#include <polyfem/Common.hpp>

#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <memory>
#include <vector>

namespace polyfem::solver
{
	/// @brief Strategy used to keep elements from inverting
	/// (solver/advanced/check_inversion). The conservative check runs in
	/// InversionCheckForm.
	enum class ElementInversionCheck
	{
		/// @brief No geometric check: inversion is only noticed indirectly,
		/// when the energy/gradient sampled at the quadrature points turns
		/// non-finite. Cheap, but blind to inversion between sample points.
		Discrete,
		/// @brief Certify the whole segment between two configurations and
		/// cap the step at the largest inversion-free one (utils::max_time_step).
		Conservative,
	};
	NLOHMANN_JSON_SERIALIZE_ENUM(
		polyfem::solver::ElementInversionCheck,
		{{ElementInversionCheck::Discrete, "Discrete"},
		 {ElementInversionCheck::Conservative, "Conservative"}})

	/// @brief The conservative inversion check of solver/advanced/check_inversion,
	/// as a form with no energy: the single validity check of every material.
	///
	/// max_step_size() certifies the whole segment between two configurations
	/// (utils::max_time_step) and caps the step short of the first inversion.
	/// Whole configurations are checked through is_step_collision_free(), which
	/// the augmented Lagrangian solver calls on its projections, and the rest
	/// state once, at construction.
	class InversionCheckForm : public Form
	{
	public:
		/// @param jacobian_threshold det J an element must keep (0 forbids only inversion)
		/// @param max_iter the search's iteration cap (its depth cap is
		///        utils::conservative_default_max_depth); an element past a cap counts as invalid
		/// @param degenerate the declared collapsed corners (solver/advanced/degenerate_edges),
		///        checked with the degenerate solvers; nullptr for none
		/// @throws if the rest state is inverted
		InversionCheckForm(const int n_bases,
						   const std::vector<basis::ElementBases> &bases,
						   const std::vector<basis::ElementBases> &geom_bases,
						   const bool is_volume,
						   const double jacobian_threshold,
						   const unsigned max_iter,
						   std::shared_ptr<const utils::DegenerateMesh> degenerate = nullptr);

		std::string name() const override { return "inversion_check"; }

		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		bool is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;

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
		const std::shared_ptr<const utils::DegenerateMesh> degenerate_;
	};
} // namespace polyfem::solver
