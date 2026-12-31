#pragma once

#include <polyfem/Common.hpp>
#include <polyfem/utils/Types.hpp>
#include <polyfem/solver/forms/Form.hpp>
#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/var2sims/VariableToSimulationGroup.hpp>

#include <functional>
#include <memory>
#include <utility>
#include <set>
#include <string>
#include <vector>

namespace polyfem::solver
{
	class AdjointForm : public Form
	{
	public:
		AdjointForm(const VariableToSimulationGroup &variable_to_simulations) : variable_to_simulations_(variable_to_simulations) {}
		virtual ~AdjointForm() {}

		virtual std::string name() const override { return "adjoint"; }
		void enable_energy_print(const std::string &print_energy_keyword);

		double value(const Eigen::VectorXd &x) const override;
		virtual void solution_changed(const Eigen::VectorXd &new_x) override;

		const VariableToSimulationGroup &get_variable_to_simulations() const { return variable_to_simulations_; }

		virtual Eigen::MatrixXd compute_reduced_adjoint_rhs(const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const;
		virtual void compute_partial_gradient(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const;
		virtual void first_derivative(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const final override;
		virtual Eigen::MatrixXd compute_adjoint_rhs(const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const;

		// not used functions from base class
		virtual void update_quantities(const double t, const Eigen::VectorXd &x) final override;
		virtual void init_lagging(const Eigen::VectorXd &x) final override;
		virtual void update_lagging(const Eigen::VectorXd &x, const int iter_num) final override;

	protected:
		virtual void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const final override;
		virtual void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const final override;

		/// @brief Vertices of the mesh at x, if they depend on x; X otherwise.
		Eigen::VectorXd updated_vertices(const varform::DifferentiableVarForm &varform, const Eigen::VectorXd &x, const Eigen::VectorXd &X) const;
		/// @brief Gradient with respect to x of a function of the vertices, given its gradient with respect to the vertices.
		/// @param grad only evaluated if the vertices depend on x
		Eigen::VectorXd apply_shape_jacobian(const varform::DifferentiableVarForm &varform, const Eigen::VectorXd &x, const std::function<Eigen::VectorXd()> &grad) const;

		const VariableToSimulationGroup variable_to_simulations_;

		enum class PrintStage
		{
			Inactive,
			AlreadyPrinted,
			ToPrint
		};

		mutable PrintStage print_energy_ = PrintStage::Inactive;
		std::string print_energy_keyword_;
	};

	class StaticForm : public AdjointForm
	{
	public:
		using AdjointForm::AdjointForm;
		virtual ~StaticForm() = default;

		virtual std::string name() const override { return "static"; }

		Eigen::MatrixXd compute_adjoint_rhs(const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const final override;
		void compute_partial_gradient(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const final override;
		double value_unweighted(const Eigen::VectorXd &x) const final override;

		virtual Eigen::VectorXd compute_adjoint_rhs_step(const int time_step, const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const = 0;
		virtual Eigen::VectorXd compute_adjoint_rhs_step_prev(const int time_step, const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const;
		virtual void compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const = 0;
		virtual double value_unweighted_step(const int time_step, const Eigen::VectorXd &x) const = 0;
		virtual void solution_changed(const Eigen::VectorXd &new_x) final override;
		virtual void solution_changed_step(const int time_step, const Eigen::VectorXd &new_x) {}
		virtual bool depends_on_step_prev() const final { return depends_on_step_prev_; }

	protected:
		bool depends_on_step_prev_ = false;
	};

	/// Objective component G_ij, used to penalize macroscopic shear or lateral expansion.
	class HomogenizedDispGradForm : public AdjointForm
	{
	public:
		HomogenizedDispGradForm(const VariableToSimulationGroup &variables,
								std::shared_ptr<const varform::DifferentiableVarForm> varform,
								std::shared_ptr<const DiffCache> diff_cache, const json &args);
		std::string name() const override { return "homo_disp_grad"; }
		double value_unweighted(const Eigen::VectorXd &variables) const override;
		Eigen::MatrixXd compute_reduced_adjoint_rhs(const Eigen::VectorXd &variables,
													const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const override;

	private:
		std::shared_ptr<const varform::DifferentiableVarForm> varform_;
		std::shared_ptr<const DiffCache> diff_cache_;
		std::vector<int> dimensions_;
	};

	class MaxStressForm : public StaticForm
	{
	public:
		MaxStressForm(const VariableToSimulationGroup &variable_to_simulations, std::shared_ptr<const varform::DifferentiableVarForm> varform, std::shared_ptr<const DiffCache> diff_cache, const json &args)
			: StaticForm(variable_to_simulations), varform_(std::move(varform)), diff_cache_(std::move(diff_cache))
		{
			auto tmp_ids = args["volume_selection"].get<std::vector<int>>();
			interested_ids_ = std::set(tmp_ids.begin(), tmp_ids.end());
		}

		std::string name() const override { return "max_stress"; }

		Eigen::VectorXd compute_adjoint_rhs_step(const int time_step, const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const override;
		double value_unweighted_step(const int time_step, const Eigen::VectorXd &x) const override;
		void compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;

	private:
		std::set<int> interested_ids_;
		std::shared_ptr<const varform::DifferentiableVarForm> varform_;
		std::shared_ptr<const DiffCache> diff_cache_;
	};
} // namespace polyfem::solver
