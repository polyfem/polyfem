#pragma once

#include <polyfem/utils/Types.hpp>
#include <polyfem/solver/forms/BarrierContactForm.hpp>
#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/forms/SpatialIntegralForms.hpp>

#include <Eigen/Core>

#include <memory>
#include <map>
#include <set>
#include <vector>
#include <utility>

namespace polyfem::solver
{
	class ProxyContactForceForm : public StaticForm
	{
	public:
		ProxyContactForceForm(
			const VariableToSimulationGroup &variable_to_simulations,
			std::shared_ptr<const varform::DifferentiableVarForm> varform,
			std::shared_ptr<const DiffCache> diff_cache,
			const double dhat,
			const bool quadratic_potential,
			const json &args);
		~ProxyContactForceForm() = default;

		std::string name() const override { return "contact_force_norm"; }

		double value_unweighted_step(const int time_step, const Eigen::VectorXd &x) const override;
		Eigen::VectorXd compute_adjoint_rhs_step(const int time_step, const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const override;
		void compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;
		void solution_changed_step(const int time_step, const Eigen::VectorXd &x) override
		{
			if (curr_x_.size() > 0 && (curr_x_ - x).norm() < 1e-8)
				return;

			collision_set_indicator_.setZero();
			build_collision_mesh();
			curr_x_ = x;
		}

	protected:
		void build_collision_mesh();
		const ipc::NormalCollisions &get_or_compute_collision_set(const int time_step, const Eigen::MatrixXd &displaced_surface) const;

		std::shared_ptr<const varform::DifferentiableVarForm> varform_;
		std::shared_ptr<const DiffCache> diff_cache_;
		std::set<int> boundary_ids_;

		mutable Eigen::VectorXi collision_set_indicator_;
		std::vector<std::shared_ptr<ipc::NormalCollisions>> collision_sets_;

		ipc::CollisionMesh collision_mesh_;
		const double dhat_;
		const double dmin_ = 0;
		ipc::BroadPhaseMethod broad_phase_method_;

		Eigen::VectorXd curr_x_;

		ipc::BarrierPotential barrier_potential_;
	};

} // namespace polyfem::solver
