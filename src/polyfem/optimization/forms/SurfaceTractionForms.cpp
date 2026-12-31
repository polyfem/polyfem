#include <polyfem/optimization/forms/SurfaceTractionForms.hpp>

#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>
#include <polyfem/Common.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/Types.hpp>
#include <polyfem/solver/forms/ContactForm.hpp>
#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/AdjointTools.hpp>
#include <polyfem/optimization/forms/SurfaceCollisionMesh.hpp>

#include <Eigen/Core>

#include <cassert>
#include <memory>
#include <set>
#include <utility>
#include <vector>

using namespace polyfem::utils;

namespace polyfem::solver
{
	namespace
	{
		class QuadraticBarrier : public ipc::Barrier
		{
		public:
			QuadraticBarrier(const double weight = 1) : weight_(weight) {}

			double operator()(const double d, const double dhat) const override
			{
				if (d > dhat)
					return 0;
				else
					return weight_ * (d - dhat) * (d - dhat);
			}
			double first_derivative(const double d, const double dhat) const override
			{
				if (d > dhat)
					return 0;
				else
					return 2 * weight_ * (d - dhat);
			}
			double second_derivative(const double d, const double dhat) const override
			{
				if (d > dhat)
					return 0;
				else
					return 2 * weight_;
			}
			double units(const double dhat) const override
			{
				return dhat * dhat;
			}

		private:
			const double weight_;
		};
	} // namespace

	ProxyContactForceForm::ProxyContactForceForm(
		const VariableToSimulationGroup &variable_to_simulations,
		std::shared_ptr<const varform::DifferentiableVarForm> varform,
		std::shared_ptr<const DiffCache> diff_cache,
		const double dhat,
		const bool quadratic_potential,
		const json &args)
		: StaticForm(variable_to_simulations),
		  varform_(std::move(varform)),
		  diff_cache_(std::move(diff_cache)),
		  dhat_(dhat),
		  dmin_(0),
		  barrier_potential_(dhat, 1.0, true)
	{
		auto tmp_ids = args["surface_selection"].get<std::vector<int>>();
		boundary_ids_ = std::set(tmp_ids.begin(), tmp_ids.end());

		build_collision_mesh();

		broad_phase_method_ = ipc::BroadPhaseMethod::HASH_GRID;

		if (varform_->get_problem().is_time_dependent())
		{
			int time_steps = varform_->get_args()["time"]["time_steps"].get<int>() + 1;
			collision_set_indicator_.setZero(time_steps);
			for (int i = 0; i < time_steps + 1; ++i)
			{
				collision_sets_.push_back(std::make_shared<ipc::NormalCollisions>());
				collision_sets_.back()->set_use_area_weighting(true);
				collision_sets_.back()->set_use_improved_max_approximator(true);
				collision_sets_.back()->set_enable_shape_derivatives(true);
			}
		}
		else
		{
			collision_set_indicator_.setZero(1);
			collision_sets_.push_back(std::make_shared<ipc::NormalCollisions>());
			collision_sets_.back()->set_use_area_weighting(true);
			collision_sets_.back()->set_use_improved_max_approximator(true);
			collision_sets_.back()->set_enable_shape_derivatives(true);
		}

		if (quadratic_potential)
			barrier_potential_.set_barrier(std::make_shared<QuadraticBarrier>());
	}

	void ProxyContactForceForm::build_collision_mesh()
	{
		collision_mesh_ = build_surface_collision_mesh(
			*varform_, varform_->primary_space().basis_list(), varform_->primary_space().n_bases, boundary_ids_);
	}

	const ipc::NormalCollisions &ProxyContactForceForm::get_or_compute_collision_set(const int time_step, const Eigen::MatrixXd &displaced_surface) const
	{
		if (!collision_set_indicator_(time_step))
		{
			collision_sets_[time_step]->build(
				collision_mesh_, displaced_surface, dhat_, dmin_, ipc::create_broad_phase(broad_phase_method_).get());
			collision_set_indicator_(time_step) = 1;
		}
		return *collision_sets_[time_step];
	}

	double ProxyContactForceForm::value_unweighted_step(const int time_step, const Eigen::VectorXd &x) const
	{
		assert(varform_->solve_data()->contact_form != nullptr);

		const Eigen::MatrixXd displaced_surface = collision_mesh_.displace_vertices(utils::unflatten(diff_cache_->u(time_step), collision_mesh_.dim()));
		const auto &collision_set = get_or_compute_collision_set(time_step, displaced_surface);

		Eigen::MatrixXd forces = collision_mesh_.to_full_dof(barrier_potential_.gradient(collision_set, collision_mesh_, displaced_surface));

		double sum = (forces.array() * forces.array()).sum();

		return sum;
	}

	Eigen::VectorXd ProxyContactForceForm::compute_adjoint_rhs_step(const int time_step, const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const
	{
		if (&varform != varform_.get())
			return Eigen::VectorXd::Zero(varform.primary_space().ndof());

		assert(varform_->solve_data()->contact_form != nullptr);

		const Eigen::MatrixXd displaced_surface = collision_mesh_.displace_vertices(utils::unflatten(diff_cache_->u(time_step), collision_mesh_.dim()));
		const auto &collision_set = get_or_compute_collision_set(time_step, displaced_surface);

		Eigen::MatrixXd forces = collision_mesh_.to_full_dof(barrier_potential_.gradient(collision_set, collision_mesh_, displaced_surface));
		StiffnessMatrix hessian = collision_mesh_.to_full_dof(barrier_potential_.hessian(collision_set, collision_mesh_, displaced_surface, ipc::PSDProjectionMethod::NONE));

		Eigen::VectorXd gradu = 2 * hessian.transpose() * forces;

		return weight() * gradu;
	}

	void ProxyContactForceForm::compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		assert(varform_->solve_data()->contact_form != nullptr);

		gradv = weight() * variable_to_simulations_.apply_parametrization_jacobian(ParameterType::Shape, *varform_, x, [this, time_step, &x]() {
			const Eigen::MatrixXd displaced_surface = collision_mesh_.displace_vertices(utils::unflatten(diff_cache_->u(time_step), collision_mesh_.dim()));

			const auto &collision_set = get_or_compute_collision_set(time_step, displaced_surface);

			Eigen::MatrixXd forces = collision_mesh_.to_full_dof(barrier_potential_.gradient(collision_set, collision_mesh_, displaced_surface));

			StiffnessMatrix shape_derivative = collision_mesh_.to_full_dof(barrier_potential_.shape_derivative(collision_set, collision_mesh_, displaced_surface));

			Eigen::VectorXd grads = 2 * shape_derivative.transpose() * forces;

			grads = diff_cache_->basis_nodes_to_gbasis_nodes() * grads;

			return AdjointTools::map_node_to_primitive_order(*varform_, grads);
		});
		gradv += variable_to_simulations_.apply_parametrization_jacobian(ParameterType::PeriodicShape, *varform_, x, [this]() {
			log_and_throw_adjoint_error("[{}] Doesn't support derivatives wrt. periodic shape!", name());
			return Eigen::VectorXd::Zero(0).eval();
		});
	}

} // namespace polyfem::solver
