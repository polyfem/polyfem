#include <polyfem/optimization/forms/BarrierForms.hpp>

#include <polyfem/varforms/NonlinearElasticVarForm.hpp>
#include <polyfem/Common.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/Types.hpp>
#include <polyfem/utils/BoundarySampler.hpp>
#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/AdjointTools.hpp>
#include <polyfem/optimization/forms/SurfaceCollisionMesh.hpp>

#include <Eigen/Core>

#include <cassert>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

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

	CollisionBarrierForm::CollisionBarrierForm(const VariableToSimulationGroup &variable_to_simulation, std::shared_ptr<const varform::DifferentiableVarForm> varform, const io::ResourceIO &resources, const double dhat, const double dmin)
		: CollisionBarrierForm(variable_to_simulation, std::move(varform), dhat, dmin)
	{
		const auto &space = varform_->primary_space();
		const mesh::Obstacle &obstacle = varform_->get_obstacle();
		varform::NonlinearElasticVarForm::build_collision_mesh(
			varform_->get_mesh(), space.geometry->n_bases + obstacle.n_vertices(), space.geometry_basis_list(), space.geometry_basis_list(),
			varform_->boundary_state().total_local_boundary, obstacle, varform_->get_args(), resources,
			space.space_in_node_to_node, collision_mesh_);

		if (obstacle.n_vertices() > 0)
			obstacle_vertices_ = utils::flatten(obstacle.v());
	}

	CollisionBarrierForm::CollisionBarrierForm(const VariableToSimulationGroup &variable_to_simulation, std::shared_ptr<const varform::DifferentiableVarForm> varform, const double dhat, const double dmin)
		: AdjointForm(variable_to_simulation), varform_(std::move(varform)), dhat_(dhat), dmin_(dmin), barrier_potential_(dhat, 1.0)
	{
		Eigen::MatrixXd V;
		varform_->get_vertices(V);
		X_init = utils::flatten(V);

		broad_phase_method_ = ipc::BroadPhaseMethod::HASH_GRID;
	}

	Eigen::MatrixXd CollisionBarrierForm::displaced_surface_vertices(const Eigen::VectorXd &x) const
	{
		// ipc::CollisionMesh::vertices() needs the positions of all vertices, but the ones inside of quadrilateral
		// faces are not nodes. The displacement map computes them from the nodes.
		Eigen::VectorXd displacement = get_updated_mesh_nodes(x);
		displacement.head(X_init.size()) -= AdjointTools::map_primitive_to_node_order(*varform_, X_init);
		displacement.tail(obstacle_vertices_.size()) -= obstacle_vertices_;
		return collision_mesh_.displace_vertices(utils::unflatten(displacement, varform_->get_mesh().dimension()));
	}

	double CollisionBarrierForm::value_unweighted(const Eigen::VectorXd &x) const
	{
		const Eigen::MatrixXd displaced_surface = displaced_surface_vertices(x);
		return barrier_potential_(collision_set, collision_mesh_, displaced_surface);
	}

	Eigen::VectorXd CollisionBarrierForm::gradient_wrt_nodes(const Eigen::VectorXd &x) const
	{
		const Eigen::MatrixXd displaced_surface = displaced_surface_vertices(x);
		return collision_mesh_.to_full_dof(barrier_potential_.gradient(collision_set, collision_mesh_, displaced_surface));
	}

	void CollisionBarrierForm::compute_partial_gradient(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		gradv = weight() * apply_shape_jacobian(*varform_, x, [this, &x]() {
					return AdjointTools::map_node_to_primitive_order(*varform_, gradient_wrt_nodes(x).head(X_init.size()));
				});
	}

	void CollisionBarrierForm::solution_changed(const Eigen::VectorXd &x)
	{
		AdjointForm::solution_changed(x);

		const Eigen::MatrixXd displaced_surface = displaced_surface_vertices(x);
		build_collision_set(displaced_surface);
	}

	bool CollisionBarrierForm::is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const
	{
		const Eigen::MatrixXd V0 = displaced_surface_vertices(x0);
		const Eigen::MatrixXd V1 = displaced_surface_vertices(x1);

		// Skip CCD if the displacement is zero.
		if ((V1 - V0).lpNorm<Eigen::Infinity>() == 0.0)
			return true;

		const ipc::TightInclusionCCD tight_inclusion_ccd(1e-6, 1e6);
		bool is_valid = ipc::is_step_collision_free(
			collision_mesh_,
			V0,
			V1,
			dmin_,
			ipc::create_broad_phase(broad_phase_method_).get(),
			tight_inclusion_ccd);

		return is_valid;
	}

	double CollisionBarrierForm::max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const
	{
		const Eigen::MatrixXd V0 = displaced_surface_vertices(x0);
		const Eigen::MatrixXd V1 = displaced_surface_vertices(x1);

		const ipc::TightInclusionCCD tight_inclusion_ccd(1e-6, 1e6);
		double max_step = ipc::compute_collision_free_stepsize(
			collision_mesh_,
			V0,
			V1,
			dmin_,
			ipc::create_broad_phase(broad_phase_method_).get(),
			tight_inclusion_ccd);

		adjoint_logger().info("Objective {}: max step size is {}.", name(), max_step);

		return max_step;
	}

	void CollisionBarrierForm::build_collision_set(const Eigen::MatrixXd &displaced_surface)
	{
		if (cached_displaced_surface_.size() == displaced_surface.size() && cached_displaced_surface_ == displaced_surface)
			return;

		collision_set.build(collision_mesh_, displaced_surface, dhat_, dmin_, ipc::create_broad_phase(broad_phase_method_).get());

		cached_displaced_surface_ = displaced_surface;
	}

	Eigen::VectorXd CollisionBarrierForm::get_updated_mesh_nodes(const Eigen::VectorXd &x) const
	{
		Eigen::VectorXd nodes(X_init.size() + obstacle_vertices_.size());
		nodes << AdjointTools::map_primitive_to_node_order(*varform_, updated_vertices(*varform_, x, X_init)), obstacle_vertices_;
		return nodes;
	}

	LayerThicknessForm::LayerThicknessForm(const VariableToSimulationGroup &variable_to_simulations,
										   std::shared_ptr<const varform::DifferentiableVarForm> varform,
										   const io::ResourceIO &resources,
										   const std::vector<int> &boundary_ids,
										   const double dhat,
										   const bool use_log_barrier,
										   const double dmin)
		: CollisionBarrierForm(variable_to_simulations, std::move(varform), dhat, dmin)
	{
		collision_mesh_ = build_surface_collision_mesh(
			*varform_, varform_->primary_space().geometry_basis_list(), varform_->primary_space().geometry->n_bases,
			std::set<int>(boundary_ids.begin(), boundary_ids.end()));

		if (!use_log_barrier)
			barrier_potential_.set_barrier(std::make_shared<QuadraticBarrier>());
	}

	DeformedCollisionBarrierForm::DeformedCollisionBarrierForm(const VariableToSimulationGroup &variable_to_simulation, std::shared_ptr<const varform::DifferentiableVarForm> varform, std::shared_ptr<const DiffCache> diff_cache, const io::ResourceIO &resources, const double dhat)
		: CollisionBarrierForm(variable_to_simulation, std::move(varform), resources, dhat), diff_cache_(std::move(diff_cache))
	{
		if (varform_->primary_space().n_bases * varform_->get_mesh().dimension() != X_init.size() + obstacle_vertices_.size())
			log_and_throw_adjoint_error("[{}] Should use linear FE basis!", name());
		if (varform_->get_problem().is_time_dependent())
			log_and_throw_adjoint_error("[{}] Only static simulations are supported!", name());
	}

	Eigen::MatrixXd DeformedCollisionBarrierForm::compute_adjoint_rhs(const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const
	{
		Eigen::MatrixXd rhs = AdjointForm::compute_adjoint_rhs(x, varform, diff_cache);
		if (&varform == varform_.get())
			rhs.col(0) = weight() * gradient_wrt_nodes(x);
		return rhs;
	}

	void DeformedCollisionBarrierForm::compute_partial_gradient(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		CollisionBarrierForm::compute_partial_gradient(x, gradv);

		// The displacement of a periodic cell is a fluctuation plus the macroscopic displacement gradient
		// times the position, so it changes with the vertices.
		gradv += weight() * variable_to_simulations_.apply_parametrization_jacobian(ParameterType::PeriodicShape, *varform_, x, [this, &x]() {
			const Eigen::MatrixXd grad = utils::unflatten(gradient_wrt_nodes(x).head(X_init.size()), varform_->get_mesh().dimension());
			return AdjointTools::map_node_to_primitive_order(*varform_, utils::flatten(grad * diff_cache_->disp_grad()));
		});
	}

	Eigen::VectorXd DeformedCollisionBarrierForm::get_updated_mesh_nodes(const Eigen::VectorXd &x) const
	{
		return CollisionBarrierForm::get_updated_mesh_nodes(x) + diff_cache_->u(0);
	}

	GCPContactForceForm::GCPContactForceForm(
		const VariableToSimulationGroup &variable_to_simulations,
		std::shared_ptr<const varform::DifferentiableVarForm> varform,
		std::shared_ptr<const DiffCache> diff_cache,
		const json &args)
		: StaticForm(variable_to_simulations),
		  varform_(std::move(varform)),
		  diff_cache_(std::move(diff_cache)),
		  params_(varform_->get_args()["contact"]["dhat"], varform_->get_args()["contact"]["alpha_t"], 0, varform_->get_args()["contact"]["alpha_n"], 0, varform_->get_mesh().is_volume() ? 2 : 1),
		  potential_(params_)
	{
		auto tmp_ids = args["surface_selection"].get<std::vector<int>>();
		boundary_ids_ = std::set(tmp_ids.begin(), tmp_ids.end());

		const int time_steps = varform_->get_problem().is_time_dependent() ? varform_->get_args()["time"]["time_steps"].get<int>() : 0;
		collisions_.resize(time_steps + 1);

		build_collision_mesh();
	}

	void GCPContactForceForm::build_collision_mesh()
	{
		collision_mesh_ = varform_->collision_mesh();
		if (boundary_ids_.empty())
			return;

		const auto &space = varform_->primary_space();
		if (collision_mesh_.full_num_vertices() != space.n_bases)
			log_and_throw_adjoint_error("[{}] A surface selection is only supported if the vertices of the collision mesh are the nodes of the displacement.", name());
		const int n_obstacle_vertices = varform_->get_obstacle().n_vertices();

		// Shared because ipc-toolkit copies can_collide at every collision search.
		const auto ids = std::make_shared<const std::vector<std::vector<int>>>(
			selected_boundary_ids_of_nodes(*varform_, space.basis_list(), space.n_bases, boundary_ids_));

		collision_mesh_.can_collide = [ids, n_nodes = space.n_bases - n_obstacle_vertices, full_id = Eigen::VectorXi(collision_mesh_.to_full_vertex_id()),
									   can_collide = collision_mesh_.can_collide](size_t vi, size_t vj) {
			const int i = full_id[vi], j = full_id[vj];
			const bool is_selected = (i >= n_nodes || !(*ids)[i].empty()) && (j >= n_nodes || !(*ids)[j].empty())
									 && !have_common_id((*ids)[i], (*ids)[j]);
			return is_selected && can_collide(vi, vj);
		};
	}

	double GCPContactForceForm::value_unweighted_step(const int time_step, const Eigen::VectorXd &x) const
	{
		const Eigen::MatrixXd displaced_surface = collision_mesh_.displace_vertices(utils::unflatten(diff_cache_->u(time_step), collision_mesh_.dim()));

		const Eigen::VectorXd forces = collision_mesh_.to_full_dof(potential_.gradient(collisions_[time_step], collision_mesh_, displaced_surface));

		return forces.squaredNorm() / 2;
	}

	Eigen::VectorXd GCPContactForceForm::gradient_wrt_nodes(const int time_step) const
	{
		const Eigen::MatrixXd displaced_surface = collision_mesh_.displace_vertices(utils::unflatten(diff_cache_->u(time_step), collision_mesh_.dim()));

		const Eigen::VectorXd forces = collision_mesh_.to_full_dof(potential_.gradient(collisions_[time_step], collision_mesh_, displaced_surface));
		const StiffnessMatrix hessian = collision_mesh_.to_full_dof(potential_.hessian(collisions_[time_step], collision_mesh_, displaced_surface, ipc::PSDProjectionMethod::NONE));

		return hessian * forces;
	}

	Eigen::VectorXd GCPContactForceForm::compute_adjoint_rhs_step(const int time_step, const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const
	{
		if (&varform != varform_.get())
			return Eigen::VectorXd::Zero(varform.primary_space().ndof());

		return weight() * gradient_wrt_nodes(time_step);
	}

	void GCPContactForceForm::compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		gradv = weight() * variable_to_simulations_.apply_parametrization_jacobian(ParameterType::Shape, *varform_, x, [this, time_step]() {
			// The potential depends on the sum of rest positions and displacements.
			return AdjointTools::map_node_to_primitive_order(*varform_, diff_cache_->basis_nodes_to_gbasis_nodes() * gradient_wrt_nodes(time_step));
		});
		gradv += variable_to_simulations_.apply_parametrization_jacobian(ParameterType::PeriodicShape, *varform_, x, [this]() {
			log_and_throw_adjoint_error("[{}] Doesn't support derivatives wrt. periodic shape!", name());
			return Eigen::VectorXd::Zero(0).eval();
		});
	}

	void GCPContactForceForm::solution_changed_step(const int time_step, const Eigen::VectorXd &x)
	{
		const auto gcp = dynamic_cast<const GCPContactForm *>(varform_->solve_data()->contact_form.get());
		if (gcp == nullptr)
			log_and_throw_adjoint_error("[{}] The simulation has to use GCP contact, set \"contact/enabled\" and \"contact/use_gcp_formulation\"; use \"log_contact_force_norm\" or \"quadratic_contact_force_norm\" for other contact models.", name());

		build_collision_mesh();
		const Eigen::MatrixXd displaced_surface = collision_mesh_.displace_vertices(utils::unflatten(diff_cache_->u(time_step), collision_mesh_.dim()));
		collisions_[time_step].build(collision_mesh_, displaced_surface, gcp->get_params(), gcp->using_adaptive_dhat(), gcp->get_broad_phase().get());
	}
} // namespace polyfem::solver
