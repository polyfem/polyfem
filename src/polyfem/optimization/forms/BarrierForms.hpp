#pragma once

#include <polyfem/Common.hpp>
#include <polyfem/solver/forms/GCPContactForm.hpp>
#include <polyfem/utils/BoundarySampler.hpp>
#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/forms/ParametrizationForm.hpp>
#include <polyfem/optimization/var2sims/VariableToSimulationGroup.hpp>

#include <Eigen/Core>
#include <ipc/potentials/barrier_potential.hpp>
#include <ipc/gcp/gcp_collisions.hpp>
#include <ipc/gcp/gcp_potential.hpp>

#include <memory>
#include <set>
#include <string>
#include <vector>

namespace polyfem::solver
{
	class CollisionBarrierForm : public AdjointForm
	{
	public:
		CollisionBarrierForm(const VariableToSimulationGroup &variable_to_simulation, std::shared_ptr<const varform::DifferentiableVarForm> varform, const io::ResourceIO &resources, const double dhat, const double dmin = 0);

		double value_unweighted(const Eigen::VectorXd &x) const override;

		void compute_partial_gradient(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;

		void solution_changed(const Eigen::VectorXd &x) override;

		bool is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;

		std::string name() const override { return "collision barrier"; }

		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;

	protected:
		/// Leaves the collision mesh to the derived class.
		CollisionBarrierForm(const VariableToSimulationGroup &variable_to_simulation, std::shared_ptr<const varform::DifferentiableVarForm> varform, const double dhat, const double dmin);

		void build_collision_set(const Eigen::MatrixXd &displaced_surface);

		/// Positions of the vertices of the collision mesh before its reduction to the surface: the
		/// geometry nodes and the obstacle vertices.
		virtual Eigen::VectorXd get_updated_mesh_nodes(const Eigen::VectorXd &x) const;
		/// @brief Positions of the vertices of collision_mesh_ for the optimization variables x.
		Eigen::MatrixXd displaced_surface_vertices(const Eigen::VectorXd &x) const;
		Eigen::VectorXd gradient_wrt_nodes(const Eigen::VectorXd &x) const;

		std::shared_ptr<const varform::DifferentiableVarForm> varform_;

		Eigen::VectorXd X_init;
		Eigen::VectorXd obstacle_vertices_;

		ipc::CollisionMesh collision_mesh_;
		ipc::NormalCollisions collision_set;
		/// Displaced surface that collision_set was last built from. A member, not a function-local
		/// static, which every form in the process would share (see GCPContactForm).
		Eigen::MatrixXd cached_displaced_surface_;
		const double dhat_;
		const double dmin_;
		ipc::BroadPhaseMethod broad_phase_method_;

		ipc::BarrierPotential barrier_potential_;
	};

	class LayerThicknessForm : public CollisionBarrierForm
	{
	public:
		LayerThicknessForm(const VariableToSimulationGroup &variable_to_simulations,
						   std::shared_ptr<const varform::DifferentiableVarForm> varform,
						   const io::ResourceIO &resources,
						   const std::vector<int> &boundary_ids,
						   const double dhat,
						   const bool use_log_barrier = false,
						   const double dmin = 0);

		std::string name() const override { return "layer thickness"; }

		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override { return 1.; }
	};

	/// @brief Collision barrier of the shape after the deformation of a static simulation.
	class DeformedCollisionBarrierForm : public CollisionBarrierForm
	{
	public:
		DeformedCollisionBarrierForm(const VariableToSimulationGroup &variable_to_simulation, std::shared_ptr<const varform::DifferentiableVarForm> varform, std::shared_ptr<const DiffCache> diff_cache, const io::ResourceIO &resources, const double dhat);

		std::string name() const override { return "deformed_collision_barrier"; }

		Eigen::MatrixXd compute_adjoint_rhs(const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const override;
		void compute_partial_gradient(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;

		// The displacement at x1 is only known after the simulation, so the path cannot be checked.
		bool is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override { return true; }
		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override { return 1; }

	protected:
		Eigen::VectorXd get_updated_mesh_nodes(const Eigen::VectorXd &x) const override;

		std::shared_ptr<const DiffCache> diff_cache_;
	};

	/// @brief Half of the squared norm of the GCP contact forces, without the barrier stiffness.
	class GCPContactForceForm : public StaticForm
	{
	public:
		GCPContactForceForm(
			const VariableToSimulationGroup &variable_to_simulations,
			std::shared_ptr<const varform::DifferentiableVarForm> varform,
			std::shared_ptr<const DiffCache> diff_cache,
			const json &args);
		~GCPContactForceForm() = default;

		std::string name() const override { return "gcp_force_norm"; }

		double value_unweighted_step(const int time_step, const Eigen::VectorXd &x) const override;
		Eigen::VectorXd compute_adjoint_rhs_step(const int time_step, const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const override;
		void compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;
		void solution_changed_step(const int time_step, const Eigen::VectorXd &x) override;

	protected:
		void build_collision_mesh();
		/// Gradient of the unweighted value with respect to the positions of the nodes of the displacement
		Eigen::VectorXd gradient_wrt_nodes(const int time_step) const;

		std::shared_ptr<const varform::DifferentiableVarForm> varform_;
		std::shared_ptr<const DiffCache> diff_cache_;
		std::set<int> boundary_ids_;

		ipc::CollisionMesh collision_mesh_;
		std::vector<ipc::GCPCollisions> collisions_; ///< for each time step
		const ipc::GCPParameters params_;

		ipc::GCPPotential potential_;
	};
} // namespace polyfem::solver
