#pragma once

#include <polyfem/Common.hpp>
#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>

#include <polyfem/utils/Types.hpp>

#include <ipc/ipc.hpp>
#include <ipc/collisions/normal/normal_collisions.hpp>
#include <ipc/collisions/tangential/tangential_collisions.hpp>

#include <Eigen/Core>

#include <cassert>
#include <optional>
#include <vector>

namespace polyfem
{
	/// @brief Storage for additional data required by differntial code.
	class DiffCache
	{
	public:
		/// Initial-condition override storage for initial condition optimization.
		std::optional<varform::InitialConditionOverride> initial_condition_override;

		/// @brief Discard the forward solution and the adjoint. Call this before a new forward solve.
		void clear();
		/// @brief The forward solve that filled this cache has ended without an error.
		void set_complete(const varform::DifferentiableVarForm &varform) { revision_ = varform.revision(); }
		/// @brief Is this the complete forward solution of the simulation in its current state?
		bool is_current(const varform::DifferentiableVarForm &varform) const { return revision_ == varform.revision(); }

		void cache_adjoints(const Eigen::MatrixXd &adjoint_mat);

		/// @brief Cache time-dependent adjoint optimization data.
		/// @param[in] step Current time step.
		/// @param[in] varform Current forward simulation varform. Will mutate it to get latest value.
		/// @param[in] sol Current solution.
		/// @param[in] pressure Pointer to pressure matrix. PASS nullptr ONLY.
		///
		/// @warning We DO NOT support navier stoke problem yet!! Passing non-null pressure triggers exception.
		void cache_transient(
			int step,
			varform::DifferentiableVarForm &varform,
			const Eigen::MatrixXd &sol,
			const Eigen::MatrixXd *pressure);

		const Eigen::MatrixXd &adjoint_mat() const { return adjoint_mat_; }

		const StiffnessMatrix &basis_nodes_to_gbasis_nodes() const;

		inline int size() const { return cur_size_; }
		inline int bdf_order(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += bdf_order_.size();
			return bdf_order_(step);
		}

		const Eigen::MatrixXd &disp_grad(int step = 0) const
		{
			assert(step < size());
			if (step < 0)
				step += disp_grad_.size();
			return disp_grad_[step];
		}

		/// Solution of a step as a column, a reference because it is read once per element
		const Eigen::MatrixXd &u(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += u_.size();
			return u_[step];
		}
		const Eigen::MatrixXd &v(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += v_.size();
			return v_[step];
		}
		/// Velocities at the start, one column for each given step: the newest first.
		const Eigen::MatrixXd &initial_velocities() const { return initial_velocities_; }
		const Eigen::MatrixXd &acc(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += acc_.size();
			return acc_[step];
		}

		const StiffnessMatrix &gradu_h(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += gradu_h_.size();
			return gradu_h_[step];
		}
		// const StiffnessMatrix &gradu_h_prev(const int step) const { assert(step < size()); return gradu_h_prev_[step]; }

		const ipc::NormalCollisions &collision_set(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += collision_set_.size();
			return collision_set_[step];
		}
		const ipc::GCPCollisions &smooth_collision_set(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += smooth_collision_set_.size();
			return smooth_collision_set_[step];
		}
		const ipc::TangentialCollisions &friction_collision_set(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += friction_collision_set_.size();
			return friction_collision_set_[step];
		}
		const ipc::NormalCollisions &normal_adhesion_collision_set(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += normal_adhesion_collision_set_.size();
			return normal_adhesion_collision_set_[step];
		}
		const ipc::TangentialCollisions &tangential_adhesion_collision_set(int step) const
		{
			assert(step < size());
			if (step < 0)
				step += tangential_adhesion_collision_set_.size();
			return tangential_adhesion_collision_set_[step];
		}

	private:
		int n_time_steps_ = 0;
		int cur_size_ = 0;
		std::optional<int> revision_; // revision of the simulation in the complete forward solve

		// Mapping from positions of FE basis nodes to positions of geometry nodes.
		StiffnessMatrix basis_nodes_to_gbasis_nodes_;

		std::vector<Eigen::MatrixXd> disp_grad_; // macro linear displacement in homogenization
		std::vector<Eigen::MatrixXd> u_;         // PDE solution of each step
		std::vector<Eigen::MatrixXd> v_;         // velocity in transient elastic simulations
		Eigen::MatrixXd initial_velocities_;     // velocities of the history given to the time integrator
		std::vector<Eigen::MatrixXd> acc_;       // acceleration in transient elastic simulations

		Eigen::VectorXi bdf_order_; // BDF orders used at each time step in forward simulation

		std::vector<StiffnessMatrix> gradu_h_; // gradient of force at time T wrt. u  at time T
		// std::vector<StiffnessMatrix> gradu_h_prev_; // gradient of force at time T wrt. u at time (T-1) in transient simulations

		std::vector<ipc::NormalCollisions> collision_set_;
		std::vector<ipc::GCPCollisions> smooth_collision_set_;
		std::vector<ipc::TangentialCollisions> friction_collision_set_;

		std::vector<ipc::NormalCollisions> normal_adhesion_collision_set_;
		std::vector<ipc::TangentialCollisions> tangential_adhesion_collision_set_;

		Eigen::MatrixXd adjoint_mat_;

		void init(const int dimension, const int ndof, const int n_time_steps = 0);

		void cache_quantities_static(
			const Eigen::MatrixXd &u,
			const StiffnessMatrix &gradu_h,
			const ipc::NormalCollisions &collision_set,
			const ipc::GCPCollisions &smooth_collision_set,
			const ipc::TangentialCollisions &friction_constraint_set,
			const ipc::NormalCollisions &normal_adhesion_set,
			const ipc::TangentialCollisions &tangential_adhesion_set,
			const Eigen::MatrixXd &disp_grad);

		void cache_quantities_transient(
			const int cur_step,
			const int cur_bdf_order,
			const Eigen::MatrixXd &u,
			const Eigen::MatrixXd &v,
			const Eigen::MatrixXd &acc,
			const StiffnessMatrix &gradu_h,
			// const StiffnessMatrix &gradu_h_prev,
			const ipc::NormalCollisions &collision_set,
			const ipc::GCPCollisions &smooth_collision_set,
			const ipc::TangentialCollisions &friction_collision_set,
			const ipc::NormalCollisions &normal_adhesion_set,
			const ipc::TangentialCollisions &tangential_adhesion_set);

		void cache_quantities_quasistatic(
			const int cur_step,
			const Eigen::MatrixXd &u,
			const StiffnessMatrix &gradu_h,
			const ipc::NormalCollisions &collision_set,
			const ipc::GCPCollisions &smooth_collision_set,
			const ipc::NormalCollisions &normal_adhesion_set,
			const Eigen::MatrixXd &disp_grad);
	};
} // namespace polyfem
