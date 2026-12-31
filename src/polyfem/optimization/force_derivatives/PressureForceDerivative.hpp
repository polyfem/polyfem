#pragma once

#include <Eigen/Core>
#include <polyfem/solver/forms/PressureForm.hpp>

namespace polyfem::solver
{
	class PressureForceDerivative
	{
	public:
		static void force_shape_derivative(
			PressureForm &form,
			const int n_verts,
			const double t,
			const Eigen::MatrixXd &x,
			const Eigen::MatrixXd &adjoint,
			Eigen::VectorXd &term);

		/// @brief Derivative with respect to the prescribed displacements, which the Hessian of the form leaves out.
		/// Only the entries of the prescribed values are used.
		static void force_dirichlet_derivative(
			PressureForm &form,
			const int n_verts,
			const double t,
			const Eigen::MatrixXd &x,
			const Eigen::MatrixXd &adjoint,
			Eigen::VectorXd &term);

		static double force_pressure_derivative(
			PressureForm &form,
			const int n_verts,
			const double t,
			const int pressure_boundary_id,
			const Eigen::MatrixXd &x,
			const Eigen::MatrixXd &adjoint);
	};
} // namespace polyfem::solver
