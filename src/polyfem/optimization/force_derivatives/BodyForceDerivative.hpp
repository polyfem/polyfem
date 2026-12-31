#pragma once

#include <Eigen/Core>
#include <polyfem/solver/forms/BodyForm.hpp>
#include <polyfem/utils/Types.hpp>

namespace polyfem::solver
{
	class BodyForceDerivative
	{
	public:
		/// @param x displacement that the normals of the load are evaluated at, empty for the rest shape
		/// @param basis_nodes_to_gbasis_nodes maps from dofs of the solution to dofs of the geometry
		static void force_shape_derivative(
			BodyForm &form,
			const int n_verts,
			const double t,
			const Eigen::MatrixXd &x,
			const Eigen::MatrixXd &adjoint,
			const StiffnessMatrix &basis_nodes_to_gbasis_nodes,
			Eigen::VectorXd &term);
	};
} // namespace polyfem::solver
