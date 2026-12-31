#include "BodyForm.hpp"

#include <vector>

namespace polyfem::solver
{
	BodyForm::BodyForm(const int ndof,
					   const int n_pressure_bases,
					   const std::vector<int> &boundary_nodes,
					   const std::vector<mesh::LocalBoundary> &local_boundary,
					   const std::vector<mesh::LocalBoundary> &local_neumann_boundary,
					   const QuadratureOrders &n_boundary_samples,
					   const Eigen::MatrixXd &rhs,
					   const assembler::RhsAssembler &rhs_assembler,
					   const assembler::Density &density,
					   const bool is_formulation_mixed,
					   const bool is_time_dependent,
					   const bool reassemble_rhs)
		: ndof_(ndof),
		  n_pressure_bases_(n_pressure_bases),
		  boundary_nodes_(boundary_nodes),
		  local_boundary_(local_boundary),
		  local_neumann_boundary_(local_neumann_boundary),
		  n_boundary_samples_(n_boundary_samples),
		  rhs_(rhs),
		  rhs_assembler_(rhs_assembler),
		  density_(density),
		  is_formulation_mixed_(is_formulation_mixed),
		  reassemble_rhs_(reassemble_rhs)
	{
		t_ = is_time_dependent ? 0 : 1; // static problems are solved at t = 1
		if (!is_time_dependent)
			update_current_rhs(Eigen::VectorXd());
	}

	double BodyForm::value_unweighted(const Eigen::VectorXd &x) const
	{
		// Loads depend on time and the lagged displacement, not the line-search
		// iterate. update_current_rhs already assembles them with those quantities.
		if (is_load_zero_)
			return 0;
		return rhs_assembler_.compute_energy_from_rhs(x, current_rhs_);
	}

	void BodyForm::first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		// REMEMBER -!!!!!
		gradv = -current_rhs_;
	}

	void BodyForm::second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const
	{
		hessian.resize(x.size(), x.size());
	}

	void BodyForm::update_quantities(const double t, const Eigen::VectorXd &x)
	{
		this->t_ = t;
		this->x_prev_ = x;
		update_current_rhs(boundary_displacement_ ? *boundary_displacement_ : x);
	}

	void BodyForm::update_current_rhs(const Eigen::VectorXd &x)
	{
		if (reassemble_rhs_)
			rhs_assembler_.compute_energy_grad(
				local_boundary_, boundary_nodes_, density_,
				n_boundary_samples_, local_neumann_boundary_,
				rhs_, t_, current_rhs_);
		else
			current_rhs_ = rhs_;

		if (is_formulation_mixed_ && current_rhs_.size() < ndof_)
		{
			current_rhs_.conservativeResize(
				current_rhs_.rows() + n_pressure_bases_, current_rhs_.cols());
			current_rhs_.bottomRows(n_pressure_bases_).setZero();
		}

		// Also at the Dirichlet nodes, where it is the external force
		rhs_assembler_.add_neumann(
			std::vector<int>(), n_boundary_samples_, local_neumann_boundary_, current_rhs_, x, t_);

		// Preserve the constant-time energy evaluation for unloaded problems.
		is_load_zero_ = current_rhs_.isZero(0);
	}

	void BodyForm::hessian_wrt_u_prev(const Eigen::VectorXd &u_prev, const double t, StiffnessMatrix &hessian) const
	{
		rhs_assembler_.compute_energy_hess(boundary_nodes_, n_boundary_samples_, local_neumann_boundary_, u_prev, t, false, hessian);
		hessian *= -1;
	}
} // namespace polyfem::solver
