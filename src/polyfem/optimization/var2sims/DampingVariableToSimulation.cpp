#include <polyfem/optimization/var2sims/DampingVariableToSimulation.hpp>

#include <polyfem/Common.hpp>
#include <polyfem/assembler/ViscousDamping.hpp>
#include <polyfem/optimization/AdjointTools.hpp>
#include <polyfem/optimization/VarFormDiff.hpp>
#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Logger.hpp>

#include <Eigen/Core>

#include <cassert>
#include <string>
#include <vector>

namespace polyfem::solver
{

	DampingVariableToSimulation::DampingVariableToSimulation(VarFormPtrs varforms,
															 DiffCachePtrs diff_caches,
															 CompositeParametrization parametrizations)
		: varforms_(std::move(varforms)),
		  diff_caches_(std::move(diff_caches)),
		  parametrization_(std::move(parametrizations))
	{
		assert(!varforms_.empty());
		assert(varforms_.size() == diff_caches_.size());

		for (auto &varform : varforms_)
		{
			if (!varform->get_problem().is_time_dependent())
			{
				log_and_throw_adjoint_error("Fail to construct damping variable to simulation. Reason: Can't optimize damping for static problem.");
			}
		}
	}

	std::string DampingVariableToSimulation::name() const
	{
		return "damping";
	}

	ParameterType DampingVariableToSimulation::parameter_type() const
	{
		return ParameterType::DampingCoefficient;
	}

	bool DampingVariableToSimulation::affects_varform(const varform::DifferentiableVarForm &target) const
	{
		for (const auto &varform : varforms_)
		{
			if (varform.get() == &target)
			{
				return true;
			}
		}
		return false;
	}

	void DampingVariableToSimulation::update(const Eigen::VectorXd &x)
	{
		Eigen::VectorXd y = parametrization_.eval(x);
		assert(y.size() == para_out_dof());

		double psi = y(0);
		double phi = y(1);

		for (auto &varform : varforms_)
		{
			varform->set_damping_coefficients(psi, phi);
		}
	}

	void DampingVariableToSimulation::update_state_variables(const Eigen::VectorXd &x, Eigen::VectorXd &state_variables) const
	{
		assert(state_variables.size() == para_out_dof());
		state_variables = parametrization_.eval(x);
	}

	Eigen::VectorXd DampingVariableToSimulation::compute_adjoint_term(const Eigen::VectorXd &x) const
	{
		Eigen::VectorXd term, cur_term;
		for (int i = 0; i < int(varforms_.size()); ++i)
		{
			auto &varform = varforms_[i];
			auto &diff_cache = diff_caches_[i];

			assert(varform->get_problem().is_time_dependent());
			Eigen::MatrixXd adjoint_p = get_adjoint_mat(*varform, *diff_cache, 0);
			Eigen::MatrixXd adjoint_nu = get_adjoint_mat(*varform, *diff_cache, 1);
			AdjointTools::dJ_damping_transient_adjoint_term(*varform, *diff_cache, adjoint_nu, adjoint_p, cur_term);

			if (term.size() != cur_term.size())
			{
				term = cur_term;
			}
			else
			{
				term += cur_term;
			}
		}

		assert(term.size() == para_out_dof());
		return parametrization_.apply_jacobian(term, x);
	}

	int DampingVariableToSimulation::inverse_dof() const
	{
		return parametrization_.inverse_size(para_out_dof());
	}

	Eigen::VectorXd DampingVariableToSimulation::inverse_eval() const
	{
		Eigen::VectorXd y(para_out_dof());
		const std::vector<json> materials = utils::json_as_array(varforms_[0]->get_args()["materials"]);
		// Not every material has damping parameters in the specification, those have no damping until the variable sets it.
		y << materials[0].value("psi", 0.), materials[0].value("phi", 0.);
		for (const json &material : materials)
			if (material.value("psi", 0.) != y(0) || material.value("phi", 0.) != y(1))
				log_and_throw_adjoint_error("The {} variable sets the same psi and phi in all materials, but their values in the simulation differ. Give the initial values of the parameters.", name());

		return parametrization_.inverse_eval(y);
	}

	Eigen::VectorXd DampingVariableToSimulation::apply_parametrization_jacobian(const Eigen::VectorXd &, const Eigen::VectorXd &) const
	{
		// Not implemented because there's no user
		log_and_throw_adjoint_error("apply_parametrization_jacobian is not implemented in {} variable to simulation.", name());
	}

	int DampingVariableToSimulation::para_out_dof() const
	{
		return 2;
	}

} // namespace polyfem::solver
