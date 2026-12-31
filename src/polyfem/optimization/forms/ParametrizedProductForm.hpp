#pragma once

#include <polyfem/optimization/forms/ParametrizationForm.hpp>

namespace polyfem::solver
{
	// computes the product of a parametrized vector
	class ParametrizedProductForm : public ParametrizationForm
	{
	public:
		ParametrizedProductForm(CompositeParametrization &&parametrizations) : ParametrizationForm(std::move(parametrizations))
		{
		}

	protected:
		inline double value_unweighted_with_param(const Eigen::VectorXd &x) const override
		{
			return x.prod();
		}

		inline void compute_partial_gradient_with_param(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override
		{
			// product of the entries before i times the product of the entries after i
			gradv.resize(x.size());
			double product = weight();
			for (int i = 0; i < x.size(); i++)
			{
				gradv(i) = product;
				product *= x(i);
			}
			product = 1;
			for (int i = x.size() - 1; i >= 0; i--)
			{
				gradv(i) *= product;
				product *= x(i);
			}
		}
	};
} // namespace polyfem::solver
