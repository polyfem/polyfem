#include "SumModel.hpp"
#include "MatParams.hpp"

#include <polyfem/utils/ElasticityUtils.hpp>
#include <polyfem/utils/Logger.hpp>

#include <jse/jse.h>

#include <algorithm>
#include <set>

// #include <polyfem/basis/Basis.hpp>
// #include <polyfem/autogen/auto_elasticity_rhs.hpp>

// #include <igl/Timer.h>

namespace polyfem::assembler
{
	void SumModel::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		assert(size() == 2 || size() == 3);
		const json models = params.value("models", json::array());
		if (!models.is_array() || models.empty())
			log_and_throw_error("MaterialSum needs a list with at least one material in \"models\"");
		for (const json &model : models)
			for (const std::string bernstein : {"JensenAMIPS", "JensenIsometric"})
				if (model.at("type") == bernstein)
					log_and_throw_error("{} cannot be one of the models of a MaterialSum (its bound replaces the elastic energy on every element)", bernstein);

		if (index == 0)
			assemblers_.clear();
		// add_multimaterial may be invoked once per mesh element (see Assembler::set_materials),
		// so the child assemblers must be created once and then reused across calls, not appended every time.
		if (assemblers_.empty())
		{
			for (const auto &model : models)
			{
				const std::string model_name = model["type"];

				const auto assembler = AssemblerUtils::make_assembler(model_name);
				// cast assembler to elasticity assembler
				assemblers_.emplace_back(std::dynamic_pointer_cast<NLAssembler>(assembler));
				assert(assemblers_.back() != nullptr);
				assemblers_.back()->set_size(size());
				if (use_robust_jacobian)
					std::dynamic_pointer_cast<ElasticityAssembler>(assembler)->set_use_robust_jacobian();
			}
		}

		// The children are shared by all bodies.
		bool same_models = assemblers_.size() == models.size();
		for (size_t i = 0; same_models && i < assemblers_.size(); ++i)
			same_models = assemblers_[i]->name() == models[i]["type"];
		if (!same_models)
			log_and_throw_error("All bodies with MaterialSum must have the same types of models in the same order, but {} differs from the previous ones", models.dump());

		for (size_t i = 0; i < assemblers_.size(); ++i)
		{
			json model = models[i];
			if (params.contains(MATERIAL_ELEMENT_INDEX))
				model[MATERIAL_ELEMENT_INDEX] = params[MATERIAL_ELEMENT_INDEX];
			assemblers_[i]->add_multimaterial(index, model, units, resources);
		}
	}

	void SumModel::set_use_robust_jacobian()
	{
		ElasticityAssembler::set_use_robust_jacobian();
		if (!use_robust_jacobian)
			return;
		for (const auto &assembler : assemblers_)
			std::dynamic_pointer_cast<ElasticityAssembler>(assembler)->set_use_robust_jacobian();
	}

	Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 3, 1>
	SumModel::compute_rhs(const AutodiffHessianPt &pt) const
	{
		log_and_throw_error("Exact solutions are not supported for {}, use one of its models", name());
	}

	Eigen::VectorXd
	SumModel::assemble_gradient(const NonLinearAssemblerData &data) const
	{
		Eigen::VectorXd gradient = assemblers_.front()->assemble_gradient(data);
		for (size_t i = 1; i < assemblers_.size(); ++i)
		{
			const auto assembler = assemblers_[i];
			gradient += assembler->assemble_gradient(data);
		}
		return gradient;
	}

	void SumModel::assemble_hessian(const NonLinearAssemblerData &data, LocalHessian &hessian) const
	{
		assemblers_.front()->assemble_hessian(data, hessian);
		LocalHessian contribution;
		for (size_t i = 1; i < assemblers_.size(); ++i)
		{
			assemblers_[i]->assemble_hessian(data, contribution);
			hessian.visit([&](auto &H) {
				contribution.visit([&](const auto &term) { H += term; });
			});
		}
	}

	double SumModel::compute_energy(const NonLinearAssemblerData &data) const
	{
		double energy = assemblers_.front()->compute_energy(data);
		for (size_t i = 1; i < assemblers_.size(); ++i)
		{
			const auto assembler = assemblers_[i];
			energy += assembler->compute_energy(data);
		}
		return energy;
	}

	void SumModel::assign_stress_tensor(
		const OutputData &data,
		const int all_size,
		const ElasticityTensorType &type,
		Eigen::MatrixXd &all,
		const std::function<Eigen::MatrixXd(const Eigen::MatrixXd &)> &fun) const
	{
		if (type == ElasticityTensorType::F)
		{
			std::dynamic_pointer_cast<assembler::ElasticityAssembler>(assemblers_.front())
				->assign_stress_tensor(data, all_size, type, all, fun);
			return;
		}

		// fun can be nonlinear (von Mises), so it is applied to the sum of the parts.
		Eigen::MatrixXd sum, part;
		for (const auto &assembler : assemblers_)
		{
			const auto material = std::dynamic_pointer_cast<ElasticityAssembler>(assembler);
			if (type == ElasticityTensorType::ENERGY)
				material->compute_energy_density(data, part);
			else
				material->compute_stress_tensor(data, type, part);

			if (sum.size() == 0)
				sum = part;
			else
				sum += part;
		}

		const int n = type == ElasticityTensorType::ENERGY ? 1 : size();
		all.resize(data.local_pts.rows(), all_size);
		for (Eigen::Index p = 0; p < sum.rows(); ++p)
		{
			const Eigen::MatrixXd total = sum.row(p).reshaped(n, n);
			all.row(p) = fun(total);
		}
	}

	void SumModel::compute_output_values(const OutputData &data,
										 std::vector<NamedMatrix> *scalar, std::vector<NamedMatrix> *tensor) const
	{
		if (!scalar && !tensor)
			return;
		assert(!assemblers_.empty());

		// Stresses and energies add up, von Mises stresses do not.
		std::vector<NamedMatrix> sum, part;
		for (size_t i = 0; i < assemblers_.size(); ++i)
		{
			const auto material = std::dynamic_pointer_cast<ElasticityAssembler>(assemblers_[i]);
			material->compute_output_values(data, nullptr, i == 0 ? &sum : &part);
			if (i == 0)
				continue;
			for (size_t k = 0; k < part.size(); ++k)
				if (part[k].first != "F")
					sum[k].second += part[k].second;
		}

		if (scalar)
		{
			const auto cauchy = std::find_if(sum.begin(), sum.end(), [](const NamedMatrix &m) { return m.first == "cauchy_stress"; });
			assert(cauchy != sum.end());
			Eigen::MatrixXd von_mises(cauchy->second.rows(), 1);
			for (Eigen::Index p = 0; p < von_mises.rows(); ++p)
			{
				const Eigen::MatrixXd stress = cauchy->second.row(p).reshaped(size(), size());
				von_mises(p) = von_mises_stress_for_stress_tensor(stress);
			}
			scalar->clear();
			scalar->emplace_back("von_mises", std::move(von_mises));
		}
		if (tensor)
			*tensor = std::move(sum);
	}

	std::map<std::string, Assembler::ParamFunc> SumModel::parameters() const
	{
		std::map<std::string, Assembler::ParamFunc> params;
		std::set<std::string> names;
		for (size_t i = 0; i < assemblers_.size(); ++i)
		{
			const auto &a = assemblers_[i];
			// Several models can have the same type, e.g., two fiber families.
			const std::string name = names.insert(a->name()).second ? a->name() : fmt::format("{}_{}", a->name(), i);
			auto p = a->parameters();
			for (auto &it : p)
			{
				params[name + "/" + it.first] = it.second;
			}
		}
		return params;
	}
} // namespace polyfem::assembler
