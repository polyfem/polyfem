#include <polyfem/optimization/Optimizations.hpp>

#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>
#include <polyfem/Common.hpp>

#include <polyfem/optimization/VarFormDiff.hpp>
#include <polyfem/optimization/AdjointNLProblem.hpp>
#include <polyfem/optimization/forms/SpatialIntegralForms.hpp>
#include <polyfem/optimization/forms/SumCompositeForm.hpp>
#include <polyfem/optimization/forms/CompositeForms.hpp>
#include <polyfem/optimization/forms/TransientForm.hpp>
#include <polyfem/optimization/forms/SmoothingForms.hpp>
#include <polyfem/optimization/forms/AMIPSForm.hpp>
#include <polyfem/optimization/forms/BarrierForms.hpp>
#include <polyfem/optimization/forms/SurfaceTractionForms.hpp>
#include <polyfem/optimization/forms/TargetForms.hpp>
#include <polyfem/optimization/forms/ParametrizedProductForm.hpp>
#include <polyfem/optimization/parametrization/Parametrizations.hpp>
#include <polyfem/optimization/parametrization/SplineParametrizations.hpp>

#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Logger.hpp>

#include <polysolve/nonlinear/BoxConstraintSolver.hpp>
#include <polysolve/linear/Solver.hpp>

#include <jse/jse.h>
#include <polyfem/embedded_spec/polyfem_opt.hpp>
#include <polyfem/embedded_spec/polyfem_objective.hpp>

#include <Eigen/Core>

#include <memory>
#include <algorithm>
#include <fstream>
#include <map>
#include <vector>
#include <string>
#include <set>
#include <stdexcept>

namespace spdlog::level
{
	NLOHMANN_JSON_SERIALIZE_ENUM(
		spdlog::level::level_enum,
		{{spdlog::level::level_enum::trace, "trace"},
		 {spdlog::level::level_enum::debug, "debug"},
		 {spdlog::level::level_enum::info, "info"},
		 {spdlog::level::level_enum::warn, "warning"},
		 {spdlog::level::level_enum::err, "error"},
		 {spdlog::level::level_enum::critical, "critical"},
		 {spdlog::level::level_enum::off, "off"},
		 {spdlog::level::level_enum::trace, 0},
		 {spdlog::level::level_enum::debug, 1},
		 {spdlog::level::level_enum::info, 2},
		 {spdlog::level::level_enum::warn, 3},
		 {spdlog::level::level_enum::err, 3},
		 {spdlog::level::level_enum::critical, 4},
		 {spdlog::level::level_enum::off, 5}})
}

namespace polyfem::solver
{

	std::shared_ptr<polysolve::nonlinear::Solver> AdjointOptUtils::make_nl_solver(
		const json &solver_params,
		const json &linear_solver_params,
		const double characteristic_length,
		const bool strict_validation)
	{
		if (solver_params["solver"] == "Newton" || solver_params["solver"] == "DenseNewton")
			log_and_throw_adjoint_error(
				"The nonlinear solver {} needs second derivatives, which are not available in optimization. Use for example L-BFGS.",
				solver_params["solver"].get<std::string>());

		auto names = polysolve::nonlinear::Solver::available_solvers();
		if (std::find(names.begin(), names.end(), solver_params["solver"]) != names.end())
			return polysolve::nonlinear::Solver::create(
				solver_params, linear_solver_params, characteristic_length, adjoint_logger(), strict_validation);

		names = polysolve::nonlinear::BoxConstraintSolver::available_solvers();
		if (std::find(names.begin(), names.end(), solver_params["solver"]) != names.end())
			return polysolve::nonlinear::BoxConstraintSolver::create(
				solver_params, linear_solver_params, characteristic_length, adjoint_logger(), strict_validation);

		log_and_throw_adjoint_error("Invalid nonlinear solver name!");
	}

	Eigen::VectorXd AdjointOptUtils::inverse_evaluation(const json &args, const int ndof, const std::vector<int> &variable_sizes, VariableToSimulationGroup &var2sim)
	{
		// Auto mode, pure inverse eval.
		if (args.is_string() && args.get<std::string>() == "auto")
		{
			Eigen::VectorXd x = var2sim.data[0]->inverse_eval();
			if (x.size() != ndof)
			{
				log_and_throw_adjoint_error("inverse_eval() returned {} DOF, expected {}.", x.size(), ndof);
			}
			return x;
		}

		// Manual mode.
		// 1. Try get initial specified by user first.
		// 2. Fallback to inverse_eval.
		Eigen::VectorXd x;
		x.setZero(ndof);
		int accumulative = 0;
		int var = 0;
		for (const auto &arg : args)
		{
			const auto &arg_initial = arg["initial"];
			Eigen::VectorXd tmp(variable_sizes[var]);
			if (arg_initial.is_array() && arg_initial.size() > 0)
			{
				tmp = arg_initial;
				if (tmp.size() != variable_sizes[var])
					log_and_throw_adjoint_error(
						"\"initial\" of the parameters {} has {} entries, but their \"number\" is {}.",
						var, tmp.size(), variable_sizes[var]);
				x.segment(accumulative, tmp.size()) = tmp;
			}
			else if (arg_initial.is_number())
			{
				tmp.setConstant(arg_initial.get<double>());
				x.segment(accumulative, tmp.size()) = tmp;
			}
			else
			{
				// We seem to assume var2sim maps to parameter block in perfect order.
				// But since either json spec or other part of the code enforce this, it's
				// dangerous to rely on it.
				if (var2sim.data.size() != 1)
				{
					logger().warn("Computing initial guess via inverse eval with multiple"
								  " variable to simulation. You should make sure var2sim maps one"
								  " to one to optimization parameter blocks in perfect order.");
				}
				if (var >= var2sim.data.size())
				{
					log_and_throw_adjoint_error(
						"The parameters {} need \"initial\" values, because there are only {} variable(s) to compute them from.",
						var, var2sim.data.size());
				}
				x += var2sim.data[var]->inverse_eval();
			}

			accumulative += tmp.size();
			var++;
		}

		return x;
	}

	void AdjointOptUtils::solve_pde(varform::DifferentiableVarForm &varform)
	{
		Eigen::MatrixXd solution;
		varform.solve(solution, nullptr, {}, false);
	}

	namespace
	{
		/// @brief Take the objectives out of args and leave empty objects in their place.
		///
		/// An objective can contain other objectives, which cannot be written as a list of rules.
		/// Therefore each one is validated on its own.
		std::map<std::string, json> detach_objectives(json &args, const std::vector<std::string> &keys)
		{
			std::map<std::string, json> objectives;
			for (const std::string &key : keys)
			{
				if (!args.contains(key) || !args[key].is_structured())
					continue;
				objectives[key] = args[key];
				if (args[key].is_object())
					args[key] = json::object();
				else
					for (json &entry : args[key])
						if (entry.is_object())
							entry = json::object();
			}
			return objectives;
		}

		void apply_objective_json_spec(json &args, const json &rules, const bool strict_validation)
		{
			if (args.is_array())
			{
				for (auto &arg : args)
					apply_objective_json_spec(arg, rules, strict_validation);
				return;
			}

			std::map<std::string, json> objectives = detach_objectives(args, {"objective", "static_objective"});

			jse::JSE jse;
			jse.strict = strict_validation;
			const bool valid_input = jse.verify_json(args, rules);

			if (!valid_input)
			{
				logger().error("invalid objective json:\n{}", jse.log2str());
				throw std::runtime_error("Invalid objective json file");
			}

			args = jse.inject_defaults(args, rules);

			// The validation accepts a single entry in place of a list.
			for (const char *key : {"surface_selection", "volume_selection", "reference_cached_body_ids", "boundary_ids", "steps", "dimensions"})
				if (args.contains(key) && args[key].is_number())
					args[key] = json::array({args[key]});

			for (auto &[key, objective] : objectives)
			{
				apply_objective_json_spec(objective, rules, strict_validation);
				args[key] = std::move(objective);
			}
		}
	} // namespace

	json AdjointOptUtils::apply_opt_json_spec(const json &input_args, bool strict_validation)
	{
		json args_in = input_args;

		// CHECK validity json
		json rules;
		jse::JSE jse;
		{
			jse.strict = strict_validation;
			rules = jse::embed::polyfem_opt_spec::polyfem_opt::spec();

			polysolve::linear::Solver::apply_default_solver(rules, "/solver/linear");

			// The default of the nonlinear solver is Newton, which needs a Hessian.
			for (json &rule : rules)
				if (rule["pointer"] == "/solver/nonlinear/solver" && rule.contains("default"))
					rule["default"] = "L-BFGS";
		}

		if (args_in.contains("/solver/linear"_json_pointer))
			polysolve::linear::Solver::select_valid_solver(args_in["solver"]["linear"], logger());

		std::map<std::string, json> objectives = detach_objectives(args_in, {"functionals", "stopping_conditions"});

		const bool valid_input = jse.verify_json(args_in, rules);

		if (!valid_input)
		{
			logger().error("invalid input json:\n{}", jse.log2str());
			throw std::runtime_error("Invalid input json file");
		}

		json args = jse.inject_defaults(args_in, rules);

		const json obj_rules = jse::embed::polyfem_objective_spec::polyfem_objective::spec();
		for (auto &[key, objective] : objectives)
		{
			apply_objective_json_spec(objective, obj_rules, strict_validation);
			args[key] = objective.is_array() ? std::move(objective) : json::array({std::move(objective)});
		}

		return args;
	}

	int AdjointOptUtils::compute_variable_size(const json &args, const std::vector<std::shared_ptr<varform::DifferentiableVarForm>> &varforms)
	{
		const bool has_number = utils::is_param_valid(args, "number");
		if (has_number && args["number"].is_number())
		{
			return args["number"].get<int>();
		}
		else if (!has_number && args["initial"].is_array() && args["initial"].size() > 0)
		{
			return args["initial"].size();
		}
		else if (has_number && args["number"].is_object())
		{
			auto selection = args["number"];
			const int state = selection["state"];
			if (state < 0 || state >= varforms.size())
				log_and_throw_adjoint_error(
					"\"state\" of \"number\" in the parameters must be the index of a state, but it is {} and there are {} state(s).",
					state, varforms.size());
			if (selection.contains("surface_selection"))
			{
				auto surface_selection = selection["surface_selection"].get<std::vector<int>>();
				auto varform_id = selection["state"];
				std::set<int> node_ids = {};
				for (const auto &surface : surface_selection)
				{
					std::vector<int> ids;
					compute_surface_node_ids(*varforms[varform_id], surface, ids);
					for (const auto &i : ids)
						node_ids.insert(i);
				}
				return node_ids.size() * varforms[varform_id]->get_mesh().dimension();
			}
			else if (selection.contains("volume_selection"))
			{
				auto volume_selection = selection["volume_selection"].get<std::vector<int>>();
				auto varform_id = selection["state"];
				std::set<int> node_ids = {};
				for (const auto &volume : volume_selection)
				{
					std::vector<int> ids;
					compute_volume_node_ids(*varforms[varform_id], volume, ids);
					for (const auto &i : ids)
						node_ids.insert(i);
				}

				if (selection["exclude_boundary_nodes"])
				{
					std::vector<int> ids;
					compute_total_surface_node_ids(*varforms[varform_id], ids);
					for (const auto &i : ids)
						node_ids.erase(i);
				}

				return node_ids.size() * varforms[varform_id]->get_mesh().dimension();
			}
		}

		log_and_throw_adjoint_error("Incorrect specification for parameters.");
		return -1;
	}
} // namespace polyfem::solver
