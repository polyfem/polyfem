#include "OptState.hpp"

#include <polyfem/Common.hpp>

#include <polyfem/utils/StringUtils.hpp>
#include <polyfem/utils/par_for.hpp>
#include <polyfem/utils/Logger.hpp>

#include <polyfem/optimization/Optimizations.hpp>
#include <polyfem/optimization/AdjointTools.hpp>
#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/AdjointNLProblem.hpp>
#include <polyfem/optimization/BuildFromJson.hpp>
#include <polyfem/optimization/NodeSelectionUtils.hpp>
#include <polyfem/optimization/var2sims/VariableToSimulationGroup.hpp>
#include <polyfem/optimization/var2sims/ShapeVariableToSimulation.hpp>

#include <polyfem/io/MshWriter.hpp>
#include <polyfem/mesh/MMGRemesh.hpp>

#include <polysolve/nonlinear/Solver.hpp>

#include <ipc/utils/logger.hpp>

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/ostream_sink.h>

#include <Eigen/Core>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <regex>
#include <set>
#include <string>
#include <vector>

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
		 {spdlog::level::level_enum::err, 4},
		 {spdlog::level::level_enum::critical, 5},
		 {spdlog::level::level_enum::off, 6}})
}

namespace polyfem
{
	namespace
	{
		bool is_failed_status(const polysolve::nonlinear::Status status)
		{
			using Status = polysolve::nonlinear::Status;
			return status == Status::NanEncountered
				   || status == Status::NotDescentDirection
				   || status == Status::LineSearchFailed
				   || status == Status::UpdateDirectionFailed
				   || status == Status::NotStarted
				   || status == Status::Continue;
		}

		std::string parse_remeshing_trigger(const json &args)
		{
			const json &remeshing = args["remeshing"];
			if (remeshing.is_null())
				return "none";

			const json &trigger = remeshing["trigger"];
			if (trigger.is_null())
				return "none";

			const bool periodic = trigger.contains("periodic") && trigger["periodic"].is_object();
			const bool scaled_jacobian = trigger.contains("scaled_jacobian") && trigger["scaled_jacobian"].is_object();
			if (periodic && scaled_jacobian)
				return "multiple";
			if (periodic)
				return "periodic";
			if (scaled_jacobian)
				return "scaled_jacobian";
			return "none";
		}

		std::vector<json> load_state_jsons(
			const io::ResourceIO &resources,
			const json &args,
			std::vector<std::unique_ptr<const io::ResourceIO>> &state_resources)
		{
			std::vector<json> result;
			state_resources.clear();
			for (int i = 0; i < args.size(); ++i)
			{
				const std::string path = args[i]["path"].get<std::string>();
				if (!resources.exists(path))
					log_and_throw_adjoint_error("Can't find json for varform::DifferentiableVarForm {}", i);
				result.push_back(json::parse(resources.read_string(path)));
				const std::string parent = std::filesystem::path(path).parent_path().generic_string();
				state_resources.push_back(resources.with_root(parent));
			}
			return result;
		}

		/// @brief Whether a value of the input contains an expression of x, y or z.
		bool depends_on_position(const json &value)
		{
			static const std::regex coordinate("(^|[^A-Za-z0-9_.])[xyz]($|[^A-Za-z0-9_.])");
			if (value.is_string())
				return std::regex_search(value.get<std::string>(), coordinate);
			return value.is_structured() && std::any_of(value.begin(), value.end(), depends_on_position);
		}

		/// @brief Whether a variable of the input changes the given state.
		bool targets_state(const json &variable, const int state)
		{
			const std::vector<int> states = utils::json_as_array<int>(variable["state"]);
			return std::find(states.begin(), states.end(), state) != states.end();
		}

		void validate_remeshing_json(const json &args)
		{
			const std::string trigger = parse_remeshing_trigger(args);
			if (trigger == "multiple")
				log_and_throw_error("Optimization remeshing requires exactly one trigger: periodic or scaled_jacobian.");
			const json &remeshing = args["remeshing"];
			const int state = remeshing["state"];
			if (state >= args["states"].size())
				log_and_throw_error("Optimization remeshing state index {} is out of range.", state);

			for (const auto &variable : args["variable_to_simulation"])
			{
				if (!targets_state(variable, state))
					continue;

				const std::string type = variable["type"];
				if (type == "dirichlet-nodes")
					log_and_throw_error("Optimization remeshing changes mesh vertex numbering, which is not supported by variables of type dirichlet-nodes.");
				if (type == "elastic" || type == "initial")
				{
					const json &composition = variable["composition"];
					if (std::none_of(composition.begin(), composition.end(), [](const json &map) { return map["type"] == "per-body-to-per-elem" || map["type"] == "per-body-to-per-node"; }))
						log_and_throw_error(
							"Optimization remeshing changes the number of elements and nodes. The variable of type {} must have one value per body, use {} in its composition.",
							type, type == "elastic" ? "per-body-to-per-elem" : "per-body-to-per-node");
				}
				if (type != "shape")
					continue;
				if (variable["state"].is_array() && variable["state"].size() > 1)
					log_and_throw_error("Optimization remeshing changes the mesh of one state, but a shape variable is used for several states.");

				const json &selection = variable["active_geometry_nodes"];
				const bool selects_all_nodes = selection.is_array() && selection.empty();
				if (selects_all_nodes || selection.is_object())
					continue;

				log_and_throw_error(
					"Optimization remeshing changes mesh vertex numbering. "
					"Shape variable {} targeting state {} must use a geometry-based "
					"active_geometry_nodes selector (interior, boundary, or "
					"boundary_excluding_surface), or an empty selector for all nodes.",
					variable.value("name", "shape"), state);
			}
		}

		/// @brief Check the geometry that is remeshed. It is changed to a list if it is given as a single object.
		void validate_remeshing_geometry(json &state_args, const int geometry)
		{
			state_args["geometry"] = utils::json_as_array(state_args["geometry"]);
			const json &geometries = state_args["geometry"];
			if (geometry < 0 || geometry >= geometries.size())
				log_and_throw_error("Optimization remeshing geometry index {} is out of range.", geometry);
			if (geometries[geometry].value("is_obstacle", false))
				log_and_throw_error("Optimization remeshing geometry {} is an obstacle.", geometry);

			// The mesh of the state contains all geometries, they cannot be replaced one by one.
			for (int i = 0; i < geometries.size(); ++i)
				if (i != geometry && !geometries[i].value("is_obstacle", false) && geometries[i].value("enabled", true))
					log_and_throw_error("Optimization remeshing supports only one geometry that is not an obstacle.");
			if (geometries[geometry].value("type", "mesh") != "mesh")
				log_and_throw_error("Optimization remeshing geometry {} must be of type mesh.", geometry);
			for (const std::string key : {"volume_selection", "surface_selection", "curve_selection", "point_selection", "geometry_selection"})
				if (geometries[geometry].contains(key) && geometries[geometry][key].is_string())
					log_and_throw_error("Optimization remeshing does not support a file for {}, because it belongs to the original mesh.", key);
		}

		/// @brief Check that the new mesh gets the same ids as the original one. Ids of sides and points are not written to the new mesh.
		void validate_stored_ids(const mesh::Mesh &mesh, const json &geometry)
		{
			const auto has_selection = [&geometry](const std::string &key) {
				return utils::is_param_valid(geometry, key) && !(geometry[key].is_array() && geometry[key].empty());
			};
			for (const auto &[key, has_ids] : {std::make_pair("surface_selection", mesh.has_boundary_ids()), std::make_pair("point_selection", mesh.has_node_ids())})
				if (has_ids && !has_selection(key))
					log_and_throw_error("Optimization remeshing does not preserve the ids that are stored in the mesh file. Give a {} in the geometry.", key);
		}

		/// @brief Get the body id of the mesh. Remeshing does not preserve the interface between several bodies.
		int uniform_body_id(const mesh::Mesh &mesh)
		{
			const int body_id = mesh.get_body_id(0);
			for (int e = 1; e < mesh.n_elements(); ++e)
				if (mesh.get_body_id(e) != body_id)
					log_and_throw_error("Optimization remeshing supports only one volume id, but the mesh has the ids {} and {}.", body_id, mesh.get_body_id(e));
			return body_id;
		}

		/// @brief Find the blocks of parameters that are used by the shape variables of the given state, or of the other states.
		std::vector<bool> shape_parameter_blocks(const json &args, const std::vector<int> &variable_sizes, const int state, const bool other_states = false)
		{
			std::vector<bool> is_shape(variable_sizes.size(), false);
			for (const json &variable : args["variable_to_simulation"])
			{
				if (variable["type"] != "shape" || targets_state(variable, state) == other_states)
					continue;
				const json &composition = variable["composition"];
				const json slice = !composition.empty() && composition[0]["type"] == "slice" ? composition[0] : json();
				int offset = 0;
				for (int i = 0; i < variable_sizes.size(); ++i)
				{
					if (slice.is_null())
						is_shape[i] = true;
					else if (slice["from"] != -1)
						is_shape[i] = is_shape[i] || (slice["from"] < offset + variable_sizes[i] && slice["to"] > offset);
					else
						is_shape[i] = is_shape[i] || slice["parameter_index"] == i;
					offset += variable_sizes[i];
				}
			}
			return is_shape;
		}

		/// @brief Check the parameters of an optimization with remeshing. The blocks of the shape of the remeshed state get another size.
		void validate_remeshing_parameters(const json &args, const std::vector<int> &variable_sizes, const int state)
		{
			const std::vector<bool> is_shape_block = shape_parameter_blocks(args, variable_sizes, state);
			const std::vector<bool> is_other_shape_block = shape_parameter_blocks(args, variable_sizes, state, /*other_states=*/true);
			int shape_begin = -1; // start of the first block that gets another size
			int offset = 0;
			for (int i = 0; i < is_shape_block.size(); ++i)
			{
				if (is_shape_block[i])
				{
					const json &block = args["parameters"][i];
					if (!utils::is_param_valid(block, "number") || !block["number"].is_object() || block["initial"].is_number() || !block["initial"].empty())
						log_and_throw_error(
							"Optimization remeshing changes the number of vertices. The parameters {} belong to a shape variable: "
							"their number must be given by a volume or surface selection, without initial values.",
							i);
					if (is_other_shape_block[i])
						log_and_throw_error("Optimization remeshing changes the mesh of one state, but the parameters {} are also used for the shape of another simulation.", i);
					if (shape_begin < 0)
						shape_begin = offset;
				}
				offset += variable_sizes[i];
			}
			if (shape_begin < 0)
				return;

			const auto is_moved = [&](const json &maps) {
				// The maps after a slice only get the selected parameters.
				const auto slice = std::find_if(maps.begin(), maps.end(), [](const json &map) { return map["type"] == "slice"; });
				return slice != maps.end() && (*slice)["from"] != -1 && ((*slice)["to"] > shape_begin || (*slice)["last"] != -1);
			};
			for (const json &variable : args["variable_to_simulation"])
				if (is_moved(variable["composition"]))
					log_and_throw_error(
						"Optimization remeshing changes the number of parameters of the shape. The slice of the variable of type {} is given with from, to or last, "
						"which are not valid for the new number. Use parameter_index.",
						variable["type"].get<std::string>());

			const std::function<void(const json &)> check_objectives = [&](const json &objective) {
				if (objective.is_object() && objective.contains("parametrization") && is_moved(objective["parametrization"]))
					log_and_throw_error(
						"Optimization remeshing changes the number of parameters of the shape. A slice in the parametrization of the objective {} "
						"must select parameters in front of those of the shape, without last.",
						objective["type"].get<std::string>());
				if (objective.is_structured())
					for (const json &value : objective)
						check_objectives(value);
			};
			check_objectives(args["functionals"]);
			check_objectives(args["stopping_conditions"]);
		}

		/// @brief Compute minimal scaled jacobian determinant.
		double minimum_scaled_jacobian(
			const Eigen::MatrixXd &vertices,
			const Eigen::MatrixXi &elements)
		{
			Eigen::VectorXd quality;
			solver::AdjointTools::scaled_jacobian(vertices, elements, quality);
			return quality.minCoeff();
		}

		/// @brief Compute minimal scaled jacobian determinant.
		double minimum_scaled_jacobian(const varform::DifferentiableVarForm &varform)
		{
			Eigen::MatrixXd vertices;
			Eigen::MatrixXi elements;
			varform.get_vertices(vertices);
			varform.get_elements(elements);
			return minimum_scaled_jacobian(vertices, elements);
		}

		/// @brief Remesh and write result to file.
		/// @param opt_state Optimization state.
		/// @param state Forward simulation state.
		/// @param path Output path.
		/// @param quality_threshold Optional scaled jacobian mesh quality check.
		bool remesh_and_write(
			const OptState &opt_state,
			const int state,
			const std::filesystem::path &path,
			const std::optional<double> quality_threshold)
		{
			Eigen::MatrixXd vertices;
			Eigen::MatrixXi elements;
			opt_state.varforms[state]->get_vertices(vertices);
			opt_state.varforms[state]->get_elements(elements);

			mesh::MmgOptions options;
			options.optim = true;
			// The distance to the input boundary is a length: scale it with the mesh.
			options.hausd *= (vertices.colwise().maxCoeff() - vertices.colwise().minCoeff()).norm();

			Eigen::MatrixXd remeshed_vertices;
			Eigen::MatrixXi remeshed_boundary;
			Eigen::MatrixXi remeshed_elements;
			bool has_shape_variable = false;
			for (const auto &var2sim : opt_state.variable_to_simulations.data)
			{
				const auto shape_v2s = std::dynamic_pointer_cast<solver::ShapeVariableToSimulation>(var2sim);
				if (!shape_v2s || !shape_v2s->affects_varform(*opt_state.varforms[state]))
					continue;
				has_shape_variable = true;

				for (int other_state = 0; other_state < opt_state.varforms.size(); ++other_state)
				{
					if (other_state != state
						&& shape_v2s->affects_varform(*opt_state.varforms[other_state]))
					{
						log_and_throw_error(
							"Optimization remeshing cannot remesh state {} while its shape variable also affects state {}. This is not supported currently.",
							state, other_state);
					}
				}
			}
			if (!has_shape_variable)
			{
				logger().error("Can not remesh state {} because it's not affected by shape variables. No reason to remesh if you are not doing shape optimization.", state);
				return false;
			}

			const mesh::Mesh &mesh = opt_state.varforms[state]->get_mesh();
			bool success = false;
			if (mesh.dimension() == 2)
			{
				success = mesh::remesh_2d(
					vertices, elements, remeshed_vertices, remeshed_elements,
					options);
			}
			else
			{
				success = mesh::remesh_3d(
					vertices, elements, remeshed_vertices, remeshed_boundary,
					remeshed_elements, options);
			}
			if (!success)
			{
				return false;
			}

			const double input_quality = minimum_scaled_jacobian(vertices, elements);
			const double output_quality = minimum_scaled_jacobian(remeshed_vertices, remeshed_elements);
			logger().info(
				"Optimization remeshing minimum scaled Jacobian: {} -> {}.",
				input_quality, output_quality);
			// If trigger mode is scaled jacobian, check quality immediately after remeshing.
			if (quality_threshold.has_value() && output_quality <= *quality_threshold)
			{
				log_and_throw_error(
					"MMG remeshing failed to satisfy minimum scaled Jacobian threshold: "
					"input={}, output={}, required > {}. This is because MMG use a different convergence criteria, please switch remeshing trigger to periodic.",
					input_quality, output_quality, *quality_threshold);
			}

			io::MshWriter::write(
				path.string(), remeshed_vertices, remeshed_elements,
				std::vector<int>(remeshed_elements.rows(), uniform_body_id(mesh)),
				mesh.is_volume(), /*binary=*/true);
			return true;
		}
	} // namespace

	OptState::~OptState()
	{
	}

	OptState::OptState() = default;

	int OptState::run(json input_args, const bool strict_validation)
	{
		std::filesystem::path root = std::filesystem::current_path();
		if (utils::is_param_valid(input_args, "root_path"))
			root = input_args["root_path"].get<std::string>();
		resources_ = std::make_unique<io::FileSystemIO>(root);
		return run(std::move(input_args), *resources_, strict_validation);
	}

	int OptState::run(
		json input_args,
		const io::ResourceIO &resources,
		const bool strict_validation)
	{
		resources_ = resources.with_root("");
		input_args = solver::AdjointOptUtils::apply_opt_json_spec(input_args, strict_validation);

		std::string mode = parse_remeshing_trigger(input_args);
		bool remeshing_enabled = mode != "none";
		if (remeshing_enabled)
			validate_remeshing_json(input_args);

		std::filesystem::path output_root = input_args["output"]["directory"].get<std::string>();
		if (!output_root.is_absolute())
			output_root = resources_->host_directory() / output_root;
		int max_restarts = remeshing_enabled
							   ? input_args["remeshing"]["max_restarts"].get<int>()
							   : 0;
		state_args = load_state_jsons(*resources_, input_args["states"], state_resources);

		int state = 0;
		int geometry = 0;
		if (remeshing_enabled)
		{
			state = input_args["remeshing"]["state"].get<int>();
			geometry = input_args["remeshing"]["geometry"].get<int>();
			validate_remeshing_geometry(state_args[state], geometry);
		}

		int remesh_count = 0;
		while (true)
		{
			remeshing_requested_ = false;
			append_to_log_ = remesh_count > 0;

			// Each remeshing round use a unique output directory.
			json round_args = input_args;
			if (remeshing_enabled)
			{
				const std::filesystem::path round_dir = output_root / fmt::format("remesh_round_{:d}", remesh_count);
				round_args["output"]["directory"] = round_dir.string();
				state_args[state]["output"]["directory"] = round_dir.string();
				// No restart is left, solve until convergence.
				if (remesh_count >= max_restarts)
					round_args["remeshing"] = nullptr;
			}

			init(round_args, *resources_, strict_validation);
			create_varforms(args["solver"]["max_threads"].get<int>());
			init_variables();
			create_problem();

			if (remeshing_enabled)
			{
				validate_stored_ids(varforms[state]->get_mesh(), state_args[state]["geometry"][geometry]);
				uniform_body_id(varforms[state]->get_mesh());
				if (args["parameters"].is_array())
					validate_remeshing_parameters(args, variable_sizes, state);
			}

			Eigen::VectorXd x;
			initial_guess(x);
			// Dry run mode. Compute objective and exit immediately.
			if (args["compute_objective"].get<bool>())
			{
				logger().info("Objective is {}", eval(x));
				return EXIT_SUCCESS;
			}

			const polysolve::nonlinear::Status status = solve(x);
			if (is_failed_status(status))
			{
				logger().error("Optimization failed: {}.", polysolve::nonlinear::status_message(status));
				return EXIT_FAILURE;
			}
			if (!remeshing_requested_)
			{
				return EXIT_SUCCESS;
			}
			const std::filesystem::path round_dir = output_root / fmt::format("remesh_round_{:d}", remesh_count);
			const std::filesystem::path remeshed_path = std::filesystem::absolute(round_dir / "remeshed.msh");
			const std::optional<double> quality_threshold = mode == "scaled_jacobian"
																? std::optional<double>(args["remeshing"]["trigger"]["scaled_jacobian"]["quality_threshold"].get<double>())
																: std::nullopt;
			if (!remesh_and_write(
					*this, state, remeshed_path, quality_threshold))
			{
				logger().error("MMG failed to produce a valid optimization restart mesh.");
				return EXIT_FAILURE;
			}

			json &remeshed_geometry = state_args[state]["geometry"][geometry];
			varform::DifferentiableVarForm::set_generated_mesh(remeshed_geometry, remeshed_path.string());
			// The new file does not contain the body id.
			remeshed_geometry["volume_selection"] = uniform_body_id(varforms[state]->get_mesh());

			// The new mesh continues the shape, the other parameters continue from their current values.
			{
				const std::vector<bool> is_shape_block = shape_parameter_blocks(args, variable_sizes, state);
				if (!input_args["parameters"].is_array() && !is_shape_block[0])
					input_args["parameters"] = json::array({json::object()});
				int offset = 0;
				for (int i = 0; i < variable_sizes.size(); ++i)
				{
					if (!is_shape_block[i])
						input_args["parameters"][i] = {
							{"number", variable_sizes[i]},
							{"initial", std::vector<double>(x.data() + offset, x.data() + offset + variable_sizes[i])}};
					offset += variable_sizes[i];
				}
			}
			logger().info("Restarting optimization from remeshed mesh {}.", remeshed_path.string());
			++remesh_count;
		}
	}

	void OptState::init_logger(
		const std::string &log_file,
		const spdlog::level::level_enum log_level,
		const spdlog::level::level_enum file_log_level,
		const bool is_quiet)
	{
		std::vector<spdlog::sink_ptr> sinks;
		console_sink_ = nullptr;
		file_sink_ = nullptr;
		file_flusher_ = nullptr;

		if (!is_quiet)
		{
			console_sink_ = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
			sinks.emplace_back(console_sink_);
		}

		if (!log_file.empty())
		{
			file_sink_ = std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_file, /*truncate=*/!append_to_log_);
			// Set the file sink separately from the console so it can save all messages
			file_sink_->set_level(file_log_level);
			sinks.push_back(file_sink_);
			// spdlog::flush_every only reaches registered loggers, which ours is not.
			file_flusher_ = std::make_unique<spdlog::details::periodic_worker>(
				[sink = file_sink_] { sink->flush(); }, std::chrono::seconds(3));
		}

		init_logger(sinks, log_level);
	}

	void OptState::init_logger(std::ostream &os, const spdlog::level::level_enum log_level)
	{
		std::vector<spdlog::sink_ptr> sinks;
		console_sink_ = nullptr;
		file_sink_ = nullptr;
		file_flusher_ = nullptr;
		sinks.emplace_back(std::make_shared<spdlog::sinks::ostream_sink_mt>(os, false));
		init_logger(sinks, log_level);
	}

	void OptState::init_logger(
		const std::vector<spdlog::sink_ptr> &sinks,
		const spdlog::level::level_enum log_level)
	{
		set_adjoint_logger(std::make_shared<spdlog::logger>("adjoint-polyfem", sinks.begin(), sinks.end()));
		// The simulations write to the same log.
		set_logger(std::make_shared<spdlog::logger>("polyfem", sinks.begin(), sinks.end()));
		ipc::set_logger(std::make_shared<spdlog::logger>("ipctk", sinks.begin(), sinks.end()));

		for (spdlog::logger *l : {&adjoint_logger(), &logger(), &ipc::logger()})
		{
			// Set the logger at the lowest level, so all messages are passed to the sinks
			l->set_level(spdlog::level::trace);
			// An error often ends the program: write it to the log file right away.
			l->flush_on(spdlog::level::err);
		}
		set_log_level(log_level);
	}

	void OptState::set_log_level(const spdlog::level::level_enum log_level)
	{
		spdlog::set_level(log_level);
		if (console_sink_)
			console_sink_->set_level(log_level);
		else if (!file_sink_) // the file has its own level
			for (spdlog::logger *l : {&adjoint_logger(), &logger(), &ipc::logger()})
				l->set_level(log_level);
	}

	void OptState::init(const json &p_args_in, const bool strict_validation)
	{
		std::filesystem::path root = std::filesystem::current_path();
		if (utils::is_param_valid(p_args_in, "root_path"))
			root = p_args_in["root_path"].get<std::string>();
		resources_ = std::make_unique<io::FileSystemIO>(root);
		init(p_args_in, *resources_, strict_validation);
	}

	void OptState::init(
		const json &p_args_in,
		const io::ResourceIO &resources,
		const bool strict_validation)
	{
		resources_ = resources.with_root("");
		strict_validation_ = strict_validation;
		json args_in = p_args_in; // mutable copy
		args = solver::AdjointOptUtils::apply_opt_json_spec(args_in, strict_validation);

		// Save output directory and resolve output paths dynamically
		std::filesystem::path output_path = args["output"]["directory"].get<std::string>();
		if (!output_path.is_absolute())
			output_path = resources_->host_directory() / output_path;
		const std::string output_dir = output_path.lexically_normal().string();
		if (!output_dir.empty())
		{
			std::filesystem::create_directories(output_dir);
		}
		this->output_dir = output_dir;

		std::string out_path_log = args["output"]["log"]["path"];
		if (!out_path_log.empty())
		{
			out_path_log = (std::filesystem::path(out_path_log).is_absolute()
								? std::filesystem::path(out_path_log)
								: std::filesystem::path(output_dir) / out_path_log)
							   .lexically_normal()
							   .string();
		}

		init_logger(
			out_path_log,
			args["output"]["log"]["level"],
			args["output"]["log"]["file_level"],
			args["output"]["log"]["quiet"]);

		adjoint_logger().info("Saving adjoint output to {}", output_dir);

		const int thread_in = args["solver"]["max_threads"];
		utils::NThread::get().set_num_threads(thread_in);
	}

	void OptState::create_varforms(const int max_threads)
	{
		if (state_args.empty())
			state_args = load_state_jsons(*resources_, args["states"], state_resources);

		size_t threads = max_threads <= 0
							 ? std::numeric_limits<unsigned int>::max()
							 : max_threads;
		varforms.clear();
		for (int i = 0; i < state_args.size(); ++i)
		{
			json cur_args = state_args[i];
			// The simulations fall back to an available linear solver if the optimization does.
			if (args["solver"]["linear"]["enable_overwrite_solver"].get<bool>())
				cur_args["/solver/linear/enable_overwrite_solver"_json_pointer] = true;
			varforms.push_back(from_json::build_differentiable_varform(cur_args, *state_resources.at(i), threads));
		}

		diff_caches.resize(varforms.size());
		for (auto &diff_cache : diff_caches)
		{
			diff_cache = std::make_shared<DiffCache>();
		}

		check_unsupported();
	}

	void OptState::check_unsupported() const
	{
		for (int i = 0; i < varforms.size(); ++i)
		{
			const varform::DifferentiableVarForm &varform = *varforms[i];
			if (!varform.solve_data())
			{
				log_and_throw_adjoint_error(
					"varform::DifferentiableVarForm {} ({}) does not expose solve data required by optimization.",
					i, varform.name());
			}

			const json &state = varform.get_args();

			// The adjoint is only solved if a variable changes this state or one that it gets its initial guess from.
			const json &variables = args["variable_to_simulation"];
			bool needs_adjoint = false;
			for (int source = i, n = 0; source >= 0 && source < varforms.size() && n < varforms.size(); source = args["states"][source]["initial_guess"].get<int>(), ++n)
				needs_adjoint = needs_adjoint || std::any_of(variables.begin(), variables.end(), [source](const json &variable) { return targets_state(variable, source); });

			// No quasistatic support: the adjoint of time dependent problems contains the inertia.
			if (needs_adjoint && varform.get_problem().is_time_dependent() && state["time"]["quasistatic"].get<bool>())
			{
				log_and_throw_adjoint_error(
					"varform::DifferentiableVarForm {}: quasistatic problems (time/quasistatic) are not supported in optimization.", i);
			}

			// No transient linear support.
			if (varform.get_problem().is_time_dependent() && varform.is_problem_linear())
			{
				log_and_throw_adjoint_error(
					"varform::DifferentiableVarForm {}: transient linear problem is not supported in optimization.", i);
			}

			if (varform.is_contact_enabled())
			{
				if (needs_adjoint && state["contact"]["use_esp_formulation"].get<bool>())
				{
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: the contact formulation of contact/use_esp_formulation is not supported in optimization.", i);
				}

				// No friction with GCP contact.
				if (needs_adjoint && state["contact"]["use_gcp_formulation"].get<bool>() && state["contact"]["friction_coefficient"] != 0)
				{
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: friction (contact/friction_coefficient) with contact/use_gcp_formulation is not supported in optimization. Use contact/use_convergent_formulation.", i);
				}

				// No non-convergent contact formulation support.
				if (!varform.get_args()["contact"]["use_gcp_formulation"].get<bool>()
					&& !varform.get_args()["contact"]["use_convergent_formulation"].get<bool>())
				{
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: non-convergent contact formulation is not supported in optimization.", i);
				}

				// No non-const barrier stiffness support.
				if (varform.get_args()["/solver/contact/barrier_stiffness"_json_pointer].is_string())
				{
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: only constant barrier stiffness is supported in optimization.", i);
				}
			}

			// Only the adjoint of static homogenization eliminates the constrained degrees of freedom.
			const json &zero_mean = state["constraints"]["zero_mean"];
			if (needs_adjoint && (!varform.is_homogenization() || varform.get_problem().is_time_dependent()) && (!state["constraints"]["hard"].empty() || (zero_mean.is_array() ? !zero_mean.empty() : zero_mean.get<bool>())))
			{
				log_and_throw_adjoint_error(
					"varform::DifferentiableVarForm {}: constraints/hard and constraints/zero_mean are not supported in optimization. Use boundary conditions or constraints/soft.", i);
			}

			if (needs_adjoint && varform.has_periodic_boundary() && !varform.is_homogenization())
			{
				log_and_throw_adjoint_error(
					"varform::DifferentiableVarForm {}: boundary_conditions/periodic is supported in optimization only with constraints/macro_displacement_gradient.", i);
			}

			// The Rayleigh damping depends on the previous solution.
			if (needs_adjoint && varform.get_problem().is_time_dependent() && !state["solver"]["rayleigh_damping"].empty())
			{
				log_and_throw_adjoint_error(
					"varform::DifferentiableVarForm {}: solver/rayleigh_damping is not supported in optimization. Use the material parameters psi and phi.", i);
			}

			// No high order geometric basis support.
			for (const auto &element_bases : varform.primary_space().geometry_basis_list())
			{
				for (const auto &basis : element_bases.bases)
				{
					if (basis.order() > 1)
					{
						log_and_throw_adjoint_error(
							"varform::DifferentiableVarForm {}: high-order geometry basis is not supported in optimization.", i);
					}
				}
			}
		}
	}

	void OptState::check_unsupported_variables() const
	{
		for (int i = 0; i < varforms.size(); ++i)
		{
			const varform::DifferentiableVarForm &varform = *varforms[i];
			const json &state = varform.get_args();
			const bool is_static_homogenization = varform.is_homogenization() && !varform.get_problem().is_time_dependent();

			std::set<int> moved_vertices;
			for (const auto &variable : variable_to_simulations.data)
			{
				if (!variable->affects_varform(varform))
					continue;

				if (variable->parameter_type() == solver::ParameterType::FrictionCoefficient && state["contact"]["use_gcp_formulation"].get<bool>())
				{
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: the friction coefficient cannot be optimized with contact/use_gcp_formulation. Use contact/use_convergent_formulation.", i);
				}

				// The adjoint of static homogenization has reduced unknowns, only the shape variables expand them.
				if (is_static_homogenization && variable->parameter_type() != solver::ParameterType::Shape && variable->parameter_type() != solver::ParameterType::PeriodicShape)
				{
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: {} variables are not supported with constraints/macro_displacement_gradient. Only the shape can be optimized.", i, variable->name());
				}

				if (const auto *shape = dynamic_cast<const solver::ShapeVariableToSimulation *>(variable.get()))
				{
					// The constraints act on the displacement without its macroscopic part, which changes when a vertex moves. Only periodic-shape has this term.
					if (is_static_homogenization && !state["constraints"]["hard"].empty())
					{
						log_and_throw_adjoint_error(
							"varform::DifferentiableVarForm {}: constraints/hard is not supported with constraints/macro_displacement_gradient and shape variables. Use a periodic-shape variable or constraints/zero_mean.", i);
					}
					moved_vertices.insert(shape->active_geometry_nodes().begin(), shape->active_geometry_nodes().end());
				}
				else if (variable->parameter_type() == solver::ParameterType::PeriodicShape)
				{
					for (int v = 0; v < varform.get_mesh().n_vertices(); ++v)
						moved_vertices.insert(v);
				}
			}
			if (moved_vertices.empty())
				continue;

			// The weights of the zero mean constraint depend on the shape. This only has no effect on the derivative if the constraint has no
			// force, that is, if nothing else holds or loads the periodic cell.
			const json &zero_mean = state["constraints"]["zero_mean"];
			if (is_static_homogenization && (zero_mean.is_array() ? !zero_mean.empty() : zero_mean.get<bool>()))
			{
				bool has_other = !state["constraints"]["hard"].empty() || !state["constraints"]["soft"].empty() || varform.get_obstacle().n_vertices() > 0;
				for (const auto &[key, value] : state["boundary_conditions"].items())
					has_other = has_other || (key != "periodic" && !value.empty() && value != "");
				if (has_other)
				{
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: constraints/zero_mean is only supported in the shape optimization of a periodic cell without obstacles, "
						"other constraints and boundary_conditions other than periodic. Remove the translations with a Dirichlet condition instead.",
						i);
				}
			}

			// The shape derivative of a static problem has no term for forces that depend on the displacement along the surface.
			if (!varform.get_problem().is_time_dependent() && varform.is_contact_enabled())
			{
				const json &contact = state["contact"];
				if (contact["friction_coefficient"] != 0)
				{
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: friction (contact/friction_coefficient) is not supported in the shape optimization of a static problem.", i);
				}
				if (contact["adhesion"]["adhesion_enabled"].get<bool>() && contact["adhesion"]["tangential_adhesion_coefficient"] != 0)
				{
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: contact/adhesion/tangential_adhesion_coefficient is not supported in the shape optimization of a static problem.", i);
				}
			}

			std::set<int> moved_bodies;
			for (int e = 0; e < varform.get_mesh().n_elements(); ++e)
			{
				const std::vector<int> vertices = varform.get_mesh().element_vertices(e);
				if (std::any_of(vertices.begin(), vertices.end(), [&](const int v) { return moved_vertices.count(v) > 0; }))
					moved_bodies.insert(varform.get_mesh().get_body_id(e));
			}

			// The shape derivative has no term for values that change when a vertex moves.
			for (const std::string key : {"/materials", "/initial_conditions/solution", "/initial_conditions/velocity", "/initial_conditions/acceleration", "/boundary_conditions/rhs"})
			{
				const json::json_pointer pointer(key);
				if (!state.contains(pointer))
					continue;
				// A single material is used for all bodies, and a projection of the initial values couples them.
				const bool for_all_bodies = (key == "/materials" && !state[pointer].is_array())
											|| (key.rfind("/initial_conditions", 0) == 0 && state["space"]["advanced"]["bc_method"] != "sample");
				for (const json &entry : utils::json_as_array(state[pointer]))
				{
					if (!depends_on_position(entry))
						continue;
					// Entries without an id, or with a negative one, are used for all bodies.
					if (!for_all_bodies && entry.is_object() && entry.contains("id"))
					{
						const std::vector<int> ids = utils::json_as_array<int>(entry["id"]);
						if (std::none_of(ids.begin(), ids.end(), [&](const int id) { return id < 0 || moved_bodies.count(id) > 0; }))
							continue;
					}
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: values of {} that depend on x, y or z are not supported in shape optimization if a vertex of their body moves. "
						"Exclude the vertices with active_geometry_nodes.",
						i, key.substr(1));
				}
			}

			const json &boundary_conditions = state["boundary_conditions"];
			for (const std::string key : {"dirichlet_boundary", "neumann_boundary", "normal_aligned_neumann_boundary", "pressure_boundary", "pressure_cavity"})
			{
				if (!boundary_conditions.contains(key))
					continue;
				for (const json &condition : utils::json_as_array(boundary_conditions[key]))
				{
					if (!condition.is_object() || (key != "pressure_cavity" && !depends_on_position(condition["value"])))
						continue;

					// An empty selection contains all sides.
					const std::vector<int> selection = condition["id"] == "all" ? std::vector<int>{} : utils::json_as_array<int>(condition["id"]);
					const Eigen::VectorXi vertices = select_boundary_nodes(varform, selection);
					if (std::none_of(vertices.begin(), vertices.end(), [&](const int v) { return moved_vertices.count(v) > 0; }))
						continue;

					if (key == "pressure_cavity")
					{
						log_and_throw_adjoint_error(
							"varform::DifferentiableVarForm {}: the vertices of the pressure_cavity {} cannot be moved in shape optimization. Exclude them with active_geometry_nodes.", i, condition["id"].dump());
					}
					log_and_throw_adjoint_error(
						"varform::DifferentiableVarForm {}: the values of the {} {} depend on x, y or z, its vertices cannot be moved in shape optimization. Exclude them with active_geometry_nodes.", i, key, condition["id"].dump());
				}
			}
		}
	}

	void OptState::init_variables()
	{
		std::vector<std::reference_wrapper<const io::ResourceIO>> resource_refs;
		resource_refs.reserve(state_resources.size());
		for (const auto &resources : state_resources)
			resource_refs.emplace_back(*resources);

		const json &parameters = args["parameters"];
		bool is_auto = parameters.is_string() && parameters.get<std::string>() == "auto";

		// Auto mode.
		// In auto mode optimization parameters dof is inferred. No need to parse json.
		if (is_auto)
		{
			if (args["variable_to_simulation"].size() != 1)
			{
				log_and_throw_adjoint_error(
					"Auto parameters are only supported with a single variable to simulation.");
			}

			for (auto &composition : utils::json_as_array(args["variable_to_simulation"][0]["composition"]))
			{
				if (composition["type"].get<std::string>() == "slice")
				{
					log_and_throw_adjoint_error("Auto parameters do not support slice maps in composition.");
				}
			}

			variable_to_simulations = from_json::build_variable_to_simulation_group(args["variable_to_simulation"], varforms, diff_caches, {}, resource_refs);

			ndof = variable_to_simulations.data[0]->inverse_dof();
			variable_sizes = {ndof};

			return;
		}

		// Manual mode.
		// We need to parse optimization parameter blocks to load dof first.
		variable_sizes.clear();
		ndof = 0;
		for (const auto &arg : args["parameters"])
		{
			int size = solver::AdjointOptUtils::compute_variable_size(arg, varforms);
			ndof += size;
			variable_sizes.push_back(size);
		}

		/* variable to simulations */
		variable_to_simulations = from_json::build_variable_to_simulation_group(
			args["variable_to_simulation"], varforms, diff_caches, variable_sizes, resource_refs);

		// Verify varaible dof.
		for (int i = 0; i < variable_to_simulations.data.size(); ++i)
		{
			auto &var2sim = variable_to_simulations.data[i];
			int inv_dof = var2sim->inverse_dof();
			if (inv_dof != ndof)
			{
				log_and_throw_adjoint_error(
					"VariableToSimulation {} (type {}) expects {} DOF, but parameters define {} DOF.",
					i, var2sim->name(), inv_dof, ndof);
			}
		}
	}

	void OptState::create_problem()
	{
		check_unsupported_variables();

		std::vector<std::reference_wrapper<const io::ResourceIO>> resource_refs;
		resource_refs.reserve(state_resources.size());
		for (const auto &resources : state_resources)
			resource_refs.emplace_back(*resources);

		/* forms */
		std::shared_ptr<solver::AdjointForm> obj = from_json::build_form(
			args["functionals"], variable_to_simulations, varforms, diff_caches, resource_refs);

		/* stopping conditions */
		std::vector<std::shared_ptr<solver::AdjointForm>> stopping_conditions;
		for (const auto &arg : args["stopping_conditions"])
			stopping_conditions.push_back(
				from_json::build_form(arg, variable_to_simulations, varforms, diff_caches, resource_refs));

		std::function<bool()> remeshing_trigger;
		const std::string mode = parse_remeshing_trigger(args);
		if (mode == "periodic")
		{
			int period = args["remeshing"]["trigger"]["periodic"]["period"];
			// this capture is for remeshing_requested_ specifically.
			remeshing_trigger = [this, period, iter = 0]() mutable {
				++iter;
				remeshing_requested_ = (iter % period) == 0;
				if (remeshing_requested_)
					adjoint_logger().debug(
						"Periodic optimization remeshing triggered after {} accepted iteration(s).", iter);
				return remeshing_requested_;
			};
		}
		else if (mode == "scaled_jacobian")
		{
			int state = args["remeshing"]["state"];
			double threshold = args["remeshing"]["trigger"]["scaled_jacobian"]["quality_threshold"];
			auto varform = varforms[state];
			// this capture is for remeshing_requested_ specifically.
			remeshing_trigger = [this, varform, threshold]() {
				double quality = minimum_scaled_jacobian(*varform);
				adjoint_logger().debug(
					"Minimum scaled Jacobian: {} (remesh threshold: {}).",
					quality, threshold);
				remeshing_requested_ = quality <= threshold;
				return remeshing_requested_;
			};
		}

		nl_problem = std::make_unique<solver::AdjointNLProblem>(
			obj, stopping_conditions, variable_to_simulations, varforms, diff_caches,
			args, std::move(remeshing_trigger));
	}

	void OptState::initial_guess(Eigen::VectorXd &x)
	{
		x = solver::AdjointOptUtils::inverse_evaluation(args["parameters"], ndof, variable_sizes, variable_to_simulations);

		variable_to_simulations.update(x);
	}

	double OptState::eval(Eigen::VectorXd &x) const
	{
		nl_problem->solution_changed(x);
		return nl_problem->value(x);
	}

	polysolve::nonlinear::Status OptState::solve(Eigen::VectorXd &x)
	{
		auto nl_solver = solver::AdjointOptUtils::make_nl_solver(
			args["solver"]["nonlinear"],
			args["solver"]["linear"],
			args["solver"]["advanced"]["characteristic_length"],
			strict_validation_);
		nl_solver->minimize(*nl_problem, x);
		return nl_solver->status();
	}
} // namespace polyfem
