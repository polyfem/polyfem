#include <polyfem/State.hpp>

#include <polyfem/Units.hpp>
#include <polyfem/assembler/AssemblerUtils.hpp>

#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/io/Checkpoint.hpp>
#include <polyfem/mesh/GeometryLoader.hpp>
#include <polyfem/mesh/MeshLoader.hpp>
#include <polyfem/mesh/MeshReader.hpp>
#include <polyfem/mesh/mesh2D/Mesh2D.hpp>
#include <polyfem/mesh/mesh3D/Mesh3D.hpp>

#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/StringUtils.hpp>
#include <polyfem/utils/par_for.hpp>

#include <polyfem/varforms/VarForm.hpp>
#include <polyfem/varforms/VarFormFactory.hpp>

#include <jse/jse.h>
#include <polyfem/embedded_spec/polyfem.hpp>
#include <polyfem/embedded_spec/polyfem_dirichlet.hpp>

#include <polysolve/linear/Solver.hpp>

#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/ostream_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <ipc/utils/logger.hpp>

#include <igl/Timer.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>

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
	using namespace mesh;
	using namespace utils;

	namespace
	{
		/// Formulations whose linear systems are not positive definite
		bool has_indefinite_system(const json &args)
		{
			const json::json_pointer type(args.contains("/materials/0"_json_pointer) ? "/materials/0/type" : "/materials/type");
			if (!args.contains(type) || !args.at(type).is_string())
				return false;
			const std::string formulation = args.at(type);
			return formulation == "Stokes" || formulation == "NavierStokes" || formulation == "NavierStokesFSI"
				   || formulation == "Bilaplacian" || formulation == "IncompressibleLinearElasticity";
		}

		std::string formulation_from_args(const json &args)
		{
			if (!args.contains("materials") || args["materials"].is_null())
				return "";

			if (args["materials"].is_array())
			{
				std::string current;
				for (const auto &m : args["materials"])
				{
					const std::string tmp = m["type"];
					if (current.empty())
						current = tmp;
					else if (current != tmp)
					{
						if (assembler::AssemblerUtils::is_elastic_material(current)
							&& assembler::AssemblerUtils::is_elastic_material(tmp))
						{
							current = "MultiModels";
						}
						else
						{
							log_and_throw_error("The materials {} and {} cannot be combined, only elastic materials can be.", current, tmp);
						}
					}
				}

				return current;
			}

			return args["materials"].value("type", "");
		}

		std::string resolve_output_path(const std::string &output_dir, const std::string &path)
		{
			if (output_dir.empty() || path.empty() || std::filesystem::path(path).is_absolute())
				return path;
			return std::filesystem::weakly_canonical(std::filesystem::path(output_dir) / path).string();
		}

		bool contact_enabled(const json &args)
		{
			return args["contact"]["enabled"];
		}

		void check_dt(const double dt)
		{
			if (!(dt > 0))
				log_and_throw_error("The time step size must be positive (dt={}).", dt);
		}

		void init_time(json &args, Units &units)
		{
			if (!is_param_valid(args, "time"))
				return;

			const double t0 = Units::convert(args["time"]["t0"], units.time());
			double tend = 0;
			double dt = 0;
			int time_steps = 0;

			const int num_valid = is_param_valid(args["time"], "tend")
								  + is_param_valid(args["time"], "dt")
								  + is_param_valid(args["time"], "time_steps");
			if (num_valid < 2)
			{
				log_and_throw_error("Exactly two of (tend, dt, time_steps) must be specified");
			}
			else if (num_valid == 2)
			{
				if (is_param_valid(args["time"], "tend"))
				{
					tend = Units::convert(args["time"]["tend"], units.time());
					if (!(tend > t0))
						log_and_throw_error("The final time must be larger than the initial time (t0={}, tend={}).", t0, tend);
					if (is_param_valid(args["time"], "dt"))
					{
						dt = Units::convert(args["time"]["dt"], units.time());
						check_dt(dt);
						// The quotient of two decimal numbers can be a rounding error above an integer,
						// for example 0.07 / 0.01: that must not add a step.
						const double steps = (tend - t0) / dt;
						const double rounded_steps = std::max(1.0, std::ceil(steps - 1e-9 * std::max(1.0, steps)));
						if (rounded_steps > std::numeric_limits<int>::max())
							log_and_throw_error("Too many time steps ({}), increase dt.", rounded_steps);
						time_steps = int(rounded_steps);
					}
					else if (is_param_valid(args["time"], "time_steps"))
					{
						time_steps = args["time"]["time_steps"];
						if (time_steps <= 0)
							log_and_throw_error("A positive number of time steps is required to infer dt from tend.");
						dt = (tend - t0) / time_steps;
					}
					else
					{
						throw std::runtime_error("This code should be unreachable!");
					}
				}
				else if (is_param_valid(args["time"], "dt"))
				{
					assert(is_param_valid(args["time"], "time_steps"));

					dt = Units::convert(args["time"]["dt"], units.time());
					check_dt(dt);

					time_steps = args["time"]["time_steps"];
					// A completed checkpoint has a known dt and zero remaining steps.
					if (time_steps < 0)
						log_and_throw_error("The number of time steps cannot be negative.");

					tend = t0 + time_steps * dt;
				}
				else
				{
					throw std::runtime_error("This code should be unreachable!");
				}
			}
			else if (num_valid == 3)
			{
				tend = Units::convert(args["time"]["tend"], units.time());
				dt = Units::convert(args["time"]["dt"], units.time());
				time_steps = args["time"]["time_steps"];
				check_dt(dt);
				if (time_steps < 0)
					log_and_throw_error("The number of time steps cannot be negative.");

				if (std::abs(t0 + dt * time_steps - tend) > 1e-12)
					log_and_throw_error("Exactly two of (tend, dt, time_steps) must be specified");
			}

			args["time"]["t0"] = t0;
			args["time"]["tend"] = tend;
			args["time"]["dt"] = dt;
			args["time"]["time_steps"] = time_steps;

			units.characteristic_length() *= dt;

			logger().info("t0={}, dt={}, tend={}", t0, dt, tend);
		}

		void warn_conditions_ignored_by_preset(const json &args_in)
		{
			if (!is_param_valid(args_in, "preset_problem"))
				return;
			for (const std::string section : {"boundary_conditions", "initial_conditions"})
			{
				if (!is_param_valid(args_in, section))
					continue;
				for (const auto &[key, value] : args_in[section].items())
				{
					// These two are not part of the problem.
					if (key == "obstacle_displacements" || key == "periodic" || (value.is_array() && value.empty()))
						continue;
					logger().warn("{}.{} is not used by the problem, its values come from preset_problem.", section, key);
				}
			}
		}
	} // namespace

	State::State() = default;

	void State::init_logger(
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
			file_sink_ = std::make_shared<spdlog::sinks::basic_file_sink_mt>(log_file, /*truncate=*/true);
			file_sink_->set_level(file_log_level);
			sinks.push_back(file_sink_);
			// spdlog::flush_every only reaches registered loggers, which ours is not.
			file_flusher_ = std::make_unique<spdlog::details::periodic_worker>(
				[sink = file_sink_] { sink->flush(); }, std::chrono::seconds(3));
		}

		init_logger(sinks, log_level);
	}

	void State::init_logger(std::ostream &os, const spdlog::level::level_enum log_level)
	{
		std::vector<spdlog::sink_ptr> sinks;
		console_sink_ = nullptr;
		file_sink_ = nullptr;
		file_flusher_ = nullptr;
		sinks.emplace_back(std::make_shared<spdlog::sinks::ostream_sink_mt>(os, false));
		init_logger(sinks, log_level);
	}

	void State::init_logger(
		const std::vector<spdlog::sink_ptr> &sinks,
		const spdlog::level::level_enum log_level)
	{
		set_logger(std::make_shared<spdlog::logger>("polyfem", sinks.begin(), sinks.end()));

		ipc::set_logger(std::make_shared<spdlog::logger>("ipctk", sinks.begin(), sinks.end()));

		logger().set_level(spdlog::level::trace);
		ipc::logger().set_level(spdlog::level::trace);

		// An error often ends the program: write it to the log file right away.
		logger().flush_on(spdlog::level::err);
		ipc::logger().flush_on(spdlog::level::err);

		set_log_level(log_level);
	}

	void State::set_log_level(const spdlog::level::level_enum log_level)
	{
		spdlog::set_level(log_level);
		if (console_sink_)
		{
			console_sink_->set_level(log_level);
		}
		else if (!file_sink_) // the file has its own level
		{
			logger().set_level(log_level);
			ipc::logger().set_level(log_level);
		}
	}

	void State::init(
		const json &p_args_in,
		const bool strict_validation,
		const bool is_adjoint_optimization)
	{
		const io::FileSystemIO resources(std::filesystem::current_path());
		init(p_args_in, resources, strict_validation, is_adjoint_optimization);
	}

	void State::init(
		const json &p_args_in,
		const io::ResourceIO &resources,
		const bool strict_validation,
		const bool is_adjoint_optimization)
	{
		checkpoint_.reset();
		json args_in = p_args_in;
		const std::string resource_root = utils::is_param_valid(args_in, "root_path")
											  ? args_in["root_path"].get<std::string>()
											  : std::string();
		resources_ = resources.with_root(resource_root);
		args_in.erase("root_path");

		if (auto common_resources = apply_common_params(args_in, *resources_))
			resources_ = std::move(common_resources);
		const bool contact_dhat_was_explicit = args_in.contains("/contact/dhat"_json_pointer);

		json rules;
		jse::JSE jse;
		{
			jse.strict = strict_validation;
			rules = jse::embed::polyfem_spec::polyfem::spec();

			polysolve::linear::Solver::apply_default_solver(rules, "/solver/linear");
			polysolve::linear::Solver::apply_default_solver(rules, "/solver/adjoint_linear");
		}

		// The default solver can require a positive definite matrix
		if (has_indefinite_system(args_in) && !args_in.contains("/solver/linear/solver"_json_pointer))
			args_in["solver"]["linear"]["solver"] = {"Eigen::PardisoLU", "Eigen::UmfPackLU", "Eigen::SparseLU"};
		polysolve::linear::Solver::select_valid_solver(args_in["solver"]["linear"], logger());
		if (args_in["solver"]["adjoint_linear"].is_null())
			args_in["solver"]["adjoint_linear"] = args_in["solver"]["linear"];
		else
			polysolve::linear::Solver::select_valid_solver(args_in["solver"]["adjoint_linear"], logger());

		if (args_in.contains("/solver/nonlinear"_json_pointer))
		{
			if (args_in.contains("/solver/augmented_lagrangian/nonlinear"_json_pointer))
			{
				assert(args_in["solver"]["augmented_lagrangian"]["nonlinear"].is_object());
				json nonlinear = args_in["solver"]["nonlinear"];
				nonlinear.merge_patch(args_in["solver"]["augmented_lagrangian"]["nonlinear"]);
				args_in["solver"]["augmented_lagrangian"]["nonlinear"] = nonlinear;
			}
			else
			{
				args_in["solver"]["augmented_lagrangian"]["nonlinear"] = args_in["solver"]["nonlinear"];
			}
		}

		if (!jse.verify_json(args_in, rules))
		{
			// Without the strict validation, an input can match several variants of an object that
			// only differ by their keys.
			const std::string log = jse.log2str();
			jse.strict = true;
			if (!jse.verify_json(args_in, rules))
			{
				logger().error("invalid input json:\n{}", log);
				throw std::runtime_error("Invalid input json file");
			}
		}

		args = jse.inject_defaults(args_in, rules);

		expand_bc_sidecars(
			args, jse::embed::polyfem_dirichlet_spec::polyfem_dirichlet::spec(), *resources_, strict_validation);

		Units units;
		units.init(args["units"]);

		if (!args_in.contains("/space/advanced/bc_method"_json_pointer) && args["space"]["basis_type"] != "Lagrange")
		{
			logger().warn("Setting bc method to lsq for non-Lagrange basis");
			args["space"]["advanced"]["bc_method"] = "lsq";
		}

		const std::string configured_output_dir = args["output"]["directory"].get<std::string>();
		const std::string output_dir = configured_output_dir.empty()
										   ? std::string()
										   : (std::filesystem::path(configured_output_dir).is_absolute()
												  ? std::filesystem::path(configured_output_dir)
												  : resources_->host_directory() / configured_output_dir)
												 .lexically_normal()
												 .string();
		if (!output_dir.empty())
			std::filesystem::create_directories(output_dir);

		std::string out_path_log = args["output"]["log"]["path"];
		if (!out_path_log.empty())
			out_path_log = resolve_output_path(output_dir, out_path_log);

		// The simulations of an optimization write to the log of the optimization.
		if (!is_adjoint_optimization)
			init_logger(
				out_path_log,
				args["output"]["log"]["level"],
				args["output"]["log"]["file_level"],
				args["output"]["log"]["quiet"]);

		logger().info("Saving output to {}", output_dir);

		set_max_threads(args["solver"]["max_threads"]);

		warn_conditions_ignored_by_preset(args_in);

		contact_dhat_was_explicit_ = contact_dhat_was_explicit;
		is_adjoint_optimization_ = is_adjoint_optimization;
		output_dir_ = output_dir;
		formulation_args_ = nullptr;
		computed_time_keys_.clear();
		init_formulation();
	}

	json State::args_for_formulation() const
	{
		json result = args;
		json &contact = result["contact"];
		json &friction_iterations = result["solver"]["contact"]["friction_iterations"];
		if (contact_enabled(result))
		{
			if (friction_iterations == 0)
				contact["friction_coefficient"] = 0.0;
			else if (friction_iterations < 0)
				friction_iterations = std::numeric_limits<int>::max();
			if (contact["friction_coefficient"] == 0.0)
				friction_iterations = 0;
		}
		else
		{
			friction_iterations = 0;
			contact["friction_coefficient"] = 0;
			contact["periodic"] = false;
		}
		return result;
	}

	void State::init_formulation()
	{
		if (is_param_valid(args, "time"))
		{
			// Values that were computed from the others and not changed since then are computed again.
			for (const std::string &key : computed_time_keys_)
				if (args["time"].contains(key) && args["time"][key] == formulation_args_["time"][key])
					args["time"].erase(key);
			computed_time_keys_.clear();
			for (const std::string key : {"tend", "dt", "time_steps"})
				if (!is_param_valid(args["time"], key))
					computed_time_keys_.push_back(key);
		}
		Units units;
		units.init(args["units"]);
		init_time(args, units);

		if (contact_enabled(args) && args["solver"]["contact"]["friction_iterations"] == 0)
			logger().info("specified friction_iterations is 0; disabling friction");

		const std::string formulation = formulation_from_args(args);
		if (formulation.empty())
		{
			logger().error("specify some 'materials'");
			throw std::runtime_error("invalid input");
		}

		varform::VarFormFactory::check_options(formulation, args);
		json current_args = args_for_formulation();
		variational_formulation = varform::VarFormFactory::create(formulation, current_args, *resources_, is_adjoint_optimization_);
		if (!variational_formulation)
			throw std::runtime_error(
				"Unsupported configuration for formulation " + formulation + ": "
				+ varform::VarFormFactory::unsupported_reason(formulation, current_args, is_adjoint_optimization_) + ".");

		logger().info("Using variational formulation: {}", variational_formulation->name());
		// The activation distance was given by the user if it is not the default of the first initialization.
		if (!formulation_args_.is_null() && formulation_args_["contact"]["dhat"] != args["contact"]["dhat"])
			contact_dhat_was_explicit_ = true;
		current_args["contact"]["_dhat_was_explicit"] = contact_dhat_was_explicit_;
		variational_formulation->init(formulation, units, current_args, output_dir_);
		if (checkpoint_)
			variational_formulation->set_checkpoint_reader(checkpoint_->get());

		variational_formulation->validate_time_dependence();
		formulation_args_ = args;
	}

	void State::init(const io::CheckpointReader &checkpoint, const bool strict_validation)
	{
		init(checkpoint.config(), checkpoint, strict_validation);
	}

	void State::init(
		const json &continuation,
		const io::CheckpointReader &checkpoint,
		const bool strict_validation)
	{
		init(continuation, checkpoint.resources(), strict_validation, false);
		checkpoint_ = std::cref(checkpoint);
		variational_formulation->set_checkpoint_reader(checkpoint);
		if (checkpoint_->get().metadata().formulation != variational_formulation->name())
			log_and_throw_error(
				"Checkpoint formulation '{}' is incompatible with configured formulation '{}'.",
				checkpoint_->get().metadata().formulation, variational_formulation->name());
		if (std::abs(args["time"]["dt"].get<double>() - checkpoint_->get().metadata().dt) > 1e-12)
			log_and_throw_error("Checkpoint dt is incompatible with its continuation configuration.");
		if (std::abs(args["time"]["t0"].get<double>() - checkpoint_->get().metadata().time) > 1e-12)
			log_and_throw_error("Checkpoint time is incompatible with its continuation configuration.");
	}

	void State::set_max_threads(const int max_threads)
	{
		NThread::get().set_num_threads(max_threads);
	}

	void State::load_mesh(const bool non_conforming)
	{
		igl::Timer timer;
		timer.start();

		// The formulation contains the loads, the boundary values and the time settings.
		if (args != formulation_args_)
			init_formulation();

		logger().info("Loading mesh ...");
		assert(is_param_valid(args, "geometry"));
		Units units;
		units.init(args["units"]);
		mesh::GeometryLoader geometry_loader(units, *resources_);
		const auto obstacle_displacements = utils::json_as_array(args["boundary_conditions"]["obstacle_displacements"]);
		const auto dirichlet_conditions = utils::json_as_array(args["boundary_conditions"]["dirichlet_boundary"]);
		mesh::LoadedGeometry loaded_geometry;
		if (checkpoint_)
		{
			loaded_geometry.fem = checkpoint_->get().read_mesh("/checkpoint/meshes/active", non_conforming);
			loaded_geometry.obstacle = geometry_loader.load_obstacles(
				args["geometry"], obstacle_displacements, dirichlet_conditions,
				loaded_geometry.fem->dimension(), non_conforming);
		}
		else
			loaded_geometry = geometry_loader.load(
				args["geometry"], obstacle_displacements, dirichlet_conditions, non_conforming);
		auto &mesh = loaded_geometry.fem;

		if (mesh == nullptr)
			log_and_throw_error("unable to load the mesh!");

		RowVectorNd min, max;
		mesh->bounding_box(min, max);

		logger().info("mesh bb min [{}], max [{}]", min, max);

		timer.stop();
		logger().info(" took {}s", timer.getElapsedTime());

#ifdef POLYFEM_WITH_MISO
		if (!mesh->is_simplicial())
#else
		if constexpr (true)
#endif
		{
			args["space"]["advanced"]["count_flipped_els_continuous"] = false;
			args["output"]["paraview"]["options"]["jacobian_validity"] = false;
			args["solver"]["advanced"]["check_inversion"] = "Discrete";
		}
		else if (args["solver"]["advanced"]["check_inversion"] != "Discrete")
		{
			args["space"]["advanced"]["use_corner_quadrature"] = true;
		}
		// FIXME: this is a temporary workaround to avoid incorrect Jacobian validity results for non-simplicial meshes when using discrete inversion checking. We should instead implement proper Jacobian validity checking for non-simplicial meshes.
		assert(variational_formulation != nullptr);
		variational_formulation->set_args(args_for_formulation());
		formulation_args_ = args;
		variational_formulation->set_geometry(std::move(loaded_geometry), timer.getElapsedTime());
	}

	void State::solve(Eigen::MatrixXd &sol)
	{
		assert(variational_formulation != nullptr);
		variational_formulation->set_time_callback(time_callback);
		variational_formulation->solve(sol);
	}

	void State::set_mesh(const Eigen::MatrixXd &V, const Eigen::MatrixXi &F, bool non_conforming)
	{
		if (args != formulation_args_)
			init_formulation();
		assert(variational_formulation != nullptr);
		igl::Timer timer;
		timer.start();
		auto mesh = mesh::Mesh::create(mesh::MeshData(V, F), non_conforming);
		timer.stop();
		variational_formulation->set_mesh(std::move(mesh), timer.getElapsedTime());
	}
} // namespace polyfem
