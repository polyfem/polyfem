// Tests for start-up, time steps, threads and logging.
#include "SmallScene.hpp"

#include <polyfem/io/Checkpoint.hpp>
#include <polyfem/utils/ExpressionValue.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include <polyfem/utils/par_for.hpp>

#ifdef POLYFEM_WITH_OPTIMIZATION
#include <polyfem/optimization/AdjointNLProblem.hpp>
#include <polyfem/optimization/OptState.hpp>
#endif

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>

using namespace polyfem;
using namespace polyfem::test;
using Catch::Matchers::ContainsSubstring;

namespace
{
	std::string read_file(const std::filesystem::path &path)
	{
		std::ifstream file(path, std::ios::binary);
		REQUIRE(file.good());
		return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
	}

	void write_file(const std::filesystem::path &path, const std::string &content)
	{
		std::ofstream file(path);
		file << content;
		REQUIRE(file.good());
	}

	/// The logger is global: leave it quiet and without a file for the next test.
	struct RestoreLogger
	{
		~RestoreLogger() { State().init_logger("", spdlog::level::err, spdlog::level::err, true); }
	};

	/// Runs the function on a thread of its own. A deadlock cannot be undone, so it ends the program.
	template <typename Function>
	auto run_with_timeout(Function &&function, const std::chrono::seconds timeout = std::chrono::seconds(60))
	{
		std::packaged_task<decltype(function())()> task(std::forward<Function>(function));
		auto result = task.get_future();
		std::thread thread(std::move(task));
		if (result.wait_for(timeout) != std::future_status::ready)
		{
			std::cerr << "Test failed: deadlock, no result after " << timeout.count() << " s" << std::endl;
			std::_Exit(EXIT_FAILURE);
		}
		thread.join();
		return result.get();
	}

	json elastic_scene(const TempDirectory &directory, const int n = 2)
	{
		json args = small_scene(
			directory.write("mesh.msh", grid_mesh(Cell::Triangle, n)),
			{{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}, {"rho", 1}});
		args["boundary_conditions"]["dirichlet_boundary"][0] = {{"id", 2}, {"value", {0, 0}}};
		args["boundary_conditions"]["rhs"] = {0, 1};
		return args;
	}

	json init_time(const json &time)
	{
		json args;
		args["geometry"] = {{"mesh", "unused.msh"}};
		args["materials"] = {{"type", "NeoHookean"}, {"E", 1}, {"nu", 0.3}};
		args["output"]["log"] = {{"level", "error"}, {"quiet", true}};
		args["time"] = time;
		State state;
		state.init(args, true);
		return state.args["time"];
	}
} // namespace

TEST_CASE("number of time steps", "[startup][time]")
{
	struct Case
	{
		double t0, tend, dt;
		int steps;
	};
	const Case c = GENERATE(
		Case{0, 0.07, 0.01, 7}, Case{0, 0.14, 0.01, 14}, Case{0, 1.11, 0.01, 111}, Case{0, 0.3, 0.1, 3},
		Case{0.1, 0.4, 0.1, 3}, Case{0, 1, 0.3, 4}, Case{0, 0.071, 0.01, 8}, Case{0, 1, 2, 1}, Case{0, 1000, 0.001, 1000000});
	CAPTURE(c.t0, c.tend, c.dt);

	CHECK(init_time({{"t0", c.t0}, {"tend", c.tend}, {"dt", c.dt}})["time_steps"] == c.steps);
}

TEST_CASE("invalid time steps", "[startup][time]")
{
	CHECK_NOTHROW(init_time({{"t0", 0}, {"tend", 1}, {"dt", 0.1}}));
	CHECK_THROWS(init_time({{"t0", 0}, {"tend", 1}, {"dt", 0}}));
	CHECK_THROWS(init_time({{"t0", 0}, {"tend", 1}, {"dt", -0.1}}));
	CHECK_THROWS(init_time({{"t0", 0}, {"tend", 0}, {"dt", 0.1}}));
	CHECK_THROWS(init_time({{"t0", 2}, {"tend", 1}, {"dt", 0.1}}));
	CHECK_THROWS(init_time({{"t0", 2}, {"tend", 1}, {"time_steps", 10}}));
	CHECK_THROWS(init_time({{"t0", 0}, {"tend", 1}, {"dt", 1e-12}}));
	CHECK_THROWS(init_time({{"t0", 0}, {"dt", 0}, {"time_steps", 10}}));
	CHECK_THROWS(init_time({{"t0", 0}, {"dt", -1}, {"time_steps", 10}}));
	CHECK_THROWS(init_time({{"t0", 0}, {"tend", -1}, {"dt", -0.1}, {"time_steps", 10}}));
}

TEST_CASE("time dependent boundary values are not read after the last step", "[startup][time]")
{
	RestoreLogger restore;
	TempDirectory directory;
	const std::string material = GENERATE("NeoHookean", "NavierStokes");
	CAPTURE(material);

	json args = elastic_scene(directory);
	if (material == "NavierStokes")
	{
		args["materials"] = {{"type", material}, {"viscosity", 1}, {"velocity_space_id", 0}, {"pressure_space_id", 1}};
		args["space"]["discr_order"] = {{{"fe_space", 0}, {"order", 2}}, {{"fe_space", 1}, {"order", 1}}};
	}
	args["time"] = {{"t0", 0}, {"tend", 0.2}, {"dt", 0.1}};
	args["boundary_conditions"]["dirichlet_boundary"][0] = {
		{"id", 2}, {"value", {{0, 0.01, 0.02}, {0, 0, 0}}}, {"time_reference", {0, 0.1, 0.2}}};

	State state;
	state.init(args, true);
	std::stringstream log;
	state.init_logger(log, spdlog::level::err);
	state.load_mesh();
	Eigen::MatrixXd solution;
	state.solve(solution);
	logger().flush();
	CHECK(log.str() == "");
	CHECK(solution.allFinite());
}

TEST_CASE("invalid contact and damping parameters", "[startup]")
{
	TempDirectory directory;
	json args = elastic_scene(directory);
	args["time"] = {{"t0", 0}, {"tend", 0.01}, {"dt", 0.01}};
	args["contact"] = {
		{"enabled", true}, {"dhat", 1e-3}, {"epsv", 1e-3}, {"friction_coefficient", 0.1}};
	args["contact"]["adhesion"] = {
		{"adhesion_enabled", true}, {"dhat_p", 1e-3}, {"dhat_a", 2e-3}, {"tangential_adhesion_coefficient", 0.1}, {"epsa", 1e-3}};
	args["solver"]["contact"] = {{"barrier_stiffness", 10}};
	args["solver"]["rayleigh_damping"][0] = {{"form", "elasticity"}, {"stiffness", 0.1}, {"lagging_iterations", 1}};

	SECTION("valid")
	{
		CHECK_NOTHROW(run_scene(args));
	}
	SECTION("no damping")
	{
		args["solver"]["rayleigh_damping"][0]["stiffness"] = 0;
		CHECK_NOTHROW(run_scene(args));
	}
	SECTION("invalid")
	{
		const auto [option, value] = GENERATE(
			std::pair<std::string, json>{"/contact/dhat", 0},
			std::pair<std::string, json>{"/contact/dhat", -1e-3},
			std::pair<std::string, json>{"/contact/epsv", 0},
			std::pair<std::string, json>{"/contact/adhesion/dhat_p", 0},
			std::pair<std::string, json>{"/contact/adhesion/dhat_a", 1e-3},
			std::pair<std::string, json>{"/contact/adhesion/epsa", 0},
			std::pair<std::string, json>{"/solver/contact/barrier_stiffness", 0},
			std::pair<std::string, json>{"/solver/contact/barrier_stiffness", -1},
			std::pair<std::string, json>{"/solver/rayleigh_damping/0/stiffness", -1},
			std::pair<std::string, json>{"/solver/rayleigh_damping/0/lagging_iterations", 0});
		CAPTURE(option, value);
		args[json::json_pointer(option)] = value;
		CHECK_THROWS(run_scene(args));
	}
	SECTION("adaptive barrier stiffness")
	{
		args["solver"]["contact"] = {{"barrier_stiffness", "adaptive"}, {"initial_barrier_stiffness", 0}};
		CHECK_THROWS(run_scene(args));
	}
}

TEST_CASE("log levels from the input", "[startup][log]")
{
	RestoreLogger restore;
	const auto [input, expected] = GENERATE(
		std::pair<json, spdlog::level::level_enum>{0, spdlog::level::trace},
		std::pair<json, spdlog::level::level_enum>{1, spdlog::level::debug},
		std::pair<json, spdlog::level::level_enum>{2, spdlog::level::info},
		std::pair<json, spdlog::level::level_enum>{3, spdlog::level::warn},
		std::pair<json, spdlog::level::level_enum>{4, spdlog::level::err},
		std::pair<json, spdlog::level::level_enum>{5, spdlog::level::critical},
		std::pair<json, spdlog::level::level_enum>{6, spdlog::level::off},
		std::pair<json, spdlog::level::level_enum>{"warning", spdlog::level::warn},
		std::pair<json, spdlog::level::level_enum>{"error", spdlog::level::err},
		std::pair<json, spdlog::level::level_enum>{"critical", spdlog::level::critical},
		std::pair<json, spdlog::level::level_enum>{"off", spdlog::level::off});
	CAPTURE(input);

	json args;
	args["geometry"] = {{"mesh", "unused.msh"}};
	args["materials"] = {{"type", "Laplacian"}};
	args["output"]["log"] = {{"level", input}, {"quiet", true}};
	State state;
	state.init(args, true);
	CHECK(logger().level() == expected);

#ifdef POLYFEM_WITH_OPTIMIZATION
	const auto old_level = adjoint_logger().level();
	json opt_args;
	opt_args["parameters"] = json::array();
	opt_args["variable_to_simulation"] = json::array();
	opt_args["states"] = json::array();
	opt_args["output"]["log"] = {{"level", input}, {"quiet", true}};
	OptState opt_state;
	opt_state.init(opt_args, true);
	CHECK(adjoint_logger().level() == expected);
	CHECK(logger().level() == expected);
	opt_state.set_log_level(old_level);
#endif
}

TEST_CASE("log file", "[startup][log]")
{
	RestoreLogger restore;
	TempDirectory directory;
	const auto file = directory.path() / "log.txt";
	const bool quiet = GENERATE(false, true);
	CAPTURE(quiet);

	State state;
	SECTION("keeps its own level")
	{
		state.init_logger(file.string(), spdlog::level::err, spdlog::level::debug, quiet);
		logger().trace("trace message");
		logger().debug("debug message");
		state.set_log_level(spdlog::level::off);
		logger().debug("second message");
		logger().flush();
		const std::string content = read_file(file);
		CHECK_THAT(content, !ContainsSubstring("trace message"));
		CHECK_THAT(content, ContainsSubstring("debug message"));
		CHECK_THAT(content, ContainsSubstring("second message"));
	}
	SECTION("contains an error at once and other messages after a while")
	{
		state.init_logger(file.string(), spdlog::level::off, spdlog::level::debug, quiet);
		logger().error("error message");
		CHECK_THAT(read_file(file), ContainsSubstring("error message"));

		logger().info("info message");
		bool found = false;
		for (int i = 0; i < 100 && !found; ++i)
		{
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
			found = read_file(file).find("info message") != std::string::npos;
		}
		CHECK(found);
	}
	SECTION("a new logger has no old outputs")
	{
		state.init_logger(file.string(), spdlog::level::off, spdlog::level::debug, quiet);
		std::stringstream log;
		state.init_logger(log, spdlog::level::err);
		logger().warn("warn message");
		logger().error("error message");
		logger().flush();
		CHECK_THAT(log.str(), !ContainsSubstring("warn message"));
		CHECK_THAT(log.str(), ContainsSubstring("error message"));
		CHECK(read_file(file).find("error message") == std::string::npos);
	}
}

#ifdef POLYFEM_WITH_OPTIMIZATION
TEST_CASE("an optimization and its simulations write to one log", "[startup][log]")
{
	RestoreLogger restore;
	TempDirectory directory;
	const bool absolute_path = GENERATE(false, true);
	CAPTURE(absolute_path);
	const auto file = directory.path() / "optimization" / "log.txt";
	const auto simulation = directory.path() / "simulation";

	json state = elastic_scene(directory);
	state["output"] = {{"directory", simulation.string()}, {"log", {{"level", "trace"}, {"path", "simulation.txt"}}}};
	write_file(directory.path() / "state.json", state.dump());
	json args;
	args["parameters"] = "auto";
	args["states"] = {{{"path", (directory.path() / "state.json").string()}}};
	args["variable_to_simulation"] = {{{"type", "elastic"}, {"state", 0}, {"composition", json::array()}}};
	args["functionals"] = {{{"type", "position"}, {"state", 0}, {"dim", 0}}};
	args["output"] = {
		{"directory", file.parent_path().string()},
		{"log", {{"path", absolute_path ? file.string() : "log.txt"}, {"file_level", "info"}, {"level", "off"}, {"quiet", true}}}};

	OptState optimization;
	optimization.init(args, true);
	optimization.create_varforms(/*max_threads=*/1);
	optimization.init_variables();
	optimization.create_problem();
	Eigen::VectorXd x;
	optimization.initial_guess(x);
	optimization.nl_problem->solution_changed(x);
	CHECK_THROWS(log_and_throw_adjoint_error("an error with the value {}", 3));
	CHECK_THROWS(log_and_throw_adjoint_error("an error without a value"));

	const std::string content = read_file(file);
	CHECK_THAT(content, ContainsSubstring("[adjoint-polyfem] [info] Saving adjoint output"));
	CHECK_THAT(content, ContainsSubstring("[polyfem] [info] Loading mesh"));
	CHECK_THAT(content, ContainsSubstring("[adjoint-polyfem] [info] Run simulations"));
	CHECK_THAT(content, ContainsSubstring("[polyfem] [info] Solving"));
	CHECK_THAT(content, ContainsSubstring("[adjoint-polyfem] [error] an error with the value 3"));
	CHECK_THAT(content, ContainsSubstring("[adjoint-polyfem] [error] an error without a value"));
	CHECK_THAT(content, !ContainsSubstring("[debug]"));
	// No simulation has a log of its own.
	int log_files = 0;
	for (const auto &entry : std::filesystem::recursive_directory_iterator(directory.path()))
		log_files += entry.path().extension() == ".txt";
	CHECK(log_files == 1);
}
#endif

TEST_CASE("values from files", "[startup][expression]")
{
	TempDirectory directory;
	const io::FileSystemIO resources(directory.path());
	write_file(directory.path() / "good.txt", "1 2\n3 4\n");
	write_file(directory.path() / "bad.txt", "1 2\n3 four\n");
	write_file(directory.path() / "x", "not a matrix\n");

	utils::ExpressionValue value;
	value.init(std::string("good.txt"), resources);
	REQUIRE(value.is_mat());
	CHECK(value.get_mat() == (Eigen::Matrix2d() << 1, 2, 3, 4).finished());

	CHECK_THROWS_WITH(value.init(std::string("bad.txt"), resources), ContainsSubstring("bad.txt") && ContainsSubstring("Unable to read a matrix"));
	CHECK_THROWS(value.init(std::string("missing.txt"), resources));

	// An expression stays one if there is a file of the same name.
	value.init(std::string("x"), resources);
	CHECK(value(3, 0) == 3);
}

TEST_CASE("checkpoint input reports the settings it ignores", "[startup][checkpoint]")
{
	RestoreLogger restore;
	TempDirectory directory;
	json args = elastic_scene(directory);
	args["time"] = {{"t0", 0}, {"tend", 0.02}, {"dt", 0.01}};
	args["output"]["directory"] = directory.path().string();
	args["output"]["checkpoint"]["path"] = "checkpoint_{}.h5";
	run_scene(args);

	std::filesystem::path path;
	for (const auto &entry : std::filesystem::directory_iterator(directory.path()))
		if (entry.path().extension() == ".h5")
			path = entry.path();
	REQUIRE(!path.empty());
	const io::CheckpointReader checkpoint(path);

	State state;
	std::stringstream log;
	state.init_logger(log, spdlog::level::warn);

	json input;
	input["input"]["checkpoint"] = {{"path", path.string()}, {"reorder", true}};
	input["root_path"] = "";
	json config = io::continuation_config(checkpoint, input);
	logger().flush();
	CHECK(log.str() == "");
	CHECK(config["input"]["checkpoint"]["reorder"] == true);
	CHECK(config["input"]["checkpoint"]["path"] == "");

	input["materials"]["E"] = 1;
	config = io::continuation_config(checkpoint, input);
	logger().flush();
	CHECK_THAT(log.str(), ContainsSubstring("ignoring") && ContainsSubstring("materials"));
	CHECK(config["materials"] == checkpoint.config()["materials"]);
}

TEST_CASE("parallel loops", "[startup][threads]")
{
	utils::NThread::get().set_num_threads(4);

	SECTION("cover every index once")
	{
		// 4 * size does not fit into an int.
		const int size = GENERATE(0, 1, 3, 1000, 2000000000);
		std::mutex mutex;
		std::vector<std::pair<int, int>> ranges;
		utils::maybe_parallel_for(size, [&](int start, int end, int) {
			std::lock_guard<std::mutex> lock(mutex);
			ranges.emplace_back(start, end);
		});
		std::sort(ranges.begin(), ranges.end());
		int next = 0;
		for (const auto &[start, end] : ranges)
		{
			REQUIRE(start == next);
			REQUIRE(end >= start);
			next = end;
		}
		CHECK(next == size);
	}
	SECTION("pass an exception to the caller")
	{
		CHECK_THROWS_WITH(
			utils::maybe_parallel_for(100, [](int start, int end, int) {
				if (start <= 70 && 70 < end)
					throw std::runtime_error("error in a loop");
			}),
			"error in a loop");
		CHECK_THROWS_WITH(
			utils::maybe_parallel_for(100, [](int i) {
				if (i == 70)
					throw std::runtime_error("error in a loop");
			}),
			"error in a loop");
	}

	utils::NThread::get().set_num_threads(1);
}

#ifdef POLYFEM_WITH_PYTHON
TEST_CASE("Python expressions on several threads", "[startup][threads][python]")
{
	TempDirectory directory;
	write_file(directory.path() / "stiffness.py",
			   "def value(x, y, z, t, index):\n"
			   "    return 100 + 20 * x + 30 * y * y\n");
	const json python = {{"file_name", (directory.path() / "stiffness.py").string()}, {"function_name", "value"}};

	SECTION("value")
	{
		utils::ExpressionValue value;
		value.init(python, io::FileSystemIO(directory.path()));
		CHECK(value(0.5, 2) == 230);
		CHECK(run_with_timeout([&] { return value(0.5, 2); }) == 230);
		CHECK(value(0, 0) == 100);
	}
	SECTION("material of a simulation")
	{
		json args = elastic_scene(directory, 8);
		args["solver"]["max_threads"] = 4;
		args["materials"]["E"] = "100 + 20 * x + 30 * y * y";
		const Eigen::MatrixXd expected = run_scene(args).solution;

		args["materials"]["E"] = python;
		const Eigen::MatrixXd solution = run_with_timeout([&] { return run_scene(args).solution; });
		REQUIRE(expected.norm() > 1e-3);
		CHECK((solution - expected).norm() < 1e-8 * expected.norm());
	}
}
#endif
