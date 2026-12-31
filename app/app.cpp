#include <imgui.h>
#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_sdlgpu3.h>
#include <stdio.h>  // printf, fprintf
#include <stdlib.h> // abort
#include <SDL3/SDL.h>
#include <tinyfiledialogs.h>

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <optional>
#include <thread>
#include <exception>
#include <iomanip>

// This example doesn't compile with Emscripten yet! Awaiting SDL3 support.
#ifdef __EMSCRIPTEN__
#include "../libs/emscripten/emscripten_mainloop_stub.h"
#endif

#include <spdlog/sinks/callback_sink.h>
#include <spdlog/fmt/ostr.h>

#include <polyfem/State.hpp>
#include <polyfem/io/Checkpoint.hpp>
#include <polyfem/io/InputLoader.hpp>
#include <polyfem/varforms/VarForm.hpp>
#ifdef POLYFEM_WITH_OPTIMIZATION
#include <polyfem/optimization/OptState.hpp>
#endif

#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/JSONUtils.hpp>

using namespace polyfem;

std::string openFileName(const std::string &defaultPath,
						 const std::vector<std::string> &filters, const std::string &desc)
{
	int n = filters.size();
	std::vector<char const *> filterPatterns(n);
	for (int i = 0; i < n; ++i)
	{
		filterPatterns[i] = filters[i].c_str();
	}
	char const *select = tinyfd_openFileDialog("Open File",
											   defaultPath.c_str(),
											   n,
											   filterPatterns.data(),
											   desc.c_str(), 0);
	if (select == nullptr)
	{
		return "";
	}
	else
	{
		return std::string(select);
	}
}

// Shows the messages of the logger in the window; its other outputs stay as they are.
void add_sink(spdlog::logger &logger, const spdlog::sink_ptr &sink)
{
	logger.sinks().push_back(sink);
	logger.set_level(spdlog::level::trace); // every sink has its own level
}

int run_varform_polyfem(std::shared_ptr<State> state)
{
	try
	{
		state->load_mesh();
		Eigen::MatrixXd sol;
		state->solve(sol);

		state->variational_formulation->compute_errors(sol);
		logger().info("total time: {}s", state->variational_formulation->output_timings().total_time());

		state->variational_formulation->save_json(sol);
		state->variational_formulation->export_data(sol);
		return EXIT_SUCCESS;
	}
	catch (const std::exception &e)
	{
		logger().error("Exception: {}", e.what());
		return EXIT_FAILURE;
	}
}

#ifdef POLYFEM_WITH_OPTIMIZATION
int run_opt(std::shared_ptr<OptState> opt_state, const spdlog::sink_ptr &sink)
{
	try
	{
		opt_state->create_varforms(opt_state->args["solver"]["max_threads"].get<int>());
		add_sink(logger(), sink); // the simulations have set up a new logger
		opt_state->init_variables();
		opt_state->create_problem();

		Eigen::VectorXd x;
		opt_state->initial_guess(x);

		if (opt_state->args["compute_objective"].get<bool>())
		{
			logger().info("Objective is {}", opt_state->eval(x));
			return EXIT_SUCCESS;
		}

		opt_state->solve(x);
		return EXIT_SUCCESS;
	}
	catch (const std::exception &e)
	{
		adjoint_logger().error("Exception: {}", e.what());
		return EXIT_FAILURE;
	}
}
#endif

void display_log(
	bool is_opt,
	const std::string &title,
	std::mutex &log_mutex,
	const std::vector<std::string> &nlogs,
	const std::vector<std::string> &adj_logs,
	int r, int g, int b)
{
	ImGui::PushStyleColor(ImGuiCol_Text, IM_COL32(r, g, b, 255));
	ImGui::Begin(title.c_str());
	ImGui::PopStyleColor();

	static bool show_opt_logs = false;

	if (is_opt)
	{
		if (ImGui::Button("Main"))
			show_opt_logs = false;
		ImGui::SameLine();
		if (ImGui::Button("Opt"))
			show_opt_logs = true;
	}

	const std::vector<std::string> &logs =
		(is_opt && show_opt_logs) ? adj_logs : nlogs;
	ImGui::BeginChild("Scrolling");
	{
		std::lock_guard<std::mutex> lock(log_mutex);
		for (const auto &log : logs)
			ImGui::Text("%s", log.c_str());
	}
	ImGui::EndChild();
	ImGui::End();
}

// Main code
int main(int argc, char **argv)
{
	if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD))
	{
		log_and_throw_error(fmt::format("Error: SDL_Init(): {}\n", SDL_GetError()));
		return EXIT_FAILURE;
	}

	// Create SDL window graphics context
	float main_scale = SDL_GetDisplayContentScale(SDL_GetPrimaryDisplay());
	const int width = (int)(1280 * main_scale);
	const int height = (int)(720 * main_scale);

	SDL_WindowFlags window_flags = SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIDDEN | SDL_WINDOW_HIGH_PIXEL_DENSITY;
	SDL_Window *window = SDL_CreateWindow("PolyFEM", width, height, window_flags);
	if (window == nullptr)
	{
		log_and_throw_error(fmt::format("Error: SDL_CreateWindow(): {}\n", SDL_GetError()));
		return EXIT_FAILURE;
	}
	SDL_SetWindowPosition(window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
	SDL_ShowWindow(window);

	// Create GPU Device
	SDL_GPUDevice *gpu_device = SDL_CreateGPUDevice(SDL_GPU_SHADERFORMAT_SPIRV | SDL_GPU_SHADERFORMAT_DXIL | SDL_GPU_SHADERFORMAT_METALLIB, true, nullptr);
	if (gpu_device == nullptr)
	{
		log_and_throw_error(fmt::format("Error: SDL_CreateGPUDevice(): {}\n", SDL_GetError()));
		return EXIT_FAILURE;
	}

	// Claim window for GPU Device
	if (!SDL_ClaimWindowForGPUDevice(gpu_device, window))
	{
		log_and_throw_error(fmt::format("Error: SDL_ClaimWindowForGPUDevice(): {}\n", SDL_GetError()));
		return EXIT_FAILURE;
	}
	SDL_SetGPUSwapchainParameters(gpu_device, window, SDL_GPU_SWAPCHAINCOMPOSITION_SDR, SDL_GPU_PRESENTMODE_MAILBOX);

	// Setup Dear ImGui context
	IMGUI_CHECKVERSION();
	ImGui::CreateContext();
	ImGuiIO &io = ImGui::GetIO();
	io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard; // Enable Keyboard Controls

	// Setup Dear ImGui style
	// ImGui::StyleColorsDark();
	ImGui::StyleColorsLight();

	// Setup scaling
	ImGuiStyle &style = ImGui::GetStyle();
	style.ScaleAllSizes(main_scale); // Bake a fixed style scale. (until we have a solution for dynamic style scaling, changing this requires resetting Style + calling this again)
	// style.FontScaleDpi = main_scale; // Set initial font scale. (using io.ConfigDpiScaleFonts=true makes this unnecessary. We leave both here for documentation purpose)

	// Setup Platform/Renderer backends
	ImGui_ImplSDL3_InitForSDLGPU(window);
	ImGui_ImplSDLGPU3_InitInfo init_info = {};
	init_info.Device = gpu_device;
	init_info.ColorTargetFormat = SDL_GetGPUSwapchainTextureFormat(gpu_device, window);
	init_info.MSAASamples = SDL_GPU_SAMPLECOUNT_1;
	ImGui_ImplSDLGPU3_Init(&init_info);

	ImVec4 clear_color = ImVec4(0.45f, 0.55f, 0.60f, 1.00f);

	std::mutex log_mutex; // the simulation writes the messages from its own thread
	std::vector<std::string> info;
	std::vector<std::string> warning;
	std::vector<std::string> debug;
	std::vector<std::string> error;
	std::vector<std::string> trace;

	std::vector<std::string> opt_info;
	std::vector<std::string> opt_warning;
	std::vector<std::string> opt_debug;
	std::vector<std::string> opt_error;
	std::vector<std::string> opt_trace;

	auto clear_logs = [&]() {
		std::lock_guard<std::mutex> lock(log_mutex);
		info.clear();
		warning.clear();
		debug.clear();
		error.clear();
		trace.clear();

		opt_info.clear();
		opt_warning.clear();
		opt_debug.clear();
		opt_error.clear();
		opt_trace.clear();
	};

	auto callback_sink = std::make_shared<spdlog::sinks::callback_sink_mt>(
		[&log_mutex, &info, &warning, &debug, &error, &trace](const spdlog::details::log_msg &msg) {
			std::lock_guard<std::mutex> lock(log_mutex);
			time_t time = std::chrono::system_clock::to_time_t(msg.time);
			const auto str = fmt::format("[{}] {}",
										 fmt::streamed(std::put_time(std::localtime(&time), "%F %T")), msg.payload);
			switch (msg.level)
			{
			case spdlog::level::info:
				info.push_back(str);
				break;
			case spdlog::level::warn:
				warning.push_back(str);
				break;
			case spdlog::level::debug:
				debug.push_back(str);
				break;
			case spdlog::level::err:
			case spdlog::level::critical:
				error.push_back(str);
				break;
			case spdlog::level::trace:
				trace.push_back(str);
				break;
			default:
				break;
			}
		});

	auto opt_callback_sink = std::make_shared<spdlog::sinks::callback_sink_mt>(
		[&log_mutex, &opt_info, &opt_warning, &opt_debug, &opt_error, &opt_trace](const spdlog::details::log_msg &msg) {
			std::lock_guard<std::mutex> lock(log_mutex);
			time_t time = std::chrono::system_clock::to_time_t(msg.time);
			const auto str = fmt::format("[{}] {}",
										 fmt::streamed(std::put_time(std::localtime(&time), "%F %T")), msg.payload);
			switch (msg.level)
			{
			case spdlog::level::info:
				opt_info.push_back(str);
				break;
			case spdlog::level::warn:
				opt_warning.push_back(str);
				break;
			case spdlog::level::debug:
				opt_debug.push_back(str);
				break;
			case spdlog::level::err:
			case spdlog::level::critical:
				opt_error.push_back(str);
				break;
			case spdlog::level::trace:
				opt_trace.push_back(str);
				break;
			default:
				break;
			}
		});
	spdlog::logger logger("polyfem_app", {callback_sink});
	spdlog::logger opt_logger("polyfem_opt_app", {opt_callback_sink});

	set_logger(std::make_shared<spdlog::logger>(logger));
	set_adjoint_logger(std::make_shared<spdlog::logger>(opt_logger));

	std::shared_ptr<State> state;
#ifdef POLYFEM_WITH_OPTIMIZATION
	std::shared_ptr<OptState> opt_state;
#endif
	std::thread worker;
	std::atomic<bool> finished = false; // set by the worker at its end

	// Main loop
	bool done = false;
	bool running = false;
	bool is_opt = false;
	bool input_loaded = false;
	std::string error_msg;
	std::string input_file;
	std::string output_dir;
	json in_args = json({});
	std::unique_ptr<const io::ResourceIO> input_resources;
	std::optional<io::CheckpointReader> checkpoint;
	const auto use_loaded_input = [&](io::LoadedInput loaded, const std::string &path) {
		in_args = std::move(loaded.config);
		input_resources = std::move(loaded.resources);
		checkpoint.reset();
		input_file = path;
		input_loaded = true;
		if (!in_args.contains("/output/directory"_json_pointer))
		{
			const auto now = std::chrono::system_clock::now();
			const auto duration = now.time_since_epoch();
			const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(duration).count() / 10000;
			const auto output = input_resources->host_directory() / "output" / fmt::format("{:04}", milliseconds);
			in_args["/output/directory"_json_pointer] = output.string();
		}
		output_dir = in_args["/output/directory"_json_pointer].get<std::string>();
	};

	// written by the worker
	std::atomic<int> t = 0, time_steps = 0;
	std::atomic<double> tt = 0.0, tend = 0.0;

	const auto start_worker = [&](auto &&function) {
		t = time_steps = 0;
		tt = tend = 0;
		finished = false;
		worker = std::thread([&finished, function] {
			function();
			finished = true;
		});
		running = true;
	};

	static const char *log_levels[] = {
		"Trace",
		"Debug",
		"Info",
		"Warning",
		"Error",
		"Critical",
		"Off"};

	static int log_level = 1;
	static int opt_log_level = 1;

	while (!done)
	{
		SDL_Event event;
		while (SDL_PollEvent(&event))
		{
			ImGui_ImplSDL3_ProcessEvent(&event);
			if (event.type == SDL_EVENT_QUIT)
				done = true;
			if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED && event.window.windowID == SDL_GetWindowID(window))
				done = true;
		}

		if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED)
		{
			SDL_Delay(10);
			continue;
		}

		if (running && finished)
		{
			worker.join();
			running = false;
		}

		// Start the Dear ImGui frame
		ImGui_ImplSDLGPU3_NewFrame();
		ImGui_ImplSDL3_NewFrame();
		ImGui::NewFrame();

		{
			ImGui::SetNextWindowSize(ImVec2(width, height / 4));
			ImGui::SetNextWindowPos(ImVec2(0, 0));
			ImGui::Begin("PolyFEM");
			{
				ImGui::BeginDisabled(running);

				if (ImGui::Button("Load JSON"))
				{
					clear_logs();
					input_loaded = false;
					const std::string path = openFileName("", {"*.json", "*.*"}, "JSON Files");
					if (!path.empty())
					{
						try
						{
							use_loaded_input(io::load_json_input(path), path);
						}
						catch (const std::exception &e)
						{
							error_msg = fmt::format("Error loading JSON input: {}", e.what());
							std::cout << error_msg << std::endl;
							ImGui::OpenPopup("Error");
						}
					}
				}

				ImGui::SameLine();
				if (ImGui::Button("Load HDF5"))
				{
					clear_logs();
					input_loaded = false;
					const std::string path = openFileName("", {"*.h5", "*.hdf5", "*.*"}, "HDF5 Files");
					if (!path.empty())
					{
						try
						{
							use_loaded_input(io::load_hdf5_input(path), path);
						}
						catch (const std::exception &e)
						{
							error_msg = fmt::format("Error loading HDF5 input: {}", e.what());
							std::cout << error_msg << std::endl;
							ImGui::OpenPopup("Error");
						}
					}
				}

				ImGui::SameLine();
				ImGui::SetNextItemWidth(100);
				ImGui::Combo("Main", &log_level, log_levels, IM_ARRAYSIZE(log_levels));
				ImGui::SameLine();
				ImGui::SetNextItemWidth(100);
				ImGui::Combo("Opt", &opt_log_level, log_levels, IM_ARRAYSIZE(log_levels));
				ImGui::SameLine();
				ImGui::BeginDisabled(!input_loaded);
				if (ImGui::Button("Run"))
				{
					callback_sink->set_level(static_cast<spdlog::level::level_enum>(log_level));
					opt_callback_sink->set_level(static_cast<spdlog::level::level_enum>(opt_log_level));
					is_opt = false;
					try
					{
						if (!input_resources)
							throw std::runtime_error("No input resources are loaded.");
						if (in_args.contains("states"))
						{
#ifndef POLYFEM_WITH_OPTIMIZATION
							throw std::runtime_error("PolyFEM was built without optimization support.");
#else
							opt_state = std::make_shared<OptState>();
							opt_state->init(in_args, *input_resources, false);

							// opt_state->opt_callback =
							// 	[&t, &time_steps, &tt, &tend](int tin, int time_stepsin, double ttin, double tendin) {
							// 		t = tin;
							// 		time_steps = time_stepsin;
							// 		tt = ttin;
							// 		tend = tendin;
							// 	};

							// init sets up a new logger
							add_sink(polyfem::adjoint_logger(), opt_callback_sink);

							is_opt = true;
							start_worker([opt_state, callback_sink] { run_opt(opt_state, callback_sink); });
#endif
						}
						else
						{
							const auto callback =
								[&t, &time_steps, &tt, &tend](int tin, int time_stepsin, double ttin, double tendin) {
									t = tin;
									time_steps = time_stepsin;
									tt = ttin;
									tend = tendin;
								};

							const std::string checkpoint_path =
								in_args.contains("/input/checkpoint/path"_json_pointer)
									? in_args["/input/checkpoint/path"_json_pointer].get<std::string>()
									: std::string();
							if (!checkpoint_path.empty())
							{
								const std::filesystem::path path = std::filesystem::path(checkpoint_path).is_absolute()
																	   ? std::filesystem::path(checkpoint_path)
																	   : input_resources->host_directory() / checkpoint_path;
								checkpoint.emplace(path.lexically_normal());
								const json continuation = io::continuation_config(*checkpoint, in_args);
								state = std::make_shared<State>();
								state->init(continuation, *checkpoint, true);
							}
							else
							{
								state = std::make_shared<State>();
								state->init(in_args, *input_resources, true);
							}
							state->time_callback = callback;
							// init sets up a new logger
							add_sink(polyfem::logger(), callback_sink);
							start_worker([state] { run_varform_polyfem(state); });
						}
					}
					catch (const std::exception &e)
					{
						error_msg = fmt::format("{}", e.what());
						std::cout << error_msg << std::endl;
						ImGui::OpenPopup("Error");
					}
				}
				ImGui::EndDisabled();

				ImGui::Text("Input File: %s", input_file.c_str());
				ImGui::Text("Output Directory: %s", output_dir.c_str());

				ImGui::EndDisabled();

				if (running)
				{
					ImGui::Text("Running...");
				}
				const int n_steps = time_steps;
				ImGui::ProgressBar(
					n_steps > 0 ? float(t) / float(n_steps) : 0.f, ImVec2(-1, 0),
					fmt::format("{}/{}, {:.2}s/{:.2}s", t.load(), n_steps, tt.load(), tend.load()).c_str());

				// In the window that opens it: the name of a popup is relative to the window.
				if (ImGui::BeginPopupModal("Error"))
				{
					ImGui::Text("%s", error_msg.c_str());
					if (ImGui::Button("Close"))
						ImGui::CloseCurrentPopup();
					ImGui::EndPopup();
				}
			}
			ImGui::End();

			ImGui::SetNextWindowSize(ImVec2(width / 2, height * 3. / 8));
			ImGui::SetNextWindowPos(ImVec2(0, height / 4));
			display_log(is_opt, "Info", log_mutex, info, opt_info, 39, 174, 96);

			ImGui::SetNextWindowSize(ImVec2(width / 2, height * 3. / 8));
			ImGui::SetNextWindowPos(ImVec2(width / 2, height / 4));
			display_log(is_opt, "Warning", log_mutex, warning, opt_warning, 230, 126, 34);

			ImGui::SetNextWindowSize(ImVec2(width / 2, height * 3. / 8));
			ImGui::SetNextWindowPos(ImVec2(0, height / 4 + height * 3. / 8));
			display_log(is_opt, "Error", log_mutex, error, opt_error, 192, 57, 43);

			ImGui::SetNextWindowSize(ImVec2(width / 2, height * 3. / 16));
			ImGui::SetNextWindowPos(ImVec2(width / 2, height / 4 + height * 3. / 8));
			display_log(is_opt, "Debug", log_mutex, debug, opt_debug, 52, 152, 219);

			ImGui::SetNextWindowSize(ImVec2(width / 2, height * 3. / 16));
			ImGui::SetNextWindowPos(ImVec2(width / 2, height / 4 + height * 3. / 8 + height * 3. / 16));
			display_log(is_opt, "Trace", log_mutex, trace, opt_trace, 155, 89, 182);
		}

		// Rendering
		ImGui::Render();
		ImDrawData *draw_data = ImGui::GetDrawData();
		const bool is_minimized = (draw_data->DisplaySize.x <= 0.0f || draw_data->DisplaySize.y <= 0.0f);

		SDL_GPUCommandBuffer *command_buffer = SDL_AcquireGPUCommandBuffer(gpu_device); // Acquire a GPU command buffer

		SDL_GPUTexture *swapchain_texture;
		SDL_AcquireGPUSwapchainTexture(command_buffer, window, &swapchain_texture, nullptr, nullptr); // Acquire a swapchain texture

		if (swapchain_texture != nullptr && !is_minimized)
		{
			// This is mandatory: call Imgui_ImplSDLGPU3_PrepareDrawData() to upload the vertex/index buffer!
			Imgui_ImplSDLGPU3_PrepareDrawData(draw_data, command_buffer);

			// Setup and start a render pass
			SDL_GPUColorTargetInfo target_info = {};
			target_info.texture = swapchain_texture;
			target_info.clear_color = SDL_FColor{clear_color.x, clear_color.y, clear_color.z, clear_color.w};
			target_info.load_op = SDL_GPU_LOADOP_CLEAR;
			target_info.store_op = SDL_GPU_STOREOP_STORE;
			target_info.mip_level = 0;
			target_info.layer_or_depth_plane = 0;
			target_info.cycle = false;
			SDL_GPURenderPass *render_pass = SDL_BeginGPURenderPass(command_buffer, &target_info, 1, nullptr);

			// Render ImGui
			ImGui_ImplSDLGPU3_RenderDrawData(draw_data, command_buffer, render_pass);

			SDL_EndGPURenderPass(render_pass);
		}

		// Submit the command buffer
		SDL_SubmitGPUCommandBuffer(command_buffer);
	}

	if (worker.joinable())
	{
		if (!finished)
		{
			// Closing the window ends the simulation, which cannot be interrupted.
			polyfem::logger().flush();
			std::_Exit(EXIT_SUCCESS);
		}
		worker.join();
	}

	// Cleanup
	// [If using SDL_MAIN_USE_CALLBACKS: all code below would likely be your SDL_AppQuit() function]
	SDL_WaitForGPUIdle(gpu_device);
	ImGui_ImplSDL3_Shutdown();
	ImGui_ImplSDLGPU3_Shutdown();
	ImGui::DestroyContext();

	SDL_ReleaseWindowFromGPUDevice(gpu_device, window);
	SDL_DestroyGPUDevice(gpu_device);
	SDL_DestroyWindow(window);
	SDL_Quit();

	return 0;
}
