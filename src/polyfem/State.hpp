#pragma once

#include <polyfem/Common.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/utils/Types.hpp>

#include <Eigen/Dense>

#include <spdlog/details/periodic_worker.h>
#include <spdlog/spdlog.h>

#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace polyfem::varform
{
	class VarForm;
}

namespace polyfem::io
{
	class CheckpointReader;
}

namespace polyfem
{
	/// VarForm-only simulation state.
	class State
	{
	public:
		State();
		~State() = default;

		/// initialize the polyfem solver with a json settings
		/// @param[in] args input arguments
		/// @param[in] strict_validation strict validation of input
		/// @param[in] is_adjoint_optimization create a differentiable formulation and keep the current loggers
		void init(
			const json &args,
			bool strict_validation,
			bool is_adjoint_optimization = false);

		void init(
			const io::CheckpointReader &checkpoint,
			bool strict_validation);
		void init(
			const json &args,
			const io::CheckpointReader &checkpoint,
			bool strict_validation);

		void init(
			const json &args,
			const io::ResourceIO &resources,
			bool strict_validation,
			bool is_adjoint_optimization = false);

		/// @param[in] max_threads max number of threads
		void set_max_threads(const int max_threads = std::numeric_limits<int>::max());

		/// main input arguments containing all defaults, changes are used by the next load_mesh() or set_mesh()
		json args;

		/// active variational formulation, load_mesh() and set_mesh() create a new one if args have changed
		std::shared_ptr<varform::VarForm> variational_formulation;

		/// Optional UI progress callback.
		std::function<void(int, int, double, double)> time_callback = nullptr;

		//---------------------------------------------------
		//-----------------logger----------------------------
		//---------------------------------------------------

		/// initializing the logger
		/// @param[in] log_file is to write it to a file (use log_file="") to output to stdout
		/// @param[in] log_level 0 all message, 6 no message. 2 is info, 1 is debug
		/// @param[in] file_log_level 0 all message, 6 no message. 2 is info, 1 is debug
		/// @param[in] is_quit quiets the log
		void init_logger(
			const std::string &log_file,
			const spdlog::level::level_enum log_level,
			const spdlog::level::level_enum file_log_level,
			const bool is_quiet);

		/// initializing the logger writes to an output stream
		/// @param[in] os output stream
		/// @param[in] log_level 0 all message, 6 no message. 2 is info, 1 is debug
		void init_logger(std::ostream &os, const spdlog::level::level_enum log_level);

		/// change log level
		/// @param[in] log_level 0 all message, 6 no message. 2 is info, 1 is debug
		void set_log_level(const spdlog::level::level_enum log_level);

	private:
		/// initializing the logger meant for internal usage
		void init_logger(const std::vector<spdlog::sink_ptr> &sinks, const spdlog::level::level_enum log_level);

		/// logger sink to stdout
		spdlog::sink_ptr console_sink_ = nullptr;
		spdlog::sink_ptr file_sink_ = nullptr;
		/// writes the buffered messages to the log file every few seconds
		std::unique_ptr<spdlog::details::periodic_worker> file_flusher_;

	public:
		/// solves the problem, call other methods
		void solve(Eigen::MatrixXd &sol);

		//---------------------------------------------------
		//-----------------Geometry--------------------------
		//---------------------------------------------------

		/// loads the mesh from the json arguments
		/// @param[in] non_conforming creates a conforming/non conforming mesh
		void load_mesh(bool non_conforming = false);

		/// loads the mesh from V and F,
		/// @param[in] V is #vertices x dim
		/// @param[in] F is #elements x size (size = 3 for triangle mesh, size=4 for a quad mesh if dim is 2)
		/// @param[in] non_conforming creates a conforming/non conforming mesh
		void set_mesh(const Eigen::MatrixXd &V, const Eigen::MatrixXi &F, bool non_conforming = false);

	private:
		/// creates the variational formulation of the current arguments
		void init_formulation();
		/// the arguments without the contact options that have no effect
		json args_for_formulation() const;

		json formulation_args_; ///< arguments of the current variational formulation
		std::vector<std::string> computed_time_keys_;
		std::string output_dir_;
		bool contact_dhat_was_explicit_ = false;
		bool is_adjoint_optimization_ = false;

		std::unique_ptr<const io::ResourceIO> resources_;
		std::optional<std::reference_wrapper<const io::CheckpointReader>> checkpoint_;
	};

} // namespace polyfem
