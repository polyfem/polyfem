#pragma once

#include <polyfem/Common.hpp>

#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Logger.hpp>

#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/var2sims/VariableToSimulationGroup.hpp>
#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>
#include <polyfem/io/ResourceIO.hpp>

#include <Eigen/Core>

#include <polysolve/nonlinear/Criteria.hpp>

#include <spdlog/details/periodic_worker.h>

#include <string>
#include <vector>
#include <memory>

namespace polyfem
{
	namespace solver
	{
		class AdjointNLProblem;
	} // namespace solver

	/// Main class containing the PolyFEM adjoint solver and its optimization data.
	class OptState
	{
	public:
		//---------------------------------------------------
		//-----------------initialization--------------------
		//---------------------------------------------------

		~OptState();
		/// Constructor
		OptState();

		/// initialize the polyfem solver with a json settings
		/// @param[in] args input arguments
		/// @param[in] strict_validation strict validation of input
		void init(const json &args, const bool strict_validation);
		void init(const json &args, const io::ResourceIO &resources, bool strict_validation);

		/// Run optimization, including remeshing restarts when the selected trigger requests them.
		int run(json args, const bool strict_validation);
		int run(json args, const io::ResourceIO &resources, bool strict_validation);

		/// main input arguments containing all defaults
		json args;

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

		/// @brief Create the optimization variational formulations.
		void create_varforms(const int max_threads = -1);

		/// init variables
		void init_variables();

		void create_problem();

		void initial_guess(Eigen::VectorXd &x); // shoud be const

		double eval(Eigen::VectorXd &x) const;

		polysolve::nonlinear::Status solve(Eigen::VectorXd &x);

		//---------------------------------------------------
		//-----------------varforms--------------------
		//---------------------------------------------------

		/// Variational formulations used by the optimization.
		std::vector<std::shared_ptr<varform::DifferentiableVarForm>> varforms;
		std::vector<json> state_args;
		std::vector<std::unique_ptr<const io::ResourceIO>> state_resources;
		std::vector<std::shared_ptr<DiffCache>> diff_caches;

		/// @brief variables
		std::vector<int> variable_sizes;
		int ndof;

		solver::VariableToSimulationGroup variable_to_simulations;

		std::unique_ptr<solver::AdjointNLProblem> nl_problem;

	private:
		/// @brief Check and throw if any forward simulation varform::DifferentiableVarForm is not supported.
		void check_unsupported() const;

		/// @brief Check and throw if the derivative with respect to a variable misses terms.
		void check_unsupported_variables() const;

		/// initializing the logger meant for internal usage
		void init_logger(const std::vector<spdlog::sink_ptr> &sinks, const spdlog::level::level_enum log_level);

		/// logger sink to stdout
		spdlog::sink_ptr console_sink_ = nullptr;
		spdlog::sink_ptr file_sink_ = nullptr;
		/// writes the buffered messages to the log file every few seconds
		std::unique_ptr<spdlog::details::periodic_worker> file_flusher_;

		bool remeshing_requested_ = false;
		bool append_to_log_ = false; ///< the rounds after a remeshing continue the log file
		bool strict_validation_ = true;
		std::unique_ptr<const io::ResourceIO> resources_;

		//---------------------------------------------------
		//-----------------output--------------------
		//---------------------------------------------------

	public:
		/// Directory for output files
		std::string output_dir;
	};
} // namespace polyfem
