#pragma once

#include <polyfem/Common.hpp>
#include <polyfem/io/ResourceIO.hpp>

#include <memory>
#include <string>

namespace polyfem::varform
{
	class VarForm;

	class VarFormFactory
	{
	public:
		static bool supports(const std::string &formulation, const json &args, bool is_optimization = false);
		/// The first option that prevents the use of a formulation, empty if it is supported.
		static std::string unsupported_reason(const std::string &formulation, const json &args, bool is_optimization = false);
		/// Warns about options that a formulation ignores, and replaces a list with one time integrator by its entry.
		static void check_options(const std::string &formulation, json &args);
		static std::shared_ptr<VarForm> create(
			const std::string &formulation,
			const json &args,
			const io::ResourceIO &resources,
			bool is_optimization = false);
	};
} // namespace polyfem::varform
