#include "JensenIsometricEnergy.hpp"

#include <polyfem/utils/Logger.hpp>

#include "GenericElastic.cpp"

namespace polyfem::assembler
{
	JensenIsometricEnergy::JensenIsometricEnergy()
	{
	}

	void JensenIsometricEnergy::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		assert(size() == 2 || size() == 3);

		weight_.add_multimaterial(index, params, "", resources);
		normalized_.add_multimaterial(index, params, "", resources);

		// One barrier for the whole mesh: the bound is a single form.
		const std::string b = params.value("barrier", std::string("log"));
		if (b != "log" && b != "inverse")
			log_and_throw_error("JensenIsometric: barrier must be \"log\" or \"inverse\", not \"{}\"", b);
		const Barrier barrier = b == "inverse" ? Barrier::Inverse : Barrier::Log;
		if (barrier_set_ && barrier != barrier_)
			log_and_throw_error("JensenIsometric: all materials must use the same barrier");
		barrier_ = barrier;
		barrier_set_ = true;
	}

	std::map<std::string, Assembler::ParamFunc> JensenIsometricEnergy::parameters() const
	{
		std::map<std::string, ParamFunc> res;
		res["weight"] = [this](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
			return weight_(p, t, e);
		};
		res["normalized"] = [this](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
			return normalized_(p, t, e);
		};
		res["barrier"] = [this](const RowVectorNd &, const RowVectorNd &, double, int) {
			return barrier_ == Barrier::Inverse ? 1. : 0.;
		};
		return res;
	}

	template class GenericElastic<JensenIsometricEnergy>;
} // namespace polyfem::assembler
