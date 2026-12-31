#include "HGODispersion.hpp"

namespace polyfem::assembler
{
	HGODispersion::HGODispersion()
		: k1_("k1"), k2_("k2"), kappa_("kappa"), k_chi_("k_chi")
	{
	}

	void HGODispersion::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		assert(size() == 2 || size() == 3);

		GenericFiber<HGODispersion>::add_multimaterial(index, params, units, resources);

		k1_.add_multimaterial(index, params, units.stress(), resources);
		k2_.add_multimaterial(index, params, "", resources);
		kappa_.add_multimaterial(index, params, "", resources); // dimensionless; absent => 0

		if (params.contains("k_chi"))
			k_chi_.add_multimaterial(index, params, "", resources);
		else
			k_chi_.add_multimaterial(index, {{"k_chi", 100.0}}, "", resources); // manuscript
	}

	std::map<std::string, Assembler::ParamFunc> HGODispersion::parameters() const
	{
		std::map<std::string, ParamFunc> res = GenericFiber<HGODispersion>::parameters();

		const auto &k1 = this->k1_;
		const auto &k2 = this->k2_;
		const auto &kappa = this->kappa_;

		res["k1"] = [&k1](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
			return k1(p, t, e);
		};

		res["k2"] = [&k2](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
			return k2(p, t, e);
		};

		res["kappa"] = [&kappa](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
			return kappa(p, t, e);
		};

		return res;
	}
} // namespace polyfem::assembler
