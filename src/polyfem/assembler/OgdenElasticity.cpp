#include "OgdenElasticity.hpp"

namespace polyfem::assembler
{
	UnconstrainedOgdenElasticity::UnconstrainedOgdenElasticity()
		: alphas_("alphas"), mus_("mus"), Ds_("Ds")
	{
	}

	void UnconstrainedOgdenElasticity::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		alphas_.add_multimaterial(index, params, "", resources);
		mus_.add_multimaterial(index, params, units.stress(), resources);
		Ds_.add_multimaterial(index, params, units.one_over_stress(), resources);
		if (alphas_.size() != mus_.size() || alphas_.size() != Ds_.size())
			log_and_throw_error("{}: alphas, mus and Ds must have the same number of terms, not {}, {} and {}", name(), alphas_.size(), mus_.size(), Ds_.size());
	}

	std::map<std::string, Assembler::ParamFunc> UnconstrainedOgdenElasticity::parameters() const
	{
		std::map<std::string, ParamFunc> res;
		const auto &alphas = this->alphas();
		const auto &mus = this->mus();
		const auto &Ds = this->Ds();

		for (int i = 0; i < alphas.size(); ++i)
			res[fmt::format("alpha_{}", i)] = [&alphas, i](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
				return alphas[i](p, t, e);
			};

		for (int i = 0; i < mus.size(); ++i)
			res[fmt::format("mu_{}", i)] = [&mus, i](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
				return mus[i](p, t, e);
			};

		for (int i = 0; i < Ds.size(); ++i)
			res[fmt::format("D_{}", i)] = [&Ds, i](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
				return Ds[i](p, t, e);
			};
		return res;
	}

	// =========================================================================

	IncompressibleOgdenElasticity::IncompressibleOgdenElasticity()
		: coefficients_("c"), expoenents_("m"), bulk_modulus_("k")
	{
	}

	void IncompressibleOgdenElasticity::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		coefficients_.add_multimaterial(index, params, units.stress(), resources);
		expoenents_.add_multimaterial(index, params, "", resources);
		bulk_modulus_.add_multimaterial(index, params, units.stress(), resources);
		if (coefficients_.size() != expoenents_.size())
			log_and_throw_error("{}: c and m must have the same number of terms, not {} and {}", name(), coefficients_.size(), expoenents_.size());
	}

	std::map<std::string, Assembler::ParamFunc> IncompressibleOgdenElasticity::parameters() const
	{
		std::map<std::string, ParamFunc> res;

		const auto &coefficients = this->coefficients();
		const auto &expoenents = this->expoenents();
		const auto &k = this->bulk_modulus();

		for (int i = 0; i < coefficients.size(); ++i)
			res[fmt::format("c_{}", i)] = [&coefficients, i](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
				return coefficients[i](p, t, e);
			};

		for (int i = 0; i < expoenents.size(); ++i)
			res[fmt::format("m_{}", i)] = [&expoenents, i](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
				return expoenents[i](p, t, e);
			};

		res["k"] = [&k](const RowVectorNd &, const RowVectorNd &p, double t, int e) {
			return k(p, t, e);
		};

		return res;
	}
} // namespace polyfem::assembler
