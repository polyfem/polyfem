#pragma once

#include <polyfem/assembler/GenericElastic.hpp>
#include <polyfem/assembler/MatParams.hpp>

#include <cmath>
#include <string>

namespace polyfem::assembler
{
	/// The isometric energy W(F) = w (|F|^2 + h(det F)) / n, measured from the rest
	/// pose, with an inversion barrier h: h(y) = -2 log y ("log", the default) or
	/// h(y) = 2 / y ("inverse"). Its minimum over F is reached exactly at the
	/// rotations, where W = w (dim + h(1)) / n; n is that value (dim for "log",
	/// dim + 2 for "inverse") if normalized, else 1. Unlike AMIPS it is not
	/// invariant under scaling: it penalizes changes of size with respect to the
	/// rest mesh as well as changes of shape.
	///
	/// Choosing this material makes the solver use solver::BernsteinIsometricForm,
	/// an upper bound of the energy on the Bernstein coefficients of det J, in
	/// place of the elastic form. Evaluated pointwise (output), it is W above.
	class JensenIsometricEnergy : public GenericElastic<JensenIsometricEnergy>
	{
	public:
		enum class Barrier
		{
			Log,    ///< h(y) = -2 log y
			Inverse ///< h(y) = 2 / y
		};

		JensenIsometricEnergy();

		void add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources) override;

		std::string name() const override { return "JensenIsometric"; }
		/// weight, normalized, and barrier (0 for "log", 1 for "inverse").
		std::map<std::string, ParamFunc> parameters() const override;

		bool allow_inversion() const override { return false; }

		Barrier barrier() const { return barrier_; }

		/// Value of |F|^2 + h(det F) at the rotations (its minimum).
		static double rest_value(const int dim, const Barrier barrier) { return dim + (barrier == Barrier::Inverse ? 2 : 0); }

		template <typename T>
		T elastic_energy(
			const RowVectorNd &p,
			const double t,
			const int el_id,
			const DefGradMatrix<T> &def_grad) const
		{
			using std::log;
			const T det = polyfem::utils::determinant(def_grad);
			if (det <= 0)
				return T(std::nan(""));
			const T h = barrier_ == Barrier::Inverse ? T(2) / det : T(-2) * log(det);
			const double normalization = normalized_(p, t, el_id) != 0 ? rest_value(size(), barrier_) : 1;
			return T(weight_(p, t, el_id) / normalization) * ((def_grad.transpose() * def_grad).trace() + h);
		}

	private:
		GenericMatParam weight_{"weight"};
		GenericMatParam normalized_{"normalized"};
		Barrier barrier_ = Barrier::Log;
		bool barrier_set_ = false;
	};
} // namespace polyfem::assembler
