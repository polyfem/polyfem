#pragma once

#include <polyfem/Common.hpp>
#include <polyfem/Units.hpp>
#include <polyfem/utils/Types.hpp>
#include <polyfem/utils/ExpressionValue.hpp>
#include <cstddef>
#include <map>
#include <memory>
#include <utility>

namespace polyfem::assembler
{
	inline constexpr const char *MATERIAL_ELEMENT_INDEX = "__polyfem_material_element_index";

	class GenericMatParam
	{
	public:
		GenericMatParam(const std::string &param_name);

		double operator()(const RowVectorNd &p, double t, int index) const;
		double operator()(double x, double y, double z, double t, int index) const;

		void add_multimaterial(const int index, const json &params, const std::string &unit_type, const io::ResourceIO &resources);
		bool is_constant() const;
		bool is_constant(const int index) const { return param_[index].is_constant(); }
		bool is_time_dependent() const;
		/// The value if it is the same everywhere, throws an error mentioning name otherwise.
		double uniform(const std::string &name) const;

	private:
		const std::string param_name_;
		bool has_different_constants_ = false;
		std::vector<utils::ExpressionValue> param_;
		std::size_t nonconstant_count_ = 0;
		std::size_t time_dependent_count_ = 0;

		friend class GenericMatParams;
	};

	class GenericMatParams
	{
	public:
		GenericMatParams(const std::string &param_name);

		const GenericMatParam &operator[](const size_t i) const { return params_[i]; }
		size_t size() const { return params_.size(); }

		void add_multimaterial(const int index, const json &params, const std::string &unit_type, const io::ResourceIO &resources);

	private:
		const std::string param_name_;
		std::vector<GenericMatParam> params_;
	};

	class ElasticityTensor
	{
	public:
		void resize(const int size);

		double operator()(int i, int j) const;
		double &operator()(int i, int j);

		/// Upper triangle, or the constants of an orthotropic (2D: Ex, Ey, nuXY, muXY;
		/// 3D: Ex, Ey, Ez, nuXY, nuXZ, nuYZ, muYZ, muZX, muXY) or
		/// transversely isotropic material (3D: Et, Ea, nu_t, nu_a, Ga).
		void set_from_entries(const std::vector<double> &entries);
		void set_from_lambda_mu(const double lambda, const double mu);
		void set_from_young_poisson(const double young, const double poisson);

		void set_orthotropic(
			double Ex, double Ey, double Ez,
			double nuXY, double nuXZ, double nuYZ,
			double muYZ, double muZX, double muXY);
		void set_orthotropic(double Ex, double Ey, double nuXY, double muXY);
		void set_transversely_isotropic(
			double Et, double Ea,
			double nu_t, double nu_a,
			double Ga);

		template <int DIM>
		double compute_stress(const std::array<double, DIM> &strain, const int j) const;

		/// Express the tensor in rotated axes, see FiberDirection::stiffness_rotation_voigt.
		void rotate_stiffness(const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6> &rotation_mtx_voigt);
		void unrotate_stiffness();

	private:
		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6> stiffness_tensor_;
		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6> reference_stiffness_tensor_;
		int size_;
	};

	class LameParameters
	{
	public:
		LameParameters();

		void add_multimaterial(const int index, const json &params, const bool is_volume, const std::string &stress_unit, const io::ResourceIO &resources);

		/// The parameters of the material are independent of position, time and element.
		bool is_constant(const int index) const;

		void lambda_mu(double px, double py, double pz, double x, double y, double z, double t, int el_id, double &lambda, double &mu) const;
		template <typename Param, typename Point>
		void lambda_mu(const Eigen::MatrixBase<Param> &param, const Eigen::MatrixBase<Point> &p, double t, int el_id, double &lambda, double &mu) const
		{
			assert(param.size() == 2 || param.size() == 3);
			assert(param.size() == p.size());
			lambda_mu(
				param(0), param(1), param.size() == 3 ? param(2) : 0.0,
				p(0), p(1), p.size() == 3 ? p(2) : 0.0,
				t,
				el_id, lambda, mu);
		}
		void lambda_mu(const Eigen::MatrixXd &param, const Eigen::MatrixXd &p, double t, int el_id, double &lambda, double &mu) const
		{
			lambda_mu<Eigen::MatrixXd, Eigen::MatrixXd>(param, p, t, el_id, lambda, mu);
		}
		bool is_time_dependent() const;
		/// The values if they are the same everywhere, throws an error mentioning name otherwise.
		void uniform(const std::string &name, double &lambda, double &mu) const;

		Eigen::MatrixXd lambda_mat_, mu_mat_;

	private:
		void set_default();
		void set_e_nu(const int index, const json &E, const json &nu, const std::string &stress_unit, const io::ResourceIO &resources);

		int size_;
		std::vector<utils::ExpressionValue> lambda_or_E_, mu_or_nu_;
		std::vector<bool> is_lambda_mu_; ///< per entry, whether it holds lambda, mu or E, nu
		bool is_uniform_ = true;         ///< the entries are constant and equal
	};

	class Density
	{
	public:
		Density();
		virtual ~Density() = default;

		/// Each material entry is independent of coordinates, time and index.
		/// Densities may differ between materials. Custom evaluators must override these queries.
		virtual bool is_constant() const;
		virtual bool is_time_dependent() const;

		virtual void add_multimaterial(const int index, const json &params, const std::string &density_unit, const io::ResourceIO &resources);

		/// The density if it is the same everywhere, throws an error mentioning name otherwise.
		double uniform(const std::string &name) const;

		virtual double operator()(double px, double py, double pz, double x, double y, double z, double t, int el_id) const;
		virtual double operator()(const Eigen::MatrixXd &param, const Eigen::MatrixXd &p, double t, int el_id) const
		{
			assert(param.size() == 2 || param.size() == 3);
			assert(param.size() == p.size());
			return (*this)(param(0), param(1), param.size() == 3 ? param(2) : 0.0,
						   p(0), p(1), p.size() == 3 ? p(2) : 0.0,
						   t, el_id);
		}

	private:
		void set_default();

		std::vector<utils::ExpressionValue> rho_;
		std::size_t nonconstant_count_ = 0;
		std::size_t time_dependent_count_ = 0;
		bool has_different_constants_ = false;
	};

	class NoDensity : public Density
	{
	public:
		using Density::operator();

		NoDensity() {}
		bool is_constant() const override { return true; }
		bool is_time_dependent() const override { return false; }

		void add_multimaterial(const int index, const json &params, const std::string &density_unit, const io::ResourceIO &resources) override
		{
			throw std::runtime_error("NoDensity does not support multimaterial");
		}

		double operator()(double px, double py, double pz, double x, double y, double z, double t, int el_id) const override
		{
			return 1.0;
		}
	};

	class ThermalMassDensity : public Density
	{
	public:
		using Density::operator();

		ThermalMassDensity();
		bool is_constant() const override;
		bool is_time_dependent() const override;

		void add_multimaterial(const int index, const json &params, const std::string &density_unit, const io::ResourceIO &resources) override;
		void add_multimaterial(const int index, const json &params, const std::string &density_unit, const std::string &heat_capacity_unit, const io::ResourceIO &resources);

		double operator()(double px, double py, double pz, double x, double y, double z, double t, int el_id) const override;
		double rho(const RowVectorNd &p, double t, int el_id) const;
		double heat_capacity(const RowVectorNd &p, double t, int el_id) const;

	private:
		GenericMatParam rho_;
		GenericMatParam heat_capacity_;
	};

	class FiberDirection
	{
	public:
		FiberDirection();
		virtual ~FiberDirection() = default;

		void resize(const int size);

		/// index_in_body is used by values per element, the elements are counted in every body
		void add_multimaterial(const int index, const json &params, const std::string &unit, const io::ResourceIO &resources, const int index_in_body = -1);

		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 1, 3, 3> operator()(double px, double py, double pz, double x, double y, double z, double t, int el_id) const;

		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 1, 3, 3> operator()(const Eigen::MatrixXd &param, const Eigen::MatrixXd &p, double t, int el_id) const
		{
			assert(param.size() == 2 || param.size() == 3);
			assert(param.size() == p.size());
			return (*this)(param(0), param(1), param.size() == 3 ? param(2) : 0.0,
						   p(0), p(1), p.size() == 3 ? p(2) : 0.0,
						   t, el_id);
		}

		/// Matrix K that rotates a stress in Voigt notation (xx, yy, zz, yz, xz, xy; in 2D xx, yy, xy)
		/// from the material axes, the columns of the rotation, to the global ones.
		/// A stiffness C, which acts on strains with doubled shear entries, becomes K C K^T.
		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 1, 6, 6> stiffness_rotation_voigt(double px, double py, double pz, double x, double y, double z, double t, int el_id) const;

		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 1, 6, 6> stiffness_rotation_voigt(const Eigen::MatrixXd &param, const Eigen::MatrixXd &p, double t, int el_id) const
		{
			assert(param.size() == 2 || param.size() == 3);
			assert(param.size() == p.size());
			return this->stiffness_rotation_voigt(param(0), param(1), param.size() == 3 ? param(2) : 0.0,
												  p(0), p(1), p.size() == 3 ? p(2) : 0.0,
												  t, el_id);
		}

		/// The element has a full rotation matrix.
		bool has_rotation(const int el_id) const { return entry(el_id).type == Type::Rotation; }
		/// The element has a single direction, from the input or from a file.
		bool is_vector(const int el_id) const { return entry(el_id).type == Type::Vector || entry(el_id).type == Type::File; }
		/// The direction of the material is independent of position, time and element.
		bool is_constant(const int index) const;
		/// The direction of the material depends on time.
		bool is_time_dependent(const int index) const;

	private:
		enum class Type
		{
			None, ///< identity
			Vector,
			Rotation,
			File, ///< per-element vectors bound by the global element id
		};

		struct Entry
		{
			Type type = Type::None;
			Eigen::Matrix<utils::ExpressionValue, Eigen::Dynamic, Eigen::Dynamic> dir;
			std::shared_ptr<const std::vector<Eigen::Vector3d>> per_el_fibers; ///< global el_id -> unit a0
		};

		const Entry &entry(const int el_id) const
		{
			assert(entries_.size() == 1 || el_id < entries_.size());
			return entries_.size() == 1 ? entries_[0] : entries_[el_id];
		}

		std::vector<Entry> entries_;
		int size_ = -1;

		/// Files read so far by path and field, shared by the elements that use them.
		std::map<std::pair<std::string, std::string>, std::shared_ptr<const std::vector<Eigen::Vector3d>>> files_;
	};

	/// Elasticity tensor given by E and nu, lambda and mu, or its entries, and the optional
	/// rotation of the material axes. Everything can differ between the elements and
	/// depend on position and time.
	class ElasticityTensorField
	{
	public:
		void resize(const int size);

		void add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources);

		/// Tensor in the global axes. tmp stores it if it is not constant.
		const ElasticityTensor &operator()(const RowVectorNd &p, double t, int el_id, ElasticityTensor &tmp) const;

		/// The tensor if it is the same everywhere, throws an error mentioning name otherwise.
		const ElasticityTensor &uniform(const std::string &name) const;

		/// The tensor of an element depends on time.
		bool is_time_dependent() const;

	private:
		void evaluate(const RowVectorNd &p, double t, int el_id, ElasticityTensor &res) const;

		int size_ = -1;
		LameParameters lame_params_;
		/// Entries of the elements that specify elasticity_tensor, null otherwise.
		std::vector<std::shared_ptr<const std::vector<utils::ExpressionValue>>> entries_;
		FiberDirection fiber_direction_;

		/// Constant tensors, evaluated and rotated once, and their index for every element.
		std::vector<ElasticityTensor> constant_tensors_;
		std::vector<int> constant_index_;
		static constexpr int VARIABLE = -1; ///< evaluated at every point
		static constexpr int UNSET = -2;    ///< element of another material
		int n_variable_ = 0;
		std::map<std::vector<double>, int> constant_ids_; ///< to store equal tensors once
	};

} // namespace polyfem::assembler
