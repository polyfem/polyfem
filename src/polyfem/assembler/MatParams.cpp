#include "MatParams.hpp"

#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/StringUtils.hpp> // utils::resolve_path
#include <iostream>
#include <sstream>
#include <algorithm>

namespace polyfem::assembler
{
	namespace
	{
		double convert_to_lambda(const bool is_volume, const double E, const double nu)
		{
			if (is_volume)
				return (E * nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));

			return (nu * E) / (1.0 - nu * nu);
		}

		// Reads a named VECTORS array under CELL_DATA from a legacy ASCII VTK
		// file. Returns one Eigen::Vector3d per cell, in file order.
		std::vector<Eigen::Vector3d> read_cell_vectors_legacy_vtk(
			std::istream &in,
			const std::string &description,
			const std::string &field_name)
		{
			std::vector<Eigen::Vector3d> out;
			std::string line;
			int n_cell_data = -1;
			bool found = false;

			while (std::getline(in, line))
			{
				std::istringstream ss(line);
				std::string tok;
				ss >> tok;
				if (tok == "CELL_DATA")
				{
					ss >> n_cell_data;
				}
				else if (tok == "VECTORS")
				{
					std::string name;
					ss >> name;
					if (name != field_name)
						continue;
					if (n_cell_data < 0)
						log_and_throw_error("VECTORS encountered before CELL_DATA in fiber VTK");
					out.resize(n_cell_data);
					for (int i = 0; i < n_cell_data; ++i)
					{
						if (!(in >> out[i].x() >> out[i].y() >> out[i].z()))
							log_and_throw_error(fmt::format(
								"Fiber VTK '{}' ended early: expected {} vectors", description, n_cell_data));
					}
					found = true;
					break;
				}
			}
			if (!found)
				log_and_throw_error(fmt::format(
					"VECTORS '{}' not found under CELL_DATA in {}", field_name, description));
			return out;
		}

		double convert_to_mu(const double E, const double nu)
		{
			return E / (2.0 * (1.0 + nu));
		}

		[[noreturn]] void throw_not_uniform(const std::string &material, const std::string &parameter)
		{
			log_and_throw_error(
				"The strong form of {} needs a constant {}, the same for all elements. It is used for the right-hand side of a given solution and for polygons with /space/advanced/integral_constraints 2, where 1 works for all materials.",
				material, parameter);
		}
	} // namespace

	GenericMatParam::GenericMatParam(const std::string &param_name)
		: param_name_(param_name)
	{
	}

	bool GenericMatParam::is_constant() const
	{
		return !param_.empty() && nonconstant_count_ == 0;
	}

	bool GenericMatParam::is_time_dependent() const
	{
		return param_.empty() || time_dependent_count_ != 0;
	}

	void GenericMatParam::add_multimaterial(const int index, const json &params, const std::string &unit_type, const io::ResourceIO &resources)
	{
		if (index == 0)
		{
			param_.clear();
			nonconstant_count_ = 0;
			time_dependent_count_ = 0;
		}

		for (int i = param_.size(); i <= index; ++i)
		{
			param_.emplace_back();
			param_.back().set_unit_type(unit_type);
		}

		if (params.count(param_name_))
		{
			const bool was_constant = param_[index].is_constant();
			const bool was_time_dependent = param_[index].is_time_dependent();
			param_[index].init(params[param_name_], resources);
			nonconstant_count_ -= !was_constant;
			nonconstant_count_ += !param_[index].is_constant();
			time_dependent_count_ -= was_time_dependent;
			time_dependent_count_ += param_[index].is_time_dependent();
			if (params.contains(MATERIAL_ELEMENT_INDEX))
				param_[index].set_index(params[MATERIAL_ELEMENT_INDEX]);
		}

		if (index == 0)
			has_different_constants_ = false;
		else if (param_[0].is_constant() && param_[index].is_constant())
			has_different_constants_ |= param_[0](0, 0, 0, 0) != param_[index](0, 0, 0, 0);
	}

	double GenericMatParam::uniform(const std::string &name) const
	{
		if (!is_constant() || has_different_constants_)
			throw_not_uniform(name, param_name_);
		return param_[0](0, 0, 0, 0);
	}

	double GenericMatParam::operator()(const RowVectorNd &p, double t, int index) const
	{
		const double x = p(0);
		const double y = p(1);
		const double z = p.size() == 3 ? p(2) : 0;

		return (*this)(x, y, z, t, index);
	}

	double GenericMatParam::operator()(double x, double y, double z, double t, int index) const
	{
		assert(param_.size() == 1 || index < param_.size());

		const auto &tmp_param = param_.size() == 1 ? param_[0] : param_[index];

		return tmp_param(x, y, z, t, index);
	}

	GenericMatParams::GenericMatParams(const std::string &param_name)
		: param_name_(param_name)
	{
	}

	void GenericMatParams::add_multimaterial(const int index, const json &params, const std::string &unit_type, const io::ResourceIO &resources)
	{
		if (index == 0)
			params_.clear();
		if (!params.contains(param_name_))
			return;

		std::vector<json> params_array = utils::json_as_array(params[param_name_]);
		if (params_array.size() != params_.size() && !params_.empty())
			log_and_throw_error("The materials have {} and {} values of {}, every body needs the same number", params_.size(), params_array.size(), param_name_);

		if (params_.empty())
			for (int i = 0; i < params_array.size(); ++i)
				params_.emplace_back(param_name_ + "_" + std::to_string(i));

		for (int i = 0; i < params_.size(); ++i)
		{
			for (int j = params_.at(i).param_.size(); j <= index; ++j)
			{
				params_.at(i).param_.emplace_back();
				params_.at(i).param_.back().set_unit_type(unit_type);
			}

			const bool was_constant = params_.at(i).param_[index].is_constant();
			const bool was_time_dependent = params_.at(i).param_[index].is_time_dependent();
			params_.at(i).param_[index].init(params_array[i], resources);
			params_.at(i).nonconstant_count_ -= !was_constant;
			params_.at(i).nonconstant_count_ += !params_.at(i).param_[index].is_constant();
			params_.at(i).time_dependent_count_ -= was_time_dependent;
			params_.at(i).time_dependent_count_ += params_.at(i).param_[index].is_time_dependent();
			if (params.contains(MATERIAL_ELEMENT_INDEX))
				params_.at(i).param_[index].set_index(params[MATERIAL_ELEMENT_INDEX]);
		}
	}

	void ElasticityTensor::resize(const int size)
	{
		if (size == 2)
			stiffness_tensor_.resize(3, 3);
		else
			stiffness_tensor_.resize(6, 6);

		stiffness_tensor_.setZero();

		size_ = size;
	}

	double ElasticityTensor::operator()(int i, int j) const
	{
		if (j < i)
		{
			std::swap(i, j);
		}

		assert(j >= i);
		return stiffness_tensor_(i, j);
	}

	double &ElasticityTensor::operator()(int i, int j)
	{
		if (j < i)
		{
			std::swap(i, j);
		}

		assert(j >= i);
		return stiffness_tensor_(i, j);
	}

	void ElasticityTensor::set_from_entries(const std::vector<double> &entries)
	{
		if (size_ == 2)
		{
			if (entries.size() == 4)
			{
				set_orthotropic(
					entries[0],
					entries[1],
					entries[2],
					entries[3]);

				return;
			}

			if (entries.size() != 6)
				log_and_throw_error("elasticity_tensor needs 4 (orthotropic) or 6 (upper triangle) entries in 2D, {} given", entries.size());

			(*this)(0, 0) = entries[0];
			(*this)(0, 1) = entries[1];
			(*this)(0, 2) = entries[2];

			(*this)(1, 1) = entries[3];
			(*this)(1, 2) = entries[4];

			(*this)(2, 2) = entries[5];
		}
		else
		{
			if (entries.size() == 5)
			{
				set_transversely_isotropic(
					entries[0],
					entries[1],
					entries[2],
					entries[3],
					entries[4]);

				return;
			}
			else if (entries.size() == 9)
			{
				set_orthotropic(
					entries[0],
					entries[1],
					entries[2],
					entries[3],
					entries[4],
					entries[5],
					entries[6],
					entries[7],
					entries[8]);

				return;
			}
			if (entries.size() != 21)
				log_and_throw_error("elasticity_tensor needs 5 (transversely isotropic), 9 (orthotropic) or 21 (upper triangle) entries in 3D, {} given", entries.size());

			(*this)(0, 0) = entries[0];
			(*this)(0, 1) = entries[1];
			(*this)(0, 2) = entries[2];
			(*this)(0, 3) = entries[3];
			(*this)(0, 4) = entries[4];
			(*this)(0, 5) = entries[5];

			(*this)(1, 1) = entries[6];
			(*this)(1, 2) = entries[7];
			(*this)(1, 3) = entries[8];
			(*this)(1, 4) = entries[9];
			(*this)(1, 5) = entries[10];

			(*this)(2, 2) = entries[11];
			(*this)(2, 3) = entries[12];
			(*this)(2, 4) = entries[13];
			(*this)(2, 5) = entries[14];

			(*this)(3, 3) = entries[15];
			(*this)(3, 4) = entries[16];
			(*this)(3, 5) = entries[17];

			(*this)(4, 4) = entries[18];
			(*this)(4, 5) = entries[19];

			(*this)(5, 5) = entries[20];
		}
	}

	void ElasticityTensor::set_from_lambda_mu(const double lambda, const double mu)
	{
		if (size_ == 2)
		{
			(*this)(0, 0) = 2 * mu + lambda;
			(*this)(0, 1) = lambda;
			(*this)(0, 2) = 0;

			(*this)(1, 1) = 2 * mu + lambda;
			(*this)(1, 2) = 0;

			(*this)(2, 2) = mu;
		}
		else
		{
			(*this)(0, 0) = 2 * mu + lambda;
			(*this)(0, 1) = lambda;
			(*this)(0, 2) = lambda;
			(*this)(0, 3) = 0;
			(*this)(0, 4) = 0;
			(*this)(0, 5) = 0;

			(*this)(1, 1) = 2 * mu + lambda;
			(*this)(1, 2) = lambda;
			(*this)(1, 3) = 0;
			(*this)(1, 4) = 0;
			(*this)(1, 5) = 0;

			(*this)(2, 2) = 2 * mu + lambda;
			(*this)(2, 3) = 0;
			(*this)(2, 4) = 0;
			(*this)(2, 5) = 0;

			(*this)(3, 3) = mu;
			(*this)(3, 4) = 0;
			(*this)(3, 5) = 0;

			(*this)(4, 4) = mu;
			(*this)(4, 5) = 0;

			(*this)(5, 5) = mu;
		}
	}

	void ElasticityTensor::set_from_young_poisson(const double young, const double nu)
	{
		if (size_ == 2)
		{
			stiffness_tensor_ << 1.0, nu, 0.0,
				nu, 1.0, 0.0,
				0.0, 0.0, (1.0 - nu) / 2.0;
			stiffness_tensor_ *= young / (1.0 - nu * nu);
		}
		else
		{
			assert(size_ == 3);
			const double v = nu;
			stiffness_tensor_ << 1. - v, v, v, 0, 0, 0,
				v, 1. - v, v, 0, 0, 0,
				v, v, 1. - v, 0, 0, 0,
				0, 0, 0, (1. - 2. * v) / 2., 0, 0,
				0, 0, 0, 0, (1. - 2. * v) / 2., 0,
				0, 0, 0, 0, 0, (1. - 2. * v) / 2.;
			stiffness_tensor_ *= young / ((1. + v) * (1. - 2. * v));
		}
	}

	void ElasticityTensor::set_orthotropic(
		double Ex, double Ey, double Ez,
		double nuXY, double nuXZ, double nuYZ,
		double muYZ, double muZX, double muXY)
	{
		assert(size_ == 3);

		// from https://www.efunda.com/formulae/solid_mechanics/mat_mechanics/hooke_orthotropic.cfm,
		// with the engineering shear strains 2 eps_ij instead of the tensor ones
		double nuYX = nuXY * Ey / Ex;
		double nuZX = nuXZ * Ez / Ex;
		double nuZY = nuYZ * Ez / Ey;

		Eigen::MatrixXd compliance;
		compliance.setZero(6, 6);
		compliance << 1 / Ex, -nuYX / Ey, -nuZX / Ez, 0, 0, 0,
			-nuXY / Ex, 1 / Ey, -nuZY / Ez, 0, 0, 0,
			-nuXZ / Ex, -nuYZ / Ey, 1 / Ez, 0, 0, 0,
			0, 0, 0, 1 / muYZ, 0, 0,
			0, 0, 0, 0, 1 / muZX, 0,
			0, 0, 0, 0, 0, 1 / muXY;
		stiffness_tensor_ = compliance.inverse();
	}

	void ElasticityTensor::set_orthotropic(double Ex, double Ey, double nuXY, double muXY)
	{
		assert(size_ == 2);

		// from https://www.efunda.com/formulae/solid_mechanics/mat_mechanics/hooke_orthotropic.cfm,
		// with the engineering shear strains 2 eps_ij instead of the tensor ones
		double nuYX = nuXY * Ey / Ex;

		Eigen::MatrixXd compliance;
		compliance.setZero(3, 3);
		compliance << 1.0 / Ex, -nuYX / Ey, 0.0,
			-nuXY / Ex, 1.0 / Ey, 0.0,
			0.0, 0.0, 1.0 / muXY;
		stiffness_tensor_ = compliance.inverse();
	}

	void ElasticityTensor::set_transversely_isotropic(
		double Et, double Ea,
		double nu_t, double nu_a,
		double Ga)
	{
		assert(size_ == 3);

		// from https://osupdocs.forestry.oregonstate.edu/index.php/Transversely_Isotropic_Material
		Eigen::MatrixXd compliance;
		compliance.setZero(6, 6);
		compliance << 1 / Et, -nu_t / Et, -nu_a / Ea, 0, 0, 0,
			-nu_t / Et, 1 / Et, -nu_a / Ea, 0, 0, 0,
			-nu_a / Ea, -nu_a / Ea, 1 / Ea, 0, 0, 0,
			0, 0, 0, 1 / Ga, 0, 0,
			0, 0, 0, 0, 1 / Ga, 0,
			0, 0, 0, 0, 0, (2 * (1 + nu_t)) / Et;
		stiffness_tensor_ = compliance.inverse();
	}

	template <int DIM>
	double ElasticityTensor::compute_stress(const std::array<double, DIM> &strain, const int j) const
	{
		double res = 0;

		for (int k = 0; k < DIM; ++k)
			res += (*this)(j, k) * strain[k];

		return res;
	}

	void ElasticityTensor::rotate_stiffness(const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6> &rotation_mtx_voigt)
	{
		reference_stiffness_tensor_ = stiffness_tensor_;
		// Some forms of the constants only set the upper triangle.
		const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6> symmetric = stiffness_tensor_.selfadjointView<Eigen::Upper>();
		stiffness_tensor_ = rotation_mtx_voigt * symmetric * rotation_mtx_voigt.transpose();
	}

	void ElasticityTensor::unrotate_stiffness()
	{
		stiffness_tensor_ = reference_stiffness_tensor_;
	}

	LameParameters::LameParameters()
	{
		size_ = -1;
		set_default();
	}

	void LameParameters::set_default()
	{
		lambda_or_E_.assign(1, utils::ExpressionValue());
		lambda_or_E_[0].init(1.0);
		mu_or_nu_.assign(1, utils::ExpressionValue());
		mu_or_nu_[0].init(1.0);
		is_lambda_mu_.assign(1, true);
		is_uniform_ = true;
	}

	bool LameParameters::is_constant(const int index) const
	{
		return lambda_or_E_[index].is_constant() && mu_or_nu_[index].is_constant();
	}

	void LameParameters::lambda_mu(double px, double py, double pz, double x, double y, double z, double t, int el_id, double &lambda, double &mu) const
	{
		assert(lambda_or_E_.size() == 1 || el_id < lambda_or_E_.size());
		assert(mu_or_nu_.size() == 1 || el_id < mu_or_nu_.size());
		assert(size_ == 2 || size_ == 3);

		const int index = lambda_or_E_.size() == 1 ? 0 : el_id;
		const auto &tmp1 = lambda_or_E_[index];
		const auto &tmp2 = mu_or_nu_[index];

		double llambda = tmp1(x, y, z, t, el_id);
		double mmu = tmp2(x, y, z, t, el_id);

		if (!is_lambda_mu_[index])
		{
			lambda = convert_to_lambda(size_ == 3, llambda, mmu);
			mu = convert_to_mu(llambda, mmu);
		}
		else
		{
			lambda = llambda;
			mu = mmu;
		}

		if (el_id >= 0 && lambda_mat_.size() > el_id && mu_mat_.size() > el_id)
		{
			lambda = lambda_mat_(el_id);
			mu = mu_mat_(el_id);
		}

		assert(!std::isnan(lambda));
		assert(!std::isnan(mu));
		// lambda is infinite for nu = 0.5 in 3D, which mixed formulations accept.
		assert(!std::isinf(mu));
	}

	bool LameParameters::is_time_dependent() const
	{
		const auto depends_on_time = [](const utils::ExpressionValue &value) { return value.is_time_dependent(); };
		return std::any_of(lambda_or_E_.begin(), lambda_or_E_.end(), depends_on_time)
			   || std::any_of(mu_or_nu_.begin(), mu_or_nu_.end(), depends_on_time);
	}

	void LameParameters::add_multimaterial(const int index, const json &params, const bool is_volume, const std::string &stress_unit, const io::ResourceIO &resources)
	{
		const int size = is_volume ? 3 : 2;
		assert(size_ == -1 || size == size_);
		size_ = size;

		if (index == 0)
			set_default();
		for (int i = lambda_or_E_.size(); i <= index; ++i)
		{
			lambda_or_E_.emplace_back();
			lambda_or_E_.back().set_unit_type(stress_unit);
			mu_or_nu_.emplace_back();
			mu_or_nu_.back().set_unit_type("");
			is_lambda_mu_.push_back(true);
		}

		if (params.count("young"))
		{
			set_e_nu(index, params["young"], params["nu"], stress_unit, resources);
		}
		else if (params.count("E"))
		{
			set_e_nu(index, params["E"], params["nu"], stress_unit, resources);
		}
		else if (params.count("lambda"))
		{
			lambda_or_E_[index].init(params["lambda"], resources);
			mu_or_nu_[index].init(params["mu"], resources);

			lambda_or_E_[index].set_unit_type(stress_unit);
			mu_or_nu_[index].set_unit_type(stress_unit);
			is_lambda_mu_[index] = true;
		}

		if (params.contains(MATERIAL_ELEMENT_INDEX))
		{
			lambda_or_E_[index].set_index(params[MATERIAL_ELEMENT_INDEX]);
			mu_or_nu_[index].set_index(params[MATERIAL_ELEMENT_INDEX]);
		}

		is_uniform_ = is_uniform_ && is_constant(index);
		if (is_uniform_ && index > 0)
		{
			double lambda, mu, first_lambda, first_mu;
			lambda_mu(0, 0, 0, 0, 0, 0, 0, index, lambda, mu);
			lambda_mu(0, 0, 0, 0, 0, 0, 0, 0, first_lambda, first_mu);
			is_uniform_ = lambda == first_lambda && mu == first_mu;
		}
	}

	void LameParameters::uniform(const std::string &name, double &lambda, double &mu) const
	{
		const auto all_equal = [](const Eigen::MatrixXd &values) { return values.size() == 0 || (values.array() == values(0)).all(); };
		if (!is_uniform_ || !all_equal(lambda_mat_) || !all_equal(mu_mat_))
			throw_not_uniform(name, "lambda and mu");
		lambda_mu(0, 0, 0, 0, 0, 0, 0, 0, lambda, mu);
	}

	void LameParameters::set_e_nu(const int index, const json &E, const json &nu, const std::string &stress_unit, const io::ResourceIO &resources)
	{
		// TODO: conversion is always called
		is_lambda_mu_[index] = false;
		lambda_or_E_[index].init(E, resources);
		mu_or_nu_[index].init(nu, resources);

		lambda_or_E_[index].set_unit_type(stress_unit);
		// nu has no unit
		mu_or_nu_[index].set_unit_type("");
	}

	Density::Density()
	{
		set_default();
	}

	void Density::set_default()
	{
		rho_.assign(1, utils::ExpressionValue());
		rho_[0].init(1.0);
		nonconstant_count_ = 0;
		time_dependent_count_ = 0;
		has_different_constants_ = false;
	}

	bool Density::is_constant() const
	{
		return nonconstant_count_ == 0;
	}

	bool Density::is_time_dependent() const
	{
		return time_dependent_count_ != 0;
	}

	double Density::operator()(double px, double py, double pz, double x, double y, double z, double t, int el_id) const
	{
		assert(rho_.size() == 1 || el_id < rho_.size());

		const auto &tmp = rho_.size() == 1 ? rho_[0] : rho_[el_id];
		const double res = tmp(x, y, z, t, el_id);
		assert(!std::isnan(res));
		assert(!std::isinf(res));
		return res;
	}

	void Density::add_multimaterial(const int index, const json &params, const std::string &density_unit, const io::ResourceIO &resources)
	{
		if (index == 0)
			set_default();
		for (int i = rho_.size(); i <= index; ++i)
		{
			rho_.emplace_back();
			rho_.back().init(1.0);
		}

		const bool was_constant = rho_[index].is_constant();
		const bool was_time_dependent = rho_[index].is_time_dependent();
		if (params.count("rho"))
		{
			rho_[index].init(params["rho"], resources);
		}
		else if (params.count("density"))
		{
			rho_[index].init(params["density"], resources);
		}
		if (params.contains(MATERIAL_ELEMENT_INDEX))
			rho_[index].set_index(params[MATERIAL_ELEMENT_INDEX]);

		rho_[index].set_unit_type(density_unit);
		nonconstant_count_ -= !was_constant;
		nonconstant_count_ += !rho_[index].is_constant();
		time_dependent_count_ -= was_time_dependent;
		time_dependent_count_ += rho_[index].is_time_dependent();
		if (rho_[0].is_constant() && rho_[index].is_constant())
			has_different_constants_ |= rho_[0](0, 0, 0, 0) != rho_[index](0, 0, 0, 0);
	}

	double Density::uniform(const std::string &name) const
	{
		if (nonconstant_count_ > 0 || has_different_constants_)
			throw_not_uniform(name, "density");
		return rho_[0](0, 0, 0, 0);
	}

	ThermalMassDensity::ThermalMassDensity()
		: rho_("rho"), heat_capacity_("heat_capacity")
	{
	}

	bool ThermalMassDensity::is_constant() const
	{
		return rho_.is_constant() && heat_capacity_.is_constant();
	}

	bool ThermalMassDensity::is_time_dependent() const
	{
		return rho_.is_time_dependent() || heat_capacity_.is_time_dependent();
	}

	void ThermalMassDensity::add_multimaterial(const int index, const json &params, const std::string &density_unit, const io::ResourceIO &resources)
	{
		add_multimaterial(index, params, density_unit, "", resources);
	}

	void ThermalMassDensity::add_multimaterial(const int index, const json &params, const std::string &density_unit, const std::string &heat_capacity_unit, const io::ResourceIO &resources)
	{
		rho_.add_multimaterial(index, params, density_unit, resources);
		heat_capacity_.add_multimaterial(index, params, heat_capacity_unit, resources);
	}

	double ThermalMassDensity::operator()(double px, double py, double pz, double x, double y, double z, double t, int el_id) const
	{
		const double rho = rho_(x, y, z, t, el_id);
		const double heat_capacity = heat_capacity_(x, y, z, t, el_id);
		const double res = rho * heat_capacity;
		assert(!std::isnan(res));
		assert(!std::isinf(res));
		return res;
	}

	double ThermalMassDensity::rho(const RowVectorNd &p, double t, int el_id) const
	{
		return rho_(p, t, el_id);
	}

	double ThermalMassDensity::heat_capacity(const RowVectorNd &p, double t, int el_id) const
	{
		return heat_capacity_(p, t, el_id);
	}

	FiberDirection::FiberDirection()
	{
	}

	void FiberDirection::resize(const int size)
	{
		assert(size == 2 || size == 3);
		assert(entries_.empty() || size == size_);
		size_ = size;
	}

	bool FiberDirection::is_constant(const int index) const
	{
		const Entry &e = entry(index);
		return e.type != Type::File && std::all_of(e.dir.data(), e.dir.data() + e.dir.size(), [](const auto &v) { return v.is_constant(); });
	}

	bool FiberDirection::is_time_dependent(const int index) const
	{
		const Entry &e = entry(index);
		return e.type != Type::File && std::any_of(e.dir.data(), e.dir.data() + e.dir.size(), [](const auto &v) { return v.is_time_dependent(); });
	}

	Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 1, 3, 3> FiberDirection::operator()(double px, double py, double pz, double x, double y, double z, double t, int el_id) const
	{
		const Entry &e = entry(el_id);
		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 1, 3, 3> res;

		if (e.type == Type::None)
		{
			res.setIdentity(size_, size_);
			return res;
		}

		// Per-element fiber file: bound by global el_id, returned as a size_ x 1
		// column vector so downstream is_a_vector logic is unchanged.
		if (e.type == Type::File)
		{
			const std::vector<Eigen::Vector3d> &fibers = *e.per_el_fibers;
			if (el_id < 0 || el_id >= static_cast<int>(fibers.size()))
				log_and_throw_error(fmt::format(
					"Fiber el_id {} out of range [0,{})", el_id, fibers.size()));
			res.resize(size_, 1);
			for (int i = 0; i < size_; ++i)
				res(i, 0) = fibers[el_id](i);
			return res;
		}

		res.resize(e.dir.rows(), e.dir.cols());
		for (int i = 0; i < e.dir.rows(); ++i)
		{
			for (int j = 0; j < e.dir.cols(); ++j)
			{
				res(i, j) = e.dir(i, j)(x, y, z, t, el_id);

				assert(!std::isnan(res(i, j)));
				assert(!std::isinf(res(i, j)));
			}
		}
		return res;
	}

	Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 1, 6, 6> FiberDirection::stiffness_rotation_voigt(double px, double py, double pz, double x, double y, double z, double t, int el_id) const
	{
		const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 1, 3, 3> rot = (*this)(px, py, pz, x, y, z, t, el_id);
		if (rot.rows() != rot.cols())
			log_and_throw_error("The rotation of an elasticity tensor needs a matrix as fiber_direction, a vector is given");
		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 1, 6, 6> res;

		if (rot.rows() == 2)
		{
			res.resize(3, 3);
			res << rot(0, 0) * rot(0, 0), rot(0, 1) * rot(0, 1), 2 * rot(0, 0) * rot(0, 1),
				rot(1, 0) * rot(1, 0), rot(1, 1) * rot(1, 1), 2 * rot(1, 0) * rot(1, 1),
				rot(0, 0) * rot(1, 0), rot(0, 1) * rot(1, 1), rot(0, 0) * rot(1, 1) + rot(0, 1) * rot(1, 0);
		}
		else
		{
			assert(rot.rows() == 3);
			res.resize(6, 6);
			res << rot(0, 0) * rot(0, 0), rot(0, 1) * rot(0, 1), rot(0, 2) * rot(0, 2), 2 * rot(0, 1) * rot(0, 2), 2 * rot(0, 0) * rot(0, 2), 2 * rot(0, 0) * rot(0, 1),
				rot(1, 0) * rot(1, 0), rot(1, 1) * rot(1, 1), rot(1, 2) * rot(1, 2), 2 * rot(1, 1) * rot(1, 2), 2 * rot(1, 0) * rot(1, 2), 2 * rot(1, 0) * rot(1, 1),
				rot(2, 0) * rot(2, 0), rot(2, 1) * rot(2, 1), rot(2, 2) * rot(2, 2), 2 * rot(2, 1) * rot(2, 2), 2 * rot(2, 0) * rot(2, 2), 2 * rot(2, 0) * rot(2, 1),
				rot(1, 0) * rot(2, 0), rot(1, 1) * rot(2, 1), rot(1, 2) * rot(2, 2), rot(1, 1) * rot(2, 2) + rot(1, 2) * rot(2, 1), rot(1, 0) * rot(2, 2) + rot(1, 2) * rot(2, 0), rot(1, 0) * rot(2, 1) + rot(1, 1) * rot(2, 0),
				rot(0, 0) * rot(2, 0), rot(0, 1) * rot(2, 1), rot(0, 2) * rot(2, 2), rot(0, 1) * rot(2, 2) + rot(0, 2) * rot(2, 1), rot(0, 0) * rot(2, 2) + rot(0, 2) * rot(2, 0), rot(0, 0) * rot(2, 1) + rot(0, 1) * rot(2, 0),
				rot(0, 0) * rot(1, 0), rot(0, 1) * rot(1, 1), rot(0, 2) * rot(1, 2), rot(0, 1) * rot(1, 2) + rot(0, 2) * rot(1, 1), rot(0, 0) * rot(1, 2) + rot(0, 2) * rot(1, 0), rot(0, 0) * rot(1, 1) + rot(0, 1) * rot(1, 0);
		}

		return res;
	}

	void FiberDirection::add_multimaterial(const int index, const json &dir, const std::string &unit, const io::ResourceIO &resources, const int index_in_body)
	{
		if (index == 0)
		{
			entries_.clear();
			files_.clear();
		}
		if (entries_.size() <= index)
			entries_.resize(index + 1);
		Entry &e = entries_[index];
		e = Entry();

		// Per-element fiber file:
		//   { "type": "per_element_file", "path": "...vtk", "field": "FIB_DIR1" }
		// Read once at setup, bound by global el_id, normalized at load.
		// NOTE: a JSON object with keys {type, path, field} reports size() == 3, so
		// this MUST precede the size-based checks below to avoid being misread as a
		// 3-component vector.
		if (dir.is_object() && dir.value("type", std::string()) == "per_element_file")
		{
			const std::string field = dir.value("field", std::string("FIB_DIR1"));
			const std::string path = dir.at("path").get<std::string>();

			auto &file = files_[{resources.canonical_path(path), field}];
			if (!file)
			{
				const std::string description = resources.describe(path);
				auto input = resources.open(path, false);

				auto fibers = std::make_shared<std::vector<Eigen::Vector3d>>(read_cell_vectors_legacy_vtk(*input, description, field));
				for (auto &v : *fibers)
				{
					const double n = v.norm();
					if (n < 1e-12)
						log_and_throw_error("Zero-length fiber vector in per-element file");
					v /= n;
				}
				logger().info("FiberDirection: loaded {} per-element fibers ('{}') from {}",
							  fibers->size(), field, description);
				file = fibers;
			}
			e.type = Type::File; // a direction vector, not a rotation matrix
			e.per_el_fibers = file;
			return;
		}

		if (dir.empty())
			return;

		const auto check_size = [&](const int size) {
			if (size != size_)
				log_and_throw_error("fiber_direction {} has {} components, but the problem is in {}D", dir.dump(), size, size_);
		};

		if (dir.size() == 3 || dir.size() == 2)
		{
			const int size = dir.size();
			const int other_size = dir[0].is_array() ? size : 1;

			check_size(size);
			e.dir.resize(size, other_size);
			for (int i = 0; i < size; ++i)
			{
				if (other_size == 1)
				{
					if (dir[i].is_array())
					{
						log_and_throw_error(fmt::format("Fiber must be a {} vector, row {} is {}", size, i, dir[i].dump()));
					}
					e.dir(i, 0).init(dir[i], resources);
					e.dir(i, 0).set_unit_type(unit);
					continue;
				}
				if (dir[i].size() != size)
				{
					log_and_throw_error(fmt::format("Fiber must be {}x{}, row {} is {}", size, other_size, i, dir[i].dump()));
				}
				for (int j = 0; j < size; ++j)
				{
					e.dir(i, j).init(dir[i][j], resources);
					e.dir(i, j).set_unit_type(unit);
				}
			}
			e.type = other_size == 1 ? Type::Vector : Type::Rotation;
		}
		else if (dir.size() == 9 || dir.size() == 4)
		{
			const int size = dir.size() == 9 ? 3 : 2;
			check_size(size);
			e.dir.resize(size, size);
			for (int i = 0; i < size; ++i)
			{
				for (int j = 0; j < size; ++j)
				{
					e.dir(i, j).init(dir[i * size + j], resources);
					e.dir(i, j).set_unit_type(unit);
				}
			}
			e.type = Type::Rotation;
		}
		else
		{
			log_and_throw_error("Fiber direction must be a 3x3 or 2x2 matrix");
		}

		if (index_in_body >= 0)
			for (int i = 0; i < e.dir.size(); ++i)
				e.dir(i).set_index(index_in_body);
	}

	void ElasticityTensorField::resize(const int size)
	{
		size_ = size;
		fiber_direction_.resize(size);
	}

	void ElasticityTensorField::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		assert(size_ == 2 || size_ == 3);

		if (index == 0)
		{
			entries_.clear();
			constant_index_.clear();
			constant_tensors_.clear();
			constant_ids_.clear();
			n_variable_ = 0;
		}
		if (entries_.size() <= index)
		{
			entries_.resize(index + 1);
			constant_index_.resize(index + 1, UNSET);
		}

		lame_params_.add_multimaterial(index, params, size_ == 3, units.stress(), resources);
		entries_[index].reset();
		if (constant_index_[index] == VARIABLE)
			--n_variable_;
		bool is_constant = lame_params_.is_constant(index);

		if (params.contains("elasticity_tensor") && !params["elasticity_tensor"].empty())
		{
			const std::vector<json> values = utils::json_as_array(params["elasticity_tensor"]);
			// The short forms contain Poisson's ratios, see ElasticityTensor::set_from_entries.
			const auto is_poisson_ratio = [&](const int i) {
				if (size_ == 2)
					return values.size() == 4 && i == 2;
				return (values.size() == 5 && (i == 2 || i == 3)) || (values.size() == 9 && i >= 3 && i <= 5);
			};

			auto entries = std::make_shared<std::vector<utils::ExpressionValue>>(values.size());
			is_constant = true;
			for (int i = 0; i < values.size(); ++i)
			{
				(*entries)[i].init(values[i], resources);
				(*entries)[i].set_unit_type(is_poisson_ratio(i) ? "" : units.stress());
				if (params.contains(MATERIAL_ELEMENT_INDEX))
					(*entries)[i].set_index(params[MATERIAL_ELEMENT_INDEX]);
				is_constant = is_constant && (*entries)[i].is_constant();
			}
			entries_[index] = entries;
		}

		fiber_direction_.add_multimaterial(index, params.value("fiber_direction", json::array()), units.length(), resources, params.value(MATERIAL_ELEMENT_INDEX, -1));
		if (fiber_direction_.is_vector(index))
			log_and_throw_error("fiber_direction of {} must be a {}x{} matrix with the material axes as columns, not a vector or a file", params.value("type", "an elasticity tensor"), size_, size_);
		is_constant = is_constant && fiber_direction_.is_constant(index);

		// Checks the number of entries, also if they are not constant.
		ElasticityTensor tensor;
		if (!is_constant)
		{
			if (entries_[index])
			{
				tensor.resize(size_);
				tensor.set_from_entries(std::vector<double>(entries_[index]->size(), 1));
			}
			constant_index_[index] = VARIABLE;
			++n_variable_;
			return;
		}

		evaluate(RowVectorNd::Zero(size_), 0, index, tensor);
		std::vector<double> key;
		const int n = size_ == 2 ? 3 : 6;
		for (int i = 0; i < n; ++i)
			for (int j = i; j < n; ++j)
			{
				key.push_back(tensor(i, j));
				if (!std::isfinite(key.back()))
					log_and_throw_error("The elasticity tensor given by {} is not finite", params.dump());
			}
		const auto [it, is_new] = constant_ids_.emplace(std::move(key), constant_tensors_.size());
		if (is_new)
			constant_tensors_.push_back(tensor);
		constant_index_[index] = it->second;
		entries_[index].reset();
	}

	void ElasticityTensorField::evaluate(const RowVectorNd &p, double t, int el_id, ElasticityTensor &res) const
	{
		const int index = entries_.size() == 1 ? 0 : el_id;
		const double z = p.size() == 3 ? p(2) : 0;

		res.resize(size_);
		if (entries_[index])
		{
			std::vector<double> values;
			for (const auto &entry : *entries_[index])
				values.push_back(entry(p(0), p(1), z, t, el_id));
			res.set_from_entries(values);
		}
		else
		{
			double lambda, mu;
			lame_params_.lambda_mu(p, p, t, el_id, lambda, mu);
			res.set_from_lambda_mu(lambda, mu);
		}

		if (fiber_direction_.has_rotation(el_id))
			res.rotate_stiffness(fiber_direction_.stiffness_rotation_voigt(p, p, t, el_id));
	}

	const ElasticityTensor &ElasticityTensorField::operator()(const RowVectorNd &p, double t, int el_id, ElasticityTensor &tmp) const
	{
		assert(constant_index_.size() == 1 || el_id < constant_index_.size());
		const int id = constant_index_[constant_index_.size() == 1 ? 0 : el_id];
		if (id >= 0)
			return constant_tensors_[id];

		evaluate(p, t, el_id, tmp);
		return tmp;
	}

	const ElasticityTensor &ElasticityTensorField::uniform(const std::string &name) const
	{
		if (n_variable_ > 0 || constant_tensors_.size() != 1)
			throw_not_uniform(name, "elasticity tensor");

		return constant_tensors_[0];
	}

	bool ElasticityTensorField::is_time_dependent() const
	{
		if (n_variable_ == 0)
			return false;
		if (lame_params_.is_time_dependent())
			return true;

		for (int i = 0; i < constant_index_.size(); ++i)
		{
			if (constant_index_[i] != VARIABLE)
				continue;
			if (entries_[i] && std::any_of(entries_[i]->begin(), entries_[i]->end(), [](const auto &v) { return v.is_time_dependent(); }))
				return true;
			if (fiber_direction_.is_time_dependent(i))
				return true;
		}
		return false;
	}

	// template instantiation
	template double ElasticityTensor::compute_stress<3>(const std::array<double, 3> &strain, const int j) const;
	template double ElasticityTensor::compute_stress<6>(const std::array<double, 6> &strain, const int j) const;

} // namespace polyfem::assembler
