#include <polyfem/optimization/forms/SpatialIntegralForms.hpp>

#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>
#include <polyfem/io/Evaluator.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include <polyfem/utils/IntegrableFunctional.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/assembler/Mass.hpp>
#include <polyfem/solver/NLProblem.hpp>
#include <polyfem/solver/NLHomoProblem.hpp>
#include <polyfem/optimization/DiffCache.hpp>

#include <Eigen/Core>

#include <cassert>
#include <memory>
#include <string>

using namespace polyfem::utils;

namespace polyfem::solver
{
	namespace
	{
		bool delta(int i, int j)
		{
			return (i == j) ? true : false;
		}

		double dot(const Eigen::MatrixXd &A, const Eigen::MatrixXd &B) { return (A.array() * B.array()).sum(); }

		/// The gradient of |s|^power is this factor times s; it is 0 for s = 0, where pow() may be infinite.
		double norm_power_factor(const double squared_norm, const double power)
		{
			return squared_norm > 0 ? power * pow(squared_norm, power / 2. - 1.) : 0;
		}

		Eigen::VectorXd reduced_to_full_shape_derivative(
			const StiffnessMatrix &basis_nodes_to_gbasis_nodes,
			const Eigen::MatrixXd &disp_grad,
			const Eigen::VectorXd &adjoint_full,
			const int n_bases,
			const int dim)
		{
			assert(disp_grad.rows() == dim);
			assert(disp_grad.cols() == dim);
			assert(adjoint_full.size() == n_bases * dim);
			assert(basis_nodes_to_gbasis_nodes.cols() == n_bases * dim);

			Eigen::VectorXd term;
			term.setZero(n_bases * dim);
			for (int i = 0; i < n_bases; i++)
				term.segment(i * dim, dim) += disp_grad.transpose() * adjoint_full.segment(i * dim, dim);

			return basis_nodes_to_gbasis_nodes * term;
		}

		class LocalThreadScalarStorage
		{
		public:
			double val;
			assembler::ElementAssemblyValues vals;
			QuadratureVector da;

			LocalThreadScalarStorage()
			{
				val = 0;
			}
		};

		class LocalThreadVecStorage
		{
		public:
			Eigen::MatrixXd vec;
			assembler::ElementAssemblyValues vals;
			QuadratureVector da;

			LocalThreadVecStorage(const int size)
			{
				vec.resize(size, 1);
				vec.setZero();
			}
		};
	} // namespace

	double SpatialIntegralForm::value_unweighted_step(const int time_step, const Eigen::VectorXd &x) const
	{
		assert(time_step < diff_cache_->size());
		return AdjointTools::integrate_objective(*varform_, get_integral_functional(), diff_cache_->u(time_step), ids_, spatial_integral_type_, time_step);
	}

	void SpatialIntegralForm::compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		assert(time_step < diff_cache_->size());
		gradv = weight() * variable_to_simulations_.apply_parametrization_jacobian(ParameterType::Shape, *varform_, x, [this, time_step, &x]() {
			Eigen::VectorXd term;
			AdjointTools::compute_shape_derivative_functional_term(*this->varform_, this->diff_cache_->u(time_step), this->get_integral_functional(), this->ids_, this->spatial_integral_type_, term, time_step);
			return term;
		});
		gradv += variable_to_simulations_.apply_parametrization_jacobian(ParameterType::PeriodicShape, *varform_, x, [this, time_step, &x]() {
			Eigen::VectorXd term;
			AdjointTools::compute_shape_derivative_functional_term(*this->varform_, this->diff_cache_->u(time_step), this->get_integral_functional(), this->ids_, this->spatial_integral_type_, term, time_step);
			term *= this->weight();

			const Eigen::VectorXd adjoint_rhs = this->compute_adjoint_rhs_step(time_step, x, *varform_, *diff_cache_);

			const Eigen::VectorXd full_shape_deriv = reduced_to_full_shape_derivative(
				diff_cache_->basis_nodes_to_gbasis_nodes(),
				diff_cache_->disp_grad(),
				adjoint_rhs,
				varform_->primary_space().n_bases,
				varform_->get_mesh().dimension());

			term += utils::flatten(utils::unflatten(full_shape_deriv, varform_->get_mesh().dimension())(varform_->primitive_to_node(), Eigen::all));

			return term;
		});
	}

	Eigen::VectorXd SpatialIntegralForm::compute_adjoint_rhs_step(const int time_step, const Eigen::VectorXd &x, const varform::DifferentiableVarForm &varform, const DiffCache &diff_cache) const
	{
		if (&varform != varform_.get())
			return Eigen::VectorXd::Zero(varform.primary_space().ndof());

		assert(time_step < diff_cache.size());

		Eigen::VectorXd rhs;
		AdjointTools::dJ_du_step(varform, get_integral_functional(), diff_cache.u(time_step), ids_, spatial_integral_type_, time_step, rhs);

		return rhs * weight();
	}

	IntegrableFunctional ElasticEnergyForm::get_integral_functional() const
	{
		IntegrableFunctional j;

		const std::string formulation = varform_->primary_assembler().name();

		j.set_j([formulation, this](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), 1);
			const int dim = u.cols();
			Eigen::MatrixXd grad_u_q;
			for (int q = 0; q < grad_u.rows(); q++)
			{
				grad_u_q = utils::unflatten(grad_u.row(q), u.cols());
				if (formulation == "LinearElasticity")
				{
					grad_u_q = (grad_u_q + grad_u_q.transpose()).eval() / 2.;
					val(q) = mu(q) * (grad_u_q.transpose() * grad_u_q).trace() + lambda(q) / 2. * grad_u_q.trace() * grad_u_q.trace();
				}
				else if (formulation == "NeoHookean")
				{
					Eigen::MatrixXd def_grad = grad_u_q + Eigen::MatrixXd::Identity(dim, dim);
					double log_det_j = log(def_grad.determinant());
					val(q) = mu(q) / 2 * ((def_grad.transpose() * def_grad).trace() - dim - 2 * log_det_j) + lambda(q) / 2 * log_det_j * log_det_j;
				}
				else
					log_and_throw_adjoint_error("[{}] Unknown formulation {}!", name(), formulation);
			}
		});

		j.set_dj_dgradu([formulation, this](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), grad_u.cols());
			Eigen::MatrixXd grad_u_q, def_grad, FmT, stress;
			for (int q = 0; q < grad_u.rows(); q++)
			{
				grad_u_q = utils::unflatten(grad_u.row(q), u.cols());
				if (formulation == "LinearElasticity")
				{
					stress = mu(q) * (grad_u_q + grad_u_q.transpose()) + lambda(q) * grad_u_q.trace() * Eigen::MatrixXd::Identity(grad_u_q.rows(), grad_u_q.cols());
				}
				else if (formulation == "NeoHookean")
				{
					def_grad = Eigen::MatrixXd::Identity(grad_u_q.rows(), grad_u_q.cols()) + grad_u_q;
					FmT = def_grad.inverse().transpose();
					stress = mu(q) * (def_grad - FmT) + lambda(q) * std::log(def_grad.determinant()) * FmT;
				}
				else
					log_and_throw_adjoint_error("[{}] Unknown formulation {}!", name(), formulation);
				val.row(q) = utils::flatten(stress);
			}
		});

		return j;
	}

	void ElasticEnergyForm::compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		SpatialIntegralForm::compute_partial_gradient_step(time_step, x, gradv);
		gradv += weight() * variable_to_simulations_.apply_parametrization_jacobian(ParameterType::LameParameter, *varform_, x, [this]() {
			log_and_throw_adjoint_error("[{}] Doesn't support derivatives wrt. material!", name());
			return Eigen::VectorXd::Zero(0).eval();
		});
	}

	IntegrableFunctional StressNormForm::get_integral_functional() const
	{
		IntegrableFunctional j;

		const std::string formulation = varform_->primary_assembler().name();
		const double power = in_power_;

		j.set_j([formulation, power, varform = varform_.get()](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), 1);
			const double dt = varform->get_problem().is_time_dependent() ? varform->get_args()["time"]["dt"].get<double>() : 0;
			const quadrature::Quadrature &quadrature = vals.quadrature;

			Eigen::MatrixXd grad_u_q, stress, grad_unused;
			for (int q = 0; q < grad_u.rows(); q++)
			{
				if (formulation == "Laplacian")
					stress = grad_u.row(q);
				else if (formulation == "Electrostatics")
				{
					double epsilon = varform->primary_assembler().parameters().at("epsilon")(quadrature.points.row(q), vals.val.row(q), 0, params.elem);
					stress = pow(epsilon, 1. / power) * grad_u.row(q);
				}
				else
				{
					vector2matrix(grad_u.row(q), grad_u_q);
					varform->primary_assembler().compute_stress_grad_multiply_mat(OptAssemblerData(params.t, dt, params.elem, local_pts.row(q), pts.row(q), grad_u_q), Eigen::MatrixXd::Zero(grad_u_q.rows(), grad_u_q.cols()), stress, grad_unused);
				}
				val(q) = pow(stress.squaredNorm(), power / 2.);
			}
		});

		j.set_dj_dgradu([formulation, power, varform = varform_.get()](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), grad_u.cols());
			const double dt = varform->get_problem().is_time_dependent() ? varform->get_args()["time"]["dt"].get<double>() : 0;
			const int dim = varform->get_mesh().dimension();
			const quadrature::Quadrature &quadrature = vals.quadrature;

			if (formulation == "Laplacian")
			{
				for (int q = 0; q < grad_u.rows(); q++)
				{
					const double coef = norm_power_factor(grad_u.row(q).squaredNorm(), power);
					val.row(q) = coef * grad_u.row(q);
				}
			}
			else if (formulation == "Electrostatics")
			{
				for (int q = 0; q < grad_u.rows(); q++)
				{
					double epsilon = varform->primary_assembler().parameters().at("epsilon")(quadrature.points.row(q), vals.val.row(q), 0, params.elem);
					val.row(q) = power * epsilon * grad_u.row(q);
				}
			}
			else
			{
				Eigen::MatrixXd grad_u_q, stress, stress_dstress;
				for (int q = 0; q < grad_u.rows(); q++)
				{
					vector2matrix(grad_u.row(q), grad_u_q);
					varform->primary_assembler().compute_stress_grad_multiply_stress(OptAssemblerData(params.t, dt, params.elem, local_pts.row(q), pts.row(q), grad_u_q), stress, stress_dstress);

					const double coef = norm_power_factor(stress.squaredNorm(), power);
					val.row(q) = coef * utils::flatten(stress_dstress);
				}
			}
		});

		return j;
	}

	void StressNormForm::compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		SpatialIntegralForm::compute_partial_gradient_step(time_step, x, gradv);
		gradv += weight() * variable_to_simulations_.apply_parametrization_jacobian(ParameterType::LameParameter, *varform_, x, [this]() {
			log_and_throw_adjoint_error("[{}] Doesn't support derivatives wrt. material!", name());
			return Eigen::VectorXd::Zero(0).eval();
		});
	}

	IntegrableFunctional DirichletEnergyForm::get_integral_functional() const
	{
		IntegrableFunctional j;

		const std::string formulation = varform_->primary_assembler().name();

		j.set_j([formulation, varform = varform_.get()](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), 1);
			const quadrature::Quadrature &quadrature = vals.quadrature;

			Eigen::MatrixXd grad_u_q, stress, grad_unused;
			for (int q = 0; q < grad_u.rows(); q++)
			{
				double scale = 1.;
				if (formulation == "Electrostatics")
				{
					scale = varform->primary_assembler().parameters().at("epsilon")(quadrature.points.row(q), vals.val.row(q), 0, params.elem);
				}
				val(q) = scale * grad_u.row(q).squaredNorm();
			}
		});

		j.set_dj_dgradu([formulation, varform = varform_.get()](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), grad_u.cols());
			const int dim = varform->get_mesh().dimension();
			const quadrature::Quadrature &quadrature = vals.quadrature;

			for (int q = 0; q < grad_u.rows(); q++)
			{
				double scale = 1.;
				if (formulation == "Electrostatics")
					scale = varform->primary_assembler().parameters().at("epsilon")(quadrature.points.row(q), vals.val.row(q), 0, params.elem);
				val.row(q) = 2. * scale * grad_u.row(q);
			}
		});

		return j;
	}

	void DirichletEnergyForm::compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		SpatialIntegralForm::compute_partial_gradient_step(time_step, x, gradv);
		gradv += weight() * variable_to_simulations_.apply_parametrization_jacobian(ParameterType::LameParameter, *varform_, x, [this]() {
			log_and_throw_adjoint_error("[{}] Doesn't support derivatives wrt. material!", name());
			return Eigen::VectorXd::Zero(0).eval();
		});
	}

	IntegrableFunctional ComplianceForm::get_integral_functional() const
	{
		IntegrableFunctional j;

		if (varform_->primary_assembler().name() != "LinearElasticity")
			log_and_throw_adjoint_error("[{}] Only Linear Elasticity formulation is supported!", name());

		j.set_j([this](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), 1);

			Eigen::MatrixXd grad_u_q, stress;
			for (int q = 0; q < grad_u.rows(); q++)
			{
				vector2matrix(grad_u.row(q), grad_u_q);
				stress = mu(q) * (grad_u_q + grad_u_q.transpose()) + lambda(q) * grad_u_q.trace() * Eigen::MatrixXd::Identity(grad_u_q.rows(), grad_u_q.cols());
				val(q) = (stress.array() * grad_u_q.array()).sum();
			}
		});

		j.set_dj_dgradu([](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), grad_u.cols());
			const int dim = u.cols();

			Eigen::MatrixXd grad_u_q, stress;
			for (int q = 0; q < grad_u.rows(); q++)
			{
				vector2matrix(grad_u.row(q), grad_u_q);
				stress = mu(q) * (grad_u_q + grad_u_q.transpose()) + lambda(q) * grad_u_q.trace() * Eigen::MatrixXd::Identity(grad_u_q.rows(), grad_u_q.cols());
				val.row(q) = 2 * utils::flatten(stress);
			}
		});

		return j;
	}

	void ComplianceForm::compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		const double dt = varform_->get_problem().is_time_dependent() ? varform_->get_args()["time"]["dt"].get<double>() : 0;
		const double t = varform_->get_problem().is_time_dependent() ? dt * time_step + varform_->get_args()["time"]["t0"].get<double>() : 0;

		SpatialIntegralForm::compute_partial_gradient_step(time_step, x, gradv);
		gradv += weight() * variable_to_simulations_.apply_parametrization_jacobian(ParameterType::LameParameter, *varform_, x, [this, t, dt, time_step, &x]() {
			const auto &bases = varform_->primary_space().basis_list();
			Eigen::VectorXd term = Eigen::VectorXd::Zero(bases.size() * 2);
			const int dim = varform_->get_mesh().dimension();

			for (int e = 0; e < bases.size(); e++)
			{
				if (!ids_.empty() && ids_.count(varform_->get_mesh().get_body_id(e)) == 0)
					continue;

				assembler::ElementAssemblyValues vals;
				varform_->assembly_cache().compute(e, varform_->get_mesh().is_volume(), bases[e], varform_->primary_space().geometry_basis_list()[e], vals);

				const quadrature::Quadrature &quadrature = vals.quadrature;
				Eigen::VectorXd da = vals.det.array() * quadrature.weights.array();

				Eigen::MatrixXd u, grad_u;
				io::Evaluator::interpolate_at_local_vals(e, dim, dim, vals, diff_cache_->u(time_step), u, grad_u);

				Eigen::MatrixXd grad_u_q;
				for (int q = 0; q < quadrature.weights.size(); q++)
				{
					double lambda, mu;
					lambda = varform_->primary_assembler().parameters().at("lambda")(quadrature.points.row(q), vals.val.row(q), t, e);
					mu = varform_->primary_assembler().parameters().at("mu")(quadrature.points.row(q), vals.val.row(q), t, e);

					vector2matrix(grad_u.row(q), grad_u_q);

					Eigen::MatrixXd f_prime_dmu, f_prime_dlambda;
					varform_->primary_assembler().compute_dstress_dmu_dlambda(OptAssemblerData(t, dt, e, quadrature.points.row(q), vals.val.row(q), grad_u_q), f_prime_dmu, f_prime_dlambda);

					term(e + bases.size()) += dot(f_prime_dmu, grad_u_q) * da(q);
					term(e) += dot(f_prime_dlambda, grad_u_q) * da(q);
				}
			}
			return term;
		});
	}

	IntegrableFunctional PositionForm::get_integral_functional() const
	{
		IntegrableFunctional j;
		const int dim = dim_;

		j.set_j([dim](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val = u.col(dim) + pts.col(dim);
		});

		j.set_dj_du([dim](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(u.rows(), u.cols());
			val.col(dim).setOnes();
		});

		j.set_dj_dx([dim](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(pts.rows(), pts.cols());
			val.col(dim).setOnes();
		});

		return j;
	}

	IntegrableFunctional AccelerationForm::get_integral_functional() const
	{
		IntegrableFunctional j;
		const int dim = this->dim_;

		j.set_j([dim, varform = this->varform_.get(), diff_cache = this->diff_cache_.get()](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			Eigen::MatrixXd acc, grad_acc;
			io::Evaluator::interpolate_at_local_vals(varform->get_mesh(), varform->get_problem().is_scalar(), varform->primary_space().basis_list(), varform->primary_space().geometry_basis_list(), params.elem, local_pts, diff_cache->acc(params.step), acc, grad_acc);

			val = acc.col(dim);
		});

		j.set_dj_du([dim, this](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(u.rows(), u.cols());
			log_and_throw_adjoint_error("[{}] Gradient not implemented!", name());
		});

		return j;
	}

	IntegrableFunctional KineticForm::get_integral_functional() const
	{
		IntegrableFunctional j;

		j.set_j([this](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			Eigen::MatrixXd v, grad_v;
			io::Evaluator::interpolate_at_local_vals(varform_->get_mesh(), varform_->get_problem().is_scalar(), varform_->primary_space().basis_list(), varform_->primary_space().geometry_basis_list(), params.elem, local_pts, diff_cache_->v(params.step), v, grad_v);

			val.setZero(u.rows(), 1);
			for (int q = 0; q < v.rows(); q++)
			{
				const double rho = varform_->mass_assembler().density()(local_pts.row(q), pts.row(q), params.t, params.elem);
				val(q) = 0.5 * rho * v.row(q).squaredNorm();
			}
		});

		j.set_dj_du([this](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(u.rows(), u.cols());

			log_and_throw_adjoint_error("[{}] Gradient not implemented!", name());
		});

		return j;
	}

	void StressForm::compute_partial_gradient_step(const int time_step, const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		SpatialIntegralForm::compute_partial_gradient_step(time_step, x, gradv);
		gradv += weight() * variable_to_simulations_.apply_parametrization_jacobian(ParameterType::LameParameter, *varform_, x, [this]() {
			log_and_throw_adjoint_error("[{}] Doesn't support derivatives wrt. material!", name());
			return Eigen::VectorXd::Zero(0).eval();
		});
	}

	IntegrableFunctional StressForm::get_integral_functional() const
	{
		IntegrableFunctional j;

		std::string formulation = varform_->primary_assembler().name();
		auto dimensions = dimensions_;

		j.set_j([formulation, dimensions, this](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), 1);

			Eigen::MatrixXd grad_u_q, stress;
			for (int q = 0; q < grad_u.rows(); q++)
			{
				vector2matrix(grad_u.row(q), grad_u_q);
				if (formulation == "LinearElasticity")
				{
					stress = mu(q) * (grad_u_q + grad_u_q.transpose()) + lambda(q) * grad_u_q.trace() * Eigen::MatrixXd::Identity(grad_u_q.rows(), grad_u_q.cols());
				}
				else if (formulation == "NeoHookean")
				{
					Eigen::MatrixXd def_grad = Eigen::MatrixXd::Identity(grad_u_q.rows(), grad_u_q.cols()) + grad_u_q;
					Eigen::MatrixXd FmT = def_grad.inverse().transpose();
					stress = mu(q) * (def_grad - FmT) + lambda(q) * std::log(def_grad.determinant()) * FmT;
				}
				else
					log_and_throw_adjoint_error("[{}] Unknown formulation {}!", name(), formulation);
				val(q) = stress(dimensions[0], dimensions[1]);
			}
		});

		j.set_dj_dgradu([formulation, dimensions, this](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setZero(grad_u.rows(), grad_u.cols());

			const int dim = varform_->get_mesh().dimension();
			Eigen::MatrixXd grad_u_q, stiffness, stress;
			for (int q = 0; q < grad_u.rows(); q++)
			{
				stiffness.setZero(1, dim * dim * dim * dim);
				vector2matrix(grad_u.row(q), grad_u_q);

				if (formulation == "LinearElasticity")
				{
					stress = mu(q) * (grad_u_q + grad_u_q.transpose()) + lambda(q) * grad_u_q.trace() * Eigen::MatrixXd::Identity(grad_u_q.rows(), grad_u_q.cols());
					for (int i = 0, idx = 0; i < dim; i++)
						for (int j = 0; j < dim; j++)
							for (int k = 0; k < dim; k++)
								for (int l = 0; l < dim; l++)
								{
									stiffness(idx++) = mu(q) * delta(i, k) * delta(j, l) + mu(q) * delta(i, l) * delta(j, k) + lambda(q) * delta(i, j) * delta(k, l);
								}
				}
				else if (formulation == "NeoHookean")
				{
					Eigen::MatrixXd def_grad = Eigen::MatrixXd::Identity(grad_u_q.rows(), grad_u_q.cols()) + grad_u_q;
					Eigen::MatrixXd FmT = def_grad.inverse().transpose();
					stress = mu(q) * (def_grad - FmT) + lambda(q) * std::log(def_grad.determinant()) * FmT;
					Eigen::VectorXd FmT_vec = utils::flatten(FmT);
					double J = def_grad.determinant();
					double tmp1 = mu(q) - lambda(q) * std::log(J);
					for (int i = 0, idx = 0; i < dim; i++)
						for (int j = 0; j < dim; j++)
							for (int k = 0; k < dim; k++)
								for (int l = 0; l < dim; l++)
								{
									stiffness(idx++) = mu(q) * delta(i, k) * delta(j, l) + tmp1 * FmT(i, l) * FmT(k, j);
								}
					stiffness += lambda(q) * utils::flatten(FmT_vec * FmT_vec.transpose()).transpose();
				}
				else
					log_and_throw_adjoint_error("[{}] Unknown formulation {}!", name(), formulation);

				val.row(q) = stiffness.block(0, (dimensions[0] * dim + dimensions[1]) * dim * dim, 1, dim * dim);
			}
		});

		return j;
	}

	IntegrableFunctional VolumeForm::get_integral_functional() const
	{
		IntegrableFunctional j;

		j.set_j([](const Eigen::MatrixXd &local_pts, const Eigen::MatrixXd &pts, const Eigen::MatrixXd &u, const Eigen::MatrixXd &grad_u, const Eigen::VectorXd &lambda, const Eigen::VectorXd &mu, const Eigen::MatrixXd &reference_normals, const assembler::ElementAssemblyValues &vals, const IntegrableFunctional::ParameterType &params, Eigen::MatrixXd &val) {
			val.setOnes(grad_u.rows(), 1);
		});

		return j;
	}
} // namespace polyfem::solver
