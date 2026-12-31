#include "ViscousDamping.hpp"

namespace polyfem::assembler
{
	ViscousDamping::ViscousDamping()
		: psi_("psi"), phi_("phi")
	{
	}

	void ViscousDamping::compute_stress_aux(const double psi, const double phi, const Eigen::MatrixXd &F, const Eigen::MatrixXd &dFdt, Eigen::MatrixXd &dRdF, Eigen::MatrixXd &dRdFdot) const
	{
		const int size = F.rows();

		Eigen::MatrixXd dEdt = 0.5 * (dFdt.transpose() * F + F.transpose() * dFdt);

		Eigen::MatrixXd tmp = 2 * psi * dEdt + phi * dEdt.trace() * Eigen::MatrixXd::Identity(size, size);
		dRdF = dFdt * tmp;
		dRdFdot = F * tmp; // Fdot is dFdt
	}

	void ViscousDamping::compute_stress_grad_aux(const double psi, const double phi, const Eigen::MatrixXd &F, const Eigen::MatrixXd &dFdt, Eigen::MatrixXd &d2RdF2, Eigen::MatrixXd &d2RdFdFdot, Eigen::MatrixXd &d2RdFdot2) const
	{
		const int size = F.rows();

		Eigen::MatrixXd dEdt = 0.5 * (dFdt.transpose() * F + F.transpose() * dFdt);

		Eigen::MatrixXd dEdotdF, dEdotdFdot;
		dEdotdF.setZero(size * size, size * size);
		dEdotdFdot.setZero(size * size, size * size);
		for (size_t i = 0; i < size; ++i)
		{
			for (size_t j = 0; j < size; ++j)
			{
				for (size_t p = 0; p < size; ++p)
				{
					dEdotdF(i * size + j, p * size + j) += dFdt(p, i) / 2.;
					dEdotdFdot(i * size + j, p * size + j) += F(p, i) / 2.;
					dEdotdF(i * size + j, p * size + i) += dFdt(p, j) / 2.;
					dEdotdFdot(i * size + j, p * size + i) += F(p, j) / 2.;
				}
			}
		}

		d2RdF2.setZero(size * size, size * size);
		d2RdFdFdot.setZero(size * size, size * size);
		d2RdFdot2.setZero(size * size, size * size);
		for (size_t i = 0; i < size; ++i)
		{
			for (size_t j = 0; j < size; ++j)
			{
				const int idx = i * size + j;
				for (size_t k = 0; k < size; ++k)
				{
					d2RdF2.row(idx) += (2 * psi) * dFdt(i, k) * dEdotdF.row(k * size + j) + phi * dFdt(i, j) * dEdotdF.row(k * size + k);

					d2RdFdot2.row(idx) += (2 * psi) * F(i, k) * dEdotdFdot.row(k * size + j) + phi * F(i, j) * dEdotdFdot.row(k * size + k);

					d2RdFdFdot(idx, i * size + k) += 2 * psi * dEdt(k, j);
					d2RdFdFdot.row(idx) += (2 * psi) * (dFdt(i, k) * dEdotdFdot.row(k * size + j)) + phi * (dEdotdFdot.row(k * size + k) * dFdt(i, j));
					d2RdFdFdot(idx, idx) += phi * dEdt(k, k);
				}
			}
		}
	}

	void ViscousDamping::add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources)
	{
		assert(size() == 2 || size() == 3);

		for (const auto &[name, param] : {std::make_pair("psi", &psi_), std::make_pair("phi", &phi_)})
		{
			param->add_multimaterial(index, params, units.viscosity(), resources);
			if (param->is_constant(index))
			{
				const double value = (*param)(0, 0, 0, 0, index);
				if (value < 0)
					log_and_throw_error("The viscosity {} must not be negative, {} given", name, value);
				is_valid_ = is_valid_ || value > 0;
			}
			else
				is_valid_ = true;
		}
	}

	// E := 0.5(F^T F - I), Compute \int F * (2\psi dE/dt + \phi Tr(dE/dt) I) : gradv du
	Eigen::VectorXd
	ViscousDampingPrev::assemble_gradient(const NonLinearAssemblerData &data) const
	{
		if (data.x_prev.size() != data.x.size())
			return Eigen::VectorXd::Zero(data.vals.basis_values.size() * size());

		Eigen::MatrixXd local_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
		Eigen::MatrixXd local_prev_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
		for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
		{
			const auto &bs = data.vals.basis_values[i];
			for (size_t ii = 0; ii < bs.global.size(); ++ii)
			{
				local_disp.row(i) += bs.global[ii].val * data.x.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
				local_prev_disp.row(i) += bs.global[ii].val * data.x_prev.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
			}
		}

		Eigen::MatrixXd local_vel = (local_disp - local_prev_disp) / data.dt;

		Eigen::MatrixXd G;
		G.setZero(data.vals.basis_values.size(), size());

		const int n_pts = data.da.size();

		Eigen::MatrixXd def_grad, vel_def_grad;
		Eigen::MatrixXd delF_delU;
		Eigen::MatrixXd dRdF, dRdFdot;
		for (long p = 0; p < n_pts; ++p)
		{
			Eigen::MatrixXd grad(data.vals.basis_values.size(), size());

			for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
			{
				grad.row(i) = data.vals.basis_values[i].grad.row(p);
			}

			delF_delU = grad * data.vals.jac_it[p];
			def_grad = local_disp.transpose() * delF_delU + Eigen::MatrixXd::Identity(size(), size());
			vel_def_grad = local_vel.transpose() * delF_delU;

			const double psi = psi_(data.vals.val.row(p), data.t, data.vals.element_id);
			const double phi = phi_(data.vals.val.row(p), data.t, data.vals.element_id);
			compute_stress_aux(psi, phi, def_grad, vel_def_grad, dRdF, dRdFdot);
			G -= delF_delU * dRdFdot * data.da(p);
		}

		G.transposeInPlace();

		Eigen::VectorXd temp(Eigen::Map<Eigen::VectorXd>(G.data(), G.size()));

		return temp;
	}

	// E := 0.5(F^T F - I), Compute Stress = \int dF/dt * (2\psi dE/dt + \phi Tr(dE/dt) I) : gradv du
	Eigen::VectorXd
	ViscousDamping::assemble_gradient(const NonLinearAssemblerData &data) const
	{
		if (data.x_prev.size() != data.x.size())
			return Eigen::VectorXd::Zero(data.vals.basis_values.size() * size());

		Eigen::MatrixXd local_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
		Eigen::MatrixXd local_prev_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
		for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
		{
			const auto &bs = data.vals.basis_values[i];
			for (size_t ii = 0; ii < bs.global.size(); ++ii)
			{
				local_disp.row(i) += bs.global[ii].val * data.x.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
				local_prev_disp.row(i) += bs.global[ii].val * data.x_prev.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
			}
		}

		Eigen::MatrixXd local_vel = (local_disp - local_prev_disp) / data.dt;

		Eigen::MatrixXd G;
		G.setZero(data.vals.basis_values.size(), size());

		const int n_pts = data.da.size();

		Eigen::MatrixXd def_grad, dFdt, dEdt;
		for (long p = 0; p < n_pts; ++p)
		{
			Eigen::MatrixXd grad(data.vals.basis_values.size(), size());

			for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
			{
				grad.row(i) = data.vals.basis_values[i].grad.row(p);
			}

			Eigen::MatrixXd delF_delU = grad * data.vals.jac_it[p];

			def_grad = local_disp.transpose() * delF_delU + Eigen::MatrixXd::Identity(size(), size());
			dFdt = local_vel.transpose() * delF_delU;

			dEdt = dFdt.transpose() * def_grad;
			dEdt = (dEdt + dEdt.transpose()).eval() / 2.;

			const double psi = psi_(data.vals.val.row(p), data.t, data.vals.element_id);
			const double phi = phi_(data.vals.val.row(p), data.t, data.vals.element_id);
			Eigen::MatrixXd tmp = (2 * psi) * dEdt + (phi * dEdt.trace()) * Eigen::MatrixXd::Identity(size(), size());
			G += delF_delU * ((data.dt * dFdt + def_grad) * tmp).transpose() * data.da(p);
		}

		G.transposeInPlace();

		Eigen::VectorXd temp(Eigen::Map<Eigen::VectorXd>(G.data(), G.size()));

		return temp;
	}

	// Compute \int grad phi_i : dStress / dF^n : grad phi_j dx
	void ViscousDamping::assemble_hessian(const NonLinearAssemblerData &data, LocalHessian &result) const
	{
		result.resize(data.vals.basis_values.size() * size(), data.vals.basis_values.size() * size());
		result.visit([&](auto &hessian) {
			hessian.setZero(data.vals.basis_values.size() * size(), data.vals.basis_values.size() * size());
			if (data.x_prev.size() != data.x.size())
				return;

			Eigen::MatrixXd local_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
			Eigen::MatrixXd local_prev_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
			for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
			{
				const auto &bs = data.vals.basis_values[i];
				for (size_t ii = 0; ii < bs.global.size(); ++ii)
				{
					local_disp.row(i) += bs.global[ii].val * data.x.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
					local_prev_disp.row(i) += bs.global[ii].val * data.x_prev.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
				}
			}

			Eigen::MatrixXd local_vel = (local_disp - local_prev_disp) / data.dt;

			const int n_pts = data.da.size();

			Eigen::MatrixXd def_grad, dFdt;
			Eigen::MatrixXd d2RdF2, d2RdFdFdot, d2RdFdot2;
			Eigen::MatrixXd hessian_temp, delF_delU_tensor;
			for (long p = 0; p < n_pts; ++p)
			{
				Eigen::MatrixXd grad(data.vals.basis_values.size(), size());

				for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
				{
					grad.row(i) = data.vals.basis_values[i].grad.row(p);
				}

				Eigen::MatrixXd delF_delU = grad * data.vals.jac_it[p];

				def_grad = local_disp.transpose() * delF_delU + Eigen::MatrixXd::Identity(size(), size());
				dFdt = local_vel.transpose() * delF_delU;

				const double psi = psi_(data.vals.val.row(p), data.t, data.vals.element_id);
				const double phi = phi_(data.vals.val.row(p), data.t, data.vals.element_id);
				compute_stress_grad_aux(psi, phi, def_grad, dFdt, d2RdF2, d2RdFdFdot, d2RdFdot2);
				hessian_temp = data.dt * d2RdF2 + d2RdFdFdot + d2RdFdFdot.transpose() + (1. / data.dt) * d2RdFdot2;

				delF_delU_tensor = Eigen::MatrixXd::Zero(size() * size(), grad.size());
				for (size_t i = 0; i < local_disp.rows(); ++i)
					for (size_t j = 0; j < size(); ++j)
						for (size_t d = 0; d < size(); d++)
							delF_delU_tensor(size() * j + d, i * size() + j) = delF_delU(i, d);

				hessian += delF_delU_tensor.transpose() * hessian_temp * delF_delU_tensor * data.da(p);
			}
		});
	}

	// Compute \int grad phi_i : dStress / dF^{n-1} : grad phi_j dx
	void ViscousDampingPrev::assemble_hessian(const NonLinearAssemblerData &data, LocalHessian &result) const
	{
		result.resize(data.vals.basis_values.size() * size(), data.vals.basis_values.size() * size());
		result.visit([&](auto &stress_grad_Ut) {
			stress_grad_Ut.setZero(data.vals.basis_values.size() * size(), data.vals.basis_values.size() * size());
			if (data.x_prev.size() != data.x.size())
				return;

			Eigen::MatrixXd local_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
			Eigen::MatrixXd local_prev_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
			for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
			{
				const auto &bs = data.vals.basis_values[i];
				for (size_t ii = 0; ii < bs.global.size(); ++ii)
				{
					local_disp.row(i) += bs.global[ii].val * data.x.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
					local_prev_disp.row(i) += bs.global[ii].val * data.x_prev.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
				}
			}

			Eigen::MatrixXd local_vel = (local_disp - local_prev_disp) / data.dt;

			const int n_pts = data.da.size();

			Eigen::MatrixXd def_grad, dFdt;
			Eigen::MatrixXd d2RdF2, d2RdFdFdot, d2RdFdot2;
			Eigen::MatrixXd stress_grad_Ut_temp, delF_delU_tensor;
			for (long p = 0; p < n_pts; ++p)
			{
				Eigen::MatrixXd grad(data.vals.basis_values.size(), size());

				for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
				{
					grad.row(i) = data.vals.basis_values[i].grad.row(p);
				}

				Eigen::MatrixXd delF_delU = grad * data.vals.jac_it[p];

				def_grad = local_disp.transpose() * delF_delU + Eigen::MatrixXd::Identity(size(), size());
				dFdt = local_vel.transpose() * delF_delU;

				const double psi = psi_(data.vals.val.row(p), data.t, data.vals.element_id);
				const double phi = phi_(data.vals.val.row(p), data.t, data.vals.element_id);
				compute_stress_grad_aux(psi, phi, def_grad, dFdt, d2RdF2, d2RdFdFdot, d2RdFdot2);
				stress_grad_Ut_temp = -d2RdFdFdot - (1. / data.dt) * d2RdFdot2;

				delF_delU_tensor = Eigen::MatrixXd::Zero(size() * size(), grad.size());
				for (size_t i = 0; i < local_disp.rows(); ++i)
					for (size_t j = 0; j < size(); ++j)
						for (size_t d = 0; d < size(); d++)
							delF_delU_tensor(size() * j + d, i * size() + j) = delF_delU(i, d);

				stress_grad_Ut += delF_delU_tensor.transpose() * stress_grad_Ut_temp * delF_delU_tensor * data.da(p);
			}
		});
	}

	// E := 0.5(F^T F - I), Compute Energy = dt \int \psi \| \frac{\partial E}{\partial t} \|^2 + 0.5 \phi (Tr(\frac{\partial E}{\partial t}))^2 du
	double ViscousDamping::compute_energy(const NonLinearAssemblerData &data) const
	{
		if (data.x_prev.size() != data.x.size())
			return 0;

		Eigen::MatrixXd local_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
		Eigen::MatrixXd local_prev_disp = Eigen::MatrixXd::Zero(data.vals.basis_values.size(), size());
		for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
		{
			const auto &bs = data.vals.basis_values[i];
			for (size_t ii = 0; ii < bs.global.size(); ++ii)
			{
				local_disp.row(i) += bs.global[ii].val * data.x.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
				local_prev_disp.row(i) += bs.global[ii].val * data.x_prev.block(bs.global[ii].index * size(), 0, size(), 1).transpose();
			}
		}

		Eigen::MatrixXd local_vel = (local_disp - local_prev_disp) / data.dt;

		double energy = 0;
		const int n_pts = data.da.size();

		Eigen::MatrixXd def_grad, dFdt, dEdt;
		for (long p = 0; p < n_pts; ++p)
		{
			Eigen::MatrixXd grad(data.vals.basis_values.size(), size());

			for (size_t i = 0; i < data.vals.basis_values.size(); ++i)
			{
				grad.row(i) = data.vals.basis_values[i].grad.row(p);
			}

			const Eigen::MatrixXd delF_delU = grad * data.vals.jac_it[p];
			def_grad = local_disp.transpose() * delF_delU + Eigen::MatrixXd::Identity(size(), size());
			dFdt = local_vel.transpose() * delF_delU;

			dEdt = dFdt.transpose() * def_grad;
			dEdt = (dEdt + dEdt.transpose()).eval() / 2.;

			const double psi = psi_(data.vals.val.row(p), data.t, data.vals.element_id);
			const double phi = phi_(data.vals.val.row(p), data.t, data.vals.element_id);
			double val = psi * dEdt.squaredNorm() + 0.5 * phi * pow(dEdt.trace(), 2);
			energy += val * data.da(p);
		}

		return data.dt * energy;
	}

	void ViscousDamping::compute_stress_grad(
		const OptAssemblerData &data,
		const Eigen::MatrixXd &prev_grad_u_i,
		Eigen::MatrixXd &stress,
		Eigen::MatrixXd &result) const
	{
		const double dt = data.dt;
		const Eigen::MatrixXd &grad_u_i = data.grad_u_i;

		const Eigen::MatrixXd F = Eigen::MatrixXd::Identity(size(), size()) + grad_u_i;
		const Eigen::MatrixXd Fdot = (grad_u_i - prev_grad_u_i) / dt;
		Eigen::MatrixXd d2RdF2, d2RdFdFdot, d2RdFdot2;

		Eigen::MatrixXd dEdt = Fdot.transpose() * F;
		dEdt = (dEdt + dEdt.transpose()).eval() / 2.;

		const double psi = psi_(data.global_pts, data.t, data.el_id);
		const double phi = phi_(data.global_pts, data.t, data.el_id);
		Eigen::MatrixXd tmp = (2 * psi) * dEdt + (phi * dEdt.trace()) * Eigen::MatrixXd::Identity(size(), size());
		stress = (dt * Fdot + F) * tmp;

		compute_stress_grad_aux(psi, phi, F, Fdot, d2RdF2, d2RdFdFdot, d2RdFdot2);
		result = dt * d2RdF2 + d2RdFdFdot + d2RdFdFdot.transpose() + (1. / dt) * d2RdFdot2;
	}

	void ViscousDamping::compute_stress_prev_grad(
		const OptAssemblerData &data,
		const Eigen::MatrixXd &prev_grad_u_i,
		Eigen::MatrixXd &result) const
	{
		const double dt = data.dt;
		const Eigen::MatrixXd &grad_u_i = data.grad_u_i;

		const Eigen::MatrixXd def_grad = Eigen::MatrixXd::Identity(grad_u_i.rows(), grad_u_i.cols()) + grad_u_i;
		const Eigen::MatrixXd def_grad_fd = (grad_u_i - prev_grad_u_i) / dt;
		Eigen::MatrixXd d2RdF2, d2RdFdFdot, d2RdFdot2;

		const double psi = psi_(data.global_pts, data.t, data.el_id);
		const double phi = phi_(data.global_pts, data.t, data.el_id);
		compute_stress_grad_aux(psi, phi, def_grad, def_grad_fd, d2RdF2, d2RdFdFdot, d2RdFdot2);
		result = -d2RdFdFdot - (1. / dt) * d2RdFdot2;
	}

	void ViscousDamping::compute_dstress_dpsi_dphi(
		const OptAssemblerData &data,
		const Eigen::MatrixXd &prev_grad_u_i,
		Eigen::MatrixXd &dstress_dpsi,
		Eigen::MatrixXd &dstress_dphi)
	{
		const double dt = data.dt;
		const Eigen::MatrixXd &grad_u_i = data.grad_u_i;

		const Eigen::MatrixXd F = Eigen::MatrixXd::Identity(grad_u_i.rows(), grad_u_i.cols()) + grad_u_i;
		const Eigen::MatrixXd dFdt = (grad_u_i - prev_grad_u_i) / dt;
		const Eigen::MatrixXd dEdt = 0.5 * (dFdt.transpose() * F + F.transpose() * dFdt);

		dstress_dpsi = 2 * (dt * dFdt + F) * dEdt;
		dstress_dphi = dEdt.trace() * (dt * dFdt + F);
	}
} // namespace polyfem::assembler
