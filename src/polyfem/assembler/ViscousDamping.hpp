#pragma once

#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/assembler/MatParams.hpp>

namespace polyfem
{
	namespace assembler
	{
		// Viscous (Kelvin-Voigt) damping with the dissipation potential
		//
		//   R(F, dF/dt) = psi |dE/dt|^2 + phi / 2 tr(dE/dt)^2,   E = (F^T F - I) / 2,
		//
		// psi is the shear and phi the volumetric viscosity. The velocity is the difference
		// quotient of the time step, and the energy of a step is dt * R, so that the stress
		// is dR/d(dF/dt) = F (2 psi dE/dt + phi tr(dE/dt) I) plus a term of order dt.
		class ViscousDamping : public NLAssembler
		{
		public:
			using NLAssembler::assemble_energy;
			using NLAssembler::assemble_gradient;
			using NLAssembler::assemble_hessian;
			using NLAssembler::compute_energy;

			std::string name() const override { return "ViscousDamping"; }
			std::map<std::string, ParamFunc> parameters() const override { return std::map<std::string, ParamFunc>(); }

			ViscousDamping();

			// energy, gradient, and hessian used in newton method
			double compute_energy(const NonLinearAssemblerData &data) const override;
			virtual void assemble_hessian(const NonLinearAssemblerData &data, LocalHessian &hessian) const override;
			virtual Eigen::VectorXd assemble_gradient(const NonLinearAssemblerData &data) const override;

			// sets material params
			void add_multimaterial(const int index, const json &params, const Units &units, const io::ResourceIO &resources) override;

			void compute_stress_grad(const OptAssemblerData &data,
									 const Eigen::MatrixXd &prev_grad_u_i,
									 Eigen::MatrixXd &stress,
									 Eigen::MatrixXd &result) const override;

			void compute_stress_prev_grad(const OptAssemblerData &data,
										  const Eigen::MatrixXd &prev_grad_u_i,
										  Eigen::MatrixXd &result) const override;

			static void compute_dstress_dpsi_dphi(const OptAssemblerData &data,
												  const Eigen::MatrixXd &prev_grad_u_i,
												  Eigen::MatrixXd &dstress_dpsi,
												  Eigen::MatrixXd &dstress_dphi);

			/// Some element is damped.
			bool is_valid() const { return is_valid_; }

		protected:
			// material parameters controlling shear and bulk damping
			GenericMatParam psi_, phi_;
			bool is_valid_ = false;

			void compute_stress_aux(const double psi, const double phi, const Eigen::MatrixXd &F, const Eigen::MatrixXd &dFdt, Eigen::MatrixXd &dRdF, Eigen::MatrixXd &dRdFdot) const;
			void compute_stress_grad_aux(const double psi, const double phi, const Eigen::MatrixXd &F, const Eigen::MatrixXd &dFdt, Eigen::MatrixXd &d2RdF2, Eigen::MatrixXd &d2RdFdFdot, Eigen::MatrixXd &d2RdFdot2) const;
		};

		class ViscousDampingPrev : public ViscousDamping
		{
		public:
			using NLAssembler::assemble_energy;
			using NLAssembler::assemble_gradient;
			using NLAssembler::assemble_hessian;
			using ViscousDamping::compute_energy;

			// energy, gradient, and hessian used in newton method
			void assemble_hessian(const NonLinearAssemblerData &data, LocalHessian &hessian) const override;
			Eigen::VectorXd assemble_gradient(const NonLinearAssemblerData &data) const override;
		};
	} // namespace assembler
} // namespace polyfem
