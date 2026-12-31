#pragma once

#include <polyfem/varforms/VarForm.hpp>

#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/assembler/Mass.hpp>
#include <polyfem/assembler/RhsAssembler.hpp>

namespace polysolve::linear
{
	class Solver;
}

namespace polyfem::solver
{
	class AugmentedLagrangianForm;
	class AveragePressureForm;
	class BodyForm;
	class InertiaForm;
	class Form;
	class MixedLinearForm;
	class NavierStokesForm;
	class NLProblem;
	class StackedForm;
} // namespace polyfem::solver

namespace polyfem::varform
{
	class FluidVarForm : public VarForm
	{
		friend class polyfem::test::VarFormTestAccess;

	public:
		using VarForm::VarForm;
		void init(const std::string &formulation, const Units &units, const json &args, const std::string &out_path) override;
		void save_json(const Eigen::MatrixXd &solution, std::ostream &out) const override;
		void export_data(const Eigen::MatrixXd &solution) const override;
		io::OutputSpace output_space() const override;
		io::OutStatsData compute_errors(const Eigen::MatrixXd &solution) override;
		void serialize_checkpoint(io::CheckpointWriter &writer, const Eigen::MatrixXd &solution, const io::CheckpointMetadata &metadata) const override;
		void deserialize_checkpoint(const io::CheckpointReader &reader, Eigen::MatrixXd &solution) override;

		std::vector<io::OutputField> output_fields(
			const io::OutputSample &sample,
			const Eigen::MatrixXd &solution,
			const io::OutputFieldOptions &options) const override;

	protected:
		io::OutputFieldFunction snapshot_output_fields(
			const Eigen::MatrixXd &solution, const io::OutGeometryData::ExportOptions &opts,
			const io::OutputSpace &space, double time, double dt) const override;

		void reset() override;
		void load_mesh(const mesh::Mesh &mesh, const json &args) override;
		void build_basis(mesh::Mesh &mesh, const bool iso_parametric, const json &args) override;
		void assemble_rhs(const mesh::Mesh &mesh) override;
		void assemble_mass_mat(const mesh::Mesh &mesh, const json &args) override;

		int primary_ndof() const;
		int pressure_block_size() const;
		int stacked_ndof() const;

		void prepare_initial_solution(Eigen::MatrixXd &sol) const;
		void split_solution(const Eigen::MatrixXd &stacked, Eigen::MatrixXd &primary, Eigen::MatrixXd &pressure) const;
		void build_stiffness_mat(StiffnessMatrix &stiffness, const double t);
		void solve_linear_system(
			const std::unique_ptr<polysolve::linear::Solver> &solver,
			StiffnessMatrix &A,
			Eigen::VectorXd &b,
			const bool compute_spectrum,
			Eigen::MatrixXd &sol);

		void build_rhs_assembler() override;

		FESpace space_;
		FESpace pressure_space_;
		int velocity_space_id_ = -1;
		int pressure_space_id_ = -1;

		VarFormBoundaryState boundary_;
		VarFormBoundaryState pressure_boundary_;

		assembler::AssemblyValsCache ass_vals_cache_;
		assembler::AssemblyValsCache pressure_ass_vals_cache_;
		assembler::AssemblyValsCache mass_ass_vals_cache_;
		assembler::AssemblyValsCache pure_mass_ass_vals_cache_;

		std::shared_ptr<assembler::RhsAssembler> rhs_assembler_;

		StiffnessMatrix mass_;
		StiffnessMatrix pure_mass_;

		double avg_mass_ = 0;
		Eigen::MatrixXd rhs_;

		std::shared_ptr<assembler::Assembler> primary_assembler_ = nullptr;
		std::shared_ptr<assembler::Mass> mass_assembler_ = nullptr;
		std::shared_ptr<assembler::HRZMass> pure_mass_assembler_ = nullptr;
		std::shared_ptr<assembler::MixedAssembler> mixed_assembler_ = nullptr;
		std::shared_ptr<assembler::Assembler> pressure_assembler_ = nullptr;
		bool use_avg_pressure = true;
		double t0 = 0;
		int time_steps = 0;
		double dt = 0;
		std::shared_ptr<time_integrator::ImplicitTimeIntegrator> time_integrator;
	};

	class StokesVarForm : public FluidVarForm
	{
	public:
		using FluidVarForm::FluidVarForm;
		std::string name() const override { return "Stokes"; }

	private:
		void solve_problem(
			Eigen::MatrixXd &sol,
			const InitialConditionOverride *initial_condition_override,
			const ForwardStepCallback &post_step) override;
		void solve_static_linear(Eigen::MatrixXd &sol);
		void solve_transient_linear(Eigen::MatrixXd &sol);
	};

	class NavierStokesVarForm : public FluidVarForm
	{
	public:
		using FluidVarForm::FluidVarForm;
		std::string name() const override { return "NavierStokes"; }

	private:
		void solve_problem(
			Eigen::MatrixXd &sol,
			const InitialConditionOverride *initial_condition_override,
			const ForwardStepCallback &post_step) override;
		void build_forms(Eigen::MatrixXd &sol, double t);
		void solve_nonlinear_step(int step, Eigen::MatrixXd &sol);
		void update_transient_form_weights();

		Eigen::MatrixXd velocity_rhs_;
		std::vector<std::shared_ptr<solver::Form>> forms_;
		std::vector<std::shared_ptr<solver::AugmentedLagrangianForm>> al_forms_;
		std::shared_ptr<solver::NLProblem> nl_problem_;
		std::shared_ptr<solver::StackedForm> stacked_form_;
		std::shared_ptr<solver::NavierStokesForm> navier_stokes_form_;
		std::shared_ptr<solver::MixedLinearForm> mixed_form_;
		std::shared_ptr<solver::AveragePressureForm> average_pressure_form_;
		std::shared_ptr<solver::BodyForm> body_form_;
		std::shared_ptr<solver::InertiaForm> inertia_form_;
	};
} // namespace polyfem::varform
