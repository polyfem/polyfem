#pragma once

#include <polyfem/varforms/VarForm.hpp>

#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/assembler/Mass.hpp>
#include <polyfem/assembler/RhsAssembler.hpp>

namespace polysolve::linear
{
	class Solver;
}

namespace polyfem::varform
{
	class BilaplacianVarForm : public VarForm
	{
		friend class polyfem::test::VarFormTestAccess;

	public:
		using VarForm::VarForm;
		std::string name() const override { return "Bilaplacian"; }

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

	private:
		void reset() override;
		void load_mesh(const mesh::Mesh &mesh, const json &args) override;
		void build_basis(mesh::Mesh &mesh, const bool iso_parametric, const json &args) override;
		void assemble_rhs(const mesh::Mesh &mesh) override;
		void assemble_mass_mat(const mesh::Mesh &mesh, const json &args) override;
		void solve_problem(
			Eigen::MatrixXd &sol,
			const InitialConditionOverride *initial_condition_override,
			const ForwardStepCallback &post_step) override;

		int stacked_ndof() const;
		void prepare_initial_solution(Eigen::MatrixXd &sol) const;
		void split_solution(const Eigen::MatrixXd &stacked, Eigen::MatrixXd &primary, Eigen::MatrixXd &pressure) const;
		void build_stiffness_mat(StiffnessMatrix &stiffness);
		void solve_linear_system(
			const std::unique_ptr<polysolve::linear::Solver> &solver,
			StiffnessMatrix &A,
			Eigen::VectorXd &b,
			const bool compute_spectrum,
			Eigen::MatrixXd &sol);
		void solve_static_linear(Eigen::MatrixXd &sol);
		void solve_transient_linear(Eigen::MatrixXd &sol);

		void build_rhs_assembler() override
		{
			rhs_assembler_ = build_rhs_assembler(space_, boundary_, mass_ass_vals_cache_, solution_space_id_);
			auxiliary_rhs_assembler_ = build_rhs_assembler(pressure_space_, pressure_boundary_, auxiliary_mass_ass_vals_cache_, auxiliary_space_id_);
		}

		std::shared_ptr<assembler::RhsAssembler> build_rhs_assembler(
			const FESpace &space,
			const VarFormBoundaryState &boundary,
			const assembler::AssemblyValsCache &ass_vals_cache,
			const int fe_space_id);

		/// Load of the Neumann data, the normal derivative of the solution: the right-hand side of the
		/// auxiliary equation int(w psi) + int(grad u . grad psi) = int_boundary(du/dn psi)
		Eigen::MatrixXd assemble_neumann(const double t) const;

		FESpace space_;
		FESpace pressure_space_;
		int solution_space_id_ = -1;
		int auxiliary_space_id_ = -1;

		VarFormBoundaryState boundary_;          ///< Dirichlet conditions and nodal loads of the solution
		VarFormBoundaryState pressure_boundary_; ///< Neumann conditions of the solution, which load the auxiliary space

		assembler::AssemblyValsCache ass_vals_cache_;
		assembler::AssemblyValsCache pressure_ass_vals_cache_;
		assembler::AssemblyValsCache mass_ass_vals_cache_;
		assembler::AssemblyValsCache pure_mass_ass_vals_cache_;
		assembler::AssemblyValsCache auxiliary_mass_ass_vals_cache_; ///< for the matrix of the auxiliary space

		std::shared_ptr<assembler::RhsAssembler> rhs_assembler_;
		std::shared_ptr<assembler::RhsAssembler> auxiliary_rhs_assembler_;

		StiffnessMatrix mass_;
		StiffnessMatrix pure_mass_;

		double avg_mass_ = 0;
		Eigen::MatrixXd rhs_;

		std::shared_ptr<assembler::Assembler> primary_assembler_ = nullptr;
		std::shared_ptr<assembler::Mass> mass_assembler_ = nullptr;
		std::shared_ptr<assembler::HRZMass> pure_mass_assembler_ = nullptr;
		std::shared_ptr<assembler::MixedAssembler> mixed_assembler_ = nullptr;
		std::shared_ptr<assembler::Assembler> pressure_assembler_ = nullptr;

		double t0 = 0;
		int time_steps = 0;
		double dt = 0;
		std::shared_ptr<time_integrator::ImplicitTimeIntegrator> time_integrator;
	};
} // namespace polyfem::varform
