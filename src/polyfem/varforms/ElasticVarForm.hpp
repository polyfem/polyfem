#pragma once

#include <polyfem/varforms/VarForm.hpp>

#include <polyfem/assembler/Mass.hpp>

namespace polyfem::mesh
{
	class Obstacle;
}

namespace polyfem::solver
{
	class ContactForm;
	class Form;
} // namespace polyfem::solver

namespace polyfem::time_integrator
{
	class ImplicitTimeIntegrator;
}

namespace polyfem::varform
{
	class ElasticVarForm : public VarForm
	{
		friend class polyfem::test::VarFormTestAccess;
		friend class NavierStokesFSIVarForm;

	public:
		using VarForm::VarForm;
		void init(const std::string &formulation, const Units &units, const json &args, const std::string &out_path) override;

		void save_json(const Eigen::MatrixXd &solution, std::ostream &out) const override;
		void export_data(const Eigen::MatrixXd &solution) const override;
		io::OutputSpace output_space() const override;
		io::OutStatsData compute_errors(const Eigen::MatrixXd &solution) override;
		void serialize_checkpoint(io::CheckpointWriter &writer, const Eigen::MatrixXd &solution, const io::CheckpointMetadata &metadata) const override;
		void deserialize_checkpoint(const io::CheckpointReader &reader, Eigen::MatrixXd &solution) override;

	protected:
		struct ElasticOutputState
		{
			Eigen::VectorXd velocity;
			Eigen::VectorXd acceleration;
			std::vector<io::OutputField> forces;
			Eigen::VectorXd elastic_gradient;
			Eigen::VectorXd contact_gradient;
		};

		/// Stretch without stress at local points of an element, see assembler::OutputData
		using FreeStretch = std::function<Eigen::VectorXd(const int element_id, const Eigen::MatrixXd &local_points)>;
		/// The free stretch that belongs to a solution with all unknowns, empty if there is none
		virtual FreeStretch free_stretch(const Eigen::MatrixXd &solution, const double time) const { return {}; }

		io::OutputFieldFunction snapshot_elastic_output_fields(
			const Eigen::MatrixXd &solution, const io::OutGeometryData::ExportOptions &opts,
			const mesh::Obstacle *obstacle,
			const time_integrator::ImplicitTimeIntegrator *time_integrator,
			const std::vector<std::pair<std::string, std::shared_ptr<solver::Form>>> &named_forms,
			const solver::Form *elastic_form, const solver::ContactForm *contact_form = nullptr) const;
		void reset() override;
		void clear_solve_data() override;
		void load_mesh(const mesh::Mesh &mesh, const json &args) override;
		void build_basis(mesh::Mesh &mesh, const bool iso_parametric, const json &args) override;
		void build_elastic_basis(mesh::Mesh &mesh, const bool iso_parametric, const json &args, const int fe_space_id);
		void assemble_rhs(const mesh::Mesh &mesh) override;
		void assemble_mass_mat(const mesh::Mesh &mesh, const json &args) override;
		void build_rhs_assembler() override;

		void initial_solution(
			Eigen::MatrixXd &solution,
			const InitialConditionOverride *override = nullptr,
			const std::string &state_prefix = "") const;
		void initial_velocity(
			Eigen::MatrixXd &velocity,
			const InitialConditionOverride *override = nullptr,
			const std::string &state_prefix = "") const;
		void initial_acceleration(
			Eigen::MatrixXd &acceleration,
			const InitialConditionOverride *override = nullptr,
			const std::string &state_prefix = "") const;
		QuadratureOrders elastic_boundary_samples() const;
		void build_mesh_matrices(Eigen::MatrixXd &V, Eigen::MatrixXi &F) const;
		void save_elastic_step_state(
			const double t0,
			const double dt,
			const int t,
			const Eigen::MatrixXd &solution,
			const time_integrator::ImplicitTimeIntegrator *time_integrator) const;
		std::vector<io::OutputField> elastic_output_fields(
			const io::OutputSample &sample,
			const Eigen::MatrixXd &solution,
			const io::OutputFieldOptions &options,
			const mesh::Obstacle *obstacle,
			const time_integrator::ImplicitTimeIntegrator *time_integrator,
			const std::vector<std::pair<std::string, std::shared_ptr<solver::Form>>> &named_forms,
			const solver::Form *elastic_form,
			const solver::ContactForm *contact_form = nullptr,
			const ElasticOutputState *output_state = nullptr,
			const FESpace *pressure_space = nullptr,
			const Eigen::MatrixXd *pressure = nullptr,
			const FreeStretch &free_stretch = {}) const;
		/// Derivative of a form with respect to the displacement
		virtual Eigen::VectorXd form_gradient(const solver::Form &form, const Eigen::MatrixXd &solution) const;
		void append_primary_output_fields(
			std::vector<io::OutputField> &fields,
			const io::OutputSample &sample,
			const Eigen::MatrixXd &solution,
			const io::OutputFieldOptions &options,
			const mesh::Obstacle *obstacle = nullptr,
			const StiffnessMatrix *interpolation = nullptr) const;
		Eigen::MatrixXd displaced_output_normals(
			const io::OutputSample &sample,
			const Eigen::MatrixXd &solution) const;

		virtual int n_obstacle_vertices() const { return 0; }

		/// Stress of the files output/data/stress_mat and output/data/mises
		virtual void compute_stress_at_quadrature_points(const Eigen::MatrixXd &solution, const double t, Eigen::MatrixXd &stress, Eigen::VectorXd &von_mises) const;

		/// False for growth problems too: they have a time, but no entry `time` in the input.
		bool has_inertia() const { return problem->is_time_dependent() && !args.value("/time/quasistatic"_json_pointer, true); }

		/// Velocity of a solution, also when the time integrator is not yet updated with it
		Eigen::VectorXd output_velocity(const time_integrator::ImplicitTimeIntegrator &time_integrator, const Eigen::MatrixXd &solution) const;
		/// Acceleration of a solution, also when the time integrator is not yet updated with it
		Eigen::VectorXd output_acceleration(const time_integrator::ImplicitTimeIntegrator &time_integrator, const Eigen::MatrixXd &solution) const;

		/// False from the start of a time step until the time integrator is updated with its solution
		bool integrator_has_solution_ = true;

		FESpace space_;
		VarFormBoundaryState boundary_;

		assembler::AssemblyValsCache ass_vals_cache_;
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

		double t0 = 0;
		int time_steps = 0;
		double dt = 0;
	};
} // namespace polyfem::varform
