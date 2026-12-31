#pragma once

#include <polyfem/varforms/ElasticVarForm.hpp>

#include <polyfem/assembler/PressureAssembler.hpp>
#include <polyfem/assembler/MacroStrain.hpp>
#include <polyfem/assembler/ViscousDamping.hpp>
#include <polyfem/solver/SolveData.hpp>

#include <ipc/collision_mesh.hpp>

#include <functional>

namespace polyfem::varform
{
	class NonlinearElasticVarForm : public ElasticVarForm
	{
	public:
		using ElasticVarForm::ElasticVarForm;
		void init(const std::string &formulation, const Units &units, const json &args, const std::string &out_path) override;

		bool is_contact_enabled() const override
		{
			return args["contact"]["enabled"];
		}
		io::OutputSpace output_space() const override;
		void serialize_checkpoint(io::CheckpointWriter &writer, const Eigen::MatrixXd &solution, const io::CheckpointMetadata &metadata) const override;
		std::vector<io::OutputField> output_fields(
			const io::OutputSample &sample,
			const Eigen::MatrixXd &solution,
			const io::OutputFieldOptions &options) const override;

		/// Prepare the standard nonlinear-elastic assembly state for use as a
		/// block in a larger nonlinear problem. This does not construct or solve
		/// the child NLProblem.
		void prepare_for_embedding();
		void initial_solution_for_embedding(Eigen::MatrixXd &solution, const std::string &state_prefix = "") const;
		void init_forms_for_embedding(Eigen::MatrixXd &solution, double t, const std::string &state_prefix = "");
		void advance_for_embedding(const Eigen::VectorXd &solution);
		void update_barrier_stiffness_for_embedding(const Eigen::VectorXd &solution);
		bool save_timestep_for_embedding(
			double time, int step, double dt, const Eigen::MatrixXd &solution,
			paraviewo::VTMWriter &vtm, const std::string &block_prefix,
			io::OutGeometryData::WriteJobs *writes = nullptr) const;

		int embedding_ndof() const;
		const std::vector<std::shared_ptr<solver::Form>> &embedding_forms() const { return forms; }
		const std::vector<std::shared_ptr<solver::AugmentedLagrangianForm>> &embedding_al_forms() const { return solve_data_.al_form; }
		const StiffnessMatrix &embedding_norm_matrix() const { return pure_mass_; }
		const std::shared_ptr<time_integrator::ImplicitTimeIntegrator> &embedding_time_integrator() const { return solve_data_.time_integrator; }
		const FESpace &embedding_space() const { return space_; }

		static void build_collision_mesh(
			const mesh::Mesh &mesh,
			const int n_bases,
			const std::vector<basis::ElementBases> &bases,
			const std::vector<basis::ElementBases> &geom_bases,
			const std::vector<mesh::LocalBoundary> &total_local_boundary,
			const mesh::Obstacle &obstacle,
			const json &args,
			const io::ResourceIO &resources,
			const Eigen::VectorXi &in_node_to_node,
			ipc::CollisionMesh &collision_mesh);

	protected:
		std::vector<io::OutputField> output_fields(
			const io::OutputSample &sample,
			const Eigen::MatrixXd &displacement,
			const io::OutputFieldOptions &options,
			const FreeStretch &free_stretch) const;

		io::OutputFieldFunction snapshot_output_fields(
			const Eigen::MatrixXd &solution, const io::OutGeometryData::ExportOptions &opts,
			const io::OutputSpace &space, double time, double dt) const override;

		void reset() override;
		void clear_solve_data() override;
		void set_obstacle(mesh::Obstacle &&obstacle) override;
		void load_mesh(const mesh::Mesh &mesh, const json &args) override;
		void build_basis(mesh::Mesh &mesh, const bool iso_parametric, const json &args) override;
		void build_rhs_assembler() override;
		void init_solve(
			Eigen::MatrixXd &sol,
			double t,
			const InitialConditionOverride *initial_condition_override);
		void init_solve_data(
			Eigen::MatrixXd &sol,
			double t,
			const std::string &state_prefix,
			const InitialConditionOverride *initial_condition_override = nullptr);
		virtual void init_forms(const json &args, int dim, Eigen::MatrixXd &sol, double t);
		/// Throws if a material that needs its bound on every element is mixed with others.
		void check_material_mix(const json &args) const;
		bool has_macro_strain() const;
		Eigen::VectorXd init_homogenization_solve(
			Eigen::MatrixXd &solution,
			double time,
			const InitialConditionOverride *initial_condition_override);
		void solve_homogenization_step(
			int step, double time, Eigen::VectorXd &extended_solution,
			Eigen::MatrixXd &solution, const ForwardStepCallback &post_step);
		virtual void solve_tensor_nonlinear(int step, Eigen::MatrixXd &sol, bool init_lagging = true);

		/// Throw if contact is on and the displaced collision mesh intersects itself
		void check_initial_intersections(const Eigen::MatrixXd &displacement) const;
		/// Log the flipped elements if space/advanced/count_flipped_els_continuous is set
		void report_flipped_elements(const Eigen::MatrixXd &displacement) const;

		/// Tolerance on the gradient norm for the iterations with lagged fields
		double lagging_tolerance() const;
		/// Solve again with updated lagged fields (friction, damping, regularization) after the first solve of a step?
		virtual bool iterates_lagging() const { return true; }

		std::shared_ptr<assembler::PressureAssembler> build_pressure_assembler() const;
		void build_collision_mesh(const mesh::Mesh &mesh, const json &args);
		void build_periodic_collision_mesh();
		void preprocess_contact_parameters();

		ipc::CollisionMesh collision_mesh_;
		ipc::CollisionMesh periodic_collision_mesh_;
		Eigen::VectorXi periodic_collision_mesh_to_basis_;
		Eigen::MatrixXi periodic_collision_mesh_cells_; ///< index of the cell of each vertex in each periodic direction
		std::shared_ptr<assembler::PressureAssembler> elasticity_pressure_assembler = nullptr;
		std::shared_ptr<assembler::ViscousDamping> damping_assembler_ = nullptr;
		std::shared_ptr<assembler::ViscousDampingPrev> damping_prev_assembler_ = nullptr;

		mesh::Obstacle obstacle;

		/// Prescribed macro displacement-gradient values and fixed components.
		assembler::MacroStrainValue macro_strain_constraint_;
		/// For periodic structure, displacement u = periodic fluctuation ũ + macro strain GX.
		/// displacement_gradient_ := G.
		Eigen::MatrixXd displacement_gradient_;
		solver::SolveData solve_data_;
		std::vector<std::shared_ptr<solver::Form>> forms;
		bool contact_dhat_was_explicit_ = false;
		/// contact/dhat of the input; args holds the value for the current mesh.
		json configured_dhat_;

		int n_obstacle_vertices() const override { return obstacle.n_vertices(); }

		/// The forces of the periodic contact and of the macro strain act on the periodic fluctuation.
		Eigen::VectorXd form_gradient(const solver::Form &form, const Eigen::MatrixXd &solution) const override;
	};

	class NonlinearElasticTransientVarForm : public NonlinearElasticVarForm
	{
	public:
		using NonlinearElasticVarForm::NonlinearElasticVarForm;
		std::string name() const override { return "NonlinearElasticTransient"; }

	private:
		bool writes_solver_stats() const override { return !has_macro_strain(); }
		void solve_problem(
			Eigen::MatrixXd &sol,
			const InitialConditionOverride *initial_condition_override,
			const ForwardStepCallback &post_step) override;
	};

	class NonlinearElasticStaticVarForm : public NonlinearElasticVarForm
	{
	public:
		using NonlinearElasticVarForm::NonlinearElasticVarForm;
		std::string name() const override { return "NonlinearElasticStatic"; }

	private:
		void solve_problem(
			Eigen::MatrixXd &sol,
			const InitialConditionOverride *initial_condition_override,
			const ForwardStepCallback &post_step) override;
	};
} // namespace polyfem::varform
