#pragma once

#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/assembler/Problem.hpp>
#include <polyfem/assembler/RhsAssembler.hpp>
#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/basis/InterfaceData.hpp>
#include <polyfem/mesh/Mesh.hpp>
#include <polyfem/mesh/MeshNodes.hpp>
#include <polyfem/mesh/GeometryLoader.hpp>
#include <polyfem/io/OutputData.hpp>
#include <polyfem/io/OutData.hpp>
#include <polyfem/io/OutStatsData.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/io/Checkpoint.hpp>
#include <polyfem/utils/Types.hpp>
#include <polyfem/varforms/FESpace.hpp>

#include <Eigen/Dense>

#include <functional>
#include <cassert>
#include <iosfwd>
#include <memory>
#include <optional>
#include <map>
#include <vector>
#include <string>

namespace polyfem
{
	namespace io
	{
		class OutputWriter;
	}
	namespace time_integrator
	{
		class BDF;
		class ImplicitTimeIntegrator;
	} // namespace time_integrator

	namespace test
	{
		class VarFormTestAccess;
	}

	namespace varform
	{
		struct InitialConditionOverride
		{
			Eigen::MatrixXd solution;
			Eigen::MatrixXd velocity;
			Eigen::MatrixXd acceleration;
			/// Macro G for decomposing solution as u = fluctuation + G X; empty when absent.
			Eigen::MatrixXd displacement_gradient;
		};

		// Called after each completed forward-simulation step.
		using ForwardStepCallback = std::function<void(int step, const Eigen::MatrixXd &solution)>;

		class VarForm
		{
			friend class polyfem::test::VarFormTestAccess;

		public:
			explicit VarForm(const io::ResourceIO &resources)
				: resources_(resources) {}
			virtual ~VarForm() = default;

			/// @brief Get the name of the variational formulation
			/// @return Name of the variational formulation
			virtual std::string name() const = 0;

			/// @brief Reset the internal state of the variational formulation, e.g. when loading a new mesh.
			/// The loads, the boundary values and the time settings stay the ones of init().
			/// @param args json input arguments, used to determine which data to reset
			virtual void set_args(const json &args)
			{
				flush_output();
				clear_solve_data();
				this->args = args;
				prepared_ = false;
				output_sampler_initialized_ = false;
			}

			/// @brief Initialize the variational formulation with the given parameters
			/// @param formulation name of the variational formulation
			/// @param units unit system to use for the formulation
			/// @param args json input arguments, used to initialize the formulation
			/// @param out_path output path for the formulation, used to save intermediate data
			virtual void init(
				const std::string &formulation,
				const Units &units,
				const json &args,
				const std::string &out_path);

			void set_checkpoint_reader(const io::CheckpointReader &reader) { checkpoint_reader_ = std::cref(reader); }

			/// Check time configuration after the derived formulation initializes its problem.
			virtual void validate_time_dependence() const;

			/// @brief Set the mesh for the variational formulation
			/// @param mesh unique pointer to the mesh to use for the formulation
			void set_mesh(std::unique_ptr<mesh::Mesh> mesh, const double loading_mesh_time = 0);
			void set_geometry(mesh::LoadedGeometry geometry, double loading_mesh_time = 0);

			/// @brief Solve the variational formulation and store the solution in the given matrix
			/// @param sol matrix to store the solution
			/// @param initial_condition_override Optional initial condition.
			/// @param post_step Post simulation step callback.
			void solve(
				Eigen::MatrixXd &sol,
				const InitialConditionOverride *initial_condition_override = nullptr,
				const ForwardStepCallback &post_step = {});

			void set_time_callback(const std::function<void(int, int, double, double)> &callback) { time_callback = callback; }

			/// @brief Get the problem dimension of the variational formulation, for output purposes
			/// @return Problem dimension
			int problem_dimension() const;
			/// @brief Check if contact is enabled for the variational formulation, for output purposes
			/// @return True if contact is enabled, false otherwise
			virtual bool is_contact_enabled() const { return false; }

			/// @brief Get the output space of the variational formulation, for output purposes
			/// @return Output space
			virtual io::OutputSpace output_space() const = 0;
			/// Whether the output index and frame selection include this timestep.
			bool should_save_timestep(int step) const;
			/// @brief Get the output fields of the variational formulation, for output purposes
			/// @param sample Output sample
			/// @param solution Solution matrix
			/// @param options Output field options
			/// @return Output fields
			virtual std::vector<io::OutputField> output_fields(
				const io::OutputSample &sample,
				const Eigen::MatrixXd &solution,
				const io::OutputFieldOptions &options) const = 0;

			/// @brief Get the runtime timings of the variational formulation, for output purposes
			/// @return Runtime timings
			const io::OutRuntimeData &output_timings() const { return timings; }
			/// @brief Get the error statistics of the variational formulation, for output purposes
			/// @return Error statistics
			virtual io::OutStatsData compute_errors(const Eigen::MatrixXd &solution) = 0;

			/// @brief Save the solution to a JSON file, for output purposes
			/// @param solution Solution matrix to save
			/// @param out Output stream to save the solution
			virtual void save_json(const Eigen::MatrixXd &solution, std::ostream &out) const = 0;
			/// @brief 	Save the solution to a JSON file, for output purposes
			/// @param solution
			void save_json(const Eigen::MatrixXd &solution) const;
			virtual void export_data(const Eigen::MatrixXd &solution) const = 0;

			virtual void serialize_checkpoint(
				io::CheckpointWriter &writer,
				const Eigen::MatrixXd &solution,
				const io::CheckpointMetadata &metadata) const;
			virtual void deserialize_checkpoint(
				const io::CheckpointReader &reader,
				Eigen::MatrixXd &solution);

		protected:
			/// Prepare all discretization and assembly data without running a solve.
			void prepare();

			std::string resolve_output_path(const std::string &path) const;
			/// Write /output/data/solution and /output/data/nodes for the primary space.
			/// @param[in] value_dim components of the solution
			/// @param[in] solution coefficients, extra rows after those of the space are ignored
			/// @param[in] reorder write one row per vertex of the input mesh, nan for vertices without a node
			void export_nodal_data(const FESpace &space, const int value_dim, const Eigen::MatrixXd &solution, const bool reorder) const;

			void set_materials(assembler::Assembler &assembler, const int size) const;
			void restore_checkpoint_integrator(
				const std::shared_ptr<time_integrator::ImplicitTimeIntegrator> &integrator,
				const std::string &group,
				double dt,
				const std::string &ordering,
				const FESpace &space,
				int block_size) const;
			void write_checkpoint_ordering(
				io::CheckpointWriter &writer,
				const std::string &name,
				const FESpace &space) const;
			void reorder_checkpoint_block(
				const io::CheckpointReader &reader,
				const std::string &name,
				const FESpace &space,
				int block_size,
				int row_offset,
				Eigen::MatrixXd &value) const;
			Eigen::VectorXi checkpoint_ordering(const FESpace &space) const;
			void validate_checkpoint_solution(const Eigen::MatrixXd &solution, int expected_rows) const;
			bool checkpoint_reorder_enabled() const;
			virtual void reset() = 0;
			/// Drop the forms and assemblers of the last solve, which belong to the previous mesh and settings.
			virtual void clear_solve_data() {}

			virtual void load_mesh(const mesh::Mesh &mesh, const json &args) = 0;
			virtual void build_basis(mesh::Mesh &mesh, const bool iso_parametric, const json &args) = 0;
			void assign_discr_orders(const json &space_args, const mesh::Mesh &mesh, Eigen::VectorXi &disc_orders, Eigen::VectorXi &disc_ordersq);
			void assign_discr_orders(const json &space_args, const int fe_space_id, const mesh::Mesh &mesh, Eigen::VectorXi &disc_orders, Eigen::VectorXi &disc_ordersq);
			virtual void assemble_rhs(const mesh::Mesh &mesh) = 0;
			virtual void assemble_mass_mat(const mesh::Mesh &mesh, const json &args) = 0;
			/// Time of the density in the mass matrix: the initial time, or 1 without `time` in the input, like the loads of static problems.
			/// All time steps use the same matrix, so with inertia it is an error if the density changes with time.
			double mass_time(const assembler::Density &density, const bool has_inertia = true) const;
			/// True if solve_problem writes the files of the option output/stats.
			virtual bool writes_solver_stats() const { return false; }

			virtual void solve_problem(
				Eigen::MatrixXd &sol,
				const InitialConditionOverride *initial_condition_override,
				const ForwardStepCallback &post_step) = 0;
			QuadratureOrders n_boundary_samples(const int discr_order, const int discr_orderq, const int gdiscr_order) const;

			void build_fe_space(
				mesh::Mesh &mesh,
				const bool iso_parametric,
				const Eigen::VectorXi &disc_orders,
				const Eigen::VectorXi &disc_ordersq,
				const std::string &basis_type,
				const std::string &poly_basis_type,
				const assembler::Assembler &space_assembler,
				const int value_dim,
				const int quadrature_order,
				const int mass_quadrature_order,
				const bool use_corner_quadrature,
				const int n_harmonic_samples,
				const int integral_constraints,
				FESpace &space,
				VarFormBoundaryState &boundary,
				std::shared_ptr<GeometryMapping> geometry = nullptr);

		private:
			void build_polygonal_basis(
				const mesh::Mesh &mesh,
				const std::string &poly_basis_type,
				const assembler::Assembler &space_assembler,
				bool iso_parametric,
				const int quadrature_order,
				const int mass_quadrature_order,
				const int n_harmonic_samples,
				const int integral_constraints,
				FESpace &space,
				VarFormBoundaryState &boundary);

		protected:
			/// Input-order -> internal node map of an FE space. build_fe_space only
			/// calls this for spaces that build their own geometry; secondary spaces
			/// sharing a geometry (e.g. the growth space) must call it themselves.
			void build_node_mapping(
				const mesh::Mesh &mesh,
				const std::string &basis_type,
				const FESpace &space,
				Eigen::VectorXi &space_in_node_to_node,
				Eigen::VectorXi &space_in_primitive_to_primitive) const;

			virtual void build_rhs_assembler() = 0;
			virtual void set_obstacle(mesh::Obstacle &&obstacle);

			void save_step_state(
				const double t0,
				const double dt,
				const int t,
				const Eigen::MatrixXd &solution,
				const time_integrator::ImplicitTimeIntegrator *time_integrator) const;

			void ensure_output_sampler() const;
			void save_timestep(const double time, const int t, const double t0, const double dt, const Eigen::MatrixXd &solution) const;
			bool save_timestep_to_vtm(
				const double time, const int t, const double dt,
				const Eigen::MatrixXd &solution, paraviewo::VTMWriter &vtm,
				const std::string &block_prefix, io::OutGeometryData::WriteJobs *writes = nullptr) const;
			/// Write solve_<i>.vtu for save_solve_sequence_debug; step is the time step that is solved.
			void save_subsolve(const int i, const int step, const Eigen::MatrixXd &solution) const;
			int output_file_index(const int t) const;
			/// Time of the output file with index 0: a continued simulation starts at
			/// the time t0 of its checkpoint, but keeps the file indices of the first run.
			double first_output_time(const double t0, const double dt) const;
			void notify_time_step(const int t, const int time_steps, const double t0, const double dt) const;
			void init_child_varform(
				VarForm &child,
				const std::string &formulation,
				const Units &units,
				const json &args,
				const std::string &out_path) const;

			io::OutGeometryData::ExportOptions export_options(const io::OutputSpace &space) const;
			io::OutputFieldFunction output_field_function(const Eigen::MatrixXd &solution, const io::OutGeometryData::ExportOptions &opts) const;
			/// Capture mutable timestep data for deferred field evaluation.
			/// An empty callback requests immediate field preparation.
			virtual io::OutputFieldFunction snapshot_output_fields(
				const Eigen::MatrixXd &solution, const io::OutGeometryData::ExportOptions &opts,
				const io::OutputSpace &space, double time, double dt) const { return {}; }
			void flush_output() const;

			/// current problem, it contains rhs and bc
			std::shared_ptr<assembler::Problem> problem;
			Units units;
			json args;

			io::OutStatsData stats;

			/// runtime statistics
			io::OutRuntimeData timings;

			std::string output_path;
			std::optional<std::reference_wrapper<const io::CheckpointReader>> checkpoint_reader_;

			std::unique_ptr<mesh::Mesh> mesh_;

			std::function<void(int, int, double, double)> time_callback;

			mutable io::OutGeometryData output_geometry_;
			mutable bool output_sampler_initialized_ = false;
			mutable io::OutputWriter *output_writer_ = nullptr;
			bool prepared_ = false;
			int output_index_offset_ = 0;

		protected:
			const io::ResourceIO &resources_;

			/// The positions of the nodes with the given ids.
			static void rebuild_node_positions(
				const std::vector<basis::ElementBases> &bases,
				const std::vector<int> &node_ids,
				std::vector<RowVectorNd> &positions);
		};
	} // namespace varform
} // namespace polyfem
