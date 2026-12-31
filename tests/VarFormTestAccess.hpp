#pragma once

#include <polyfem/mesh/Obstacle.hpp>
#include <polyfem/io/OutputWriter.hpp>
#include <polyfem/varforms/BilaplacianVarForm.hpp>
#include <polyfem/varforms/FluidVarForm.hpp>
#include <polyfem/varforms/LinearElasticVarForm.hpp>
#include <polyfem/varforms/NavierStokesFSIVarForm.hpp>
#include <polyfem/varforms/NonlinearElasticVarForm.hpp>
#include <polyfem/varforms/OperatorSplittingVarForm.hpp>
#include <polyfem/varforms/ScalarVarForm.hpp>
#include <polyfem/solver/forms/BodyForm.hpp>
#include <polyfem/solver/forms/FSIInterfaceForm.hpp>

#include <stdexcept>

namespace polyfem::test
{
	struct VarFormDebugData
	{
		const mesh::Mesh *mesh = nullptr;
		const assembler::Assembler *assembler = nullptr;
		const std::vector<basis::ElementBases> *bases = nullptr;
		const std::vector<basis::ElementBases> *geometry_bases = nullptr;
		const std::vector<mesh::LocalBoundary> *total_local_boundary = nullptr;
		int n_bases = 0;
		int n_obstacle_vertices = 0;
		const mesh::MeshNodes *mesh_nodes = nullptr; ///< of the primary space
	};

	struct ElasticFormDebugData
	{
		const mesh::Mesh &mesh;
		const varform::FESpace &space;
		std::vector<basis::ElementBases> &bases;
		const varform::VarFormBoundaryState &boundary;
		assembler::AssemblyValsCache &assembly_cache;
		assembler::AssemblyValsCache &mass_assembly_cache;
		const StiffnessMatrix &mass;
		const Eigen::MatrixXd &rhs;
		assembler::Assembler &assembler;
		assembler::Mass &mass_assembler;
		const assembler::Problem &problem;
		std::shared_ptr<assembler::RhsAssembler> rhs_assembler;
		QuadratureOrders boundary_samples;
		double average_mass;
	};

	struct NavierStokesFSIDebugData
	{
		std::shared_ptr<solver::NavierStokesFSIForm> ale_form;
		std::shared_ptr<solver::FSIInterfaceForm> interface_form;
		std::shared_ptr<solver::NavierStokesFSIAveragePressureForm> average_pressure_form;
		const std::vector<basis::ElementBases> *pressure_bases = nullptr;
		const std::vector<basis::ElementBases> *mesh_displacement_bases = nullptr;
		const std::vector<basis::ElementBases> *geometry_bases = nullptr;
		const assembler::AssemblyValsCache *pressure_cache = nullptr;
		const assembler::AssemblyValsCache *mesh_displacement_cache = nullptr;
		std::shared_ptr<solver::NLProblem> problem;
		std::shared_ptr<varform::NonlinearElasticTransientVarForm> solid_varform;
		const mesh::Mesh *fluid_mesh = nullptr;
		const mesh::Mesh *solid_mesh = nullptr;
		int velocity_ndof = 0;
		int pressure_ndof = 0;
		int mesh_displacement_ndof = 0;
		int solid_displacement_ndof = 0;
		int solid_displacement_offset = 0;
		int fluid_multiplier_ndof = 0;
		int mesh_multiplier_ndof = 0;
		int fluid_multiplier_offset = 0;
		int mesh_multiplier_offset = 0;
		int average_pressure_offset = 0;
		int interface_size = 0;
		bool is_volume = false;
	};

	class VarFormTestAccess
	{
	public:
		static void prepare(varform::VarForm &form)
		{
			form.prepare();
		}

		static io::OutputFieldFunction snapshot_output_fields(const varform::VarForm &form, const Eigen::MatrixXd &solution)
		{
			const auto space = form.output_space();
			return form.snapshot_output_fields(solution, form.export_options(space), space, 0.125, 0.01);
		}

		static void save_timestep(varform::VarForm &form, const Eigen::MatrixXd &solution, const bool asynchronous)
		{
			io::OutputWriter writer(asynchronous);
			auto *previous = form.output_writer_;
			form.output_writer_ = &writer;
			try
			{
				writer.execute([&] { form.save_timestep(1.0, 1, 0.0, 1.0, solution); });
				writer.finish();
			}
			catch (...)
			{
				form.output_writer_ = previous;
				throw;
			}
			form.output_writer_ = previous;
		}

		static io::OutputFieldFunction snapshot_elastic_fields(
			const varform::ElasticVarForm &form, const Eigen::MatrixXd &solution,
			const time_integrator::ImplicitTimeIntegrator *integrator,
			const std::vector<std::pair<std::string, std::shared_ptr<solver::Form>>> &forms)
		{
			const auto space = form.output_space();
			return form.snapshot_elastic_output_fields(solution, form.export_options(space), nullptr, integrator, forms, nullptr);
		}

		/// One entry per nonlinear subsolve of the last solve, as written to the output statistics.
		static const json &solver_info(const varform::VarForm &form)
		{
			return form.stats.solver_info;
		}

		/// The mesh of the form, also before prepare().
		static const mesh::Mesh &mesh(const varform::VarForm &form)
		{
			return *form.mesh_;
		}

		/// Make the next prepare() rebuild everything, as a geometry update does.
		static void invalidate(varform::VarForm &form)
		{
			form.set_args(form.args);
		}

		static const json &args(const varform::VarForm &form)
		{
			return form.args;
		}

		static const assembler::Problem &problem(const varform::VarForm &form)
		{
			return *form.problem;
		}

		/// The solid of FSI with two meshes, also before prepare().
		static const varform::VarForm &fsi_solid(const varform::VarForm &form)
		{
			return *dynamic_cast<const varform::NavierStokesFSIVarForm &>(form).solid_varform_;
		}

		static ElasticFormDebugData elastic_form_data(varform::ElasticVarForm &form)
		{
			return {
				*form.mesh_, form.space_, *form.space_.bases, form.boundary_, form.ass_vals_cache_, form.mass_ass_vals_cache_,
				form.mass_, form.rhs_, *form.primary_assembler_, *form.mass_assembler_,
				*form.problem, form.rhs_assembler_, form.elastic_boundary_samples(), form.avg_mass_};
		}

		static void build_collision_mesh(varform::ElasticVarForm &form, ipc::CollisionMesh &collision_mesh)
		{
			const io::OutputSpace output = form.output_space();
			if (output.obstacle == nullptr)
				throw std::runtime_error("Elastic contact fixture requires obstacle storage.");
			varform::NonlinearElasticVarForm::build_collision_mesh(
				*form.mesh_, form.space_.n_bases, form.space_.basis_list(),
				form.space_.geometry_basis_list(), form.boundary_.total_local_boundary,
				*output.obstacle, form.args, form.resources_, form.space_.space_in_node_to_node,
				collision_mesh);
		}

		static std::shared_ptr<assembler::PressureAssembler> build_pressure_assembler(varform::ElasticVarForm &form)
		{
			const io::OutputSpace output = form.output_space();
			if (output.obstacle == nullptr)
				throw std::runtime_error("Elastic pressure fixture requires obstacle storage.");
			return std::make_shared<assembler::PressureAssembler>(
				*form.primary_assembler_, *form.mesh_, *output.obstacle,
				form.boundary_.local_pressure_boundary, form.boundary_.local_pressure_cavity,
				form.boundary_.boundary_nodes,
				form.space_.n_bases, form.mesh_->dimension(), form.space_.basis_list(),
				form.space_.geometry_basis_list(), *form.problem, /*atmospheric_pressure=*/101.3e3);
		}

		static void set_materials(varform::ElasticVarForm &form, assembler::Assembler &assembler)
		{
			form.set_materials(assembler, form.mesh_->dimension());
		}

		static void build_mesh_matrices(const varform::ElasticVarForm &form, Eigen::MatrixXd &vertices, Eigen::MatrixXi &elements)
		{
			form.build_mesh_matrices(vertices, elements);
		}

		static VarFormDebugData debug_data(const varform::VarForm &form)
		{
			const io::OutputSpace output_space = form.output_space();

			if (const auto *elastic = dynamic_cast<const varform::ElasticVarForm *>(&form))
			{
				return {
					output_space.mesh,
					elastic->primary_assembler_.get(),
					&elastic->space_.basis_list(),
					output_space.geometry_bases,
					output_space.total_local_boundary,
					elastic->space_.n_bases,
					output_space.obstacle ? output_space.obstacle->n_vertices() : 0,
					elastic->space_.mesh_nodes.get()};
			}

			if (const auto *fluid = dynamic_cast<const varform::FluidVarForm *>(&form))
			{
				return {
					output_space.mesh,
					fluid->primary_assembler_.get(),
					&fluid->space_.basis_list(),
					output_space.geometry_bases,
					output_space.total_local_boundary,
					fluid->space_.n_bases,
					0,
					fluid->space_.mesh_nodes.get()};
			}

			if (const auto *bilaplacian = dynamic_cast<const varform::BilaplacianVarForm *>(&form))
			{
				return {
					output_space.mesh,
					bilaplacian->primary_assembler_.get(),
					&bilaplacian->space_.basis_list(),
					output_space.geometry_bases,
					output_space.total_local_boundary,
					bilaplacian->space_.n_bases,
					0,
					bilaplacian->space_.mesh_nodes.get()};
			}

			if (const auto *scalar = dynamic_cast<const varform::ScalarVarForm *>(&form))
			{
				return {
					output_space.mesh,
					scalar->primary_assembler_.get(),
					&scalar->space_.basis_list(),
					output_space.geometry_bases,
					output_space.total_local_boundary,
					scalar->space_.n_bases,
					0,
					scalar->space_.mesh_nodes.get()};
			}

			if (const auto *splitting = dynamic_cast<const varform::OperatorSplittingVarForm *>(&form))
			{
				return {
					output_space.mesh,
					splitting->primary_assembler_.get(),
					&splitting->space_.basis_list(),
					output_space.geometry_bases,
					output_space.total_local_boundary,
					splitting->space_.n_bases,
					0,
					splitting->space_.mesh_nodes.get()};
			}

			throw std::runtime_error("Unsupported VarForm test debug data request.");
		}

		static bool build_stiffness_mat(varform::VarForm &form, StiffnessMatrix &stiffness)
		{
			if (auto *linear_elastic = dynamic_cast<varform::LinearElasticVarForm *>(&form))
			{
				linear_elastic->build_stiffness_mat(stiffness);
				return true;
			}
			if (auto *scalar = dynamic_cast<varform::ScalarVarForm *>(&form))
			{
				scalar->build_stiffness_mat(stiffness);
				return true;
			}
			return false;
		}

		static const StiffnessMatrix &mass_matrix(const varform::VarForm &form)
		{
			if (const auto *elastic = dynamic_cast<const varform::ElasticVarForm *>(&form))
				return elastic->mass_;
			if (const auto *fluid = dynamic_cast<const varform::FluidVarForm *>(&form))
				return fluid->mass_;
			if (const auto *bilaplacian = dynamic_cast<const varform::BilaplacianVarForm *>(&form))
				return bilaplacian->mass_;
			if (const auto *scalar = dynamic_cast<const varform::ScalarVarForm *>(&form))
				return scalar->mass_;
			throw std::runtime_error("Unsupported VarForm test mass matrix request.");
		}

		static NavierStokesFSIDebugData navier_stokes_fsi_data(const varform::VarForm &form)
		{
			const auto *fsi = dynamic_cast<const varform::NavierStokesFSIVarForm *>(&form);
			if (fsi == nullptr)
				throw std::runtime_error("VarForm is not NavierStokesFSI.");
			const io::OutputSpace solid_output = fsi->solid_varform_
													 ? fsi->solid_varform_->output_space()
													 : io::OutputSpace{};
			return {
				fsi->ale_form_,
				fsi->interface_form_,
				fsi->average_pressure_form_,
				&fsi->pressure_space_.basis_list(),
				&fsi->mesh_displacement_space_.basis_list(),
				&fsi->space_.geometry_basis_list(),
				&fsi->pressure_ass_vals_cache_,
				&fsi->mesh_displacement_ass_vals_cache_,
				fsi->fsi_problem_,
				fsi->solid_varform_,
				fsi->mesh_.get(),
				solid_output.mesh,
				fsi->primary_ndof(),
				fsi->pressure_space_.n_bases,
				fsi->mesh_displacement_ndof(),
				fsi->solid_displacement_ndof(),
				fsi->solid_displacement_offset(),
				fsi->fluid_interface_multiplier_ndof(),
				fsi->mesh_interface_multiplier_ndof(),
				fsi->fluid_interface_multiplier_offset(),
				fsi->mesh_interface_multiplier_offset(),
				fsi->average_pressure_offset(),
				int(fsi->interface_2d_.size()),
				fsi->mesh_ != nullptr && fsi->mesh_->is_volume()};
		}

		/// The body form that a static scalar solve exposes for derivatives.
		static const solver::Form &body_form(const varform::VarForm &form)
		{
			return *dynamic_cast<const varform::ScalarVarForm &>(form).solve_data_.body_form;
		}

		static const std::vector<int> &constrained_dofs(const varform::VarForm &form)
		{
			return dynamic_cast<const varform::ScalarVarForm &>(form).boundary_.boundary_nodes;
		}
	};
} // namespace polyfem::test
