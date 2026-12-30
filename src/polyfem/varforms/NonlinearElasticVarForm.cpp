#include "NonlinearElasticVarForm.hpp"

#include <polyfem/assembler/AssemblerUtils.hpp>
#include <polyfem/assembler/MacroStrain.hpp>

#include <polyfem/mesh/mesh2D/Mesh2D.hpp>
#include <polyfem/mesh/mesh3D/Mesh3D.hpp>
#include <polyfem/mesh/collision_proxy/CollisionProxy.hpp>

#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MatrixUtils.hpp>
#include <polyfem/utils/StringUtils.hpp>
#include <polyfem/utils/Timer.hpp>
#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <polyfem/io/MatrixIO.hpp>
#include <polyfem/io/QuadratureCheckpoint.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/io/Evaluator.hpp>
#include <polyfem/io/OBJWriter.hpp>
#include <polyfem/io/SolverCSVWriter.hpp>

#include <polyfem/solver/ALSolver.hpp>
#include <polyfem/solver/forms/QuadraticPenaltyForm.hpp>
#include <polyfem/solver/forms/BernsteinIsometricForm.hpp>
#include <polyfem/utils/Experiments.hpp>
#include <polyfem/solver/forms/BernsteinValidityForm.hpp>
#include <polyfem/solver/forms/InversionCheckForm.hpp>
#include <polyfem/solver/NLProblem.hpp>
#include <polyfem/solver/NLHomoProblem.hpp>
#include <polyfem/solver/forms/PeriodicContactForm.hpp>
#include <polyfem/solver/forms/lagrangian/BCLagrangianForm.hpp>
#include <polyfem/solver/forms/lagrangian/MacroStrainLagrangianForm.hpp>
#include <polyfem/solver/forms/FrictionForm.hpp>
#include <polyfem/solver/forms/NormalAdhesionForm.hpp>
#include <polyfem/solver/forms/GCPContactForm.hpp>
#include <polyfem/solver/forms/TangentialAdhesionForm.hpp>
#include <polyfem/solver/forms/lagrangian/PeriodicBoundaryLagrangianForm.hpp>
#include <polyfem/time_integrator/ImplicitTimeIntegrator.hpp>

#include <igl/Timer.h>
#include <igl/edges.h>

#include <ipc/ipc.hpp>

#include <polysolve/linear/Solver.hpp>
#include <polysolve/nonlinear/Solver.hpp>

#include <algorithm>
#include <memory>
#include <set>
#include <utility>
#include <cmath>
#include <fstream>
#include <limits>

namespace polyfem::varform
{
	using namespace solver;
	using namespace time_integrator;

	namespace
	{
		/// @brief The pairs of collision body IDs that may collide, smaller ID first.
		/// @param collision_pairs contact/collision_pairs: pairs [a, b], or groups [a, b, c, ...], which
		/// stand for all the pairs in the group
		/// @param vertex_body_ids Collision body IDs of each vertex, empty if there are none
		std::set<std::pair<int, int>> expand_collision_pairs(
			const json &collision_pairs, const std::vector<std::set<int>> &vertex_body_ids)
		{
			if (vertex_body_ids.empty())
			{
				if (!collision_pairs.empty())
					log_and_throw_error(
						"contact/collision_pairs needs the body IDs of a preconstructed collision mesh (contact/collision_mesh/collision_body_ids)");
				return {};
			}

			std::set<int> known_ids;
			for (const std::set<int> &ids : vertex_body_ids)
				known_ids.insert(ids.begin(), ids.end());

			std::set<std::pair<int, int>> pairs;
			for (const json &group : collision_pairs)
			{
				const std::vector<int> ids = group.get<std::vector<int>>();
				if (ids.size() < 2)
					logger().warn("contact/collision_pairs: {} allows no collision; a pair needs two IDs, [a, a] for a body with itself", group.dump());
				for (size_t i = 0; i < ids.size(); i++)
				{
					if (known_ids.count(ids[i]) == 0)
						logger().warn("contact/collision_pairs: no face has the body ID {} of {}", ids[i], group.dump());
					for (size_t j = i + 1; j < ids.size(); j++)
						pairs.emplace(std::min(ids[i], ids[j]), std::max(ids[i], ids[j]));
				}
			}
			if (pairs.empty())
				logger().warn("The collision mesh has body IDs but contact/collision_pairs allows no pair: bodies collide only with obstacles");
			return pairs;
		}
	} // namespace

	void NonlinearElasticVarForm::init(const std::string &formulation, const Units &units, const json &args, const std::string &out_path)
	{
		json clean_args = args;
		const bool contact_dhat_was_explicit = clean_args["contact"].value("_dhat_was_explicit", false);
		clean_args["contact"].erase("_dhat_was_explicit");
		ElasticVarForm::init(formulation, units, clean_args, out_path);
		contact_dhat_was_explicit_ = contact_dhat_was_explicit;
	}

	void NonlinearElasticVarForm::save_last_accepted_result() const
	{
		if (!solve_data_.nl_problem)
			return;
		const auto &accepted = solve_data_.nl_problem->last_accepted_iterate();
		if (!accepted || accepted->solution.size() == 0)
			return;

		const auto space = output_space();
		const auto opts = export_options(space);
		const Eigen::MatrixXd solution = accepted->solution;
		const std::string solution_path = resolve_output_path("last_accepted_solution.txt");
		if (save_solution_matrix(solution_path, solution, opts.reorder_output))
			logger().info("Saved last accepted solution at t={} to {}", accepted->time, solution_path);
		else
			logger().error("Could not write last accepted solution to {}", solution_path);

		ensure_output_sampler();
		output_geometry_.save_vtu(
			resolve_output_path("last_accepted.vtu"), space,
			output_field_function(solution, opts), accepted->time, problem->is_time_dependent() ? dt : 1.0, opts);
	}

	void NonlinearElasticVarForm::save_static_rejection(
		const ElasticForm::StaticRejection &rejection,
		const ElasticForm::QuadratureSnapshot &after_refinement, const double time)
	{
		const int element = rejection.element;
		auto space = output_space();
		space.collision_mesh = nullptr;
		auto opts = export_options(space);
		opts.fields = {"solution"};
		opts.volume = true;
		opts.surface = opts.wire = opts.points = opts.sol_on_grid = false;

		const std::filesystem::path directory = resolve_output_path(fmt::format("static_check_failure_{:04d}", ++static_rejection_exports_));
		std::filesystem::create_directories(directory);
		if (element >= 0)
		{
			const auto to_json = [](const ElasticForm::QuadratureSnapshot &snapshot) {
				json points = json::array();
				for (int i = 0; i < snapshot.rule.size(); ++i)
				{
					const Eigen::RowVectorXd point = snapshot.rule.points.row(i);
					json sample = {{"point", std::vector<double>(point.data(), point.data() + point.size())},
								   {"weight", snapshot.rule.weights(i)}, {"integration_weight", snapshot.integration_weights(i)}};
					if (const auto dir = snapshot.limit_directions.find(i); dir != snapshot.limit_directions.end())
						sample["limit_direction"] = std::vector<double>(dir->second.data(), dir->second.data() + dir->second.size());
					points.push_back(std::move(sample));
				}
				return points;
			};
			const json quadrature = {{"element", element}, {"witness_depth", rejection.witness_depth}, {"time", time},
									 {"coordinate_system", "reference simplex"},
									 {"before_refinement", to_json(rejection.before_refinement)}, {"after_refinement", to_json(after_refinement)}};
			const auto path = directory / "quadrature.json";
			std::ofstream out(path);
			out << quadrature.dump(2) << '\n';
			out.close();
			if (!out)
				logger().error("Could not write quadrature to {}", path.string());
		}
		ensure_output_sampler();
		const double step_dt = problem->is_time_dependent() ? dt : 1.0;
		const auto save = [&](const char *stem, const Eigen::MatrixXd &solution) {
			save_solution_matrix((directory / (std::string(stem) + "_solution.txt")).string(), solution, opts.reorder_output);
			const auto displacement = output_field_function(solution, opts);
			const auto fields = [&, element](const io::OutputSample &sample) {
				auto result = displacement(sample);
				if (element >= 0 && sample.element_ids.size() <= sample.points.rows())
				{
					Eigen::MatrixXd mask = Eigen::MatrixXd::Zero(sample.points.rows(), 1);
					mask.topRows(sample.element_ids.size()) = (sample.element_ids.array() == element).cast<double>().matrix();
					result.push_back({"rejected_element", std::move(mask), io::OutputField::Association::Point});
				}
				return result;
			};
			output_geometry_.save_vtu(
				(directory / (std::string(stem) + ".vtu")).string(), space, fields, time, step_dt, opts);
		};
		logger().info("Exporting static Jacobian line-search failure at element {} (witness depth {}, t={}) to {}",
					  element, rejection.witness_depth, time, directory.string());
		save("accepted", rejection.current);
		save("rejected", rejection.trial);
	}

	void NonlinearElasticVarForm::reset()
	{
		ElasticVarForm::reset();
		collision_mesh_ = ipc::CollisionMesh();
		periodic_collision_mesh_ = ipc::CollisionMesh();
		periodic_collision_mesh_to_basis_.resize(0);
		obstacle.clear();
		solve_data_ = solver::SolveData();
		forms.clear();
		macro_strain_constraint_ = assembler::MacroStrainValue();
		displacement_gradient_.resize(0, 0);
		elasticity_pressure_assembler = nullptr;
		damping_assembler_ = nullptr;
		damping_prev_assembler_ = nullptr;
		contact_dhat_was_explicit_ = false;
		static_rejection_exports_ = 0;
	}

	bool NonlinearElasticVarForm::has_macro_strain() const
	{
		return args.contains("/constraints/macro_displacement_gradient"_json_pointer);
	}

	void NonlinearElasticVarForm::load_mesh(const mesh::Mesh &mesh, const json &args)
	{
		ElasticVarForm::load_mesh(mesh, args);
	}

	void NonlinearElasticVarForm::set_obstacle(mesh::Obstacle &&loaded_obstacle)
	{
		obstacle = std::move(loaded_obstacle);
	}

	io::OutputSpace NonlinearElasticVarForm::output_space() const
	{
		auto space = ElasticVarForm::output_space();
		space.collision_mesh = is_contact_enabled() ? &collision_mesh_ : nullptr;
		space.obstacle = &obstacle;
		return space;
	}

	io::OutputFieldFunction NonlinearElasticVarForm::snapshot_output_fields(
		const Eigen::MatrixXd &solution, const io::OutGeometryData::ExportOptions &opts,
		const io::OutputSpace &space, const double time, const double dt) const
	{
		auto elastic_fields = snapshot_elastic_output_fields(solution, opts, space.obstacle,
															 solve_data_.time_integrator.get(), solve_data_.named_forms(),
															 solve_data_.elastic_energy_form(), solve_data_.contact_form.get());
		std::vector<io::OutputField> contact_fields;
		if (space.collision_mesh && (opts.contact_forces || opts.friction_forces || opts.normal_adhesion_forces || opts.tangential_adhesion_forces || (!opts.fields.empty() && opts.export_field("adaptive_dhat"))))
		{
			io::OutputSample sample;
			sample.points = space.collision_mesh->rest_positions();
			sample.domain = io::OutputSample::Domain::Contact;
			sample.cell_count = space.collision_mesh->dim() == 3 ? space.collision_mesh->num_faces() : space.collision_mesh->num_edges();
			sample.time = time;
			sample.dt = dt;
			contact_fields = output_fields(sample, solution, {opts.fields});
		}
		return [elastic_fields = std::move(elastic_fields), contact_fields = std::move(contact_fields)](const io::OutputSample &sample) {
			return sample.domain == io::OutputSample::Domain::Contact ? contact_fields : elastic_fields(sample);
		};
	}

	std::vector<io::OutputField> NonlinearElasticVarForm::output_fields(
		const io::OutputSample &sample,
		const Eigen::MatrixXd &solution,
		const io::OutputFieldOptions &options) const
	{
		std::vector<io::OutputField> fields = elastic_output_fields(
			sample, solution, options, &obstacle, solve_data_.time_integrator.get(),
			solve_data_.named_forms(), solve_data_.elastic_energy_form(), solve_data_.contact_form.get());
		if (!mesh_ || !problem || solution.size() <= 0)
			return fields;
		if (sample.domain != io::OutputSample::Domain::Contact)
			return fields;

		const int actual_dim = problem->is_scalar() ? 1 : mesh_->dimension();
		const auto &paraview_options = args["output"]["paraview"]["options"];
		const bool explicit_fields = !options.fields.empty();

		const auto has_field = [&](const std::string &name) {
			return std::any_of(fields.begin(), fields.end(), [&](const io::OutputField &field) {
				return field.association == io::OutputField::Association::Point && field.name == name;
			});
		};

		const auto append_collision_dof_field = [&](const std::string &name, const Eigen::MatrixXd &dof_values) {
			if (has_field(name) || dof_values.size() <= 0)
				return;

			Eigen::MatrixXd values = collision_mesh_.map_displacements(utils::unflatten(dof_values, actual_dim));
			if (values.rows() == sample.points.rows())
				fields.push_back({name, values, io::OutputField::Association::Point});
		};

		const auto append_collision_form_force = [&](const std::string &name, const std::shared_ptr<solver::Form> &form) {
			if (!form || !form->enabled() || sample.points.rows() != collision_mesh_.rest_positions().rows())
				return;

			Eigen::VectorXd force;
			form->first_derivative(solution.col(0), force);
			const double acceleration_scaling =
				solve_data_.time_integrator ? solve_data_.time_integrator->acceleration_scaling() : 1;
			force *= -1.0 / acceleration_scaling;
			append_collision_dof_field(name, force);
		};

		if (paraview_options["forces"] && !problem->is_scalar())
		{
			const double s = solve_data_.time_integrator ? solve_data_.time_integrator->acceleration_scaling() : 1;
			for (const auto &[name, form] : solve_data_.named_forms())
			{
				const std::string field_name = name + "_forces";
				if (!options.export_field(field_name))
					continue;

				Eigen::VectorXd force;
				if (form && form->enabled())
				{
					form->first_derivative(solution, force);
					force *= -1.0 / s;
				}
				else
				{
					force.setZero(solution.size());
				}
				append_collision_dof_field(field_name, force);
			}
		}

		if (options.export_field("gradient_of_elastic_potential") && solve_data_.elastic_energy_form())
		{
			Eigen::VectorXd potential_grad;
			solve_data_.elastic_energy_form()->first_derivative(solution, potential_grad);
			append_collision_dof_field("gradient_of_elastic_potential", potential_grad);
		}

		if (options.export_field("gradient_of_contact_potential") && solve_data_.contact_form && solve_data_.contact_form->weight() > 0)
		{
			Eigen::VectorXd potential_grad;
			solve_data_.contact_form->first_derivative(solution, potential_grad);
			potential_grad *= -solve_data_.contact_form->barrier_stiffness() / solve_data_.contact_form->weight();
			append_collision_dof_field("gradient_of_contact_potential", potential_grad);
		}

		if (options.export_field("displacement"))
			append_collision_dof_field("displacement", solution);
		if (options.export_field("solution"))
			append_collision_dof_field("solution", solution);

		if ((paraview_options["contact_forces"] || explicit_fields) && options.export_field("contact_forces"))
			append_collision_form_force("contact_forces", solve_data_.contact_form);
		if ((paraview_options["friction_forces"] || explicit_fields) && options.export_field("friction_forces"))
			append_collision_form_force("friction_forces", solve_data_.friction_form);
		if ((paraview_options["normal_adhesion_forces"] || explicit_fields) && options.export_field("normal_adhesion_forces"))
			append_collision_form_force("normal_adhesion_forces", solve_data_.normal_adhesion_form);
		if ((paraview_options["tangential_adhesion_forces"] || explicit_fields) && options.export_field("tangential_adhesion_forces"))
			append_collision_form_force("tangential_adhesion_forces", solve_data_.tangential_adhesion_form);

		if (explicit_fields
			&& options.export_field("adaptive_dhat")
			&& args["contact"]["use_gcp_formulation"]
			&& args["contact"]["use_adaptive_dhat"])
		{
			const auto gcp = std::dynamic_pointer_cast<solver::GCPContactForm>(solve_data_.contact_form);
			if (gcp)
			{
				const auto &set = gcp->collision_set();
				if (actual_dim == 2)
				{
					Eigen::VectorXd dhats(collision_mesh_.num_edges());
					for (int e = 0; e < dhats.size(); ++e)
						dhats(e) = set.get_edge_dhat(e);
					fields.push_back({"dhat", dhats, io::OutputField::Association::Cell});
				}
				else
				{
					Eigen::VectorXd dhats(collision_mesh_.num_faces());
					for (int f = 0; f < dhats.size(); ++f)
						dhats(f) = set.get_face_dhat(f);
					fields.push_back({"dhat_face", dhats, io::OutputField::Association::Cell});

					Eigen::VectorXd vertex_dhats(collision_mesh_.num_vertices());
					for (int v = 0; v < vertex_dhats.size(); ++v)
						vertex_dhats(v) = set.get_vert_dhat(v);
					fields.push_back({"dhat_vert", vertex_dhats, io::OutputField::Association::Point});
				}
			}
		}

		return fields;
	}

	void NonlinearElasticVarForm::build_basis(mesh::Mesh &mesh, const bool iso_parametric, const json &args)
	{
		ElasticVarForm::build_basis(mesh, iso_parametric, args);

		problem->setup_bc(
			mesh, assembler::BoundaryKind::NormalAlignedNeumann, /*fe_space_id=*/-1,
			boundary_.total_local_boundary, boundary_.local_pressure_boundary);
		problem->setup_bc(
			mesh, assembler::BoundaryKind::PressureCavity, /*fe_space_id=*/-1,
			boundary_.total_local_boundary, boundary_.local_pressure_cavity);

		// Legacy nonlinear/contact code assumes the displacement space includes obstacle vertices.
		// The shared build path only counts FE bases, so extend it here
		// before constructing collision/contact state.
		const int n_fe_bases = space_.n_bases;
		space_.n_bases += obstacle.n_vertices();

		if (is_contact_enabled())
		{
			logger().info("Building collision mesh...");
			build_collision_mesh(mesh, args);
			preprocess_contact_parameters();

			if (args["contact"]["periodic"])
				build_periodic_collision_mesh();
		}

		logger().info("Done!");

		for (int i = n_fe_bases; i < space_.n_bases; ++i)
		{
			for (int d = 0; d < mesh.dimension(); ++d)
				boundary_.boundary_nodes.push_back(i * mesh.dimension() + d);
		}

		boundary_.normalize_boundary_nodes();
	}

	void NonlinearElasticVarForm::preprocess_contact_parameters()
	{
		if (!is_contact_enabled())
			return;

		double min_boundary_edge_length = std::numeric_limits<double>::max();
		for (const auto &edge : collision_mesh_.edges().rowwise())
		{
			const VectorNd v0 = collision_mesh_.rest_positions().row(edge(0));
			const VectorNd v1 = collision_mesh_.rest_positions().row(edge(1));
			min_boundary_edge_length = std::min(min_boundary_edge_length, (v1 - v0).norm());
		}

		double dhat = Units::convert(args["contact"]["dhat"], units.length());
		args["contact"]["epsv"] = Units::convert(args["contact"]["epsv"], units.velocity());

		if (!contact_dhat_was_explicit_
			&& std::isfinite(min_boundary_edge_length)
			&& dhat > min_boundary_edge_length)
		{
			dhat = args["contact"]["dhat_percentage"].get<double>() * min_boundary_edge_length;
			logger().info("dhat set to {}", dhat);
		}
		else if (std::isfinite(min_boundary_edge_length) && dhat > min_boundary_edge_length)
		{
			logger().warn("dhat larger than min boundary edge, {} > {}", dhat, min_boundary_edge_length);
		}

		args["contact"]["dhat"] = dhat;
	}

	void NonlinearElasticVarForm::build_rhs_assembler()
	{
		json rhs_solver_params = args["solver"]["linear"];
		if (!rhs_solver_params.contains("Pardiso"))
			rhs_solver_params["Pardiso"] = {};
		rhs_solver_params["Pardiso"]["mtype"] = -2;

		const int size = problem->is_scalar() ? 1 : mesh_->dimension();

		solve_data_.rhs_assembler = std::make_shared<assembler::RhsAssembler>(
			*primary_assembler_, *mesh_, space_.mesh_nodes.get(), &obstacle,
			boundary_.dirichlet_nodes, boundary_.neumann_nodes,
			boundary_.dirichlet_nodes_position, boundary_.neumann_nodes_position,
			space_.n_bases, size, space_.basis_list(), space_.geometry_basis_list(), mass_ass_vals_cache_, *problem, resources_,
			args["space"]["advanced"]["bc_method"],
			rhs_solver_params,
			/*fe_space_id=*/-1);
		rhs_assembler_ = solve_data_.rhs_assembler;
	}

	void NonlinearElasticVarForm::build_collision_mesh(
		const mesh::Mesh &mesh,
		const json &args)
	{
		build_collision_mesh(
			mesh, space_.n_bases, space_.basis_list(), space_.geometry_basis_list(), boundary_.total_local_boundary, obstacle,
			args, resources_,
			space_.space_in_node_to_node, collision_mesh_);
	}

	void NonlinearElasticVarForm::build_collision_mesh(
		const mesh::Mesh &mesh,
		const int n_bases,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &geom_bases,
		const std::vector<mesh::LocalBoundary> &total_local_boundary,
		const mesh::Obstacle &obstacle,
		const json &args,
		const io::ResourceIO &resources,
		const Eigen::VectorXi &in_node_to_node,
		ipc::CollisionMesh &collision_mesh_)
	{
		Eigen::MatrixXd collision_vertices;
		Eigen::VectorXi collision_codim_vids;
		Eigen::MatrixXi collision_edges, collision_triangles;
		std::vector<Eigen::Triplet<double>> displacement_map_entries;
		std::vector<std::set<int>> collision_body_ids; // per vertex; empty = no body-pair filtering

		const auto extract_default_collision_mesh = [&]() {
			if (!mesh.is_volume() && args.at("/space/basis_type"_json_pointer) == "Bernstein")
			{
				io::OutGeometryData::extract_boundary_mesh_2d_sampled(
					mesh, n_bases - obstacle.n_vertices(), bases, geom_bases, total_local_boundary,
					collision_vertices, collision_edges, collision_triangles, displacement_map_entries);
			}
			else if (args.at("/space/basis_type"_json_pointer) == "Bernstein")
			{
				io::OutGeometryData::extract_boundary_mesh_sampled(
					mesh, n_bases - obstacle.n_vertices(), bases, total_local_boundary,
					collision_vertices, collision_edges, collision_triangles, displacement_map_entries,
					0, &geom_bases);
			}
			else if (args.at("/space/basis_type"_json_pointer) == "Spline")
			{
				io::OutGeometryData::extract_boundary_mesh_sampled(
					mesh, n_bases - obstacle.n_vertices(), bases, total_local_boundary,
					collision_vertices, collision_edges, collision_triangles, displacement_map_entries);
			}
			else
			{
				io::OutGeometryData::extract_boundary_mesh(
					mesh, n_bases - obstacle.n_vertices(), bases, total_local_boundary,
					collision_vertices, collision_edges, collision_triangles, displacement_map_entries);
			}
		};

		if (args.contains("/contact/collision_mesh"_json_pointer)
			&& args.at("/contact/collision_mesh/enabled"_json_pointer).get<bool>())
		{
			const json collision_mesh_args = args.at("/contact/collision_mesh"_json_pointer);
			if (collision_mesh_args.contains("linear_map"))
			{
				assert(displacement_map_entries.empty());
				assert(collision_mesh_args.contains("mesh"));
				// TODO: handle transformation per geometry
				const json transformation = utils::json_as_array(args["geometry"])[0]["transformation"];
				mesh::load_collision_proxy(
					resources,
					collision_mesh_args["mesh"].get<std::string>(),
					collision_mesh_args["linear_map"].get<std::string>(),
					in_node_to_node, transformation, collision_vertices, collision_codim_vids,
					collision_edges, collision_triangles, displacement_map_entries);

				const std::string body_ids_path = collision_mesh_args["collision_body_ids"];
				if (!body_ids_path.empty())
				{
					const Eigen::MatrixXi &primitives =
						collision_triangles.rows() > 0 ? collision_triangles : collision_edges;
					collision_body_ids = mesh::load_collision_proxy_collision_body_ids(
						resources, body_ids_path, primitives, collision_vertices.rows());

					// Only faces have IDs: a free edge or point next to them would never collide with a body.
					for (const Eigen::VectorXi &vertices : {Eigen::VectorXi(collision_edges.reshaped()), collision_codim_vids})
						for (const int v : vertices)
							if (collision_body_ids[v].empty())
								log_and_throw_error(
									"Vertex {} of the collision mesh is in no {}, so contact/collision_mesh/collision_body_ids gives it no body ID",
									v, primitives.cols() == 2 ? "edge" : "face");
				}
			}
			else if (collision_mesh_args.contains("tessellation_type")
					 && collision_mesh_args["tessellation_type"] == "max_order")
			{
				if (!mesh.is_volume() && args.at("/space/basis_type"_json_pointer) != "Spline")
				{
					int order = utils::json_value<int>(collision_mesh_args, "sampling_order", 0);
					if (order == 0)
						for (const auto &lb : total_local_boundary)
							if (!bases[lb.element_id()].bases.empty())
								order = std::max(order, bases[lb.element_id()].bases.front().order());
					polyfem::io::OutGeometryData::extract_boundary_mesh_2d_sampled(
						mesh, n_bases - obstacle.n_vertices(), bases, geom_bases, total_local_boundary,
						collision_vertices, collision_edges, collision_triangles, displacement_map_entries, order);
				}
				else
				{
					io::OutGeometryData::extract_boundary_mesh_sampled(
						mesh, n_bases - obstacle.n_vertices(), bases, total_local_boundary,
						collision_vertices, collision_edges, collision_triangles, displacement_map_entries,
						utils::json_value<int>(collision_mesh_args, "sampling_order", 0),
						args.at("/space/basis_type"_json_pointer) == "Bernstein" ? &geom_bases : nullptr);
				}
			}
			else if (collision_mesh_args.contains("max_edge_length"))
			{
				logger().debug(
					"Building collision proxy with max edge length={} ...",
					collision_mesh_args["max_edge_length"].get<double>());
				igl::Timer timer;
				timer.start();
				build_collision_proxy(
					bases, geom_bases, total_local_boundary, n_bases, mesh.dimension(),
					collision_mesh_args["max_edge_length"], collision_vertices,
					collision_triangles, displacement_map_entries,
					collision_mesh_args["tessellation_type"]);
				if (collision_triangles.size())
					igl::edges(collision_triangles, collision_edges);
				timer.stop();
				logger().debug(fmt::format(
					std::locale("en_US.UTF-8"),
					"Done (took {:g}s, {:L} vertices, {:L} triangles)",
					timer.getElapsedTime(),
					collision_vertices.rows(), collision_triangles.rows()));
			}
			else
			{
				extract_default_collision_mesh();
			}
		}
		else
		{
			extract_default_collision_mesh();
		}

		std::vector<bool> is_orientable_vertex(collision_vertices.rows(), true);
		std::vector<bool> is_fixed_vertex(collision_vertices.rows(), false);

		// n_bases already contains the obstacle vertices
		const int num_fe_nodes = n_bases - obstacle.n_vertices();
		const int num_fe_collision_vertices = collision_vertices.rows();
		assert(collision_edges.size() == 0 || collision_edges.maxCoeff() < num_fe_collision_vertices);
		assert(collision_triangles.size() == 0 || collision_triangles.maxCoeff() < num_fe_collision_vertices);

		// Append the obstacles to the collision mesh
		if (obstacle.n_vertices() > 0)
		{
			utils::append_rows(collision_vertices, obstacle.v());
			utils::append_rows(collision_codim_vids, obstacle.codim_v().array() + num_fe_collision_vertices);
			utils::append_rows(collision_edges, obstacle.e().array() + num_fe_collision_vertices);
			utils::append_rows(collision_triangles, obstacle.f().array() + num_fe_collision_vertices);

			for (int i = 0; i < obstacle.n_vertices(); i++)
			{
				is_orientable_vertex.push_back(false);
				is_fixed_vertex.push_back(true);
			}

			if (!displacement_map_entries.empty())
			{
				displacement_map_entries.reserve(displacement_map_entries.size() + obstacle.n_vertices());
				for (int i = 0; i < obstacle.n_vertices(); i++)
				{
					displacement_map_entries.emplace_back(num_fe_collision_vertices + i, num_fe_nodes + i, 1.0);
				}
			}
		}

		std::vector<bool> is_on_surface = ipc::CollisionMesh::construct_is_on_surface(
			collision_vertices.rows(), collision_edges);
		for (const int vid : collision_codim_vids)
		{
			is_on_surface[vid] = true;
		}

		Eigen::SparseMatrix<double> displacement_map;
		if (!displacement_map_entries.empty())
		{
			displacement_map.resize(collision_vertices.rows(), n_bases);
			displacement_map.setFromTriplets(displacement_map_entries.begin(), displacement_map_entries.end());
		}

		collision_mesh_ = ipc::CollisionMesh(
			is_on_surface, is_orientable_vertex, is_fixed_vertex, collision_vertices, collision_edges, collision_triangles,
			displacement_map);

		collision_mesh_.can_collide = [&collision_mesh_, num_fe_collision_vertices](size_t vi, size_t vj) {
			// obstacles do not collide with other obstacles
			return collision_mesh_.to_full_vertex_id(vi) < num_fe_collision_vertices
				   || collision_mesh_.to_full_vertex_id(vj) < num_fe_collision_vertices;
		};

		// With body IDs, two bodies collide only if collision_pairs lists them.
		const auto body_pairs = expand_collision_pairs(args.at("/contact/collision_pairs"_json_pointer), collision_body_ids);
		if (!collision_body_ids.empty())
		{
			struct BodyFilter
			{
				std::vector<std::set<int>> vertex_ids;
				std::set<std::pair<int, int>> pairs;
			};
			// Shared because ipc-toolkit copies can_collide at every collision search.
			const auto body_filter = std::make_shared<const BodyFilter>(BodyFilter{std::move(collision_body_ids), body_pairs});

			collision_mesh_.can_collide = [&collision_mesh_, num_fe_collision_vertices, body_filter](size_t vi, size_t vj) {
				const size_t full_vi = collision_mesh_.to_full_vertex_id(vi);
				const size_t full_vj = collision_mesh_.to_full_vertex_id(vj);

				// As above: obstacles do not collide with each other, and always collide with the bodies.
				if (full_vi >= num_fe_collision_vertices || full_vj >= num_fe_collision_vertices)
					return full_vi < num_fe_collision_vertices || full_vj < num_fe_collision_vertices;

				for (const int bi : body_filter->vertex_ids[full_vi])
					for (const int bj : body_filter->vertex_ids[full_vj])
						if (body_filter->pairs.count({std::min(bi, bj), std::max(bi, bj)}))
							return true;
				return false;
			};
		}

		collision_mesh_.init_area_jacobians();
	}

	void NonlinearElasticVarForm::build_periodic_collision_mesh()
	{
		const int dim = mesh_->dimension();
		const int n_tiles = 2;
		const int tile_count = 1 << dim;

		if (obstacle.n_vertices() != 0)
		{
			log_and_throw_error("Periodic contact does not support obstacles.");
		}

		const int n_bases = space_.n_bases;
		const json &conditions = args["boundary_conditions"]["periodic"];
		Eigen::VectorXi periodic_dof_mask = Eigen::VectorXi::Zero(n_bases);
		Eigen::VectorXi periodic_face_mask = Eigen::VectorXi::Zero(n_bases);
		Eigen::MatrixXd periodic_tile_offsets(dim, conditions.size());
		for (int i = 0; i < int(conditions.size()); ++i)
		{
			const json &condition = conditions[i];
			const std::array<int, 2> boundary_ids = {{condition["boundary_ids"][0].get<int>(),
													  condition["boundary_ids"][1].get<int>()}};
			const auto mapping = solver::PeriodicBoundaryLagrangianForm::build_mapping(
				n_bases * dim, dim, *mesh_, space_.basis_list(), boundary_.total_local_boundary,
				boundary_ids, condition.value("tolerance", 1e-5));
			periodic_tile_offsets.col(i) = mapping.translation.transpose();
			for (const int dof : mapping.boundary_dofs)
			{
				periodic_dof_mask(dof) = 1;
			}
			for (const auto &boundary : boundary_.total_local_boundary)
			{
				const auto &bases = space_.basis_list()[boundary.element_id()];
				for (int primitive = 0; primitive < boundary.size(); ++primitive)
				{
					const int primitive_id = boundary.global_primitive_id(primitive);
					for (int side = 0; side < 2; ++side)
					{
						if (mesh_->get_boundary_id(primitive_id) != boundary_ids[side])
						{
							continue;
						}
						for (const int node : bases.local_nodes_for_primitive(primitive_id, *mesh_))
						{
							for (const auto &global : bases.bases[node].global())
							{
								periodic_face_mask(global.index) |= 1 << (2 * i + side);
							}
						}
					}
				}
			}
		}

		Eigen::MatrixXd V(n_bases, dim);
		for (const auto &bs : space_.basis_list())
			for (const auto &b : bs.bases)
				for (const auto &g : b.global())
					V.row(g.index) = g.node;

		Eigen::MatrixXi primitives = dim == 2 ? collision_mesh_.edges() : collision_mesh_.faces();
		for (int entry = 0; entry < primitives.size(); ++entry)
		{
			primitives(entry) = collision_mesh_.to_full_vertex_id(primitives(entry));
			if (primitives(entry) < 0 || primitives(entry) >= n_bases)
			{
				log_and_throw_error("Periodic contact requires collision vertices to map to FE basis nodes.");
			}
		}

		Eigen::MatrixXd bbox(V.cols(), 2);
		bbox.col(0) = V.colwise().minCoeff();
		bbox.col(1) = V.colwise().maxCoeff();

		// Exclude artificial cell cuts, not physical faces whose vertices lie on different periodic boundaries.
		{
			std::vector<int> ind;
			for (int primitive = 0; primitive < primitives.rows(); ++primitive)
			{
				int common_faces = periodic_face_mask(primitives(primitive, 0));
				for (int corner = 1; corner < primitives.cols(); ++corner)
				{
					common_faces &= periodic_face_mask(primitives(primitive, corner));
				}
				if (common_faces == 0)
				{
					ind.push_back(primitive);
				}
			}

			primitives = primitives(ind, Eigen::all).eval();
		}

		Eigen::MatrixXd Vtmp(V.rows() * tile_count, dim);
		Eigen::MatrixXi tiled_primitives(primitives.rows() * tile_count, primitives.cols());

		if (periodic_tile_offsets.rows() != dim || periodic_tile_offsets.cols() != dim
			|| Eigen::FullPivLU<Eigen::MatrixXd>(periodic_tile_offsets).rank() != dim)
			log_and_throw_error("Periodic contact requires {} linearly independent periodic boundary pairs", dim);
		const Eigen::MatrixXd &tile_offset = periodic_tile_offsets;

		for (int tile = 0; tile < tile_count; ++tile)
		{
			Eigen::VectorXd block_id(dim);
			for (int axis = 0; axis < dim; ++axis)
			{
				block_id(axis) = (tile >> (dim - axis - 1)) % n_tiles;
			}
			Vtmp.middleRows(tile * V.rows(), V.rows()) = V.rowwise() + (tile_offset * block_id).transpose();
			tiled_primitives.middleRows(tile * primitives.rows(), primitives.rows()) = primitives.array() + tile * V.rows();
		}

		// clean duplicated vertices
		Eigen::VectorXi indices;
		{
			std::vector<int> tmp;
			for (int i = 0; i < V.rows(); i++)
			{
				if (periodic_dof_mask(i))
					tmp.push_back(i);
			}

			indices.resize(tmp.size() * tile_count);
			for (int i = 0; i < tile_count; i++)
			{
				indices.segment(i * tmp.size(), tmp.size()) = Eigen::Map<Eigen::VectorXi, Eigen::Unaligned>(tmp.data(), tmp.size());
				indices.segment(i * tmp.size(), tmp.size()).array() += i * V.rows();
			}
		}

		Eigen::VectorXi potentially_duplicate_mask(Vtmp.rows());
		potentially_duplicate_mask.setZero();
		potentially_duplicate_mask(indices).array() = 1;

		Eigen::MatrixXd candidates = Vtmp(indices, Eigen::all);

		Eigen::VectorXi SVI;
		std::vector<int> SVJ;
		SVI.setConstant(Vtmp.rows(), -1);
		int id = 0;
		double relative_tolerance = 1e-5;
		for (const json &condition : conditions)
			relative_tolerance = std::max(relative_tolerance, condition.value("tolerance", 1e-5));
		const double eps = (bbox.col(1) - bbox.col(0)).maxCoeff() * relative_tolerance;
		for (int i = 0; i < Vtmp.rows(); i++)
		{
			if (SVI[i] < 0)
			{
				SVI[i] = id;
				SVJ.push_back(i);
				if (potentially_duplicate_mask(i))
				{
					Eigen::VectorXd diffs = (candidates.rowwise() - Vtmp.row(i)).rowwise().norm();
					for (int j = 0; j < diffs.size(); j++)
						if (diffs(j) < eps)
							SVI[indices[j]] = id;
				}
				id++;
			}
		}

		const Eigen::MatrixXd Vnew = Vtmp(SVJ, Eigen::all);
		for (int entry = 0; entry < tiled_primitives.size(); ++entry)
		{
			tiled_primitives(entry) = SVI(tiled_primitives(entry));
		}
		Eigen::MatrixXi Enew;
		Eigen::MatrixXi boundary_triangles(0, 3);
		if (dim == 3)
		{
			boundary_triangles = std::move(tiled_primitives);
			igl::edges(boundary_triangles, Enew);
		}
		else
		{
			Enew = std::move(tiled_primitives);
		}

		std::vector<bool> is_on_surface = ipc::CollisionMesh::construct_is_on_surface(Vnew.rows(), Enew);

		Eigen::SparseMatrix<double> displacement_map;
		periodic_collision_mesh_ = ipc::CollisionMesh(is_on_surface,
													  std::vector<bool>(Vnew.rows(), false),
													  Vnew,
													  Enew,
													  boundary_triangles,
													  displacement_map);

		periodic_collision_mesh_.init_area_jacobians();

		periodic_collision_mesh_to_basis_.setConstant(Vnew.rows(), -1);
		for (int i = 0; i < V.rows(); i++)
			for (int j = 0; j < tile_count; j++)
				periodic_collision_mesh_to_basis_(SVI[j * V.rows() + i]) = i;

		if (periodic_collision_mesh_to_basis_.maxCoeff() + 1 != V.rows())
			log_and_throw_error("Failed to tile mesh!");
	}

	std::shared_ptr<assembler::PressureAssembler> NonlinearElasticVarForm::build_pressure_assembler() const
	{
		const int size = problem->is_scalar() ? 1 : mesh_->dimension();

		return std::make_shared<assembler::PressureAssembler>(
			*primary_assembler_, *mesh_, obstacle,
			boundary_.local_pressure_boundary,
			boundary_.local_pressure_cavity,
			boundary_.boundary_nodes,
			elastic_primitive_to_node(), elastic_node_to_primitive(),
			space_.n_bases, size, space_.basis_list(), space_.geometry_basis_list(), *problem);
	}

	void NonlinearElasticStaticVarForm::serialize_checkpoint(io::CheckpointWriter &writer, const Eigen::MatrixXd &solution, const io::CheckpointMetadata &metadata) const
	{
		ElasticVarForm::serialize_checkpoint(writer, solution, metadata);
		if (solve_data_.bernstein_form)
			io::BernsteinCheckpoint::save(writer, *solve_data_.bernstein_form);
		else if (primary_assembler_->name() == "AMIPS" && is_conservative(args["solver"]["advanced"]["check_inversion"].get<ElementInversionCheck>())
				 && args["solver"]["advanced"]["degenerate_edges"] == "")
			io::AdaptiveRuleCheckpoint::save(writer, space_.basis_list());
	}

	void NonlinearElasticStaticVarForm::solve_problem(
		Eigen::MatrixXd &sol,
		const InitialConditionOverride *initial_condition_override,
		const ForwardStepCallback &post_step)
	{
		assert((!initial_condition_override || (initial_condition_override->velocity.size() == 0 && initial_condition_override->acceleration.size() == 0))
			   && "Static elasticity does not accept initial velocity or acceleration overrides");

		stats.spectrum.setZero();

		igl::Timer timer;
		timer.start();
		logger().info("Solving {}", primary_assembler_->name());

		{
			POLYFEM_SCOPED_TIMER("Setup RHS");

			if (initial_condition_override && initial_condition_override->solution.size() != 0)
				initial_solution(sol, initial_condition_override);
			else if (sol.size() <= 0)
				initial_solution(sol, initial_condition_override);

			if (initial_condition_override && initial_condition_override->solution.size() != 0)
				assert(sol.cols() == 1 && "Static initial solution override must have exactly one column");
			else if (sol.cols() != 1)
				log_and_throw_error("Static elasticity requires exactly one initial solution column.");
		}
		if (!sol.allFinite())
			log_and_throw_error("Non-finite initial displacement.");
		if (has_macro_strain() && (args["solver"]["solve_phase"] != "full" || args["output"]["checkpoint"]["path"] != ""))
			log_and_throw_error("Separate phases and static checkpoints do not support homogenization.");
		if (has_macro_strain())
		{
			Eigen::VectorXd extended_solution = init_homogenization_solve(sol, 0.0, initial_condition_override);
			solve_homogenization_step(0, 0.0, extended_solution, sol, post_step);
		}
		else
		{
			init_solve(sol, 1.0, initial_condition_override);
			solve_tensor_nonlinear(0, sol, true);
			if (args["output"]["checkpoint"]["path"] != "")
				save_elastic_step_state(0, 0, 0, sol, nullptr);
			if (post_step)
				post_step(0, sol);
		}

		timer.stop();
		timings.solving_time = timer.getElapsedTime();
		logger().info(" took {}s", timings.solving_time);
	}

	void NonlinearElasticTransientVarForm::solve_problem(
		Eigen::MatrixXd &sol,
		const InitialConditionOverride *initial_condition_override,
		const ForwardStepCallback &post_step)
	{
		const bool save_stats = args["output"]["stats"];
		stats.spectrum.setZero();

		igl::Timer timer;
		timer.start();
		logger().info("Solving {}", primary_assembler_->name());

		{
			POLYFEM_SCOPED_TIMER("Setup RHS");

			if (initial_condition_override && initial_condition_override->solution.size() != 0)
				initial_solution(sol, initial_condition_override);
			else if (sol.size() <= 0)
				initial_solution(sol, initial_condition_override);

			if (sol.cols() > 1) // ignore previous solutions
				sol.conservativeResize(Eigen::NoChange, 1);
		}
		if (has_macro_strain())
		{
			Eigen::VectorXd extended_solution = init_homogenization_solve(sol, t0, initial_condition_override);
			for (int step = 0; step <= time_steps; ++step)
			{
				const double time = t0 + step * dt;
				solve_homogenization_step(step, time, extended_solution, sol, post_step);
				save_timestep(time, step, t0, dt, sol);
				solve_data_.update_barrier_stiffness(sol);
				logger().info("{}/{}  t={}", step, time_steps, time);
				notify_time_step(step, time_steps, t0, dt);
				save_elastic_step_state(t0, dt, step, sol, nullptr);
			}
			timer.stop();
			timings.solving_time = timer.getElapsedTime();
			logger().info(" took {}s", timings.solving_time);
			return;
		}
		init_solve(sol, t0 + dt, initial_condition_override);
		if (post_step)
			post_step(0, sol);

		// Write the total energy to a CSV file
		int save_i = 0;

		std::unique_ptr<io::EnergyCSVWriter> energy_csv = nullptr;
		std::unique_ptr<io::RuntimeStatsCSVWriter> stats_csv = nullptr;

		if (save_stats)
		{
			logger().debug("Saving nl stats to {} and {}", resolve_output_path("energy.csv"), resolve_output_path("stats.csv"));
			energy_csv = std::make_unique<io::EnergyCSVWriter>(resolve_output_path("energy.csv"), solve_data_);
			const io::OutputSpace space = output_space();
			stats_csv = std::make_unique<io::RuntimeStatsCSVWriter>(
				resolve_output_path("stats.csv"),
				space_.n_bases,
				space.mesh ? space.mesh->n_elements() : 0,
				t0, dt);
		}

		// Save the initial solution
		if (energy_csv)
			energy_csv->write(save_i, sol);
		save_timestep(t0, 0, t0, dt, sol);

		save_i++;

		for (int t = 1; t <= time_steps; ++t)
		{
			double forward_solve_time = 0, remeshing_time = 0, global_relaxation_time = 0;

			{
				POLYFEM_SCOPED_TIMER(forward_solve_time);
				solve_tensor_nonlinear(t, sol, true);
			}
			if (post_step)
				post_step(t, sol);

			// Always save the solution for consistency
			if (energy_csv)
				energy_csv->write(save_i, sol);
			save_timestep(t0 + dt * t, t, t0, dt, sol);
			save_i++;

			{
				POLYFEM_SCOPED_TIMER("Update quantities");

				if (solve_data_.time_integrator)
					solve_data_.time_integrator->update_quantities(sol);

				solve_data_.nl_problem->update_quantities(t0 + (t + 1) * dt, sol);

				solve_data_.update_dt();
				solve_data_.update_barrier_stiffness(sol);
			}

			logger().info("{}/{}  t={}", t, time_steps, t0 + dt * t);
			notify_time_step(t, time_steps, t0, dt);

			save_elastic_step_state(t0, dt, t, sol, solve_data_.time_integrator.get());
			if (stats_csv)
				stats_csv->write(t, forward_solve_time, remeshing_time, global_relaxation_time);
		}

		timer.stop();
		timings.solving_time = timer.getElapsedTime();
		logger().info(" took {}s", timings.solving_time);
	}

	void NonlinearElasticVarForm::init_forms(const json &args, const int dim, Eigen::MatrixXd &sol, const double t)
	{
		damping_assembler_ = std::make_shared<assembler::ViscousDamping>();
		set_materials(*damping_assembler_, mesh_->dimension());

		elasticity_pressure_assembler = build_pressure_assembler();

		// for backward solve
		damping_prev_assembler_ = std::make_shared<assembler::ViscousDampingPrev>();
		set_materials(*damping_prev_assembler_, mesh_->dimension());

		const ElementInversionCheck check_inversion = args["solver"]["advanced"]["check_inversion"];
		if (args["solver"]["advanced"]["bernstein_validity"].is_object() && args["solver"]["advanced"]["bernstein_validity"].value("enabled", false))
			log_and_throw_error("solver/advanced/bernstein_validity/enabled is gone: choose the Jensen bound with the material type \"JensenAMIPS\" (AMIPS with power 1 on the rest pose)");
		// Mixed with other types, the materials become MultiModels, which would evaluate
		// JensenAMIPS (JensenIsometric) pointwise: the bound covers every element or none.
		for (const std::string bernstein : {"JensenAMIPS", "JensenIsometric"})
			if (primary_assembler_->name() != bernstein)
				for (const json &m : utils::json_as_array(args["materials"]))
					if (m.is_object() && m.value("type", std::string()) == bernstein)
						log_and_throw_error("{} cannot be mixed with other material types (its bound replaces the elastic energy on every element)", bernstein);

		forms = solve_data_.init_forms(
			// General
			units,
			resources_,
			dim, t, space_.space_in_node_to_node,
			// Elastic form
			space_.n_bases, *space_.bases, space_.geometry_basis_list(), *primary_assembler_, ass_vals_cache_, mass_ass_vals_cache_, args["solver"]["advanced"]["jacobian_threshold"], check_inversion,
			args["solver"]["advanced"]["conservative_max_iter"], args["solver"]["advanced"]["bernstein_validity"],
			// Body form
			0, boundary_.boundary_nodes, boundary_.local_boundary,
			boundary_.local_neumann_boundary,
			elastic_boundary_samples(), rhs_, sol, mass_assembler_->density(),
			// Pressure form
			boundary_.local_pressure_boundary, boundary_.local_pressure_cavity, elasticity_pressure_assembler,
			// Inertia form
			args.value("/time/quasistatic"_json_pointer, true), mass_,
			damping_assembler_->is_valid() ? damping_assembler_ : nullptr,
			// Lagged regularization form
			args["solver"]["advanced"]["lagged_regularization_weight"],
			args["solver"]["advanced"]["lagged_regularization_iterations"],
			// Augmented lagrangian form
			obstacle.ndof(), args["constraints"]["hard"], args["constraints"]["soft"], args["constraints"]["zero_mean"],
			// Contact form
			args["contact"]["enabled"],
			args["contact"]["periodic"] ? periodic_collision_mesh_ : collision_mesh_, args["contact"]["dhat"],
			avg_mass_, args["contact"]["use_convergent_formulation"] ? bool(args["contact"]["use_area_weighting"]) : false,
			args["contact"]["use_convergent_formulation"] ? bool(args["contact"]["use_improved_max_operator"]) : false,
			args["contact"]["use_convergent_formulation"] ? bool(args["contact"]["use_physical_barrier"]) : false,
			args["contact"]["collision_set_type"].get<std::string>(),
			args["contact"]["skip_obstacles"].get<bool>(),
			args["contact"]["barrier"].get<std::string>(),
			args["solver"]["contact"]["barrier_stiffness"],
			args["solver"]["contact"]["initial_barrier_stiffness"],
			args["solver"]["contact"]["dhat_epsilon_scale"],
			args["solver"]["contact"]["CCD"]["broad_phase"],
			args["solver"]["contact"]["CCD"]["tolerance"],
			args["solver"]["contact"]["CCD"]["max_iterations"],
			false,
			// Smooth Contact Form
			args["contact"]["use_gcp_formulation"],
			args["contact"]["alpha_t"],
			args["contact"]["alpha_n"],
			args["contact"]["use_adaptive_dhat"],
			args["contact"]["min_distance_ratio"],
			// ESP contact form
			args["contact"]["use_esp_formulation"],
			args["contact"]["esp_params"],
			// Normal Adhesion Form
			args["contact"]["adhesion"]["adhesion_enabled"],
			args["contact"]["adhesion"]["dhat_p"],
			args["contact"]["adhesion"]["dhat_a"],
			args["contact"]["adhesion"]["adhesion_strength"],
			// Tangential Adhesion Form
			args["contact"]["adhesion"]["tangential_adhesion_coefficient"],
			args["contact"]["adhesion"]["epsa"],
			args["solver"]["contact"]["tangential_adhesion_iterations"],
			// Homogenization
			macro_strain_constraint_,
			// Periodic contact
			args["contact"]["periodic"], periodic_collision_mesh_to_basis_,
			// Friction form
			args["contact"]["friction_coefficient"],
			args["contact"]["epsv"],
			args["solver"]["contact"]["friction_iterations"],
			// Rayleigh damping form
			args["solver"]["rayleigh_damping"],

			// BC AL lumping
			args["solver"]["augmented_lagrangian"]["lumping"],

			// Boundary-ID periodic constraints
			mesh_.get(), &boundary_.total_local_boundary,
			args["boundary_conditions"]["periodic"], /*fe_space_id=*/-1);

		const std::string degenerate_file = args["solver"]["advanced"].value("degenerate_edges", std::string());
		// The Bernstein bounds (JensenAMIPS, JensenIsometric) need the degenerate corners whatever check_inversion is.
		const bool jensen = solve_data_.bernstein_form != nullptr;
		if (!degenerate_file.empty() && (is_conservative(check_inversion) || jensen))
		{
			if (args["space"].value("basis_type", std::string("Lagrange")) != "Bernstein")
				log_and_throw_error("Degenerate edge metadata requires space.basis_type = Bernstein");
			const std::string path = resources_.materialize(degenerate_file).string();
			if (!jensen)
				solve_data_.elastic_form->load_degenerate_edges(path, space_.space_in_node_to_node);
			else if (auto corners = utils::read_degenerate_edges(path, space_.space_in_node_to_node, *space_.bases); !corners.empty())
			{
				// No elastic form: the Jensen bound and the inversion check share the corners.
				const auto &geom_bases = space_.geometry_basis_list();
				solve_data_.degenerate_mesh = std::make_shared<const utils::DegenerateMesh>(
					utils::make_degenerate_mesh(mesh_->dimension(), *space_.bases, geom_bases, std::move(corners)));
				const auto &m = *solve_data_.degenerate_mesh;
				solve_data_.bernstein_form->set_degenerate(&m);
				if (solve_data_.inversion_check_form)
					solve_data_.inversion_check_form->set_degenerate(solve_data_.degenerate_mesh);

				// det J from the same control points the checks see, as the elastic
				// form does when it loads them (output evaluates AMIPS pointwise).
				std::vector<utils::ElementControlPoints> control_points(space_.bases->size());
				for (int e = 0; e < (int)control_points.size(); ++e)
					control_points[e] = utils::degenerate_control_points(m, e);
				ass_vals_cache_.set_control_points(std::move(control_points));

				int marked = 0;
				for (const auto &c : m.corners)
					marked += c.vertex >= 0;
				logger().info("Degenerate corners: {} of {} elements", marked, space_.bases->size());
			}
		}

		if (jensen && checkpoint_reader_ && name() == "NonlinearElasticStatic")
			io::BernsteinCheckpoint::restore(checkpoint_reader_->get(), *solve_data_.bernstein_form);
		else if (!jensen && checkpoint_reader_ && name() == "NonlinearElasticStatic"
				 && checkpoint_reader_->get().exists(io::AdaptiveRuleCheckpoint::path))
			io::AdaptiveRuleCheckpoint::restore(checkpoint_reader_->get(), mesh_->dimension(),
											   *space_.bases, space_.geometry_basis_list(), ass_vals_cache_);

		for (const auto &form : forms)
			form->set_output_dir(output_path);

		if (solve_data_.contact_form != nullptr)
			solve_data_.contact_form->save_ccd_debug_meshes = args["output"]["advanced"]["save_ccd_debug_meshes"];
	}

	/// Return the initial extended solution [periodic displacement fluctuation | flatten(G)].
	Eigen::VectorXd NonlinearElasticVarForm::init_homogenization_solve(
		Eigen::MatrixXd &solution,
		const double time,
		const InitialConditionOverride *initial_condition_override)
	{
		assert(has_macro_strain());
		forms.clear();
		solve_data_ = solver::SolveData();
		// Retain the RHS assembler so rebuilding forms also retains the Dirichlet constraints that remove translation modes.
		solve_data_.rhs_assembler = rhs_assembler_;
		displacement_gradient_.resize(0, 0);
		macro_strain_constraint_ = assembler::MacroStrainValue();
		macro_strain_constraint_.init(
			mesh_->dimension(), args["constraints"]["macro_displacement_gradient"], resources_);
		init_solve_data(solution, time, "", initial_condition_override);

		for (const auto &[name, form] : solve_data_.named_forms())
		{
			if (name == "augmented_lagrangian")
			{
				form->set_weight(0);
				form->disable();
			}
		}

		// See chap 3.4 of https://dl.acm.org/doi/10.1145/3687765.
		// Since rotation does not affect elastic behavior, enforce symmetry of macro strain tensor G.
		bool solve_symmetric_macro_strain = false;
		const Eigen::VectorXi &fixed_entries = macro_strain_constraint_.get_fixed_entry();
		const int dim = mesh_->dimension();
		for (int i = 0; i < dim && !solve_symmetric_macro_strain; ++i)
		{
			for (int j = 0; j < i; ++j)
			{
				const bool ij_fixed = std::find(
										  fixed_entries.data(), fixed_entries.data() + fixed_entries.size(), i + j * dim)
									  != fixed_entries.data() + fixed_entries.size();
				const bool ji_fixed = std::find(
										  fixed_entries.data(), fixed_entries.data() + fixed_entries.size(), j + i * dim)
									  != fixed_entries.data() + fixed_entries.size();
				if (!ij_fixed && !ji_fixed)
					solve_symmetric_macro_strain = true;
			}
		}

		double characteristic_length = args["solver"]["advanced"]["characteristic_length"];
		if (characteristic_length <= 0)
		{
			RowVectorNd min, max;
			mesh_->bounding_box(min, max);
			characteristic_length = (max - min).norm();
		}
		double characteristic_force_density = args["solver"]["advanced"]["characteristic_force_density"];
		if (characteristic_force_density <= 0)
			characteristic_force_density = 10000;

		const int ndof = space_.n_bases * dim;
		auto homo_problem = std::make_shared<solver::NLHomoProblem>(
			ndof, macro_strain_constraint_, space_.n_bases, space_.mesh_nodes,
			time, forms, solve_data_.al_form, solve_symmetric_macro_strain,
			polysolve::linear::Solver::create(args["solver"]["linear"], logger()),
			characteristic_length, characteristic_force_density, pure_mass_, dim);
		if (solve_data_.periodic_contact_form)
			homo_problem->add_form(solve_data_.periodic_contact_form);
		if (solve_data_.strain_al_lagr_form)
			homo_problem->add_form(solve_data_.strain_al_lagr_form);

		solve_data_.nl_problem = homo_problem;
		if (solve_diagnostics_enabled_)
			homo_problem->track_accepted_iterates();
		const Eigen::VectorXd initial_reduced = Eigen::VectorXd::Zero(
			homo_problem->reduced_size() + homo_problem->macro_reduced_size());
		homo_problem->init(initial_reduced);
		homo_problem->update_quantities(time, initial_reduced);
		stats.solver_info = json::array();

		if (!initial_condition_override || initial_condition_override->displacement_gradient.size() == 0)
		{
			return Eigen::VectorXd::Zero(ndof + dim * dim);
		}

		const Eigen::MatrixXd &gradient = initial_condition_override->displacement_gradient;
		Eigen::VectorXd extended(ndof + dim * dim);
		// The continuation state stores total displacement; the homogenization unknown stores u - G X.
		extended.head(ndof) = solution - io::Evaluator::generate_linear_field(space_.n_bases, space_.mesh_nodes, gradient);
		extended.tail(dim * dim) = utils::flatten(gradient);
		return extended;
	}

	void NonlinearElasticVarForm::solve_homogenization_step(
		const int step,
		const double time,
		Eigen::VectorXd &extended_solution,
		Eigen::MatrixXd &solution,
		const ForwardStepCallback &post_step)
	{

		// Approach the prescribed macro strain with AL, then eliminate fixed macro components to enforce it exactly.

		auto homo_problem = std::dynamic_pointer_cast<solver::NLHomoProblem>(solve_data_.nl_problem);
		assert(homo_problem && solve_data_.strain_al_lagr_form);

		const int dim = mesh_->dimension();
		if (extended_solution.size() == 0)
			extended_solution.setZero(homo_problem->full_size() + dim * dim);
		assert(extended_solution.size() == homo_problem->full_size() + dim * dim);
		const Eigen::VectorXi &fixed_entries = macro_strain_constraint_.get_fixed_entry();
		homo_problem->set_fixed_entry({});

		auto lagrangian_form = solve_data_.strain_al_lagr_form;
		lagrangian_form->enable();
		Eigen::VectorXd reduced_solution = homo_problem->extended_to_reduced(extended_solution);
		homo_problem->update_quantities(time, reduced_solution);
		reduced_solution = homo_problem->extended_to_reduced(extended_solution);
		const Eigen::VectorXd initial_solution = reduced_solution;
		const Eigen::VectorXi fixed_indices = fixed_entries.array() + homo_problem->full_size();
		const Eigen::VectorXd fixed_values =
			utils::flatten(macro_strain_constraint_.eval(time))(fixed_entries);
		const double initial_error = lagrangian_form->compute_error(extended_solution);

		double al_weight = args["solver"]["augmented_lagrangian"]["initial_weight"];
		const double max_weight = args["solver"]["augmented_lagrangian"]["max_weight"];
		const double eta_tolerance = args["solver"]["augmented_lagrangian"]["eta"];
		const double scaling = args["solver"]["augmented_lagrangian"]["scaling"];
		lagrangian_form->set_initial_weight(al_weight);
		homo_problem->init(reduced_solution);
		homo_problem->solution_changed(reduced_solution);

		// Adjust the initial AL weight so that negative-gradient descent points toward the prescribed macro strain.
		while (initial_error > 0 && al_weight < max_weight && scaling > 1)
		{
			Eigen::VectorXd gradient;
			homo_problem->gradient(reduced_solution, gradient);
			const Eigen::VectorXd macro_gradient = utils::flatten(homo_problem->reduced_to_disp_grad(gradient, true));
			if ((macro_gradient(fixed_entries).array() * (extended_solution(fixed_indices) - fixed_values).array()).minCoeff() >= 0)
				break;
			al_weight = std::min(al_weight * scaling, max_weight);
			lagrangian_form->set_initial_weight(al_weight);
		}
		logger().debug("Macro-strain AL initial penalty: {}", al_weight);

		// Try enforcing the prescribed macro strain exactly to check whether the projection is feasible.
		extended_solution(fixed_indices) = fixed_values;
		Eigen::VectorXd constrained_solution = homo_problem->extended_to_reduced(extended_solution);
		homo_problem->line_search_begin(reduced_solution, constrained_solution);
		bool force_al_solve = true;

		// AL supplies a feasible starting point for the exact constrained solve.
		// Once projection is feasible, eliminate the fixed macro components rather
		// than continuing to minimize a different, softly constrained problem.
		while (force_al_solve
			   || !std::isfinite(homo_problem->value(constrained_solution))
			   || !homo_problem->is_step_valid(reduced_solution, constrained_solution)
			   || !homo_problem->is_step_collision_free(reduced_solution, constrained_solution))
		{
			force_al_solve = false;
			homo_problem->line_search_end();
			// Apply any penalty increase from the previous iteration before minimizing again.
			lagrangian_form->set_initial_weight(al_weight);
			homo_problem->init(reduced_solution);
			auto nonlinear_solver = polysolve::nonlinear::Solver::create(
				args["solver"]["augmented_lagrangian"]["nonlinear"],
				args["solver"]["linear"], units.characteristic_length(), logger());
			homo_problem->normalize_forms();
			nonlinear_solver->minimize(*homo_problem, reduced_solution);

			extended_solution = homo_problem->reduced_to_extended(reduced_solution);
			const double current_error = lagrangian_form->compute_error(extended_solution);
			const double eta = initial_error > 0 ? 1 - std::sqrt(current_error / initial_error) : 1;
			logger().debug("Macro-strain AL penalty {}, squared error {}, progress {}", al_weight, current_error, eta);
			if (eta < eta_tolerance && al_weight < max_weight)
				al_weight = std::min(al_weight * scaling, max_weight);
			else
				lagrangian_form->update_lagrangian(extended_solution, al_weight);
			if (eta <= 0)
				reduced_solution = initial_solution;

			extended_solution(fixed_indices) = fixed_values;
			constrained_solution = homo_problem->extended_to_reduced(extended_solution);
			homo_problem->line_search_begin(reduced_solution, constrained_solution);
		}
		homo_problem->line_search_end();
		lagrangian_form->disable();

		homo_problem->set_fixed_entry(fixed_entries);
		reduced_solution = homo_problem->extended_to_reduced(extended_solution);
		homo_problem->init(reduced_solution);
		auto nonlinear_solver = polysolve::nonlinear::Solver::create(
			args["solver"]["nonlinear"], args["solver"]["linear"],
			units.characteristic_length(), logger());
		homo_problem->normalize_forms();
		nonlinear_solver->minimize(*homo_problem, reduced_solution);

		extended_solution = homo_problem->reduced_to_extended(reduced_solution);
		displacement_gradient_ = homo_problem->reduced_to_disp_grad(reduced_solution);
		solution = homo_problem->reduced_to_full(reduced_solution);
		if (post_step)
			post_step(step, solution);
	}
	void NonlinearElasticVarForm::init_solve(
		Eigen::MatrixXd &sol,
		const double t,
		const InitialConditionOverride *initial_condition_override)
	{
		init_solve_data(sol, t, "", initial_condition_override);

		double characteristic_length = 0;
		if (args["solver"]["advanced"]["characteristic_length"] > 0)
		{
			characteristic_length = args["solver"]["advanced"]["characteristic_length"];
		}
		else
		{
			RowVectorNd min, max;
			mesh_->bounding_box(min, max);
			characteristic_length = (max - min).norm();
		}

		double characteristic_force_density = 0;
		if (args["solver"]["advanced"]["characteristic_force_density"] <= 0)
		{
			logger().warn("No user-specified force density was provided, defaulting to 10000.");
			characteristic_force_density = 10000;
		}
		else
		{
			characteristic_force_density = args["solver"]["advanced"]["characteristic_force_density"];
		}

		const int ndof = space_.n_bases * mesh_->dimension();
		solve_data_.nl_problem = std::make_shared<solver::NLProblem>(
			ndof, t, forms, solve_data_.al_form,
			polysolve::linear::Solver::create(args["solver"]["linear"], logger()),
			characteristic_length, characteristic_force_density, pure_mass_, mesh_->dimension());
		if (solve_diagnostics_enabled_)
			solve_data_.nl_problem->track_accepted_iterates();
		solve_data_.nl_problem->init(sol);
		solve_data_.nl_problem->update_quantities(t, sol);

		stats.solver_info = json::array();
	}

	void NonlinearElasticVarForm::init_solve_data(
		Eigen::MatrixXd &sol,
		const double t,
		const std::string &state_prefix,
		const InitialConditionOverride *initial_condition_override)
	{
		assert(sol.cols() == 1);
		assert(!problem->is_scalar()); // tensor

		// FIXME
		//  if (optimization_enabled != solver::CacheLevel::None)
		//  {
		//  	if (initial_sol_update.size() == ndof())
		//  		sol = initial_sol_update;
		//  	else
		//  		initial_sol_update = sol;
		//  }

		// --------------------------------------------------------------------
		// Check for initial intersections
		if (args["contact"]["enabled"])
		{
			POLYFEM_SCOPED_TIMER("Check for initial intersections");

			const Eigen::MatrixXd displaced = collision_mesh_.displace_vertices(
				utils::unflatten(sol, mesh_->dimension()));

			if (ipc::has_intersections(collision_mesh_, displaced, ipc::create_broad_phase(args["solver"]["contact"]["CCD"]["broad_phase"]).get()))
			{
				io::OBJWriter::write(
					resolve_output_path("intersection.obj"), displaced,
					collision_mesh_.edges(), collision_mesh_.faces());
				log_and_throw_error("Unable to solve, initial solution has intersections!");
			}
		}

		// --------------------------------------------------------------------

		if (problem->is_time_dependent() && !has_macro_strain())
		{
			POLYFEM_SCOPED_TIMER("Initialize time integrator");
			solve_data_.time_integrator = ImplicitTimeIntegrator::construct_time_integrator(args["time"]["integrator"]);

			Eigen::MatrixXd solution, velocity, acceleration;
			initial_solution(solution, initial_condition_override, state_prefix); // Reload this because we need all previous solutions
			solution.col(0) = sol;                                                // Make sure the current solution is the same as `sol`
			assert(solution.rows() == sol.size());
			initial_velocity(velocity, initial_condition_override, state_prefix);
			assert(velocity.rows() == sol.size());
			initial_acceleration(acceleration, initial_condition_override, state_prefix);
			assert(acceleration.rows() == sol.size());
			if (solution.cols() != velocity.cols() || solution.cols() != acceleration.cols())
			{
				log_and_throw_error(
					"Incompatible initial-condition history for transient solve: "
					"solution has {} columns, velocity has {}, acceleration has {}.",
					solution.cols(), velocity.cols(), acceleration.cols());
			}

			solve_data_.time_integrator->init(solution, velocity, acceleration, dt);
			restore_checkpoint_integrator(
				solve_data_.time_integrator, "/checkpoint/state/primary_integrator", dt,
				"primary", space_, mesh_->dimension());
			assert(solve_data_.time_integrator != nullptr && "Transient nonlinear elasticity requires an initialized time integrator");
		}
		else
		{
			solve_data_.time_integrator = nullptr;
		}

		// --------------------------------------------------------------------
		// Initialize forms

		// --------------------------------------------------------------------
		// Initialize nonlinear problems

		init_forms(args, mesh_->dimension(), sol, t);
		if (solve_diagnostics_enabled_ && solve_data_.elastic_form)
			solve_data_.elastic_form->set_static_rejection_callback(
				[this](const ElasticForm::StaticRejection &rejection, const ElasticForm::QuadratureSnapshot &after_refinement, double time) {
					save_static_rejection(rejection, after_refinement, time);
				});

		if (pure_mass_.size() == 0)
			pure_mass_assembler_->assemble(mesh_->is_volume(), space_.n_bases, space_.basis_list(), space_.geometry_basis_list(), pure_mass_ass_vals_cache_, 0, pure_mass_, true);
	}

	void NonlinearElasticVarForm::prepare_for_embedding()
	{
		prepare();
	}

	void NonlinearElasticVarForm::initial_solution_for_embedding(
		Eigen::MatrixXd &solution, const std::string &state_prefix) const
	{
		initial_solution(solution, nullptr, state_prefix);
		if (solution.cols() > 1)
			solution.conservativeResize(Eigen::NoChange, 1);
	}

	void NonlinearElasticVarForm::init_forms_for_embedding(
		Eigen::MatrixXd &solution, const double t, const std::string &state_prefix)
	{
		prepare();
		init_solve_data(solution, t, state_prefix);
	}

	void NonlinearElasticVarForm::advance_for_embedding(const Eigen::VectorXd &solution)
	{
		assert(solve_data_.time_integrator);
		solve_data_.time_integrator->update_quantities(solution);
		solve_data_.update_dt();
	}

	void NonlinearElasticVarForm::update_barrier_stiffness_for_embedding(
		const Eigen::VectorXd &solution)
	{
		solve_data_.update_barrier_stiffness(solution);
	}

	bool NonlinearElasticVarForm::save_timestep_for_embedding(
		const double time, const int step, const double dt,
		const Eigen::MatrixXd &solution, paraviewo::VTMWriter &vtm,
		const std::string &block_prefix, io::OutGeometryData::WriteJobs *writes) const
	{
		return save_timestep_to_vtm(time, step, dt, solution, vtm, block_prefix, writes);
	}

	int NonlinearElasticVarForm::embedding_ndof() const
	{
		return mesh_ ? space_.n_bases * mesh_->dimension() : 0;
	}

	void NonlinearElasticVarForm::solve_tensor_nonlinear(
		const int step,
		Eigen::MatrixXd &sol,
		const bool init_lagging)
	{
		assert(solve_data_.nl_problem != nullptr && "Nonlinear forms must initialize the nonlinear problem before solving");
		solver::NLProblem &nl_problem = *(solve_data_.nl_problem);

		assert(sol.size() == rhs_.size());

		if (nl_problem.uses_lagging())
		{
			if (init_lagging)
			{
				POLYFEM_SCOPED_TIMER("Initializing lagging");
				nl_problem.init_lagging(sol);
			}
			logger().info("Lagging iteration 1:");
		}

		save_subsolve(0, step, sol);

		std::shared_ptr<polysolve::nonlinear::Solver> nl_solver =
			polysolve::nonlinear::Solver::create(args["solver"]["augmented_lagrangian"]["nonlinear"], args["solver"]["linear"], units.characteristic_length(), logger());

		ALSolver al_solver(
			solve_data_.al_form,
			args["solver"]["augmented_lagrangian"]["initial_weight"],
			args["solver"]["augmented_lagrangian"]["scaling"],
			args["solver"]["augmented_lagrangian"]["max_weight"],
			args["solver"]["augmented_lagrangian"]["eta"],
			[&](const Eigen::VectorXd &x) {
				this->solve_data_.update_barrier_stiffness(sol);
			});

		al_solver.post_subsolve = [&](const double al_weight) {
			stats.solver_info.push_back(
				{{"type", al_weight > 0 ? "al" : "rc"},
				 {"t", step},
				 {"info", al_solver.last_solver_info()}}); // nl_solver is not the one that ran: see ALSolver
			if (al_weight > 0)
				stats.solver_info.back()["weight"] = al_weight;
			save_subsolve(stats.solver_info.size(), step, sol);
		};

		const std::string phase = args["solver"].value("solve_phase", "full");
		const bool project = phase == "project";
		const bool reduced = phase == "reduced";
		const bool report = project || reduced || (name() == "NonlinearElasticStatic" && args["output"]["checkpoint"]["path"] != "");
		if (report && nl_problem.uses_lagging())
			log_and_throw_error("Separate static phases do not support lagging.");

		// Measure constraint violations in full displacement coordinates.
		const auto residual = [&](const Eigen::VectorXd &x) {
			double error = 0;
			for (const auto &form : solve_data_.al_form)
			{
				const auto &A = form->constraint_matrix();
				if (A.rows())
				{
					if (A.cols() != x.size())
						log_and_throw_error("Unexpected hard constraint dimensions.");
					const Eigen::VectorXd r = A * x - form->constraint_value();
					if (!r.allFinite())
						log_and_throw_error("Non-finite hard constraint residual.");
					error = std::max(error, r.lpNorm<Eigen::Infinity>());
				}
			}
			return error;
		};
		json diagnostics;
		if (report)
		{
			diagnostics = {{"solve_phase", phase}, {"warm_started", checkpoint_reader_.has_value()},
						   {"initial_hard_residual_inf", residual(sol)}};
		}
		// The C0 experiment has only fixed boundary coordinates and quadratic
		// sample penalties. Remove the solver's common form normalization when
		// reporting physical gradients and comparing successive checkpoints.
		const auto &bv = args["solver"]["advanced"]["bernstein_validity"];
		const json continuation = bv.is_object() ? bv.value("log_continuation", json(nullptr)) : json(nullptr);
		const bool log_enabled = continuation.is_object() && continuation.value("elasticity", 0.) != 0;
		auto iso = std::dynamic_pointer_cast<solver::BernsteinIsometricForm>(solve_data_.bernstein_form);
		json nonlinear = args["solver"]["nonlinear"];
		double k = 0, S = 0, elasticity = 0, form_scale = 1;
		const auto gradients = [&](const Eigen::VectorXd &x) {
			Eigen::VectorXd g, barrier;
			iso->set_log_weights(elasticity, 0);
			nl_problem.FullNLProblem::gradient(x, g);
			iso->set_log_weights(0, 1);
			iso->first_derivative(x, barrier);
			iso->set_log_weights(elasticity, k);
			for (int i : boundary_.boundary_nodes)
				g(i) = barrier(i) = 0;
			g *= form_scale;
			barrier *= form_scale;
			return std::make_pair(g, barrier);
		};
		if (log_enabled)
		{
			if (!reduced || !iso || iso->degenerate() || name() != "NonlinearElasticStatic"
				|| solve_data_.al_form.size() != 1
				|| !std::dynamic_pointer_cast<solver::BCLagrangianForm>(solve_data_.al_form.front()))
				log_and_throw_error("Log continuation requires static reduced C0 JensenIsometric fitting");
			form_scale = nl_problem.normalize_forms();
			elasticity = continuation.at("elasticity");
			k = continuation.at("k");
			S = continuation.at("initial_gradient");
			const double tol = continuation.at("inner_tolerance");
			if (!(elasticity > 0 && k >= 0 && S >= 0 && tol > 0) || (checkpoint_reader_ && !(k > 0 && S > 0)))
				log_and_throw_error("Invalid log continuation weights or checkpoint scales");
			if (!checkpoint_reader_)
			{
				if (!sol.isZero())
					log_and_throw_error("Log continuation requires a rest start");
				const auto [g, b] = gradients(sol);
				S = g.norm();
				const double local = iso->log_metrics(sol, boundary_.boundary_nodes, 1, 1)["coefficient_force_norm"];
				// A fixed outer boundary makes the integrated first variation
				// of log det vanish at rest. Use unassembled coefficient forces.
				const bool cancel = b.norm() <= 1e-8 * local;
				if (cancel && k == 0 && !(local > 0))
					log_and_throw_error("No free log barrier gradients for initialization");
				if (k == 0)
					k = S / (cancel ? local : b.norm());
				diagnostics["initial_barrier_gradient"] = b.norm();
				diagnostics["initial_force_norm"] = local;
				diagnostics["gradient_cancellation"] = cancel;
			}
			if (!(k > 0 && S > 0 && std::isfinite(k) && std::isfinite(S)))
				log_and_throw_error("Degenerate log continuation initialization");
			iso->set_log_weights(elasticity, k);
			if (std::getenv("POLYFEM_BERNSTEIN_SELFTEST"))
			{
				const auto check = iso->self_test(sol);
				diagnostics["log_gradient_fd_error"] = check.gradient_rel;
				diagnostics["log_hessian_fd_error"] = check.hessian_rel;
			}
			nonlinear["norm_type"] = "Euclidean";
			nonlinear["grad_norm_tol"] = nonlinear["first_grad_norm_tol"] = tol * S / form_scale;
			nonlinear["rel_grad_norm_tol"] = 0.;
			logger().info("Log continuation: k={} initial gradient={} tolerance={}", k, S, tol * S / form_scale);
		}
		Eigen::MatrixXd prev_sol = sol;
		if (!reduced)
		{
			// Keep the soft resources loaded for restart, but suppress both
			// penalties until projection succeeds in project mode.
			std::vector<std::pair<std::shared_ptr<solver::Form>, double>> scaled_soft;
			const double soft_scale = project ? 0 : experiments::settings().al_soft_scale;
			if (soft_scale != 1)
				for (const auto &f : nl_problem.forms())
					if (std::dynamic_pointer_cast<solver::QuadraticPenaltyForm>(f))
					{
						const double w = f->solver::Form::weight();
						scaled_soft.emplace_back(f, w);
						f->set_weight(w * soft_scale);
					}
			const auto restore = [&]() {
				for (auto &[f, w] : scaled_soft)
					f->set_weight(w);
			};
			try
			{
				al_solver.solve_al(nl_problem, sol,
								   args["solver"]["augmented_lagrangian"]["nonlinear"], args["solver"]["linear"], units.characteristic_length());
			}
			catch (...)
			{
				restore();
				throw;
			}
			restore();
			if (!project && !scaled_soft.empty())
				logger().info("Restored the weights of {} soft constraints for the solve in the reduced space", scaled_soft.size());
		}

		if (report)
		{
			// solve_al checks feasibility of the projection but returns the full AL iterate.
			const Eigen::VectorXd z = nl_problem.full_to_reduced(sol);
			const Eigen::VectorXd projected = nl_problem.reduced_to_full(z);
			if (!projected.allFinite())
				log_and_throw_error("Non-finite projected displacement.");
			diagnostics["initial_displacement_norm"] = prev_sol.norm();
			diagnostics["projection_delta_inf"] = (projected - sol).lpNorm<Eigen::Infinity>();
			diagnostics["al_subsolves"] = stats.solver_info.size();
			if (project)
			{
				sol = projected;
				diagnostics["final_displacement_norm"] = sol.norm();
				diagnostics["hard_residual_inf"] = residual(sol);
				diagnostics["projection_succeeded"] = true;
				diagnostics["reduced_iterations"] = 0;
				stats.solver_info.push_back({{"type", "project"}, {"t", step}, {"info", diagnostics}});
				return;
			}
			// Keep the actual solver to report its termination reason even without track_info.
			nl_solver = polysolve::nonlinear::Solver::create(
				nonlinear, args["solver"]["linear"],
				units.characteristic_length() * nl_problem.normalize_forms(), logger());
		}
		al_solver.solve_reduced(nl_problem, sol, nonlinear,
								args["solver"]["linear"], units.characteristic_length(), report ? nl_solver : nullptr);
		if (report)
		{
			using namespace polysolve::nonlinear;
			const auto status = nl_solver->status();
			const bool converged = status == Status::GradNormTolerance || status == Status::RelGradNormTolerance
								   || (nl_solver->allow_non_grad_convergence && is_converged_status(status));
			diagnostics["final_displacement_norm"] = sol.norm();
			diagnostics["converged"] = converged;
			diagnostics["termination_reason"] = std::string(status_message(status));
			diagnostics["reduced_iterations"] = nl_solver->current_criteria().iterations;
			diagnostics["hard_residual_inf"] = residual(sol);
			diagnostics["projection_succeeded"] = true;
			if (log_enabled)
			{
				const auto [g, b] = gradients(sol);
				diagnostics.update(iso->log_metrics(sol, boundary_.boundary_nodes, k, S));
				diagnostics["initial_gradient"] = S;
				diagnostics["k"] = k;
				diagnostics["objective_gradient"] = g.norm();
				diagnostics["barrier_gradient"] = k * b.norm();
				diagnostics["r_stat"] = (g + k * b).norm() / S;
			}
			stats.solver_info.back()["info"].update(diagnostics);
			if (!converged || !sol.allFinite())
				log_and_throw_error("Reduced solve did not converge: {}", status_message(status));
		}

		for (const auto &form : nl_problem.forms())
		{
			const auto q = std::dynamic_pointer_cast<solver::QuadraticPenaltyForm>(form);
			if (q && q->enabled() && q->incremental_fitting())
			{
				auto &info = stats.solver_info.back()["info"];
				info["iterations"] = q->fitting_steps();
				info["max_fitting_distance"] = q->fitting_distance();
				info["fitting_tolerance"] = q->fitting_tolerance();
				info["fitting_weight"] = q->penalty_weight();
			}
		}

		if (args["space"]["advanced"]["count_flipped_els_continuous"])
		{
			const auto invalidList = utils::count_invalid(
				mesh_->dimension(), space_.basis_list(), space_.geometry_basis_list(), sol,
				args["solver"]["advanced"]["conservative_max_iter"], nullptr,
				solve_data_.elastic_form ? solve_data_.elastic_form->degenerate() : solve_data_.degenerate_mesh.get());
			logger().debug("Flipped elements (cnt {}) : {}", invalidList.size(), invalidList);
		}

		const double lagging_tol = args["solver"]["contact"].value("friction_convergence_tol", 1e-2) * units.characteristic_length();

		bool lagging_converged = !nl_problem.uses_lagging();
		for (int lag_i = 1; !lagging_converged; lag_i++)
		{
			Eigen::VectorXd tmp_sol = nl_problem.full_to_reduced(sol);

			nl_problem.update_lagging(tmp_sol, lag_i);

			Eigen::VectorXd grad;
			nl_problem.gradient(tmp_sol, grad);
			const double delta_x_norm = (prev_sol - sol).lpNorm<Eigen::Infinity>();
			logger().debug("Lagging convergence grad_norm={:g} tol={:g} (||Δx||={:g})", grad.norm(), lagging_tol, delta_x_norm);
			if (grad.norm() <= lagging_tol)
			{
				logger().info(
					"Lagging converged in {:d} iteration(s) (grad_norm={:g} tol={:g})",
					lag_i, grad.norm(), lagging_tol);
				lagging_converged = true;
				break;
			}

			if (delta_x_norm <= 1e-12)
			{
				logger().warn(
					"Lagging produced tiny update between iterations {:d} and {:d} (grad_norm={:g} grad_tol={:g} ||Δx||={:g} Δx_tol={:g}); stopping early",
					lag_i - 1, lag_i, grad.norm(), lagging_tol, delta_x_norm, 1e-6);
				lagging_converged = false;
				break;
			}

			if (lag_i >= nl_problem.max_lagging_iterations())
			{
				logger().warn(
					"Lagging failed to converge with {:d} iteration(s) (grad_norm={:g} tol={:g})",
					lag_i, grad.norm(), lagging_tol);
				lagging_converged = false;
				break;
			}

			logger().info("Lagging iteration {:d}:", lag_i + 1);
			nl_problem.init(sol);
			solve_data_.update_barrier_stiffness(sol);
			nl_problem.normalize_forms();
			nl_solver->minimize(nl_problem, tmp_sol);
			nl_problem.finish();
			prev_sol = sol;
			sol = nl_problem.reduced_to_full(tmp_sol);

			stats.solver_info.push_back(
				{{"type", "rc"},
				 {"t", step},
				 {"lag_i", lag_i},
				 {"info", nl_solver->info()}});
			save_subsolve(stats.solver_info.size(), step, sol);
		}
	}

} // namespace polyfem::varform
