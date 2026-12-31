#include <polyfem/varforms/VarForm.hpp>

#include <polyfem/assembler/AssemblerUtils.hpp>

#include <polyfem/io/Evaluator.hpp>
#include <polyfem/io/MatrixIO.hpp>
#include <polyfem/io/OutputWriter.hpp>
#include <polyfem/varforms/VarFormUtils.hpp>

#include <polyfem/basis/LagrangeBasis2d.hpp>
#include <polyfem/basis/LagrangeBasis3d.hpp>
#include <polyfem/basis/SplineBasis2d.hpp>
#include <polyfem/basis/SplineBasis3d.hpp>
#include <polyfem/basis/barycentric/MVPolygonalBasis2d.hpp>
#include <polyfem/basis/barycentric/WSPolygonalBasis2d.hpp>
#include <polyfem/basis/PolygonalBasis2d.hpp>
#include <polyfem/basis/PolygonalBasis3d.hpp>
#include <polyfem/mesh/mesh2D/Mesh2D.hpp>
#include <polyfem/mesh/mesh3D/Mesh3D.hpp>
#include <polyfem/mesh/Obstacle.hpp>
#include <polyfem/refinement/APriori.hpp>
#include <polyfem/time_integrator/ImplicitTimeIntegrator.hpp>
#include <polyfem/utils/Timer.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/Jacobian.hpp>
#include <polyfem/utils/MatrixUtils.hpp>
#include <polyfem/utils/ExpressionValue.hpp>

#include <igl/Timer.h>
#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/StringUtils.hpp>

#include <fstream>
#include <limits>
#include <numeric>
#include <set>
#include <unordered_map>
#include <spdlog/fmt/fmt.h>
#include <paraviewo/VTMWriter.hpp>

namespace polyfem::varform
{
	namespace
	{

		/// The spline bases are quadratic and need quads or hexes, polytopes get their own bases
		void check_spline_mesh(const mesh::Mesh &mesh, const Eigen::VectorXi &disc_orders)
		{
			for (int e = 0; e < mesh.n_elements(); ++e)
			{
				if (!mesh.is_cube(e) && !mesh.is_polytope(e))
					log_and_throw_error("/space/basis_type Spline needs a mesh of quads or hexes, element {} is of another type. Use Lagrange.", e);
			}

			if (disc_orders.maxCoeff() > 2)
				logger().warn("The spline bases are quadratic, /space/discr_order {} is ignored.", disc_orders.maxCoeff());

			int n_interior = 0;
			for (int i = 0; i < mesh.n_boundary_elements(); ++i)
			{
				const bool is_boundary = mesh.is_volume() ? mesh.is_boundary_face(i) : mesh.is_boundary_edge(i);
				const int id = mesh.get_boundary_id(i);
				if (!is_boundary && id > 0 && id < std::numeric_limits<int>::max()) // max is the default id
					++n_interior;
			}
			if (n_interior > 0)
				logger().warn("The surface selections contain {} interior edges or faces, the spline bases ignore them.", n_interior);
		}

		bool should_use_iso_parametric(const mesh::Mesh &mesh, const json &args)
		{
			if (mesh.has_poly())
				return true;

			if (args["space"]["basis_type"] == "Bernstein")
				return false;

			if (args["space"]["basis_type"] == "Spline")
				return true;

			if (mesh.is_rational())
				return false;

			if (args["space"]["use_p_ref"])
				return false;

			if (mesh.orders().size() <= 0)
			{
				if (args["space"]["discr_order"] == 1)
					return true;
				return args["space"]["advanced"]["isoparametric"];
			}

			if (mesh.orders().minCoeff() != mesh.orders().maxCoeff())
				return false;

			if (args["space"]["discr_order"] == mesh.orders().minCoeff())
				return true;

			return args["space"]["advanced"]["isoparametric"];
		}

		bool build_in_primitive_to_primitive(
			const mesh::Mesh &mesh, const mesh::MeshNodes &mesh_nodes,
			const Eigen::VectorXi &in_ordered_vertices,
			const Eigen::MatrixXi &in_ordered_edges,
			const Eigen::MatrixXi &in_ordered_faces,
			Eigen::VectorXi &in_primitive_to_primitive)
		{
			// NOTE: Assume in_cells_to_cells is identity
			const int num_vertex_nodes = mesh_nodes.num_vertex_nodes();
			const int num_edge_nodes = mesh_nodes.num_edge_nodes();
			const int num_face_nodes = mesh_nodes.num_face_nodes();
			const int num_cell_nodes = mesh_nodes.num_cell_nodes();
			const int num_nodes = num_vertex_nodes + num_edge_nodes + num_face_nodes + num_cell_nodes;

			const long n_vertices = num_vertex_nodes;
			const int num_in_primitives = n_vertices + mesh.n_edges() + mesh.n_faces() + mesh.n_cells();
			const int num_primitives = mesh.n_vertices() + mesh.n_edges() + mesh.n_faces() + mesh.n_cells();

			in_primitive_to_primitive.setLinSpaced(num_in_primitives, 0, num_in_primitives - 1);

			igl::Timer timer;

			// ------------
			// Map vertices
			// ------------

			if (in_ordered_vertices.rows() != n_vertices)
			{
				logger().warn("Node ordering disabled, in_ordered_vertices != n_vertices, {} != {}", in_ordered_vertices.rows(), n_vertices);
				return false;
			}

			in_primitive_to_primitive.head(n_vertices) = in_ordered_vertices;

			int in_offset = n_vertices;
			int offset = mesh.n_vertices();

			// ---------
			// Map edges
			// ---------

			logger().trace("Building Mesh edges to IDs...");
			timer.start();
			const auto edges_to_ids = mesh.edges_to_ids();
			if (in_ordered_edges.rows() != edges_to_ids.size())
			{
				logger().warn("Node ordering disabled, in_ordered_edges != edges_to_ids, {} != {}", in_ordered_edges.rows(), edges_to_ids.size());
				return false;
			}
			timer.stop();
			logger().trace("Done (took {}s)", timer.getElapsedTime());

			logger().trace("Building in-edge to edge mapping...");
			timer.start();
			for (int in_ei = 0; in_ei < in_ordered_edges.rows(); in_ei++)
			{
				const std::pair<int, int> in_edge(
					in_ordered_edges.row(in_ei).minCoeff(),
					in_ordered_edges.row(in_ei).maxCoeff());
				in_primitive_to_primitive[in_offset + in_ei] =
					offset + edges_to_ids.at(in_edge); // offset edge ids
			}
			timer.stop();
			logger().trace("Done (took {}s)", timer.getElapsedTime());

			in_offset += mesh.n_edges();
			offset += mesh.n_edges();

			// ---------
			// Map faces
			// ---------

			if (mesh.is_volume())
			{
				logger().trace("Building Mesh faces to IDs...");
				timer.start();
				const auto faces_to_ids = mesh.faces_to_ids();
				if (in_ordered_faces.rows() != faces_to_ids.size())
				{
					logger().warn("Node ordering disabled, in_ordered_faces != faces_to_ids, {} != {}", in_ordered_faces.rows(), faces_to_ids.size());
					return false;
				}
				timer.stop();
				logger().trace("Done (took {}s)", timer.getElapsedTime());

				logger().trace("Building in-face to face mapping...");
				timer.start();
				for (int in_fi = 0; in_fi < in_ordered_faces.rows(); in_fi++)
				{
					std::vector<int> in_face;
					in_face.reserve(in_ordered_faces.cols());
					for (int i = 0; i < in_ordered_faces.cols(); i++)
						if (in_ordered_faces(in_fi, i) >= 0)
							in_face.push_back(in_ordered_faces(in_fi, i));
					std::sort(in_face.begin(), in_face.end());

					in_primitive_to_primitive[in_offset + in_fi] =
						offset + faces_to_ids.at(in_face); // offset face ids
				}
				timer.stop();
				logger().trace("Done (took {}s)", timer.getElapsedTime());

				in_offset += mesh.n_faces();
				offset += mesh.n_faces();
			}

			return true;
		}
	} // namespace

	QuadratureOrders VarForm::n_boundary_samples(const int discr_order, const int discr_orderq, const int gdiscr_order) const
	{
		using assembler::AssemblerUtils;
		const int n_b_samples_j = args["space"]["advanced"]["n_boundary_samples"];
		const int boundary_order = std::max({discr_order, discr_orderq, gdiscr_order});
		const int n_b_samples = std::max(n_b_samples_j, AssemblerUtils::quadrature_order("Mass", boundary_order, AssemblerUtils::BasisType::POLY, mesh_->dimension()));
		return {{n_b_samples, n_b_samples}};
	}

	void VarForm::reset()
	{
		// FIXME check subclasses
		stats.reset();
		timings = io::OutRuntimeData();
		output_sampler_initialized_ = false;
		prepared_ = false;
		problem = nullptr;
		time_callback = nullptr;
		mesh_ = nullptr;
		checkpoint_reader_.reset();
		output_index_offset_ = 0;
	}

	void VarForm::init(
		const std::string &formulation,
		const Units &units,
		const json &args,
		const std::string &out_path)
	{
		flush_output();
		reset();

		this->units = units;
		this->args = args;

		this->output_path = out_path;
		output_sampler_initialized_ = false;

		const json::json_pointer save_nl_solve_sequence("/output/advanced/save_nl_solve_sequence");
		if (args.contains(save_nl_solve_sequence) && args[save_nl_solve_sequence].get<bool>())
			logger().warn("save_nl_solve_sequence is not implemented, no files are written for the nonlinear iterations.");
	}

	void VarForm::validate_time_dependence() const
	{
		const bool has_time = args.contains("time") && !args["time"].is_null();
		if (problem->is_time_dependent() != has_time)
			log_and_throw_error("Problem time dependence must match the presence of the 'time' configuration.");
	}

	void VarForm::set_mesh(std::unique_ptr<mesh::Mesh> mesh, const double loading_mesh_time)
	{
		flush_output();
		clear_solve_data();
		set_obstacle(mesh::Obstacle());
		mesh_ = std::move(mesh);
		timings.loading_mesh_time = loading_mesh_time;
		output_sampler_initialized_ = false;
		prepared_ = false;
		if (!mesh_)
			return;

		load_mesh(*mesh_, args);
	}

	void VarForm::set_geometry(mesh::LoadedGeometry geometry, const double loading_mesh_time)
	{
		flush_output();
		clear_solve_data();
		set_obstacle(std::move(geometry.obstacle));
		mesh_ = std::move(geometry.fem);
		timings.loading_mesh_time = loading_mesh_time;
		output_sampler_initialized_ = false;
		prepared_ = false;
		if (mesh_)
			load_mesh(*mesh_, args);
	}

	void VarForm::set_obstacle(mesh::Obstacle &&obstacle)
	{
		if (obstacle.n_vertices() > 0 || !obstacle.planes().empty())
			logger().warn("{} ignores the obstacles of the geometry.", name());
	}

	void VarForm::init_child_varform(
		VarForm &child,
		const std::string &formulation,
		const Units &units,
		const json &args,
		const std::string &out_path) const
	{
		child.init(formulation, units, args, out_path);
	}

	void VarForm::prepare()
	{
		if (prepared_)
			return;
		if (!mesh_)
			log_and_throw_error("Load the mesh first!");

		mesh_->prepare_mesh();
		stats.compute_mesh_stats(*mesh_);
		timings.computing_poly_basis_time = 0; // summed over the finite element spaces
		build_basis(*mesh_, should_use_iso_parametric(*mesh_, args), args);
		assemble_rhs(*mesh_);
		assemble_mass_mat(*mesh_, args);
		prepared_ = true;
	}

	void VarForm::build_fe_space(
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
		std::shared_ptr<GeometryMapping> geometry)
	{
		using namespace mesh;

		const std::string space_assembler_name = space_assembler.name();
		const bool build_geom_mapping = geometry == nullptr;

		space.reset();
		boundary.reset();

		space.value_dim = value_dim;

		space.bases = std::make_shared<std::vector<basis::ElementBases>>();
		space.geometry = build_geom_mapping ? std::make_shared<GeometryMapping>() : std::move(geometry);
		assert(space.geometry);

		space.disc_orders = disc_orders;
		space.disc_ordersq = disc_ordersq;

		Eigen::MatrixXi geom_disc_orders;
		if (build_geom_mapping && !iso_parametric)
		{
			if (mesh.orders().size() <= 0)
			{
				geom_disc_orders.resizeLike(space.disc_orders);
				geom_disc_orders.setConstant(1);
			}
			else
				geom_disc_orders = mesh.orders();

			space.geometry->bases = std::make_shared<std::vector<basis::ElementBases>>();
			space.geometry->disc_orders = geom_disc_orders;
		}

		Eigen::MatrixXi geom_disc_ordersq = geom_disc_orders;

		logger().info("Building {} basis...", (build_geom_mapping ? (iso_parametric ? "isoparametric" : "not isoparametric") : "finite-element"));

		igl::Timer timer;
		timer.start();

		const bool has_polys = mesh.has_poly();
		std::map<int, basis::InterfaceData> poly_edge_to_data_geom;

		const bool use_continuous_gbasis = true;

		if (basis_type == "Spline")
			check_spline_mesh(mesh, disc_orders);

		if (mesh.is_volume())
		{
			const Mesh3D &tmp_mesh = dynamic_cast<const Mesh3D &>(mesh);
			if (mesh.is_rational())
				log_and_throw_error("The mesh has rational weights, a rational geometry is supported only in 2D.");

			if (basis_type == "Spline")
			{
				space.n_bases = basis::SplineBasis3d::build_bases(
					tmp_mesh, space_assembler_name, quadrature_order, mass_quadrature_order,
					*space.bases, boundary.local_boundary, space.poly_edge_to_data);
			}
			else
			{
				if (build_geom_mapping && !iso_parametric)
					space.geometry->n_bases = basis::LagrangeBasis3d::build_bases(
						tmp_mesh, space_assembler_name, quadrature_order, mass_quadrature_order,
						geom_disc_orders, geom_disc_ordersq, false, false, has_polys,
						!use_continuous_gbasis, use_corner_quadrature,
						*space.geometry->bases, boundary.local_boundary, poly_edge_to_data_geom,
						space.geometry->mesh_nodes);

				space.n_bases = basis::LagrangeBasis3d::build_bases(
					tmp_mesh, space_assembler_name, quadrature_order, mass_quadrature_order,
					space.disc_orders, space.disc_ordersq,
					basis_type == "Bernstein",
					basis_type == "Serendipity",
					has_polys, false, use_corner_quadrature,
					*space.bases, boundary.local_boundary, space.poly_edge_to_data, space.mesh_nodes);
			}
		}
		else
		{
			const Mesh2D &tmp_mesh = dynamic_cast<const Mesh2D &>(mesh);

			if (basis_type == "Spline")
			{
				space.n_bases = basis::SplineBasis2d::build_bases(
					tmp_mesh, space_assembler_name, quadrature_order, mass_quadrature_order,
					*space.bases, boundary.local_boundary, space.poly_edge_to_data);
			}
			else
			{
				if (build_geom_mapping && !iso_parametric)
					space.geometry->n_bases = basis::LagrangeBasis2d::build_bases(
						tmp_mesh, space_assembler_name, quadrature_order, mass_quadrature_order,
						geom_disc_orders, false, false, has_polys,
						!use_continuous_gbasis, use_corner_quadrature,
						*space.geometry->bases, boundary.local_boundary, poly_edge_to_data_geom,
						space.geometry->mesh_nodes, true);

				space.n_bases = basis::LagrangeBasis2d::build_bases(
					tmp_mesh, space_assembler_name, quadrature_order, mass_quadrature_order,
					space.disc_orders,
					basis_type == "Bernstein",
					basis_type == "Serendipity",
					has_polys, false, use_corner_quadrature,
					*space.bases, boundary.local_boundary, space.poly_edge_to_data, space.mesh_nodes);
			}
		}

		const bool use_fe_space_as_geometry = build_geom_mapping ? iso_parametric : space.is_iso_parametric();
		build_polygonal_basis(mesh, poly_basis_type, space_assembler,
							  use_fe_space_as_geometry,
							  quadrature_order,
							  mass_quadrature_order,
							  n_harmonic_samples,
							  integral_constraints,
							  space,
							  boundary);

		if (build_geom_mapping)
		{
			if (iso_parametric)
				space.geometry->init_from_fe_space(space);
			else
			{
				assert(space.geometry->bases);
				assert(space.geometry->n_bases > 0);
			}
		}

		boundary.total_local_boundary.clear();
		for (const auto &lb : boundary.local_boundary)
			boundary.total_local_boundary.emplace_back(lb);

		if (build_geom_mapping)
		{
			igl::Timer timer2;
			logger().debug("Building node mapping...");
			timer2.start();
			build_node_mapping(mesh, basis_type, space, space.space_in_node_to_node, space.space_in_primitive_to_primitive);
			timer2.stop();
			logger().debug("Done (took {}s)", timer2.getElapsedTime());
		}

		// The nodes are complete: give them the point-selection ids of the
		// mesh (the mesh itself is not changed).
		if (space.mesh_nodes)
			space.mesh_nodes->finalize();

		logger().info("n_bases {}", space.n_bases);

		timings.building_basis_time += timer.getElapsedTime();
		logger().info(" took {}s", timings.building_basis_time);

		logger().info("n bases: {}", space.n_bases);
	}

	void VarForm::build_polygonal_basis(
		const mesh::Mesh &mesh,
		const std::string &poly_basis_type,
		const assembler::Assembler &space_assembler,
		bool iso_parametric,
		const int quadrature_order,
		const int mass_quadrature_order,
		const int n_harmonic_samples,
		const int integral_constraints,
		varform::FESpace &space,
		varform::VarFormBoundaryState &boundary)
	{
		if (!mesh.has_poly())
			return;

		const auto *linear_assembler = dynamic_cast<const assembler::LinearAssembler *>(&space_assembler);
		if (poly_basis_type != "MeanValue" && poly_basis_type != "Wachspress")
		{
			if (!linear_assembler)
				log_and_throw_error("The harmonic bases of polygons and polyhedra need a linear material, {} is not linear. In 2D use /space/poly_basis_type MeanValue or Wachspress.", space_assembler.name());
			if (space.poly_edge_to_data.empty())
				log_and_throw_error("The harmonic bases of polygons and polyhedra need neighbors that are not polygons or polyhedra. In 2D use /space/poly_basis_type MeanValue or Wachspress.");
		}

		const std::string space_assembler_name = space_assembler.name();

		igl::Timer timer;
		timer.start();
		logger().info("Computing polygonal basis...");

		int new_bases = 0;
		const int dim = space_assembler.is_tensor() ? mesh.dimension() : 1;
		if (iso_parametric)
		{
			if (mesh.is_volume())
			{
				if (poly_basis_type == "MeanValue" || poly_basis_type == "Wachspress")
					log_and_throw_error("Barycentric bases not supported in 3D");

				new_bases = basis::PolygonalBasis3d::build_bases(
					*linear_assembler,
					n_harmonic_samples,
					dynamic_cast<const mesh::Mesh3D &>(mesh),
					space.n_bases,
					quadrature_order,
					mass_quadrature_order,
					integral_constraints,
					*space.bases,
					*space.bases,
					space.poly_edge_to_data,
					space.polys_3d);
			}
			else
			{
				const mesh::Mesh2D &mesh_2d = dynamic_cast<const mesh::Mesh2D &>(mesh);
				if (poly_basis_type == "MeanValue")
				{
					new_bases = basis::MVPolygonalBasis2d::build_bases(
						space_assembler.name(), dim, mesh_2d, space.n_bases,
						quadrature_order,
						mass_quadrature_order,
						*space.bases, boundary.local_boundary, space.polys);
				}
				else if (poly_basis_type == "Wachspress")
				{
					new_bases = basis::WSPolygonalBasis2d::build_bases(
						space_assembler.name(), dim, mesh_2d, space.n_bases,
						quadrature_order,
						mass_quadrature_order,
						*space.bases, boundary.local_boundary, space.polys);
				}
				else
				{
					new_bases = basis::PolygonalBasis2d::build_bases(
						*linear_assembler,
						n_harmonic_samples,
						mesh_2d,
						space.n_bases,
						quadrature_order,
						mass_quadrature_order,
						integral_constraints,
						*space.bases,
						*space.bases,
						space.poly_edge_to_data,
						space.polys);
				}
			}
		}
		else
		{
			assert(space.geometry);
			assert(space.geometry->bases);
			if (mesh.is_volume())
			{
				if (poly_basis_type == "MeanValue" || poly_basis_type == "Wachspress")
					log_and_throw_error("Barycentric bases not supported in 3D");

				new_bases = basis::PolygonalBasis3d::build_bases(
					*linear_assembler,
					n_harmonic_samples,
					dynamic_cast<const mesh::Mesh3D &>(mesh),
					space.n_bases,
					quadrature_order,
					mass_quadrature_order,
					integral_constraints,
					*space.bases,
					*space.geometry->bases,
					space.poly_edge_to_data,
					space.polys_3d);
			}
			else
			{
				const mesh::Mesh2D &mesh_2d = dynamic_cast<const mesh::Mesh2D &>(mesh);
				if (poly_basis_type == "MeanValue")
				{
					new_bases = basis::MVPolygonalBasis2d::build_bases(
						space_assembler.name(), dim, mesh_2d, space.n_bases,
						quadrature_order,
						mass_quadrature_order,
						*space.bases, boundary.local_boundary, space.polys);
				}
				else if (poly_basis_type == "Wachspress")
				{
					new_bases = basis::WSPolygonalBasis2d::build_bases(
						space_assembler.name(), dim, mesh_2d, space.n_bases,
						quadrature_order,
						mass_quadrature_order,
						*space.bases, boundary.local_boundary, space.polys);
				}
				else
				{
					new_bases = basis::PolygonalBasis2d::build_bases(
						*linear_assembler,
						n_harmonic_samples,
						mesh_2d,
						space.n_bases,
						quadrature_order,
						mass_quadrature_order,
						integral_constraints,
						*space.bases,
						*space.geometry->bases,
						space.poly_edge_to_data,
						space.polys);
				}
			}
		}

		timer.stop();
		timings.computing_poly_basis_time += timer.getElapsedTime();
		logger().info(" took {}s", timings.computing_poly_basis_time);

		space.n_bases += new_bases;
	}

	void VarForm::solve(
		Eigen::MatrixXd &sol,
		const InitialConditionOverride *initial_condition_override,
		const ForwardStepCallback &post_step)
	{
		prepare();
		if (checkpoint_reader_)
			deserialize_checkpoint(checkpoint_reader_->get(), sol);
		if (args["output"]["stats"].get<bool>() && !writes_solver_stats())
			logger().warn("Option output/stats is ignored, energy.csv and stats.csv are only written for transient nonlinear elasticity.");
		if (args["output"]["paraview"]["options"]["jacobian_validity"].get<bool>() && problem->is_scalar())
			logger().warn("Option jacobian_validity is ignored, the solution is not a displacement.");
		bool asynchronous = args["output"]["advanced"]["save_time_sequence"].get<bool>()
							&& args["output"]["paraview"].value("async", true);
		if (asynchronous && args["output"]["paraview"]["options"]["use_hdf5"].get<bool>())
		{
			asynchronous = false;
#ifdef PARAVIEWO_WITH_HDF5
			hbool_t threadsafe = false;
			if (H5is_library_threadsafe(&threadsafe) < 0)
				log_and_throw_error("Unable to determine HDF5 library thread safety");
			asynchronous = threadsafe;
#endif
		}
		io::OutputWriter writer(asynchronous);
		output_writer_ = &writer;
		try
		{
			writer.execute([&] { solve_problem(sol, initial_condition_override, post_step); });
			writer.finish();
		}
		catch (...)
		{
			output_writer_ = nullptr;
			throw;
		}
		output_writer_ = nullptr;
	}

	void VarForm::build_node_mapping(
		const mesh::Mesh &mesh,
		const std::string &basis_type,
		const FESpace &space,
		Eigen::VectorXi &space_in_node_to_node,
		Eigen::VectorXi &space_in_primitive_to_primitive) const
	{
		space_in_node_to_node.resize(0);
		space_in_primitive_to_primitive.resize(0);

		if (basis_type == "Spline")
		{
			logger().warn("Node ordering disabled, it dosent work for splines!");
			return;
		}

		if (space.disc_orders.maxCoeff() >= 4 || space.disc_orders.maxCoeff() != space.disc_orders.minCoeff())
		{
			logger().warn("Node ordering disabled, it works only for p < 4 and uniform order!");
			return;
		}

		if (!mesh.is_conforming())
		{
			logger().warn("Node ordering disabled, not supported for non-conforming meshes!");
			return;
		}

		if (mesh.has_poly())
		{
			logger().warn("Node ordering disabled, not supported for polygonal meshes!");
			return;
		}

		if (mesh.in_ordered_vertices().size() <= 0 || mesh.in_ordered_edges().size() <= 0 || (mesh.is_volume() && mesh.in_ordered_faces().size() <= 0))
		{
			logger().warn("Node ordering disabled, input vertices/edges/faces not computed!");
			return;
		}

		if (!space.mesh_nodes)
		{
			logger().warn("Node ordering disabled, FE space does not expose mesh nodes!");
			return;
		}

		igl::Timer timer;

		logger().trace("Building in-primitive to primitive mapping...");
		timer.start();
		bool ok = build_in_primitive_to_primitive(
			mesh, *space.mesh_nodes,
			mesh.in_ordered_vertices(),
			mesh.in_ordered_edges(),
			mesh.in_ordered_faces(),
			space_in_primitive_to_primitive);
		timer.stop();
		logger().trace("Done (took {}s)", timer.getElapsedTime());

		if (!ok)
		{
			space_in_node_to_node.resize(0);
			space_in_primitive_to_primitive.resize(0);
			return;
		}

		const auto &tmp = space.mesh_nodes->in_ordered_vertices();
		int max_tmp = -1;
		for (auto v : tmp)
			max_tmp = std::max(max_tmp, v);

		// Input vertices that are not FE nodes (unreferenced vertices) map to -1.
		space_in_node_to_node.setConstant(max_tmp + 1, -1);
		for (int i = 0; i < tmp.size(); ++i)
		{
			if (tmp[i] >= 0)
				space_in_node_to_node[tmp[i]] = i;
		}
	}

	void VarForm::assign_discr_orders(
		const json &space_args,
		const mesh::Mesh &mesh,
		Eigen::VectorXi &disc_orders,
		Eigen::VectorXi &disc_ordersq)
	{
		assign_discr_orders(space_args, -1, mesh, disc_orders, disc_ordersq);
	}

	void VarForm::assign_discr_orders(
		const json &space_args,
		const int fe_space_id,
		const mesh::Mesh &mesh,
		Eigen::VectorXi &disc_orders,
		Eigen::VectorXi &disc_ordersq)
	{
		const auto assign_order = [&](const json &order_json, Eigen::VectorXi &orders) {
			orders.resize(mesh.n_elements());

			if (order_json.is_number_integer())
			{
				orders.setConstant(order_json);
			}
			else if (order_json.is_string())
			{
				const Eigen::MatrixXi tmp = resources_.read_int_matrix(order_json.get<std::string>());
				if (tmp.cols() != 1 || tmp.rows() != orders.size())
					log_and_throw_error("The file {} with the discretization orders has size {}x{}, it needs one row with one order for each of the {} elements.",
										order_json.get<std::string>(), tmp.rows(), tmp.cols(), orders.size());
				orders = tmp;
			}
			else if (order_json.is_array())
			{
				orders.setOnes();
				std::map<int, int> body_orders;
				bool has_matching_order = false;
				bool has_default_order = false;
				for (const json &entry : order_json)
				{
					if (entry.contains("fe_space"))
					{
						const int entry_space_id = entry["fe_space"].get<int>();
						if (entry_space_id >= 0 && fe_space_id < 0)
							log_and_throw_error("FE-space-specific discretization orders require an FE space ID.");
						if (entry_space_id >= 0 && entry_space_id != fe_space_id)
							continue;
					}

					has_matching_order = true;
					const int order = entry["order"];
					if (!entry.contains("id") || (entry["id"].is_number_integer() && entry["id"].get<int>() < 0))
					{
						orders.setConstant(order);
						has_default_order = true;
						continue;
					}

					for (const int id : utils::json_as_array<int>(entry["id"]))
					{
						body_orders[id] = order;
						logger().trace("bid {}, discr {}", id, order);
					}
				}

				if (!has_matching_order)
					log_and_throw_error("Missing discretization order for FE space {}.", fe_space_id);

				std::set<int> missing_ids;
				for (int e = 0; e < mesh.n_elements(); ++e)
				{
					const auto order = body_orders.find(mesh.get_body_id(e));
					if (order != body_orders.end())
						orders[e] = order->second;
					else if (!has_default_order)
						missing_ids.insert(mesh.get_body_id(e));
				}
				if (!missing_ids.empty())
					logger().warn("No discretization order for the volume ids {}, they get order 1.", fmt::join(missing_ids, ", "));
			}
			else
			{
				log_and_throw_error("Discretization order must be a number, a path, or an array.");
			}
		};

		assign_order(space_args["discr_order"], disc_orders);

		const json &discr_orderq = space_args["discr_orderq"];
		if (discr_orderq.is_number_integer() && discr_orderq.get<int>() < 0)
			disc_ordersq = disc_orders;
		else
			assign_order(discr_orderq, disc_ordersq);

		int max_prism_order = 0;
		for (int e = 0; e < mesh.n_elements(); ++e)
		{
			if (mesh.is_prism(e))
				max_prism_order = std::max({max_prism_order, disc_orders[e], disc_ordersq[e]});
		}

		if (max_prism_order > 0)
		{
			int n_raised = 0;
			for (int e = 0; e < mesh.n_elements(); ++e)
			{
				if ((mesh.is_simplex(e) || mesh.is_pyramid(e)) && disc_orders[e] < max_prism_order)
				{
					disc_orders[e] = max_prism_order;
					++n_raised;
				}
			}
			if (n_raised > 0)
				logger().warn("The order of {} tetrahedra and pyramids is raised to {}, the highest order of the prisms.", n_raised, max_prism_order);
		}

		logger().info(
			"discretization orders: p=[{}, {}], q=[{}, {}]",
			disc_orders.minCoeff(), disc_orders.maxCoeff(),
			disc_ordersq.minCoeff(), disc_ordersq.maxCoeff());
	}

	void VarForm::save_json(const Eigen::MatrixXd &solution) const
	{
		const std::string out_path = resolve_output_path(args["output"]["json"]);
		if (out_path.empty())
			return;

		std::ofstream file(out_path);
		if (!file.is_open())
		{
			logger().error("Unable to save simulation JSON to {}", out_path);
			return;
		}
		save_json(solution, file);
	}

	void VarForm::set_materials(assembler::Assembler &assembler, const int size) const
	{
		assert(mesh_ != nullptr);
		assembler.set_size(size);

		if (!utils::is_param_valid(args, "materials"))
			return;

		std::vector<int> body_ids(mesh_->n_elements());
		for (int i = 0; i < mesh_->n_elements(); ++i)
			body_ids[i] = mesh_->get_body_id(i);

		assembler.set_materials(body_ids, args["materials"], units, resources_);
	}

	void VarForm::ensure_output_sampler() const
	{
		if (output_sampler_initialized_)
			return;

		const io::OutputSpace space = output_space();
		if (space.mesh)
		{
			output_geometry_.init_sampler(*space.mesh, args["output"]["paraview"]["vismesh_rel_area"]);
			output_geometry_.build_grid(*space.mesh, args["output"]["advanced"]["sol_on_grid"]);
		}
		output_sampler_initialized_ = true;
	}

	io::OutGeometryData::ExportOptions VarForm::export_options(const io::OutputSpace &space) const
	{
		return io::OutGeometryData::ExportOptions(
			args,
			space.mesh->is_linear(),
			space.mesh->has_prism(),
			problem_dimension() == 1);
	}

	io::OutputFieldFunction VarForm::output_field_function(const Eigen::MatrixXd &solution, const io::OutGeometryData::ExportOptions &opts) const
	{
		return [this, &solution, fields = opts.fields](const io::OutputSample &sample) {
			return output_fields(
				sample, solution,
				io::OutputFieldOptions{
					sample.requested_fields.empty() ? fields : sample.requested_fields});
		};
	}

	int VarForm::problem_dimension() const
	{
		if (!problem)
			return 0;
		if (problem->is_scalar())
			return 1;
		return mesh_ ? mesh_->dimension() : 0;
	}

	void VarForm::save_step_state(
		const double t0,
		const double dt,
		const int t,
		const Eigen::MatrixXd &solution,
		const time_integrator::ImplicitTimeIntegrator *time_integrator) const
	{
		const int global_t = output_file_index(t);
		const std::string pattern = args["output"]["checkpoint"]["path"];
		if (pattern.empty())
			return;

		json continuation = args;
		continuation["time"]["t0"] = t0 + dt * t;
		continuation["time"]["time_steps"] = std::max(0, args["time"]["time_steps"].get<int>() - t);
		continuation["time"].erase("tend");
		continuation["input"]["checkpoint"]["path"] = "";
		io::CheckpointMetadata metadata;
		metadata.formulation = name();
		metadata.step = t;
		metadata.time = t0 + dt * t;
		metadata.dt = dt;
		metadata.remaining_steps = continuation["time"]["time_steps"];
		metadata.output_index = global_t;

		io::CheckpointWriter writer(resolve_output_path(fmt::format(pattern, global_t)), continuation, metadata);
		writer.write_mesh("/checkpoint/meshes/active", *mesh_);
		serialize_checkpoint(writer, solution, metadata);
		if (time_integrator)
			time_integrator->serialize_checkpoint(writer, "/checkpoint/state/primary_integrator");
		writer.embed_resources(resources_);
		writer.finalize();
	}

	void VarForm::serialize_checkpoint(
		io::CheckpointWriter &writer,
		const Eigen::MatrixXd &solution,
		const io::CheckpointMetadata &) const
	{
		writer.write_matrix("/checkpoint/state/solution", solution);
	}

	void VarForm::deserialize_checkpoint(const io::CheckpointReader &reader, Eigen::MatrixXd &solution)
	{
		if (reader.metadata().formulation != name())
			log_and_throw_error(
				"Checkpoint formulation '{}' does not match '{}'.",
				reader.metadata().formulation, name());
		if (!reader.exists("/checkpoint/state/solution"))
			log_and_throw_error("Checkpoint is missing formulation-owned solution state.");
		solution = reader.read_matrix("/checkpoint/state/solution");
		output_index_offset_ = reader.metadata().output_index;
	}

	void VarForm::restore_checkpoint_integrator(
		const std::shared_ptr<time_integrator::ImplicitTimeIntegrator> &integrator,
		const std::string &group,
		const double dt,
		const std::string &ordering,
		const FESpace &space,
		const int block_size) const
	{
		if (!checkpoint_reader_)
			return;
		if (!integrator)
			log_and_throw_error("Checkpoint requires integrator state at {}, but no integrator was constructed.", group);
		const auto reorder = [this, &ordering, &space, block_size](Eigen::MatrixXd &value) {
			if (checkpoint_reorder_enabled())
				reorder_checkpoint_block(
					checkpoint_reader_->get(), ordering, space,
					block_size, 0, value);
		};
		integrator->deserialize_checkpoint(checkpoint_reader_->get(), group, dt, reorder);
	}

	void VarForm::write_checkpoint_ordering(
		io::CheckpointWriter &writer,
		const std::string &name,
		const FESpace &space) const
	{
		const Eigen::VectorXi ordering = checkpoint_ordering(space);
		if (ordering.size() == 0)
			return;
		writer.write_int_vector(
			"/checkpoint/state/orderings/" + name,
			std::vector<int>(ordering.data(), ordering.data() + ordering.size()));
	}

	Eigen::VectorXi VarForm::checkpoint_ordering(const FESpace &space) const
	{
		// The obstacle vertices follow the mesh nodes in the order of the obstacle, they are never reordered.
		const int n_nodes = space.n_bases - space.n_obstacle_nodes;
		if (!space.mesh_nodes || space.mesh_nodes->n_nodes() != n_nodes)
			return {};

		std::vector<int> nodes(n_nodes);
		std::iota(nodes.begin(), nodes.end(), 0);
		std::stable_sort(nodes.begin(), nodes.end(), [&space](const int lhs, const int rhs) {
			const RowVectorNd left = space.mesh_nodes->node_position(lhs);
			const RowVectorNd right = space.mesh_nodes->node_position(rhs);
			for (int d = 0; d < left.size(); ++d)
			{
				if (left[d] < right[d])
					return true;
				if (left[d] > right[d])
					return false;
			}
			return lhs < rhs;
		});

		return Eigen::Map<const Eigen::VectorXi>(nodes.data(), nodes.size());
	}

	bool VarForm::checkpoint_reorder_enabled() const
	{
		return args.contains("input") && args["input"].is_object()
			   && args["input"].contains("checkpoint") && args["input"]["checkpoint"].is_object()
			   && args["input"]["checkpoint"].value("reorder", false);
	}

	void VarForm::reorder_checkpoint_block(
		const io::CheckpointReader &reader,
		const std::string &name,
		const FESpace &space,
		const int block_size,
		const int row_offset,
		Eigen::MatrixXd &value) const
	{
		const Eigen::VectorXi current_ordering = checkpoint_ordering(space);
		const std::string path = "/checkpoint/state/orderings/" + name;
		if (!reader.exists(path))
		{
			if (!checkpoint_reorder_enabled() && space.n_obstacle_nodes > 0)
				logger().warn("The checkpoint has no {}: cannot check that the nodes are numbered in the same way.", path);
			else if (checkpoint_reorder_enabled() || current_ordering.size() != 0)
				log_and_throw_error("Checkpoint reordering requires {}.", path);
			return;
		}
		if (block_size <= 0 || current_ordering.size() == 0)
			log_and_throw_error("Checkpoint reordering is unavailable for the {} solution block.", name);

		const std::vector<int> stored_values = reader.read_int_vector(path);
		const Eigen::VectorXi stored_ordering = Eigen::Map<const Eigen::VectorXi>(
			stored_values.data(), stored_values.size());
		if (stored_ordering.size() != current_ordering.size())
			log_and_throw_error(
				"Checkpoint {} ordering has {} nodes; the current space has {}.",
				name, stored_ordering.size(), current_ordering.size());

		const auto validate_permutation = [&name](const Eigen::VectorXi &permutation, const std::string &source) {
			std::vector<bool> seen(permutation.size(), false);
			for (const int index : permutation)
			{
				if (index < 0 || index >= permutation.size() || seen[index])
					log_and_throw_error("{} {} ordering is not a permutation.", source, name);
				seen[index] = true;
			}
		};
		validate_permutation(stored_ordering, "Checkpoint");
		validate_permutation(current_ordering, "Current");
		if (!checkpoint_reorder_enabled())
		{
			if (stored_ordering != current_ordering)
				log_and_throw_error(
					"Checkpoint {} ordering differs from the reconstructed space; enable input.checkpoint.reorder.",
					name);
			return;
		}

		const int rows = current_ordering.size() * block_size;
		if (row_offset < 0 || row_offset + rows > value.rows())
			log_and_throw_error("Checkpoint {} solution block has invalid dimensions.", name);
		const Eigen::MatrixXd input_order = utils::unreorder_matrix(
			value.middleRows(row_offset, rows), stored_ordering, -1, block_size);
		value.middleRows(row_offset, rows) = utils::reorder_matrix(
			input_order, current_ordering, -1, block_size);
	}

	void VarForm::validate_checkpoint_solution(
		const Eigen::MatrixXd &solution,
		const int expected_rows) const
	{
		if (solution.rows() != expected_rows || solution.cols() != 1)
			log_and_throw_error(
				"Checkpoint solution for {} has dimensions {} x {}; expected {} x 1.",
				name(), solution.rows(), solution.cols(), expected_rows);
	}

	void VarForm::save_timestep(const double time, const int t, const double t0, const double dt, const Eigen::MatrixXd &solution) const
	{
		if (output_writer_ && output_writer_->asynchronous())
		{
			if (!should_save_timestep(t))
				return;
			const io::OutputSpace current_space = output_space();
			const int global_t = output_file_index(t);
			const int skip_frame = args["output"]["paraview"]["skip_frame"].get<int>();
			ensure_output_sampler();
			const std::string step_name = args["output"]["advanced"]["timestep_prefix"];
			const std::string vtu_path = resolve_output_path(fmt::format(step_name + "{:d}.vtu", global_t));
			const std::string vtm_path = resolve_output_path(fmt::format(step_name + "{:d}.vtm", global_t));
			const std::string pvd_path = resolve_output_path(args["output"]["paraview"]["file_name"]);
			const double first_time = first_output_time(t0, dt);
			const auto opts = export_options(current_space);
			output_writer_->enqueue([&, current_space, opts, global_t, first_time, skip_frame, step_name, vtu_path, vtm_path, pvd_path] {
				auto space = current_space;
				auto obstacle = space.obstacle ? std::make_shared<mesh::Obstacle>(*space.obstacle) : nullptr;
				space.obstacle = obstacle.get();
				// Python-backed fields cannot acquire the GIL on the worker while
				// its caller holds it and waits for the queue. Prepare owned arrays
				// here in that case; their file writes still run asynchronously.
				io::OutputFieldFunction fields;
				if (!utils::python_gil_held())
					fields = snapshot_output_fields(solution, opts, space, time, dt);
				io::OutGeometryData::WriteJobs writes;
				auto vtm = std::make_shared<paraviewo::VTMWriter>(time);
				if (!fields)
					output_geometry_.save_vtu(vtu_path, space, output_field_function(solution, opts), time, dt, opts, *vtm, "", &writes);
				return [this, space, obstacle, fields = std::move(fields), writes = std::move(writes), vtm = std::move(vtm),
						time, dt, first_time, opts, global_t, skip_frame, step_name, vtu_path, vtm_path, pvd_path]() mutable {
					if (fields)
						output_geometry_.save_vtu(vtu_path, space, fields, time, dt, opts, *vtm, "");
					else
						for (const auto &write : writes)
							write();
					vtm->save(vtm_path);
					if (!pvd_path.empty())
						output_geometry_.save_pvd(pvd_path, [step_name](int i) { return fmt::format(step_name + "{:d}.vtm", i); }, global_t, first_time, dt, skip_frame);
				};
			});
			return;
		}
		paraviewo::VTMWriter vtm(time);
		if (!save_timestep_to_vtm(time, t, dt, solution, vtm, ""))
			return;

		const int global_t = output_file_index(t);
		const std::string step_name = args["output"]["advanced"]["timestep_prefix"];
		vtm.save(resolve_output_path(fmt::format(step_name + "{:d}.vtm", global_t)));

		output_geometry_.save_pvd(
			resolve_output_path(args["output"]["paraview"]["file_name"]),
			[step_name](int i) { return fmt::format(step_name + "{:d}.vtm", i); },
			global_t, first_output_time(t0, dt), dt, args["output"]["paraview"]["skip_frame"].get<int>());
	}

	void VarForm::flush_output() const
	{
		if (output_writer_)
			output_writer_->flush();
	}

	bool VarForm::should_save_timestep(const int step) const
	{
		return args["output"]["advanced"]["save_time_sequence"].get<bool>()
			   && output_file_index(step) % args["output"]["paraview"]["skip_frame"].get<int>() == 0
			   && output_space().mesh != nullptr;
	}

	bool VarForm::save_timestep_to_vtm(
		const double time, const int t, const double dt,
		const Eigen::MatrixXd &solution, paraviewo::VTMWriter &vtm,
		const std::string &block_prefix, io::OutGeometryData::WriteJobs *writes) const
	{
		if (!should_save_timestep(t))
			return false;
		const io::OutputSpace space = output_space();
		const int global_t = output_file_index(t);

		ensure_output_sampler();
		logger().trace("Saving VTU...");
		const std::string step_name = args["output"]["advanced"]["timestep_prefix"];
		const auto opts = export_options(space);
		output_geometry_.save_vtu(
			resolve_output_path(fmt::format(step_name + "{:d}.vtu", global_t)),
			space, output_field_function(solution, opts), time, dt,
			opts, vtm, block_prefix, writes);
		return true;
	}

	void VarForm::save_subsolve(const int i, const int step, const Eigen::MatrixXd &solution) const
	{
		const io::OutputSpace space = output_space();
		if (!space.mesh || !args["output"]["advanced"]["save_solve_sequence_debug"].get<bool>())
			return;

		const bool has_time = args.contains("time") && !args["time"].is_null();
		double time = 1, dt = 1; // static problems are solved at time 1
		if (has_time)
		{
			dt = args["time"]["dt"];
			time = args["time"]["t0"].get<double>() + step * dt;
		}

		ensure_output_sampler();
		const auto opts = export_options(space);
		output_geometry_.save_vtu(
			resolve_output_path(fmt::format("solve_{:d}.vtu", i)),
			space, output_field_function(solution, opts), time, dt,
			opts);
	}

	void VarForm::export_nodal_data(const FESpace &space, const int value_dim, const Eigen::MatrixXd &solution, const bool reorder) const
	{
		const std::string solution_path = resolve_output_path(args["output"]["data"]["solution"]);
		const std::string nodes_path = resolve_output_path(args["output"]["data"]["nodes"]);

		Eigen::VectorXi input_to_node; // node of every input vertex, -1 without node
		if (reorder && !(solution_path.empty() && nodes_path.empty()))
		{
			const Eigen::VectorXi &map = space.space_in_node_to_node;
			if (map.size() == 0)
				logger().warn("The order of the input vertices is not available for this space, the solution and the nodes are written in the order of polyfem.");
			else
			{
				// The map ends with the last vertex that has a node.
				input_to_node.setConstant(std::max<int>(map.size(), mesh_->n_vertices()), -1);
				input_to_node.head(map.size()) = map;
			}
		}

		if (!solution_path.empty())
		{
			const Eigen::MatrixXd primary = solution.topRows(std::min<int>(solution.rows(), space.n_bases * value_dim));
			if (input_to_node.size() > 0)
				io::write_matrix(solution_path, utils::unreorder_matrix(utils::unflatten(primary, value_dim), input_to_node, input_to_node.size()));
			else
				io::write_matrix(solution_path, primary);
		}

		if (!nodes_path.empty())
		{
			Eigen::MatrixXd nodes = Eigen::MatrixXd::Zero(space.n_bases, mesh_->dimension());
			for (const basis::ElementBases &element_bases : space.basis_list())
				for (const basis::Basis &basis : element_bases.bases)
					for (const auto &global : basis.global())
						nodes.row(global.index) = global.node;
			if (input_to_node.size() > 0)
				nodes = utils::unreorder_matrix(nodes, input_to_node, input_to_node.size());
			io::write_matrix(nodes_path, nodes);
		}
	}

	void VarForm::notify_time_step(const int t, const int time_steps, const double t0, const double dt) const
	{
		if (time_callback)
			time_callback(t, time_steps, t0 + dt * t, t0 + dt * time_steps);
	}

	int VarForm::output_file_index(const int t) const
	{
		return t + output_index_offset_;
	}

	double VarForm::first_output_time(const double t0, const double dt) const
	{
		return t0 - output_index_offset_ * dt;
	}

	std::string VarForm::resolve_output_path(const std::string &path) const
	{
		if (output_path.empty() || path.empty() || std::filesystem::path(path).is_absolute())
		{
			return path;
		}
		return std::filesystem::weakly_canonical(std::filesystem::path(output_path) / path).string();
	}

	double VarForm::mass_time(const assembler::Density &density, const bool has_inertia) const
	{
		if (!problem->is_time_dependent() || !args.contains("/time/t0"_json_pointer))
			return 1;

		const double t0 = args["time"]["t0"];
		if (!has_inertia || !density.is_time_dependent())
			return t0;

		const auto check = [&](const int element, const double t) {
			for (int i = 0; i < mesh_->n_cell_vertices(element); ++i)
			{
				const RowVectorNd point = mesh_->point(mesh_->element_vertex(element, i));
				const double initial = density(point, point, t0, element);
				if (std::abs(density(point, point, t, element) - initial) > 1e-12 * std::abs(initial))
					log_and_throw_error(
						"The density or the heat capacity of the body {} changes with time, but the inertia is only implemented for values that are constant in time.",
						mesh_->get_body_id(element));
			}
		};

		const double dt = args["time"]["dt"];
		const int time_steps = args["time"]["time_steps"];
		std::set<int> bodies;
		for (int e = 0; e < mesh_->n_elements(); ++e)
		{
			if (bodies.insert(mesh_->get_body_id(e)).second)
				for (int step = 1; step < time_steps; ++step)
					check(e, t0 + step * dt);
			check(e, t0 + time_steps * dt);
		}
		return t0;
	}

	void VarForm::rebuild_node_positions(
		const std::vector<basis::ElementBases> &bases,
		const std::vector<int> &node_ids,
		std::vector<RowVectorNd> &positions)
	{
		positions.assign(node_ids.size(), RowVectorNd());

		std::unordered_map<int, std::vector<int>> entries; // of every node in node_ids
		for (int n = 0; n < int(node_ids.size()); ++n)
			entries[node_ids[n]].push_back(n);

		for (const auto &bs : bases)
			for (const auto &b : bs.bases)
				for (const auto &lg : b.global())
				{
					const auto it = entries.find(lg.index);
					if (it == entries.end())
						continue;
					for (const int n : it->second)
						positions[n] = lg.node;
					entries.erase(it);
				}
		assert(entries.empty());
	}
} // namespace polyfem::varform
