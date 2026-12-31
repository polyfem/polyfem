////////////////////////////////////////////////////////////////////////////////

#include <polyfem/State.hpp>
#include "SmallScene.hpp"
#include "VarFormTestAccess.hpp"

#include <polyfem/assembler/Mass.hpp>
#include <polyfem/assembler/ViscousDamping.hpp>
#include <polyfem/assembler/FixedCorotational.hpp>

#include <polyfem/solver/forms/lagrangian/BCLagrangianForm.hpp>
#include <polyfem/solver/forms/BodyForm.hpp>
#include <polyfem/solver/forms/BarrierContactForm.hpp>
#include <polyfem/solver/forms/GCPContactForm.hpp>
#include <polyfem/solver/forms/ElasticForm.hpp>
#include <polyfem/solver/forms/PressureForm.hpp>
#include <polyfem/solver/forms/FrictionForm.hpp>
#include <polyfem/solver/forms/ESPContactForm.hpp>
#include <polyfem/solver/forms/InertiaForm.hpp>
#include <polyfem/solver/forms/InversionBarrierForm.hpp>
#include <polyfem/solver/forms/L2ProjectionForm.hpp>
#include <polyfem/solver/forms/LaggedRegForm.hpp>
#include <polyfem/solver/forms/RayleighDampingForm.hpp>
#include <polyfem/optimization/forms/AMIPSForm.hpp>

#include <polyfem/time_integrator/ImplicitEuler.hpp>

#include <finitediff.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <iostream>
#include <memory>
////////////////////////////////////////////////////////////////////////////////

using namespace polyfem;
using namespace polyfem::solver;
using namespace polyfem::time_integrator;
using namespace polyfem::assembler;

namespace
{
	struct ElasticFormFixture
	{
		State state;
		std::shared_ptr<varform::ElasticVarForm> formulation;
		test::ElasticFormDebugData data;
		ipc::CollisionMesh collision_mesh;

		explicit ElasticFormFixture(const json &args)
			: formulation(prepare_form(state, args)),
			  data(test::VarFormTestAccess::elastic_form_data(*formulation))
		{
			test::VarFormTestAccess::build_collision_mesh(*formulation, collision_mesh);
		}

	private:
		static std::shared_ptr<varform::ElasticVarForm> prepare_form(State &state, const json &args)
		{
			state.init(args, true);
			state.set_max_threads(1);
			state.load_mesh();
			auto form = std::dynamic_pointer_cast<varform::ElasticVarForm>(state.variational_formulation);
			if (!form)
				throw std::runtime_error("Form derivative fixture requires an elastic VarForm.");
			test::VarFormTestAccess::prepare(*form);
			return form;
		}
	};

	std::shared_ptr<ElasticFormFixture> get_fixture(int dim, const std::string &material_type = "NeoHookean", const bool cavity = false)
	{
		const std::string path = POLYFEM_DATA_DIR;

		json material;
		if (material_type == "NeoHookean")
		{
			material = R"(
			{
				"type": "NeoHookean",
				"E": 20000,
				"nu": 0.3,
				"rho": 1000,
				"phi": 1,
				"psi": 1
			}
			)"_json;
		}
		else if (material_type == "MooneyRivlin3ParamSymbolic")
		{
			material = R"(
			{
				"type": "MooneyRivlin3ParamSymbolic",
				"c1": 1e5,
				"c2": 1e3,
				"c3": 1e3,
				"d1": 1e5,
				"rho": 1000
			}
			)"_json;
		}
		else
			assert(false);

		json in_args = R"(
		{
			"time": {
				"dt": 0.001,
				"tend": 1.0
			},

			"output": {
				"log": {
					"level": "warning"
				}
			}

		})"_json;
		in_args["materials"] = material;
		if (dim == 2)
		{
			in_args["geometry"] = R"([{
				"enabled": true,
				"surface_selection": 7
			}])"_json;
			in_args["geometry"][0]["mesh"] = path + "/contact/meshes/2D/simple/circle/circle36.obj";
			in_args["boundary_conditions"] = R"({
				"dirichlet_boundary": [{
					"id": "all",
					"value": [0, 0]
				}],
				"rhs": [10, 10]
			})"_json;
		}
		else
		{
			in_args["geometry"] = R"([{
				"transformation": {
					"scale": [0.1, 1, 1]
				},
				"surface_selection": [
					{
						"id": 1,
						"axis": "z",
						"position": 0.8,
						"relative": true
					},
					{
						"id": 2,
						"axis": "-z",
						"position": 0.2,
						"relative": true
					},
					{
						"id": 3,
						"box": [[0, 0, 0.2], [1, 1, 0.8]],
						"relative": true
					}
				],
				"n_refs": 1
			}])"_json;
			in_args["geometry"][0]["mesh"] = path + "/contact/meshes/3D/simple/bar/bar-6.msh";
			in_args["boundary_conditions"] = R"({
				"neumann_boundary": [{
					"id": 1,
					"value": [1000, 1000, 1000]
				}],
				"pressure_boundary": [{
					"id": 1,
					"value": -2000
				},
				{
					"id": 2,
					"value": -2000
				},
				{
					"id": 3,
					"value": -2000
				}],
				"rhs": [0, 0, 0]
			})"_json;
		}

		if (cavity)
		{
			assert(dim == 2);
			in_args["geometry"][0]["mesh"] = path + "/contact/meshes/2D/simple/annulus/annulus.msh";
			in_args["geometry"][0]["surface_selection"] = {{{"id", 7}, {"center", {0, 0}}, {"radius", 0.51}}};
			in_args["boundary_conditions"].erase("dirichlet_boundary");
			in_args["boundary_conditions"]["pressure_cavity"] = {{{"id", 7}, {"value", -1000}}};
		}

		return std::make_shared<ElasticFormFixture>(in_args);
	}

	constexpr double CONTACT_DHAT = 0.1;

	/// Two coarse bodies on top of each other at a distance between 0.4 and 0.8 dhat, so contact and
	/// friction are active. The upper body is turned a little: no facing edges are parallel.
	std::shared_ptr<ElasticFormFixture> get_contact_fixture(const int dim)
	{
		const auto place_on_top = [dim](const Eigen::Vector3d &p) -> Eigen::Vector3d {
			constexpr double tilt = 0.03;
			Eigen::Vector3d q;
			if (dim == 2)
				q = Eigen::AngleAxisd(tilt, Eigen::Vector3d::UnitZ()) * p + Eigen::Vector3d(0.3, 1.0, 0.0);
			else
				q = Eigen::AngleAxisd(tilt, Eigen::Vector3d::UnitX()) * (Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ()) * p)
					+ Eigen::Vector3d(0.3, 0.2, 1.0);
			q[dim - 1] += 0.4 * CONTACT_DHAT;
			return q;
		};

		const test::Cell cell = dim == 2 ? test::Cell::Triangle : test::Cell::Tet;
		const int n = dim == 2 ? 2 : 1;
		const test::TempDirectory directory;
		json args;
		args["geometry"] = {{{"mesh", directory.write("bottom.msh", test::grid_mesh(cell, n))}},
							{{"mesh", directory.write("top.msh", test::grid_mesh(cell, n, place_on_top))}}};
		args["materials"] = {{"type", "NeoHookean"}, {"E", 20000}, {"nu", 0.3}, {"rho", 1000}};
		args["time"] = {{"dt", 0.001}, {"tend", 1.0}};
		args["contact"] = {{"enabled", true}, {"dhat", CONTACT_DHAT}};
		args["output"]["log"]["level"] = "warning";
		return std::make_shared<ElasticFormFixture>(args);
	}

	/// Compares the derivatives with central differences. The entries of the Hessian of a contact form
	/// differ by many orders of magnitude, so the errors are measured in the norm.
	/// @param zero_hessian_length  if positive, the Hessian can be zero: its error is compared with the
	///                             gradient divided by this length
	void check_contact_derivatives(
		Form &form, const Eigen::VectorXd &x, const double step, const double zero_hessian_length = 0)
	{
		constexpr double tol = 1e-5;

		// Like the nonlinear solver, update the collisions at every new point.
		const auto value = [&form](const Eigen::VectorXd &y) -> double {
			form.solution_changed(y);
			return form.value(y);
		};
		const auto gradient = [&form](const Eigen::VectorXd &y) -> Eigen::VectorXd {
			form.solution_changed(y);
			Eigen::VectorXd grad;
			form.first_derivative(y, grad);
			return grad;
		};

		const Eigen::VectorXd grad = gradient(x);
		StiffnessMatrix hess;
		form.second_derivative(x, hess);
		// Without active contacts everything is zero and the comparison means nothing.
		REQUIRE(grad.norm() > 0);
		double hess_norm = hess.norm();
		if (zero_hessian_length > 0)
			hess_norm = std::max(hess_norm, grad.norm() / zero_hessian_length);
		else
			REQUIRE(hess_norm > 0);

		Eigen::VectorXd fgrad;
		fd::finite_gradient(x, value, fgrad, fd::AccuracyOrder::SECOND, step);
		CHECK((grad - fgrad).norm() <= tol * grad.norm());

		Eigen::MatrixXd fhess;
		fd::finite_jacobian(x, gradient, fhess, fd::AccuracyOrder::SECOND, step);
		CHECK((Eigen::MatrixXd(hess) - fhess).norm() <= tol * hess_norm);
	}

	void test_contact_form(ContactForm &form, const ElasticFormFixture &fixture)
	{
		const int ndof = fixture.data.space.ndof();
		form.init(Eigen::VectorXd::Zero(ndof));
		// Not at x = 0: the right angles of the grid put closest points exactly at the end of an edge,
		// where the second derivative jumps.
		for (int trial = 0; trial < 5; ++trial)
		{
			CAPTURE(trial);
			check_contact_derivatives(form, Eigen::VectorXd::Random(ndof) / 100, /*step=*/1e-7);
		}
	}

	void test_friction_form(FrictionForm &form, const ElasticFormFixture &fixture)
	{
		const int ndof = fixture.data.space.ndof();
		form.init_lagging(Eigen::VectorXd::Random(ndof) / 100);
		if (form.mu() == 0)
		{
			CHECK(form.value(Eigen::VectorXd::Random(ndof) / 100) == 0);
			return;
		}
		// Tangential velocities below and above epsv: static and dynamic friction.
		for (const double velocity : {0.1 * form.epsv(), 10 * form.epsv()})
			for (int trial = 0; trial < 3; ++trial)
			{
				CAPTURE(velocity, trial);
				const double scale = velocity / form.dv_dx();
				// In 2D there is one tangential direction, so the force of dynamic friction is constant.
				const bool constant_force = !fixture.data.mesh.is_volume() && velocity > form.epsv();
				check_contact_derivatives(
					form, scale * Eigen::VectorXd::Random(ndof), /*step=*/1e-4 * scale, constant_force ? scale : 0);
			}
	}
} // namespace

template <typename Form>
void test_form(Form &form, const ElasticFormFixture &fixture, double step = 1e-8, double tol = 1e-4, const int n_rand = 10)
{
	Eigen::VectorXd x = Eigen::VectorXd::Zero(fixture.data.space.ndof());

	form.init(x);
	form.init_lagging(x);

	for (int rand = 0; rand < n_rand; ++rand)
	{
		// Test gradient with finite differences
		{
			Eigen::VectorXd grad;
			form.first_derivative(x, grad);

			Eigen::VectorXd fgrad;
			fd::finite_gradient(
				x, [&form](const Eigen::VectorXd &x) -> double { return form.value(x); }, fgrad,
				fd::AccuracyOrder::SECOND, step);

			if (!fd::compare_gradient(grad, fgrad))
			{
				logger().debug("Gradient mismatch");
				logger().debug("Gradient: {}", grad.transpose());
				logger().debug("Finite gradient: {}", fgrad.transpose());
			}

			CHECK(fd::compare_gradient(grad, fgrad, tol));
		}

		// Test hessian with finite differences
		{
			StiffnessMatrix hess;
			form.second_derivative(x, hess);

			Eigen::MatrixXd fhess;
			fd::finite_jacobian(
				x,
				[&form](const Eigen::VectorXd &x) -> Eigen::VectorXd {
					Eigen::VectorXd grad;
					form.first_derivative(x, grad);
					return grad;
				},
				fhess,
				fd::AccuracyOrder::SECOND, step);

			if (!fd::compare_hessian(Eigen::MatrixXd(hess), fhess))
			{
				logger().debug("Hessian mismatch");
				logger().debug("Hessian: {}", hess);
				logger().debug("Finite hessian: {}", fhess);
			}

			CHECK(fd::compare_hessian(Eigen::MatrixXd(hess), fhess, tol));
		}

		x.setRandom();
		x /= 100;
	}
}

TEST_CASE("body form derivatives 3d", "[form][form_derivatives][body_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);
	const auto rhs_assembler_ptr = fixture->data.rhs_assembler;
	const int ndof = fixture->data.space.n_bases * fixture->data.mesh.dimension();

	BodyForm form(ndof, /*n_pressure_bases=*/0,
				  fixture->data.boundary.boundary_nodes,
				  fixture->data.boundary.local_boundary,
				  fixture->data.boundary.local_neumann_boundary,
				  fixture->data.boundary_samples,
				  fixture->data.rhs,
				  *rhs_assembler_ptr,
				  fixture->data.mass_assembler.density(),
				  false, fixture->data.problem.is_time_dependent());
	Eigen::VectorXd x_prev;
	x_prev.setRandom(ndof);
	x_prev /= 100.;
	form.update_quantities(fixture->state.args["time"]["t0"].get<double>() + 5 * fixture->state.args["time"]["dt"].get<double>(), x_prev);

	test_form(form, *fixture);
}

TEST_CASE("body form derivatives", "[form][form_derivatives][body_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);
	const auto rhs_assembler_ptr = fixture->data.rhs_assembler;
	const int ndof = fixture->data.space.n_bases * fixture->data.mesh.dimension();

	BodyForm form(ndof, /*n_pressure_bases=*/0,
				  fixture->data.boundary.boundary_nodes,
				  fixture->data.boundary.local_boundary,
				  fixture->data.boundary.local_neumann_boundary,
				  fixture->data.boundary_samples,
				  fixture->data.rhs,
				  *rhs_assembler_ptr,
				  fixture->data.mass_assembler.density(),
				  false, fixture->data.problem.is_time_dependent());

	Eigen::VectorXd x_prev;
	x_prev.setRandom(fixture->data.space.n_bases * dim);
	x_prev /= 100.;
	form.update_quantities(fixture->state.args["time"]["t0"].get<double>() + 5 * fixture->state.args["time"]["dt"].get<double>(), x_prev);

	test_form(form, *fixture);
}

TEST_CASE("cached body energy matches quadrature", "[form][body_form][energy]")
{
	const int dim = GENERATE(2, 3);
	const int order = GENERATE(1, 2);
	const bool transient = GENERATE(false, true);
	const bool mixed = GENERATE(false, true);
	const int volume_dependence = GENERATE(0, 1, 2);
	const bool constant_volume = volume_dependence == 0;
	const bool time_dependent_volume = volume_dependence == 2;
	const int load = GENERATE(0, 1, 2, 3, 4);
	CAPTURE(dim, order, transient, mixed, volume_dependence, load);
	json args;
	args["geometry"][0] = {{"mesh", ""}, {"surface_selection", 7}};
	args["space"]["discr_order"] = order;
	args["materials"] = {{"type", "NeoHookean"}, {"E", 1000}, {"nu", 0.3}, {"rho", "1000*(1+0.1*x+0.2*t)"}};
	if (constant_volume)
		args["materials"]["rho"] = 1000;
	else if (!time_dependent_volume)
		args["materials"]["rho"] = "1000*(1+0.1*x)";
	args["contact"]["enabled"] = false;
	args["output"]["log"]["quiet"] = true;
	args["output"]["log"]["level"] = "error";
	if (transient)
		args["time"] = {{"dt", 0.1}, {"tend", 1.0}, {"quasistatic", time_dependent_volume}}; // no inertia with a changing density
	json rhs = json::array(), traction = json::array();
	for (int d = 0; d < dim; ++d)
	{
		rhs.push_back(load == 4 ? json(0) : constant_volume ? json(d + 1)
															: json(std::to_string(d + 1) + "+x+2*y" + (time_dependent_volume ? "+t" : "")));
		traction.push_back(std::to_string(10 * (d + 1)) + "+x-t");
	}
	args["boundary_conditions"]["rhs"] = rhs;
	if (load == 1)
		args["boundary_conditions"]["neumann_boundary"] = json::array({{{"id", 7}, {"value", traction}}});
	if (load == 2)
		args["boundary_conditions"]["normal_aligned_neumann_boundary"] = json::array({{{"id", 7}, {"value", "10+x+t"}}});
	if (load == 3)
		args["boundary_conditions"]["nodal_neumann_boundary"] = json::array({{{"id", 17}, {"value", traction}}});
	State state;
	state.init(args, true);
	state.set_max_threads(1);
	Eigen::MatrixXd vertices = Eigen::MatrixXd::Zero(dim + 1, dim);
	vertices.bottomRows(dim).setIdentity();
	Eigen::MatrixXi elements(1, dim + 1);
	for (int i = 0; i <= dim; ++i)
		elements(i) = i;
	state.set_mesh(vertices, elements);
	auto &formulation = dynamic_cast<varform::ElasticVarForm &>(*state.variational_formulation);
	auto &mesh = const_cast<mesh::Mesh &>(test::VarFormTestAccess::mesh(formulation));
	mesh.set_boundary_ids(std::vector<int>(mesh.n_boundary_elements(), 7));
	mesh.compute_node_ids([](const size_t node, const RowVectorNd &, bool) { return int(node) + 17; });
	test::VarFormTestAccess::prepare(formulation);
	const auto data = test::VarFormTestAccess::elastic_form_data(formulation);
	CHECK(data.rhs_assembler->is_rhs_time_dependent(data.mass_assembler.density()) == time_dependent_volume);
	if (transient)
	{
		// A distinct supplied RHS proves the flag controls reuse, rather than
		// only checking equal numbers from a redundant assembly.
		const Eigen::MatrixXd supplied_rhs = data.rhs.array() + 1234;
		Eigen::MatrixXd actual, expected;
		data.rhs_assembler->compute_energy_grad(data.boundary.local_boundary, data.boundary.boundary_nodes,
												data.mass_assembler.density(), data.boundary_samples, data.boundary.local_neumann_boundary,
												supplied_rhs, 0.2, actual);
		if (!time_dependent_volume)
			expected = supplied_rhs;
		else
		{
			data.rhs_assembler->assemble(data.mass_assembler.density(), expected, 0.2);
			expected *= -1;
		}
		CHECK(actual.isApprox(expected, 1e-12));
	}
	if (load == 1 || load == 2)
		REQUIRE_FALSE(data.boundary.local_neumann_boundary.empty());
	if (load == 3)
		REQUIRE_FALSE(data.boundary.neumann_nodes.empty());
	const int n_pressure = mixed ? 3 : 0;
	const int ndof = data.space.n_bases * dim + n_pressure;
	BodyForm form(ndof, n_pressure, data.boundary.boundary_nodes, data.boundary.local_boundary,
				  data.boundary.local_neumann_boundary, data.boundary_samples, data.rhs,
				  *data.rhs_assembler, data.mass_assembler.density(), mixed, transient);
	for (const double t : {0.0, 0.2, 0.7})
	{
		CAPTURE(t);
		Eigen::VectorXd previous(ndof);
		for (int i = 0; i < ndof; ++i)
			previous(i) = 0.02 * std::sin(i + t);
		form.update_quantities(t, previous);
		for (int trial = 0; trial < 3; ++trial)
		{
			CAPTURE(trial);
			Eigen::VectorXd x(ndof);
			for (int i = 0; i < ndof; ++i)
				x(i) = trial == 0 ? 0 : 0.1 * trial * std::cos(i + 0.3);
			const double reference = data.rhs_assembler->compute_energy(x, previous,
																		data.boundary.local_neumann_boundary, data.mass_assembler.density(), data.boundary_samples, t);
			CHECK(std::abs(form.value(x) - reference) <= 1e-11 * std::max(1.0, std::abs(reference)));
			// The energy is linear.
			Eigen::VectorXd gradient;
			form.first_derivative(x, gradient);
			CHECK(std::abs(gradient.dot(x) - reference) <= 1e-11 * std::max(1.0, std::abs(reference)));
		}
	}
}

TEST_CASE("cached body energy excludes obstacle and pressure entries", "[form][body_form][energy]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);
	const auto &data = fixture->data;
	const io::FileSystemIO resources(".");
	mesh::Obstacle obstacle;
	json displacement = json::array();
	for (int d = 0; d < dim; ++d)
		displacement.push_back("1+t");
	obstacle.append_mesh(Eigen::MatrixXd::Constant(1, dim, 2), Eigen::VectorXi::Zero(1),
						 Eigen::MatrixXi(0, 2), Eigen::MatrixXi(0, 3), {{"value", displacement}}, resources);
	RhsAssembler rhs(data.assembler, data.mesh, data.space.mesh_nodes.get(), &obstacle,
					 data.boundary.dirichlet_nodes, data.boundary.neumann_nodes,
					 data.boundary.dirichlet_nodes_position, data.boundary.neumann_nodes_position,
					 data.space.n_bases + 1, dim, data.bases, data.space.geometry_basis_list(), data.mass_assembly_cache,
					 data.problem, resources, "sample", fixture->state.args["solver"]["linear"]);
	const int physical_ndof = data.space.n_bases * dim;
	Eigen::MatrixXd loads = Eigen::MatrixXd::Zero(physical_ndof + dim + 3, 1);
	loads.topRows(physical_ndof) = data.rhs;
	loads.bottomRows(dim + 3).setConstant(42);
	Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(loads.rows(), 0.1, 0.3);
	const double expected = -x.head(physical_ndof).dot(data.rhs.col(0));
	CHECK(rhs.compute_energy_from_rhs(x, loads) == expected);
	x.tail(dim + 3).setConstant(100);
	CHECK(rhs.compute_energy_from_rhs(x, loads) == expected);
}

TEST_CASE("barrier contact form derivatives", "[form][form_derivatives][contact_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_contact_fixture(dim);

	const double dhat = CONTACT_DHAT;
	const bool use_adaptive_barrier_stiffness = true; // GENERATE(true, false);
	const bool use_convergent_formulation = GENERATE(true, false);
	const double barrier_stiffness = 1e7;
	const bool is_time_dependent = GENERATE(true, false);
	const ipc::BroadPhaseMethod broad_phase_method = ipc::BroadPhaseMethod::HASH_GRID;
	const double ccd_tolerance = 1e-6;
	const int ccd_max_iterations = static_cast<int>(1e6);
	const double dt = 1e-3;

	BarrierContactForm form(
		fixture->collision_mesh, dhat, fixture->data.average_mass,
		use_convergent_formulation, use_convergent_formulation, use_convergent_formulation,
		use_adaptive_barrier_stiffness, is_time_dependent, false, broad_phase_method,
		ccd_tolerance, ccd_max_iterations, /*dhat_epsilon_scale=*/1e-7);
	form.set_barrier_stiffness(barrier_stiffness);

	test_contact_form(form, *fixture);
}

TEST_CASE("ESP contact form derivatives", "[form][form_derivatives][contact_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_contact_fixture(dim);

	const double dhat = CONTACT_DHAT;
	const double barrier_stiffness = 1e7;
	const bool is_time_dependent = GENERATE(true, false);
	const bool use_adaptive_barrier_stiffness = false;
	const ipc::BroadPhaseMethod broad_phase_method = ipc::BroadPhaseMethod::HASH_GRID;
	const double ccd_tolerance = 1e-6;
	const int ccd_max_iterations = static_cast<int>(1e6);
	// Order 1 is vertex quadrature; a higher order exercises the fixed rule on
	// the reference element, which is the part that differs from IPC.
	const int quadrature_order = GENERATE(1, 5);
	const bool area_weights = GENERATE(true, false);
	const json esp_params = json::object(
		{{"quadrature_order", quadrature_order},
		 {"dbar_factor", 1.0},
		 {"normalize_weights", false},
		 {"area_weights", area_weights}});

	ESPContactForm form(
		fixture->collision_mesh, dhat, fixture->data.average_mass, esp_params,
		/*skip_obstacles=*/false, /*barrier=*/nullptr, /*use_adaptive_dhat=*/false,
		use_adaptive_barrier_stiffness, is_time_dependent, false, broad_phase_method,
		ccd_tolerance, ccd_max_iterations, /*dhat_epsilon_scale=*/1e-7);
	form.set_barrier_stiffness(barrier_stiffness);

	CAPTURE(dim, quadrature_order, area_weights, is_time_dependent);

	test_contact_form(form, *fixture);
}

TEST_CASE("smooth contact form derivatives", "[form][form_derivatives][contact_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_contact_fixture(dim);

	const double dhat = CONTACT_DHAT;
	const double alpha = 0.2;
	const double r = 1;
	const double barrier_stiffness = 1e7;
	const bool is_time_dependent = true;
	const bool use_adaptive_barrier_stiffness = false;
	const ipc::BroadPhaseMethod broad_phase_method = ipc::BroadPhaseMethod::HASH_GRID;
	const double ccd_tolerance = 1e-6;
	const int ccd_max_iterations = static_cast<int>(1e6);
	const double a = 0;
	const json contact_args = json::object({{"a", a}, {"alpha_t", alpha}, {"alpha_n", 0.1}, {"beta_t", 0}, {"beta_n", 0}, {"dhat", dhat}, {"use_adaptive_dhat", false}, {"min_distance_ratio", 0.5}});

	GCPContactForm form(
		fixture->collision_mesh, dhat, fixture->data.average_mass, contact_args["alpha_t"], contact_args["alpha_n"], contact_args["use_adaptive_dhat"], contact_args["min_distance_ratio"],
		use_adaptive_barrier_stiffness, is_time_dependent, false, broad_phase_method,
		ccd_tolerance, ccd_max_iterations, /*dhat_epsilon_scale=*/1e-7);

	test_contact_form(form, *fixture);
}

TEST_CASE("elastic form derivatives", "[form][form_derivatives][elastic_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim, GENERATE("NeoHookean", "MooneyRivlin3ParamSymbolic"));
	ElasticForm form(
		fixture->data.space.n_bases,
		fixture->data.bases,
		fixture->data.space.geometry_basis_list(),
		fixture->data.assembler,
		fixture->data.assembly_cache,
		0,
		fixture->state.args["time"]["dt"],
		fixture->data.mesh.is_volume());
	test_form(form, *fixture, 1e-7);
}

TEST_CASE("pressure form derivatives", "[form][form_derivatives][pressure_form]")
{
	const int dim = GENERATE(2, 3);
	const bool is_time_dependent = GENERATE(true);
	const auto fixture = get_fixture(dim);
	const auto pressure_assembler = test::VarFormTestAccess::build_pressure_assembler(*fixture->formulation);
	PressureForm form(
		fixture->data.space.n_bases,
		fixture->data.boundary.local_pressure_boundary,
		fixture->data.boundary.local_pressure_cavity,
		fixture->data.boundary.boundary_nodes,
		fixture->data.boundary_samples,
		*pressure_assembler,
		is_time_dependent);
	test_form(form, *fixture);
}

TEST_CASE("cavity pressure form derivatives", "[form][form_derivatives][pressure_form]")
{
	const auto fixture = get_fixture(2, "NeoHookean", true);
	REQUIRE(fixture->data.boundary.local_pressure_boundary.empty());
	REQUIRE(fixture->data.boundary.local_pressure_cavity.size() == 1);
	REQUIRE_FALSE(fixture->data.boundary.local_pressure_cavity.at(7).empty());
	const auto pressure_assembler = test::VarFormTestAccess::build_pressure_assembler(*fixture->formulation);
	PressureForm form(
		fixture->data.space.n_bases,
		fixture->data.boundary.local_pressure_boundary,
		fixture->data.boundary.local_pressure_cavity,
		fixture->data.boundary.boundary_nodes,
		fixture->data.boundary_samples,
		*pressure_assembler,
		true);
	const Eigen::VectorXd x = Eigen::VectorXd::Zero(fixture->data.space.ndof());
	const Eigen::VectorXd direction = Eigen::VectorXd::Random(x.size()).normalized();
	const double step = 1e-5;
	REQUIRE(std::isfinite(form.value(x)));
	Eigen::VectorXd grad, grad_plus, grad_minus;
	form.first_derivative(x, grad);
	REQUIRE(grad.norm() > 0);
	const double finite_directional_gradient = (form.value(x + step * direction) - form.value(x - step * direction)) / (2 * step);
	CHECK(std::abs(grad.dot(direction) - finite_directional_gradient) < 1e-4);

	StiffnessMatrix hess;
	form.second_derivative(x, hess);
	form.first_derivative(x + step * direction, grad_plus);
	form.first_derivative(x - step * direction, grad_minus);
	const Eigen::VectorXd hess_direction = hess * direction;
	CHECK((hess_direction - (grad_plus - grad_minus) / (2 * step)).norm() < 1e-4 * std::max(1.0, hess_direction.norm()));
}

namespace
{
	void test_friction_form_derivatives(
		const int dim,
		const bool use_convergent_formulation)
	{
		const auto fixture = get_contact_fixture(dim);
		const double epsv = 1e-3;
		const double dhat = CONTACT_DHAT;
		const double barrier_stiffness = 1e7;
		const ipc::BroadPhaseMethod broad_phase_method = ipc::BroadPhaseMethod::HASH_GRID;

		const bool use_adaptive_barrier_stiffness = true; // GENERATE(true, false);
		const double ccd_tolerance = 1e-6;
		const int ccd_max_iterations = static_cast<int>(1e6);

		for (const double mu : {0.0, 0.01, 0.1, 1.0})
			for (const bool is_time_dependent : {true, false})
			{
				CAPTURE(dim, use_convergent_formulation, mu, is_time_dependent);

				BarrierContactForm contact_form(
					fixture->collision_mesh, dhat, fixture->data.average_mass,
					use_convergent_formulation, use_convergent_formulation,
					use_convergent_formulation, use_adaptive_barrier_stiffness,
					is_time_dependent, false, broad_phase_method,
					ccd_tolerance, ccd_max_iterations, /*dhat_epsilon_scale=*/1e-7);
				contact_form.set_barrier_stiffness(barrier_stiffness);

				// Without a time integrator the velocity is the displacement.
				std::shared_ptr<ImplicitEuler> time_integrator;
				if (is_time_dependent)
				{
					const Eigen::VectorXd zero = Eigen::VectorXd::Zero(fixture->data.space.ndof());
					time_integrator = std::make_shared<ImplicitEuler>();
					time_integrator->init(zero, zero, zero, /*dt=*/0.01);
				}

				FrictionForm form(
					fixture->collision_mesh, time_integrator, epsv, mu,
					broad_phase_method, contact_form,
					/*n_lagging_iters=*/-1);

				test_friction_form(form, *fixture);
			}
	}
} // namespace

TEST_CASE("smooth contact friction form derivatives", "[form][form_derivatives][friction_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_contact_fixture(dim);
	const double epsv = 1e-3;
	const double mu = GENERATE(0.0, 0.01, 0.1, 1.0);
	const double dhat = CONTACT_DHAT;
	const bool is_time_dependent = GENERATE(true, false);
	const ipc::BroadPhaseMethod broad_phase_method = ipc::BroadPhaseMethod::HASH_GRID;
	const bool use_adaptive_barrier_stiffness = false;
	const double ccd_tolerance = 1e-6;
	const int ccd_max_iterations = static_cast<int>(1e6);
	const json contact_args = json::object({{"alpha_t", 0.2}, {"alpha_n", 0.1}, {"dhat", dhat}, {"use_adaptive_dhat", false}, {"min_distance_ratio", 0.5}});

	const GCPContactForm contact_form(
		fixture->collision_mesh, dhat, fixture->data.average_mass,
		contact_args["alpha_t"], contact_args["alpha_n"], contact_args["use_adaptive_dhat"], contact_args["min_distance_ratio"],
		use_adaptive_barrier_stiffness, is_time_dependent, false, broad_phase_method,
		ccd_tolerance, ccd_max_iterations, /*dhat_epsilon_scale=*/1e-7);

	FrictionForm form(
		fixture->collision_mesh, nullptr, epsv, mu, broad_phase_method, contact_form,
		/*n_lagging_iters=*/-1);

	test_friction_form(form, *fixture);
}

TEST_CASE("high-order contact friction form derivatives", "[form][form_derivatives][friction_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_contact_fixture(dim);
	const double epsv = 1e-3;
	const double mu = GENERATE(0.0, 0.01, 0.1, 1.0);
	const double dhat = CONTACT_DHAT;
	const bool is_time_dependent = GENERATE(true, false);
	const ipc::BroadPhaseMethod broad_phase_method = ipc::BroadPhaseMethod::HASH_GRID;
	const bool use_adaptive_barrier_stiffness = false;
	const double ccd_tolerance = 1e-6;
	const int ccd_max_iterations = static_cast<int>(1e6);
	const json esp_params = json::object({{"quadrature_order", 5}, {"dbar_factor", 1.0}, {"normalize_weights", false}, {"area_weights", true}});

	const ESPContactForm contact_form(
		fixture->collision_mesh, dhat, fixture->data.average_mass, esp_params, /*skip_obstacles=*/false, /*barrier=*/nullptr,
		/*use_adaptive_dhat=*/false, use_adaptive_barrier_stiffness, is_time_dependent, false, broad_phase_method,
		ccd_tolerance, ccd_max_iterations, /*dhat_epsilon_scale=*/1e-7);

	FrictionForm form(
		fixture->collision_mesh, nullptr, epsv, mu, broad_phase_method, contact_form,
		/*n_lagging_iters=*/-1);

	test_friction_form(form, *fixture);
}

TEST_CASE("friction form derivatives 2d convergent", "[form][form_derivatives][friction_form]")
{
	test_friction_form_derivatives(2, true);
}

TEST_CASE("friction form derivatives 2d nonconvergent", "[form][form_derivatives][friction_form]")
{
	test_friction_form_derivatives(2, false);
}

TEST_CASE("friction form derivatives 3d convergent", "[form][form_derivatives][friction_form]")
{
	test_friction_form_derivatives(3, true);
}

TEST_CASE("friction form derivatives 3d nonconvergent", "[form][form_derivatives][friction_form]")
{
	test_friction_form_derivatives(3, false);
}

TEST_CASE("damping form derivatives", "[form][form_derivatives][damping_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);
	const double dt = 1e-2;
	std::shared_ptr<assembler::ViscousDamping> damping_assembler = std::make_shared<assembler::ViscousDamping>();
	test::VarFormTestAccess::set_materials(*fixture->formulation, *damping_assembler);

	ElasticForm form(
		fixture->data.space.n_bases,
		fixture->data.bases,
		fixture->data.space.geometry_basis_list(),
		*damping_assembler,
		fixture->data.assembly_cache,
		0,
		dt,
		fixture->data.mesh.is_volume());
	form.update_quantities(0, Eigen::VectorXd::Ones(fixture->data.space.n_bases * dim));
	test_form(form, *fixture);
}

TEST_CASE("inertia form derivatives", "[form][form_derivatives][inertia_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);

	const double dt = 1e-3;
	ImplicitEuler time_integrator;
	time_integrator.init(
		Eigen::VectorXd::Zero(fixture->data.space.n_bases * dim),
		Eigen::VectorXd::Zero(fixture->data.space.n_bases * dim),
		Eigen::VectorXd::Zero(fixture->data.space.n_bases * dim),
		dt);

	InertiaForm form(fixture->data.mass, time_integrator);
	form.update_quantities(0, Eigen::VectorXd::Zero(fixture->data.space.n_bases * dim));

	test_form(form, *fixture);
}

TEST_CASE("lagged regularization form derivatives", "[form][form_derivatives][lagged_reg_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);

	const double weight = 1e3;
	LaggedRegForm form(/*n_lagging_iters=*/-1);
	form.set_weight(weight);

	test_form(form, *fixture);
}

TEST_CASE("Rayleigh damping form derivatives", "[form][form_derivatives][rayleigh_damping_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);
	ElasticForm elastic_form(
		fixture->data.space.n_bases,
		fixture->data.bases,
		fixture->data.space.geometry_basis_list(),
		fixture->data.assembler,
		fixture->data.assembly_cache,
		0,
		fixture->state.args["time"]["dt"],
		fixture->data.mesh.is_volume());

	const double dt = 1e-3;
	ImplicitEuler time_integrator;
	time_integrator.init(
		Eigen::VectorXd::Zero(fixture->data.space.n_bases * dim),
		Eigen::VectorXd::Zero(fixture->data.space.n_bases * dim),
		Eigen::VectorXd::Zero(fixture->data.space.n_bases * dim),
		dt);

	RayleighDampingForm form(
		elastic_form, time_integrator, true, 0.1, 1);

	test_form(form, *fixture);
}

TEST_CASE("BC lagrangian form derivatives", "[form][form_derivatives][bc_lagr_form]")
{
	static const int n_rand = 10;

	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);
	const int ndof = fixture->data.space.n_bases * dim;
	const auto rhs_assembler_ptr = fixture->data.rhs_assembler;

	assembler::Mass mass_mat_assembler;
	mass_mat_assembler.set_size(dim);
	StiffnessMatrix mass_tmp;
	fixture->data.mass_assembler.assemble(dim == 3,
										  fixture->data.space.n_bases,
										  fixture->data.bases,
										  fixture->data.space.geometry_basis_list(),
										  fixture->data.mass_assembly_cache,
										  0,
										  mass_tmp,
										  true);

	BCLagrangianForm form(
		ndof,
		fixture->data.boundary.boundary_nodes,
		fixture->data.boundary.local_boundary,
		fixture->data.boundary.local_neumann_boundary,
		fixture->data.boundary_samples,
		mass_tmp,
		*rhs_assembler_ptr,
		fixture->formulation->output_space().obstacle->ndof(),
		fixture->data.problem.is_time_dependent(),
		0);

	Eigen::VectorXd x = Eigen::VectorXd::Zero(ndof);
	double k_al = 0;

	std::mt19937 gen(42);
	std::uniform_real_distribution<> dis(1e6, 1e8);

	for (int i = 0; i < n_rand; ++i)
	{
		form.update_lagrangian(x, k_al);
		test_form(form, *fixture);

		x.setRandom();
		x /= 100;

		k_al = dis(gen);
	}
}

TEST_CASE("BC penalty form derivatives", "[form][form_derivatives][bc_penalty_form]")
{
	static const int n_rand = 10;

	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);
	const int ndof = fixture->data.space.n_bases * dim;
	const auto rhs_assembler_ptr = fixture->data.rhs_assembler;

	assembler::Mass mass_mat_assembler;
	mass_mat_assembler.set_size(dim);
	StiffnessMatrix mass_tmp;
	fixture->data.mass_assembler.assemble(dim == 3,
										  fixture->data.space.n_bases,
										  fixture->data.bases,
										  fixture->data.space.geometry_basis_list(),
										  fixture->data.mass_assembly_cache,
										  0,
										  mass_tmp,
										  true);

	BCLagrangianForm form(
		ndof,
		fixture->data.boundary.boundary_nodes,
		fixture->data.boundary.local_boundary,
		fixture->data.boundary.local_neumann_boundary,
		fixture->data.boundary_samples,
		mass_tmp,
		*rhs_assembler_ptr,
		fixture->formulation->output_space().obstacle->ndof(),
		fixture->data.problem.is_time_dependent(),
		0);

	test_form(form, *fixture);
}

TEST_CASE("Inversion barrier form derivatives", "[form][form_derivatives][inversion_barrier]")
{

	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);

	const double vhat = 1e-3;

	Eigen::MatrixXd V;
	Eigen::MatrixXi F;
	test::VarFormTestAccess::build_mesh_matrices(*fixture->formulation, V, F);

	InversionBarrierForm form(V, F, fixture->data.mesh.dimension(), vhat);

	test_form(form, *fixture);
}

TEST_CASE("L2 projection form derivatives", "[form][form_derivatives][L2]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);

	REQUIRE(fixture->data.mass.size() > 0);
	L2ProjectionForm form(fixture->data.mass, fixture->data.mass, Eigen::VectorXd::Ones(fixture->data.mass.cols()));

	test_form(form, *fixture);
}

TEST_CASE("AMIPS form derivatives", "[form][form_derivatives][amips_form]")
{
	const int dim = GENERATE(2, 3);
	std::shared_ptr<ElasticFormFixture> fixture;
	{
		const std::string path = POLYFEM_DATA_DIR;
		json in_args = R"(
 		{
 			"materials": {
 				"type": "AMIPS",
 				"rho": 1000
 			},
 			"time": {
 				"dt": 0.001,
 				"tend": 1.0
 			},
 			"output": {
 				"log": {
 					"level": "warning"
 				}
 			}
 		})"_json;
		if (dim == 2)
		{
			in_args["geometry"] = R"([{
 				"enabled": true,
 				"surface_selection": 7
 			}])"_json;
			in_args["geometry"][0]["mesh"] = path + "/contact/meshes/2D/simple/circle/circle36.obj";
			in_args["boundary_conditions"] = R"({
 				"dirichlet_boundary": [{
 					"id": "all",
 					"value": [0, 0]
 				}],
 				"rhs": [10, 10]
 			})"_json;
		}
		else
		{
			in_args["geometry"] = R"([{
 				"transformation": {
 					"scale": [0.1, 1, 1]
 				},
 				"surface_selection": [
 					{
 						"id": 1,
 						"axis": "z",
 						"position": 0.8,
 						"relative": true
 					},
 					{
 						"id": 2,
 						"axis": "-z",
 						"position": 0.2,
 						"relative": true
 					},
 					{
 						"id": 3,
 						"box": [[0, 0, 0.2], [1, 1, 0.8]],
 						"relative": true
 					}
 				],
 				"n_refs": 1
 			}])"_json;
			in_args["geometry"][0]["mesh"] = path + "/contact/meshes/3D/simple/bar/bar-6.msh";
			in_args["boundary_conditions"] = R"({
 				"neumann_boundary": [{
 					"id": 1,
 					"value": [1000, 1000, 1000]
 				}],
 				"pressure_boundary": [{
 					"id": 1,
 					"value": -2000
 				},
 				{
 					"id": 2,
 					"value": -2000
 				},
 				{
 					"id": 3,
 					"value": -2000
 				}],
 				"rhs": [0, 0, 0]
 			})"_json;
		}

		fixture = std::make_shared<ElasticFormFixture>(in_args);
	}
	ElasticForm form(
		fixture->data.space.n_bases,
		fixture->data.bases,
		fixture->data.space.geometry_basis_list(),
		fixture->data.assembler,
		fixture->data.assembly_cache,
		0,
		fixture->state.args["time"]["dt"],
		fixture->data.mesh.is_volume());
	test_form(form, *fixture);
}

TEST_CASE("Fixed corotational form derivatives", "[form][form_derivatives][elastic_form]")
{
	const int dim = GENERATE(2, 3);
	const auto fixture = get_fixture(dim);
	std::shared_ptr<assembler::FixedCorotational> assembler = std::make_shared<assembler::FixedCorotational>();
	test::VarFormTestAccess::set_materials(*fixture->formulation, *assembler);

	ElasticForm form(
		fixture->data.space.n_bases,
		fixture->data.bases,
		fixture->data.space.geometry_basis_list(),
		*assembler,
		fixture->data.assembly_cache,
		0,
		1,
		fixture->data.mesh.is_volume());
	form.update_quantities(0, Eigen::VectorXd::Ones(fixture->data.space.n_bases * dim));
	// at x = 0 the singular values of F are all equal and finite differences with
	// step 1e-7 are dominated by round-off (~1e-4 on entries that are exactly 0)
	test_form(form, *fixture, 1e-6, 1e-4);
}
