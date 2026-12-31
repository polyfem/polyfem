// Tests for fluids, FSI, scalar and bilaplacian problems, and pressure boundaries.
#include "SmallScene.hpp"
#include "VarFormTestAccess.hpp"

#include <polyfem/assembler/PressureAssembler.hpp>
#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/autogen/auto_q_bases.hpp>
#include <polyfem/solver/OperatorSplittingSolver.hpp>
#include <polyfem/solver/forms/NavierStokesFSIForm.hpp>
#include <polyfem/solver/forms/PressureForm.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/par_for.hpp>
#include <polyfem/varforms/VarFormUtils.hpp>

#include <spdlog/sinks/ostream_sink.h>

#include <h5pp/h5pp.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <Eigen/Eigenvalues>
#include <unsupported/Eigen/SparseExtra>

#include <set>
#include <sstream>

using namespace polyfem;
using Catch::Approx;
using Catch::Matchers::ContainsSubstring;

namespace
{
	/// Collects the warnings and errors that are logged while it exists.
	class LogCapture
	{
	public:
		LogCapture()
			: sink_(std::make_shared<spdlog::sinks::ostream_sink_mt>(stream_, true)), level_(logger().level())
		{
			sink_->set_level(spdlog::level::warn);
			logger().sinks().push_back(sink_);
			logger().set_level(std::min(level_, spdlog::level::warn));
		}
		~LogCapture()
		{
			auto &sinks = logger().sinks();
			sinks.erase(std::remove(sinks.begin(), sinks.end(), sink_), sinks.end());
			logger().set_level(level_);
		}
		std::string text() const { return stream_.str(); }

	private:
		std::ostringstream stream_;
		spdlog::sink_ptr sink_;
		spdlog::level::level_enum level_;
	};

	bool is_volume(const test::Cell cell)
	{
		return cell != test::Cell::Triangle && cell != test::Cell::Quad;
	}

	/// Smooth map without symmetries, close to the identity.
	Eigen::Vector3d distort(const Eigen::Vector3d &x, const bool volume)
	{
		Eigen::Vector3d y = x;
		y(0) += 0.05 * std::sin(2 * x(1) + 1) + 0.04 * x(0) * x(2);
		y(1) += 0.06 * std::sin(1.5 * x(0)) - 0.03 * x(1) * x(1);
		if (volume)
			y(2) += 0.05 * std::sin(x(0) + 2 * x(1)) + 0.04 * x(0) * x(1);
		return y;
	}

	json neo_hookean()
	{
		return {{"type", "NeoHookean"}, {"E", 1e5}, {"nu", 0.3}};
	}

	/// An elastic problem with pressure loads, prepared but not solved.
	struct PressureProblem
	{
		PressureProblem(const json &args)
		{
			state.init(args, true);
			state.load_mesh();
			test::VarFormTestAccess::prepare(*state.variational_formulation);
			form = dynamic_cast<varform::ElasticVarForm *>(state.variational_formulation.get());
			REQUIRE(form != nullptr);
			data = std::make_unique<test::ElasticFormDebugData>(test::VarFormTestAccess::elastic_form_data(*form));
			assembler = test::VarFormTestAccess::build_pressure_assembler(*form);
		}

		solver::PressureForm pressure_form() const
		{
			return solver::PressureForm(
				data->space.ndof(), data->boundary.local_pressure_boundary, data->boundary.local_pressure_cavity,
				data->boundary.boundary_nodes, data->boundary_samples, *assembler, /*is_time_dependent=*/false);
		}

		/// Values of a function at the nodes
		Eigen::VectorXd interpolate(const std::function<Eigen::VectorXd(const Eigen::VectorXd &)> &f) const
		{
			const int dim = data->mesh.dimension();
			Eigen::VectorXd values = Eigen::VectorXd::Zero(data->space.ndof());
			for (const basis::ElementBases &element : data->bases)
				for (const basis::Basis &b : element.bases)
					for (const auto &g : b.global())
						values.segment(g.index * dim, dim) = f(g.node.transpose());
			return values;
		}

		State state;
		varform::ElasticVarForm *form;
		std::unique_ptr<test::ElasticFormDebugData> data;
		std::shared_ptr<assembler::PressureAssembler> assembler;
	};

	json on_all_sides(const int dim, const json &value)
	{
		json sides = json::array();
		for (int id = 1; id <= 2 * dim; ++id)
			sides.push_back({{"id", id}, {"value", value}});
		return sides;
	}

	/// Displacement of the pressure tests, a smooth function of the position
	Eigen::VectorXd smooth_displacement(const Eigen::VectorXd &x)
	{
		Eigen::VectorXd u(x.size());
		for (int d = 0; d < x.size(); ++d)
			u(d) = 0.08 * std::sin(2 * x((d + 1) % x.size()) + d) + 0.05 * x(d) * x(0);
		return u;
	}

	Eigen::VectorXd finite_difference_gradient(const solver::Form &form, const Eigen::VectorXd &x, const double eps)
	{
		Eigen::VectorXd gradient(x.size());
		for (int i = 0; i < x.size(); ++i)
		{
			Eigen::VectorXd y = x;
			y(i) = x(i) + eps;
			const double plus = form.value(y);
			y(i) = x(i) - eps;
			gradient(i) = (plus - form.value(y)) / (2 * eps);
		}
		return gradient;
	}

	Eigen::MatrixXd finite_difference_hessian(const solver::Form &form, const Eigen::VectorXd &x, const double eps)
	{
		Eigen::MatrixXd hessian(x.size(), x.size());
		for (int i = 0; i < x.size(); ++i)
		{
			Eigen::VectorXd y = x, plus, minus;
			y(i) = x(i) + eps;
			form.first_derivative(y, plus);
			y(i) = x(i) - eps;
			form.first_derivative(y, minus);
			hessian.col(i) = (plus - minus) / (2 * eps);
		}
		return hessian;
	}

	/// Square or cube of 3 cells per side without the cell in the middle; the hole has the surface id 7.
	json hollow_scene(const test::TempDirectory &directory, const test::Cell cell)
	{
		test::GridMesh mesh = test::grid_mesh(
			cell, 3, nullptr, [](const Eigen::Vector3d &x) {
				const bool middle = std::abs(x(0) - 0.5) < 0.16 && std::abs(x(1) - 0.5) < 0.16
									&& (x(2) == 0 || std::abs(x(2) - 0.5) < 0.16);
				return middle ? 2 : 1;
			});
		for (int i = int(mesh.cells.size()) - 1; i >= 0; --i)
			if (mesh.bodies[i] == 2)
			{
				mesh.cells.erase(mesh.cells.begin() + i);
				mesh.bodies.erase(mesh.bodies.begin() + i);
			}

		json args = test::small_scene(directory.write("hollow.msh", mesh), neo_hookean());
		const std::vector<double> low(is_volume(cell) ? 3 : 2, 0.2), high(is_volume(cell) ? 3 : 2, 0.8);
		args["geometry"]["surface_selection"] = json::array({{{"id", 7}, {"box", {low, high}}}});
		return args;
	}

	json fluid(const std::string &type, const double rho, const double viscosity)
	{
		return {{"type", type}, {"rho", rho}, {"viscosity", viscosity}, {"velocity_space_id", 0}, {"pressure_space_id", 1}};
	}

	json orders(const std::vector<int> &order_of_space)
	{
		json result = json::array();
		for (int id = 0; id < int(order_of_space.size()); ++id)
			result.push_back({{"fe_space", id}, {"order", order_of_space[id]}});
		return result;
	}

	/// Scene of the unit square with the velocity given on all sides
	json flow_scene(const std::string &mesh, const json &material, const std::vector<int> &order_of_space, const json &velocity)
	{
		json args = test::small_scene(mesh, material);
		if (order_of_space[0] == order_of_space[1])
			args["space"]["discr_order"] = order_of_space[0];
		else
			args["space"]["discr_order"] = orders(order_of_space);
		args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides(2, velocity);
		args["solver"]["nonlinear"]["grad_norm_tol"] = 1e-11;
		return args;
	}

	void set_time(json &args, const double dt, const int steps, const json &integrator = "ImplicitEuler")
	{
		args["time"] = {{"t0", 0}, {"dt", dt}, {"time_steps", steps}, {"integrator", integrator}};
	}

	/// The primary unknown at its nodes and the positions of the nodes, one row per node
	struct NodalField
	{
		Eigen::MatrixXd values, points;
		Eigen::VectorXd other; ///< the remaining unknowns, like the pressure
	};

	NodalField primary_field(const test::SceneResult &result, const int components)
	{
		const auto data = test::VarFormTestAccess::debug_data(*result.state->variational_formulation);
		NodalField field;
		field.points.resize(data.n_bases, data.mesh->dimension());
		for (const basis::ElementBases &element : *data.bases)
			for (const basis::Basis &b : element.bases)
				for (const auto &g : b.global())
					field.points.row(g.index) = g.node;
		field.values = utils::unflatten(result.solution.topRows(data.n_bases * components), components);
		field.other = result.solution.bottomRows(result.solution.rows() - data.n_bases * components);
		return field;
	}

	/// Largest difference between a nodal field and a function
	double max_error(const NodalField &field, const std::function<Eigen::RowVectorXd(const Eigen::RowVectorXd &)> &exact)
	{
		double error = 0;
		for (int i = 0; i < field.points.rows(); ++i)
			error = std::max(error, (field.values.row(i) - exact(field.points.row(i))).norm());
		return error;
	}

	/// An output field at the centers of the elements
	NodalField field_at_centers(const test::SceneResult &result, const std::string &name)
	{
		const varform::VarForm &form = *result.state->variational_formulation;
		const auto data = test::VarFormTestAccess::debug_data(form);
		const int n = data.mesh->n_elements(), dim = data.mesh->dimension();
		io::OutputSample sample;
		sample.element_ids = Eigen::VectorXi::LinSpaced(n, 0, n - 1);
		sample.local_points.setConstant(n, dim, data.mesh->is_simplex(0) ? 1. / (dim + 1) : 0.5);
		sample.points.resize(n, dim);
		for (int e = 0; e < n; ++e)
		{
			Eigen::MatrixXd point;
			(*data.geometry_bases)[e].eval_geom_mapping(sample.local_points.row(e), point);
			sample.points.row(e) = point;
		}

		NodalField field;
		field.points = sample.points;
		io::OutputFieldOptions options;
		options.fields = {name};
		for (const io::OutputField &f : form.output_fields(sample, result.solution, options))
			if (f.name == name)
				field.values = f.values;
		REQUIRE(field.values.rows() == n);
		return field;
	}

	/// Errors of the pressure up to a constant
	double max_pressure_error(const test::SceneResult &result, const std::function<double(const Eigen::RowVectorXd &)> &exact)
	{
		const NodalField p = field_at_centers(result, "pressure");
		Eigen::VectorXd difference = p.values.col(0);
		for (int i = 0; i < difference.size(); ++i)
			difference(i) -= exact(p.points.row(i));
		return (difference.array() - difference.mean()).abs().maxCoeff();
	}
} // namespace

TEST_CASE("constant pressure on a closed surface is in equilibrium", "[pressure_boundary]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex, test::Cell::Prism, test::Cell::Pyramid);
	const int order = GENERATE(1, 2);
	CAPTURE(int(cell), order);
	const int dim = is_volume(cell) ? 3 : 2;

	test::TempDirectory directory;
	json args = test::small_scene(
		directory.write("mesh.msh", test::grid_mesh(cell, 2)), neo_hookean());
	args["space"]["discr_order"] = order;
	args["boundary_conditions"]["pressure_boundary"] = on_all_sides(dim, 3);
	const PressureProblem problem(args);

	const Eigen::VectorXd u = problem.interpolate(smooth_displacement);
	const Eigen::VectorXd x = u + problem.interpolate([](const Eigen::VectorXd &p) { return p; });
	Eigen::VectorXd gradient;
	problem.pressure_form().first_derivative(u, gradient);

	Eigen::Vector3d force = Eigen::Vector3d::Zero(), torque = Eigen::Vector3d::Zero();
	double absolute = 0;
	for (int i = 0; i < x.size() / dim; ++i)
	{
		Eigen::Vector3d f = Eigen::Vector3d::Zero(), p = Eigen::Vector3d::Zero();
		f.head(dim) = -gradient.segment(i * dim, dim);
		p.head(dim) = x.segment(i * dim, dim);
		force += f;
		torque += p.cross(f);
		absolute += f.norm();
	}
	CHECK(absolute > 3);
	CHECK(force.norm() < 1e-12 * absolute);
	CHECK(torque.norm() < 1e-12 * absolute);
}

TEST_CASE("pressure on one side is pressure times deformed area", "[pressure_boundary]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex, test::Cell::Prism, test::Cell::Pyramid);
	const int order = GENERATE(1, 2);
	const int dim = is_volume(cell) ? 3 : 2;

	test::TempDirectory directory;
	const std::string mesh = directory.write("mesh.msh", test::grid_mesh(cell, 2));

	Eigen::MatrixXd F(3, 3);
	F << 1.2, 0.3, -0.1,
		-0.2, 0.9, 0.15,
		0.1, 0.05, 1.1;
	if (dim == 2)
		F = F.topLeftCorner(2, 2).eval();

	for (int side = 1; side <= 2 * dim; ++side)
	{
		CAPTURE(int(cell), order, side);
		json args = test::small_scene(mesh, neo_hookean());
		args["space"]["discr_order"] = order;
		args["boundary_conditions"]["pressure_boundary"] = {{{"id", side}, {"value", 3}}};
		const PressureProblem problem(args);

		// Normal and area of the deformed side: det(F) F^-T N (Nanson), with N = -+ e_d
		Eigen::VectorXd N = Eigen::VectorXd::Zero(dim);
		if (dim == 3)
			N((side - 1) == 4 || (side - 1) == 5 ? 2 : (side - 1) % 2) = (side == 1 || side == 2 || side == 5) ? -1 : 1;
		else
			N((side - 1) % 2) = side <= 2 ? -1 : 1;
		const Eigen::VectorXd expected = 3 * F.determinant() * F.inverse().transpose() * N;

		const Eigen::VectorXd u = problem.interpolate(
			[&](const Eigen::VectorXd &p) -> Eigen::VectorXd { return F * p - p; });
		Eigen::VectorXd gradient;
		problem.pressure_form().first_derivative(u, gradient);
		Eigen::VectorXd force = Eigen::VectorXd::Zero(dim);
		for (int i = 0; i < gradient.size() / dim; ++i)
			force -= gradient.segment(i * dim, dim);
		CHECK((force - expected).norm() < 1e-12 * expected.norm());
	}
}

TEST_CASE("pressure force and stiffness match finite differences", "[pressure_boundary]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex, test::Cell::Prism, test::Cell::Pyramid);
	const int order = GENERATE(1, 2);
	CAPTURE(int(cell), order);
	const int dim = is_volume(cell) ? 3 : 2;

	test::TempDirectory directory;
	test::GridMesh mesh = test::grid_mesh(cell, 1, [&](const Eigen::Vector3d &x) { return distort(x, is_volume(cell)); });
	if (cell == test::Cell::Pyramid)
	{
		// without one of the six pyramids of the cube, there are also triangles on the boundary
		mesh.cells.pop_back();
		mesh.bodies.pop_back();
	}
	json args = test::small_scene(directory.write("mesh.msh", mesh), neo_hookean());
	args["geometry"]["surface_selection"] = 1;
	args["space"]["discr_order"] = order;

	SECTION("closed surface")
	{
		args["boundary_conditions"]["pressure_boundary"] = {{{"id", 1}, {"value", 3}}};
		const PressureProblem problem(args);
		const solver::PressureForm form = problem.pressure_form();
		const Eigen::VectorXd u = problem.interpolate(smooth_displacement);

		Eigen::VectorXd gradient;
		form.first_derivative(u, gradient);
		CHECK(gradient.norm() > 0.1);
		CHECK((gradient - finite_difference_gradient(form, u, 1e-4)).norm() < 1e-7 * gradient.norm());

		StiffnessMatrix hessian;
		form.second_derivative(u, hessian);
		const Eigen::MatrixXd dense(hessian);
		CHECK(dense.norm() > 0.1);
		CHECK((dense - finite_difference_hessian(form, u, 1e-4)).norm() < 1e-8 * dense.norm());
	}

	SECTION("values that vary over the surface")
	{
		args["boundary_conditions"]["pressure_boundary"] = {{{"id", 1}, {"value", "1 + 2*x + y*y"}}};
		const PressureProblem problem(args);
		const solver::PressureForm form = problem.pressure_form();
		const Eigen::VectorXd u = problem.interpolate(smooth_displacement);

		StiffnessMatrix hessian;
		form.second_derivative(u, hessian);
		const Eigen::MatrixXd dense(hessian);
		CHECK((dense - finite_difference_hessian(form, u, 1e-4)).norm() < 1e-8 * dense.norm());
	}
}

TEST_CASE("cavity pressure matches finite differences and can be projected", "[pressure_boundary]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex, test::Cell::Prism, test::Cell::Pyramid);
	// above and below the atmospheric pressure of 101.3 kPa
	const double pressure = GENERATE(5e4, -5e4);
	CAPTURE(int(cell), pressure);

	test::TempDirectory directory;
	json args = hollow_scene(directory, cell);
	args["boundary_conditions"]["pressure_cavity"] = {{{"id", 7}, {"value", pressure}}};
	const PressureProblem problem(args);
	solver::PressureForm form = problem.pressure_form();
	const Eigen::VectorXd u = problem.interpolate(smooth_displacement);

	Eigen::VectorXd gradient;
	form.first_derivative(u, gradient);
	CHECK((gradient - finite_difference_gradient(form, u, 1e-5)).norm() < 1e-6 * gradient.norm());

	StiffnessMatrix hessian;
	form.second_derivative(u, hessian);
	const Eigen::MatrixXd exact(hessian);
	CHECK((exact - finite_difference_hessian(form, u, 1e-5)).norm() < 1e-7 * exact.norm());
	CHECK((exact - exact.transpose()).norm() < 1e-10 * exact.norm());

	// Only the nodes of the cavity are coupled
	int n_cavity_dofs = 0;
	for (int i = 0; i < gradient.size(); ++i)
		n_cavity_dofs += gradient(i) != 0;
	CHECK(n_cavity_dofs < gradient.size());
	CHECK((exact.array() != 0).count() <= n_cavity_dofs * n_cavity_dofs);

	const Eigen::VectorXd exact_eigenvalues = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(exact).eigenvalues();
	CHECK(exact_eigenvalues(0) < -1e-3 * exact_eigenvalues.cwiseAbs().maxCoeff());

	form.set_project_to_psd(true);
	form.second_derivative(u, hessian);
	const Eigen::MatrixXd projected(hessian);
	const Eigen::VectorXd eigenvalues = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(projected).eigenvalues();
	CHECK((projected - projected.transpose()).norm() < 1e-10 * projected.norm());
	CHECK(eigenvalues(0) > -1e-10 * eigenvalues.cwiseAbs().maxCoeff());
}

TEST_CASE("projected pressure stiffness is positive semidefinite", "[pressure_boundary]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex, test::Cell::Prism, test::Cell::Pyramid);
	const double pressure = GENERATE(3, -3);
	CAPTURE(int(cell), pressure);

	test::TempDirectory directory;
	json args = test::small_scene(directory.write("mesh.msh", test::grid_mesh(cell, 2)), neo_hookean());
	args["boundary_conditions"]["pressure_boundary"] = on_all_sides(is_volume(cell) ? 3 : 2, pressure);
	const PressureProblem problem(args);
	solver::PressureForm form = problem.pressure_form();
	form.set_project_to_psd(true);

	StiffnessMatrix hessian;
	form.second_derivative(problem.interpolate(smooth_displacement), hessian);
	const Eigen::VectorXd eigenvalues = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Eigen::MatrixXd(hessian)).eigenvalues();
	CHECK(eigenvalues(eigenvalues.size() - 1) > 0.01);
	CHECK(eigenvalues(0) > -1e-12);
}

TEST_CASE("pressure on an open surface with free rim is reported", "[pressure_boundary]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex, test::Cell::Prism, test::Cell::Pyramid);
	const int order = GENERATE(1, 2);
	CAPTURE(int(cell), order);
	const int dim = is_volume(cell) ? 3 : 2;

	test::TempDirectory directory;
	json args = test::small_scene(directory.write("mesh.msh", test::grid_mesh(cell, 2)), neo_hookean());
	args["space"]["discr_order"] = order;
	json &conditions = args["boundary_conditions"];
	const std::vector<double> zero(dim, 0.0);
	json all_but_one = json::array(); // fixes all sides except for side 1
	for (int id = 2; id <= 2 * dim; ++id)
		all_but_one.push_back({{"id", id}, {"value", zero}});

	const auto message = [&]() {
		const PressureProblem problem(args);
		LogCapture log;
		test::VarFormTestAccess::build_pressure_assembler(*problem.form);
		return log.text();
	};
	const std::string expected = "must be applied to a closed volume";

	SECTION("closed")
	{
		conditions["pressure_boundary"] = on_all_sides(dim, 3);
		CHECK(message() == "");
	}
	SECTION("fixed rim")
	{
		conditions["pressure_boundary"] = {{{"id", 1}, {"value", 3}}};
		conditions["dirichlet_boundary"] = all_but_one;
		CHECK(message() == "");
	}
	SECTION("free rim")
	{
		conditions["pressure_boundary"] = {{{"id", 1}, {"value", 3}}};
		CHECK_THAT(message(), ContainsSubstring(expected));
	}
	SECTION("rim fixed in one direction")
	{
		conditions["pressure_boundary"] = {{{"id", 1}, {"value", 3}}};
		conditions["dirichlet_boundary"] = all_but_one;
		std::vector<bool> only_x(dim, false);
		only_x[0] = true;
		for (json &side : conditions["dirichlet_boundary"])
			side["dimension"] = only_x;
		CHECK_THAT(message(), ContainsSubstring(expected));
	}
	SECTION("one of two rims is free")
	{
		// The sides 1 and 3 are opposite to each other. Side 2 is next to both: with half of
		// it fixed, only one of the rims has free nodes.
		conditions["pressure_boundary"] = {{{"id", 1}, {"value", 3}}, {{"id", 3}, {"value", 3}}};
		std::vector<double> low(dim, -1.0), high(dim, 2.0);
		high[0] = 0.6;
		args["geometry"]["surface_selection"] = json::array(
			{{{"id", 1}, {"axis", "-x"}, {"position", 1e-3}},
			 {{"id", 3}, {"axis", "x"}, {"position", 1 - 1e-3}},
			 {{"id", 9}, {"box", {low, high}}}});
		conditions["dirichlet_boundary"] = {{{"id", 9}, {"value", zero}}};
		CHECK_THAT(message(), ContainsSubstring(expected));
	}
}

TEST_CASE("pressures without potential energy are reported once", "[pressure_boundary]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Hex);
	CAPTURE(int(cell));
	const int dim = is_volume(cell) ? 3 : 2;

	test::TempDirectory directory;
	json args = test::small_scene(directory.write("mesh.msh", test::grid_mesh(cell, 2)), neo_hookean());
	json &conditions = args["boundary_conditions"];
	const auto count_messages = [&]() {
		const PressureProblem problem(args);
		solver::PressureForm form = problem.pressure_form();
		LogCapture log;
		form.update_quantities(0, Eigen::VectorXd());
		form.update_quantities(1, Eigen::VectorXd());
		const std::string text = log.text();
		int count = 0;
		for (size_t i = text.find("no potential energy"); i != std::string::npos; i = text.find("no potential energy", i + 1))
			++count;
		return count;
	};

	SECTION("constant")
	{
		conditions["pressure_boundary"] = on_all_sides(dim, 3);
		CHECK(count_messages() == 0);
	}
	SECTION("function of the position")
	{
		conditions["pressure_boundary"] = on_all_sides(dim, "1 + x");
		CHECK(count_messages() == 1);
	}
	SECTION("function of the time")
	{
		conditions["pressure_boundary"] = on_all_sides(dim, "1 + t");
		CHECK(count_messages() == 0);
	}
	SECTION("different values on neighboring sides")
	{
		conditions["pressure_boundary"] = on_all_sides(dim, 3);
		conditions["pressure_boundary"][0]["value"] = 4;
		CHECK(count_messages() == 1);
	}
	SECTION("different values on sides that do not touch")
	{
		conditions["pressure_boundary"] = {{{"id", 1}, {"value", 3}}, {{"id", 3}, {"value", 4}}};
		CHECK(count_messages() == 0);
	}
}

TEST_CASE("Navier-Stokes converges to the Kovasznay flow for any density", "[fluid][navier_stokes]")
{
	const double rho = GENERATE(1., 10.);
	const double viscosity = GENERATE(0.1, 0.5);
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad);
	CAPTURE(rho, viscosity, int(cell));

	const double reynolds = rho / viscosity;
	const double pi = 3.14159265358979323846;
	const double lambda = reynolds / 2 - std::sqrt(reynolds * reynolds / 4 + 4 * pi * pi);
	const std::string decay = fmt::format("exp({:.17g}*x)", lambda);
	const std::string factor = fmt::format("{:.17g}", lambda / (2 * pi));
	const json velocity = {"1-" + decay + "*cos(2*pi*y)", factor + "*" + decay + "*sin(2*pi*y)"};

	test::TempDirectory directory;
	std::vector<double> velocity_errors, pressure_errors;
	for (const int n : {8, 16})
	{
		const json args = flow_scene(
			directory.write(fmt::format("mesh{}.msh", n), test::grid_mesh(cell, n)),
			fluid("NavierStokes", rho, viscosity), {2, 1}, velocity);
		const auto result = test::run_scene(args);
		velocity_errors.push_back(max_error(primary_field(result, 2), [&](const Eigen::RowVectorXd &x) {
			const double e = std::exp(lambda * x(0));
			return Eigen::RowVector2d(1 - e * std::cos(2 * pi * x(1)), lambda / (2 * pi) * e * std::sin(2 * pi * x(1)));
		}));
		pressure_errors.push_back(max_pressure_error(
			result, [&](const Eigen::RowVectorXd &x) { return -rho / 2 * std::exp(2 * lambda * x(0)); }));
	}
	CAPTURE(velocity_errors, pressure_errors);
	CHECK(velocity_errors[1] < 0.01);
	CHECK(pressure_errors[1] < 0.1 * rho);
	CHECK(std::log2(velocity_errors[0] / velocity_errors[1]) > 2.5);
	CHECK(std::log2(pressure_errors[0] / pressure_errors[1]) > 1.6);
}

TEST_CASE("a flow depends only on the ratio of viscosity and density", "[fluid][navier_stokes]")
{
	const std::string formulation = GENERATE("NavierStokes", "OperatorSplitting");
	const bool transient = formulation == "OperatorSplitting" || GENERATE(false, true);
	CAPTURE(formulation, transient);

	test::TempDirectory directory;
	const std::string mesh = directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 4));
	const auto solve = [&](const double scale) {
		json args = flow_scene(
			mesh, fluid(formulation, scale, 0.05 * scale),
			formulation == "NavierStokes" ? std::vector<int>{2, 1} : std::vector<int>{1, 1}, {"y*y", "x*(1-x)"});
		args["boundary_conditions"]["rhs"] = {"3*y", "-2*x*y"};
		if (transient)
			set_time(args, 0.02, 3);
		return primary_field(test::run_scene(args), 2);
	};
	const NodalField a = solve(1), b = solve(10);
	CHECK(a.values.norm() > 1);
	CHECK((a.values - b.values).norm() < 1e-8 * a.values.norm());
	CHECK(a.other.norm() > 0.1);
	CHECK((10 * a.other - b.other).norm() < 1e-7 * b.other.norm());
}

TEST_CASE("transient flows have the order of the time integrator", "[fluid][navier_stokes]")
{
	// u = e^t (y, x) solves the Navier-Stokes equations with p = -rho (e^t x y + e^2t (x^2 + y^2) / 2).
	// The time derivative of the discrete velocity is a gradient too, so the velocity is exact and the
	// pressure has the error of the time derivative.
	const std::string formulation = GENERATE("NavierStokes", "NavierStokesFSI");
	const int order = GENERATE(1, 2);
	CAPTURE(formulation, order);
	const double rho = 3;

	json material = fluid(formulation, rho, 0.1);
	std::vector<int> space_orders = {3, 2};
	if (formulation == "NavierStokesFSI")
	{
		material["mesh_displacement_space_id"] = 2;
		material["mesh_material"] = {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}};
		space_orders.push_back(1);
	}

	test::TempDirectory directory;
	const std::string mesh = directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 2));
	std::vector<double> pressure_errors;
	for (const int steps : {4, 8})
	{
		json args = flow_scene(mesh, material, space_orders, {"exp(t)*y", "exp(t)*x"});
		for (json &side : args["boundary_conditions"]["dirichlet_boundary"])
			side["fe_space"] = 0;
		if (formulation == "NavierStokesFSI")
			for (json side : on_all_sides(2, {0, 0}))
			{
				side["fe_space"] = 2;
				args["boundary_conditions"]["dirichlet_boundary"].push_back(side);
			}
		args["initial_conditions"]["solution"] = {{{"id", 1}, {"fe_space", 0}, {"value", {"y", "x"}}}};
		set_time(args, 0.2 / steps, steps, {{"type", "BDF"}, {"steps", order}});
		const auto result = test::run_scene(args);

		const double T = std::exp(0.2);
		CHECK(max_error(primary_field(result, 2), [&](const Eigen::RowVectorXd &x) {
				  return Eigen::RowVector2d(T * x(1), T * x(0));
			  })
			  < 1e-8);
		pressure_errors.push_back(max_pressure_error(result, [&](const Eigen::RowVectorXd &x) {
			return -rho * (T * x(0) * x(1) + T * T * x.squaredNorm() / 2);
		}));
	}
	CAPTURE(pressure_errors);
	CHECK(pressure_errors[1] < 0.02 * rho);
	CHECK(std::log2(pressure_errors[0] / pressure_errors[1]) > order - 0.2);
}

TEST_CASE("temperature of a thermoelastic body follows heated walls", "[thermoelastic]")
{
	// T = e^t cosh(x) solves the heat equation with rho * heat_capacity = conductivity
	test::TempDirectory directory;
	json args = test::small_scene(
		directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 4)),
		{{"type", "ThermoElasticity"},
		 {"elastic_material", {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}}},
		 {"alpha", 0},
		 {"T0", 0},
		 {"conductivity", 6},
		 {"heat_capacity", 3},
		 {"rho", 2},
		 {"displacement_space_id", 0},
		 {"temperature_space_id", 1}});
	args["space"]["discr_order"] = orders({1, 2});
	json &conditions = args["boundary_conditions"]["dirichlet_boundary"];
	conditions = json::array();
	for (int id = 1; id <= 4; ++id)
	{
		conditions.push_back({{"id", id}, {"fe_space", 0}, {"value", {0, 0}}});
		conditions.push_back({{"id", id}, {"fe_space", 1}, {"value", "exp(t)*cosh(x)"}});
	}
	args["initial_conditions"]["solution"] = {{{"id", 1}, {"fe_space", 1}, {"value", "cosh(x)"}}};
	args["solver"]["nonlinear"]["grad_norm_tol"] = 1e-11;
	set_time(args, 0.25 / 64, 64, {{"type", "BDF"}, {"steps", 2}});
	const auto result = test::run_scene(args);

	// the error of the interpolation is about 1e-4
	const NodalField temperature = field_at_centers(result, "temperature");
	CHECK(max_error(temperature, [](const Eigen::RowVectorXd &x) {
			  return Eigen::RowVectorXd::Constant(1, std::exp(0.25) * std::cosh(x(0)));
		  })
		  < 3e-4);
}

TEST_CASE("a fluid on a fixed mesh does not depend on the formulation", "[fluid][navier_stokes][fsi]")
{
	const json force = GENERATE(json({"8*y", "-9.81"}), json({"8*y*t", "-9.81*t"}));
	CAPTURE(force.dump());

	test::TempDirectory directory;
	const std::string mesh = directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 3));
	const auto solve = [&](const bool ale) {
		json material = fluid(ale ? "NavierStokesFSI" : "NavierStokes", 2, 0.1);
		if (ale)
		{
			material["mesh_displacement_space_id"] = 2;
			material["mesh_material"] = {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}};
		}
		json args = flow_scene(mesh, material, ale ? std::vector<int>{2, 1, 1} : std::vector<int>{2, 1}, {0, 0});
		args["boundary_conditions"]["rhs"] = {{{"fe_space", 0}, {"value", force}}};
		// the default quadrature is not exact for the force and the convection
		args["space"]["advanced"]["quadrature_order"] = 6;
		args["space"]["advanced"]["mass_quadrature_order"] = 6;
		set_time(args, 0.05, 3);
		return primary_field(test::run_scene(args), 2);
	};
	const NodalField fixed = solve(false), moving = solve(true);
	CHECK(fixed.values.norm() > 0.01);
	CHECK((moving.values - fixed.values).norm() < 1e-8 * fixed.values.norm());
	// the two formulations use a different average of the pressure
	const Eigen::ArrayXd difference = moving.other.head(16) - fixed.other.head(16);
	CHECK((difference - difference.mean()).matrix().norm() < 1e-8 * fixed.other.norm());
}

TEST_CASE("the average pressure couples only neighboring unknowns", "[fluid][fsi]")
{
	test::TempDirectory directory;
	std::vector<double> entries_per_column;
	for (const int n : {4, 8})
	{
		json material = fluid("NavierStokesFSI", 1, 0.1);
		material["mesh_displacement_space_id"] = 2;
		material["mesh_material"] = {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}};
		json args = flow_scene(
			directory.write(fmt::format("mesh{}.msh", n), test::grid_mesh(test::Cell::Triangle, n)),
			material, {2, 1, 1}, {0, 0});
		set_time(args, 0.05, 1);
		const auto result = test::run_scene(args);

		const auto data = test::VarFormTestAccess::navier_stokes_fsi_data(*result.state->variational_formulation);
		REQUIRE(data.average_pressure_form != nullptr);
		Eigen::VectorXd x = Eigen::VectorXd::Ones(result.solution.size());
		StiffnessMatrix hessian;
		data.average_pressure_form->second_derivative(x, hessian);
		entries_per_column.push_back(double(hessian.nonZeros()) / (data.pressure_ndof + data.mesh_displacement_ndof));
	}
	CAPTURE(entries_per_column);
	CHECK(entries_per_column[0] > 0);
	CHECK(entries_per_column[1] < 1.5 * entries_per_column[0]);
}

TEST_CASE("the level of the pressure is free only if no velocity can change the volume", "[fluid]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex, test::Cell::Prism);
	const int order = GENERATE(1, 2);
	CAPTURE(int(cell), order);
	const int dim = is_volume(cell) ? 3 : 2;

	test::TempDirectory directory;
	json args = test::small_scene(directory.write("mesh.msh", test::grid_mesh(cell, 2)), neo_hookean());
	args["space"]["discr_order"] = order;
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides(dim, std::vector<double>(dim, 0));
	const PressureProblem problem(args);
	const auto is_free = [&](const std::vector<int> &fixed_dofs) {
		varform::VarFormBoundaryState boundary = problem.data->boundary;
		boundary.boundary_nodes = fixed_dofs;
		return varform::internal::is_pressure_level_free(problem.data->mesh, problem.data->space, boundary, problem.data->boundary_samples);
	};

	const std::vector<int> all = problem.data->boundary.boundary_nodes;
	CHECK(is_free(all));
	CHECK_FALSE(is_free({}));

	// free nodes on the side x = 0, in the normal direction, or in all other directions
	const Eigen::VectorXd x = problem.interpolate([](const Eigen::VectorXd &p) { return Eigen::VectorXd::Constant(p.size(), p(0)); });
	std::vector<int> free_normal, free_tangent;
	for (const int dof : all)
	{
		const bool on_side = std::abs(x(dof)) < 1e-10;
		if (!on_side || dof % dim != 0)
			free_normal.push_back(dof);
		if (!on_side || dof % dim == 0)
			free_tangent.push_back(dof);
	}
	CHECK_FALSE(is_free(free_normal));
	if (dim == 2) // the edges of a cube belong to two sides
		CHECK_FALSE(is_free(free_tangent));
	std::vector<int> slip_wall;
	const Eigen::VectorXd y = problem.interpolate([](const Eigen::VectorXd &p) {
		const double distance = p.size() == 2 ? std::min(p(1), 1 - p(1)) : std::min({p(1), 1 - p(1), p(2), 1 - p(2)});
		return Eigen::VectorXd::Constant(p.size(), distance);
	});
	for (const int dof : all)
		if (std::abs(x(dof)) > 1e-10 || dof % dim == 0 || y(dof) < 1e-10)
			slip_wall.push_back(dof);
	CHECK(is_free(slip_wall));
}

TEST_CASE("the traction on an open boundary sets the pressure", "[fluid]")
{
	// Channel with the velocity 4 y (1 - y) and the pressure 8 mu (1 - x) plus the one at the open side x = 1
	const std::string formulation = GENERATE("Stokes", "NavierStokes");
	const bool fixed_tangent = GENERATE(false, true);
	const double pressure = GENERATE(0., 5.);
	const int n = GENERATE(2, 4); // with two cells, all elements at the open side touch a wall
	CAPTURE(formulation, fixed_tangent, pressure, n);

	test::TempDirectory directory;
	json args = flow_scene(
		directory.write("mesh.msh", test::grid_mesh(test::Cell::Quad, n)), fluid(formulation, 1, 0.5), {2, 1}, {"4*y*(1-y)", 0});
	json &conditions = args["boundary_conditions"];
	conditions["dirichlet_boundary"].erase(2); // x max
	if (fixed_tangent)
		conditions["dirichlet_boundary"].push_back({{"id", 3}, {"value", {0, 0}}, {"dimension", {false, true}}});
	if (pressure != 0)
		conditions["neumann_boundary"] = {{{"id", 3}, {"value", {-pressure, 0}}}};

	const auto result = test::run_scene(args);
	CHECK(max_error(primary_field(result, 2), [](const Eigen::RowVectorXd &x) {
			  return Eigen::RowVector2d(4 * x(1) * (1 - x(1)), 0);
		  })
		  < 1e-8);
	CHECK(max_error(field_at_centers(result, "pressure"), [&](const Eigen::RowVectorXd &x) {
			  return Eigen::RowVectorXd::Constant(1, pressure + 4 * (1 - x(0)));
		  })
		  < 1e-7);
}

TEST_CASE("conditions on the pressure and unstable orders of a fluid are reported", "[fluid]")
{
	const std::string formulation = GENERATE("Stokes", "NavierStokes");
	CAPTURE(formulation);
	test::TempDirectory directory;
	json args = flow_scene(
		directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 2)), fluid(formulation, 1, 1), {2, 1}, {0, 0});

	SECTION("conditions")
	{
		const std::string field = GENERATE("dirichlet_boundary", "neumann_boundary", "nodal_neumann_boundary");
		CAPTURE(field);
		json &entries = args["boundary_conditions"][field];
		if (!entries.is_array())
			entries = json::array();
		entries.push_back({{"id", 3}, {"fe_space", 1}, {"value", {0, 0}}});
		State state;
		REQUIRE_THROWS_WITH(state.init(args, true), ContainsSubstring("boundary_conditions." + field) && ContainsSubstring("fe_space 1"));
	}
	SECTION("orders")
	{
		const auto message = [&]() {
			State state;
			state.init(args, true);
			state.load_mesh();
			LogCapture log;
			test::VarFormTestAccess::prepare(*state.variational_formulation);
			return log.text();
		};
		CHECK(message() == "");
		args["space"]["discr_order"] = 2;
		CHECK_THAT(message(), ContainsSubstring("order"));
		args["space"]["discr_order"] = orders({1, 2});
		CHECK_THAT(message(), ContainsSubstring("order"));
	}
}

TEST_CASE("indefinite systems use a suitable linear solver by default", "[fluid][solver]")
{
	test::TempDirectory directory;
	const std::string mesh = directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 2));

	SECTION("Stokes")
	{
		// u = (y^2, 0) and p = 2 mu x
		json args = flow_scene(mesh, fluid("Stokes", 1, 3), {2, 1}, {"y*y", 0});
		args["solver"].erase("linear");
		if (GENERATE(false, true))
		{
			args["materials"]["id"] = 1;
			args["materials"] = json::array({args["materials"]});
		}
		const auto result = test::run_scene(args);
		CHECK_THAT(result.state->args["solver"]["linear"]["solver"].get<std::string>(), ContainsSubstring("LU"));
		CHECK(max_error(primary_field(result, 2), [](const Eigen::RowVectorXd &x) { return Eigen::RowVector2d(x(1) * x(1), 0); }) < 1e-10);
		CHECK(max_pressure_error(result, [](const Eigen::RowVectorXd &x) { return 6 * x(0); }) < 1e-9);
	}
	SECTION("solver of the user")
	{
		json args = flow_scene(mesh, fluid("Stokes", 1, 3), {2, 1}, {"y*y", 0});
		args["solver"]["linear"] = {{"solver", "Eigen::PartialPivLU"}};
		State state;
		state.init(args, true);
		CHECK(state.args["solver"]["linear"]["solver"] == "Eigen::PartialPivLU");
	}
	SECTION("a solver that fails")
	{
		json args = flow_scene(mesh, fluid("Stokes", 1, 3), {2, 1}, {"y*y", 0});
		args["solver"]["linear"] = {{"solver", "Eigen::ConjugateGradient"}, {"Eigen::ConjugateGradient", {{"max_iter", 2}}}};
		REQUIRE_THROWS(test::run_scene(args));
	}
}

TEST_CASE("wrong solutions of linear systems are detected", "[solver]")
{
	const double scale = GENERATE(1e-9, 1., 1e9);
	CAPTURE(scale);
	StiffnessMatrix A(3, 3);
	A.insert(0, 1) = A.insert(1, 0) = scale;
	A.insert(2, 2) = -2 * scale;
	const Eigen::Vector3d x(1, 2, 3);
	const Eigen::VectorXd b = A * x;
	CHECK_NOTHROW(varform::internal::check_linear_solution(A, x, b, "test"));
	CHECK_NOTHROW(varform::internal::check_linear_solution(A, Eigen::Vector3d(1 + 1e-9, 2, 3), b, "test"));
	CHECK_NOTHROW(varform::internal::check_linear_solution(A, Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero(), "test"));
	CHECK_THROWS(varform::internal::check_linear_solution(A, Eigen::Vector3d(1.01, 2, 3), b, "test"));
	CHECK_THROWS(varform::internal::check_linear_solution(A, Eigen::Vector3d::Constant(std::nan("")), b, "test"));
}

TEST_CASE("the right-hand side of a fluid is an acceleration", "[fluid][units]")
{
	test::TempDirectory directory;
	json args = flow_scene(
		directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 2)), fluid("Stokes", 2, 1), {2, 1}, {0, 0});
	args["boundary_conditions"]["rhs"] = {0, {{"value", 9810}, {"unit", "mm/s^2"}}};
	const auto result = test::run_scene(args);
	CHECK(primary_field(result, 2).values.cwiseAbs().maxCoeff() < 1e-10);
	CHECK(max_pressure_error(result, [](const Eigen::RowVectorXd &x) { return -2 * 9.81 * x(1); }) < 1e-9);
}

TEST_CASE("materials that cannot be combined are reported", "[state]")
{
	test::TempDirectory directory;
	json laplacian = {{"id", 1}, {"type", "Laplacian"}}, stokes = fluid("Stokes", 1, 1);
	stokes["id"] = 2;
	const json args = test::small_scene(
		directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 2)), json::array({laplacian, stokes}));
	State state;
	REQUIRE_THROWS_WITH(state.init(args, true), ContainsSubstring("Laplacian") && ContainsSubstring("Stokes"));
}

TEST_CASE("a restarted computation keeps all unknowns", "[checkpoint]")
{
	const std::string formulation = GENERATE("Stokes", "NavierStokes", "OperatorSplitting", "Bilaplacian");
	CAPTURE(formulation);

	test::TempDirectory directory;
	const std::string mesh = directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 3));
	json args;
	if (formulation == "Bilaplacian")
	{
		args = test::small_scene(mesh, {{"type", formulation}, {"solution_space_id", 0}, {"auxiliary_space_id", 1}});
		args["space"]["discr_order"] = 2;
		args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides(2, "x*y*y*(1+t)");
	}
	else
	{
		args = flow_scene(
			mesh, fluid(formulation, 2, 0.1),
			formulation == "OperatorSplitting" ? std::vector<int>{1, 1} : std::vector<int>{2, 1}, {"y*y", "x*(1+t)"});
	}
	set_time(args, 0.01, 2);
	args["output"]["directory"] = directory.path().string();
	args["output"]["checkpoint"]["path"] = "checkpoint-{:d}.h5";
	const auto result = test::run_scene(args);
	REQUIRE(primary_field(result, formulation == "Bilaplacian" ? 1 : 2).other.norm() > 0.1);

	// No time step is left after the last checkpoint
	const io::CheckpointReader checkpoint((directory.path() / "checkpoint-2.h5").string());
	State restarted;
	restarted.init(checkpoint.config(), checkpoint, true);
	restarted.load_mesh();
	Eigen::MatrixXd solution;
	restarted.solve(solution);
	REQUIRE(solution.rows() == result.solution.rows());
	CHECK((solution - result.solution).norm() < 1e-12 * result.solution.norm());
}

namespace
{
	json bilaplacian_scene(const test::TempDirectory &directory, const test::Cell cell, const int n, const int order)
	{
		json args = test::small_scene(
			directory.write(fmt::format("mesh{}.msh", n), test::grid_mesh(cell, n)),
			{{"type", "Bilaplacian"}, {"solution_space_id", 0}, {"auxiliary_space_id", 1}});
		args["space"]["discr_order"] = order;
		return args;
	}

	/// Normal derivative of x^2 + 3 x y on the sides of the unit square
	json normal_derivatives()
	{
		return {
			{{"id", 1}, {"value", "-3*y"}},
			{{"id", 2}, {"value", "-3*x"}},
			{{"id", 3}, {"value", "2 + 3*y"}},
			{{"id", 4}, {"value", "3*x"}}};
	}
} // namespace

TEST_CASE("the auxiliary matrix of a bilaplacian is a mass matrix", "[bilaplacian]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet);
	const int order = GENERATE(1, 2);
	const int cache_size = GENERATE(0, 900000);
	CAPTURE(int(cell), order, cache_size);

	test::TempDirectory directory;
	json args = bilaplacian_scene(directory, cell, 2, order);
	const bool is_volume = cell == test::Cell::Tet;
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides(is_volume ? 3 : 2, 0);
	args["boundary_conditions"]["rhs"] = 1;
	args["solver"]["advanced"]["cache_size"] = cache_size;
	args["output"]["data"]["full_mat"] = (directory.path() / "matrix.mtx").string();
	test::run_scene(args);

	StiffnessMatrix matrix;
	REQUIRE(Eigen::loadMarket(matrix, (directory.path() / "matrix.mtx").string()));
	const int n = matrix.rows() / 2;
	const Eigen::MatrixXd mass = Eigen::MatrixXd(matrix).bottomRightCorner(n, n);
	CHECK(mass.sum() == Approx(1)); // the area or volume
	const Eigen::VectorXd eigenvalues = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(mass).eigenvalues();
	CHECK(eigenvalues.minCoeff() > 1e-3 * eigenvalues.maxCoeff());
}

TEST_CASE("bilaplacian with a given normal derivative", "[bilaplacian]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad);
	const bool name_space = GENERATE(false, true);
	const bool transient = GENERATE(false, true);
	CAPTURE(int(cell), name_space, transient);

	// u = x^2 + 3 x y and its constant Laplacian are in the finite element spaces
	test::TempDirectory directory;
	json args = bilaplacian_scene(directory, cell, 3, 2);
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides(2, "x*x + 3*x*y");
	args["boundary_conditions"]["neumann_boundary"] = normal_derivatives();
	if (name_space)
	{
		for (json &side : args["boundary_conditions"]["dirichlet_boundary"])
			side["fe_space"] = 0;
		for (json &side : args["boundary_conditions"]["neumann_boundary"])
			side["fe_space"] = 1;
	}
	if (transient)
	{
		args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", "x*x + 3*x*y"}}};
		set_time(args, 0.01, 3);
	}

	const NodalField u = primary_field(test::run_scene(args), 1);
	CHECK(max_error(u, [](const Eigen::RowVectorXd &x) {
			  return Eigen::RowVectorXd::Constant(1, x(0) * x(0) + 3 * x(0) * x(1));
		  })
		  < 1e-9);
	CHECK((u.other.cwiseAbs().array() - 2).abs().maxCoeff() < 1e-8);
}

TEST_CASE("the normal derivative of a bilaplacian can depend on the time", "[bilaplacian]")
{
	// u = t (x^2 + 3 x y) solves u_t + bilaplacian(u) = f with f = u_t, and backward Euler is exact
	test::TempDirectory directory;
	json args = bilaplacian_scene(directory, test::Cell::Triangle, 3, 2);
	json &conditions = args["boundary_conditions"];
	conditions["dirichlet_boundary"] = on_all_sides(2, "t*(x*x + 3*x*y)");
	conditions["neumann_boundary"] = normal_derivatives();
	for (json &side : conditions["neumann_boundary"])
		side["value"] = "t*(" + side["value"].get<std::string>() + ")";
	conditions["rhs"] = "x*x + 3*x*y";
	set_time(args, 0.1, 3);
	CHECK(max_error(primary_field(test::run_scene(args), 1), [](const Eigen::RowVectorXd &x) {
			  return Eigen::RowVectorXd::Constant(1, 0.3 * (x(0) * x(0) + 3 * x(0) * x(1)));
		  })
		  < 1e-9);
}

TEST_CASE("the time-dependent bilaplacian smooths the solution", "[bilaplacian]")
{
	// cos(pi x) cos(pi y) exp(-4 pi^4 t) solves u_t + bilaplacian(u) = 0 with a zero normal derivative
	const double rate = 4 * std::pow(3.14159265358979323846, 4);
	test::TempDirectory directory;
	std::vector<double> errors;
	for (const int steps : {8, 16})
	{
		json args = bilaplacian_scene(directory, test::Cell::Triangle, 8, 2);
		args["boundary_conditions"]["dirichlet_boundary"] =
			on_all_sides(2, fmt::format("cos(pi*x)*cos(pi*y)*exp(-{:.17g}*t)", rate));
		args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", "cos(pi*x)*cos(pi*y)"}}};
		set_time(args, 1 / rate / steps, steps);
		errors.push_back(max_error(primary_field(test::run_scene(args), 1), [](const Eigen::RowVectorXd &x) {
			const double pi = 3.14159265358979323846;
			return Eigen::RowVectorXd::Constant(1, std::cos(pi * x(0)) * std::cos(pi * x(1)) * std::exp(-1.));
		}));
	}
	CAPTURE(errors);
	CHECK(errors[0] < 0.005);
	CHECK(errors[1] < errors[0]);
}

TEST_CASE("the time-dependent bilaplacian converges to the static solution", "[bilaplacian]")
{
	test::TempDirectory directory;
	json args = bilaplacian_scene(directory, test::Cell::Triangle, 4, 2);
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides(2, "x*y*y");
	args["boundary_conditions"]["neumann_boundary"] = {{{"id", 3}, {"value", "y"}}};
	args["boundary_conditions"]["rhs"] = "100*(1+x)";
	const Eigen::MatrixXd expected = test::run_scene(args).solution;

	// the slowest mode of the clamped plate decays with exp(-1295 t)
	set_time(args, 2e-3, 30);
	const Eigen::MatrixXd solution = test::run_scene(args).solution;
	CHECK(expected.norm() > 1);
	CHECK((solution - expected).norm() < 1e-8 * expected.norm());
}

TEST_CASE("point load of a bilaplacian", "[bilaplacian]")
{
	test::TempDirectory directory;
	json args = bilaplacian_scene(directory, test::Cell::Triangle, 4, 2);
	args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides(2, 0);

	json load = args;
	load["geometry"]["point_selection"] = {{{"id", 9}, {"box", {{0.4, 0.4}, {0.6, 0.6}}}, {"boundary_only", false}}};
	json &nodal = load["boundary_conditions"]["nodal_neumann_boundary"];
	nodal = {{{"id", 9}, {"value", 2}}};
	const NodalField u = primary_field(test::run_scene(load), 1);
	nodal[0]["fe_space"] = 0;
	const NodalField named = primary_field(test::run_scene(load), 1);
	args["boundary_conditions"]["rhs"] = 1;
	const NodalField v = primary_field(test::run_scene(args), 1);

	// As in the other formulations a point load has the opposite sign of rhs. Both u and v are deflections
	// of the same plate, so by Betti's theorem the work of rhs in u is the work of the point load in v.
	int center = 0;
	for (int i = 0; i < u.points.rows(); ++i)
		if ((u.points.row(i) - Eigen::RowVector2d(0.5, 0.5)).norm() < 1e-10)
			center = i;
	const auto data = [](const NodalField &f, const int i) { return f.values(i, 0); };
	CHECK(data(u, center) < 0);
	CHECK(data(v, center) > 0);
	CHECK((u.values - named.values).norm() < 1e-12 * u.values.norm());

	// integral of a quadratic function: 1/3 of the area times the sum over the edge midpoints
	double work = 0;
	for (int i = 0; i < u.points.rows(); ++i)
	{
		const Eigen::RowVector2d x = u.points.row(i) * 8;
		const bool vertex = std::lround(x(0)) % 2 == 0 && std::lround(x(1)) % 2 == 0;
		const bool boundary = x.minCoeff() < 1e-10 || x.maxCoeff() > 8 - 1e-10;
		if (!vertex)
			work -= u.values(i, 0) * (boundary ? 1 : 2) / 3 / 32;
	}
	CHECK(work == Approx(2 * v.values(center, 0)));
}

TEST_CASE("conditions on the wrong space of a bilaplacian are reported", "[bilaplacian]")
{
	test::TempDirectory directory;
	json args = bilaplacian_scene(directory, test::Cell::Triangle, 2, 2);
	json &conditions = args["boundary_conditions"];
	std::string expected;
	SECTION("Dirichlet")
	{
		conditions["dirichlet_boundary"] = {{{"id", 1}, {"value", 0}, {"fe_space", 1}}};
		expected = "dirichlet_boundary";
	}
	SECTION("Neumann")
	{
		conditions["neumann_boundary"] = {{{"id", 1}, {"value", 0}, {"fe_space", 0}}};
		expected = "neumann_boundary";
	}
	SECTION("nodal Neumann")
	{
		conditions["nodal_neumann_boundary"] = {{{"id", 1}, {"value", 0}, {"fe_space", 1}}};
		expected = "nodal_neumann_boundary";
	}
	State state;
	REQUIRE_THROWS_WITH(state.init(args, true), ContainsSubstring(expected));
}

namespace
{
	/// Fluid in the lower half of the unit square with a moving bottom, below a solid that is fixed at the top
	json fsi_scene(const test::TempDirectory &directory, const test::Cell cell)
	{
		json material = fluid("NavierStokesFSI", 1, 0.1);
		material["mesh_displacement_space_id"] = 2;
		material["displacement_space_id"] = 3;
		material["fluid_geometry_id"] = 1;
		material["solid_geometry_id"] = 2;
		material["mesh_material"] = {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}};
		material["solid_material"] = {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}, {"rho", 1}};

		const int dim = is_volume(cell) ? 3 : 2;
		const auto body = [](const Eigen::Vector3d &x) { return x(1) < 0.5 ? 1 : 2; };
		json args = test::small_scene(directory.write("fsi.msh", test::grid_mesh(cell, 2, nullptr, body)), material);
		args["geometry"]["geometry_selection"] = {{"same_as_volume", true}};
		args["space"]["discr_order"] = orders({2, 1, 1, 1});

		std::vector<json> zero(dim, 0), moving(dim, 0);
		moving[0] = "0.1*t*x*(1-x)";
		json &conditions = args["boundary_conditions"]["dirichlet_boundary"];
		conditions = json::array();
		for (int id = 1; id <= 2 * dim; ++id)
		{
			if (id != 4)
			{
				conditions.push_back({{"id", id}, {"fe_space", 0}, {"value", id == 2 ? moving : zero}});
				conditions.push_back({{"id", id}, {"fe_space", 2}, {"value", zero}});
			}
		}
		conditions.push_back({{"id", 4}, {"fe_space", 3}, {"value", zero}});
		set_time(args, 0.01, 2);
		return args;
	}
} // namespace

TEST_CASE("conditions without a finite element space reach the solid of FSI", "[fsi]")
{
	test::TempDirectory directory;
	json args = fsi_scene(directory, test::Cell::Triangle);
	json &conditions = args["boundary_conditions"]["dirichlet_boundary"];
	const bool explicit_id = GENERATE(false, true);
	conditions.erase(conditions.size() - 1);
	conditions.push_back({{"id", 4}, {"value", {"0.5*t", 0}}});
	if (explicit_id)
		conditions.back()["fe_space"] = -1;
	args["initial_conditions"]["velocity"] = {{{"id", 2}, {"value", {0.5, 0}}}};

	const auto result = test::run_scene(args);
	const auto data = test::VarFormTestAccess::navier_stokes_fsi_data(*result.state->variational_formulation);
	const auto solid = test::VarFormTestAccess::debug_data(*data.solid_varform);
	const Eigen::MatrixXd displacement = utils::unflatten(
		result.solution.middleRows(data.solid_displacement_offset, data.solid_displacement_ndof), 2);
	int n_top = 0;
	for (const basis::ElementBases &element : *solid.bases)
		for (const basis::Basis &b : element.bases)
			if (std::abs(b.global()[0].node(1) - 1) < 1e-10)
			{
				CHECK((displacement.row(b.global()[0].index) - Eigen::RowVector2d(0.01, 0)).norm() < 1e-9);
				++n_top;
			}
	CHECK(n_top > 0);
}

TEST_CASE("the forms on a moving mesh do not depend on the number of threads", "[fsi]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad);
	CAPTURE(int(cell));
	test::TempDirectory directory;
	const auto result = test::run_scene(fsi_scene(directory, cell));
	const auto data = test::VarFormTestAccess::navier_stokes_fsi_data(*result.state->variational_formulation);
	const Eigen::VectorXd x = result.solution + 1e-3 * Eigen::VectorXd::NullaryExpr(result.solution.size(), [](const Eigen::Index i) { return std::sin(1. + 3. * i); });

	// One node of the last element far away inverts the elements around it.
	Eigen::VectorXd inverted = x;
	const int node = data.mesh_displacement_bases->back().bases[0].global()[0].index;
	inverted(data.velocity_ndof + data.pressure_ndof + 2 * node) += 10;

	std::vector<Eigen::VectorXd> residuals;
	std::vector<StiffnessMatrix> jacobians;
	const int n_threads = utils::NThread::get().num_threads();
	for (const int threads : {1, 8})
	{
		CAPTURE(threads);
		utils::NThread::get().set_num_threads(threads);
		residuals.emplace_back();
		jacobians.emplace_back();
		data.ale_form->first_derivative(x, residuals.back());
		data.ale_form->second_derivative(x, jacobians.back());
		CHECK(data.ale_form->is_step_valid(x, x));
		CHECK(!data.ale_form->is_step_valid(x, inverted));
	}
	utils::NThread::get().set_num_threads(n_threads);
	CHECK(residuals[0].norm() > 0);
	CHECK((residuals[0] - residuals[1]).norm() < 1e-13 * residuals[0].norm());
	CHECK(jacobians[0].nonZeros() == jacobians[1].nonZeros());
	CHECK((jacobians[0] - jacobians[1]).norm() < 1e-13 * jacobians[0].norm());

	// The derivative of the residual along a direction
	const Eigen::VectorXd direction = Eigen::VectorXd::NullaryExpr(x.size(), [](const Eigen::Index i) { return std::cos(2. + 5. * i); });
	Eigen::VectorXd plus, minus;
	data.ale_form->first_derivative(x + 1e-5 * direction, plus);
	data.ale_form->first_derivative(x - 1e-5 * direction, minus);
	const Eigen::VectorXd expected = (plus - minus) / 2e-5;
	CHECK((jacobians[1] * direction - expected).norm() < 1e-6 * expected.norm());
}

TEST_CASE("obstacles reach the solid of FSI", "[fsi][contact]")
{
	test::TempDirectory directory;
	json args = fsi_scene(directory, test::Cell::Triangle);
	json obstacle = {
		{"mesh", directory.write("obstacle.msh", test::grid_mesh(test::Cell::Triangle, 1, [](const Eigen::Vector3d &x) { return Eigen::Vector3d(x(0), x(1) + 5, 0); }))},
		{"is_obstacle", true}};
	args["geometry"] = json::array({args["geometry"], obstacle});

	SECTION("contact")
	{
		args["contact"] = {{"enabled", true}, {"dhat", 1e-3}};
		const auto result = test::run_scene(args);
		CHECK(test::VarFormTestAccess::debug_data(test::VarFormTestAccess::fsi_solid(*result.state->variational_formulation)).n_obstacle_vertices == 4);
		CHECK(result.solution.allFinite());
	}
	SECTION("formulation without obstacles")
	{
		args["materials"] = {{"type", "Laplacian"}};
		args.erase("time");
		args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides(2, 0);
		args["space"]["discr_order"] = 1;
		args["geometry"][0].erase("geometry_selection");
		State state;
		state.init(args, true);
		LogCapture log;
		state.load_mesh();
		CHECK_THAT(log.text(), ContainsSubstring("obstacle"));
	}
}

TEST_CASE("the solid of FSI has the options that the mesh requires", "[fsi]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad);
	CAPTURE(int(cell));
	test::TempDirectory directory;
	json args = fsi_scene(directory, cell);
	args["solver"]["advanced"]["check_inversion"] = "Conservative";
	State state;
	state.init(args, true);
	state.load_mesh();

	const json &fluid_args = test::VarFormTestAccess::args(*state.variational_formulation);
	const json &solid_args = test::VarFormTestAccess::args(test::VarFormTestAccess::fsi_solid(*state.variational_formulation));
	for (const std::string option : {
			 "/solver/advanced/check_inversion", "/space/advanced/use_corner_quadrature",
			 "/space/advanced/count_flipped_els_continuous", "/output/paraview/options/jacobian_validity"})
	{
		CAPTURE(option);
		CHECK(solid_args.at(json::json_pointer(option)) == fluid_args.at(json::json_pointer(option)));
	}
	if (cell == test::Cell::Quad)
		CHECK(solid_args.at("/solver/advanced/check_inversion"_json_pointer) == "Discrete");
}

TEST_CASE("FSI with two meshes is only for 2D", "[fsi]")
{
	const auto cell = GENERATE(test::Cell::Tet, test::Cell::Hex);
	test::TempDirectory directory;
	State state;
	state.init(fsi_scene(directory, cell), true);
	REQUIRE_THROWS_WITH(state.load_mesh(), ContainsSubstring("2D"));
}

TEST_CASE("the files of the solid of FSI are numbered like those of the fluid", "[fsi][checkpoint]")
{
	test::TempDirectory directory;
	json args = fsi_scene(directory, test::Cell::Triangle);
	set_time(args, 0.01, 3);
	args["output"]["directory"] = (directory.path() / "first").string();
	args["output"]["paraview"]["file_name"] = "sim.pvd";
	args["output"]["advanced"]["save_time_sequence"] = true;
	args["output"]["checkpoint"]["path"] = "checkpoint-{:d}.h5";
	test::run_scene(args);

	const io::CheckpointReader checkpoint((directory.path() / "first" / "checkpoint-2.h5").string());
	json restart_args = checkpoint.config();
	restart_args["output"]["directory"] = (directory.path() / "second").string();
	State restarted;
	restarted.init(restart_args, checkpoint, true);
	restarted.load_mesh();
	Eigen::MatrixXd solution;
	restarted.solve(solution);

	const auto frames = [&](const std::string &folder, const bool solid) {
		std::set<std::string> result;
		for (const auto &file : std::filesystem::recursive_directory_iterator(directory.path() / folder))
		{
			const std::string name = file.path().stem().string();
			const size_t step = name.find("step_");
			if (file.path().extension() == ".vtu" && step != std::string::npos && (name.find("solid") != std::string::npos) == solid)
				result.insert(name.substr(step));
		}
		return result;
	};
	const std::set<std::string> fluid_frames = frames("second", false), solid_frames = frames("second", true);
	REQUIRE(fluid_frames.count("step_3") == 1);
	CHECK(solid_frames == fluid_frames);
	for (const std::string &frame : fluid_frames)
		CHECK(frames("first", true).count(frame) == 1);
}

namespace
{
	json splitting_scene(const std::string &mesh, const json &velocity, const double rho = 1, const double viscosity = 0.1)
	{
		return flow_scene(mesh, fluid("OperatorSplitting", rho, viscosity), {1, 1}, velocity);
	}

	/// The solver of a prepared scene, for tests of its single steps
	struct SplittingSolver
	{
		SplittingSolver(const json &args)
		{
			state.init(args, true);
			state.load_mesh();
			test::VarFormTestAccess::prepare(*state.variational_formulation);
			data = test::VarFormTestAccess::debug_data(*state.variational_formulation);
			dim = data.mesh->dimension();
			shape = (*data.geometry_bases)[0].bases.size();
			if (dim == 2)
				shape == 3 ? autogen::p_nodes_2d(1, local_points) : autogen::q_nodes_2d(1, local_points);
			else
				shape == 4 ? autogen::p_nodes_3d(1, local_points) : autogen::q_nodes_3d(1, local_points);
			solver = std::make_unique<solver::OperatorSplittingSolver>(
				*data.mesh, shape, int(data.bases->size()), *data.total_local_boundary, std::vector<int>());
		}

		Eigen::MatrixXd constant_velocity(const Eigen::VectorXd &v) const
		{
			return v.replicate(data.n_bases, 1);
		}

		State state;
		test::VarFormDebugData data;
		int dim, shape;
		Eigen::MatrixXd local_points;
		std::unique_ptr<solver::OperatorSplittingSolver> solver;
	};

	json linear_scene(const test::TempDirectory &directory, const test::GridMesh &mesh)
	{
		json args = test::small_scene(directory.write("mesh.msh", mesh), fluid("OperatorSplitting", 1, 0.1));
		const int dim = is_volume(mesh.type) ? 3 : 2;
		args["boundary_conditions"]["dirichlet_boundary"] = on_all_sides(dim, std::vector<double>(dim, 0));
		args["space"]["discr_order"] = 1;
		set_time(args, 0.1, 1);
		return args;
	}
} // namespace

TEST_CASE("operator splitting applies the body force once per node", "[fluid][operator_splitting]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex);
	CAPTURE(int(cell));
	test::TempDirectory directory;
	const int dim = is_volume(cell) ? 3 : 2;
	json args = linear_scene(directory, test::grid_mesh(cell, 2, nullptr, [](const Eigen::Vector3d &x) { return x(0) < 0.5 ? 1 : 2; }));
	const std::vector<double> left(dim, 3.), right(dim, 5.);
	args["boundary_conditions"]["rhs"] = {{{"id", 1}, {"value", left}}, {{"id", 2}, {"value", right}}};
	const SplittingSolver splitting(args);

	Eigen::MatrixXd velocity = splitting.constant_velocity(Eigen::VectorXd::Constant(dim, 0.25));
	splitting.solver->external_force(
		*splitting.data.mesh, *splitting.data.assembler, *splitting.data.geometry_bases, *splitting.data.bases, 0.1, velocity,
		splitting.local_points, test::VarFormTestAccess::problem(*splitting.state.variational_formulation), 0, 0);
	for (const basis::ElementBases &element : *splitting.data.bases)
		for (const basis::Basis &b : element.bases)
		{
			const auto &g = b.global()[0];
			const double value = velocity(g.index * dim);
			// the same sign as in the other formulations: rho du/dt = ... - rho rhs
			if (g.node(0) < 0.4)
				CHECK(value == Approx(0.25 - 0.3));
			else if (g.node(0) > 0.6)
				CHECK(value == Approx(0.25 - 0.5));
			else
				CHECK((value < 0.25 - 0.3 && value > 0.25 - 0.5));
		}
}

TEST_CASE("operator splitting has the hydrostatic pressure of a fluid at rest", "[fluid][operator_splitting]")
{
	test::TempDirectory directory;
	std::vector<double> pressure_errors, velocities;
	for (const int n : {8, 16})
	{
		json args = splitting_scene(
			directory.write(fmt::format("mesh{}.msh", n), test::grid_mesh(test::Cell::Quad, n)), {0, 0}, 3);
		args["boundary_conditions"]["rhs"] = {0, 9.81};
		set_time(args, 0.01, 1);
		const auto result = test::run_scene(args);
		pressure_errors.push_back(max_pressure_error(result, [](const Eigen::RowVectorXd &x) { return -3 * 9.81 * x(1); }));
		velocities.push_back(primary_field(result, 2).values.rowwise().norm().mean() / (9.81 * 0.01));
	}
	CAPTURE(pressure_errors, velocities);
	CHECK(pressure_errors[1] < 0.1 * 3 * 9.81);
	CHECK(pressure_errors[1] < 0.8 * pressure_errors[0]);
	CHECK(velocities[1] < 0.1);
	CHECK(velocities[1] < 0.8 * velocities[0]);
}

TEST_CASE("operator splitting uses the viscosity of every body", "[fluid][operator_splitting]")
{
	// Couette flow of two layers with the viscosities 1 and 3
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad);
	CAPTURE(int(cell));
	test::TempDirectory directory;
	const std::string velocity = "min(1.5*y, 0.5 + 0.5*y)";
	json args = splitting_scene(
		directory.write("mesh.msh", test::grid_mesh(cell, 4, nullptr, [](const Eigen::Vector3d &x) { return x(1) < 0.5 ? 1 : 2; })),
		{velocity, 0});
	json lower = fluid("OperatorSplitting", 1, 1), upper = fluid("OperatorSplitting", 1, 3);
	lower["id"] = 1;
	upper["id"] = 2;
	args["materials"] = {lower, upper};
	args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", {velocity, 0}}}, {{"id", 2}, {"value", {velocity, 0}}}};
	set_time(args, 0.05, 5);
	CHECK(max_error(primary_field(test::run_scene(args), 2), [](const Eigen::RowVectorXd &x) {
			  return Eigen::RowVector2d(std::min(1.5 * x(1), 0.5 + 0.5 * x(1)), 0);
		  })
		  < 1e-10);
}

TEST_CASE("operator splitting has zero pressure on open boundaries", "[fluid][operator_splitting]")
{
	// Channel with the parabolic velocity 4 y (1 - y) and the pressure 8 mu (1 - x)
	test::TempDirectory directory;
	json args = splitting_scene(
		directory.write("mesh.msh", test::grid_mesh(test::Cell::Quad, 10)), {"4*y*(1-y)", 0}, 2, 0.5);
	args["boundary_conditions"]["dirichlet_boundary"].erase(2); // x max
	args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", {"4*y*(1-y)", 0}}}};
	set_time(args, 0.02, 40);
	const auto result = test::run_scene(args);
	CHECK(max_error(primary_field(result, 2), [](const Eigen::RowVectorXd &x) {
			  return Eigen::RowVector2d(4 * x(1) * (1 - x(1)), 0);
		  })
		  < 0.1);
	const NodalField pressure = field_at_centers(result, "pressure");
	CHECK(max_error(pressure, [](const Eigen::RowVectorXd &x) { return Eigen::RowVectorXd::Constant(1, 4 * (1 - x(0))); }) < 0.6);
}

TEST_CASE("operator splitting transports the velocity through open boundaries", "[fluid][operator_splitting]")
{
	test::TempDirectory directory;
	json args = splitting_scene(directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 4)), {0, 0});
	args["boundary_conditions"].erase("dirichlet_boundary");
	args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", {1, 0.5}}}};
	set_time(args, 0.1, 3);
	const auto result = test::run_scene(args);
	CHECK(max_error(primary_field(result, 2), [](const Eigen::RowVectorXd &x) { return Eigen::RowVector2d(1, 0.5); }) < 1e-10);
	CHECK(primary_field(result, 2).other.cwiseAbs().maxCoeff() < 1e-9);
}

TEST_CASE("operator splitting has separate orders for velocity and pressure", "[fluid][operator_splitting]")
{
	test::TempDirectory directory;
	const std::string mesh = directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 3));
	json args = splitting_scene(mesh, {"y*y", 0});
	args["space"]["discr_order"] = orders({2, 1});
	args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", {"y*y", 0}}}};
	set_time(args, 0.01, 2);
	const auto result = test::run_scene(args);
	CHECK(primary_field(result, 2).points.rows() == 7 * 7);
	const int n_pressure = 4 * 4;
	CHECK(result.solution.rows() == 2 * 7 * 7 + n_pressure + 1);
	CHECK(max_error(primary_field(result, 2), [](const Eigen::RowVectorXd &x) { return Eigen::RowVector2d(x(1) * x(1), 0); }) < 0.05);

	args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", 3}, {"fe_space", 1}, {"value", {0, 0}}});
	State state;
	REQUIRE_THROWS_WITH(state.init(args, true), ContainsSubstring("fe_space 1"));
}

TEST_CASE("operator splitting reports inputs that it does not support", "[fluid][operator_splitting]")
{
	test::TempDirectory directory;
	json args = linear_scene(directory, test::grid_mesh(test::Cell::Triangle, 2));
	std::string expected;
	SECTION("traction")
	{
		args["boundary_conditions"]["neumann_boundary"] = {{{"id", 1}, {"value", {1, 0}}}};
		expected = "neumann_boundary";
	}
	SECTION("single components")
	{
		args["boundary_conditions"]["dirichlet_boundary"][0]["dimension"] = {true, false};
		expected = "all components";
	}
	SECTION("prisms")
	{
		args = linear_scene(directory, test::grid_mesh(test::Cell::Prism, 1));
		expected = "triangles, quads, tets, and hexes";
	}
	SECTION("curved elements")
	{
		args["space"]["discr_order"] = 2;
		args["space"]["advanced"]["isoparametric"] = true;
		expected = "linear geometry";
	}
	SECTION("basis")
	{
		args["space"]["discr_order"] = 2;
		args["space"]["basis_type"] = "Bernstein";
		expected = "Lagrange";
	}
	SECTION("particles with quadratic velocity")
	{
		args["space"]["discr_order"] = 2;
		args["space"]["advanced"]["use_particle_advection"] = true;
		expected = "use_particle_advection";
	}
	SECTION("density")
	{
		args["materials"]["rho"] = "1 + x";
		expected = "constant density";
	}
	REQUIRE_THROWS_WITH(test::run_scene(args), ContainsSubstring(expected));
}

TEST_CASE("operator splitting finds the cells of all points of the domain", "[operator_splitting]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex);
	const double height = GENERATE(1., 0.01); // the hash grid must work for thin domains
	CAPTURE(int(cell), height);
	test::TempDirectory directory;
	const SplittingSolver splitting(linear_scene(
		directory, test::grid_mesh(cell, 2, [&](const Eigen::Vector3d &x) { return Eigen::Vector3d(x(0) + 1, height * x(1), x(2)); })));

	for (const basis::ElementBases &element : *splitting.data.bases)
		for (const basis::Basis &b : element.bases)
		{
			Eigen::MatrixXd local;
			CAPTURE(b.global()[0].node);
			CHECK(splitting.solver->search_cell(*splitting.data.geometry_bases, b.global()[0].node, local) >= 0);
		}
	Eigen::MatrixXd local;
	RowVectorNd outside = RowVectorNd::Constant(splitting.dim, 0.5 * height);
	for (const double x : {0.9, 2.1})
	{
		outside(0) = x;
		CHECK(splitting.solver->search_cell(*splitting.data.geometry_bases, outside, local) == -1);
	}
}

TEST_CASE("operator splitting moves points outside of the domain to the nearest vertex", "[operator_splitting]")
{
	test::TempDirectory directory;
	const SplittingSolver splitting(linear_scene(directory, test::grid_mesh(test::Cell::Triangle, 24)));
	std::srand(1);
	int n_wrong = 0;
	for (int i = 0; i < 2000; ++i)
	{
		RowVectorNd point = RowVectorNd::Random(2);
		point = (point.array() * 2 + 0.5).matrix();
		if (point.minCoeff() > 0 && point.maxCoeff() < 1)
			continue;
		const RowVectorNd nearest = ((point * 24).array().round() / 24).cwiseMax(0).cwiseMin(1);
		RowVectorNd moved = point;
		const int element = splitting.solver->handle_boundary_advection(moved);
		n_wrong += (moved - nearest).norm() > 1e-10 || element < 0;
	}
	CHECK(n_wrong == 0);
}

TEST_CASE("particle advection keeps a constant velocity", "[operator_splitting]")
{
	const auto cell = GENERATE(test::Cell::Triangle, test::Cell::Quad, test::Cell::Tet, test::Cell::Hex);
	CAPTURE(int(cell));
	test::TempDirectory directory;
	json args = linear_scene(directory, test::grid_mesh(cell, 3));
	const SplittingSolver a(args), b(args);
	const auto advect = [](const SplittingSolver &s, Eigen::MatrixXd &velocity, const double dt) {
		s.solver->advection_FLIP(*s.data.mesh, *s.data.geometry_bases, *s.data.bases, velocity, dt, s.local_points);
	};

	// The particles are in the elements in which they are created
	Eigen::MatrixXd velocity = a.constant_velocity(Eigen::VectorXd::Constant(a.dim, 0.3));
	const Eigen::MatrixXd constant = velocity;
	advect(a, velocity, 0);
	CHECK((velocity - constant).cwiseAbs().maxCoeff() < 1e-10);
	const int per_element = int(a.solver->position_particle.size()) / a.data.mesh->n_elements();
	int n_outside = 0;
	for (int i = 0; i < int(a.solver->position_particle.size()); ++i)
	{
		Eigen::MatrixXd local;
		a.solver->calculate_local_pts((*a.data.geometry_bases)[i / per_element], i / per_element, a.solver->position_particle[i], local);
		n_outside += local.minCoeff() < -1e-10 || (a.shape == a.dim + 1 ? local.sum() : local.maxCoeff()) > 1 + 1e-10;
	}
	CHECK(n_outside == 0);

	for (int step = 0; step < 4; ++step)
	{
		advect(a, velocity, 0.1);
		CHECK((velocity - constant).cwiseAbs().maxCoeff() < 1e-10);
	}

	// The particles leave the elements at x = 0, whose nodes keep their velocity
	const SplittingSolver fast(args);
	velocity = fast.constant_velocity(Eigen::VectorXd::Unit(fast.dim, 0) * 5);
	const Eigen::MatrixXd fast_velocity = velocity;
	advect(fast, velocity, 0.1);
	CHECK((velocity - fast_velocity).cwiseAbs().maxCoeff() < 1e-10);

	// Two solvers have the same result
	Eigen::MatrixXd first = b.constant_velocity(Eigen::VectorXd::LinSpaced(b.dim, 0.1, 0.4));
	first.col(0) += Eigen::VectorXd::LinSpaced(first.rows(), 0, 0.3);
	Eigen::MatrixXd second = first;
	const SplittingSolver c(args);
	advect(b, first, 0.1);
	advect(c, second, 0.1);
	CHECK((first - constant).norm() > 0.1);
	CHECK((first - second).norm() == 0);
}

TEST_CASE("operator splitting with particles is reproducible", "[fluid][operator_splitting]")
{
	const bool particles = GENERATE(false, true);
	CAPTURE(particles);
	test::TempDirectory directory;
	json args = splitting_scene(
		directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 12)), {"sin(3*y)", "cos(3*x)"});
	args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", {"sin(3*y)", "cos(3*x)"}}}};
	args["space"]["advanced"]["use_particle_advection"] = particles;
	args["solver"]["max_threads"] = 8;
	set_time(args, 0.1, 5);
	const Eigen::MatrixXd first = test::run_scene(args).solution, second = test::run_scene(args).solution;
	CHECK(first.allFinite());
	// the parallel assembly has different roundoff
	CHECK((first - second).norm() < 1e-10 * first.norm());
}

TEST_CASE("operator splitting with particles cannot continue from a checkpoint", "[fluid][operator_splitting][checkpoint]")
{
	// The velocity between the nodes is only known to the particles, which a checkpoint does not contain.
	const bool particles = GENERATE(false, true);
	CAPTURE(particles);
	test::TempDirectory directory;
	json args = splitting_scene(
		directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 3)), {"sin(3*y)", "cos(3*x)"});
	args["initial_conditions"]["solution"] = {{{"id", 1}, {"value", {"sin(3*y)", "cos(3*x)"}}}};
	args["space"]["advanced"]["use_particle_advection"] = particles;
	args["output"]["directory"] = directory.path().string();
	args["output"]["checkpoint"]["path"] = "checkpoint-{:d}.h5";
	set_time(args, 0.1, 2);
	const Eigen::MatrixXd expected = test::run_scene(args).solution;

	const io::CheckpointReader checkpoint((directory.path() / "checkpoint-1.h5").string());
	State restarted;
	restarted.init(checkpoint.config(), checkpoint, true);
	restarted.load_mesh();
	Eigen::MatrixXd solution;
	if (particles)
		CHECK_THROWS_WITH(restarted.solve(solution), ContainsSubstring("use_particle_advection"));
	else
	{
		restarted.solve(solution);
		CHECK((solution - expected).norm() < 1e-10 * expected.norm());
	}
}

TEST_CASE("the viscosity of a fluid can depend on the time", "[fluid]")
{
	// Flow between two walls. It is so slow that the convection does not matter.
	const std::string type = GENERATE("Stokes", "OperatorSplitting", "NavierStokes");
	CAPTURE(type);
	test::TempDirectory directory;
	const std::string mesh = directory.write("mesh.msh", test::grid_mesh(test::Cell::Triangle, 4));
	const auto solve = [&](const std::string &formulation, const json &viscosity, const int steps) {
		json material = fluid(formulation, 1, 1);
		material["viscosity"] = viscosity;
		json args = test::small_scene(mesh, material);
		args["space"]["discr_order"] = orders({2, 1});
		args["boundary_conditions"] = {
			{"rhs", {-1e-5, 0}},
			{"dirichlet_boundary", {{{"id", 2}, {"value", {0, 0}}}, {{"id", 4}, {"value", {0, 0}}}}}};
		args["solver"]["nonlinear"]["grad_norm_tol"] = 1e-16;
		if (steps > 0)
			set_time(args, 0.1, steps);
		return primary_field(test::run_scene(args), 2).values;
	};
	const auto difference = [](const Eigen::MatrixXd &a, const Eigen::MatrixXd &b) { return (a - b).norm() / b.norm(); };

	const std::string viscosity = "0.05*(1+20*t)";
	const Eigen::MatrixXd one_step = solve(type, viscosity, 1);
	CHECK(difference(one_step, solve(type, 0.15, 1)) < 1e-8);
	CHECK(difference(one_step, solve(type, 0.05, 1)) > 0.05);
	// The Navier-Stokes form updates the viscosity in every step.
	const Eigen::MatrixXd expected = solve("NavierStokes", viscosity, 3);
	CHECK(difference(solve(type, viscosity, 3), expected) < (type == "OperatorSplitting" ? 2e-2 : 1e-3));
	CHECK(difference(solve(type, 0.15, 3), expected) > 0.05);

	// Static problems are solved at t = 1, also for their loads.
	if (type != "OperatorSplitting")
		CHECK(difference(solve(type, viscosity, 0), solve(type, 1.05, 0)) < 1e-8);
}

TEST_CASE("the exported forces of the solid of FSI are in equilibrium", "[fsi]")
{
	test::TempDirectory directory;
	json args = fsi_scene(directory, test::Cell::Triangle);
	args["geometry"]["mesh"] = directory.write("fine.msh", test::grid_mesh(test::Cell::Triangle, 4, nullptr, [](const Eigen::Vector3d &x) { return x(1) < 0.5 ? 1 : 2; }));
	set_time(args, 0.1, 3);
	args["boundary_conditions"]["rhs"] = {"-10*t", 1};
	args["solver"]["nonlinear"]["grad_norm_tol"] = 1e-10;
	args["output"]["directory"] = directory.path().string();
	args["output"]["paraview"] = {{"file_name", "sim.pvd"}, {"options", {{"use_hdf5", true}, {"forces", true}, {"velocity", true}}}};
	args["output"]["advanced"]["save_time_sequence"] = true;
	test::run_scene(args);

	using Values = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
	Values previous;
	for (int step = 0; step <= 3; ++step)
	{
		CAPTURE(step);
		const h5pp::File file((directory.path() / fmt::format("solid_step_{}.hdf", step)).string(), h5pp::FileAccess::READONLY);
		const auto read = [&](const std::string &name) { return file.readDataset<Values>("/VTKHDF/" + name); };
		const Values points = read("Points"), displacement = read("PointData/solution");
		if (step > 0)
		{
			const Values elastic = read("PointData/elastic_forces"), body = read("PointData/body_forces");
			const Values sum = elastic + body + read("PointData/inertia_forces");
			const Values velocity = read("PointData/velocity");
			int free_points = 0;
			for (int i = 0; i < points.rows(); ++i)
			{
				if (points(i, 1) < 0.6 || points(i, 1) > 0.9)
					continue; // the interface with the fluid and the fixed side
				++free_points;
				CHECK(sum.row(i).norm() < 1e-6 * body.row(i).norm());
				CHECK((velocity.row(i) - (displacement.row(i) - previous.row(i)) / 0.1).norm() < 1e-8);
			}
			CHECK(free_points >= 5);
			CHECK(elastic.norm() > 1e-3);
		}
		previous = displacement;
	}
}
