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
#include <polyfem/varforms/VarFormUtils.hpp>

#include <spdlog/sinks/ostream_sink.h>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <Eigen/Eigenvalues>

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
