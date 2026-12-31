////////////////////////////////////////////////////////////////////////////////
#include "SmallScene.hpp"

#include <polyfem/State.hpp>

#include <polyfem/utils/StringUtils.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/JSONUtils.hpp>
#include <polyfem/io/OBJReader.hpp>
#include <polyfem/utils/MatrixUtils.hpp>

#include <polyfem/mesh/MeshData.hpp>
#include <polyfem/optimization/forms/ParametrizedProductForm.hpp>
#include <polyfem/optimization/parametrization/Parametrizations.hpp>
#include <polyfem/optimization/parametrization/PeriodicMeshToMesh.hpp>
#include <polyfem/optimization/parametrization/SplineParametrizations.hpp>

#include "SmallScene.hpp"

#include <iostream>
#include <fstream>
#include <catch2/catch_all.hpp>
////////////////////////////////////////////////////////////////////////////////

using namespace polyfem;
using namespace solver;
using namespace polysolve;

void verify_apply_jacobian(Parametrization &parametrization, const Eigen::VectorXd &y, bool print_grads = false)
{
	Eigen::VectorXd x = parametrization.inverse_eval(y);

	Eigen::MatrixXd dydx(x.size(), y.size());
	double eps = 1e-7;
	for (int i = 0; i < x.size(); ++i)
	{
		Eigen::VectorXd x_ = x;
		x_(i) += eps;
		auto y_plus = parametrization.eval(x_);
		x_(i) -= 2 * eps;
		auto y_minus = parametrization.eval(x_);
		auto fd = (y_plus - y_minus) / (2 * eps);
		dydx.row(i) = fd;
	}

	for (int i = 0; i < y.size(); ++i)
	{
		Eigen::VectorXd grad_y;
		grad_y.setZero(y.size());
		grad_y(i) = 1;

		Eigen::VectorXd grad_x;
		grad_x = parametrization.apply_jacobian(grad_y, x);

		if (print_grads)
			logger().trace("{.16}", grad_x.norm());
		REQUIRE((grad_x - (dydx * grad_y)).norm() < 1e-8);
	}
}

TEST_CASE("bbw-test", "[parametrization]")
{
	Eigen::MatrixXd V;
	Eigen::MatrixXi E, F;
	const std::string mesh_path = POLYFEM_DATA_DIR + std::string("/contact/meshes/2D/simple/circle/circle140.obj");
	io::OBJReader::read(mesh_path, V, E, F);
	V.conservativeResizeLike(Eigen::MatrixXd::Zero(V.rows(), 3));

	BoundedBiharmonicWeights2Dto3D lbs_with_bbw(5, V.rows(), V, F);

	Eigen::VectorXd y = utils::flatten(V);
	verify_apply_jacobian(lbs_with_bbw, y);
}

namespace
{
	/// The derivative of a parametrization in a fixed direction and its central finite difference.
	std::pair<double, double> directional_derivatives(const Parametrization &map, const Eigen::VectorXd &x)
	{
		const Eigen::VectorXd dx = Eigen::VectorXd::NullaryExpr(x.size(), [](const Eigen::Index i) { return std::sin(1.3 * i + 0.4) + 0.3; });
		const Eigen::VectorXd dy = Eigen::VectorXd::NullaryExpr(map.size(x.size()), [](const Eigen::Index i) { return std::cos(1.7 * i) + 0.1; });
		const double eps = 1e-6;
		const double fd = dy.dot(map.eval(x + eps * dx) - map.eval(x - eps * dx)) / (2 * eps);
		return {map.apply_jacobian(dy, x).dot(dx), fd};
	}
} // namespace

TEST_CASE("the derivative of the linear filter is correct on a graded mesh", "[parametrization]")
{
	const test::GridMesh grid = test::grid_mesh(test::Cell::Triangle, 4);
	Eigen::MatrixXd vertices(grid.vertices.size(), 2);
	for (int i = 0; i < vertices.rows(); ++i)
		vertices.row(i) << std::pow(grid.vertices[i].x(), 2), grid.vertices[i].y();
	Eigen::MatrixXi cells(grid.cells.size(), 3);
	for (int i = 0; i < cells.rows(); ++i)
		cells.row(i) << grid.cells[i][0], grid.cells[i][1], grid.cells[i][2];

	const LinearFilter filter(*mesh::Mesh::create(mesh::MeshData(vertices, cells)), 0.4);
	const Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(32, 1, 3);
	const auto [derivative, fd] = directional_derivatives(filter, x);
	CHECK(derivative == Catch::Approx(fd).epsilon(1e-7));
}

TEST_CASE("ranges outside of the vector are reported", "[parametrization]")
{
	const Eigen::VectorXd x = Eigen::VectorXd::Constant(3, 2);

	CHECK_NOTHROW(ExponentialMap(1, 3).size(3));
	CHECK_THROWS(ExponentialMap(1, 4).size(3));
	CHECK_THROWS(ExponentialMap(1, 4).inverse_size(3));
	CHECK_THROWS(Scaling(2, 1, 4).size(3));
	CHECK_THROWS(PowerMap(2, 1, 4).size(3));
	CHECK_THROWS(ExponentialMap(-1, 2));

	CHECK(SliceMap(1, 3).eval(x).size() == 2);
	CHECK_THROWS(SliceMap(2, 4).size(3));
	CHECK_THROWS(SliceMap(2, 2));
	CHECK_THROWS(SliceMap(0, 4, 3));

	CHECK(InsertConstantMap(2, 5., 3).size(3) == 5);
	CHECK_THROWS(InsertConstantMap(2, 5., 4).size(3));
	CHECK_THROWS(InsertConstantMap(2, 5., 4).inverse_size(5));
}

TEST_CASE("a periodic mesh is recognized independently of its size", "[parametrization]")
{
	const test::GridMesh mesh = test::grid_mesh(test::Cell::Triangle, 5);
	Eigen::MatrixXd V(mesh.vertices.size(), 2);
	const double size = GENERATE(1e-5, 1., 1e3);
	for (int i = 0; i < V.rows(); ++i)
		// The coordinates are not exact, for example because of the precision of the file.
		V.row(i) = size * (mesh.vertices[i].head<2>() + 1e-7 * Eigen::Vector2d(std::sin(5. * i), std::cos(3. * i)));

	const PeriodicMeshToMesh map(V);
	const Eigen::VectorXd y = utils::flatten(V);
	Eigen::VectorXd x;
	REQUIRE_NOTHROW(x = map.inverse_eval(y));
	CHECK(map.n_periodic_dof() == 25);

	// A vertex on one side that moves by a tenth of the element size is not periodic anymore.
	Eigen::VectorXd moved = y;
	moved(2 * 6 + 1) += 0.02 * size;
	CHECK_THROWS(map.inverse_eval(moved));
}

TEST_CASE("the linear filter averages over the elements within the radius", "[parametrization]")
{
	const test::Cell cell = GENERATE(test::Cell::Triangle, test::Cell::Tet);
	const double radius = GENERATE(0.01, 0.3, 5.);
	CAPTURE(int(cell), radius);
	const test::GridMesh grid = test::grid_mesh(cell, 4, [](const Eigen::Vector3d &p) {
		return Eigen::Vector3d(p(0) + 0.05 * std::sin(5 * p(1)), p(1) + 0.03 * p(0) * p(0), p(2));
	});
	const int dim = cell == test::Cell::Tet ? 3 : 2, n = grid.cells.size();
	Eigen::MatrixXd vertices(grid.vertices.size(), dim), centers = Eigen::MatrixXd::Zero(n, dim);
	for (size_t i = 0; i < grid.vertices.size(); ++i)
		vertices.row(i) = grid.vertices[i].head(dim);
	Eigen::MatrixXi cells(n, dim + 1);
	for (int e = 0; e < n; ++e)
		for (int j = 0; j <= dim; ++j)
		{
			cells(e, j) = grid.cells[e][j];
			centers.row(e) += vertices.row(cells(e, j)) / (dim + 1);
		}

	const Eigen::VectorXd x = Eigen::VectorXd::NullaryExpr(n, [](const Eigen::Index i) { return 2 + std::sin(1. + 3. * i); });
	Eigen::VectorXd expected(n);
	for (int i = 0; i < n; ++i)
	{
		const Eigen::VectorXd weights = (radius - (centers.rowwise() - centers.row(i)).rowwise().norm().array()).max(0);
		expected(i) = weights.dot(x) / weights.sum();
	}
	LinearFilter filter(*mesh::Mesh::create(mesh::MeshData(vertices, cells)), radius);
	CHECK((filter.eval(x) - expected).norm() < 1e-12 * expected.norm());
}

TEST_CASE("the gradient of a product is the product of the other entries", "[parametrization]")
{
	const Eigen::VectorXd x = GENERATE(
		Eigen::VectorXd(Eigen::Vector4d(2, -3, 0.5, 4)), Eigen::VectorXd(Eigen::Vector4d(2, 0, 0.5, 4)),
		Eigen::VectorXd(Eigen::Vector4d(0, 0, 0.5, 4)), Eigen::VectorXd(Eigen::VectorXd::Constant(1, 3)));
	ParametrizedProductForm form(CompositeParametrization{});
	form.set_weight(1.5);
	Eigen::VectorXd gradient;
	form.first_derivative(x, gradient);
	REQUIRE(gradient.size() == x.size());
	for (int i = 0; i < x.size(); ++i)
	{
		double expected = 1.5;
		for (int j = 0; j < x.size(); ++j)
			if (j != i)
				expected *= x(j);
		CHECK(gradient(i) == Catch::Approx(expected));
	}
}
