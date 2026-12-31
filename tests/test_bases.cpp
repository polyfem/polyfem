////////////////////////////////////////////////////////////////////////////////

#include <polyfem/quadrature/TriQuadrature.hpp>
#include <polyfem/quadrature/TetQuadrature.hpp>

#include <polyfem/quadrature/LineQuadrature.hpp>
#include <polyfem/quadrature/QuadQuadrature.hpp>
#include <polyfem/quadrature/HexQuadrature.hpp>
#include <polyfem/quadrature/PrismQuadrature.hpp>
#include <polyfem/quadrature/PyramidQuadrature.hpp>

#include <polyfem/basis/LagrangeBasis2d.hpp>
#include <polyfem/basis/LagrangeBasis3d.hpp>
#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/autogen/auto_q_bases.hpp>
#include <polyfem/autogen/prism_bases.hpp>
#include <polyfem/autogen/auto_pyramid_bases.hpp>

#include <polyfem/basis/barycentric/MVPolygonalBasis2d.hpp>
#include <polyfem/basis/barycentric/WSPolygonalBasis2d.hpp>
#include <polyfem/basis/function/QuadraticBSpline.hpp>
#include <polyfem/basis/function/QuadraticBSpline2d.hpp>
#include <polyfem/basis/function/QuadraticBSpline3d.hpp>

#include <finitediff.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <iostream>
////////////////////////////////////////////////////////////////////////////////

using namespace polyfem;
using namespace polyfem::assembler;
using namespace polyfem::basis;
using namespace polyfem::mesh;
using namespace polyfem::quadrature;

namespace
{
	std::unique_ptr<Mesh> make_lagrange_triangle_mesh()
	{
		Eigen::MatrixXd vertices(3, 2);
		vertices << 0, 0,
			1, 0,
			0, 1;
		Eigen::MatrixXi cells(1, 3);
		cells << 0, 1, 2;
		return Mesh::create(MeshData(vertices, cells));
	}

	std::unique_ptr<Mesh> make_lagrange_quad_mesh()
	{
		Eigen::MatrixXd vertices(4, 2);
		vertices << 0, 0,
			1, 0,
			1, 1,
			0, 1;
		Eigen::MatrixXi cells(1, 4);
		cells << 0, 1, 2, 3;
		return Mesh::create(MeshData(vertices, cells));
	}

	std::unique_ptr<Mesh> make_lagrange_two_triangle_mesh()
	{
		Eigen::MatrixXd vertices(4, 2);
		vertices << 0, 0,
			1, 0,
			1, 1,
			0, 1;
		Eigen::MatrixXi cells(2, 3);
		cells << 0, 1, 2,
			0, 2, 3;
		return Mesh::create(MeshData(vertices, cells));
	}

	std::unique_ptr<Mesh> make_lagrange_two_quad_mesh()
	{
		Eigen::MatrixXd vertices(6, 2);
		vertices << 0, 0,
			1, 0,
			2, 0,
			0, 1,
			1, 1,
			2, 1;
		Eigen::MatrixXi cells(2, 4);
		cells << 0, 1, 4, 3,
			1, 2, 5, 4;
		return Mesh::create(MeshData(vertices, cells));
	}

	void require_partition_of_unity(const ElementBases &bases, const Eigen::MatrixXd &uv)
	{
		std::vector<assembler::AssemblyValues> values;
		bases.evaluate_bases(uv, values);
		REQUIRE(values.size() == bases.bases.size());
		Eigen::VectorXd sum = Eigen::VectorXd::Zero(uv.rows());
		for (const auto &value : values)
			sum += value.val;
		for (int i = 0; i < sum.size(); ++i)
			CHECK(sum(i) == Catch::Approx(1.0).margin(1e-12));
	}

	void require_gradients_finite(const ElementBases &bases, const Eigen::MatrixXd &uv)
	{
		std::vector<assembler::AssemblyValues> values;
		bases.evaluate_grads(uv, values);
		REQUIRE(values.size() == bases.bases.size());
		for (const auto &value : values)
		{
			REQUIRE(value.grad.rows() == uv.rows());
			CHECK(value.grad.allFinite());
		}
	}
} // namespace

/////////////////////////////////////////
TEST_CASE("Quadratic B-spline tensor products", "[bases][spline]")
{
	const std::array<double, 4> knots = {{0, 1, 2, 3}};

	QuadraticBSpline spline;
	spline.init(knots);
	CHECK(spline.interpolate(-0.5) == Catch::Approx(0.0));
	CHECK(spline.interpolate(0.5) == Catch::Approx(0.125));
	CHECK(spline.interpolate(1.5) == Catch::Approx(0.75));
	CHECK(spline.interpolate(2.5) == Catch::Approx(0.125));
	CHECK(spline.interpolate(3.5) == Catch::Approx(0.0));
	CHECK(spline.derivative(0.5) == Catch::Approx(0.5));
	CHECK(spline.derivative(1.5) == Catch::Approx(0.0));
	CHECK(spline.derivative(2.5) == Catch::Approx(-0.5));

	Eigen::MatrixXd ts1(3, 1);
	ts1 << 0.5, 1.5, 2.5;
	Eigen::MatrixXd values1, grads1;
	spline.interpolate(ts1, values1);
	spline.derivative(ts1, grads1);
	REQUIRE(values1.rows() == 3);
	REQUIRE(grads1.rows() == 3);
	CHECK(values1(0, 0) == Catch::Approx(0.125));
	CHECK(values1(1, 0) == Catch::Approx(0.75));
	CHECK(grads1(0, 0) == Catch::Approx(0.5));
	CHECK(grads1(2, 0) == Catch::Approx(-0.5));

	QuadraticBSpline2d spline2d(knots, knots);
	CHECK(spline2d.interpolate(1.5, 0.5) == Catch::Approx(0.09375));
	Eigen::MatrixXd ts2(2, 2);
	ts2 << 1.5, 0.5,
		2.5, 1.5;
	Eigen::MatrixXd values2, grads2;
	spline2d.interpolate(ts2, values2);
	spline2d.derivative(ts2, grads2);
	REQUIRE(values2.rows() == 2);
	REQUIRE(grads2.rows() == 2);
	REQUIRE(grads2.cols() == 2);
	CHECK(values2(0, 0) == Catch::Approx(0.09375));
	CHECK(grads2(0, 0) == Catch::Approx(0.0));
	CHECK(grads2(0, 1) == Catch::Approx(0.375));
	CHECK(grads2(1, 0) == Catch::Approx(-0.375));
	CHECK(grads2(1, 1) == Catch::Approx(0.0));

	QuadraticBSpline3d spline3d(knots, knots, knots);
	CHECK(spline3d.interpolate(1.5, 0.5, 2.5) == Catch::Approx(0.01171875));
	Eigen::MatrixXd ts3(1, 3);
	ts3 << 1.5, 0.5, 2.5;
	Eigen::MatrixXd values3, grads3;
	spline3d.interpolate(ts3, values3);
	spline3d.derivative(ts3, grads3);
	REQUIRE(values3.rows() == 1);
	REQUIRE(grads3.rows() == 1);
	REQUIRE(grads3.cols() == 3);
	CHECK(values3(0, 0) == Catch::Approx(0.01171875));
	CHECK(grads3(0, 0) == Catch::Approx(0.0));
	CHECK(grads3(0, 1) == Catch::Approx(0.046875));
	CHECK(grads3(0, 2) == Catch::Approx(-0.046875));
}

constexpr std::array<std::array<int, 2>, 8> linear_tri_local_node = {{
	{{0, 0}}, // v0  = (0, 0)
	{{1, 0}}, // v1  = (1, 0)
	{{0, 1}}, // v2  = (0, 1)
}};
constexpr std::array<std::array<int, 2>, 6> quadr_tri_local_node = {{
	{{0, 0}}, // v0  = (0, 0)
	{{2, 0}}, // v1  = (1, 0)
	{{0, 2}}, // v2  = (0, 1)
	{{1, 0}}, // e0  = (0.5,   0)
	{{1, 1}}, // e1  = (0.5, 0.5)
	{{0, 1}}, // e3  = (  0, 0.5)
}};

constexpr std::array<std::array<int, 3>, 4> linear_tet_local_node = {{
	{{0, 0, 0}}, // v0  = (0, 0, 0)
	{{1, 0, 0}}, // v1  = (1, 0, 0)
	{{0, 1, 0}}, // v2  = (0, 1, 0)
	{{0, 0, 1}}, // v3  = (0, 0, 1)
}};
constexpr std::array<std::array<int, 3>, 10> quadr_tet_local_node = {{
	{{0, 0, 0}}, // v0  = (  0,   0,   0)
	{{2, 0, 0}}, // v1  = (  1,   0,   0)
	{{0, 2, 0}}, // v2  = (  0,   1,   0)
	{{0, 0, 2}}, // v3  = (  0,   0,   1)
	{{1, 0, 0}}, // e0  = (0.5,   0,   0)
	{{1, 1, 0}}, // e1  = (0.5, 0.5,   0)
	{{0, 1, 0}}, // e2  = (  0, 0.5,   0)
	{{0, 0, 1}}, // e3  = (  0,   0, 0.5)
	{{1, 0, 1}}, // e4  = (0.5,   0, 0.5)
	{{0, 1, 1}}, // e5  = (  0, 0.5, 0.5)
}};

void linear_tri_basis_value(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();
	auto v = uv.col(1).array();
	switch (local_index)
	{
	case 0:
		val = 1 - u - v;
		break;
	case 1:
		val = u;
		break;
	case 2:
		val = v;
		break;
	default:
		assert(false);
	}
}

void linear_tri_basis_grad(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	val.resize(uv.rows(), uv.cols());
	switch (local_index)
	{
	case 0:
		val.col(0).setConstant(-1);
		val.col(1).setConstant(-1);
		break;
	case 1:
		val.col(0).setConstant(1);
		val.col(1).setConstant(0);
		break;
	case 2:
		val.col(0).setConstant(0);
		val.col(1).setConstant(1);
		break;
	default:
		assert(false);
	}
}

void quadr_tri_basis_value(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();
	auto v = uv.col(1).array();
	switch (local_index)
	{
	case 0:
		val = (1 - u - v) * (1 - 2 * u - 2 * v);
		break;
	case 1:
		val = u * (2 * u - 1);
		break;
	case 2:
		val = v * (2 * v - 1);
		break;

	case 3:
		val = 4 * u * (1 - u - v);
		break;
	case 4:
		val = 4 * u * v;
		break;
	case 5:
		val = 4 * v * (1 - u - v);
		break;
	default:
		assert(false);
	}
}

void quadr_tri_basis_grad(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();
	auto v = uv.col(1).array();
	val.resize(uv.rows(), uv.cols());
	switch (local_index)
	{
	case 0:
		val.col(0) = 4 * u + 4 * v - 3;
		val.col(1) = 4 * u + 4 * v - 3;
		break;

	case 1:
		val.col(0) = 4 * u - 1;
		val.col(1).setZero();
		break;

	case 2:
		val.col(0).setZero();
		val.col(1) = 4 * v - 1;
		break;

	case 3:
		val.col(0) = 4 - 8 * u - 4 * v;
		val.col(1) = -4 * u;
		break;

	case 4:
		val.col(0) = 4 * v;
		val.col(1) = 4 * u;
		break;

	case 5:
		val.col(0) = -4 * v;
		val.col(1) = 4 - 4 * u - 8 * v;
		break;
	default:
		assert(false);
	}
}

void linear_tet_basis_value(const int local_index, const Eigen::MatrixXd &xne, Eigen::MatrixXd &val)
{
	auto x = xne.col(0).array();
	auto n = xne.col(1).array();
	auto e = xne.col(2).array();

	switch (local_index)
	{
	case 0:
		val = 1 - x - n - e;
		break;
	case 1:
		val = x;
		break;
	case 2:
		val = n;
		break;
	case 3:
		val = e;
		break;
	default:
		assert(false);
	}
}

void linear_tet_basis_grad(const int local_index, const Eigen::MatrixXd &xne, Eigen::MatrixXd &val)
{
	val.resize(xne.rows(), xne.cols());

	switch (local_index)
	{
	case 0:
		val.col(0).setConstant(-1);
		val.col(1).setConstant(-1);
		val.col(2).setConstant(-1);
		break;

	case 1:
		val.col(0).setConstant(1);
		val.col(1).setConstant(0);
		val.col(2).setConstant(0);
		break;

	case 2:
		val.col(0).setConstant(0);
		val.col(1).setConstant(1);
		val.col(2).setConstant(0);
		break;

	case 3:
		val.col(0).setConstant(0);
		val.col(1).setConstant(0);
		val.col(2).setConstant(1);
		break;

	default:
		assert(false);
	}
}

void quadr_tet_basis_value(const int local_index, const Eigen::MatrixXd &xne, Eigen::MatrixXd &val)
{
	auto x = xne.col(0).array();
	auto n = xne.col(1).array();
	auto e = xne.col(2).array();

	switch (local_index)
	{
	case 0:
		val = (1 - 2 * x - 2 * n - 2 * e) * (1 - x - n - e);
		break;
	case 1:
		val = (2 * x - 1) * x;
		break;
	case 2:
		val = (2 * n - 1) * n;
		break;
	case 3:
		val = (2 * e - 1) * e;
		break;

	case 4:
		val = 4 * x * (1 - x - n - e);
		break;
	case 5:
		val = 4 * x * n;
		break;
	case 6:
		val = 4 * (1 - x - n - e) * n;
		break;

	case 7:
		val = 4 * (1 - x - n - e) * e;
		break;
	case 8:
		val = 4 * x * e;
		break;
	case 9:
		val = 4 * n * e;
		break;
	default:
		assert(false);
	}
}

void quadr_tet_basis_grad(const int local_index, const Eigen::MatrixXd &xne, Eigen::MatrixXd &val)
{
	auto x = xne.col(0).array();
	auto n = xne.col(1).array();
	auto e = xne.col(2).array();

	val.resize(xne.rows(), xne.cols());

	switch (local_index)
	{
	case 0:
		val.col(0) = -3 + 4 * x + 4 * n + 4 * e;
		val.col(1) = -3 + 4 * x + 4 * n + 4 * e;
		val.col(2) = -3 + 4 * x + 4 * n + 4 * e;
		break;
	case 1:
		val.col(0) = 4 * x - 1;
		val.col(1).setZero();
		val.col(2).setZero();
		break;
	case 2:
		val.col(0).setZero();
		val.col(1) = 4 * n - 1;
		val.col(2).setZero();
		break;
	case 3:
		val.col(0).setZero();
		val.col(1).setZero();
		val.col(2) = 4 * e - 1;
		break;

	case 4:
		val.col(0) = 4 - 8 * x - 4 * n - 4 * e;
		val.col(1) = -4 * x;
		val.col(2) = -4 * x;
		break;
	case 5:
		val.col(0) = 4 * n;
		val.col(1) = 4 * x;
		val.col(2).setZero();
		break;
	case 6:
		val.col(0) = -4 * n;
		val.col(1) = -8 * n + 4 - 4 * x - 4 * e;
		val.col(2) = -4 * n;
		break;

	case 7:
		val.col(0) = -4 * e;
		val.col(1) = -4 * e;
		val.col(2) = -8 * e + 4 - 4 * x - 4 * n;
		break;
	case 8:
		val.col(0) = 4 * e;
		val.col(1).setZero();
		val.col(2) = 4 * x;
		break;
	case 9:
		val.col(0).setZero();
		val.col(1) = 4 * e;
		val.col(2) = 4 * n;
		break;
	default:
		assert(false);
	}
}

/////////////////////////////////////////
/////////////////////////////////////////

constexpr std::array<std::array<int, 1>, 2> linear_lin_local_node = {{
	{{0}}, // v0  = (0)
	{{1}}, // v1  = (1)
}};
constexpr std::array<std::array<int, 1>, 3> quadr_lin_local_node = {{
	{{0}}, // v0  = (0)
	{{1}}, // v1  = (1/2)
	{{2}}, // v1  = (1)
}};

constexpr std::array<std::array<int, 2>, 4> linear_quad_local_node = {{
	{{0, 0}}, // v0  = (0, 0)
	{{1, 0}}, // v1  = (1, 0)
	{{1, 1}}, // v2  = (1, 1)
	{{0, 1}}, // v3  = (0, 1)
}};
constexpr std::array<std::array<int, 2>, 9> quadr_quad_local_node = {{
	{{0, 0}}, // v0  = (  0,   0)
	{{2, 0}}, // v1  = (  1,   0)
	{{2, 2}}, // v2  = (  1,   1)
	{{0, 2}}, // v3  = (  0,   1)
	{{1, 0}}, // e0  = (0.5,   0)
	{{2, 1}}, // e1  = (  1, 0.5)
	{{1, 2}}, // e2  = (0.5,   1)
	{{0, 1}}, // e3  = (  0, 0.5)
	{{1, 1}}, // f0  = (0.5, 0.5)
}};

constexpr std::array<std::array<int, 3>, 8> linear_hex_local_node = {{
	{{0, 0, 0}}, // v0  = (0, 0, 0)
	{{1, 0, 0}}, // v1  = (1, 0, 0)
	{{1, 1, 0}}, // v2  = (1, 1, 0)
	{{0, 1, 0}}, // v3  = (0, 1, 0)
	{{0, 0, 1}}, // v4  = (0, 0, 1)
	{{1, 0, 1}}, // v5  = (1, 0, 1)
	{{1, 1, 1}}, // v6  = (1, 1, 1)
	{{0, 1, 1}}, // v7  = (0, 1, 1)
}};
constexpr std::array<std::array<int, 3>, 27> quadr_hex_local_node = {{
	{{0, 0, 0}}, // v0  = (  0,   0,   0)
	{{2, 0, 0}}, // v1  = (  1,   0,   0)
	{{2, 2, 0}}, // v2  = (  1,   1,   0)
	{{0, 2, 0}}, // v3  = (  0,   1,   0)
	{{0, 0, 2}}, // v4  = (  0,   0,   1)
	{{2, 0, 2}}, // v5  = (  1,   0,   1)
	{{2, 2, 2}}, // v6  = (  1,   1,   1)
	{{0, 2, 2}}, // v7  = (  0,   1,   1)
	{{1, 0, 0}}, // e0  = (0.5,   0,   0)
	{{2, 1, 0}}, // e1  = (  1, 0.5,   0)
	{{1, 2, 0}}, // e2  = (0.5,   1,   0)
	{{0, 1, 0}}, // e3  = (  0, 0.5,   0)
	{{0, 0, 1}}, // e4  = (  0,   0, 0.5)
	{{2, 0, 1}}, // e5  = (  1,   0, 0.5)
	{{2, 2, 1}}, // e6  = (  1,   1, 0.5)
	{{0, 2, 1}}, // e7  = (  0,   1, 0.5)
	{{1, 0, 2}}, // e8  = (0.5,   0,   1)
	{{2, 1, 2}}, // e9  = (  1, 0.5,   1)
	{{1, 2, 2}}, // e10 = (0.5,   1,   1)
	{{0, 1, 2}}, // e11 = (  0, 0.5,   1)
	{{0, 1, 1}}, // f0  = (  0, 0.5, 0.5)
	{{2, 1, 1}}, // f1  = (  1, 0.5, 0.5)
	{{1, 0, 1}}, // f2  = (0.5,   0, 0.5)
	{{1, 2, 1}}, // f3  = (0.5,   1, 0.5)
	{{1, 1, 0}}, // f4  = (0.5, 0.5,   0)
	{{1, 1, 2}}, // f5  = (0.5, 0.5,   1)
	{{1, 1, 1}}, // c0  = (0.5, 0.5, 0.5)
}};

template <typename T>
Eigen::MatrixXd alpha2d(int i, T &t)
{
	switch (i)
	{
	case 0:
		return (1 - t);
	case 1:
		return t;
	default:
		assert(false);
	}
	throw std::runtime_error("Invalid index");
}

template <typename T>
Eigen::MatrixXd dalpha2d(int i, T &t)
{
	switch (i)
	{
	case 0:
		return -1 + 0 * t;
	case 1:
		return 1 + 0 * t;
	default:
		assert(false);
	}
	throw std::runtime_error("Invalid index");
}

template <typename T>
Eigen::MatrixXd theta2d(int i, T &t)
{
	switch (i)
	{
	case 0:
		return (1 - t) * (1 - 2 * t);
	case 1:
		return 4 * t * (1 - t);
	case 2:
		return t * (2 * t - 1);
	default:
		assert(false);
	}
	throw std::runtime_error("Invalid index");
}

template <typename T>
Eigen::MatrixXd dtheta2d(int i, T &t)
{
	switch (i)
	{
	case 0:
		return -3 + 4 * t;
	case 1:
		return 4 - 8 * t;
	case 2:
		return -1 + 4 * t;
	default:
		assert(false);
	}
	throw std::runtime_error("Invalid index");
}

template <typename T>
Eigen::MatrixXd alpha3d(int i, T &t)
{
	switch (i)
	{
	case 0:
		return (1 - t);
	case 1:
		return t;
	default:
		assert(false);
	}
	throw std::runtime_error("Invalid index");
}

template <typename T>
Eigen::MatrixXd dalpha3d(int i, T &t)
{
	switch (i)
	{
	case 0:
		return -1 + 0 * t;
	case 1:
		return 1 + 0 * t;
		;
	default:
		assert(false);
	}
	throw std::runtime_error("Invalid index");
}

template <typename T>
Eigen::MatrixXd theta3d(int i, T &t)
{
	switch (i)
	{
	case 0:
		return (1 - t) * (1 - 2 * t);
	case 1:
		return 4 * t * (1 - t);
	case 2:
		return t * (2 * t - 1);
	default:
		assert(false);
	}
	throw std::runtime_error("Invalid index");
}

template <typename T>
Eigen::MatrixXd dtheta3d(int i, T &t)
{
	switch (i)
	{
	case 0:
		return -3 + 4 * t;
	case 1:
		return 4 - 8 * t;
	case 2:
		return -1 + 4 * t;
	default:
		assert(false);
	}
	throw std::runtime_error("Invalid index");
}

void linear_lin_basis_value(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();

	std::array<int, 1> idx = linear_lin_local_node[local_index];
	val = alpha2d(idx[0], u);
}

void linear_lin_basis_grad(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();

	std::array<int, 1> idx = linear_lin_local_node[local_index];
	val = dalpha2d(idx[0], u);
}

void quadr_lin_basis_value(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();

	std::array<int, 1> idx = quadr_lin_local_node[local_index];
	val = theta2d(idx[0], u);
}

void quadr_lin_basis_grad(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();

	std::array<int, 1> idx = quadr_lin_local_node[local_index];
	val = dtheta2d(idx[0], u);
}

void linear_quad_basis_value(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();
	auto v = uv.col(1).array();

	std::array<int, 2> idx = linear_quad_local_node[local_index];
	val = alpha2d(idx[0], u).array() * alpha2d(idx[1], v).array();
}

void linear_quad_basis_grad(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();
	auto v = uv.col(1).array();

	std::array<int, 2> idx = linear_quad_local_node[local_index];

	val.resize(uv.rows(), 2);
	val.col(0) = dalpha2d(idx[0], u).array() * alpha2d(idx[1], v).array();
	val.col(1) = alpha2d(idx[0], u).array() * dalpha2d(idx[1], v).array();
}

void quadr_quad_basis_value(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();
	auto v = uv.col(1).array();

	std::array<int, 2> idx = quadr_quad_local_node[local_index];
	val = theta2d(idx[0], u).array() * theta2d(idx[1], v).array();
}

void quadr_quad_basis_grad(const int local_index, const Eigen::MatrixXd &uv, Eigen::MatrixXd &val)
{
	auto u = uv.col(0).array();
	auto v = uv.col(1).array();

	std::array<int, 2> idx = quadr_quad_local_node[local_index];

	val.resize(uv.rows(), 2);
	val.col(0) = dtheta2d(idx[0], u).array() * theta2d(idx[1], v).array();
	val.col(1) = theta2d(idx[0], u).array() * dtheta2d(idx[1], v).array();
}

void linear_hex_basis_value(const int local_index, const Eigen::MatrixXd &xne, Eigen::MatrixXd &val)
{
	auto x = xne.col(0).array();
	auto n = xne.col(1).array();
	auto e = xne.col(2).array();

	std::array<int, 3> idx = linear_hex_local_node[local_index];
	val = alpha3d(idx[0], x).array() * alpha3d(idx[1], n).array() * alpha3d(idx[2], e).array();
}

void linear_hex_basis_grad(const int local_index, const Eigen::MatrixXd &xne, Eigen::MatrixXd &val)
{
	auto x = xne.col(0).array();
	auto n = xne.col(1).array();
	auto e = xne.col(2).array();

	std::array<int, 3> idx = linear_hex_local_node[local_index];

	val.resize(xne.rows(), 3);
	val.col(0) = dalpha3d(idx[0], x).array() * alpha3d(idx[1], n).array() * alpha3d(idx[2], e).array();
	val.col(1) = alpha3d(idx[0], x).array() * dalpha3d(idx[1], n).array() * alpha3d(idx[2], e).array();
	val.col(2) = alpha3d(idx[0], x).array() * alpha3d(idx[1], n).array() * dalpha3d(idx[2], e).array();
}

void quadr_hex_basis_value(const int local_index, const Eigen::MatrixXd &xne, Eigen::MatrixXd &val)
{
	auto x = xne.col(0).array();
	auto n = xne.col(1).array();
	auto e = xne.col(2).array();

	std::array<int, 3> idx = quadr_hex_local_node[local_index];
	val = theta3d(idx[0], x).array() * theta3d(idx[1], n).array() * theta3d(idx[2], e).array();
}

void quadr_hex_basis_grad(const int local_index, const Eigen::MatrixXd &xne, Eigen::MatrixXd &val)
{
	auto x = xne.col(0).array();
	auto n = xne.col(1).array();
	auto e = xne.col(2).array();

	std::array<int, 3> idx = quadr_hex_local_node[local_index];

	val.resize(xne.rows(), 3);
	val.col(0) = dtheta3d(idx[0], x).array() * theta3d(idx[1], n).array() * theta3d(idx[2], e).array();
	val.col(1) = theta3d(idx[0], x).array() * dtheta3d(idx[1], n).array() * theta3d(idx[2], e).array();
	val.col(2) = theta3d(idx[0], x).array() * theta3d(idx[1], n).array() * dtheta3d(idx[2], e).array();
}

TEST_CASE("P1_2d", "[bases]")
{
	TriQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(12, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 3; ++i)
	{
		linear_tri_basis_value(i, quad.points, expected);
		polyfem::autogen::p_basis_value_2d(false, 1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		linear_tri_basis_grad(i, quad.points, expected);
		polyfem::autogen::p_grad_basis_value_2d(false, 1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::p_nodes_2d(1, val);
	for (int i = 0; i < 3; ++i)
	{
		for (int d = 0; d < 2; ++d)
			REQUIRE(linear_tri_local_node[i][d] == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("LagrangeBasis2d edge nodes and conforming basis construction", "[bases][lagrange2d]")
{
	{
		const auto mesh = make_lagrange_triangle_mesh();
		const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
		const Navigation::Index edge = mesh2d.get_index_from_face(0, 0);
		const Eigen::VectorXi forward = LagrangeBasis2d::tri_edge_local_nodes(3, mesh2d, edge);
		const Eigen::VectorXi backward = LagrangeBasis2d::tri_edge_local_nodes(3, mesh2d, mesh2d.switch_vertex(edge));
		REQUIRE(forward.size() == 4);
		CHECK(forward.transpose().isApprox(Eigen::RowVector4i(0, 3, 4, 1)));
		CHECK(backward.transpose().isApprox(Eigen::RowVector4i(1, 4, 3, 0)));
	}

	{
		const auto mesh = make_lagrange_quad_mesh();
		const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
		const Navigation::Index edge = mesh2d.get_index_from_face(0, 0);
		const Eigen::VectorXi forward = LagrangeBasis2d::quad_edge_local_nodes(3, mesh2d, edge);
		const Eigen::VectorXi backward = LagrangeBasis2d::quad_edge_local_nodes(3, mesh2d, mesh2d.switch_vertex(edge));
		REQUIRE(forward.size() == 4);
		CHECK(forward.transpose().isApprox(Eigen::RowVector4i(0, 4, 5, 1)));
		CHECK(backward.transpose().isApprox(Eigen::RowVector4i(1, 5, 4, 0)));
	}

	Eigen::MatrixXd tri_samples(3, 2);
	tri_samples << 0.1, 0.1,
		0.2, 0.3,
		0.6, 0.2;
	Eigen::MatrixXd quad_samples(4, 2);
	quad_samples << 0.0, 0.0,
		0.25, 0.5,
		0.75, 0.25,
		1.0, 1.0;

	{
		const auto mesh = make_lagrange_triangle_mesh();
		const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
		std::vector<ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, InterfaceData> poly_edge_to_data;
		std::shared_ptr<MeshNodes> mesh_nodes;
		const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", 2, 2, 0, false, false, false, false, false, bases, local_boundary, poly_edge_to_data, mesh_nodes);
		CHECK(n_bases == 1);
		REQUIRE(bases.size() == 1);
		REQUIRE(bases[0].bases.size() == 1);
		require_partition_of_unity(bases[0], tri_samples);
		CHECK_FALSE(local_boundary.empty());
	}

	{
		const auto mesh = make_lagrange_triangle_mesh();
		const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
		std::vector<ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, InterfaceData> poly_edge_to_data;
		std::shared_ptr<MeshNodes> mesh_nodes;
		const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", -1, -1, 3, true, false, false, false, true, bases, local_boundary, poly_edge_to_data, mesh_nodes);
		CHECK(n_bases == 10);
		REQUIRE(bases.size() == 1);
		REQUIRE(bases[0].bases.size() == 10);
		require_partition_of_unity(bases[0], tri_samples);
		Quadrature quad;
		bases[0].compute_quadrature(quad);
		CHECK(quad.points.rows() > 0);
		const Eigen::VectorXi local_edge_nodes = bases[0].local_nodes_for_primitive(mesh2d.get_index_from_face(0, 0).edge, *mesh);
		CHECK(local_edge_nodes.size() == 4);
	}

	{
		const auto mesh = make_lagrange_quad_mesh();
		const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
		std::vector<ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, InterfaceData> poly_edge_to_data;
		std::shared_ptr<MeshNodes> mesh_nodes;
		const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", -1, -1, 2, false, false, false, false, false, bases, local_boundary, poly_edge_to_data, mesh_nodes);
		CHECK(n_bases == 9);
		REQUIRE(bases.size() == 1);
		REQUIRE(bases[0].bases.size() == 9);
		require_partition_of_unity(bases[0], quad_samples);
		Quadrature quad;
		bases[0].compute_mass_quadrature(quad);
		CHECK(quad.points.rows() > 0);
		const Eigen::VectorXi local_edge_nodes = bases[0].local_nodes_for_primitive(mesh2d.get_index_from_face(0, 0).edge, *mesh);
		CHECK(local_edge_nodes.size() == 3);
	}

	{
		const auto mesh = make_lagrange_quad_mesh();
		const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
		std::vector<ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, InterfaceData> poly_edge_to_data;
		std::shared_ptr<MeshNodes> mesh_nodes;
		const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", 2, 2, 2, false, true, false, false, false, bases, local_boundary, poly_edge_to_data, mesh_nodes);
		CHECK(n_bases == 8);
		REQUIRE(bases.size() == 1);
		REQUIRE(bases[0].bases.size() == 8);
		require_partition_of_unity(bases[0], quad_samples);
	}

	{
		const auto mesh = make_lagrange_quad_mesh();
		const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
		std::vector<ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, InterfaceData> poly_edge_to_data;
		std::shared_ptr<MeshNodes> mesh_nodes;
		const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", 2, 2, 0, false, false, false, false, false, bases, local_boundary, poly_edge_to_data, mesh_nodes);
		CHECK(n_bases == 1);
		REQUIRE(bases.size() == 1);
		REQUIRE(bases[0].bases.size() == 1);
		require_partition_of_unity(bases[0], quad_samples);
	}

	{
		const auto mesh = make_lagrange_triangle_mesh();
		const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
		std::vector<ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, InterfaceData> poly_edge_to_data;
		std::shared_ptr<MeshNodes> mesh_nodes;
		const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", 2, 2, 3, false, false, false, true, false, bases, local_boundary, poly_edge_to_data, mesh_nodes);
		CHECK(n_bases == 10);
		REQUIRE(bases.size() == 1);
		REQUIRE(bases[0].bases.size() == 10);
		require_partition_of_unity(bases[0], tri_samples);
		require_gradients_finite(bases[0], tri_samples);
	}

	{
		auto mesh = make_lagrange_triangle_mesh();
		mesh->set_is_rational(true);
		mesh->set_cell_weights({{1.0, 1.5, 0.75, 1.25, 0.9, 1.1}});
		const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
		std::vector<ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, InterfaceData> poly_edge_to_data;
		std::shared_ptr<MeshNodes> mesh_nodes;
		const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", 2, 2, 2, true, false, false, true, false, bases, local_boundary, poly_edge_to_data, mesh_nodes);
		CHECK(n_bases == 6);
		REQUIRE(bases.size() == 1);
		REQUIRE(bases[0].bases.size() == 6);
		require_partition_of_unity(bases[0], tri_samples);
		require_gradients_finite(bases[0], tri_samples);
	}
}

TEST_CASE("LagrangeBasis2d mixed conforming triangle orders", "[bases][lagrange2d]")
{
	const auto mesh = make_lagrange_two_triangle_mesh();
	const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
	Eigen::VectorXi orders(2);
	orders << 1, 3;

	std::vector<ElementBases> bases;
	std::vector<LocalBoundary> local_boundary;
	std::map<int, InterfaceData> poly_edge_to_data;
	std::shared_ptr<MeshNodes> mesh_nodes;
	const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", 2, 2, orders, false, false, false, false, false, bases, local_boundary, poly_edge_to_data, mesh_nodes);
	CHECK(n_bases >= 4);
	REQUIRE(bases.size() == 2);
	REQUIRE(bases[0].bases.size() == 3);
	REQUIRE(bases[1].bases.size() == 10);

	Eigen::MatrixXd samples(2, 2);
	samples << 0.2, 0.2,
		0.5, 0.25;
	require_partition_of_unity(bases[0], samples);
	require_partition_of_unity(bases[1], samples);
	CHECK(local_boundary.size() == 2);
}

TEST_CASE("LagrangeBasis2d conforming two-quad order", "[bases][lagrange2d]")
{
	const auto mesh = make_lagrange_two_quad_mesh();
	const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);

	std::vector<ElementBases> bases;
	std::vector<LocalBoundary> local_boundary;
	std::map<int, InterfaceData> poly_edge_to_data;
	std::shared_ptr<MeshNodes> mesh_nodes;
	const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", 2, 2, 2, false, false, false, false, false, bases, local_boundary, poly_edge_to_data, mesh_nodes);
	CHECK(n_bases == 15);
	REQUIRE(bases.size() == 2);
	REQUIRE(bases[0].bases.size() == 9);
	REQUIRE(bases[1].bases.size() == 9);

	Eigen::MatrixXd samples(3, 2);
	samples << 0.1, 0.2,
		0.5, 0.5,
		0.75, 0.25;
	require_partition_of_unity(bases[0], samples);
	require_partition_of_unity(bases[1], samples);
	CHECK(local_boundary.size() == 2);
}

TEST_CASE("P2_2d", "[bases]")
{
	TriQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(12, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 6; ++i)
	{
		quadr_tri_basis_value(i, quad.points, expected);
		polyfem::autogen::p_basis_value_2d(false, 2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		quadr_tri_basis_grad(i, quad.points, expected);
		polyfem::autogen::p_grad_basis_value_2d(false, 2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::p_nodes_2d(2, val);
	for (int i = 0; i < 6; ++i)
	{
		for (int d = 0; d < 2; ++d)
			REQUIRE(quadr_tri_local_node[i][d] / 2. == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("Pk_2d", "[bases]")
{
	Eigen::MatrixXd pts, val, grad;
	Eigen::VectorXd fgrad;

	for (int k = 0; k <= polyfem::autogen::MAX_P_BASES; ++k)
	{
		polyfem::autogen::p_nodes_2d(k, pts);

		// Test Kronecker-delta property.
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::p_basis_value_2d(false, k, i, pts, val);

			for (int j = 0; j < val.size(); ++j)
			{
				if (i == j)
					REQUIRE(val(j) == Catch::Approx(1).margin(1e-10));
				else
					REQUIRE(val(j) == Catch::Approx(0).margin(1e-10));
			}
		}

		TriQuadrature rule;
		Quadrature quad;
		rule.get_quadrature(k + 1, quad);

		for (bool bernstein : {false, true})
		{
			// Test partition of unity.
			Eigen::VectorXd value_sum = Eigen::VectorXd::Zero(quad.points.rows());
			for (int i = 0; i < pts.rows(); ++i)
			{
				polyfem::autogen::p_basis_value_2d(bernstein, k, i, quad.points, val);
				value_sum += val.col(0);
			}
			for (int j = 0; j < value_sum.size(); ++j)
				REQUIRE(value_sum(j) == Catch::Approx(1).margin(1e-10));

			// Test basis gradient with finite difference.
			for (int i = 0; i < pts.rows(); ++i)
			{
				polyfem::autogen::p_grad_basis_value_2d(bernstein, k, i, quad.points, grad);

				for (int j = 0; j < quad.points.rows(); ++j)
				{
					fd::finite_gradient(
						quad.points.row(j), [bernstein, k, i](const Eigen::VectorXd &x) -> double {
							Eigen::MatrixXd tmp;
							polyfem::autogen::p_basis_value_2d(bernstein, k, i, x.transpose(), tmp);
							return tmp(0);
						},
						fgrad);

					CHECK(fd::compare_gradient(grad.row(j), fgrad));
				}
			}
		}
	}
}

TEST_CASE("P1_3d", "[bases]")
{
	TetQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(8, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 4; ++i)
	{
		linear_tet_basis_value(i, quad.points, expected);
		polyfem::autogen::p_basis_value_3d(false, 1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		linear_tet_basis_grad(i, quad.points, expected);
		polyfem::autogen::p_grad_basis_value_3d(false, 1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::p_nodes_3d(1, val);
	for (int i = 0; i < 4; ++i)
	{
		for (int d = 0; d < 3; ++d)
			REQUIRE(linear_tet_local_node[i][d] == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("P2_3d", "[bases]")
{
	TetQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(8, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 10; ++i)
	{
		quadr_tet_basis_value(i, quad.points, expected);
		polyfem::autogen::p_basis_value_3d(false, 2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		quadr_tet_basis_grad(i, quad.points, expected);
		polyfem::autogen::p_grad_basis_value_3d(false, 2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::p_nodes_3d(2, val);
	for (int i = 0; i < 10; ++i)
	{
		for (int d = 0; d < 3; ++d)
			REQUIRE(quadr_tet_local_node[i][d] / 2. == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("P3_2d", "[bases]")
{
	Eigen::MatrixXd pts(10, 2);
	pts << 0, 0,
		1, 0,
		0, 1,
		1. / 3., 0,
		2. / 3., 0,
		2. / 3., 1. / 3.,
		1. / 3., 2. / 3.,
		0, 2. / 3.,
		0, 1. / 3.,
		1. / 3., 1. / 3.;

	Eigen::MatrixXd val;

	for (int i = 0; i < pts.rows(); ++i)
	{
		polyfem::autogen::p_basis_value_2d(false, 3, i, pts, val);

		for (int j = 0; j < val.size(); ++j)
		{
			if (i == j)
				REQUIRE(val(j) == Catch::Approx(1).margin(1e-10));
			else
				REQUIRE(val(j) == Catch::Approx(0).margin(1e-10));
		}
	}
}

TEST_CASE("Pk_3d", "[bases]")
{
	Eigen::MatrixXd pts, val, grad;
	Eigen::VectorXd fgrad;

	for (int k = 0; k <= polyfem::autogen::MAX_P_BASES; ++k)
	{
		polyfem::autogen::p_nodes_3d(k, pts);

		// Test Kronecker-delta property.
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::p_basis_value_3d(false, k, i, pts, val);

			for (int j = 0; j < val.size(); ++j)
			{
				if (i == j)
					REQUIRE(val(j) == Catch::Approx(1).margin(1e-10));
				else
					REQUIRE(val(j) == Catch::Approx(0).margin(1e-10));
			}
		}

		TetQuadrature rule;
		Quadrature quad;
		rule.get_quadrature(k + 1, quad);

		for (const bool bernstein : {false, true})
		{
			// Test partition of unity.
			Eigen::VectorXd value_sum = Eigen::VectorXd::Zero(quad.points.rows());
			for (int i = 0; i < pts.rows(); ++i)
			{
				polyfem::autogen::p_basis_value_3d(bernstein, k, i, quad.points, val);
				value_sum += val.col(0);
			}
			for (int j = 0; j < value_sum.size(); ++j)
				REQUIRE(value_sum(j) == Catch::Approx(1).margin(1e-10));

			// Test basis gradient with finite difference.
			for (int i = 0; i < pts.rows(); ++i)
			{
				polyfem::autogen::p_grad_basis_value_3d(bernstein, k, i, quad.points, grad);

				for (int j = 0; j < quad.points.rows(); ++j)
				{
					fd::finite_gradient(
						quad.points.row(j), [bernstein, k, i](const Eigen::VectorXd &x) -> double {
							Eigen::MatrixXd tmp;
							polyfem::autogen::p_basis_value_3d(bernstein, k, i, x.transpose(), tmp);
							return tmp(0);
						},
						fgrad);

					CHECK(fd::compare_gradient(grad.row(j), fgrad));
				}
			}
		}
	}
}

TEST_CASE("Q1_1d", "[bases]")
{
	LineQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(12, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 2; ++i)
	{
		linear_lin_basis_value(i, quad.points, expected);
		polyfem::autogen::q_basis_value_1d(1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		linear_lin_basis_grad(i, quad.points, expected);
		polyfem::autogen::q_grad_basis_value_1d(1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::q_nodes_1d(1, val);
	for (int i = 0; i < 2; ++i)
	{
		for (int d = 0; d < 1; ++d)
			REQUIRE(linear_quad_local_node[i][d] == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("Q2_1d", "[bases]")
{
	LineQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(12, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 3; ++i)
	{
		quadr_lin_basis_value(i, quad.points, expected);
		polyfem::autogen::q_basis_value_1d(2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		quadr_lin_basis_grad(i, quad.points, expected);
		polyfem::autogen::q_grad_basis_value_1d(2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::q_nodes_1d(2, val);
	for (int i = 0; i < 3; ++i)
	{
		for (int d = 0; d < 1; ++d)
			REQUIRE(quadr_lin_local_node[i][d] / 2. == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("Qk_1d", "[bases]")
{
	const int max_q_1d = 6;

	Eigen::MatrixXd pts, val, grad;
	Eigen::VectorXd fgrad;

	// k=-2 enables serendipity.
	for (int k = -2; k <= max_q_1d; ++k)
	{
		// k=-1 is not a valid input.
		if (k == -1)
			continue;

		polyfem::autogen::q_nodes_1d(k, pts);

		// Test Kronecker-delta property.
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::q_basis_value_1d(k, i, pts, val);

			for (int j = 0; j < val.size(); ++j)
			{
				if (i == j)
					REQUIRE(val(j) == Catch::Approx(1).margin(1e-10));
				else
					REQUIRE(val(j) == Catch::Approx(0).margin(1e-10));
			}
		}

		LineQuadrature rule;
		Quadrature quad;
		rule.get_quadrature(k > 0 ? k + 1 : 3, quad);

		// Test partition of unity.
		Eigen::VectorXd value_sum = Eigen::VectorXd::Zero(quad.points.rows());
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::q_basis_value_1d(k, i, quad.points, val);
			value_sum += val.col(0);
		}
		for (int j = 0; j < value_sum.size(); ++j)
		{
			REQUIRE(value_sum(j) == Catch::Approx(1).margin(1e-10));
		}

		// Test basis gradient with finite difference.
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::q_grad_basis_value_1d(k, i, quad.points, grad);

			for (int j = 0; j < quad.points.rows(); ++j)
			{
				fd::finite_gradient(
					quad.points.row(j), [k, i](const Eigen::VectorXd &x) -> double {
						Eigen::MatrixXd tmp;
						polyfem::autogen::q_basis_value_1d(k, i, x.transpose(), tmp);
						return tmp(0);
					},
					fgrad);

				CHECK(fd::compare_gradient(grad.row(j), fgrad));
			}
		}
	}
}

TEST_CASE("Q1_2d", "[bases]")
{
	QuadQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(12, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 4; ++i)
	{
		linear_quad_basis_value(i, quad.points, expected);
		polyfem::autogen::q_basis_value_2d(1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		linear_quad_basis_grad(i, quad.points, expected);
		polyfem::autogen::q_grad_basis_value_2d(1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::q_nodes_2d(1, val);
	for (int i = 0; i < 4; ++i)
	{
		for (int d = 0; d < 2; ++d)
			REQUIRE(linear_quad_local_node[i][d] == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("Q2_2d", "[bases]")
{
	QuadQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(12, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 9; ++i)
	{
		quadr_quad_basis_value(i, quad.points, expected);
		polyfem::autogen::q_basis_value_2d(2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		quadr_quad_basis_grad(i, quad.points, expected);
		polyfem::autogen::q_grad_basis_value_2d(2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::q_nodes_2d(2, val);
	for (int i = 0; i < 9; ++i)
	{
		for (int d = 0; d < 2; ++d)
			REQUIRE(quadr_quad_local_node[i][d] / 2. == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("Qk_2d", "[bases]")
{
	Eigen::MatrixXd pts, val, grad;
	Eigen::VectorXd fgrad;

	// k=-1 enables serendipity.
	for (int k = -2; k <= polyfem::autogen::MAX_Q_BASES; ++k)
	{
		// k=-1 is not a valid input.
		if (k == -1)
			continue;

		polyfem::autogen::q_nodes_2d(k, pts);

		// Test Kronecker-delta property.
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::q_basis_value_2d(k, i, pts, val);

			for (int j = 0; j < val.size(); ++j)
			{
				if (i == j)
					REQUIRE(val(j) == Catch::Approx(1).margin(1e-10));
				else
					REQUIRE(val(j) == Catch::Approx(0).margin(1e-10));
			}
		}

		// Test partition of unity.
		QuadQuadrature rule;
		Quadrature quad;
		rule.get_quadrature(k > 0 ? k + 1 : 3, quad);
		Eigen::VectorXd value_sum = Eigen::VectorXd::Zero(quad.points.rows());
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::q_basis_value_2d(k, i, quad.points, val);
			value_sum += val.col(0);
		}
		for (int j = 0; j < value_sum.size(); ++j)
		{
			REQUIRE(value_sum(j) == Catch::Approx(1).margin(1e-10));
		}

		// Test basis gradient with finite difference.
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::q_grad_basis_value_2d(k, i, quad.points, grad);

			for (int j = 0; j < quad.points.rows(); ++j)
			{
				fd::finite_gradient(
					quad.points.row(j), [k, i](const Eigen::VectorXd &x) -> double {
						Eigen::MatrixXd tmp;
						polyfem::autogen::q_basis_value_2d(k, i, x.transpose(), tmp);
						return tmp(0);
					},
					fgrad);

				CHECK(fd::compare_gradient(grad.row(j), fgrad));
			}
		}
	}
}

TEST_CASE("Q1_3d", "[bases]")
{
	HexQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(12, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 8; ++i)
	{
		linear_hex_basis_value(i, quad.points, expected);
		polyfem::autogen::q_basis_value_3d(1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		linear_hex_basis_grad(i, quad.points, expected);
		polyfem::autogen::q_grad_basis_value_3d(1, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::q_nodes_3d(1, val);
	for (int i = 0; i < 8; ++i)
	{
		for (int d = 0; d < 3; ++d)
			REQUIRE(linear_hex_local_node[i][d] == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("Q2_3d", "[bases]")
{
	HexQuadrature rule;
	Quadrature quad;
	rule.get_quadrature(12, quad);

	Eigen::MatrixXd expected, val;
	for (int i = 0; i < 27; ++i)
	{
		quadr_hex_basis_value(i, quad.points, expected);
		polyfem::autogen::q_basis_value_3d(2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));

		quadr_hex_basis_grad(i, quad.points, expected);
		polyfem::autogen::q_grad_basis_value_3d(2, i, quad.points, val);

		for (int j = 0; j < val.size(); ++j)
			REQUIRE(expected(j) == Catch::Approx(val(j)).margin(1e-10));
	}

	// Check nodes
	polyfem::autogen::q_nodes_3d(2, val);
	for (int i = 0; i < 27; ++i)
	{
		for (int d = 0; d < 3; ++d)
			REQUIRE(quadr_hex_local_node[i][d] / 2. == Catch::Approx(val(i, d)).margin(1e-10));
	}
}

TEST_CASE("Qk_3d", "[bases]")
{
	Eigen::MatrixXd pts, val, grad;
	Eigen::VectorXd fgrad;

	// k=-2 enables serendipity.
	for (int k = -2; k <= polyfem::autogen::MAX_Q_BASES; ++k)
	{
		// k=-1 is not a valid input.
		if (k == -1)
			continue;

		polyfem::autogen::q_nodes_3d(k, pts);

		// Test Kronecker-delta property.
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::q_basis_value_3d(k, i, pts, val);

			for (int j = 0; j < val.size(); ++j)
			{
				if (i == j)
					REQUIRE(val(j) == Catch::Approx(1).margin(1e-10));
				else
					REQUIRE(val(j) == Catch::Approx(0).margin(1e-10));
			}
		}

		HexQuadrature rule;
		Quadrature quad;
		rule.get_quadrature(k > 0 ? k + 1 : 3, quad);

		// Test partition of unity.
		Eigen::VectorXd value_sum = Eigen::VectorXd::Zero(quad.points.rows());
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::q_basis_value_3d(k, i, quad.points, val);
			value_sum += val.col(0);
		}
		for (int j = 0; j < value_sum.size(); ++j)
		{
			REQUIRE(value_sum(j) == Catch::Approx(1).margin(1e-10));
		}

		// Test basis gradient with finite difference.
		for (int i = 0; i < pts.rows(); ++i)
		{
			polyfem::autogen::q_grad_basis_value_3d(k, i, quad.points, grad);

			for (int j = 0; j < quad.points.rows(); ++j)
			{
				fd::finite_gradient(
					quad.points.row(j), [k, i](const Eigen::VectorXd &x) -> double {
						Eigen::MatrixXd tmp;
						polyfem::autogen::q_basis_value_3d(k, i, x.transpose(), tmp);
						return tmp(0);
					},
					fgrad);

				CHECK(fd::compare_gradient(grad.row(j), fgrad));
			}
		}
	}
}

TEST_CASE("MV_2d", "[bases]")
{
	Eigen::MatrixXd b, b_prime, b_dx, b_dy;
	const double eps = 1e-10;

	Eigen::MatrixXd polygon(6, 2);
	polygon.row(0) << 0, 0;
	polygon.row(1) << 1, 0;
	polygon.row(2) << 1, 1;
	polygon.row(3) << 1, 2;
	polygon.row(4) << 0, 2;
	polygon.row(5) << -1, 1;

	for (int i = 0; i < polygon.rows(); ++i)
	{
		MVPolygonalBasis2d::meanvalue(polygon, polygon.row(i), b, eps);

		for (int j = 0; j < b.size(); ++j)
		{
			if (i == j)
				REQUIRE(b(j) == Catch::Approx(1).margin(1e-10));
			else
				REQUIRE(b(j) == Catch::Approx(0).margin(1e-10));
		}
	}

	Eigen::MatrixXd pts(3, 2);
	pts.row(0) << 0.5, 0.5;
	pts.row(1) << 0, 0.5;
	// pts.row(2) << 0.5, 0;
	pts.row(2) << -0.5, 0;
	// pts.row(4) << 0.5, 1e-11;

	const double delta = 1e-6;

	for (int i = 0; i < pts.rows(); ++i)
	{
		Eigen::RowVector2d pt;
		MVPolygonalBasis2d::meanvalue(polygon, pts.row(i), b, eps);

		pt = pts.row(i);
		pt(0) += delta;
		MVPolygonalBasis2d::meanvalue(polygon, pt, b_dx, eps);

		pt = pts.row(i);
		pt(1) += delta;
		MVPolygonalBasis2d::meanvalue(polygon, pt, b_dy, eps);

		MVPolygonalBasis2d::meanvalue_derivative(polygon, pts.row(i), b_prime, eps);
		for (int j = 0; j < b.size(); ++j)
		{
			REQUIRE(!std::isnan(b(j)));
			REQUIRE(!std::isnan(b_prime(j, 0)));
			REQUIRE(!std::isnan(b_prime(j, 1)));

			const double dx = (b_dx(j) - b(j)) / delta;
			const double dy = (b_dy(j) - b(j)) / delta;

			REQUIRE(b_prime(j, 0) == Catch::Approx(dx).margin(delta * 10));
			REQUIRE(b_prime(j, 1) == Catch::Approx(dy).margin(delta * 10));
		}
	}
}

TEST_CASE("WS_2d", "[bases]")
{
	Eigen::MatrixXd b, b_prime, b_dx, b_dy;
	const double eps = 1e-10;

	Eigen::MatrixXd polygon(6, 2);
	polygon.row(0) << 0, 0;
	polygon.row(1) << 1, 0;
	polygon.row(2) << 1, 1;
	polygon.row(3) << 0.5, 2;
	polygon.row(4) << 0, 2;
	polygon.row(5) << -1, 1;

	for (int i = 0; i < polygon.rows(); ++i)
	{
		WSPolygonalBasis2d::wachspress(polygon, polygon.row(i), b, eps);

		for (int j = 0; j < b.size(); ++j)
		{
			if (i == j)
				REQUIRE(b(j) == Catch::Approx(1).margin(1e-10));
			else
				REQUIRE(b(j) == Catch::Approx(0).margin(1e-10));
		}
	}

	Eigen::MatrixXd pts(3, 2);
	pts.row(0) << 0.5, 0.5;
	pts.row(1) << 0, 0.5;
	// pts.row(2) << 0.5, 0;
	pts.row(2) << 0.5, 1.5;
	// pts.row(4) << 0.5, 1e-11;

	const double delta = 1e-6;

	for (int i = 0; i < pts.rows(); ++i)
	{
		Eigen::RowVector2d pt;
		WSPolygonalBasis2d::wachspress(polygon, pts.row(i), b, eps);

		pt = pts.row(i);
		pt(0) += delta;
		WSPolygonalBasis2d::wachspress(polygon, pt, b_dx, eps);

		pt = pts.row(i);
		pt(1) += delta;
		WSPolygonalBasis2d::wachspress(polygon, pt, b_dy, eps);

		WSPolygonalBasis2d::wachspress_derivative(polygon, pts.row(i), b_prime, eps);
		for (int j = 0; j < b.size(); ++j)
		{
			REQUIRE(!std::isnan(b(j)));
			REQUIRE(!std::isnan(b_prime(j, 0)));
			REQUIRE(!std::isnan(b_prime(j, 1)));

			const double dx = (b_dx(j) - b(j)) / delta;
			const double dy = (b_dy(j) - b(j)) / delta;

			REQUIRE(b_prime(j, 0) == Catch::Approx(dx).margin(delta * 10));
			REQUIRE(b_prime(j, 1) == Catch::Approx(dy).margin(delta * 10));
		}
	}
}

TEST_CASE("Prism", "[bases]")
{
	const int max_p_deg = polyfem::autogen::MAX_P_BASES;
	const int max_q_deg = 6;

	Eigen::MatrixXd nodes, val, grad, pts;
	Eigen::VectorXd fgrad;

	for (int p = 1; p <= max_p_deg; ++p)
	{
		for (int q = 1; q <= max_q_deg; ++q)
		{
			PrismQuadrature rule;
			Quadrature quad;
			rule.get_quadrature(p + 1, q + 1, quad);
			pts = quad.points;

			// Test partition of unity.
			polyfem::autogen::prism_nodes_3d(p, q, nodes);
			Eigen::VectorXd value_sum = Eigen::VectorXd::Zero(pts.rows());
			for (int i = 0; i < nodes.rows(); ++i)
			{
				polyfem::autogen::prism_basis_value_3d(p, q, i, pts, val);
				value_sum += val.col(0);
			}
			for (int j = 0; j < value_sum.size(); ++j)
			{
				REQUIRE(value_sum(j) == Catch::Approx(1).margin(1e-10));
			}

			for (int i = 0; i < nodes.rows(); ++i)
			{
				// interpolation
				polyfem::autogen::prism_basis_value_3d(p, q, i, nodes, val);
				for (int j = 0; j < val.size(); ++j)
				{
					if (j == i)
						REQUIRE(val(j) == Catch::Approx(1).margin(1e-10));
					else
						REQUIRE(val(j) == Catch::Approx(0).margin(1e-10));
				}

				// gradients
				polyfem::autogen::prism_grad_basis_value_3d(p, q, i, pts, grad);

				for (int j = 0; j < pts.rows(); ++j)
				{

					fd::finite_gradient(
						pts.row(j), [p, q, i](const Eigen::VectorXd &x) -> double {
							Eigen::MatrixXd tmp;
							polyfem::autogen::prism_basis_value_3d(p, q, i, x.transpose(), tmp);
							assert(tmp.size() == 1);
							return tmp(0);
						},
						fgrad);

					if (!fd::compare_gradient(grad.row(j), fgrad))
					{
						std::cout << "Gradient mismatch" << std::endl;
						std::cout << "Gradient: " << grad.row(j) << std::endl;
						std::cout << "Finite gradient: " << fgrad.transpose() << std::endl;
					}

					CHECK(fd::compare_gradient(grad.row(j), fgrad));
				}
			}
		}
	}
}

TEST_CASE("Pyramid", "[bases]")
{
	const int max_p_deg = polyfem::autogen::MAX_Pyramid_BASES;

	Eigen::MatrixXd nodes, val, grad, pts;
	Eigen::VectorXd fgrad;

	for (int p = 0; p <= max_p_deg; ++p)
	{
		PyramidQuadrature rule;
		Quadrature quad;
		rule.get_quadrature(p + 1, quad);
		pts = quad.points;

		polyfem::autogen::pyramid_nodes_3d(p, nodes);
		// The bases are rational functions: avoid the apex, where they are 0 / 0.
		if (nodes.rows() > 4)
			nodes(4, 2) -= 1e-7;

		// Test partition of unity.
		Eigen::VectorXd value_sum = Eigen::VectorXd::Zero(pts.rows());
		for (int i = 0; i < nodes.rows(); ++i)
		{
			polyfem::autogen::pyramid_basis_value_3d(p, i, pts, val);
			value_sum += val.col(0);
		}
		for (int j = 0; j < value_sum.size(); ++j)
		{
			REQUIRE(value_sum(j) == Catch::Approx(1).margin(1e-10));
		}

		for (int i = 0; i < nodes.rows(); ++i)
		{
			// interpolation
			polyfem::autogen::pyramid_basis_value_3d(p, i, nodes, val);
			for (int j = 0; j < val.size(); ++j)
			{
				if (j == i)
					REQUIRE(val(j) == Catch::Approx(1).margin(1e-10));
				else
				{
					if (j == 4)
					{
						// Moving the node changes the value by 1e-7 times the gradient.
						REQUIRE(val(j) == Catch::Approx(0).margin(1e-5));
					}
					else
					{
						REQUIRE(val(j) == Catch::Approx(0).margin(1e-10));
					}
				}
			}

			// gradients
			polyfem::autogen::pyramid_grad_basis_value_3d(p, i, pts, grad);

			for (int j = 0; j < pts.rows(); ++j)
			{

				fd::finite_gradient(
					pts.row(j), [p, i](const Eigen::VectorXd &x) -> double {
						Eigen::MatrixXd tmp;
						polyfem::autogen::pyramid_basis_value_3d(p, i, x.transpose(), tmp);
						assert(tmp.size() == 1);
						return tmp(0);
					},
					// Rounding errors grow with the order: a smaller step is not accurate enough.
					fgrad, fd::AccuracyOrder::SECOND, 1e-6);

				if (!fd::compare_gradient(grad.row(j), fgrad))
				{
					std::cout << "Gradient mismatch" << std::endl;
					std::cout << "Gradient: " << grad.row(j) << std::endl;
					std::cout << "Finite gradient: " << fgrad.transpose() << std::endl;
				}

				CHECK(fd::compare_gradient(grad.row(j), fgrad));
			}
		}
	}
}

TEST_CASE("P0 tets next to P1 tets get a node at their barycenter", "[bases]")
{
	// With no interior nodes in the space, cells used to have no node slot,
	// so the P0 node was looked up past the end of the slot array.
	Eigen::MatrixXd vertices(5, 3);
	vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1;
	Eigen::MatrixXi cells(2, 4);
	cells << 0, 1, 2, 3, 1, 2, 3, 4;
	const auto mesh = Mesh::create(MeshData(vertices, cells));
	const auto &mesh3d = dynamic_cast<const Mesh3D &>(*mesh);
	for (const int p0_cell : {0, 1})
	{
		CAPTURE(p0_cell);
		Eigen::VectorXi orders = Eigen::VectorXi::Ones(2);
		orders(p0_cell) = 0;
		std::vector<ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, InterfaceData> poly_face_to_data;
		std::shared_ptr<MeshNodes> mesh_nodes;
		const int n_bases = LagrangeBasis3d::build_bases(mesh3d, "Laplacian", 2, 2, orders, orders, false, false, false, false, false, bases, local_boundary, poly_face_to_data, mesh_nodes);
		CHECK(n_bases == 5);
		REQUIRE(bases[p0_cell].bases.size() == 1);
		const auto &global = bases[p0_cell].bases[0].global();
		REQUIRE(global.size() == 1);
		CHECK((global[0].node - mesh->cell_barycenter(p0_cell)).norm() < 1e-14);
		CHECK(bases[1 - p0_cell].bases.size() == 4);
	}
}
