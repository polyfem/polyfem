////////////////////////////////////////////////////////////////////////////////

#include <polyfem/quadrature/TriQuadrature.hpp>
#include <polyfem/quadrature/TetQuadrature.hpp>

#include <polyfem/quadrature/LineQuadrature.hpp>
#include <polyfem/quadrature/QuadQuadrature.hpp>
#include <polyfem/quadrature/HexQuadrature.hpp>
#include <polyfem/quadrature/PrismQuadrature.hpp>
#include <polyfem/quadrature/PyramidQuadrature.hpp>

#include <polyfem/assembler/ElementAssemblyValues.hpp>
#include <polyfem/basis/LagrangeBasis2d.hpp>
#include <polyfem/basis/LagrangeBasis3d.hpp>
#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/autogen/auto_q_bases.hpp>
#include <polyfem/autogen/prism_bases.hpp>
#include <polyfem/autogen/auto_pyramid_bases.hpp>

#include <polyfem/basis/barycentric/BarycentricBasis2d.hpp>
#include <polyfem/basis/barycentric/MVPolygonalBasis2d.hpp>
#include <polyfem/basis/barycentric/WSPolygonalBasis2d.hpp>
#include <polyfem/basis/function/QuadraticBSpline.hpp>
#include <polyfem/basis/function/QuadraticBSpline2d.hpp>
#include <polyfem/basis/function/QuadraticBSpline3d.hpp>
#include <polyfem/utils/BoundarySampler.hpp>

#include <finitediff.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <iostream>
#include <map>
#include <set>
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
		const int n_bases = LagrangeBasis2d::build_bases(mesh2d, "Laplacian", 2, 2, 2, true, false, false, true, false, bases, local_boundary, poly_edge_to_data, mesh_nodes, true);
		CHECK(n_bases == 6);
		REQUIRE(bases.size() == 1);
		REQUIRE(bases[0].bases.size() == 6);
		require_partition_of_unity(bases[0], tri_samples);
		require_gradients_finite(bases[0], tri_samples);

		// the weights change the functions
		const Eigen::VectorXd u = tri_samples.col(0), v = tri_samples.col(1);
		const Eigen::VectorXd t = 1 - u.array() - v.array();
		const Eigen::VectorXd denominator = 1.0 * t.array().square() + 1.5 * u.array().square() + 0.75 * v.array().square()
											+ 2 * (1.25 * t.array() * u.array() + 0.9 * u.array() * v.array() + 1.1 * v.array() * t.array());
		std::vector<assembler::AssemblyValues> values;
		bases[0].evaluate_bases(tri_samples, values);
		CHECK((values[1].val.array() - 1.5 * u.array().square() / denominator.array()).abs().maxCoeff() < 1e-12);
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

namespace
{
	/// Lagrange space on a small mesh, the cells are lists of vertices.
	struct LagrangeSpace
	{
		std::unique_ptr<Mesh> mesh;
		std::vector<ElementBases> bases, gbases;
		std::vector<LocalBoundary> local_boundary;
		int n_bases = 0;

		int dim() const { return mesh->dimension(); }
	};

	std::unique_ptr<Mesh> make_mesh(const Eigen::MatrixXd &vertices, const std::vector<std::vector<int>> &cells)
	{
		size_t width = 0;
		for (const auto &cell : cells)
			width = std::max(width, cell.size());
		Eigen::MatrixXi elements = Eigen::MatrixXi::Constant(cells.size(), width, -1);
		for (int i = 0; i < elements.rows(); ++i)
			for (int j = 0; j < cells[i].size(); ++j)
				elements(i, j) = cells[i][j];
		return Mesh::create(MeshData(vertices, elements));
	}

	int build_lagrange(const Mesh &mesh, const Eigen::VectorXi &p, const Eigen::VectorXi &q, const bool bernstein, const bool serendipity,
					   std::vector<ElementBases> &bases, std::vector<LocalBoundary> &local_boundary)
	{
		std::map<int, InterfaceData> interface_data;
		std::shared_ptr<MeshNodes> nodes;
		if (mesh.is_volume())
			return LagrangeBasis3d::build_bases(dynamic_cast<const Mesh3D &>(mesh), "Laplacian", 2, 2, p, q, bernstein, serendipity, false, false, false, bases, local_boundary, interface_data, nodes);
		return LagrangeBasis2d::build_bases(dynamic_cast<const Mesh2D &>(mesh), "Laplacian", 2, 2, p, bernstein, serendipity, false, false, false, bases, local_boundary, interface_data, nodes);
	}

	LagrangeSpace lagrange_space(const Eigen::MatrixXd &vertices, const std::vector<std::vector<int>> &cells, const Eigen::VectorXi &p, const Eigen::VectorXi &q,
								 const bool bernstein = false, const bool serendipity = false)
	{
		LagrangeSpace space;
		space.mesh = make_mesh(vertices, cells);
		const Eigen::VectorXi ones = Eigen::VectorXi::Ones(cells.size());
		std::vector<LocalBoundary> unused;
		build_lagrange(*space.mesh, ones, ones, false, false, space.gbases, unused);
		space.n_bases = build_lagrange(*space.mesh, p, q, bernstein, serendipity, space.bases, space.local_boundary);
		return space;
	}

	LagrangeSpace lagrange_space(const Eigen::MatrixXd &vertices, const std::vector<std::vector<int>> &cells, const int p, const int q)
	{
		return lagrange_space(vertices, cells, Eigen::VectorXi::Constant(cells.size(), p), Eigen::VectorXi::Constant(cells.size(), q));
	}

	/// Corners of an element in the reference element, with the ids of the nodes of the linear geometry.
	std::map<int, Eigen::RowVectorXd> reference_corners(const LagrangeSpace &space, const int e)
	{
		Eigen::MatrixXd nodes;
		if (space.mesh->is_volume())
		{
			if (space.mesh->is_simplex(e))
				autogen::p_nodes_3d(1, nodes);
			else if (space.mesh->is_cube(e))
				autogen::q_nodes_3d(1, nodes);
			else if (space.mesh->is_prism(e))
				autogen::prism_nodes_3d(1, 1, nodes);
			else
				autogen::pyramid_nodes_3d(1, nodes);
		}
		else if (space.mesh->is_simplex(e))
			autogen::p_nodes_2d(1, nodes);
		else
			autogen::q_nodes_2d(1, nodes);

		std::map<int, Eigen::RowVectorXd> corners;
		for (int j = 0; j < nodes.rows(); ++j)
			corners[space.gbases[e].bases[j].global()[0].index] = nodes.row(j);
		return corners;
	}

	/// Values of the global functions that do not vanish at a point of an element.
	std::map<int, double> global_values(const LagrangeSpace &space, const int e, const Eigen::MatrixXd &uv)
	{
		std::vector<AssemblyValues> values;
		space.bases[e].evaluate_bases(uv, values);
		std::map<int, double> result;
		for (int j = 0; j < values.size(); ++j)
			for (const auto &g : space.bases[e].bases[j].global())
				result[g.index] += g.val * values[j].val(0);
		return result;
	}

	/// Largest jump of the global functions over all edges and faces shared by two elements.
	double largest_jump(const LagrangeSpace &space)
	{
		double jump = 0;
		for (int a = 0; a < space.bases.size(); ++a)
		{
			const auto corners_a = reference_corners(space, a);
			for (int b = a + 1; b < space.bases.size(); ++b)
			{
				const auto corners_b = reference_corners(space, b);
				std::vector<int> common;
				for (const auto &[id, x] : corners_a)
					if (corners_b.count(id))
						common.push_back(id);
				if (common.size() < 2)
					continue;
				if (common.size() == 4)
				{
					// order the corners around the quad, the reference facet is a parallelogram
					const auto sum = [&](int i, int j) -> Eigen::RowVectorXd { return corners_a.at(common[i]) + corners_a.at(common[j]); };
					for (int i = 1; i < 4; ++i)
					{
						const int j = i == 1 ? 2 : 1, k = 6 - i - j;
						if ((sum(0, i) - sum(j, k)).norm() < 1e-12)
						{
							common = {common[0], common[j], common[i], common[k]};
							break;
						}
					}
				}

				for (const double s : {0., 0.13, 0.4, 0.85})
				{
					for (const double t : {0., 0.09, 0.55, 0.7})
					{
						std::array<double, 4> weights;
						if (common.size() == 2)
							weights = {{1 - s, s, 0, 0}};
						else if (common.size() == 3)
							weights = {{(1 - s) * (1 - t), s * (1 - t), t, 0}};
						else
							weights = {{(1 - s) * (1 - t), s * (1 - t), s * t, (1 - s) * t}};

						Eigen::MatrixXd uv_a = Eigen::MatrixXd::Zero(1, space.dim()), uv_b = uv_a;
						for (int i = 0; i < common.size(); ++i)
						{
							uv_a += weights[i] * corners_a.at(common[i]);
							uv_b += weights[i] * corners_b.at(common[i]);
						}
						auto difference = global_values(space, a, uv_a);
						for (const auto &[id, value] : global_values(space, b, uv_b))
							difference[id] -= value;
						for (const auto &[id, value] : difference)
							jump = std::max(jump, std::abs(value));
					}
				}
			}
		}
		return jump;
	}

	/// Largest error of the interpolation of a polynomial of the given degree inside the elements.
	double interpolation_error(const LagrangeSpace &space, const int degree)
	{
		const auto polynomial = [degree](const Eigen::RowVectorXd &x) {
			const double z = x.size() == 3 ? x(2) : 0;
			return std::pow(0.2 + 0.7 * x(0) - 0.4 * x(1) + 0.5 * z, degree)
				   + std::pow(0.4 - 0.3 * x(0) + 0.6 * x(1) + 0.2 * z, degree)
				   + std::pow(0.1 + 0.5 * x(0) + 0.3 * x(1) - 0.8 * z, degree);
		};

		double error = 0;
		for (int e = 0; e < space.bases.size(); ++e)
		{
			const auto corners = reference_corners(space, e);
			for (int k = 0; k < 6; ++k)
			{
				Eigen::MatrixXd uv = Eigen::MatrixXd::Zero(1, space.dim());
				double sum = 0;
				int i = 0;
				for (const auto &[id, x] : corners)
				{
					const double weight = 1 + ((3 * i++ + 5 * k) % 7);
					uv += weight * x;
					sum += weight;
				}
				uv /= sum;

				std::vector<AssemblyValues> values;
				space.bases[e].evaluate_bases(uv, values);
				Eigen::MatrixXd x;
				space.gbases[e].eval_geom_mapping(uv, x);
				double interpolated = 0;
				for (int j = 0; j < values.size(); ++j)
					for (const auto &g : space.bases[e].bases[j].global())
						interpolated += g.val * values[j].val(0) * polynomial(g.node);
				error = std::max(error, std::abs(interpolated - polynomial(x.row(0))));
			}
		}
		return error;
	}

	/// Largest number of wrong entries in the lists of the nodes of the faces: compares with the nodes that lie on the (flat) face.
	int count_wrong_face_nodes(const LagrangeSpace &space)
	{
		int wrong = 0;
		for (const LocalBoundary &lb : space.local_boundary)
		{
			const auto &bases = space.bases[lb.element_id()].bases;
			for (int i = 0; i < lb.size(); ++i)
			{
				const int face = lb.global_primitive_id(i);
				const Eigen::VectorXi nodes = space.bases[lb.element_id()].local_nodes_for_primitive(face, *space.mesh);
				std::set<int> found(nodes.data(), nodes.data() + nodes.size());
				std::set<int> expected;
				const Eigen::RowVector3d origin = space.mesh->point(space.mesh->face_vertex(face, 0));
				const Eigen::RowVector3d e1 = space.mesh->point(space.mesh->face_vertex(face, 1)) - origin;
				const Eigen::RowVector3d e2 = space.mesh->point(space.mesh->face_vertex(face, 2)) - origin;
				const Eigen::RowVector3d normal = e1.cross(e2).normalized();
				for (int j = 0; j < bases.size(); ++j)
					if (std::abs(normal.dot(bases[j].global()[0].node - origin)) < 1e-10)
						expected.insert(j);
				if (found != expected || found.size() != nodes.size())
					++wrong;
			}
		}
		return wrong;
	}

	/// The 24 rotations of the reference hexahedron as permutations of its vertices.
	std::vector<std::vector<int>> hex_rotations()
	{
		Eigen::Matrix<int, 8, 3> corners;
		corners << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1;
		std::vector<std::vector<int>> rotations;
		std::array<int, 3> axes = {{0, 1, 2}};
		do
		{
			for (int signs = 0; signs < 8; ++signs)
			{
				Eigen::Matrix3i r = Eigen::Matrix3i::Zero();
				for (int d = 0; d < 3; ++d)
					r(d, axes[d]) = (signs >> d) & 1 ? -1 : 1;
				if (r.determinant() != 1)
					continue;
				std::vector<int> permutation;
				for (int i = 0; i < 8; ++i)
				{
					const Eigen::Vector3i x = r * (2 * corners.row(i).transpose() - Eigen::Vector3i::Ones());
					for (int j = 0; j < 8; ++j)
						if (2 * corners.row(j).transpose() - Eigen::Vector3i::Ones() == x)
							permutation.push_back(j);
				}
				rotations.push_back(permutation);
			}
		} while (std::next_permutation(axes.begin(), axes.end()));
		return rotations;
	}

	std::vector<int> permuted(const std::vector<int> &cell, const std::vector<int> &permutation)
	{
		std::vector<int> result;
		for (const int i : permutation)
			result.push_back(cell[i]);
		return result;
	}

	/// n x m x k hexahedra, the inner vertices of the grid are moved.
	void hex_grid(const int n, const int m, const int k, const double perturbation, Eigen::MatrixXd &vertices, std::vector<std::vector<int>> &cells)
	{
		const auto id = [&](int x, int y, int z) { return z * (n + 1) * (m + 1) + y * (n + 1) + x; };
		vertices.resize((n + 1) * (m + 1) * (k + 1), 3);
		cells.clear();
		for (int z = 0; z <= k; ++z)
			for (int y = 0; y <= m; ++y)
				for (int x = 0; x <= n; ++x)
				{
					const int i = id(x, y, z);
					vertices.row(i) << x + perturbation * std::sin(3. * i + 1), y + perturbation * std::sin(5. * i + 2), z + perturbation * std::sin(7. * i + 3);
					if (x < n && y < m && z < k)
						cells.push_back({i, id(x + 1, y, z), id(x + 1, y + 1, z), id(x, y + 1, z), id(x, y, z + 1), id(x + 1, y, z + 1), id(x + 1, y + 1, z + 1), id(x, y + 1, z + 1)});
				}
	}
} // namespace

TEST_CASE("Hexahedral Lagrange bases are continuous for all orientations of two neighbors", "[bases][lagrange3d]")
{
	Eigen::MatrixXd vertices;
	std::vector<std::vector<int>> cells;
	hex_grid(2, 1, 1, 0.12, vertices, cells);
	const auto rotations = hex_rotations();
	REQUIRE(rotations.size() == 24);

	const int order = GENERATE(1, 2, 3);
	double jump = 0, error = 0;
	for (const auto &r0 : rotations)
	{
		for (const auto &r1 : rotations)
		{
			const LagrangeSpace space = lagrange_space(vertices, {permuted(cells[0], r0), permuted(cells[1], r1)}, order, order);
			REQUIRE(space.n_bases == (2 * order + 1) * (order + 1) * (order + 1));
			jump = std::max(jump, largest_jump(space));
			error = std::max(error, interpolation_error(space, order));
		}
	}
	CAPTURE(order);
	CHECK(jump < 1e-12);
	CHECK(error < 1e-12);
}

TEST_CASE("Hexahedral Lagrange bases on a grid with mixed orientations", "[bases][lagrange3d]")
{
	Eigen::MatrixXd vertices;
	std::vector<std::vector<int>> cells;
	hex_grid(2, 2, 2, 0.12, vertices, cells);
	const auto rotations = hex_rotations();
	for (int i = 0; i < cells.size(); ++i)
		cells[i] = permuted(cells[i], rotations[(7 * i + 3) % 24]);

	const int order = GENERATE(1, 2, 3);
	CAPTURE(order);
	const LagrangeSpace space = lagrange_space(vertices, cells, order, order);
	CHECK(space.n_bases == std::pow(2 * order + 1, 3));
	CHECK(largest_jump(space) < 1e-12);
	CHECK(interpolation_error(space, order) < 1e-12);
}

TEST_CASE("Prism Lagrange bases are continuous for all orders and orientations", "[bases][lagrange3d]")
{
	Eigen::MatrixXd vertices(8, 3);
	vertices << 0.1, 0, 0, 1, 0.1, 0, 1.1, 1, 0.1, 0, 1, 0, 0, 0, 1, 1, 0, 1.1, 1, 1.1, 1, 0.1, 1, 0.9;
	const std::vector<int> c0 = {0, 1, 2, 4, 5, 6}, c1 = {0, 2, 3, 4, 6, 7};
	const std::vector<std::vector<int>> rotations = {{0, 1, 2, 3, 4, 5}, {1, 2, 0, 4, 5, 3}, {2, 0, 1, 5, 3, 4}, {3, 5, 4, 0, 2, 1}, {4, 3, 5, 1, 0, 2}, {5, 4, 3, 2, 1, 0}};

	const int p = GENERATE(1, 2, 3, 4);
	const int q = GENERATE(1, 2, 3, 4);
	CAPTURE(p, q);
	double jump = 0, error = 0;
	for (const auto &r0 : rotations)
	{
		for (const auto &r1 : rotations)
		{
			const LagrangeSpace space = lagrange_space(vertices, {permuted(c0, r0), permuted(c1, r1)}, p, q);
			REQUIRE(space.n_bases == (p + 1) * (p + 1) * (q + 1));
			jump = std::max(jump, largest_jump(space));
			error = std::max(error, interpolation_error(space, std::min(p, q)));
		}
	}
	CHECK(jump < 1e-11);
	CHECK(error < 1e-11);
}

TEST_CASE("Prisms on top of each other are continuous", "[bases][lagrange3d]")
{
	Eigen::MatrixXd vertices(9, 3);
	vertices << 0, 0, 0, 1, 0.1, 0, 0.1, 1, 0, 0, 0, 1, 1, 0, 1.1, 0, 1.1, 1, 0.1, 0, 2, 1, 0, 2, 0, 1, 2.1;
	const int p = GENERATE(1, 2, 3, 4);
	const int q = GENERATE(1, 3, 4);
	CAPTURE(p, q);
	for (const std::vector<int> &top : {std::vector<int>{3, 4, 5, 6, 7, 8}, std::vector<int>{4, 5, 3, 7, 8, 6}, std::vector<int>{6, 8, 7, 3, 5, 4}, std::vector<int>{8, 7, 6, 5, 4, 3}})
	{
		const LagrangeSpace space = lagrange_space(vertices, {{0, 1, 2, 3, 4, 5}, top}, p, q);
		CHECK(space.n_bases == (p + 1) * (p + 2) / 2 * (2 * q + 1));
		CHECK(largest_jump(space) < 1e-11);
		CHECK(interpolation_error(space, std::min(p, q)) < 1e-11);
	}
}

TEST_CASE("Hybrid Lagrange bases of one order are continuous", "[bases][lagrange3d]")
{
	// a cube with a prism on the side, a pyramid on the top and two tets next to the pyramid
	Eigen::MatrixXd vertices(12, 3);
	vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1,
		1.7, 0.5, 0, 1.7, 0.5, 1, 0.5, 0.5, 1.7, 1.4, 0.4, 1.8;
	std::vector<std::vector<int>> cells = {{0, 1, 2, 3, 4, 5, 6, 7}, {1, 8, 2, 5, 9, 6}, {4, 5, 6, 7, 10}, {5, 6, 10, 11}, {5, 9, 6, 11}};
	const auto rotations = hex_rotations();

	const int order = GENERATE(1, 2, 3);
	const bool top_first = GENERATE(false, true); // both orientations of the hex are accepted
	const bool hex_last = GENERATE(false, true);
	CAPTURE(order, top_first, hex_last);
	const std::vector<int> hex = top_first ? std::vector<int>{4, 5, 6, 7, 0, 1, 2, 3} : cells[0];
	if (hex_last)
		std::reverse(cells.begin(), cells.end());
	for (int i = 0; i < rotations.size(); ++i)
	{
		std::vector<std::vector<int>> rotated = cells;
		rotated[hex_last ? 4 : 0] = permuted(hex, rotations[i]);
		const LagrangeSpace space = lagrange_space(vertices, rotated, order, order);
		REQUIRE(space.mesh->n_faces() == 19);
		int n_boundary_faces = 0;
		for (const LocalBoundary &lb : space.local_boundary)
			n_boundary_faces += lb.size();
		CHECK(n_boundary_faces == 14);
		CHECK(largest_jump(space) < 1e-11);
		CHECK(interpolation_error(space, order) < 1e-11);
	}
}

TEST_CASE("Pyramid Lagrange bases are continuous for all orders and orientations", "[bases][lagrange3d]")
{
	// The common face is the base, or the triangle 1, 2, 4 with the apex of the second pyramid at any of its vertices.
	Eigen::MatrixXd vertices(12, 3);
	vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0.5, 0.5, 1,
		2, 0, 0.2, 2, 1, 0.2, 1.5, 0.7, 1.6, 2, 1.2, 0.6, 2, -0.2, 0.6, 1.5, 0.3, 1.6, 0.4, 0.6, -1;
	const std::vector<int> first = {0, 1, 2, 3, 4};
	const std::vector<std::vector<int>> neighbors = {{0, 3, 2, 1, 11}, {1, 5, 6, 2, 4}, {2, 8, 7, 4, 1}, {4, 10, 9, 1, 2}};
	const std::vector<std::vector<int>> rotations = {{0, 1, 2, 3, 4}, {1, 2, 3, 0, 4}, {2, 3, 0, 1, 4}, {3, 0, 1, 2, 4}};

	const int order = GENERATE(1, 2, 3, 4);
	CAPTURE(order);
	const auto n_nodes = [](const int p) { return (p + 1) * (p + 2) * (2 * p + 3) / 6; };
	for (const auto &second : neighbors)
		for (const auto &r0 : rotations)
			for (const auto &r1 : rotations)
			{
				// Only the used vertices.
				std::vector<std::vector<int>> cells = {permuted(first, r0), permuted(second, r1)};
				std::map<int, int> index;
				for (auto &cell : cells)
					for (int &v : cell)
						v = index.emplace(v, int(index.size())).first->second;
				Eigen::MatrixXd used(index.size(), 3);
				for (const auto &[old_index, new_index] : index)
					used.row(new_index) = vertices.row(old_index);

				const LagrangeSpace space = lagrange_space(used, cells, order, order);
				REQUIRE(space.mesh->n_faces() == 9);
				const int n_common_nodes = second[4] == 11 ? (order + 1) * (order + 1) : (order + 1) * (order + 2) / 2;
				REQUIRE(space.n_bases == 2 * n_nodes(order) - n_common_nodes);
				CHECK(largest_jump(space) < 1e-10);
				CHECK(interpolation_error(space, order) < 1e-10);
				CHECK(count_wrong_face_nodes(space) == 0);
			}
}

TEST_CASE("Triangles of all orders can be built", "[bases][lagrange2d]")
{
	Eigen::MatrixXd vertices(4, 2);
	vertices << 0, 0, 1, 0.1, 1.1, 1, 0, 1.2;
	const bool bernstein = GENERATE(false, true);
	for (int order = 1; order <= (bernstein ? 4 : 7); ++order)
	{
		CAPTURE(bernstein, order);
		const Eigen::VectorXi orders = Eigen::VectorXi::Constant(2, order);
		const LagrangeSpace space = lagrange_space(vertices, {{0, 1, 2}, {2, 3, 0}}, orders, orders, bernstein);
		CHECK(space.n_bases == (order + 1) * (order + 1));
		CHECK(largest_jump(space) < 1e-9);
		if (!bernstein)
			CHECK(interpolation_error(space, order) < 1e-9);
	}
}

TEST_CASE("Lists of the nodes of the faces", "[bases][lagrange3d]")
{
	Eigen::MatrixXd vertices(8, 3);
	vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1;

	for (int order = 1; order <= 4; ++order)
	{
		CAPTURE(order);
		CHECK(count_wrong_face_nodes(lagrange_space(vertices.topRows(5), {{0, 1, 3, 4}}, order, order)) == 0);
		CHECK(count_wrong_face_nodes(lagrange_space(vertices.topRows(5), {{0, 1, 2, 3, 4}}, order, order)) == 0);
		if (order <= 3)
			CHECK(count_wrong_face_nodes(lagrange_space(vertices, {{0, 1, 2, 3, 4, 5, 6, 7}}, order, order)) == 0);
		for (int q = 1; q <= 4; ++q)
		{
			CAPTURE(q);
			CHECK(count_wrong_face_nodes(lagrange_space(vertices, {{0, 1, 3, 4, 5, 7}}, order, q)) == 0);
		}
	}
}

TEST_CASE("Triangles are constrained to neighbors of lower order", "[bases][lagrange2d]")
{
	Eigen::MatrixXd vertices(6, 2);
	vertices << 0, 0, 1, 0.1, 1.1, 1, 0, 1.2, 1.9, 0.3, 0.7, 2;
	for (const std::vector<int> &quad : {std::vector<int>{0, 1, 2, 3}, std::vector<int>{2, 3, 0, 1}})
	{
		for (int lower = 1; lower <= 3; ++lower)
		{
			for (int higher = lower; higher <= 4; ++higher)
			{
				CAPTURE(lower, higher);
				const LagrangeSpace space = lagrange_space(vertices, {quad, {1, 4, 2}, {3, 2, 5}}, Eigen::Vector3i(lower, higher, lower), Eigen::Vector3i::Zero());
				CHECK(largest_jump(space) < 1e-11);
				CHECK(interpolation_error(space, lower) < 1e-11);
			}
		}
	}
}

TEST_CASE("Tetrahedra are constrained to prisms of lower order", "[bases][lagrange3d]")
{
	// a prism with a tet on the top and one that shares only a vertical edge
	Eigen::MatrixXd vertices(9, 3);
	vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0.3, 0.3, 2, -0.8, -0.3, 0.4, -0.2, -0.9, 0.6;
	const std::vector<std::vector<int>> cells = {{0, 1, 2, 3, 4, 5}, {3, 4, 5, 6}, {0, 3, 7, 8}};

	const int p = GENERATE(1, 2, 3);
	const int q = GENERATE(1, 2, 3);
	const int order = GENERATE(3, 4);
	CAPTURE(p, q, order);
	const LagrangeSpace space = lagrange_space(vertices, cells, Eigen::Vector3i(p, order, order), Eigen::Vector3i(q, order, order));
	CHECK(largest_jump(space) < 1e-10);
	CHECK(interpolation_error(space, std::min(p, q)) < 1e-10);
}

TEST_CASE("The base of a pyramid is constrained to a prism of lower order", "[bases][lagrange3d]")
{
	Eigen::MatrixXd vertices(7, 3);
	vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0.5, -0.8, 0.5;
	const std::vector<int> pyramid = {0, 1, 4, 3};

	const int p = GENERATE(1, 2, 3);
	const int q = GENERATE(1, 2, 3);
	const int order = GENERATE(3, 4);
	CAPTURE(p, q, order);
	for (int start = 0; start < 4; ++start)
	{
		std::vector<int> cell;
		for (int i = 0; i < 4; ++i)
			cell.push_back(pyramid[(start + i) % 4]);
		cell.push_back(6);
		const LagrangeSpace space = lagrange_space(vertices, {{0, 1, 2, 3, 4, 5}, cell}, Eigen::Vector2i(p, order), Eigen::Vector2i(q, order));
		CHECK(largest_jump(space) < 1e-10);
		CHECK(interpolation_error(space, std::min(p, q)) < 1e-10);
	}
}

TEST_CASE("Mixed orders that cannot be constrained are rejected", "[bases][lagrange2d][lagrange3d]")
{
	Eigen::MatrixXd v2(8, 2);
	v2 << 0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1, 3, 0, 3, 1;
	const std::vector<std::vector<int>> quads = {{0, 1, 4, 3}, {1, 2, 5, 4}};
	const std::vector<std::vector<int>> quad_and_triangle = {{0, 1, 4, 3}, {1, 2, 4}};
	const auto build_2d = [&](const std::vector<std::vector<int>> &cells, const int a, const int b) {
		lagrange_space(v2.topRows(6), cells, Eigen::Vector2i(a, b), Eigen::Vector2i::Zero());
	};
	CHECK_THROWS(build_2d(quads, 1, 2));
	CHECK_THROWS(build_2d(quads, 3, 2));
	CHECK_THROWS(build_2d(quad_and_triangle, 2, 1));
	CHECK_NOTHROW(build_2d(quads, 2, 2));
	// the orders of elements that do not touch are independent
	CHECK_NOTHROW(lagrange_space(v2, {{0, 1, 4, 3}, {2, 6, 7, 5}}, Eigen::Vector2i(1, 2), Eigen::Vector2i::Zero()));

	Eigen::MatrixXd v3;
	std::vector<std::vector<int>> hexes;
	hex_grid(2, 1, 1, 0, v3, hexes);
	const auto build_3d = [&](const std::vector<std::vector<int>> &cells, const Eigen::VectorXi &p, const Eigen::VectorXi &q) {
		lagrange_space(v3, cells, p, q);
	};
	CHECK_THROWS(build_3d(hexes, Eigen::Vector2i(1, 2), Eigen::Vector2i(1, 2)));
	CHECK_THROWS(build_3d(hexes, Eigen::Vector2i(3, 2), Eigen::Vector2i(3, 2)));

	// hexahedron next to a prism, the shared face has the orders p and q of the prism
	const std::vector<int> hex = hexes[0], prism = {hexes[1][0], hexes[1][1], hexes[1][3], hexes[1][4], hexes[1][5], hexes[1][7]};
	CHECK_NOTHROW(build_3d({hex, prism}, Eigen::Vector2i(2, 2), Eigen::Vector2i(2, 2)));
	CHECK_THROWS(build_3d({hex, prism}, Eigen::Vector2i(2, 2), Eigen::Vector2i(2, 1)));
	CHECK_THROWS(build_3d({hex, prism}, Eigen::Vector2i(2, 1), Eigen::Vector2i(2, 2)));

	// pyramid on a hexahedron
	const std::vector<int> pyramid = {hexes[0][1], hexes[0][2], hexes[0][6], hexes[0][5], hexes[1][1]};
	CHECK_NOTHROW(build_3d({hex, pyramid}, Eigen::Vector2i(2, 2), Eigen::Vector2i(2, 2)));
	CHECK_THROWS(build_3d({hex, pyramid}, Eigen::Vector2i(1, 2), Eigen::Vector2i(1, 2)));
	CHECK_THROWS(build_3d({hex, pyramid}, Eigen::Vector2i(2, 1), Eigen::Vector2i(2, 1)));
}

TEST_CASE("Orders without basis functions are rejected", "[bases][lagrange2d][lagrange3d]")
{
	Eigen::MatrixXd v3(8, 3);
	v3 << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1;
	const Eigen::MatrixXd v2 = v3.topLeftCorner(4, 2);
	const auto build = [&](const std::vector<int> &cell, const int p, const int q, const bool bernstein, const bool serendipity) {
		const bool is_volume = q > 0;
		lagrange_space(is_volume ? v3 : v2, {cell}, Eigen::VectorXi::Constant(1, p), Eigen::VectorXi::Constant(1, q), bernstein, serendipity);
	};
	const std::vector<int> quad = {0, 1, 2, 3}, triangle = {0, 1, 2}, hex = {0, 1, 2, 3, 4, 5, 6, 7}, tet = {0, 1, 3, 4}, prism = {0, 1, 3, 4, 5, 7}, pyramid = {0, 1, 2, 3, 4};

	CHECK_NOTHROW(build(quad, 3, 0, false, false));
	CHECK_THROWS(build(quad, 4, 0, false, false));
	CHECK_NOTHROW(build(hex, 3, 3, false, false));
	CHECK_THROWS(build(hex, 4, 4, false, false));
	CHECK_THROWS(build(pyramid, 5, 5, false, false));
	CHECK_NOTHROW(build(prism, 2, 6, false, false));
	CHECK_THROWS(build(prism, 2, 7, false, false));

	for (const int order : {1, 3})
	{
		CHECK_THROWS(build(quad, order, 0, false, true));
		CHECK_THROWS(build(hex, order, order, false, true));
	}
	CHECK_NOTHROW(build(quad, 2, 0, false, true));
	CHECK_NOTHROW(build(hex, 2, 2, false, true));

	CHECK_NOTHROW(build(triangle, 4, 0, true, false));
	CHECK_THROWS(build(triangle, 5, 0, true, false));
	CHECK_THROWS(build(tet, 5, 5, true, false));
}

TEST_CASE("Bernstein bases that would be discontinuous are rejected", "[bases][lagrange2d][lagrange3d]")
{
	Eigen::MatrixXd v2(6, 2);
	v2 << 0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1;
	const auto build = [](const Eigen::MatrixXd &vertices, const std::vector<std::vector<int>> &cells, const int a, const int b) {
		return lagrange_space(vertices, cells, Eigen::Vector2i(a, b), Eigen::Vector2i(a, b), true);
	};
	const std::vector<std::vector<int>> triangles = {{0, 1, 4}, {0, 4, 3}}, quad_and_triangle = {{0, 1, 4, 3}, {1, 2, 4}};
	CHECK_THROWS(build(v2, quad_and_triangle, 2, 2));
	CHECK_THROWS(build(v2, triangles, 2, 3));
	CHECK(largest_jump(build(v2, triangles, 3, 3)) < 1e-12);
	CHECK(largest_jump(build(v2, quad_and_triangle, 1, 1)) < 1e-12);

	Eigen::MatrixXd v3(7, 3);
	v3 << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0.3, 0.3, 2;
	const std::vector<std::vector<int>> prism_and_tet = {{0, 1, 2, 3, 4, 5}, {3, 4, 5, 6}}, tets = {{0, 1, 2, 3}, {1, 2, 3, 5}};
	CHECK_THROWS(build(v3, prism_and_tet, 2, 2));
	CHECK_THROWS(build(v3, tets, 2, 3));
	CHECK(largest_jump(build(v3, tets, 3, 3)) < 1e-12);
}

TEST_CASE("Rational geometry of a quarter of a disk", "[bases][lagrange2d]")
{
	// the arc is a rational quadratic curve with weights 1, cos(pi / 4), 1 in Bernstein form
	const double c = std::sqrt(0.5);
	Eigen::MatrixXd vertices(3, 2);
	vertices << 0, 0, 1, 0, 0, 1;
	MeshData data(vertices, Eigen::RowVector3i(0, 1, 2));
	data.higher_order_nodes.resize(6, 2);
	data.higher_order_nodes << vertices, 0.5, 0, c, c, 0, 0.5;
	data.higher_order_connectivity = {{0, 1, 2, 3, 4, 5}};
	data.higher_order_weights = {{1, 1, 1, 1, (1 + c) / 2, 1}};
	const auto mesh = Mesh::create(data);
	REQUIRE(mesh->is_rational());

	const auto area = [&](const bool use_rational_weights) {
		std::vector<ElementBases> bases;
		std::vector<LocalBoundary> local_boundary;
		std::map<int, InterfaceData> interface_data;
		std::shared_ptr<MeshNodes> nodes;
		LagrangeBasis2d::build_bases(dynamic_cast<const Mesh2D &>(*mesh), "Laplacian", 14, 14, 2, false, false, false, false, false, bases, local_boundary, interface_data, nodes, use_rational_weights);
		ElementAssemblyValues vals;
		vals.compute(0, false, bases[0], bases[0]);
		return (vals.det.array() * vals.quadrature.weights.array()).sum();
	};
	CHECK(area(true) == Catch::Approx(M_PI / 4).epsilon(1e-7));
	CHECK(std::abs(area(false) - M_PI / 4) > 1e-3);
}

TEST_CASE("Normals of the faces of the reference elements point outward", "[bases][boundary_sampler]")
{
	using polyfem::utils::BoundarySampler;
	const auto check = [](const int n_faces, const Eigen::MatrixXd &nodes, const std::function<Eigen::MatrixXd(int)> &corners, const std::function<void(int, Eigen::MatrixXd &)> &normal) {
		for (int face = 0; face < n_faces; ++face)
		{
			CAPTURE(n_faces, face);
			Eigen::MatrixXd n;
			normal(face, n);
			const Eigen::RowVectorXd outward = corners(face).colwise().mean() - nodes.colwise().mean();
			CHECK(n.row(0).dot(outward) > 0);
		}
	};
	Eigen::MatrixXd nodes;
	autogen::p_nodes_2d(1, nodes);
	check(3, nodes, BoundarySampler::tri_local_node_coordinates_from_edge, BoundarySampler::normal_for_tri_edge);
	autogen::q_nodes_2d(1, nodes);
	check(4, nodes, BoundarySampler::quad_local_node_coordinates_from_edge, BoundarySampler::normal_for_quad_edge);
	autogen::p_nodes_3d(1, nodes);
	check(4, nodes, BoundarySampler::tet_local_node_coordinates_from_face, BoundarySampler::normal_for_tri_face);
	autogen::q_nodes_3d(1, nodes);
	check(6, nodes, BoundarySampler::hex_local_node_coordinates_from_face, BoundarySampler::normal_for_quad_face);
	autogen::prism_nodes_3d(1, 1, nodes);
	check(5, nodes, BoundarySampler::prism_local_node_coordinates_from_face, BoundarySampler::normal_for_prism_face);
	autogen::pyramid_nodes_3d(1, nodes);
	check(5, nodes, BoundarySampler::pyramid_local_node_coordinates_from_face, BoundarySampler::normal_for_pyramid_face);
}

TEST_CASE("Weights of the corners of boundary samples", "[bases][boundary_sampler]")
{
	using polyfem::utils::BoundarySampler;
	Eigen::MatrixXd vertices(8, 3);
	vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1;

	const auto corners_of = [](const Mesh &mesh, const int lf) {
		if (mesh.is_simplex(0))
			return BoundarySampler::tet_local_node_coordinates_from_face(lf);
		if (mesh.is_cube(0))
			return BoundarySampler::hex_local_node_coordinates_from_face(lf);
		return mesh.is_prism(0) ? BoundarySampler::prism_local_node_coordinates_from_face(lf) : BoundarySampler::pyramid_local_node_coordinates_from_face(lf);
	};

	for (const std::vector<int> &cell : {std::vector<int>{0, 1, 3, 4}, std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}, std::vector<int>{0, 1, 3, 4, 5, 7}, std::vector<int>{0, 1, 2, 3, 4}})
	{
		CAPTURE(cell.size());
		const LagrangeSpace space = lagrange_space(vertices, {cell}, 1, 1);
		REQUIRE(space.local_boundary.size() == 1);
		const LocalBoundary &lb = space.local_boundary[0];

		// all faces together, first the quadrature points and then the samples
		for (const bool quadrature : {true, false})
		{
			Eigen::MatrixXd uv, points, normals;
			Eigen::VectorXd weights;
			Eigen::VectorXi ids;
			if (quadrature)
				BoundarySampler::boundary_quadrature(lb, {{3, 3}}, *space.mesh, false, uv, points, normals, weights, ids);
			else
				BoundarySampler::sample_boundary(lb, 4, *space.mesh, false, uv, points, ids);

			double error = 0;
			for (int i = 0; i < points.rows(); ++i)
			{
				int k = 0;
				while (lb.global_primitive_id(k) != ids(i))
					++k;
				const Eigen::MatrixXd corners = corners_of(*space.mesh, lb[k]);
				REQUIRE(uv.cols() >= corners.rows());
				error = std::max(error, (uv.row(i).head(corners.rows()) * corners - points.row(i)).norm());
				error = std::max(error, std::abs(uv.row(i).sum() - 1));
			}
			// the samples at the apex of the pyramid are moved
			CHECK(error < 1e-7);
		}
	}
}

TEST_CASE("Pyramid bases are finite at the samples of the faces", "[bases][boundary_sampler]")
{
	Eigen::MatrixXd vertices(5, 3);
	vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0.3, 0.4, 1;
	for (int order = 1; order <= 3; ++order)
	{
		const LagrangeSpace space = lagrange_space(vertices, {{0, 1, 2, 3, 4}}, order, order);
		for (int face = 0; face < 5; ++face)
		{
			CAPTURE(order, face);
			Eigen::MatrixXd uv, samples, mapped;
			polyfem::utils::BoundarySampler::sample_parametric_pyramid_face(face, 5, uv, samples);
			std::vector<AssemblyValues> values;
			space.bases[0].evaluate_bases(samples, values);
			for (const auto &v : values)
				CHECK(v.val.allFinite());
			space.gbases[0].eval_geom_mapping(samples, mapped);
			CHECK(mapped.allFinite());
			CHECK(mapped.col(2).maxCoeff() < 1 + 1e-6);
		}
	}
}

TEST_CASE("Mean value and Wachspress bases on edges and with any unit of length", "[bases][polygon]")
{
	Eigen::MatrixXd polygon(5, 2);
	polygon << 0, 0, 1, 0.1, 1.2, 0.9, 0.5, 1.4, -0.2, 0.8;
	const bool mean_value = GENERATE(true, false);
	const double scale = GENERATE(1., 1e-6, 1e6);
	const bool clockwise = GENERATE(false, true);
	CAPTURE(mean_value, scale, clockwise);
	std::vector<int> cell = {0, 1, 2, 3, 4};
	if (clockwise)
		std::reverse(cell.begin(), cell.end());

	const auto mesh = make_mesh(scale * polygon, {cell});
	const auto &mesh2d = dynamic_cast<const Mesh2D &>(*mesh);
	std::vector<ElementBases> bases(1);
	std::vector<LocalBoundary> local_boundary;
	std::map<int, Eigen::MatrixXd> mapped_boundary;
	const auto build = mean_value ? MVPolygonalBasis2d::build_bases : WSPolygonalBasis2d::build_bases;
	CHECK(build("Laplacian", 1, mesh2d, 0, 2, 2, bases, local_boundary, mapped_boundary) == 5);
	Eigen::MatrixXd nodes(5, 2);
	for (int j = 0; j < 5; ++j)
		nodes.row(j) = bases[0].bases[j].global()[0].node;

	// centers of the edges, vertices, and a point inside
	Eigen::MatrixXd points(11, 2);
	for (int i = 0; i < 5; ++i)
	{
		points.row(i) = (0.3 * nodes.row(i) + 0.7 * nodes.row((i + 1) % 5));
		points.row(5 + i) = nodes.row(i);
	}
	points.row(10) = nodes.colwise().mean();

	std::vector<AssemblyValues> values, gradients;
	bases[0].evaluate_bases(points, values);
	bases[0].evaluate_grads(points, gradients);
	for (int q = 0; q < points.rows(); ++q)
	{
		CAPTURE(q);
		// linear functions and their gradients are exact
		Eigen::RowVector2d x = Eigen::RowVector2d::Zero(), sum = x;
		Eigen::Matrix2d gradient = Eigen::Matrix2d::Zero();
		for (int j = 0; j < 5; ++j)
		{
			x += values[j].val(q) * nodes.row(j);
			sum += gradients[j].grad.row(q);
			gradient += nodes.row(j).transpose() * gradients[j].grad.row(q);
		}
		CHECK((x - points.row(q)).norm() < 1e-9 * scale);
		CHECK(sum.norm() < 1e-6 / scale);
		CHECK((gradient - Eigen::Matrix2d::Identity()).norm() < 1e-6);
	}
}

TEST_CASE("Gradients of mean value bases close to an edge", "[bases][polygon]")
{
	Eigen::MatrixXd polygon(5, 2);
	polygon << 0, 0, 1, 0, 1.2, 0.9, 0.5, 1.4, -0.2, 0.8;
	Eigen::MatrixXd limit, close;
	MVPolygonalBasis2d::meanvalue_derivative(polygon, Eigen::RowVector2d(0.3, 1e-4), limit, 0);
	MVPolygonalBasis2d::meanvalue_derivative(polygon, Eigen::RowVector2d(0.3, 1e-8), close, 0);
	CHECK((limit - close).norm() < 1e-2);
	CHECK(limit.norm() > 1);
}
