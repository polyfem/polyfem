////////////////////////////////////////////////////////////////////////////////
#include <polyfem/State.hpp>
#include <polyfem/quadrature/LineQuadrature.hpp>
#include <polyfem/quadrature/TriQuadrature.hpp>
#include <polyfem/quadrature/TetQuadrature.hpp>
#include <polyfem/quadrature/PrismQuadrature.hpp>
#include <polyfem/quadrature/PyramidQuadrature.hpp>
#include <polyfem/quadrature/PolygonQuadrature.hpp>
#include <polyfem/quadrature/PolyhedronQuadrature.hpp>
#include <polyfem/utils/RefElementSampler.hpp>
#include <polyfem/varforms/VarForm.hpp>

#include "VarFormTestAccess.hpp"

#include <iostream>
#include <cmath>
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
////////////////////////////////////////////////////////////////////////////////

using namespace polyfem;
using namespace polyfem::quadrature;

const double pi = 3.14159265358979323846264338327950288419717;

////////////////////////////////////////////////////////////////////////////////

namespace
{

	// double p01_exact() {
	// 	return pi * pi / 6.0;
	// }

	// Eigen::VectorXd p01_fun(const Eigen::MatrixXd &x) {
	// 	Eigen::VectorXd f = 1.0 / (1.0 - x.row(0).array() * x.row(1).array());
	// 	return f;
	// }

	// Eigen::AlignedBox2d p01_lim() {
	// 	Eigen::AlignedBox2d box;
	// 	box.min().setConstant(0.0);
	// 	box.max().setConstant(1.0);
	// 	return box;
	// }

	namespace
	{
		std::shared_ptr<State> get_state(
			const std::string &mesh, const int n_refs,
			const int basis_order,
			const int quadrature, const int mass_quadrature,
			const bool spline, const bool serendipity)
		{
			const std::string path = POLYFEM_DATA_DIR;
			json in_args = R"(
		{
			"materials": {
                "type": "Laplacian"
            },

			"geometry": [{
				"mesh": "",
				"enabled": true,
				"type": "mesh",
				"surface_selection": 7,
				"n_refs": 0
			}],

			"space": {
				"discr_order": 0,
				"advanced": {
					"quadrature_order": -1,
					"mass_quadrature_order": -1
				}
			},

			"time": {
				"dt": 0.001,
				"tend": 1.0
			},

			"boundary_conditions": {
				"dirichlet_boundary": [{
					"id": "all",
					"value": 0
				}],
				"rhs": 10
			},

			"output": {
				"log": {
					"level": "warning"
				}
			}

		})"_json;
			in_args["geometry"][0]["mesh"] = path + "/quad_test/" + mesh;
			in_args["geometry"][0]["n_refs"] = n_refs;
			in_args["space"]["discr_order"] = basis_order;
			in_args["space"]["advanced"]["quadrature_order"] = quadrature;
			in_args["space"]["advanced"]["mass_quadrature_order"] = mass_quadrature;

			if (spline)
				in_args["space"]["basis_type"] = "Spline";
			else if (serendipity)
				in_args["space"]["basis_type"] = "Serendipity";

			auto state = std::make_shared<State>();
			state->set_max_threads(1);
			state->init(in_args, true);

			state->load_mesh();

			test::VarFormTestAccess::prepare(*state->variational_formulation);

			return state;
		}

		void test_quadrature(const std::string &mesh, const int n_refs,
							 const int basis_order,
							 const bool spline, const bool serendipity)
		{
			const bool is_q = mesh.find("quad") != std::string::npos || mesh.find("hex") != std::string::npos;
			const int expected_quad = is_q ? 20 : 14;
			static const double margin = 1e-10;
			// spdlog::info("Reference quad={}", expected_quad);

			auto state = get_state(mesh, n_refs, basis_order, -1, -1, spline, serendipity);
			auto expected = get_state(mesh, n_refs, basis_order, expected_quad, expected_quad, spline, serendipity);
			StiffnessMatrix exp_st, st;
			REQUIRE(test::VarFormTestAccess::build_stiffness_mat(*state->variational_formulation, st));
			REQUIRE(test::VarFormTestAccess::build_stiffness_mat(*expected->variational_formulation, exp_st));

			StiffnessMatrix tmp = st - exp_st;
			const auto val = Catch::Approx(0).margin(margin);

			REQUIRE(tmp.rows() > 8);

			for (int k = 0; k < tmp.outerSize(); ++k)
			{
				for (StiffnessMatrix::InnerIterator it(tmp, k); it; ++it)
				{
					if (fabs(it.value()) > margin)
						spdlog::error("error: {} != 0", it.value());
					REQUIRE(it.value() == val);
				}
			}

			const StiffnessMatrix &mass = test::VarFormTestAccess::mass_matrix(*state->variational_formulation);
			const StiffnessMatrix &expected_mass = test::VarFormTestAccess::mass_matrix(*expected->variational_formulation);
			tmp = mass - expected_mass;

			for (int k = 0; k < tmp.outerSize(); ++k)
			{
				for (StiffnessMatrix::InnerIterator it(tmp, k); it; ++it)
				{
					if (fabs(it.value()) > margin)
						spdlog::error("error: {} != 0", it.value());
					REQUIRE(it.value() == val);
				}
			}
		}

		struct AutoQuadratureData
		{
			std::string mesh;
			int n_refs;
			int order;
			bool spline;
			bool serendipity;
		};

		void test_auto_quadrature(const std::vector<AutoQuadratureData> &tests)
		{
			for (const auto &d : tests)
			{
				spdlog::set_level(spdlog::level::info);
				spdlog::info("Running {} Order={}, spline={} serendipity={}", d.mesh, d.order, d.spline, d.serendipity);
				test_quadrature(d.mesh, d.n_refs, d.order, d.spline, d.serendipity);
			}
		}
	} // namespace

} // anonymous namespace

////////////////////////////////////////////////////////////////////////////////

TEST_CASE("auto_quadrature simplex", "[quadrature][auto_quadrature]")
{
	test_auto_quadrature({
		{"tri.obj", 2, 1, false, false},
		{"tri.obj", 1, 2, false, false},
		{"tri.obj", 1, 3, false, false},
		{"tet.msh", 0, 1, false, false},
		{"tet.msh", 0, 2, false, false},
	});
}

TEST_CASE("auto_quadrature tensor product", "[quadrature][auto_quadrature]")
{
	test_auto_quadrature({
		{"quad.obj", 3, 1, false, false},
		{"quad.obj", 2, 2, false, false},
		{"hex.HYBRID", 0, 1, false, false},
		{"hex.HYBRID", 0, 2, false, false},
	});
}

TEST_CASE("auto_quadrature spline and serendipity", "[quadrature][auto_quadrature]")
{
	test_auto_quadrature({
		{"quad.obj", 2, 2, true, false},
		{"hex.HYBRID", 0, 2, true, false},
		{"quad.obj", 2, 2, false, true},
		{"hex.HYBRID", 0, 2, false, true},
	});
}

TEST_CASE("weights", "[quadrature]")
{
	// Segment
	for (int order = 1; order <= 64; ++order)
	{
		LineQuadrature tri;
		Quadrature quadr;
		tri.get_quadrature(order, quadr);
		REQUIRE(quadr.weights.sum() == Catch::Approx(1.0).margin(1e-12));
		REQUIRE(quadr.points.minCoeff() >= 0.0);
		REQUIRE(quadr.points.maxCoeff() <= 1.0);
	}

	// Triangle
	for (int order = 1; order < 16; ++order)
	{
		TriQuadrature tri;
		Quadrature quadr;
		tri.get_quadrature(order, quadr);
		REQUIRE(quadr.weights.sum() == Catch::Approx(0.5).margin(1e-12));
		REQUIRE(quadr.points.minCoeff() >= 0.0);
		REQUIRE(quadr.points.maxCoeff() <= 1.0);
	}

	// Tetrahedron
	for (int order = 1; order < 16; ++order)
	{
		TetQuadrature tri;
		Quadrature quadr;
		tri.get_quadrature(order, quadr);
		REQUIRE(quadr.weights.sum() == Catch::Approx(1.0 / 6.0).margin(1e-12));
		REQUIRE(quadr.points.minCoeff() >= 0.0);
		REQUIRE(quadr.points.maxCoeff() <= 1.0);
	}

	// Triangle Corner
	for (int order = 1; order < 15; ++order)
	{
		TriQuadrature tri(true);
		Quadrature quadr;
		tri.get_quadrature(order, quadr);
		REQUIRE(quadr.weights.sum() == Catch::Approx(0.5).margin(1e-12));
		REQUIRE(quadr.points.minCoeff() >= 0.0);
		REQUIRE(quadr.points.maxCoeff() <= 1.0);
	}

	// Tetrahedron Corner
	for (int order = 1; order < 10; ++order)
	{
		TetQuadrature tri(true);
		Quadrature quadr;
		tri.get_quadrature(order, quadr);
		REQUIRE(quadr.weights.sum() == Catch::Approx(1.0 / 6.0).margin(1e-12));
		REQUIRE(quadr.points.minCoeff() >= 0.0);
		REQUIRE(quadr.points.maxCoeff() <= 1.0);
	}

	// Prism
	for (int order = 1; order < 16; ++order)
	{
		PrismQuadrature pri;
		Quadrature quadr;
		pri.get_quadrature(order, order + 1, quadr);
		REQUIRE(quadr.weights.sum() == Catch::Approx(1.0 / 2.0).margin(1e-12));
		REQUIRE(quadr.points.minCoeff() >= 0.0);
		REQUIRE(quadr.points.maxCoeff() <= 1.0);
	}

	// Pyramid
	for (int order : std::vector<int>{1, 2, 3, 5})
	{
		PyramidQuadrature pyr;
		Quadrature quadr;
		pyr.get_quadrature(order, quadr);
		REQUIRE(quadr.weights.sum() == Catch::Approx(1.0 / 3.0).margin(1e-12));
		REQUIRE(quadr.points.minCoeff() >= 0.0);
		REQUIRE(quadr.points.maxCoeff() <= 1.0);
	}
}

TEST_CASE("Quadrature orders without a rule are rejected", "[quadrature]")
{
	Quadrature quadr;
	CHECK_THROWS(LineQuadrature().get_quadrature(65, quadr));
	CHECK_THROWS(TriQuadrature().get_quadrature(16, quadr));
	CHECK_THROWS(TetQuadrature().get_quadrature(16, quadr));
	CHECK_THROWS(TetQuadrature(true).get_quadrature(10, quadr));
}

TEST_CASE("Polygon quadrature is exact", "[quadrature]")
{
	Eigen::MatrixXd polygon(5, 2);
	polygon << 0, 0, 2, 0, 2, 1, 1, 2, 0, 1;
	Quadrature quadr;
	PolygonQuadrature().get_quadrature(polygon, 3, quadr);

	CHECK(quadr.weights.sum() == Catch::Approx(3));
	// int x^2 y over the rectangle and the triangle above it
	const double expected = 4. / 3 + 23. / 15;
	CHECK((quadr.weights.array() * quadr.points.col(0).array().square() * quadr.points.col(1).array()).sum() == Catch::Approx(expected));
}

TEST_CASE("The sampling of a polygon does not depend on its size and position", "[quadrature]")
{
	Eigen::MatrixXd polygon(5, 2);
	polygon << 0, 0, 2, 0, 2, 1, 1, 2, 0, 1;
	const double relative_area = 0.02;
	utils::RefElementSampler sampler;
	sampler.init(/*is_volume=*/false, /*n_elements=*/1, relative_area);
	const auto sample = [&](const double scale, const Eigen::RowVector2d &translation) {
		Eigen::MatrixXd points;
		Eigen::MatrixXi faces, edges;
		sampler.sample_polygon((scale * polygon).rowwise() + translation, points, faces, edges);
		return faces.rows();
	};
	const int n_faces = sample(1, {0, 0});
	// At least one triangle for each part of the area, like for the other elements.
	CHECK(n_faces >= 5);
	CHECK(n_faces <= 10 / relative_area);
	for (const double scale : {1e-6, 1e-3, 10.})
	{
		CAPTURE(scale);
		CHECK(std::abs(sample(scale, {0, 0}) - n_faces) <= 0.1 * n_faces);
		CHECK(std::abs(sample(scale, {5 * scale, -3 * scale}) - n_faces) <= 0.1 * n_faces);
	}
}

TEST_CASE("Polyhedron quadrature uses the order", "[quadrature]")
{
	Eigen::MatrixXd vertices(8, 3);
	vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1;
	Eigen::MatrixXi faces(12, 3);
	faces << 0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4, 1, 2, 6, 1, 6, 5, 2, 3, 7, 2, 7, 6, 3, 0, 4, 3, 4, 7;
	const Eigen::RowVector3d kernel(0.5, 0.5, 0.5);
	const auto integral = [&](const int order, const int degree) {
		Quadrature quadr;
		PolyhedronQuadrature::get_quadrature(vertices, faces, kernel, order, quadr);
		return (quadr.weights.array() * quadr.points.col(0).array().pow(degree)).sum();
	};
	CHECK(integral(1, 4) == Catch::Approx(1. / 5).epsilon(1e-12));
	CHECK(integral(9, 9) == Catch::Approx(1. / 10).epsilon(1e-12));
}
