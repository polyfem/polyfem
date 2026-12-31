#include <polyfem/solver/forms/BarrierContactForm.hpp>
#include <polyfem/solver/forms/ESPContactForm.hpp>
#include <polyfem/solver/forms/FrictionForm.hpp>
#include <polyfem/solver/forms/GCPContactForm.hpp>
#include <polyfem/solver/forms/NormalAdhesionForm.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <ipc/collision_mesh.hpp>

#include <igl/edges.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <memory>
#include <vector>

using namespace polyfem::solver;

// A solve that starts where another form of the same process ended must still find its collisions:
// the forms used to share the "surface did not change" check that skips building the collision set.
TEST_CASE("contact forms do not share their collision set cache", "[form][contact_form]")
{
	// Two unit squares, 0.005 apart.
	Eigen::MatrixXd V(8, 2);
	V << 0, 0, 1, 0, 1, 1, 0, 1,
		0, 1.005, 1, 1.005, 1, 2.005, 0, 2.005;
	Eigen::MatrixXi E(8, 2);
	E << 0, 1, 1, 2, 2, 3, 3, 0,
		4, 5, 5, 6, 6, 7, 7, 4;
	const ipc::CollisionMesh mesh(V, E, Eigen::MatrixXi(0, 3));
	const Eigen::VectorXd x = Eigen::VectorXd::Zero(V.size());

	const auto check = [&x](auto &first, auto &second) {
		first.solution_changed(x);
		REQUIRE(first.value(x) != 0);
		second.solution_changed(x);
		// Not ==: the collisions are summed in parallel, so the last digits depend on the order.
		CHECK_THAT(second.value(x), Catch::Matchers::WithinRel(first.value(x), 1e-12));
	};

	SECTION("GCP contact")
	{
		const auto make = [&mesh] {
			return GCPContactForm(
				mesh, /*dhat=*/0.01, /*avg_mass=*/1, /*alpha_t=*/0.5, /*alpha_n=*/0.1, /*use_adaptive_dhat=*/false,
				/*min_distance_ratio=*/0.5, /*use_adaptive_barrier_stiffness=*/false, /*is_time_dependent=*/false,
				/*enable_shape_derivatives=*/false, ipc::BroadPhaseMethod::HASH_GRID, /*ccd_tolerance=*/1e-6,
				/*ccd_max_iterations=*/1000000, /*dhat_epsilon_scale=*/1e-7);
		};
		auto first = make(), second = make();
		first.set_barrier_stiffness(1);
		second.set_barrier_stiffness(1);
		check(first, second);
	}

	SECTION("normal adhesion")
	{
		const auto make = [&mesh] {
			return NormalAdhesionForm(
				mesh, /*dhat_p=*/0.002, /*dhat_a=*/0.01, /*Y=*/1000, /*is_time_dependent=*/false,
				/*enable_shape_derivatives=*/false, ipc::BroadPhaseMethod::HASH_GRID, /*ccd_tolerance=*/1e-6,
				/*ccd_max_iterations=*/1000000);
		};
		auto first = make(), second = make();
		check(first, second);
	}
}

// Friction acts on the same contacts as the normal force.
TEST_CASE("friction uses the obstacle setting of the contact form", "[form][contact_form][friction_form]")
{
	const bool skip_obstacles = GENERATE(false, true);
	CAPTURE(skip_obstacles);

	// A unit square 0.005 above an obstacle, and a second obstacle 0.005 next to the first one.
	Eigen::MatrixXd V(12, 2);
	V << 0, 0.005, 1, 0.005, 1, 1.005, 0, 1.005,
		0, -1, 1, -1, 1, 0, 0, 0,
		1.005, -1, 2, -1, 2, 0, 1.005, 0;
	Eigen::MatrixXi E(12, 2);
	E << 0, 1, 1, 2, 2, 3, 3, 0,
		4, 5, 5, 6, 6, 7, 7, 4,
		8, 9, 9, 10, 10, 11, 11, 8;
	std::vector<bool> is_obstacle(12, true);
	std::fill_n(is_obstacle.begin(), 4, false);
	ipc::CollisionMesh mesh(
		std::vector<bool>(12, true), std::vector<bool>(12, false), is_obstacle, V, E, Eigen::MatrixXi(0, 3));
	mesh.init_area_jacobians();

	BarrierContactForm contact(
		mesh, /*dhat=*/0.01, /*avg_mass=*/1, true, true, true, /*use_adaptive_barrier_stiffness=*/false,
		/*is_time_dependent=*/false, /*enable_shape_derivatives=*/false, ipc::BroadPhaseMethod::HASH_GRID,
		/*ccd_tolerance=*/1e-6, /*ccd_max_iterations=*/1000000, /*dhat_epsilon_scale=*/1e-7,
		ipc::NormalCollisions::CollisionSetType::IPC, skip_obstacles);
	contact.set_barrier_stiffness(1);
	FrictionForm friction(mesh, nullptr, /*epsv=*/1e-3, /*mu=*/0.5, ipc::BroadPhaseMethod::HASH_GRID, contact, /*n_lagging_iters=*/1);

	const Eigen::VectorXd x = Eigen::VectorXd::Zero(V.size());
	contact.solution_changed(x);
	friction.init_lagging(x);
	REQUIRE(contact.collision_set().size() > 0);
	CHECK(friction.friction_collision_set().size() == contact.collision_set().size());

	const auto count_obstacle_pairs = [&](const auto &collisions) {
		int count = 0;
		for (size_t i = 0; i < collisions.size(); ++i)
		{
			const auto ids = collisions[i].vertex_ids(mesh.edges(), mesh.faces());
			count += std::all_of(ids.begin(), ids.end(), [](const auto v) { return v < 0 || v >= 4; });
		}
		return count;
	};
	CHECK((count_obstacle_pairs(contact.collision_set()) == 0) == skip_obstacles);
	CHECK((count_obstacle_pairs(friction.friction_collision_set()) == 0) == skip_obstacles);
}

TEST_CASE("ESP contact evaluates positions for which no collisions were computed", "[form][contact_form]")
{
	Eigen::MatrixXd V(8, 2);
	V << 0, 0, 1, 0, 1, 1, 0, 1,
		0, 1.02, 1, 1.02, 1, 2.02, 0, 2.02;
	Eigen::MatrixXi E(8, 2);
	E << 0, 1, 1, 2, 2, 3, 3, 0,
		4, 5, 5, 6, 6, 7, 7, 4;
	const ipc::CollisionMesh mesh(V, E, Eigen::MatrixXi(0, 3));
	const auto make = [&mesh] {
		auto form = std::make_unique<ESPContactForm>(
			mesh, /*dhat=*/0.01, /*avg_mass=*/1,
			polyfem::json({{"quadrature_order", 1}, {"dbar_factor", 1.0}, {"normalize_weights", false}, {"area_weights", true}}),
			/*skip_obstacles=*/false, /*barrier=*/nullptr, /*use_adaptive_dhat=*/false,
			/*use_adaptive_barrier_stiffness=*/false, /*is_time_dependent=*/false, /*enable_shape_derivatives=*/false,
			ipc::BroadPhaseMethod::HASH_GRID, /*ccd_tolerance=*/1e-6, /*ccd_max_iterations=*/1000000, /*dhat_epsilon_scale=*/1e-7);
		form->set_barrier_stiffness(1);
		return form;
	};
	// The squares are 0.02 apart at the beginning and 0.005 at x.
	const Eigen::VectorXd start = Eigen::VectorXd::Zero(V.size());
	Eigen::VectorXd x = start;
	for (int i = 4; i < 8; ++i)
		x(2 * i + 1) = -0.015;

	const auto expected = make();
	expected->solution_changed(x);
	Eigen::VectorXd expected_gradient, gradient;
	polyfem::StiffnessMatrix expected_hessian, hessian;
	expected->first_derivative(x, expected_gradient);
	expected->second_derivative(x, expected_hessian);
	REQUIRE(expected->value(x) > 0);
	REQUIRE(expected_gradient.norm() > 0);
	REQUIRE(expected_hessian.norm() > 0);

	const auto check = [&](const auto &form) {
		CHECK_THAT(form.value(x), Catch::Matchers::WithinRel(expected->value(x), 1e-12));
		form.first_derivative(x, gradient);
		form.second_derivative(x, hessian);
		CHECK((gradient - expected_gradient).norm() <= 1e-12 * expected_gradient.norm());
		CHECK((hessian - expected_hessian).norm() <= 1e-12 * expected_hessian.norm());
	};
	SECTION("new form")
	{
		check(*make());
	}
	SECTION("form with the collisions of another position")
	{
		const auto form = make();
		form->solution_changed(start);
		REQUIRE(form->value(start) == 0);
		check(*form);
	}
}

namespace
{
	/// The triangulated surface of a box with n x n squares per side; the normals point outwards.
	void append_box(const Eigen::Vector3d &corner, const Eigen::Vector3d &size, const int n, std::vector<Eigen::Vector3d> &vertices, std::vector<Eigen::Vector3i> &faces)
	{
		std::map<std::array<int, 3>, int> index;
		const auto vertex = [&](const Eigen::Vector3i &p) {
			const auto [it, is_new] = index.emplace(std::array<int, 3>{{p(0), p(1), p(2)}}, vertices.size());
			if (is_new)
				vertices.push_back(corner + size.cwiseProduct(p.cast<double>()) / n);
			return it->second;
		};
		for (int d = 0; d < 3; ++d)
			for (const int side : {0, 1})
				for (int i = 0; i < n; ++i)
					for (int j = 0; j < n; ++j)
					{
						const auto corner_vertex = [&](const int a, const int b) {
							Eigen::Vector3i p;
							p(d) = side * n;
							p((d + 1) % 3) = i + a;
							p((d + 2) % 3) = j + b;
							return vertex(p);
						};
						const int v00 = corner_vertex(0, 0), v10 = corner_vertex(1, 0), v11 = corner_vertex(1, 1), v01 = corner_vertex(0, 1);
						if (side == 1)
						{
							faces.emplace_back(v00, v10, v11);
							faces.emplace_back(v00, v11, v01);
						}
						else
						{
							faces.emplace_back(v00, v11, v10);
							faces.emplace_back(v00, v01, v11);
						}
					}
	}
} // namespace

TEST_CASE("the Hessian of ESP contact in 3D is symmetric and the derivative of the gradient", "[form][contact_form]")
{
	// Without quadrature points in the faces, contacts between edges and vertices are left.
	const int quadrature_order = GENERATE(0, 1);
	const bool normalize_weights = GENERATE(false, true);
	const bool log_barrier = GENERATE(false, true);
	// The last distance is close to the activation distance 0.01, where the entries of the Hessian are small.
	const double gap = GENERATE(1e-3, 5e-3, 9.99e-3);
	CAPTURE(quadrature_order, normalize_weights, log_barrier, gap);

	// Two boxes with aligned vertices
	std::vector<Eigen::Vector3d> vertices;
	std::vector<Eigen::Vector3i> triangles;
	append_box({0, -0.5, 0}, {1, 0.5, 1}, 2, vertices, triangles);
	append_box({0, gap, 0}, {1, 0.5, 1}, 2, vertices, triangles);
	Eigen::MatrixXd V(vertices.size(), 3);
	for (int i = 0; i < V.rows(); ++i)
		V.row(i) = vertices[i];
	Eigen::MatrixXi F(triangles.size(), 3), E;
	for (int i = 0; i < F.rows(); ++i)
		F.row(i) = triangles[i];
	igl::edges(F, E);
	const ipc::CollisionMesh mesh(V, E, F);

	std::shared_ptr<ipc::Barrier> barrier;
	if (log_barrier)
		barrier = std::make_shared<ipc::NormalizedClampedLogBarrier<>>();
	ESPContactForm form(
		mesh, /*dhat=*/0.01, /*avg_mass=*/1,
		polyfem::json({{"quadrature_order", quadrature_order}, {"dbar_factor", 1.0}, {"normalize_weights", normalize_weights}, {"area_weights", true}}),
		/*skip_obstacles=*/false, barrier, /*use_adaptive_dhat=*/false, /*use_adaptive_barrier_stiffness=*/false,
		/*is_time_dependent=*/false, /*enable_shape_derivatives=*/false, ipc::BroadPhaseMethod::HASH_GRID,
		/*ccd_tolerance=*/1e-6, /*ccd_max_iterations=*/1000000, /*dhat_epsilon_scale=*/1e-7);
	form.set_barrier_stiffness(1);
	form.set_project_to_psd(false);

	// The closest points of the aligned boxes are not unique, so the position is changed a little.
	const Eigen::VectorXd x = Eigen::VectorXd::NullaryExpr(V.size(), [](const Eigen::Index i) { return 5e-6 * std::sin(1.7 * i + 0.3); });
	const Eigen::VectorXd direction = Eigen::VectorXd::NullaryExpr(V.size(), [](const Eigen::Index i) { return std::sin(2.9 * i + 1.1); });
	const double step = 1e-8;
	polyfem::StiffnessMatrix hessian;
	Eigen::VectorXd forward, backward;
	form.solution_changed(x);
	form.second_derivative(x, hessian);
	form.first_derivative(x + step * direction, forward);
	form.first_derivative(x - step * direction, backward);
	const Eigen::VectorXd fd = (forward - backward) / (2 * step);
	REQUIRE(fd.norm() > 0);
	CHECK((hessian * direction - fd).norm() <= 1e-5 * fd.norm());
	CHECK((hessian - polyfem::StiffnessMatrix(hessian.transpose())).norm() <= 1e-9 * hessian.norm());
}
