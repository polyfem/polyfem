#include <polyfem/solver/forms/GCPContactForm.hpp>
#include <polyfem/solver/forms/NormalAdhesionForm.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <ipc/collision_mesh.hpp>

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
