#include <catch2/catch_test_macros.hpp>
#include <polyfem/solver/forms/QuadraticPenaltyForm.hpp>

TEST_CASE("Incremental fitting caps only the fitting penalty", "[solver][fitting]")
{
	using polyfem::solver::QuadraticPenaltyForm;
	polyfem::StiffnessMatrix A(3, 3);
	A.setIdentity();
	const Eigen::Vector3d target = Eigen::Vector3d::UnitX();
	const Eigen::Vector3d x = Eigen::Vector3d::Zero();

	QuadraticPenaltyForm fit(A, target, 2e10, "fitting");
	fit.enable_incremental_fitting(0.01, {});
	for (size_t step = 0; step <= 30; ++step)
	{
		REQUIRE_FALSE(fit.check_fitting(x, step, 40));
		const double expected = step < 10 ? 2e10 : (step < 20 ? 2e11 : 1e12);
		REQUIRE(fit.penalty_weight() == expected);
	}
	REQUIRE(fit.check_fitting(target, 31, 40));

	QuadraticPenaltyForm high(A, target, 2e13, "fitting");
	REQUIRE(high.penalty_weight() == 2e13);
	high.enable_incremental_fitting(0.01, {});
	REQUIRE(high.penalty_weight() == 1e12);

	QuadraticPenaltyForm last(A, target, 1000, "fitting");
	last.enable_incremental_fitting(0.01, {});
	REQUIRE_FALSE(last.check_fitting(x, 10, 10));
	REQUIRE(last.penalty_weight() == 1000);
}
