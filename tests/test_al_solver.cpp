#include <polyfem/solver/ALSolver.hpp>
#include <polyfem/solver/NLProblem.hpp>
#include <polyfem/solver/forms/L2ProjectionForm.hpp>
#include <polyfem/solver/forms/lagrangian/MatrixLagrangianForm.hpp>

#include <polysolve/linear/Solver.hpp>
#include <polysolve/nonlinear/Solver.hpp>

#include <catch2/catch_test_macros.hpp>

#include <memory>
#include <vector>

using namespace polyfem;

TEST_CASE("short solve_reduced overload solves in the reduced space", "[al_solver]")
{
	// min ||x - target||^2 subject to x(0) = 2
	StiffnessMatrix identity(3, 3);
	identity.setIdentity();
	const Eigen::Vector3d target(5, 3, -1);
	const std::vector<std::shared_ptr<solver::Form>> forms{
		std::make_shared<solver::L2ProjectionForm>(identity, identity, target)};

	StiffnessMatrix A(1, 3);
	A.insert(0, 0) = 1;
	const Eigen::MatrixXd b = Eigen::MatrixXd::Constant(1, 1, 2);
	const std::vector<std::shared_ptr<solver::AugmentedLagrangianForm>> constraints{
		std::make_shared<solver::MatrixLagrangianForm>(A, b)};

	const json linear_params = {{"solver", "Eigen::SparseLU"}};
	const json nonlinear_params = {{"solver", "Newton"}};
	const std::shared_ptr<polysolve::linear::Solver> linear_solver =
		polysolve::linear::Solver::create(linear_params, logger());
	solver::NLProblem problem(3, 0, forms, constraints, linear_solver, 1, 1, identity, 1);

	solver::ALSolver al_solver(constraints, 1e6, 2, 1e8, 0.99, [](const Eigen::VectorXd &) {});
	std::vector<double> weights;
	al_solver.post_subsolve = [&weights](const double weight) { weights.push_back(weight); };

	const std::shared_ptr<polysolve::nonlinear::Solver> nl_solver =
		polysolve::nonlinear::Solver::create(nonlinear_params, linear_params, 1, logger());
	Eigen::MatrixXd sol = Eigen::MatrixXd::Zero(3, 1);
	al_solver.solve_reduced(problem, sol, nl_solver);

	// The reduced solve reports weight 0, the AL loop a positive one.
	CHECK(weights == std::vector<double>{0});
	CHECK((sol - Eigen::Vector3d(2, 3, -1)).norm() < 1e-8);
}
