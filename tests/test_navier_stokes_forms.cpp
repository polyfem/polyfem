#include <polyfem/assembler/NavierStokes.hpp>
#include <polyfem/assembler/Stokes.hpp>
#include <polyfem/basis/LagrangeBasis2d.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/mesh/Mesh.hpp>
#include <polyfem/mesh/mesh2D/Mesh2D.hpp>
#include <polyfem/solver/NLProblem.hpp>
#include <polyfem/solver/forms/NavierStokesForm.hpp>
#include <polyfem/solver/forms/StackedForm.hpp>

#include <polysolve/linear/Solver.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <map>
#include <memory>
#include <vector>

using namespace polyfem;

namespace
{
	class TestResidualForm : public solver::Form
	{
	public:
		explicit TestResidualForm(const Eigen::VectorXd &target)
			: target_(target) {}

		std::string name() const override { return "test-residual"; }
		bool used_projected_operator() const { return used_projected_operator_; }

	protected:
		double value_unweighted(const Eigen::VectorXd &) const override
		{
			FAIL("Residual form value() must not be evaluated");
			return 0;
		}

		void first_derivative_unweighted(
			const Eigen::VectorXd &x, Eigen::VectorXd &residual) const override
		{
			residual = x - target_;
		}

		void second_derivative_unweighted(
			const Eigen::VectorXd &x, StiffnessMatrix &jacobian) const override
		{
			used_projected_operator_ = project_to_psd_;
			jacobian.resize(x.size(), x.size());
			jacobian.setIdentity();
		}

	private:
		Eigen::VectorXd target_;
		mutable bool used_projected_operator_ = false;
	};

	StiffnessMatrix identity_matrix(const int size)
	{
		StiffnessMatrix matrix(size, size);
		matrix.setIdentity();
		return matrix;
	}
} // namespace

TEST_CASE("average pressure residual and Jacobian", "[form][navier_stokes]")
{
	solver::AveragePressureForm form(2);
	Eigen::VectorXd x(3);
	x << 2, 4, 6;

	Eigen::VectorXd residual;
	form.first_derivative(x, residual);
	CHECK(residual.isApprox((Eigen::Vector3d() << 3, 3, 3).finished()));

	StiffnessMatrix jacobian;
	form.second_derivative(x, jacobian);
	CHECK((jacobian * x).isApprox(residual));
}

TEST_CASE("stacked form propagates projected operator", "[form][navier_stokes]")
{
	auto child = std::make_shared<TestResidualForm>(Eigen::Vector2d::Zero());
	solver::StackedForm stacked;
	const auto block = stacked.add_block(2);
	stacked.add(block, child);

	stacked.set_project_to_psd(true);
	StiffnessMatrix jacobian;
	stacked.second_derivative(Eigen::Vector2d::Ones(), jacobian);
	CHECK(child->used_projected_operator());
}

TEST_CASE("residual problem value is squared residual norm", "[form][navier_stokes]")
{
	const Eigen::Vector2d target(1, -2);
	auto form = std::make_shared<TestResidualForm>(target);
	std::vector<std::shared_ptr<solver::Form>> forms = {form};
	std::vector<std::shared_ptr<solver::AugmentedLagrangianForm>> constraints;
	std::shared_ptr<polysolve::linear::Solver> linear_solver = polysolve::linear::Solver::create(
		json({{"solver", "Eigen::SparseLU"}}), logger());

	solver::NLProblem problem(
		2, 0, forms, constraints, linear_solver,
		1, 1, identity_matrix(2), 2, /*is_residual=*/true);
	const Eigen::Vector2d x(4, 2);
	CHECK(problem.value(x) == Catch::Approx((x - target).squaredNorm()));
}

TEST_CASE("one Navier-Stokes form gives the Picard and the Newton operator at any velocity", "[form][navier_stokes]")
{
	const Eigen::MatrixXd vertices = (Eigen::MatrixXd(4, 2) << 0, 0, 1, 0, 1, 1, 0, 1).finished();
	const Eigen::MatrixXi cells = (Eigen::MatrixXi(2, 3) << 0, 1, 2, 0, 2, 3).finished();
	const auto mesh = mesh::Mesh::create(mesh::MeshData(vertices, cells));
	std::vector<basis::ElementBases> bases;
	std::vector<mesh::LocalBoundary> local_boundary;
	std::map<int, basis::InterfaceData> poly_edge_to_data;
	std::shared_ptr<mesh::MeshNodes> mesh_nodes;
	const int n_bases = basis::LagrangeBasis2d::build_bases(
		dynamic_cast<const mesh::Mesh2D &>(*mesh), "NavierStokes", -1, -1, 2, false, false, false, false, false,
		bases, local_boundary, poly_edge_to_data, mesh_nodes);

	const json material = {{"viscosity", 0.1}, {"rho", 1.5}};
	auto stokes = std::make_shared<assembler::StokesVelocity>();
	assembler::NavierStokesVelocity navier_stokes;
	stokes->set_size(2);
	navier_stokes.set_size(2);
	stokes->add_multimaterial(0, material, Units(), io::FileSystemIO("."));
	navier_stokes.add_multimaterial(0, material, Units(), io::FileSystemIO("."));
	assembler::AssemblyValsCache cache;
	cache.init(false, bases, bases);

	const int n = 2 * n_bases;
	solver::NavierStokesForm form(n_bases, bases, bases, stokes, navier_stokes, cache, 0, false);
	const auto residual = [&](const Eigen::VectorXd &x) {
		Eigen::VectorXd result;
		form.first_derivative(x, result);
		return result;
	};

	// The first assembly is that of the fluid at rest, where all entries of the convection are zero.
	CHECK(residual(Eigen::VectorXd::Zero(n)).norm() == 0);
	for (const int seed : {1, 2})
	{
		CAPTURE(seed);
		const Eigen::VectorXd x = Eigen::VectorXd::NullaryExpr(n, [&](const Eigen::Index i) { return std::sin(seed + 3. * i); });

		StiffnessMatrix newton;
		form.set_project_to_psd(false);
		form.second_derivative(x, newton);
		// The residual is quadratic in the velocity, so central differences with a step of one are exact.
		Eigen::MatrixXd expected(n, n);
		for (int i = 0; i < n; ++i)
			expected.col(i) = (residual(x + Eigen::VectorXd::Unit(n, i)) - residual(x - Eigen::VectorXd::Unit(n, i))) / 2;
		CHECK((Eigen::MatrixXd(newton) - expected).norm() < 1e-12 * expected.norm());

		StiffnessMatrix picard;
		form.set_project_to_psd(true);
		form.second_derivative(x, picard);
		CHECK((picard * x - residual(x)).norm() < 1e-12 * residual(x).norm());
		CHECK((Eigen::MatrixXd(picard) - expected).norm() > 1e-3 * expected.norm());
	}
}
