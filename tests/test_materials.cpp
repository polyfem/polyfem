// Tests for materials.
#include "SmallScene.hpp"
#include "VarFormTestAccess.hpp"

#include <polyfem/Units.hpp>
#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/assembler/AssemblerUtils.hpp>
#include <polyfem/assembler/AssemblyValsCache.hpp>
#include <polyfem/assembler/Electrostatics.hpp>
#include <polyfem/assembler/GrowthElasticity.hpp>
#include <polyfem/assembler/Laplacian.hpp>
#include <polyfem/assembler/LinearElasticity.hpp>
#include <polyfem/assembler/Mass.hpp>
#include <polyfem/assembler/NavierStokes.hpp>
#include <polyfem/assembler/Stokes.hpp>
#include <polyfem/assembler/SumModel.hpp>
#include <polyfem/assembler/ViscousDamping.hpp>
#include <polyfem/io/MatrixIO.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/optimization/BuildFromJson.hpp>
#include <polyfem/utils/ElasticityUtils.hpp>
#include <polyfem/utils/Jacobian.hpp>
#include <polyfem/utils/MatrixCache.hpp>
#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <Eigen/SVD>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>

using namespace polyfem;
using namespace polyfem::assembler;
using namespace polyfem::test;

namespace
{
	const io::ResourceIO &no_resources()
	{
		static const io::FileSystemIO resources(".");
		return resources;
	}

	Units metric_units()
	{
		return Units();
	}

	std::shared_ptr<Assembler> make_material(const json &params, const int dim, const io::ResourceIO &resources = no_resources())
	{
		auto res = AssemblerUtils::make_assembler(params["type"]);
		res->set_size(dim);
		res->add_multimaterial(0, params, metric_units(), resources);
		return res;
	}

	const NLAssembler &nonlinear(const Assembler &assembler)
	{
		const auto *res = dynamic_cast<const NLAssembler *>(&assembler);
		REQUIRE(res != nullptr);
		return *res;
	}

	/// One simplex with one quadrature point of weight 1, so that the energy, gradient and
	/// Hessian of an assembler are W, dW/dF and d2W/dF2 for any deformation gradient F.
	class PointElement
	{
	public:
		explicit PointElement(const int dim, const Eigen::RowVectorXd &point = Eigen::RowVectorXd(), const int element = 0)
			: dim_(dim)
		{
			Eigen::RowVectorXd p = point;
			if (p.size() == 0)
			{
				p.resize(dim);
				for (int d = 0; d < dim; ++d)
					p(d) = 0.2 + 0.1 * d;
			}

			vals_.element_id = element;
			vals_.is_volume_ = dim == 3;
			vals_.val = p;
			vals_.quadrature.points = p;
			vals_.quadrature.weights = Eigen::VectorXd::Ones(1);
			vals_.det = Eigen::VectorXd::Ones(1);
			vals_.jac_it = {Eigen::MatrixXd::Identity(dim, dim)};
			vals_.basis_values.resize(dim + 1);
			for (int i = 0; i <= dim; ++i)
			{
				AssemblyValues &basis = vals_.basis_values[i];
				RowVectorNd node = RowVectorNd::Zero(dim);
				if (i > 0)
					node(i - 1) = 1;
				basis.global = {basis::Local2Global(i, node, 1.0)};
				basis.val = Eigen::MatrixXd::Constant(1, 1, i == 0 ? 1 - p.sum() : p(i - 1));
				basis.grad = i == 0 ? Eigen::MatrixXd(Eigen::MatrixXd::Constant(1, dim, -1)) : Eigen::MatrixXd(node);
				basis.grad_t_m = basis.grad;
			}
			da_ = QuadratureVector::Constant(1, 1);
		}

		double energy(const Assembler &a, const Eigen::MatrixXd &F, const double t = 0) const
		{
			return energy(a, F, F, t, 1);
		}
		double energy(const Assembler &a, const Eigen::MatrixXd &F, const Eigen::MatrixXd &F_prev, const double t, const double dt) const
		{
			const Eigen::MatrixXd x = dofs(F), x_prev = dofs(F_prev);
			return nonlinear(a).compute_energy(NonLinearAssemblerData(vals_, t, dt, x, x_prev, da_));
		}

		/// dW/dF, entry (i, j) is the derivative by F(i, j).
		Eigen::MatrixXd stress(const Assembler &a, const Eigen::MatrixXd &F, const double t = 0) const
		{
			return stress(a, F, F, t, 1);
		}
		Eigen::MatrixXd stress(const Assembler &a, const Eigen::MatrixXd &F, const Eigen::MatrixXd &F_prev, const double t, const double dt) const
		{
			const Eigen::MatrixXd x = dofs(F), x_prev = dofs(F_prev);
			const Eigen::VectorXd g = nonlinear(a).assemble_gradient(NonLinearAssemblerData(vals_, t, dt, x, x_prev, da_));
			return g.tail(dim_ * dim_).reshaped(dim_, dim_);
		}

		/// d2W/dF2 with F stored by columns.
		Eigen::MatrixXd stiffness(const Assembler &a, const Eigen::MatrixXd &F, const double t = 0) const
		{
			return stiffness(a, F, F, t, 1);
		}
		Eigen::MatrixXd stiffness(const Assembler &a, const Eigen::MatrixXd &F, const Eigen::MatrixXd &F_prev, const double t, const double dt) const
		{
			const Eigen::MatrixXd x = dofs(F), x_prev = dofs(F_prev);
			LocalHessian hessian;
			nonlinear(a).assemble_hessian(NonLinearAssemblerData(vals_, t, dt, x, x_prev, da_), hessian);
			const Eigen::MatrixXd H = hessian.visit([](const auto &h) -> Eigen::MatrixXd { return h; });
			return H.bottomRightCorner(dim_ * dim_, dim_ * dim_);
		}

	private:
		Eigen::MatrixXd dofs(const Eigen::MatrixXd &F) const
		{
			Eigen::MatrixXd x = Eigen::MatrixXd::Zero((dim_ + 1) * dim_, 1);
			x.bottomRows(dim_ * dim_) = (F - Eigen::MatrixXd::Identity(dim_, dim_)).reshaped();
			return x;
		}

		int dim_;
		ElementAssemblyValues vals_;
		QuadratureVector da_;
	};

	Eigen::MatrixXd numeric_stress(const PointElement &element, const Assembler &a, const Eigen::MatrixXd &F, const double t = 0)
	{
		const double h = 1e-5;
		Eigen::MatrixXd res(F.rows(), F.cols());
		for (int k = 0; k < F.size(); ++k)
		{
			Eigen::MatrixXd plus = F, minus = F;
			plus(k) += h;
			minus(k) -= h;
			res(k) = (element.energy(a, plus, t) - element.energy(a, minus, t)) / (2 * h);
		}
		return res;
	}

	Eigen::MatrixXd numeric_stiffness(const PointElement &element, const Assembler &a, const Eigen::MatrixXd &F, const double t = 0)
	{
		const double h = 1e-5;
		Eigen::MatrixXd res(F.size(), F.size());
		for (int k = 0; k < F.size(); ++k)
		{
			Eigen::MatrixXd plus = F, minus = F;
			plus(k) += h;
			minus(k) -= h;
			res.col(k) = (element.stress(a, plus, t) - element.stress(a, minus, t)).reshaped() / (2 * h);
		}
		return res;
	}

	void check_close(const Eigen::MatrixXd &a, const Eigen::MatrixXd &b, const double tolerance)
	{
		REQUIRE(a.rows() == b.rows());
		REQUIRE(a.cols() == b.cols());
		CAPTURE(a, b);
		CHECK((a - b).norm() <= tolerance);
	}

	Eigen::MatrixXd rotation(const int dim, const double angle)
	{
		if (dim == 2)
			return Eigen::Rotation2Dd(angle).toRotationMatrix();
		return Eigen::AngleAxisd(angle, Eigen::Vector3d(1, 2, 2).normalized()).toRotationMatrix();
	}

	json to_json(const Eigen::MatrixXd &m)
	{
		json res = json::array();
		for (int i = 0; i < m.rows(); ++i)
		{
			res.push_back(json::array());
			for (int j = 0; j < m.cols(); ++j)
				res.back().push_back(m(i, j));
		}
		return res;
	}

	Eigen::MatrixXd general_deformation(const int dim)
	{
		if (dim == 2)
			return (Eigen::Matrix2d() << 1.15, 0.2, -0.1, 0.95).finished();
		return (Eigen::Matrix3d() << 1.15, 0.2, 0.05, -0.1, 0.95, 0.15, 0.08, -0.12, 1.05).finished();
	}

	/// Plane strain: F33 = 1.
	Eigen::MatrixXd embed(const Eigen::MatrixXd &F)
	{
		Eigen::MatrixXd res = Eigen::MatrixXd::Identity(3, 3);
		res.topLeftCorner(2, 2) = F;
		return res;
	}

	json fiber(const int dim)
	{
		return dim == 2 ? json{0.6, 0.8} : json{2. / 3, 1. / 3, 2. / 3};
	}

	json orthotropic_constants(const int dim)
	{
		return dim == 2 ? json{20., 10., 0.28, 6.} : json{20., 10., 12., 0.28, 0.2, 0.3, 6., 5., 4.};
	}

	/// Every elastic material that an energy is given for, with moduli of order 1 to 20.
	std::vector<json> all_materials(const int dim)
	{
		return {
			{{"type", "LinearElasticity"}, {"E", 10}, {"nu", 0.3}},
			{{"type", "HookeLinearElasticity"}, {"E", 10}, {"nu", 0.3}},
			{{"type", "HookeLinearElasticity"}, {"elasticity_tensor", orthotropic_constants(dim)}, {"fiber_direction", to_json(rotation(dim, 0.4))}},
			{{"type", "SaintVenant"}, {"E", 10}, {"nu", 0.3}},
			{{"type", "SaintVenant"}, {"elasticity_tensor", orthotropic_constants(dim)}, {"fiber_direction", to_json(rotation(dim, 0.4))}},
			{{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}},
			{{"type", "IsochoricNeoHookean"}, {"E", 10}, {"nu", 0.3}},
			{{"type", "FixedCorotational"}, {"E", 10}, {"nu", 0.3}},
			{{"type", "MooneyRivlin"}, {"c1", 2}, {"c2", 1.5}, {"k", 5}},
			{{"type", "MooneyRivlin3Param"}, {"c1", 2}, {"c2", 1.5}, {"c3", 0.5}, {"d1", 5}},
			{{"type", "MooneyRivlin3ParamSymbolic"}, {"c1", 2}, {"c2", 1.5}, {"c3", 0.5}, {"d1", 5}},
			{{"type", "UnconstrainedOgden"}, {"alphas", {1.5, -2.}}, {"mus", {2., 1.}}, {"Ds", {0.2, 0.5}}},
			{{"type", "IncompressibleOgden"}, {"c", {2., 1.}}, {"m", {2.5, -1.}}, {"k", 5}},
			{{"type", "HGOFiber"}, {"k1", 2}, {"k2", 1.5}, {"fiber_direction", fiber(dim)}},
			{{"type", "HGODispersion"}, {"k1", 2}, {"k2", 1.5}, {"kappa", 0.1}, {"k_chi", 20}, {"fiber_direction", fiber(dim)}},
			{{"type", "ActiveFiber"}, {"Tmax", 2}, {"activation", 0.5}, {"fiber_direction", fiber(dim)}},
			{{"type", "VolumePenalty"}, {"k", 5}},
			{{"type", "AMIPS"}, {"use_rest_pose", true}, {"weight", 1}, {"power", 1}},
			{{"type", "InversionBarrier"}, {"E", 10}, {"nu", 0.3}, {"JBarrierThreshold", 2}},
			{{"type", "MaterialSum"}, {"models", {{{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}}, {{"type", "SaintVenant"}, {"E", 5}, {"nu", 0.2}}}}},
		};
	}

	bool is_one_of(const json &params, const std::vector<std::string> &types)
	{
		return std::find(types.begin(), types.end(), params["type"].get<std::string>()) != types.end();
	}

	/// Two simplices with a volume, displaced by a fixed smooth field.
	class SmallState
	{
	public:
		SmallState(const int dim, const json &materials, const int order = 1)
			: dim(dim)
		{
			Eigen::MatrixXd vertices = Eigen::MatrixXd::Zero(dim + 2, dim);
			vertices.middleRows(1, dim).setIdentity();
			vertices.bottomRows(1).setOnes();
			vertices.array() *= 1.5;
			vertices.col(0).array() += 1;
			Eigen::MatrixXi elements(2, dim + 1);
			for (int j = 0; j <= dim; ++j)
			{
				elements(0, j) = j;
				elements(1, j) = j + 1;
			}
			if (dim == 2)
				std::swap(elements(1, 1), elements(1, 2));

			json args;
			args["geometry"][0]["mesh"] = "";
			args["materials"] = materials;
			args["space"]["discr_order"] = order;
			args["contact"]["enabled"] = false;
			args["output"]["log"] = {{"quiet", true}, {"level", "error"}};
			state.init(args, true);
			state.set_mesh(vertices, elements);
			VarFormTestAccess::prepare(*state.variational_formulation);
			debug = VarFormTestAccess::debug_data(*state.variational_formulation);
			cache.init(dim == 3, *debug.bases, *debug.geometry_bases);

			solution.resize(debug.n_bases * dim, 1);
			for (int i = 0; i < solution.rows(); ++i)
				solution(i) = 0.05 * std::sin(i * 0.37 + 0.2);
		}

		Eigen::MatrixXd local_points() const
		{
			Eigen::MatrixXd res(2, dim);
			for (int d = 0; d < dim; ++d)
				res.col(d) << 0.1 + 0.05 * d, 0.3 - 0.05 * d;
			return res;
		}

		Eigen::MatrixXd points(const int e) const
		{
			Eigen::MatrixXd res;
			(*debug.geometry_bases)[e].eval_geom_mapping(local_points(), res);
			return res;
		}

		std::map<std::string, Eigen::MatrixXd> output(const int e, const double t = 0) const
		{
			const Eigen::MatrixXd pts = local_points();
			const OutputData data(t, e, (*debug.bases)[e], (*debug.geometry_bases)[e], pts, solution);
			std::vector<Assembler::NamedMatrix> scalar, tensor;
			debug.assembler->compute_scalar_value(data, scalar);
			debug.assembler->compute_tensor_value(data, tensor);
			std::map<std::string, Eigen::MatrixXd> res;
			for (const auto &fields : {scalar, tensor})
				for (const auto &[name, values] : fields)
					res[name] = values;
			return res;
		}

		double energy(const double t = 0) const
		{
			return debug.assembler->assemble_energy(dim == 3, *debug.bases, *debug.geometry_bases, cache, t, 0, solution, solution);
		}
		Eigen::VectorXd gradient(const double t = 0) const
		{
			Eigen::MatrixXd res;
			debug.assembler->assemble_gradient(dim == 3, debug.n_bases, *debug.bases, *debug.geometry_bases, cache, t, 0, solution, solution, res);
			return res;
		}
		Eigen::MatrixXd hessian(const double t = 0) const
		{
			utils::SparseMatrixCache mat_cache;
			StiffnessMatrix res;
			debug.assembler->assemble_hessian(dim == 3, debug.n_bases, false, *debug.bases, *debug.geometry_bases, cache, t, 0, solution, solution, mat_cache, res);
			return res;
		}
		Eigen::MatrixXd stiffness() const
		{
			StiffnessMatrix res;
			debug.assembler->assemble(dim == 3, debug.n_bases, *debug.bases, *debug.geometry_bases, cache, 0, res);
			return res;
		}

		int dim;
		State state;
		VarFormDebugData debug;
		AssemblyValsCache cache;
		Eigen::MatrixXd solution;
	};

	/// Two separate bodies under gravity, both fixed at the bottom. The body ids and
	/// the order of the geometries can be exchanged.
	Eigen::MatrixXd solve_two_bodies(const int dim, const std::string &type, const json &first, const json &second, const bool renumbered)
	{
		const TempDirectory dir;
		const std::string mesh = dir.write("mesh.msh", grid_mesh(dim == 2 ? Cell::Triangle : Cell::Tet, 2));

		const auto geometry = [&](const int body, const double x) {
			json res = {{"mesh", mesh}, {"volume_selection", body}, {"surface_selection", {{"threshold", 1e-6}}}};
			res["transformation"] = {{"translation", dim == 2 ? json{x, 0} : json{x, 0, 0}}};
			return res;
		};
		const auto material = [&](const int body, const json &params) {
			json res = params;
			res["type"] = type;
			res["id"] = body;
			return res;
		};
		const int id1 = renumbered ? 7 : 1, id2 = renumbered ? 3 : 2;
		json args = small_scene(mesh, json::array({material(id1, first), material(id2, second)}));
		args["geometry"] = json::array({geometry(id1, 0), geometry(id2, 3)});
		if (renumbered)
		{
			std::swap(args["geometry"][0], args["geometry"][1]);
			std::swap(args["materials"][0], args["materials"][1]);
		}
		const json zero = dim == 2 ? json{0, 0} : json{0, 0, 0};
		const json gravity = dim == 2 ? json{0, -9.81} : json{0, -9.81, 0};
		args["boundary_conditions"] = {{"rhs", gravity}, {"dirichlet_boundary", {{{"id", 2}, {"value", zero}}}}};
		const SceneResult result = run_scene(args);
		const Eigen::MatrixXd u = result.nodal(dim);

		// The first body in the first rows
		const int n = u.rows() / 2;
		Eigen::MatrixXd res(u.rows(), dim);
		res << u.middleRows(renumbered ? n : 0, n), u.middleRows(renumbered ? 0 : n, n);
		return res;
	}
} // namespace

TEST_CASE("the stress and the stiffness of a material are the derivatives of its energy", "[materials]")
{
	const int dim = GENERATE(2, 3);
	for (const json &params : all_materials(dim))
	{
		const auto material = make_material(params, dim);
		const PointElement element(dim);

		std::vector<Eigen::MatrixXd> deformations = {general_deformation(dim), rotation(dim, 0.5) * general_deformation(dim)};
		// The energy of this fiber has a kink in the second derivative at rest.
		if (!is_one_of(params, {"HGOFiber"}))
		{
			deformations.push_back(Eigen::MatrixXd::Identity(dim, dim));
			deformations.push_back(rotation(dim, 0.5));
			deformations.push_back(1.1 * Eigen::MatrixXd::Identity(dim, dim));
		}

		for (const Eigen::MatrixXd &F : deformations)
		{
			CAPTURE(params.dump(), dim, F);
			const Eigen::MatrixXd H = numeric_stiffness(element, *material, F);
			check_close(element.stress(*material, F), numeric_stress(element, *material, F), 1e-6);
			check_close(element.stiffness(*material, F), H, 1e-5 * std::max(1., H.norm()));
		}
	}
}

TEST_CASE("elastic materials are free of stress at rest and do not see rotations", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const PointElement element(dim);
	const Eigen::MatrixXd F = general_deformation(dim), id = Eigen::MatrixXd::Identity(dim, dim);
	const Eigen::MatrixXd R = rotation(dim, 0.7);
	for (const json &params : all_materials(dim))
	{
		CAPTURE(params.dump(), dim);
		const auto material = make_material(params, dim);

		// The active fiber is stressed by its activation, the barrier with threshold 2 acts at rest.
		if (!is_one_of(params, {"ActiveFiber", "InversionBarrier"}))
		{
			if (!is_one_of(params, {"AMIPS"})) // constant dim at rest
				CHECK(std::abs(element.energy(*material, id)) < 1e-10);
			check_close(element.stress(*material, id), Eigen::MatrixXd::Zero(dim, dim), 1e-9);
		}

		if (!is_one_of(params, {"LinearElasticity", "HookeLinearElasticity"}))
			CHECK(element.energy(*material, R * F) == Catch::Approx(element.energy(*material, F)).epsilon(1e-10));
	}
}

TEST_CASE("general stiffness follows the constants of the material axes", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const double angle = GENERATE(0., M_PI / 2, 0.4, 2.);
	CAPTURE(dim, angle);

	const std::vector<double> c = orthotropic_constants(dim);
	Eigen::MatrixXd R = rotation(dim, angle);
	if (dim == 3)
		R = Eigen::AngleAxisd(angle, angle == 0.4 ? Eigen::Vector3d(1, 2, 2).normalized() : Eigen::Vector3d(0, 0, 1)).toRotationMatrix();

	// Any stress in the material axes, and its strain from the definition of the constants.
	Eigen::MatrixXd s(dim, dim), e(dim, dim);
	if (dim == 2)
	{
		s << 0.03, 0.02, 0.02, -0.01;
		const double Ex = c[0], Ey = c[1], nuXY = c[2], muXY = c[3];
		e(0, 0) = (s(0, 0) - nuXY * s(1, 1)) / Ex;
		e(1, 1) = s(1, 1) / Ey - nuXY * s(0, 0) / Ex;
		e(0, 1) = e(1, 0) = s(0, 1) / (2 * muXY);
	}
	else
	{
		s << 0.03, 0.02, -0.015, 0.02, -0.01, 0.025, -0.015, 0.025, 0.04;
		const double Ex = c[0], Ey = c[1], Ez = c[2], nuXY = c[3], nuXZ = c[4], nuYZ = c[5], muYZ = c[6], muZX = c[7], muXY = c[8];
		e(0, 0) = (s(0, 0) - nuXY * s(1, 1) - nuXZ * s(2, 2)) / Ex;
		e(1, 1) = s(1, 1) / Ey - nuXY * s(0, 0) / Ex - nuYZ * s(2, 2) / Ey;
		e(2, 2) = s(2, 2) / Ez - nuXZ * s(0, 0) / Ex - nuYZ * s(1, 1) / Ey;
		e(0, 1) = e(1, 0) = s(0, 1) / (2 * muXY);
		e(0, 2) = e(2, 0) = s(0, 2) / (2 * muZX);
		e(1, 2) = e(2, 1) = s(1, 2) / (2 * muYZ);
	}
	const Eigen::MatrixXd stress = R * s * R.transpose(), strain = R * e * R.transpose();
	const Eigen::MatrixXd id = Eigen::MatrixXd::Identity(dim, dim);

	json params = {{"type", "HookeLinearElasticity"}, {"elasticity_tensor", c}, {"fiber_direction", to_json(R)}};
	const PointElement element(dim);
	const auto hooke = make_material(params, dim);
	check_close(element.stress(*hooke, id + strain), stress, 1e-12);
	CHECK(element.energy(*hooke, id + strain) == Catch::Approx(0.5 * stress.cwiseProduct(strain).sum()));

	// Green strain (F^T F - I) / 2 with a rotated deformation, P = F S.
	params["type"] = "SaintVenant";
	const auto saint_venant = make_material(params, dim);
	const Eigen::MatrixXd U = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(id + 2 * strain).operatorSqrt();
	const Eigen::MatrixXd F = rotation(dim, 1.1) * U;
	check_close(element.stress(*saint_venant, F), F * stress, 1e-12);
	CHECK(element.energy(*saint_venant, F) == Catch::Approx(0.5 * stress.cwiseProduct(strain).sum()));
}

TEST_CASE("isotropic constants give an isotropic stiffness in every form", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const double E = 10, nu = 0.3, mu = E / (2 * (1 + nu));
	std::vector<json> tensors;
	if (dim == 2)
		tensors.push_back(json::array({E, E, nu, mu}));
	else
	{
		tensors.push_back(json::array({E, E, E, nu, nu, nu, mu, mu, mu}));
		tensors.push_back(json::array({E, E, nu, nu, mu}));
	}

	const PointElement element(dim);
	const Eigen::MatrixXd F = general_deformation(dim);
	for (const std::string type : {"HookeLinearElasticity", "SaintVenant"})
	{
		const auto isotropic = make_material({{"type", type}, {"E", E}, {"nu", nu}}, dim);
		for (const json &tensor : tensors)
			for (const double angle : {0., 0.4, M_PI / 4})
			{
				CAPTURE(dim, type, tensor.dump(), angle);
				const auto material = make_material({{"type", type}, {"elasticity_tensor", tensor}, {"fiber_direction", to_json(rotation(dim, angle))}}, dim);
				check_close(element.stress(*material, F), element.stress(*isotropic, F), 1e-12);
				check_close(element.stiffness(*material, F), element.stiffness(*isotropic, F), 1e-11);
			}
	}
	const auto linear = make_material({{"type", "LinearElasticity"}, {"E", E}, {"nu", nu}}, dim);
	const auto hooke = make_material({{"type", "HookeLinearElasticity"}, {"E", E}, {"nu", nu}}, dim);
	check_close(element.stress(*hooke, F), element.stress(*linear, F), 1e-12);
}

TEST_CASE("a rotation gives the same stiffness for every form of the constants", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const double angle = GENERATE(M_PI / 2, 0.4);
	const double E = 10, nu = 0.3;
	// The upper triangle of the tensor that the short form gives
	const auto triangle = [&](const std::vector<double> &constants) {
		ElasticityTensor tensor;
		tensor.resize(dim);
		tensor.set_from_entries(constants);
		json res = json::array();
		for (int i = 0; i < (dim == 2 ? 3 : 6); ++i)
			for (int j = i; j < (dim == 2 ? 3 : 6); ++j)
				res.push_back(tensor(i, j));
		return res;
	};

	const PointElement element(dim);
	const Eigen::MatrixXd F = general_deformation(dim);
	for (const std::string type : {"HookeLinearElasticity", "SaintVenant"})
	{
		CAPTURE(dim, angle, type);
		const auto check_equal = [&](json params, json expected) {
			CAPTURE(params.dump(), expected.dump());
			params["type"] = expected["type"] = type;
			params["fiber_direction"] = to_json(rotation(dim, angle));
			const auto material = make_material(params, dim), reference = make_material(expected, dim);
			check_close(element.stress(*material, F), element.stress(*reference, F), 1e-12);
			check_close(element.stiffness(*material, F), element.stiffness(*reference, F), 1e-11);
		};

		// An isotropic material does not depend on the rotation.
		const json isotropic = {{"E", E}, {"nu", nu}};
		const double mu = convert_to_mu(E, nu);
		check_equal(isotropic, isotropic);
		check_equal({{"lambda", convert_to_lambda(dim == 3, E, nu)}, {"mu", mu}}, isotropic);
		check_equal({{"elasticity_tensor", triangle(dim == 2 ? std::vector<double>{E, E, nu, mu} : std::vector<double>{E, E, nu, nu, mu})}}, isotropic);

		const std::vector<double> constants = orthotropic_constants(dim);
		check_equal({{"elasticity_tensor", triangle(constants)}}, {{"elasticity_tensor", constants}, {"fiber_direction", to_json(rotation(dim, angle))}});
	}
}

TEST_CASE("Hooke elasticity uses the same rotated stiffness in linear and nonlinear solves", "[materials]")
{
	const double angle = GENERATE(M_PI / 2, 0.4);
	Eigen::Matrix3d R = Eigen::AngleAxisd(angle, Eigen::Vector3d(0, 0, 1)).toRotationMatrix();
	if (angle == 0.4)
		R = rotation(3, angle);
	const SmallState scene(3, {{"type", "HookeLinearElasticity"}, {"elasticity_tensor", {2e7, 1e7, 1e7, 0.28, 0.28, 0.5, 6e6, 6e6, 6e6}}, {"fiber_direction", to_json(R)}}, 2);

	const Eigen::MatrixXd K = scene.stiffness();
	const Eigen::VectorXd Ku = K * scene.solution;
	CHECK(scene.energy() == Catch::Approx(0.5 * Ku.dot(scene.solution.col(0))));
	check_close(scene.gradient(), Ku, 1e-10 * Ku.norm());
	check_close(scene.hessian(), K, 1e-10 * K.norm());
}

TEST_CASE("a general stiffness rejects directions and wrong numbers of constants", "[materials]")
{
	for (const std::string type : {"HookeLinearElasticity", "SaintVenant"})
	{
		CAPTURE(type);
		json params = {{"type", type}, {"E", 10}, {"nu", 0.3}, {"fiber_direction", {1, 0, 0}}};
		CHECK_THROWS(make_material(params, 3));
		params["fiber_direction"] = {1, 0};
		CHECK_THROWS(make_material(params, 2));
		params["fiber_direction"] = to_json(Eigen::Matrix3d::Identity());
		CHECK_THROWS(make_material(params, 2));

		CHECK_THROWS(make_material({{"type", type}, {"elasticity_tensor", {1, 2, 3}}}, 2));
		CHECK_THROWS(make_material({{"type", type}, {"elasticity_tensor", {1, 2, 3, 4, 5, 6}}}, 3));
	}
}

TEST_CASE("every body with Hooke or Saint Venant elasticity has its own stiffness", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const bool renumbered = GENERATE(false, true);
	const auto isotropic = [](const double E) -> json { return {{"E", E}, {"nu", 0.3}}; };
	const double E = 20000;

	const Eigen::MatrixXd reference = solve_two_bodies(dim, "HookeLinearElasticity", isotropic(E), isotropic(E), renumbered);
	const int n = reference.rows() / 2;
	REQUIRE(reference.topRows(n).norm() > 1e-4);
	for (const auto &[k1, k2] : std::vector<std::pair<double, double>>{{10, 1}, {1, 10}, {10, 10}})
	{
		CAPTURE(dim, renumbered, k1, k2);
		const Eigen::MatrixXd u = solve_two_bodies(dim, "HookeLinearElasticity", isotropic(k1 * E), isotropic(k2 * E), renumbered);
		check_close(k1 * u.topRows(n), reference.topRows(n), 1e-10 * reference.norm());
		check_close(k2 * u.bottomRows(n), reference.bottomRows(n), 1e-10 * reference.norm());
	}

	// Small loads, where Saint Venant elasticity is linear.
	const Eigen::MatrixXd u = solve_two_bodies(dim, "SaintVenant", isotropic(1e4 * E), isotropic(2e4 * E), renumbered);
	check_close(1e4 * u.topRows(n), reference.topRows(n), 1e-3 * reference.norm());
	check_close(2e4 * u.bottomRows(n), reference.bottomRows(n), 1e-3 * reference.norm());
}

TEST_CASE("the constants of a general stiffness can be expressions and have units and come from files", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const TempDirectory dir;
	const std::string file = (dir.path() / "E.txt").string();
	std::ofstream(file) << "20\n40\n";

	const PointElement element(dim, Eigen::RowVectorXd(), 1);
	const Eigen::MatrixXd F = general_deformation(dim);
	const auto stress = [&](const std::string &type, const json &params, const double t) {
		auto material = AssemblerUtils::make_assembler(type);
		material->set_size(dim);
		for (const int index : {0, 1})
			material->add_multimaterial(index, params, metric_units(), no_resources());
		return element.stress(*material, F, t);
	};

	for (const std::string type : {"HookeLinearElasticity", "SaintVenant"})
	{
		CAPTURE(dim, type);
		const Eigen::MatrixXd unit_stress = stress(type, {{"E", 1}, {"nu", 0.3}}, 0);
		check_close(stress(type, {{"E", "10*x+t"}, {"nu", 0.3}}, 3), 5 * unit_stress, 1e-10); // x = 0.2
		check_close(stress(type, {{"E", {{"value", 0.007}, {"unit", "kPa"}}}, {"nu", 0.3}}, 0), 7 * unit_stress, 1e-10);
		check_close(stress(type, {{"E", file}, {"nu", 0.3}}, 0), 40 * unit_stress, 1e-10);

		json constants = orthotropic_constants(dim);
		const Eigen::MatrixXd orthotropic = stress(type, {{"elasticity_tensor", constants}}, 0);
		constants[0] = {{"value", 0.02}, {"unit", "kPa"}};
		check_close(stress(type, {{"elasticity_tensor", constants}}, 0), orthotropic, 1e-10);
		constants[0] = "90*x+t";
		check_close(stress(type, {{"elasticity_tensor", constants}}, 2), orthotropic, 1e-10);
	}
}

TEST_CASE("bodies can use different pairs of Lame and Young parameters", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const json young = {{"E", 20000}, {"nu", 0.3}};
	const double E = 50000, nu = 0.2;
	const json lame = {{"lambda", convert_to_lambda(dim == 3, E, nu)}, {"mu", convert_to_mu(E, nu)}};
	for (const std::string type : {"LinearElasticity", "NeoHookean"})
	{
		CAPTURE(dim, type);
		const Eigen::MatrixXd expected = solve_two_bodies(dim, type, young, {{"E", E}, {"nu", nu}}, false);
		const double tolerance = 1e-8 * expected.norm();
		check_close(solve_two_bodies(dim, type, young, lame, false), expected, tolerance);
		check_close(solve_two_bodies(dim, type, young, lame, true), expected, tolerance);
	}
}

TEST_CASE("exported stresses are consistent with the energy", "[materials]")
{
	const int dim = GENERATE(2, 3);
	for (json params : all_materials(dim))
	{
		if (is_one_of(params, {"LinearElasticity", "HookeLinearElasticity"})) // small strains: one stress
			continue;
		CAPTURE(params.dump(), dim);
		const SmallState scene(dim, params);
		const auto material = make_material(params, dim);
		for (const int e : {0, 1})
		{
			const auto output = scene.output(e);
			const Eigen::MatrixXd points = scene.points(e);
			for (int p = 0; p < points.rows(); ++p)
			{
				const Eigen::MatrixXd F = output.at("F").row(p).reshaped(dim, dim);
				const PointElement element(dim, points.row(p));
				const Eigen::MatrixXd P = element.stress(*material, F);
				const double scale = std::max(1., P.norm());
				const Eigen::MatrixXd cauchy = output.at("cauchy_stress").row(p).reshaped(dim, dim);
				check_close(output.at("pk1_stress").row(p).reshaped(dim, dim), P, 1e-10 * scale);
				check_close(output.at("pk2_stress").row(p).reshaped(dim, dim), F.inverse() * P, 1e-10 * scale);
				check_close(cauchy, P * F.transpose() / F.determinant(), 1e-10 * scale);
				check_close(cauchy, cauchy.transpose(), 1e-10 * scale);
				CHECK(output.at("energy")(p) == Catch::Approx(element.energy(*material, F)).margin(1e-12));
				CHECK(output.at("von_mises")(p) == Catch::Approx(von_mises_stress_for_stress_tensor(cauchy)));
			}
		}
	}
}

TEST_CASE("exported stresses use the parameters at the point and time of the sample", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const double t = 0.5;
	std::vector<std::pair<json, std::string>> materials = {
		{{{"type", "MooneyRivlin"}, {"c1", 2}, {"c2", 0}, {"k", 0}}, "c1"},
		{{{"type", "MooneyRivlin3Param"}, {"c1", 2}, {"c2", 0}, {"c3", 0}, {"d1", 0}}, "c1"},
		{{{"type", "MooneyRivlin3ParamSymbolic"}, {"c1", 2}, {"c2", 0}, {"c3", 0}, {"d1", 0}}, "c1"},
		{{{"type", "IsochoricNeoHookean"}, {"E", 2}, {"nu", 0.3}}, "E"},
		{{{"type", "VolumePenalty"}, {"k", 2}}, "k"},
		{{{"type", "HookeLinearElasticity"}, {"E", 2}, {"nu", 0.3}}, "E"},
		{{{"type", "SaintVenant"}, {"E", 2}, {"nu", 0.3}}, "E"},
	};
	for (auto &[params, name] : materials)
	{
		CAPTURE(params.dump(), dim);
		const SmallState constant(dim, params);
		params[name] = "2*(1+x+10*t)";
		const SmallState variable(dim, params);
		for (const int e : {0, 1})
		{
			const auto expected = constant.output(e, t), output = variable.output(e, t);
			const Eigen::MatrixXd points = constant.points(e);
			for (int p = 0; p < points.rows(); ++p)
			{
				const double factor = 1 + points(p, 0) + 10 * t;
				for (const std::string field : {"cauchy_stress", "pk1_stress", "energy", "von_mises"})
				{
					CAPTURE(field, p, e);
					check_close(output.at(field).row(p), factor * expected.at(field).row(p), 1e-10 * factor * (1e-3 + expected.at(field).norm()));
				}
			}
		}
	}
}

TEST_CASE("material parameters can depend on time", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const PointElement element(dim);
	const Eigen::MatrixXd F = general_deformation(dim);
	const std::vector<std::vector<std::string>> scaled = {
		{"MooneyRivlin", "c1", "c2", "k"},
		{"MooneyRivlin3Param", "c1", "c2", "c3", "d1"},
		{"MooneyRivlin3ParamSymbolic", "c1", "c2", "c3", "d1"},
		{"HookeLinearElasticity", "E"},
		{"SaintVenant", "E"},
		{"NeoHookean", "E"},
	};
	for (const std::vector<std::string> &names : scaled)
	{
		json params = {{"type", names[0]}, {"nu", 0.3}};
		for (size_t i = 1; i < names.size(); ++i)
			params[names[i]] = double(i);
		const auto constant = make_material(params, dim);
		for (size_t i = 1; i < names.size(); ++i)
			params[names[i]] = std::to_string(i) + "*(1+t)";
		const auto variable = make_material(params, dim);

		CAPTURE(params.dump(), dim);
		CHECK(element.energy(*variable, F, 2) == Catch::Approx(3 * element.energy(*constant, F)));
		check_close(element.stress(*variable, F, 2), 3 * element.stress(*constant, F), 1e-10);
		check_close(element.stiffness(*variable, F, 2), 3 * element.stiffness(*constant, F), 1e-9);
	}
}

TEST_CASE("isochoric and Mooney-Rivlin materials are plane strain in 2D", "[materials]")
{
	const Eigen::MatrixXd F = general_deformation(2), F3 = embed(F);
	const PointElement element2(2), element3(3);
	for (const json &params : all_materials(2))
	{
		if (!is_one_of(params, {"MooneyRivlin", "MooneyRivlin3Param", "MooneyRivlin3ParamSymbolic", "IsochoricNeoHookean"}))
			continue;
		json p = params;
		if (p.contains("E")) // E and nu are converted differently in 2D
		{
			p.erase("E");
			p.erase("nu");
			p["lambda"] = 3;
			p["mu"] = 2;
		}
		CAPTURE(p.dump());
		const auto material2 = make_material(p, 2), material3 = make_material(p, 3);
		CHECK(element2.energy(*material2, F) == Catch::Approx(element3.energy(*material3, F3)));
		check_close(element2.stress(*material2, F), element3.stress(*material3, F3).topLeftCorner(2, 2), 1e-10);
	}
}

TEST_CASE("the shear modulus of Mooney-Rivlin and Ogden materials follows from their parameters", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const PointElement element(dim);
	const Eigen::MatrixXd id = Eigen::MatrixXd::Identity(dim, dim);
	const std::map<std::string, double> expected = {
		{"MooneyRivlin", 2 * (2 + 1.5)},
		{"MooneyRivlin3Param", 2 * (2 + 1.5)},
		{"MooneyRivlin3ParamSymbolic", 2 * (2 + 1.5)},
		{"UnconstrainedOgden", 2. + 1.},
		{"IncompressibleOgden", (2. + 1.) / 2},
	};
	for (const json &params : all_materials(dim))
	{
		const auto it = expected.find(params["type"]);
		if (it == expected.end())
			continue;
		CAPTURE(params.dump(), dim);
		// d2W / dF01^2 at rest
		CHECK(element.stiffness(*make_material(params, dim), id)(dim, dim) == Catch::Approx(it->second));
	}
}

TEST_CASE("Ogden materials depend on the principal stretches", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const PointElement element(dim);
	const std::vector<double> a = {1.5, -2., 2.}, mu = {2., 1., 3.}, D = {0.2, 0.5, 2.}, c = {2., 1., 3.};
	const double k = 5;
	const auto unconstrained = make_material({{"type", "UnconstrainedOgden"}, {"alphas", a}, {"mus", mu}, {"Ds", D}}, dim);
	const auto incompressible = make_material({{"type", "IncompressibleOgden"}, {"c", c}, {"m", a}, {"k", k}}, dim);

	Eigen::MatrixXd shear = Eigen::MatrixXd::Identity(dim, dim);
	shear(0, 1) = 0.4;
	for (const Eigen::MatrixXd &F : {shear, general_deformation(dim), Eigen::MatrixXd(rotation(dim, 1.) * shear)})
	{
		CAPTURE(dim, F);
		const double J = F.determinant();
		const Eigen::VectorXd stretches = Eigen::JacobiSVD<Eigen::MatrixXd>(F).singularValues() * std::pow(J, -1. / dim);
		double W1 = 0, W2 = k / 2 * std::pow(std::log(J), 2);
		for (size_t i = 0; i < a.size(); ++i)
		{
			const double sum = stretches.array().pow(a[i]).sum() - dim;
			W1 += 2 * mu[i] / (a[i] * a[i]) * sum;
			W2 += c[i] / (a[i] * a[i]) * sum;
		}
		for (size_t i = 0; i < D.size(); ++i)
			W1 += std::pow(J - 1, 2 * (i + 1)) / D[i];
		CHECK(element.energy(*unconstrained, F) == Catch::Approx(W1));
		CHECK(element.energy(*incompressible, F) == Catch::Approx(W2));
	}
}

TEST_CASE("Ogden materials check the number and the units of their parameters", "[materials]")
{
	CHECK_THROWS(make_material({{"type", "UnconstrainedOgden"}, {"alphas", {1., 2.}}, {"mus", {1.}}, {"Ds", {1., 2.}}}, 3));
	CHECK_THROWS(make_material({{"type", "IncompressibleOgden"}, {"c", {1., 2.}}, {"m", {1.}}, {"k", 1}}, 3));

	// The energy has the term (J - 1)^2 / D
	const PointElement element(3);
	const Eigen::MatrixXd F = general_deformation(3);
	json params = {{"type", "UnconstrainedOgden"}, {"alphas", {2.}}, {"mus", {1000.}}, {"Ds", {0.002}}};
	const double energy = element.energy(*make_material(params, 3), F);
	params["mus"] = json::array({{{"value", 1}, {"unit", "kPa"}}});
	params["Ds"] = json::array({{{"value", 2}, {"unit", "1/kPa"}}});
	CHECK(element.energy(*make_material(params, 3), F) == Catch::Approx(energy));
	params["Ds"] = json::array({{{"value", 2}, {"unit", "kPa"}}});
	CHECK_THROWS(element.energy(*make_material(params, 3), F));

	// Another number of terms in the second body
	auto material = make_material({{"type", "UnconstrainedOgden"}, {"alphas", {1.}}, {"mus", {1.}}, {"Ds", {1.}}}, 3);
	CHECK_THROWS(material->add_multimaterial(1, {{"type", "UnconstrainedOgden"}, {"alphas", {1., 2.}}, {"mus", {1., 2.}}, {"Ds", {1., 2.}}}, metric_units(), no_resources()));
}

TEST_CASE("scenes can give several Ogden exponents", "[materials]")
{
	const json params = {{"type", "UnconstrainedOgden"}, {"alphas", {1.5, 2.}}, {"mus", {1., 2.}}, {"Ds", {1., 2.}}};
	const SmallState scene(3, params);
	CHECK(scene.energy() > 0);
}

TEST_CASE("fiber materials have a unit direction and a limit for small exponents", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const PointElement element(dim);
	const Eigen::MatrixXd F = general_deformation(dim);
	json scaled = fiber(dim);
	for (json &v : scaled)
		v = 3 * v.get<double>();

	for (const std::string type : {"HGOFiber", "HGODispersion"})
	{
		CAPTURE(dim, type);
		json params = {{"type", type}, {"k1", 2}, {"k2", 1.5}, {"fiber_direction", fiber(dim)}};
		const auto unit = make_material(params, dim);
		params["fiber_direction"] = scaled;
		const auto longer = make_material(params, dim);
		CHECK(element.energy(*longer, F) == Catch::Approx(element.energy(*unit, F)));
		check_close(element.stress(*longer, Eigen::MatrixXd::Identity(dim, dim)), Eigen::MatrixXd::Zero(dim, dim), 1e-12);

		// k1 / (2 k2) (exp(k2 x) - 1) -> k1 / 2 x
		params["k2"] = 0;
		const auto quadratic = make_material(params, dim);
		params["k2"] = 1e-9;
		const auto nearly_quadratic = make_material(params, dim);
		CHECK(element.energy(*quadratic, F) > 0);
		CHECK(element.energy(*quadratic, F) == Catch::Approx(element.energy(*nearly_quadratic, F)).epsilon(1e-6));
		check_close(element.stress(*quadratic, F), numeric_stress(element, *quadratic, F), 1e-7);
		check_close(element.stiffness(*quadratic, F), numeric_stiffness(element, *quadratic, F), 1e-6);
	}
}

TEST_CASE("the HGO fiber needs a direction", "[materials]")
{
	const int dim = GENERATE(2, 3);
	CHECK_THROWS(make_material({{"type", "HGOFiber"}, {"k1", 2}, {"k2", 1.5}}, dim));
	CHECK_THROWS(make_material({{"type", "HGOFiber"}, {"k1", 2}, {"k2", 1.5}, {"fiber_direction", json::array()}}, dim));
}

TEST_CASE("a positive maximum active stress pushes along the fiber and a negative one pulls", "[materials]")
{
	const int dim = GENERATE(2, 3);
	json material = {{"type", "ActiveFiber"}, {"Tmax", 2}, {"activation", 0.5}, {"fiber_direction", fiber(dim)}};
	const PointElement element(dim);
	const Eigen::MatrixXd id = Eigen::MatrixXd::Identity(dim, dim);
	Eigen::VectorXd a(dim);
	for (int d = 0; d < dim; ++d)
		a(d) = material["fiber_direction"][d];

	// The deviatoric part of -Tmax * activation * a a^T
	const Eigen::MatrixXd aa = a * a.transpose();
	const Eigen::MatrixXd expected = -2 * 0.5 * (aa - id / dim);
	check_close(element.stress(*make_material(material, dim), id), expected, 1e-12);
	material["Tmax"] = -2;
	check_close(element.stress(*make_material(material, dim), id), -expected, 1e-12);

	// A free body gets longer along the fiber with a positive value, shorter with a negative one.
	const TempDirectory dir;
	const std::string mesh = dir.write("mesh.msh", grid_mesh(dim == 2 ? Cell::Quad : Cell::Hex, 1));
	for (const double Tmax : {1., -1.})
	{
		json active = {{"type", "ActiveFiber"}, {"Tmax", Tmax}, {"activation", 1}, {"fiber_direction", dim == 2 ? json{1, 0} : json{1, 0, 0}}};
		json args = small_scene(mesh, {{"type", "MaterialSum"}, {"models", {{{"type", "NeoHookean"}, {"E", 20}, {"nu", 0.3}}, active}}});
		json fixed = json::array();
		for (int d = 0; d < dim; ++d)
		{
			json value = json::array(), dimension = json::array();
			for (int i = 0; i < dim; ++i)
			{
				value.push_back(0);
				dimension.push_back(i == d);
			}
			fixed.push_back({{"id", d < 2 ? d + 1 : 5}, {"value", value}, {"dimension", dimension}});
		}
		args["boundary_conditions"] = {{"dirichlet_boundary", fixed}};
		const Eigen::MatrixXd u = run_scene(args).nodal(dim);
		CAPTURE(dim, Tmax, u);
		if (Tmax > 0)
			CHECK(u.col(0).maxCoeff() > 0.01);
		else
			CHECK(u.col(0).minCoeff() < -0.01);
	}
}

TEST_CASE("the inversion barrier is undefined for inverted elements", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const PointElement element(dim);
	const auto material = make_material({{"type", "InversionBarrier"}, {"E", 1}, {"nu", 0.3}}, dim);
	for (const double J : {-1., -0.1, 0.})
	{
		CAPTURE(dim, J);
		Eigen::MatrixXd F = Eigen::MatrixXd::Identity(dim, dim);
		F(0, 0) = J;
		CHECK(std::isnan(element.energy(*material, F)));
		CHECK(element.stress(*material, F).array().isNaN().any());
		CHECK(element.stiffness(*material, F).array().isNaN().any());
	}
	// It grows without bound before that.
	Eigen::MatrixXd F = Eigen::MatrixXd::Identity(dim, dim);
	F(0, 0) = 1e-8;
	CHECK(element.energy(*material, F) > 1e6);

	CHECK_THROWS(material->compute_rhs(AutodiffHessianPt(dim)));
}

TEST_CASE("the robust Jacobian reaches the models of a sum", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const json barrier = {{"type", "InversionBarrier"}, {"E", 1}, {"nu", 0.3}, {"JBarrierThreshold", 2}};
	const SmallState single(dim, barrier), sum(dim, {{"type", "MaterialSum"}, {"models", {barrier}}});

	const auto evaluate = [&](const SmallState &scene) {
		auto assembler = AssemblerUtils::make_assembler(scene.debug.assembler->name());
		assembler->set_size(dim);
		dynamic_cast<ElasticityAssembler &>(*assembler).set_use_robust_jacobian();
		assembler->add_multimaterial(0, assembler->name() == "MaterialSum" ? json{{"models", {barrier}}} : barrier, metric_units(), no_resources());
		// An inconsistent element, where the two ways to compute the determinant differ.
		ElementAssemblyValues vals;
		vals.compute(0, dim == 3, (*scene.debug.bases)[0], (*scene.debug.geometry_bases)[0]);
		vals.jac_it[0] *= 2;
		const QuadratureVector da = vals.det.array() * vals.quadrature.weights.array();
		const Eigen::MatrixXd x = 1e-3 * scene.solution;
		return nonlinear(*assembler).compute_energy(NonLinearAssemblerData(vals, 0, 0, x, x, da));
	};
	CHECK(evaluate(sum) == evaluate(single));
}

TEST_CASE("a sum of materials is the material with the summed parameters", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const std::string type = GENERATE("NeoHookean", "SaintVenant");
	const auto model = [&](const double E) -> json { return {{"type", type}, {"E", E}, {"nu", 0.3}}; };
	const SmallState single(dim, model(3)), sum(dim, {{"type", "MaterialSum"}, {"models", {model(1), model(2)}}});

	CHECK(sum.energy() == Catch::Approx(single.energy()));
	check_close(sum.gradient(), single.gradient(), 1e-12);
	check_close(sum.hessian(), single.hessian(), 1e-11);
	for (const int e : {0, 1})
	{
		const auto expected = single.output(e), output = sum.output(e);
		REQUIRE(expected.size() == output.size());
		for (const auto &[name, values] : expected)
		{
			CAPTURE(dim, type, name);
			check_close(output.at(name), values, 1e-10);
		}
	}

	// A stress that cancels out has no von Mises stress.
	const SmallState cancelled(dim, {{"type", "MaterialSum"}, {"models", {model(1), model(-1)}}});
	CHECK(cancelled.output(0).at("von_mises").norm() < 1e-12);
	CHECK(single.output(0).at("von_mises").norm() > 1e-2);
}

TEST_CASE("the parameters of every model of a sum are exported", "[materials]")
{
	const auto material = make_material(
		{{"type", "MaterialSum"}, {"models", {{{"type", "NeoHookean"}, {"E", 1}, {"nu", 0.3}}, {{"type", "NeoHookean"}, {"E", 2}, {"nu", 0.3}}, {{"type", "VolumePenalty"}, {"k", 5}}}}}, 3);
	const Eigen::RowVectorXd p = Eigen::RowVectorXd::Zero(3);
	std::vector<double> E;
	for (const auto &[name, value] : material->parameters())
		if (name.size() > 2 && name.substr(name.size() - 2) == "/E")
			E.push_back(value(p, p, 0, 0));
	std::sort(E.begin(), E.end());
	REQUIRE(E.size() == 2);
	CHECK(E[0] == Catch::Approx(1));
	CHECK(E[1] == Catch::Approx(2));
}

TEST_CASE("bodies with a sum of materials need the same models", "[materials]")
{
	const json neo = {{"type", "NeoHookean"}, {"E", 1}, {"nu", 0.3}}, volume = {{"type", "VolumePenalty"}, {"k", 5}};
	const auto add_second = [&](const json &models) {
		const auto material = make_material({{"type", "MaterialSum"}, {"models", {neo, volume}}}, 3);
		material->add_multimaterial(1, {{"type", "MaterialSum"}, {"models", models}}, metric_units(), no_resources());
	};
	CHECK_NOTHROW(add_second({neo, volume}));
	CHECK_THROWS(add_second({volume, neo}));
	CHECK_THROWS(add_second(json::array({neo})));
	CHECK_THROWS(add_second({neo, volume, volume}));
}

TEST_CASE("every elastic material can be mixed with others", "[materials]")
{
	const std::vector<std::string> names = AssemblerUtils::elastic_materials();
	for (const int dim : {2, 3})
		for (const json &params : all_materials(dim))
		{
			CAPTURE(params.dump());
			CHECK(std::find(names.begin(), names.end(), params["type"].get<std::string>()) != names.end());
		}
}

TEST_CASE("bodies with different materials use their own parameters", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const TempDirectory dir;
	const std::string mesh = dir.write("mesh.msh", grid_mesh(dim == 2 ? Cell::Triangle : Cell::Tet, 3, nullptr, [](const Eigen::Vector3d &c) { return 1 + int(3 * c(0)); }));
	const json zero = dim == 2 ? json{0, 0} : json{0, 0, 0}, load = dim == 2 ? json{0.3, -1} : json{0.3, -1, 0.2};
	const auto solve = [&](const json &materials) {
		json args = small_scene(mesh, materials);
		args["boundary_conditions"] = {{"rhs", load}, {"dirichlet_boundary", {{{"id", 2}, {"value", zero}}}}};
		return run_scene(args).nodal(dim).eval();
	};
	const auto with_id = [](json params, const json &id) {
		params["id"] = id;
		return params;
	};
	const json neo = {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}};
	const json venant = {{"type", "SaintVenant"}, {"E", 200}, {"nu", 0.2}};
	const json sum = {{"type", "MaterialSum"}, {"models", {neo, {{"type", "HGOFiber"}, {"k1", 10}, {"k2", 1}, {"fiber_direction", fiber(dim)}}}}};

	const Eigen::MatrixXd expected = solve({with_id(neo, 1), with_id(venant, 2), with_id(neo, 3)});
	// A sum with one model is that model, so this is the same problem in another form.
	const json neo_sum = {{"type", "MaterialSum"}, {"models", {neo}}};
	check_close(solve({with_id(neo, 1), with_id(venant, 2), with_id(neo_sum, 3)}), expected, 1e-7 * expected.norm());
	// Lists of ids
	check_close(solve({with_id(neo, {1, 3}), with_id(venant, 2)}), expected, 1e-7 * expected.norm());
	// Parameters of one type that another one could not use
	CHECK(solve({with_id(neo, 1), with_id(venant, 2), with_id(sum, 3)}).allFinite());

	CHECK_THROWS(solve({with_id(neo, 1), with_id(venant, 2)}));
}

TEST_CASE("parameters from a file are read once for all elements", "[materials]")
{
	const TempDirectory dir;
	const std::string file = (dir.path() / "E.txt").string(), fibers = (dir.path() / "fibers.vtk").string();
	const auto write = [&](const std::string &values) { std::ofstream(file) << values; };
	const auto write_fibers = [&](const std::string &values) {
		std::ofstream(fibers) << "# vtk DataFile Version 3.0\ntest\nASCII\nDATASET UNSTRUCTURED_GRID\nCELL_DATA 2\nVECTORS FIB_DIR1 double\n"
							  << values;
	};
	const auto energy = [&](const json &params, const std::function<void()> &between) {
		auto material = AssemblerUtils::make_assembler(params["type"]);
		material->set_size(3);
		material->add_multimaterial(0, params, metric_units(), no_resources());
		between();
		material->add_multimaterial(1, params, metric_units(), no_resources());
		return PointElement(3, Eigen::RowVectorXd(), 1).energy(*material, general_deformation(3));
	};

	const json neo = {{"type", "NeoHookean"}, {"E", file}, {"nu", 0.3}};
	write("1\n2\n");
	const double expected = energy(neo, [] {});
	write("1\n2\n");
	CHECK(energy(neo, [&] { write("7\n7\n"); }) == expected);

	const json fiber = {{"type", "HGOFiber"}, {"k1", 1}, {"k2", 1}, {"fiber_direction", {{"type", "per_element_file"}, {"path", fibers}}}};
	write_fibers("1 0 0\n0 0 1\n");
	const double expected_fiber = energy(fiber, [] {});
	CHECK(expected_fiber > 0);
	CHECK(energy(fiber, [&] { write_fibers("0 1 0\n0 1 0\n"); }) == expected_fiber);
}

TEST_CASE("materials that are set again replace the previous ones", "[materials]")
{
	const Eigen::MatrixXd F = general_deformation(3);
	const auto check_same = [&](const std::shared_ptr<Assembler> &used, const std::vector<int> &bodies, const json &materials, const std::string &type) {
		CAPTURE(bodies, materials.dump());
		const auto fresh = AssemblerUtils::make_assembler(type);
		fresh->set_size(3);
		for (const auto &assembler : {used, fresh})
			assembler->set_materials(bodies, materials, metric_units(), no_resources());
		for (int e = 0; e < bodies.size(); ++e)
		{
			const PointElement element(3, Eigen::RowVectorXd(), e);
			const double expected = element.energy(*fresh, F);
			CHECK(std::isfinite(expected));
			CHECK(element.energy(*used, F) == expected);
		}
	};

	const json neo = {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}}, volume = {{"type", "VolumePenalty"}, {"k", 5}};
	const std::vector<std::pair<json, json>> materials = {
		{neo, {{"type", "NeoHookean"}, {"E", 3}, {"nu", 0.1}}},
		{{{"type", "MooneyRivlin"}, {"c1", 2}, {"c2", 1.5}, {"k", 5}}, {{"type", "MooneyRivlin"}, {"c1", 1}, {"c2", 0.5}, {"k", 2}}},
		{{{"type", "UnconstrainedOgden"}, {"alphas", {1.5, -2.}}, {"mus", {2., 1.}}, {"Ds", {0.2, 0.5}}}, {{"type", "UnconstrainedOgden"}, {"alphas", {3.}}, {"mus", {1.}}, {"Ds", {0.1}}}},
		{{{"type", "HookeLinearElasticity"}, {"elasticity_tensor", orthotropic_constants(3)}, {"fiber_direction", to_json(rotation(3, 0.4))}}, {{"type", "HookeLinearElasticity"}, {"E", 10}, {"nu", 0.3}}},
		{{{"type", "HGOFiber"}, {"k1", 2}, {"k2", 1.5}, {"fiber_direction", fiber(3)}}, {{"type", "HGOFiber"}, {"k1", 1}, {"k2", 2.5}, {"fiber_direction", {1, 0, 0}}}},
		{{{"type", "MaterialSum"}, {"models", {neo, volume}}}, {{"type", "MaterialSum"}, {"models", json::array({volume})}}},
	};
	for (auto [first, second] : materials)
	{
		const std::string type = first["type"];
		const auto used = AssemblerUtils::make_assembler(type);
		used->set_size(3);
		first["id"] = 1;
		second["id"] = {1, 2};
		check_same(used, {1, 1, 1}, json::array({first}), type);
		check_same(used, {1, 2, 1}, second, type);
		check_same(used, {1, 1}, json::array({first}), type);
		check_same(used, {1, 2, 1}, json::array({second}), type);
	}

	// A value that the new material does not give is the default again.
	Mass mass;
	mass.set_size(3);
	const Eigen::RowVector3d p = Eigen::RowVector3d::Zero();
	mass.set_materials({1, 2}, json::array({{{"id", 1}, {"rho", "2+t"}}, {{"id", 2}, {"rho", 3}}}), metric_units(), no_resources());
	CHECK(mass.density().is_time_dependent());
	mass.set_materials({1, 2}, {{"rho", 5}}, metric_units(), no_resources());
	CHECK(mass.density()(p, p, 1, 0) == 5);
	CHECK(mass.density()(p, p, 1, 1) == 5);
	CHECK_FALSE(mass.density().is_time_dependent());
	mass.set_materials({1, 2}, json::array({{{"id", 1}}, {{"id", 2}, {"rho", 7}}}), metric_units(), no_resources());
	CHECK(mass.density()(p, p, 1, 0) == 1);
	CHECK(mass.density()(p, p, 1, 1) == 7);
}

TEST_CASE("every body needs a material", "[materials]")
{
	const TempDirectory dir;
	const std::string mesh = dir.write("mesh.msh", grid_mesh(Cell::Triangle, 3, nullptr, [](const Eigen::Vector3d &c) { return 7 + int(3 * c(0)); }));
	const auto solve = [&](const json &materials) {
		json args = small_scene(mesh, materials);
		args["boundary_conditions"] = {{"rhs", {0.3, -1}}, {"dirichlet_boundary", {{{"id", 2}, {"value", {0, 0}}}}}};
		return run_scene(args).nodal(2).eval();
	};
	json neo = {{"type", "NeoHookean"}, {"E", 100}, {"nu", 0.3}};
	const Eigen::MatrixXd expected = solve(neo);

	// Without an id the material belongs to the body 0.
	CHECK_THROWS_WITH(solve(json::array({neo})), Catch::Matchers::ContainsSubstring("7, 8, 9"));
	neo["id"] = 8;
	CHECK_THROWS_WITH(solve(json::array({neo})), Catch::Matchers::ContainsSubstring("7, 9"));
	neo["id"] = {7, 8, 9};
	check_close(solve(json::array({neo})), expected, 1e-10 * expected.norm());
}

TEST_CASE("values per element of a fiber direction are counted in every body", "[materials]")
{
	const TempDirectory dir;
	const auto write = [&](const std::string &name, const std::string &text) {
		const std::string path = (dir.path() / name).string();
		std::ofstream(path) << text;
		return path;
	};
	const auto components = [&](const std::string &name, const Eigen::MatrixXd &directions) {
		json res;
		for (int d = 0; d < directions.cols(); ++d)
		{
			std::ostringstream values;
			values << directions.col(d);
			res.push_back(write(name + std::to_string(d) + ".txt", values.str()));
		}
		return res;
	};
	const Eigen::MatrixXd F = general_deformation(3);
	const Eigen::MatrixXd first = (Eigen::MatrixXd(2, 3) << 1, 0, 0, 0, 1, 0).finished(), second = (Eigen::MatrixXd(2, 3) << 0, 0, 1, 0.6, 0, 0.8).finished();
	const auto material = [](const int id, const json &direction) {
		return json{{"type", "HGOFiber"}, {"id", id}, {"k1", 2}, {"k2", 1.5}, {"fiber_direction", direction}};
	};
	const auto check = [&](const Assembler &assembler, const int e, const Eigen::MatrixXd &directions, const int row) {
		const json direction = {directions(row, 0), directions(row, 1), directions(row, 2)};
		CAPTURE(e, direction.dump());
		CHECK(PointElement(3, Eigen::RowVectorXd(), e).energy(assembler, F) == Catch::Approx(PointElement(3).energy(*make_material(material(0, direction), 3), F)));
	};

	const auto fibers = AssemblerUtils::make_assembler("HGOFiber");
	fibers->set_size(3);
	fibers->set_materials({1, 2, 1, 2}, {material(1, components("first", first)), material(2, components("second", second))}, metric_units(), no_resources());
	check(*fibers, 0, first, 0);
	check(*fibers, 1, second, 0);
	check(*fibers, 2, first, 1);
	check(*fibers, 3, second, 1);

	// The vectors of a VTK file belong to the elements of the whole mesh.
	const std::string file = write("fibers.vtk", "# vtk DataFile Version 3.0\ntest\nASCII\nDATASET UNSTRUCTURED_GRID\nCELL_DATA 4\nVECTORS FIB_DIR1 double\n1 0 0\n0 0 1\n0 1 0\n0.6 0 0.8\n");
	const json from_file = {{"type", "per_element_file"}, {"path", file}};
	fibers->set_materials({1, 2, 1, 2}, {material(1, from_file), material(2, from_file)}, metric_units(), no_resources());
	check(*fibers, 0, first, 0);
	check(*fibers, 1, second, 0);
	check(*fibers, 2, first, 1);
	check(*fibers, 3, second, 1);

	// A rotated stiffness
	const auto hooke = [](const int id, const json &axes) {
		return json{{"type", "SaintVenant"}, {"id", id}, {"elasticity_tensor", orthotropic_constants(2)}, {"fiber_direction", axes}};
	};
	const std::string cosine = write("cos.txt", "1\n0\n"), sine = write("sin.txt", "0\n1\n"), minus_sine = write("msin.txt", "0\n-1\n");
	const auto rotated = AssemblerUtils::make_assembler("SaintVenant");
	rotated->set_size(2);
	const Eigen::MatrixXd F2 = general_deformation(2);
	const json axes = json::array({json::array({cosine, minus_sine}), json::array({sine, cosine})});
	rotated->set_materials({1, 2, 1, 2}, {hooke(1, axes), hooke(2, axes)}, metric_units(), no_resources());
	for (int e = 0; e < 4; ++e)
	{
		const json expected = e < 2 ? json{{1, 0}, {0, 1}} : json{{0, -1}, {1, 0}};
		CHECK(PointElement(2, Eigen::RowVectorXd(), e).energy(*rotated, F2) == Catch::Approx(PointElement(2).energy(*make_material(hooke(0, expected), 2), F2)));
	}
}

TEST_CASE("lists of models that cannot be used are rejected", "[materials]")
{
	const json neo = {{"type", "NeoHookean"}, {"E", 1}, {"nu", 0.3}}, volume = {{"type", "VolumePenalty"}, {"k", 5}};
	const auto sum = [](const json &models) { return json{{"type", "MaterialSum"}, {"models", models}}; };
	CHECK_NOTHROW(make_material(sum({neo, volume}), 3));
	CHECK_THROWS(make_material({{"type", "MaterialSum"}}, 3));
	CHECK_THROWS(make_material(sum(json::array()), 3));
	// Their bound covers every element or none, a sum would leave it out.
	CHECK_THROWS(make_material(sum({neo, {{"type", "JensenAMIPS"}}}), 3));
	CHECK_THROWS(make_material(sum({neo, {{"type", "JensenIsometric"}, {"weight", 1}, {"normalized", false}, {"barrier", "log"}}}), 3));

	const json isochoric = {{"type", "IsochoricNeoHookean"}, {"E", 1}, {"nu", 0.3}};
	const auto growth = [&](const json &models, const json &second_body = nullptr) {
		GrowthElasticity res;
		res.set_size(3);
		res.add_multimaterial(0, {{"type", "GrowthElasticity"}, {"normal_direction", {0, 0, 1}}, {"elastic_material", sum(models)}}, metric_units(), no_resources());
		if (!second_body.is_null())
			res.add_multimaterial(1, {{"type", "GrowthElasticity"}, {"normal_direction", {0, 0, 1}}, {"elastic_material", sum(second_body)}}, metric_units(), no_resources());
	};
	CHECK_NOTHROW(growth({isochoric, volume}));
	CHECK_THROWS(growth({isochoric, volume, isochoric}));
	CHECK_THROWS(growth({isochoric, volume, volume}));
	CHECK_THROWS(growth(json::array()));

	// All bodies need the same models.
	CHECK_NOTHROW(growth({isochoric, volume}, {volume, isochoric}));
	CHECK_THROWS(growth({isochoric, volume}, json::array({isochoric})));
	CHECK_THROWS(growth(json::array({isochoric}), {isochoric, volume}));
}

TEST_CASE("the inversion barrier is finite up to its threshold", "[materials]")
{
	const PointElement element(3);
	for (const double threshold : {0.5, 1. / 3, 0.7, 0.9, std::nextafter(2., 0.), 1.7})
	{
		const auto barrier = make_material({{"type", "InversionBarrier"}, {"E", 10}, {"nu", 0.3}, {"JBarrierThreshold", threshold}}, 3);
		double J = threshold;
		for (int i = 0; i < 5; ++i)
		{
			CAPTURE(threshold, i);
			Eigen::MatrixXd F = Eigen::MatrixXd::Identity(3, 3);
			F(0, 0) = J;
			CHECK(std::abs(element.energy(*barrier, F)) < 1e-12);
			CHECK(element.stress(*barrier, F).norm() < 1e-12);
			CHECK(element.stiffness(*barrier, F).norm() < 1e-10);
			J = std::nextafter(J, 0.);
		}
	}
}

TEST_CASE("fiber directions and switches differ between bodies", "[materials]")
{
	const PointElement first(3, Eigen::RowVectorXd(), 0), second(3, Eigen::RowVectorXd(), 1);
	const Eigen::MatrixXd F = general_deformation(3);
	const auto check = [&](const json &a, const json &b) {
		CAPTURE(a.dump(), b.dump());
		auto both = make_material(a, 3);
		both->add_multimaterial(1, b, metric_units(), no_resources());
		CHECK(first.energy(*both, F) == Catch::Approx(first.energy(*make_material(a, 3), F)));
		CHECK(second.energy(*both, F) == Catch::Approx(second.energy(*make_material(b, 3), F)));
	};

	const json vector = {{"type", "HGODispersion"}, {"k1", 2}, {"k2", 1.5}, {"k_chi", 1}, {"fiber_direction", {1, 0, 0}}};
	json other = vector;
	other["k_chi"] = 50;
	check(vector, other);
	other["fiber_direction"] = {{0, 0, 0}, {0, 0.5, 0}, {0, 0, 0.5}}; // structure tensor
	check(vector, other);
	check(other, vector);

	const TempDirectory dir;
	const std::string fibers = (dir.path() / "fibers.vtk").string();
	std::ofstream(fibers) << "# vtk DataFile Version 3.0\ntest\nASCII\nDATASET UNSTRUCTURED_GRID\nCELL_DATA 2\nVECTORS FIB_DIR1 double\n0 0 1\n0 1 0\n";
	other["fiber_direction"] = {{"type", "per_element_file"}, {"path", fibers}};
	auto both = make_material(other, 3);
	both->add_multimaterial(1, vector, metric_units(), no_resources());
	CHECK(second.energy(*both, F) == Catch::Approx(second.energy(*make_material(vector, 3), F)));
}

TEST_CASE("the input has the default parameters of the materials", "[materials][input]")
{
	// The defaults of the specification replace those of the code.
	const auto materials = [](const json &material) {
		State state;
		state.init(small_scene("unused.msh", material), /*strict_validation=*/true);
		return state.args["materials"];
	};

	const json dispersion = {{"type", "HGODispersion"}, {"k1", 2}, {"k2", 1.5}, {"fiber_direction", {1, 0, 0}}};
	CHECK(materials(dispersion)["k_chi"] == 100);
	CHECK(materials(dispersion)["kappa"] == 0);
	const json sum = {{"type", "MaterialSum"}, {"models", {{{"type", "NeoHookean"}, {"E", 1}, {"nu", 0.3}}, dispersion}}};
	CHECK(materials(sum)["models"][1]["k_chi"] == 100);

	json other = dispersion;
	other["k_chi"] = "20+x";
	CHECK(materials(other)["k_chi"] == "20+x");
}

TEST_CASE("the prescribed normal growth differs between bodies", "[materials]")
{
	GrowthElasticity growth;
	growth.set_size(3);
	json params = {
		{"type", "GrowthElasticity"},
		{"normal_direction", {0, 0, 1}},
		{"normal_growth", 1.5},
		{"elastic_material", {{"type", "MaterialSum"}, {"models", {{{"type", "IsochoricNeoHookean"}, {"E", 1}, {"nu", 0.3}}, {{"type", "VolumePenalty"}, {"k", 1}}}}}}};
	growth.add_multimaterial(0, params, metric_units(), no_resources());
	params["normal_growth"] = 2.5;
	growth.add_multimaterial(1, params, metric_units(), no_resources());
	const auto value = growth.parameters().at("normal_growth");
	const Eigen::RowVectorXd p = Eigen::RowVectorXd::Zero(3);
	CHECK(value(p, p, 0, 0) == 1.5);
	CHECK(value(p, p, 0, 1) == 2.5);
}

TEST_CASE("stiff materials and fibers can be evaluated with assertions", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const PointElement element(dim);
	const Eigen::MatrixXd F = general_deformation(dim);
	for (json params : {json{{"type", "MooneyRivlin"}, {"c1", 1}, {"c2", 2}, {"k", 3}}, json{{"type", "IncompressibleOgden"}, {"c", {1.}}, {"m", {3.}}, {"k", 3}}})
	{
		CAPTURE(params.dump(), dim);
		const auto soft = make_material(params, dim);
		for (const std::string name : {"c1", "c2", "k"})
			if (params.contains(name))
				params[name] = 1e12 * params[name].get<double>();
		if (params.contains("c"))
			params["c"] = {1e12};
		const auto stiff = make_material(params, dim);
		check_close(1e-12 * element.stress(*stiff, F), element.stress(*soft, F), 1e-9);
		check_close(1e-12 * element.stiffness(*stiff, F), element.stiffness(*soft, F), 1e-8);
	}

	const auto material = make_material({{"type", "HGOFiber"}, {"k1", 2}, {"k2", 1.5}, {"fiber_direction", fiber(dim)}}, dim);
	const Eigen::RowVectorXd p = Eigen::RowVectorXd::Zero(dim);
	for (const auto &[name, value] : material->parameters())
		CHECK(std::isfinite(value(p, p, 0, 0)));
}

TEST_CASE("viscous damping gives the stress of its dissipation potential for every time step", "[materials][damping]")
{
	const int dim = GENERATE(2, 3);
	const double psi = GENERATE(0., 2.), phi = GENERATE(0., 3.);
	const PointElement element(dim);
	const Eigen::MatrixXd F = general_deformation(dim), id = Eigen::MatrixXd::Identity(dim, dim);
	Eigen::MatrixXd V = general_deformation(dim).transpose() * 0.7 - 0.2 * id;

	ViscousDamping damping;
	damping.set_size(dim);
	damping.add_multimaterial(0, {{"psi", psi}, {"phi", phi}}, metric_units(), no_resources());
	CAPTURE(dim, psi, phi);
	CHECK(damping.is_valid() == (psi > 0 || phi > 0));

	const Eigen::MatrixXd Edot = (V.transpose() * F + F.transpose() * V) / 2;
	const Eigen::MatrixXd viscous = F * (2 * psi * Edot + phi * Edot.trace() * id);
	for (const double dt : {1e-3, 1e-4})
		check_close(element.stress(damping, F, F - dt * V, 0, dt), viscous, 20 * dt * (psi + phi + 1e-10));

	// Derivatives of one step
	const double dt = 0.3, h = 1e-5;
	const Eigen::MatrixXd F_prev = F - dt * V;
	Eigen::MatrixXd P(dim, dim), H(dim * dim, dim * dim), H_prev(dim * dim, dim * dim);
	for (int k = 0; k < F.size(); ++k)
	{
		Eigen::MatrixXd plus = F, minus = F, prev_plus = F_prev, prev_minus = F_prev;
		plus(k) += h;
		minus(k) -= h;
		prev_plus(k) += h;
		prev_minus(k) -= h;
		P(k) = (element.energy(damping, plus, F_prev, 0, dt) - element.energy(damping, minus, F_prev, 0, dt)) / (2 * h);
		H.col(k) = (element.stress(damping, plus, F_prev, 0, dt) - element.stress(damping, minus, F_prev, 0, dt)).reshaped() / (2 * h);
		H_prev.col(k) = (element.stress(damping, F, prev_plus, 0, dt) - element.stress(damping, F, prev_minus, 0, dt)).reshaped() / (2 * h);
	}
	check_close(element.stress(damping, F, F_prev, 0, dt), P, 1e-7);
	check_close(element.stiffness(damping, F, F_prev, 0, dt), H, 1e-6);

	ViscousDampingPrev damping_prev;
	damping_prev.set_size(dim);
	damping_prev.add_multimaterial(0, {{"psi", psi}, {"phi", phi}}, metric_units(), no_resources());
	const Eigen::MatrixXd actual_prev = element.stiffness(damping_prev, F, F_prev, 0, dt);
	CAPTURE(actual_prev, H_prev);
	CHECK(((actual_prev - H_prev).norm() < 1e-6 || (actual_prev - H_prev.transpose()).norm() < 1e-6));

	// The stress and its derivatives for the optimization
	const Eigen::MatrixXd point = Eigen::RowVectorXd::Constant(dim, 0.2), grad_u = F - id, prev_grad_u = F_prev - id;
	const OptAssemblerData data(0, dt, 0, point, point, grad_u);
	Eigen::MatrixXd stress, derivative, dpsi, dphi;
	damping.compute_stress_grad(data, prev_grad_u, stress, derivative);
	check_close(stress, P, 1e-7);
	CHECK(derivative.norm() == Catch::Approx(H.norm()).epsilon(1e-6).margin(1e-8));
	damping.compute_stress_prev_grad(data, prev_grad_u, derivative);
	CHECK(derivative.norm() == Catch::Approx(H_prev.norm()).epsilon(1e-6).margin(1e-8));
	ViscousDamping::compute_dstress_dpsi_dphi(data, prev_grad_u, dpsi, dphi);
	check_close(psi * dpsi + phi * dphi, P, 1e-7);
}

TEST_CASE("viscosities can differ between bodies and have units", "[materials][damping]")
{
	const Eigen::MatrixXd F = general_deformation(3), F_prev = Eigen::MatrixXd::Identity(3, 3);
	const auto energy = [&](const std::vector<json> &params, const int element) {
		ViscousDamping damping;
		damping.set_size(3);
		for (size_t i = 0; i < params.size(); ++i)
			damping.add_multimaterial(i, params[i], metric_units(), no_resources());
		return PointElement(3, Eigen::RowVectorXd(), element).energy(damping, F, F_prev, 0, 0.1);
	};
	const json a = {{"psi", 1}, {"phi", 2}}, b = {{"psi", 3}, {"phi", 4}};
	const double ea = energy({a}, 0), eb = energy({b}, 0);
	CHECK(energy({a, b}, 0) == Catch::Approx(ea));
	CHECK(energy({a, b}, 1) == Catch::Approx(eb));
	const json with_unit = {{"psi", {{"value", 0.001}, {"unit", "kPa*s"}}}, {"phi", "2+0*x"}}, negative = {{"psi", -1}, {"phi", 2}};
	CHECK(energy({with_unit}, 0) == Catch::Approx(ea));
	CHECK_THROWS(energy({negative}, 0));
}

TEST_CASE("a damped motion does not depend on the time step", "[materials][damping]")
{
	const TempDirectory dir;
	const std::string mesh = dir.write("mesh.msh", grid_mesh(Cell::Quad, 1));
	const auto solve = [&](const int steps) {
		json args = small_scene(mesh, {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}, {"rho", 1}, {"psi", 5}, {"phi", 5}});
		args["time"] = {{"tend", 0.5}, {"time_steps", steps}, {"integrator", "ImplicitEuler"}};
		args["boundary_conditions"] = {{"rhs", {0, 5}}, {"dirichlet_boundary", {{{"id", 2}, {"value", {0, 0}}}}}};
		return run_scene(args).solution.norm();
	};
	const double coarse = solve(20), fine = solve(40);
	CAPTURE(coarse, fine);
	CHECK(fine > 1e-3);
	CHECK(std::abs(coarse - fine) < 0.05 * fine);
}

TEST_CASE("scalar assemblers scale the adjoint stress with their coefficient", "[materials]")
{
	const Eigen::MatrixXd point = Eigen::RowVector2d(0.5, 0.2);
	const Eigen::MatrixXd grad = Eigen::RowVector2d(1, 2), direction = Eigen::RowVector2d(3, -1);
	Eigen::MatrixXd stress, result;

	Electrostatics electrostatics;
	electrostatics.set_size(1);
	electrostatics.add_multimaterial(0, {{"epsilon", "4*x"}}, metric_units(), no_resources());
	electrostatics.compute_stress_grad_multiply_mat(OptAssemblerData(0, 0, 0, point, point, grad), direction, stress, result);
	check_close(stress, 2 * grad, 1e-14);
	check_close(result, 2 * direction, 1e-14);

	Laplacian laplacian("conductivity");
	laplacian.set_size(1);
	laplacian.add_multimaterial(0, {{"conductivity", "4*x"}}, metric_units(), no_resources());
	laplacian.compute_stress_grad_multiply_mat(OptAssemblerData(0, 0, 0, point, point, grad), direction, stress, result);
	check_close(stress, 2 * grad, 1e-14);
	check_close(result, 2 * direction, 1e-14);
}

TEST_CASE("the fundamental solution of linear elasticity is in equilibrium", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const double lambda = 3, mu = 2;
	const auto material = make_material({{"type", "LinearElasticity"}, {"lambda", lambda}, {"mu", mu}}, dim);

	const auto stress = [&](const Eigen::VectorXd &x) {
		DiffScalarBase::setVariableCount(dim);
		AutodiffGradPt r(dim);
		for (int d = 0; d < dim; ++d)
			r(d) = AutodiffScalarGrad(d, x(d));
		const auto u = material->kernel(dim, r, r.norm());
		Eigen::MatrixXd grad(dim, dim);
		for (int d = 0; d < dim; ++d)
			grad.row(d) = u(d).getGradient().transpose().head(dim);
		const Eigen::MatrixXd strain = (grad + grad.transpose()) / 2;
		return Eigen::MatrixXd(2 * mu * strain + lambda * strain.trace() * Eigen::MatrixXd::Identity(dim, dim));
	};

	Eigen::VectorXd x(dim);
	for (int d = 0; d < dim; ++d)
		x(d) = 0.7 - 0.4 * d;
	const double h = 1e-5;
	Eigen::VectorXd divergence = Eigen::VectorXd::Zero(dim);
	for (int d = 0; d < dim; ++d)
	{
		const Eigen::VectorXd step = h * Eigen::VectorXd::Unit(dim, d);
		divergence += (stress(x + step) - stress(x - step)).col(d) / (2 * h);
	}
	CAPTURE(dim, divergence, stress(x));
	CHECK(stress(x).norm() > 0.01);
	CHECK(divergence.norm() < 1e-8);
}

TEST_CASE("the exported stress of incompressible elasticity contains the pressure", "[materials]")
{
	// A cube between fixed walls, loaded on the top: no displacement for nu = 0.5, sigma = -I.
	const TempDirectory dir;
	const std::string mesh = dir.write("mesh.msh", grid_mesh(Cell::Tet, 1));
	const double nu = GENERATE(0.5, 0.3);
	json args = small_scene(mesh, {{"type", "IncompressibleLinearElasticity"}, {"E", 10}, {"nu", nu}, {"displacement_space_id", 0}, {"pressure_space_id", 1}});
	args["space"] = {{"discr_order", json::array({{{"fe_space", 0}, {"order", 2}}, {{"fe_space", 1}, {"order", 1}}})}};
	json fixed = json::array();
	for (const auto &[id, d] : std::vector<std::pair<int, int>>{{1, 0}, {3, 0}, {5, 2}, {6, 2}, {2, 1}})
	{
		json dimension = {false, false, false};
		dimension[d] = true;
		fixed.push_back({{"id", id}, {"value", {0, 0, 0}}, {"dimension", dimension}});
	}
	args["boundary_conditions"] = {{"dirichlet_boundary", fixed}, {"neumann_boundary", {{{"id", 4}, {"value", {0, -1, 0}}}}}};
	args["output"]["directory"] = dir.path().string();
	args["output"]["data"] = {{"stress_mat", "stress.txt"}, {"mises", "mises.txt"}};
	const SceneResult result = run_scene(args);

	io::OutputSample sample;
	sample.local_points = Eigen::RowVector3d(0.2, 0.3, 0.1).replicate(6, 1);
	sample.points = sample.local_points;
	sample.element_ids = Eigen::VectorXi::LinSpaced(6, 0, 5);
	const auto fields = result.state->variational_formulation->output_fields(sample, result.solution, {});
	const double side = nu / (1 - nu); // of the stress in the direction of the load
	int found = 0;
	for (const auto &field : fields)
	{
		CAPTURE(field.name, field.values);
		for (int d = 0; d < 3; ++d)
			if (field.name == "cauchy_stress_" + std::to_string(d + 1))
			{
				++found;
				for (int p = 0; p < 6; ++p)
					check_close(field.values.row(p), (d == 1 ? -1 : -side) * Eigen::RowVector3d::Unit(d), 1e-8);
			}
		if (field.name == "von_mises")
		{
			++found;
			CHECK(field.values.maxCoeff() == Catch::Approx(1 - side).margin(1e-7));
		}
	}
	CHECK(found == 4);

	// The files have the same stress at the quadrature points.
	result.state->variational_formulation->export_data(result.solution);
	Eigen::MatrixXd stress, von_mises;
	REQUIRE(io::read_matrix((dir.path() / "stress.txt").string(), stress));
	REQUIRE(io::read_matrix((dir.path() / "mises.txt").string(), von_mises));
	REQUIRE(stress.rows() > 0);
	REQUIRE(stress.cols() == 6);
	Eigen::RowVectorXd expected = Eigen::RowVectorXd::Zero(6);
	expected.head(3) << -side, -1, -side;
	check_close(stress, expected.replicate(stress.rows(), 1), 1e-8);
	CHECK(von_mises.maxCoeff() == Catch::Approx(1 - side).margin(1e-7));
	CHECK(von_mises.minCoeff() == Catch::Approx(1 - side).margin(1e-7));
}

TEST_CASE("fluid right-hand sides need a constant viscosity", "[materials]")
{
	const int dim = GENERATE(2, 3);
	// u_d = (d + 1) x^2 / 2, so the Laplacian is d + 1
	DiffScalarBase::setVariableCount(dim);
	const Eigen::VectorXd x = Eigen::VectorXd::Constant(dim, 0.5);
	AutodiffHessianPt pt(dim), u(dim);
	for (int d = 0; d < dim; ++d)
		pt(d) = AutodiffScalarHessian(d, x(d));
	for (int d = 0; d < dim; ++d)
		u(d) = 0.5 * (d + 1) * pt(0) * pt(0);

	for (const bool navier_stokes : {false, true})
	{
		CAPTURE(dim, navier_stokes);
		const auto make = [&](const std::vector<json> &viscosity) {
			std::shared_ptr<Assembler> res;
			if (navier_stokes)
				res = std::make_shared<NavierStokesVelocity>();
			else
				res = std::make_shared<StokesVelocity>();
			res->set_size(dim);
			for (size_t i = 0; i < viscosity.size(); ++i)
				res->add_multimaterial(i, {{"viscosity", viscosity[i]}}, metric_units(), no_resources());
			return res;
		};
		const VectorNd rhs = make({3, 3})->compute_rhs(u);
		const double convection = navier_stokes ? 0.5 * 0.5 * 0.5 * 0.5 : 0; // u_x du_d/dx / (d + 1)
		for (int d = 0; d < dim; ++d)
			CHECK(rhs(d) == Catch::Approx((d + 1) * (3 - convection)));
		CHECK_THROWS(make({"1+x"})->compute_rhs(u));
		CHECK_THROWS(make({1, 2})->compute_rhs(u));

		// The convection is proportional to the density.
		const auto with_density = [&](const json &first, const json &second) -> VectorNd {
			const auto assembler = make({3, 3});
			int i = 0;
			for (const json &rho : {first, second})
				assembler->add_multimaterial(i++, {{"viscosity", 3}, {"rho", rho}}, metric_units(), no_resources());
			return assembler->compute_rhs(u);
		};
		for (int d = 0; d < dim; ++d)
			CHECK(with_density(5, 5)(d) == Catch::Approx((d + 1) * (3 - 5 * convection)));
		if (navier_stokes)
		{
			CHECK_THROWS(with_density(5, 6));
			CHECK_THROWS(with_density("1+x", "1+x"));
		}
	}
}

TEST_CASE("the strong form needs the same material everywhere", "[materials]")
{
	const int dim = GENERATE(2, 3);
	const auto [type, material, other, variable] = GENERATE(table<std::string, json, json, json>({
		{"LinearElasticity", {{"E", 10}, {"nu", 0.3}}, {{"E", 20}, {"nu", 0.3}}, {{"E", "10+x"}, {"nu", 0.3}}},
		{"NeoHookean", {{"lambda", 2}, {"mu", 3}}, {{"lambda", 2}, {"mu", 4}}, {{"lambda", 2}, {"mu", "3+t"}}},
		{"Helmholtz", {{"k", 2}}, {{"k", 3}}, {{"k", "2+y"}}},
	}));
	const std::string name = type;
	CAPTURE(dim, name);
	const int components = name == "Helmholtz" ? 1 : dim;
	DiffScalarBase::setVariableCount(dim);
	AutodiffHessianPt u(components);
	for (int d = 0; d < components; ++d)
		u(d) = 0.05 * (d + 1) * AutodiffScalarHessian(0, 0.5) * AutodiffScalarHessian(1, 0.25);

	const auto strong_form = [&](const std::vector<json> &materials) -> Eigen::VectorXd {
		const auto assembler = AssemblerUtils::make_assembler(name);
		assembler->set_size(components);
		for (size_t i = 0; i < materials.size(); ++i)
			assembler->add_multimaterial(i, materials[i], metric_units(), no_resources());
		return assembler->compute_rhs(u);
	};
	CHECK(strong_form({material}).norm() > 1e-3);
	CHECK(strong_form({material, material}) == strong_form({material}));
	CHECK_THROWS(strong_form({material, other}));
	CHECK_THROWS(strong_form({variable}));
}

TEST_CASE("materials with a bound on every element cannot be mixed in differentiable mode", "[materials]")
{
	const TempDirectory dir;
	const std::string mesh = dir.write("mesh.msh", grid_mesh(Cell::Triangle, 2, nullptr, [](const Eigen::Vector3d &c) { return c(0) < 0.5 ? 1 : 2; }));
	const json neo = {{"id", 1}, {"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}};
	const auto solve = [&](const json &second, const bool differentiable) {
		json args = small_scene(mesh, json::array({neo, second}));
		args["boundary_conditions"] = {{"dirichlet_boundary", {{{"id", 1}, {"value", {0, 0}}}, {{"id", 3}, {"value", {0.1, 0}}}}}};
		if (!differentiable)
		{
			run_scene(args);
			return;
		}
		const auto form = from_json::build_differentiable_varform(args, no_resources(), 1);
		Eigen::MatrixXd solution;
		form->solve(solution, nullptr, {}, true);
	};
	for (const bool differentiable : {false, true})
	{
		CAPTURE(differentiable);
		json second = neo;
		second["id"] = 2;
		second["E"] = 20;
		CHECK_NOTHROW(solve(second, differentiable));
		CHECK_THROWS(solve({{"id", 2}, {"type", "JensenAMIPS"}}, differentiable));
		CHECK_THROWS(solve({{"id", 2}, {"type", "JensenIsometric"}}, differentiable));
	}
}

#ifdef POLYFEM_WITH_MISO
TEST_CASE("inverted elements are counted on meshes with different orders", "[materials][jacobian]")
{
	const TempDirectory dir;
	const std::string mesh = dir.write("mesh.msh", grid_mesh(Cell::Triangle, 1, nullptr, [](const Eigen::Vector3d &c) { return c(0) > c(1) ? 1 : 2; }));
	json args = small_scene(mesh, {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}});
	args["space"] = {{"discr_order", json::array({{{"id", 1}, {"order", 1}}, {{"id", 2}, {"order", 2}}})}};
	State state;
	state.init(args, true);
	state.load_mesh();
	VarFormTestAccess::prepare(*state.variational_formulation);
	const auto debug = VarFormTestAccess::debug_data(*state.variational_formulation);
	REQUIRE(debug.bases->size() == 2);

	// Move the middle of a free side of the quadratic element across the element.
	for (const auto &[y, n_inverted] : std::vector<std::pair<double, size_t>>{{0, 0}, {-2, 1}})
	{
		Eigen::VectorXd u = Eigen::VectorXd::Zero(2 * debug.n_bases);
		int found = 0;
		for (const auto &bases : *debug.bases)
			if (bases.bases.size() == 6)
				for (const auto &b : bases.bases)
					if (b.global().size() == 1 && (b.global()[0].node - RowVectorNd(Eigen::RowVector2d(0.5, 1))).norm() < 1e-10)
					{
						u(2 * b.global()[0].index + 1) = y;
						++found;
					}
		REQUIRE(found == 1);
		CAPTURE(y);
		CHECK(utils::count_invalid(2, *debug.bases, *debug.geometry_bases, u).size() == n_inverted);
		CHECK(std::get<0>(utils::is_valid(2, *debug.bases, *debug.geometry_bases, u)) == (n_inverted == 0));
		CHECK((std::get<0>(utils::max_time_step(2, *debug.bases, *debug.geometry_bases, Eigen::VectorXd::Zero(u.size()), u)) < 1) == (n_inverted > 0));
	}
}

TEST_CASE("a Jacobian threshold that cannot be used is rejected", "[materials][jacobian]")
{
	const TempDirectory dir;
	const std::string mesh = dir.write("mesh.msh", grid_mesh(Cell::Triangle, 1));
	json args = small_scene(mesh, {{"type", "NeoHookean"}, {"E", 10}, {"nu", 0.3}});
	args["boundary_conditions"] = {{"dirichlet_boundary", {{{"id", 2}, {"value", {0, 0}}}}}, {"rhs", {0, 0.1}}};
	args["solver"]["advanced"] = {{"check_inversion", "Conservative"}, {"jacobian_threshold", 0}};
	CHECK_NOTHROW(run_scene(args));
	args["solver"]["advanced"]["jacobian_threshold"] = 0.1;
	CHECK_THROWS(run_scene(args));
}
#endif
