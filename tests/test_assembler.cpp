#include <polyfem/State.hpp>

#include <polyfem/Units.hpp>
#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/assembler/AssemblerUtils.hpp>
#include <polyfem/assembler/AMIPSEnergy.hpp>
#include <polyfem/assembler/AssemblyValsCache.hpp>
#include <polyfem/assembler/MatParams.hpp>
#include <polyfem/assembler/Mass.hpp>
#include <polyfem/assembler/NeoHookeanElasticity.hpp>
#include <polyfem/assembler/NeoHookeanElasticityAutodiff.hpp>
#include <polyfem/assembler/NavierStokes.hpp>
#include <polyfem/assembler/NavierStokesFSI.hpp>
#include <polyfem/assembler/Stokes.hpp>
#include <polyfem/assembler/InversionBarrier.hpp>
#include <polyfem/assembler/Laplacian.hpp>
#include <polyfem/assembler/SumModel.hpp>
#include <polyfem/assembler/VolumePenalty.hpp>
#include <polyfem/assembler/ThermoElasticity.hpp>
#include <polyfem/quadrature/TriQuadrature.hpp>
#include <polyfem/utils/ElasticityUtils.hpp>
#include <polyfem/utils/RefElementSampler.hpp>
#include <polyfem/utils/par_for.hpp>
#include <polyfem/varforms/VarForm.hpp>

#include "VarFormTestAccess.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <type_traits>

using namespace polyfem;
using namespace polyfem::assembler;
using namespace polyfem::basis;
using namespace polyfem::mesh;
using namespace polyfem::utils;

namespace
{
	template <typename Assembler, typename... Args>
	Eigen::MatrixXd assemble_local_hessian(const Assembler &assembler, const Args &...args)
	{
		LocalHessian hessian;
		assembler.assemble_hessian(args..., hessian);
		return hessian.visit([](const auto &H) -> Eigen::MatrixXd { return H; });
	}

	const io::ResourceIO &test_resources()
	{
		static const io::FileSystemIO resources(".");
		return resources;
	}

	class RecordingAssembler : public Assembler
	{
	public:
		std::string name() const override { return "RecordingAssembler"; }
		std::map<std::string, ParamFunc> parameters() const override { return {}; }
		bool is_linear() const override { return true; }

		void add_multimaterial(const int index, const json &params, const Units &, const io::ResourceIO &resources) override
		{
			indices.push_back(index);
			materials.push_back(params);
			resource_roots.push_back(resources.describe(""));
		}

		std::vector<int> indices;
		std::vector<json> materials;
		std::vector<std::string> resource_roots;
	};

	class ConfigurableNeoHookeanAutodiff : public NeoHookeanAutodiff
	{
	public:
		void set_autodiff_type(const AutodiffType type) { autodiff_type_ = type; }
	};

	class ConfigurableVolumePenalty : public VolumePenalty
	{
	public:
		void set_autodiff_type(const AutodiffType type) { autodiff_type_ = type; }
	};

	struct SyntheticNonlinearElement
	{
		ElementAssemblyValues vals;
		Eigen::MatrixXd x;
		Eigen::MatrixXd x_prev;
		QuadratureVector da;
	};

	SyntheticNonlinearElement make_synthetic_nonlinear_element(const int dim, const int n_bases)
	{
		SyntheticNonlinearElement result;
		result.vals.element_id = 0;
		result.vals.is_volume_ = dim == 3;
		result.vals.basis_values.resize(n_bases);
		result.vals.val.resize(1, dim);
		for (int d = 0; d < dim; ++d)
			result.vals.val(0, d) = 0.1 * (d + 1);
		result.vals.quadrature.points = result.vals.val;
		result.vals.quadrature.weights = Eigen::VectorXd::Ones(1);
		result.vals.det = Eigen::VectorXd::Ones(1);
		result.vals.jac_it = {Eigen::MatrixXd::Identity(dim, dim)};

		for (int i = 0; i < n_bases; ++i)
		{
			AssemblyValues &basis = result.vals.basis_values[i];
			RowVectorNd node(dim);
			for (int d = 0; d < dim; ++d)
				node(d) = 0.01 * (i + 1) * (d + 1);
			basis.global = {Local2Global(i, node, 1.0)};
			basis.val = Eigen::MatrixXd::Constant(1, 1, 1.0 / n_bases);
			basis.grad.resize(1, dim);
			for (int d = 0; d < dim; ++d)
				basis.grad(0, d) = 0.015 * (i + 1) * (d + 1) / n_bases;
			basis.grad_t_m = basis.grad;
		}

		result.x.resize(n_bases * dim, 1);
		result.x_prev.resize(n_bases * dim, 1);
		for (int i = 0; i < result.x.rows(); ++i)
		{
			result.x(i) = 0.002 * (i + 1);
			result.x_prev(i) = -0.001 * (i + 1);
		}
		result.da = QuadratureVector::Constant(1, 1.25);
		return result;
	}

	ElementBases make_synthetic_element_bases(const int dim, const int n_bases)
	{
		ElementBases bases;
		bases.bases.resize(n_bases);
		for (int i = 0; i < n_bases; ++i)
		{
			RowVectorNd node(dim);
			for (int d = 0; d < dim; ++d)
				node(d) = 0.01 * (i + 1) * (d + 1);
			bases.bases[i].init(1, i, i, node);
		}
		return bases;
	}

	void require_approx_vector(const Eigen::VectorXd &actual, const Eigen::VectorXd &expected, const double margin = 1e-8)
	{
		REQUIRE(actual.size() == expected.size());
		for (int i = 0; i < actual.size(); ++i)
			REQUIRE(actual(i) == Catch::Approx(expected(i)).margin(margin));
	}

	void require_approx_matrix(const Eigen::MatrixXd &actual, const Eigen::MatrixXd &expected, const double margin = 1e-8)
	{
		REQUIRE(actual.rows() == expected.rows());
		REQUIRE(actual.cols() == expected.cols());
		for (int i = 0; i < actual.size(); ++i)
			REQUIRE(actual(i) == Catch::Approx(expected(i)).margin(margin));
	}

	template <int N>
	DScalar1<double, Eigen::Matrix<double, N, 1>> tagged_gradient_energy(const double tag)
	{
		Eigen::Matrix<double, N, 1> gradient;
		gradient.setConstant(tag);
		return DScalar1<double, Eigen::Matrix<double, N, 1>>(tag, gradient);
	}

	template <int N>
	DScalar2<double, Eigen::Matrix<double, N, 1>, Eigen::Matrix<double, N, N>> tagged_hessian_energy(const double tag)
	{
		Eigen::Matrix<double, N, 1> gradient;
		gradient.setConstant(tag);
		Eigen::Matrix<double, N, N> hessian;
		hessian.setConstant(tag);
		return DScalar2<double, Eigen::Matrix<double, N, 1>, Eigen::Matrix<double, N, N>>(tag, gradient, hessian);
	}

	DScalar1<double, Eigen::Matrix<double, Eigen::Dynamic, 1, 0, SMALL_N, 1>> tagged_small_gradient_energy(const int n, const double tag)
	{
		Eigen::Matrix<double, Eigen::Dynamic, 1, 0, SMALL_N, 1> gradient(n);
		gradient.setConstant(tag);
		return DScalar1<double, Eigen::Matrix<double, Eigen::Dynamic, 1, 0, SMALL_N, 1>>(tag, gradient);
	}

	DScalar1<double, Eigen::Matrix<double, Eigen::Dynamic, 1, 0, BIG_N, 1>> tagged_big_gradient_energy(const int n, const double tag)
	{
		Eigen::Matrix<double, Eigen::Dynamic, 1, 0, BIG_N, 1> gradient(n);
		gradient.setConstant(tag);
		return DScalar1<double, Eigen::Matrix<double, Eigen::Dynamic, 1, 0, BIG_N, 1>>(tag, gradient);
	}

	DScalar1<double, Eigen::VectorXd> tagged_dynamic_gradient_energy(const int n, const double tag)
	{
		Eigen::VectorXd gradient = Eigen::VectorXd::Constant(n, tag);
		return DScalar1<double, Eigen::VectorXd>(tag, gradient);
	}

	DScalar2<double, Eigen::Matrix<double, Eigen::Dynamic, 1, 0, SMALL_N, 1>, Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, SMALL_N, SMALL_N>> tagged_small_hessian_energy(const int n, const double tag)
	{
		Eigen::Matrix<double, Eigen::Dynamic, 1, 0, SMALL_N, 1> gradient(n);
		gradient.setConstant(tag);
		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, SMALL_N, SMALL_N> hessian(n, n);
		hessian.setConstant(tag);
		return DScalar2<double, Eigen::Matrix<double, Eigen::Dynamic, 1, 0, SMALL_N, 1>, Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, SMALL_N, SMALL_N>>(tag, gradient, hessian);
	}

	DScalar2<double, Eigen::VectorXd, Eigen::MatrixXd> tagged_dynamic_hessian_energy(const int n, const double tag)
	{
		Eigen::VectorXd gradient = Eigen::VectorXd::Constant(n, tag);
		Eigen::MatrixXd hessian = Eigen::MatrixXd::Constant(n, n, tag);
		return DScalar2<double, Eigen::VectorXd, Eigen::MatrixXd>(tag, gradient, hessian);
	}
} // namespace

TEST_CASE("mixed assembly preserves cached values across quadrature changes", "[assembler][cache]")
{
	utils::NThread::get().set_num_threads(2);
	const int psi_order = GENERATE(1, 2);
	const int phi_order = GENERATE(1, 2);
	const bool cache_psi = GENERATE(false, true);
	const bool cache_phi = GENERATE(false, true);
	CAPTURE(psi_order, phi_order, cache_psi, cache_phi);

	const auto make_bases = [](const int order) {
		ElementBases bases = make_synthetic_element_bases(2, 1);
		bases.has_parameterization = false;
		bases.set_quadrature([order](quadrature::Quadrature &quadrature) {
			quadrature::TriQuadrature().get_quadrature(order, quadrature);
		});
		bases.set_bases_func([](const Eigen::MatrixXd &points, std::vector<AssemblyValues> &values) {
			values[0].val = (1 + points.col(0).array() + 2 * points.col(1).array()).matrix();
		});
		bases.set_grads_func([](const Eigen::MatrixXd &points, std::vector<AssemblyValues> &values) {
			values[0].grad.resize(points.rows(), 2);
			values[0].grad.col(0).setOnes();
			values[0].grad.col(1).setConstant(2);
		});
		return std::vector<ElementBases>{bases};
	};
	const auto psi_bases = make_bases(psi_order);
	const auto phi_bases = make_bases(phi_order);
	const auto &gbases = phi_bases;

	AssemblyValsCache empty_cache, psi_cache, phi_cache;
	empty_cache.init_empty();
	psi_cache.init_empty();
	phi_cache.init_empty();
	if (cache_psi)
		psi_cache.init(false, psi_bases, gbases);
	if (cache_phi)
		phi_cache.init(false, phi_bases, gbases);

	ElementAssemblyValues psi_before, phi_before;
	psi_cache.compute(0, false, psi_bases[0], gbases[0], psi_before);
	phi_cache.compute(0, false, phi_bases[0], gbases[0], phi_before);

	ThermoElasticity assembler;
	assembler.set_size(2);
	assembler.add_multimaterial(0, json{{"alpha", 0.01}, {"T0", 0.0}, {"elastic_material", {{"type", "NeoHookean"}, {"E", 100.0}, {"nu", 0.3}}}},
								Units(), test_resources());
	Eigen::MatrixXd x(3, 1);
	x << 0.01, 0.02, 0.5;
	const MixedNLAssembler::SolutionSplitter split = [](const Eigen::MatrixXd &x, Eigen::MatrixXd &phi, Eigen::MatrixXd &psi) {
		phi = x.topRows(2);
		psi = x.bottomRows(1);
	};

	const double expected_energy = assembler.assemble_energy(false, 1, 1, psi_bases, phi_bases, gbases, empty_cache, empty_cache, 0, 0, x, Eigen::MatrixXd(), split);
	const double energy = assembler.assemble_energy(false, 1, 1, psi_bases, phi_bases, gbases, psi_cache, phi_cache, 0, 0, x, Eigen::MatrixXd(), split);
	REQUIRE(energy == Catch::Approx(expected_energy).margin(1e-12));
	const Eigen::VectorXd energies = assembler.assemble_energy_per_element(false, 1, 1, psi_bases, phi_bases, gbases, psi_cache, phi_cache, 0, 0, x, Eigen::MatrixXd(), split);
	REQUIRE(energies(0) == Catch::Approx(expected_energy).margin(1e-12));

	Eigen::MatrixXd expected_gradient, gradient;
	assembler.assemble_gradient(false, 1, 1, psi_bases, phi_bases, gbases, empty_cache, empty_cache, 0, 0, x, Eigen::MatrixXd(), split, expected_gradient);
	assembler.assemble_gradient(false, 1, 1, psi_bases, phi_bases, gbases, psi_cache, phi_cache, 0, 0, x, Eigen::MatrixXd(), split, gradient);
	require_approx_matrix(gradient, expected_gradient, 1e-12);

	SparseMatrixCache expected_matrix_cache, matrix_cache;
	StiffnessMatrix expected_hessian, hessian;
	assembler.assemble_hessian(false, 1, 1, false, psi_bases, phi_bases, gbases, empty_cache, empty_cache, 0, 0, x, Eigen::MatrixXd(), split, expected_matrix_cache, expected_hessian);
	assembler.assemble_hessian(false, 1, 1, false, psi_bases, phi_bases, gbases, psi_cache, phi_cache, 0, 0, x, Eigen::MatrixXd(), split, matrix_cache, hessian);
	require_approx_matrix(Eigen::MatrixXd(hessian), Eigen::MatrixXd(expected_hessian), 1e-12);

	if (cache_psi)
	{
		require_approx_matrix(psi_cache.cached_values(0).quadrature.points, psi_before.quadrature.points, 0);
		require_approx_matrix(psi_cache.cached_values(0).basis_values[0].val, psi_before.basis_values[0].val, 0);
	}
	if (cache_phi)
	{
		require_approx_matrix(phi_cache.cached_values(0).quadrature.points, phi_before.quadrature.points, 0);
		require_approx_matrix(phi_cache.cached_values(0).basis_values[0].val, phi_before.basis_values[0].val, 0);
	}
}

TEST_CASE("mixed nonlinear assembly can reuse the pattern when zeros appear and disappear", "[assembler][cache]")
{
	utils::NThread::get().set_num_threads(2);
	// The gradient of the only basis is along x: the temperature acts on the y component only after a shear.
	ElementBases element = make_synthetic_element_bases(2, 1);
	element.has_parameterization = false;
	element.set_quadrature([](quadrature::Quadrature &quadrature) { quadrature::TriQuadrature().get_quadrature(2, quadrature); });
	element.set_bases_func([](const Eigen::MatrixXd &points, std::vector<AssemblyValues> &values) {
		values[0].val = (1 + points.col(0).array()).matrix();
	});
	element.set_grads_func([](const Eigen::MatrixXd &points, std::vector<AssemblyValues> &values) {
		values[0].grad.setZero(points.rows(), 2);
		values[0].grad.col(0).setOnes();
	});
	const std::vector<ElementBases> bases{element};
	AssemblyValsCache cache;
	cache.init_empty();

	ThermoElasticity assembler;
	assembler.set_size(2);
	assembler.add_multimaterial(0, json{{"alpha", 0.01}, {"T0", 0.0}, {"elastic_material", {{"type", "NeoHookean"}, {"E", 100.0}, {"nu", 0.3}}}},
								Units(), test_resources());
	const MixedNLAssembler::SolutionSplitter split = [](const Eigen::MatrixXd &x, Eigen::MatrixXd &phi, Eigen::MatrixXd &psi) {
		phi = x.topRows(2);
		psi = x.bottomRows(1);
	};
	const auto hessian = [&](const Eigen::Vector3d &x, SparseMatrixCache &matrix_cache) {
		StiffnessMatrix result;
		assembler.assemble_hessian(false, 1, 1, false, bases, bases, bases, cache, cache, 0, 0, x, Eigen::MatrixXd(), split, matrix_cache, result);
		return Eigen::MatrixXd(result);
	};

	const Eigen::Vector3d rest(0, 0, 0), deformed(0.1, 0.2, 0.5);
	SparseMatrixCache reused;
	for (const Eigen::Vector3d &x : {rest, deformed, rest})
	{
		SparseMatrixCache fresh;
		require_approx_matrix(hessian(x, reused), hessian(x, fresh), 1e-12);
	}
	SparseMatrixCache fresh;
	CHECK(hessian(rest, reused)(1, 2) == 0);
	CHECK(std::abs(hessian(deformed, fresh)(1, 2)) > 1e-3);
}

TEST_CASE("cached nonlinear assembly handles mixed global mappings", "[assembler][cache]")
{
	const int geometry_dim = GENERATE(2, 3);
	const bool scalar = GENERATE(false, true);
	const bool cache_values = GENERATE(false, true);
	const int threads = GENERATE(1, 2);
	CAPTURE(geometry_dim, scalar, cache_values, threads);
	utils::NThread::get().set_num_threads(threads);
	constexpr int n_global_bases = 40;
	const std::vector<int> basis_counts = {
		geometry_dim + 1, geometry_dim + 2, geometry_dim + 1, geometry_dim + 1,
		geometry_dim == 3 ? 35 : 15, geometry_dim + 1, geometry_dim + 1};
	std::vector<ElementBases> bases;
	for (int e = 0; e < basis_counts.size(); ++e)
	{
		const int nb = basis_counts[e];
		ElementBases element = make_synthetic_element_bases(geometry_dim, nb);
		element.has_parameterization = false;
		for (int i = 0; i < nb; ++i)
			element.bases[i].global()[0].index = (e + i) % n_global_bases;
		element.set_quadrature([geometry_dim](quadrature::Quadrature &q) {
			q.points = Eigen::MatrixXd::Constant(1, geometry_dim, 0.1);
			q.weights = Eigen::VectorXd::Constant(1, 1.25);
		});
		element.set_bases_func([nb](const Eigen::MatrixXd &points, std::vector<AssemblyValues> &values) {
			for (auto &value : values)
				value.val = Eigen::MatrixXd::Constant(points.rows(), 1, 1.0 / nb);
		});
		element.set_grads_func([geometry_dim](const Eigen::MatrixXd &points, std::vector<AssemblyValues> &values) {
			for (int i = 0; i < values.size(); ++i)
			{
				values[i].grad.resize(points.rows(), geometry_dim);
				for (int d = 0; d < geometry_dim; ++d)
					values[i].grad.col(d).setConstant(0.02 * std::sin((i + 1) * (d + 1)));
			}
		});
		bases.push_back(std::move(element));
	}
	bases[2].bases[0].global()[0].val = 0.5;
	bases[3].bases[0].global()[0].val = 0.25;
	bases[3].bases[0].global().emplace_back(n_global_bases - 1, RowVectorNd::Zero(geometry_dim), 0.75);
	bases[5].bases.back().global()[0].index = bases[5].bases.front().global()[0].index;
	bases[6].bases[0].global().clear();

	AssemblyValsCache cache;
	if (cache_values)
		cache.init(geometry_dim == 3, bases, bases);
	else
		cache.init_empty();
	NeoHookeanElasticity neo;
	neo.set_size(geometry_dim);
	neo.add_multimaterial(0, {{"E", 12.0}, {"nu", 0.23}}, Units(), test_resources());
	Laplacian laplacian;
	laplacian.set_size(1);
	const NLAssembler &assembler = scalar ? static_cast<const NLAssembler &>(laplacian) : static_cast<const NLAssembler &>(neo);
	const int dim = assembler.size();
	const Eigen::MatrixXd x = Eigen::VectorXd::LinSpaced(n_global_bases * dim, -0.001, 0.001);
	Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(x.rows(), x.rows());
	for (int e = 0; e < bases.size(); ++e)
	{
		ElementAssemblyValues vals;
		cache.compute(e, geometry_dim == 3, bases[e], bases[e], vals);
		REQUIRE(vals.has_single_unit_mapping() == (e != 2 && e != 3 && e != 6));
		const QuadratureVector da = vals.det.array() * vals.quadrature.weights.array();
		const Eigen::MatrixXd local = assemble_local_hessian(assembler, NonLinearAssemblerData(vals, 0, 0, x, x, da));
		for (int i = 0; i < vals.basis_values.size(); ++i)
			for (int j = 0; j < vals.basis_values.size(); ++j)
				for (const auto &row : vals.basis_values[i].global)
					for (const auto &col : vals.basis_values[j].global)
						for (int n = 0; n < dim; ++n)
							for (int m = 0; m < dim; ++m)
								expected(row.index * dim + m, col.index * dim + n) += local(i * dim + m, j * dim + n) * row.val * col.val;
	}
	SparseMatrixCache matrix_cache;
	StiffnessMatrix hessian;
	for (int pass = 0; pass < 3; ++pass)
	{
		CAPTURE(pass);
		assembler.assemble_hessian(geometry_dim == 3, n_global_bases, false,
								   bases, bases, cache, 0, 0, x, x, matrix_cache, hessian);
		require_approx_matrix(Eigen::MatrixXd(hessian), expected, 1e-10);
	}

	if (cache_values)
	{
		bases[0].bases[0].global()[0].val = 0.5;
		cache.update(0, geometry_dim == 3, bases[0], bases[0]);
		REQUIRE_FALSE(cache.cached_values(0).has_single_unit_mapping());
		bases[0].bases[0].global()[0].val = 1.0;
		cache.update(0, geometry_dim == 3, bases[0], bases[0]);
		REQUIRE(cache.cached_values(0).has_single_unit_mapping());
	}
}

TEST_CASE("hessian_lin", "[assembler]")
{
	const std::string path = POLYFEM_DATA_DIR;
	json in_args = json({});
	in_args["geometry"] = {};
	in_args["geometry"]["mesh"] = path + "/plane_hole.obj";
	in_args["geometry"]["surface_selection"] = 7;
	// in_args["geometry"]["mesh"] = path + "/circle2.msh";
	// in_args["force_linear_geometry"] = true;

	in_args["preset_problem"] = {};
	in_args["preset_problem"]["type"] = "ElasticExact";

	in_args["materials"] = {};
	in_args["materials"]["type"] = "LinearElasticity";
	in_args["materials"]["E"] = 1e5;
	in_args["materials"]["nu"] = 0.3;

	State state;
	state.init_logger("", spdlog::level::err, spdlog::level::off, false);
	state.init(in_args, true);
	state.load_mesh();

	// state.compute_mesh_stats();
	test::VarFormTestAccess::prepare(*state.variational_formulation);

	SparseMatrixCache mat_cache;
	StiffnessMatrix hessian, stiffness;
	varform::VarForm &form = *state.variational_formulation;
	const test::VarFormDebugData debug = test::VarFormTestAccess::debug_data(form);
	REQUIRE(debug.assembler != nullptr);
	REQUIRE(debug.mesh != nullptr);
	REQUIRE(debug.bases != nullptr);
	REQUIRE(debug.geometry_bases != nullptr);
	AssemblyValsCache ass_vals_cache;
	const bool cache_values = GENERATE(false, true);
	if (cache_values)
		ass_vals_cache.init(debug.mesh->is_volume(), *debug.bases, *debug.geometry_bases);
	else
		ass_vals_cache.init_empty();
	Eigen::MatrixXd disp(debug.n_bases * debug.mesh->dimension(), 1);
	disp.setZero();

	REQUIRE(test::VarFormTestAccess::build_stiffness_mat(form, stiffness));

	for (int rand = 0; rand < 10; ++rand)
	{
		debug.assembler->assemble_hessian(
			debug.mesh->is_volume(), debug.n_bases, false,
			*debug.bases, *debug.geometry_bases, ass_vals_cache, 0, 0, disp, Eigen::MatrixXd(), mat_cache, hessian);

		const StiffnessMatrix tmp = stiffness - hessian;
		const auto val = Catch::Approx(0).margin(1e-8);

		for (int k = 0; k < tmp.outerSize(); ++k)
		{
			for (StiffnessMatrix::InnerIterator it(tmp, k); it; ++it)
			{
				REQUIRE(it.value() == val);
			}
		}

		disp.setRandom();
	}
}

TEST_CASE("hessian_hooke", "[assembler]")
{
	const std::string path = POLYFEM_DATA_DIR;
	json in_args = json({});
	in_args["geometry"] = {};
	in_args["geometry"]["mesh"] = path + "/plane_hole.obj";
	in_args["geometry"]["surface_selection"] = 7;
	// in_args["geometry"]["mesh"] = path + "/circle2.msh";
	// in_args["force_linear_geometry"] = true;

	in_args["preset_problem"] = {};
	in_args["preset_problem"]["type"] = "ElasticExact";

	in_args["materials"] = {};
	in_args["materials"]["type"] = "HookeLinearElasticity";
	in_args["materials"]["E"] = 1e5;
	in_args["materials"]["nu"] = 0.3;

	State state;
	state.init_logger("", spdlog::level::err, spdlog::level::off, false);
	state.init(in_args, true);
	state.load_mesh();

	// state.compute_mesh_stats();
	test::VarFormTestAccess::prepare(*state.variational_formulation);

	SparseMatrixCache mat_cache;
	StiffnessMatrix hessian, stiffness;
	varform::VarForm &form = *state.variational_formulation;
	const test::VarFormDebugData debug = test::VarFormTestAccess::debug_data(form);
	REQUIRE(debug.assembler != nullptr);
	REQUIRE(debug.mesh != nullptr);
	REQUIRE(debug.bases != nullptr);
	REQUIRE(debug.geometry_bases != nullptr);
	AssemblyValsCache ass_vals_cache;
	const bool cache_values = GENERATE(false, true);
	if (cache_values)
		ass_vals_cache.init(debug.mesh->is_volume(), *debug.bases, *debug.geometry_bases);
	else
		ass_vals_cache.init_empty();
	Eigen::MatrixXd disp(debug.n_bases * debug.mesh->dimension(), 1);
	disp.setZero();

	REQUIRE(test::VarFormTestAccess::build_stiffness_mat(form, stiffness));

	for (int rand = 0; rand < 10; ++rand)
	{
		debug.assembler->assemble_hessian(
			debug.mesh->is_volume(), debug.n_bases, false,
			*debug.bases, *debug.geometry_bases, ass_vals_cache, 0, 0, disp, Eigen::MatrixXd(), mat_cache, hessian);

		const StiffnessMatrix tmp = stiffness - hessian;
		const auto val = Catch::Approx(0).margin(1e-8);

		for (int k = 0; k < tmp.outerSize(); ++k)
		{
			for (StiffnessMatrix::InnerIterator it(tmp, k); it; ++it)
			{
				REQUIRE(it.value() == val);
			}
		}

		disp.setRandom();
	}
}

TEST_CASE("generic_elastic_assembler", "[assembler]")
{

	const std::string path = POLYFEM_DATA_DIR;
	json in_args = json({});
	in_args["geometry"] = {};
	in_args["geometry"]["mesh"] = path + "/plane_hole.obj";
	in_args["geometry"]["surface_selection"] = 7;
	// in_args["geometry"]["mesh"] = path + "/circle2.msh";
	// in_args["force_linear_geometry"] = true;

	in_args["preset_problem"] = {};
	in_args["preset_problem"]["type"] = "ElasticExact";

	in_args["materials"] = {};
	in_args["materials"]["type"] = "LinearElasticity";
	in_args["materials"]["E"] = 1e5;
	in_args["materials"]["nu"] = 0.3;

	State state;
	state.init_logger("", spdlog::level::err, spdlog::level::off, false);
	state.init(in_args, true);
	state.load_mesh();

	// state.compute_mesh_stats();
	test::VarFormTestAccess::prepare(*state.variational_formulation);

	NeoHookeanAutodiff autodiff;
	NeoHookeanElasticity real;

	autodiff.set_size(2);
	real.set_size(2);

	Units units;
	units.init(state.args["units"]);
	const test::VarFormDebugData debug = test::VarFormTestAccess::debug_data(*state.variational_formulation);
	REQUIRE(debug.mesh != nullptr);
	REQUIRE(debug.bases != nullptr);
	REQUIRE(debug.geometry_bases != nullptr);

	autodiff.add_multimaterial(0, in_args["materials"], units, test_resources());
	real.add_multimaterial(0, in_args["materials"], units, test_resources());

	const int el_id = 0;
	const auto &bs = (*debug.bases)[el_id];
	const auto &gbs = (*debug.geometry_bases)[el_id];
	Eigen::MatrixXd local_pts;
	Eigen::MatrixXi f;
	regular_2d_grid(10, true, local_pts, f);

	Eigen::MatrixXd displacement(debug.n_bases, 1);

	ElementAssemblyValues vals;
	vals.compute(el_id, debug.mesh->is_volume(), bs, gbs);

	const auto &quadrature = vals.quadrature;
	const QuadratureVector da = vals.det.array() * quadrature.weights.array();

	for (int rand = 0; rand < 10; ++rand)
	{
		displacement.setRandom();

		// value
		{
			const NonLinearAssemblerData data(vals, 0, 0, displacement, displacement, da);

			const double ea = autodiff.compute_energy(data);
			const double e = real.compute_energy(data);

			if (std::isnan(e))
				REQUIRE(std::isnan(ea));
			else
				REQUIRE(ea == Catch::Approx(e).margin(1e-12));
		}

		// grad
		{
			const NonLinearAssemblerData data(vals, 0, 0, displacement, displacement, da);

			const Eigen::VectorXd grada = autodiff.assemble_gradient(data);
			const Eigen::VectorXd grad = real.assemble_gradient(data);

			for (int i = 0; i < grada.size(); ++i)
			{
				if (std::isnan(grad(i)))
					REQUIRE(std::isnan(grada(i)));
				else
					REQUIRE(grada(i) == Catch::Approx(grad(i)).margin(1e-12));
			}
		}

		// hessian
		{
			const NonLinearAssemblerData data(vals, 0, 0, displacement, displacement, da);

			const Eigen::MatrixXd hessiana = assemble_local_hessian(autodiff, data);
			const Eigen::MatrixXd hessian = assemble_local_hessian(real, data);

			for (int i = 0; i < hessiana.size(); ++i)
			{
				if (std::isnan(hessian(i)))
					REQUIRE(std::isnan(hessiana(i)));
				else
					REQUIRE(hessiana(i) == Catch::Approx(hessian(i)).margin(1e-12));
			}
		}

		// F stress
		{
			Eigen::MatrixXd stressa, stress;
			autodiff.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::F, stressa);
			real.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::F, stress);

			for (int i = 0; i < stressa.size(); ++i)
			{
				if (std::isnan(stress(i)))
					REQUIRE(std::isnan(stressa(i)));
				else
					REQUIRE(stressa(i) == Catch::Approx(stress(i)).margin(1e-12));
			}
		}

		// cauchy stress
		{
			Eigen::MatrixXd stressa, stress;
			autodiff.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::CAUCHY, stressa);
			real.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::CAUCHY, stress);

			for (int i = 0; i < stressa.size(); ++i)
			{
				if (std::isnan(stress(i)))
					REQUIRE(std::isnan(stressa(i)));
				else
					REQUIRE(stressa(i) == Catch::Approx(stress(i)).margin(1e-12));
			}
		}

		// pk1 stress
		{
			Eigen::MatrixXd stressa, stress;
			autodiff.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::PK1, stressa);
			real.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::PK1, stress);

			for (int i = 0; i < stressa.size(); ++i)
			{
				if (std::isnan(stress(i)))
					REQUIRE(std::isnan(stressa(i)));
				else
					REQUIRE(stressa(i) == Catch::Approx(stress(i)).margin(1e-12));
			}
		}

		// pk2 stress
		{
			Eigen::MatrixXd stressa, stress;
			autodiff.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::PK2, stressa);
			real.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::PK2, stress);

			for (int i = 0; i < stressa.size(); ++i)
			{
				if (std::isnan(stress(i)))
					REQUIRE(std::isnan(stressa(i)));
				else
					REQUIRE(stressa(i) == Catch::Approx(stress(i)).margin(1e-12));
			}
		}
	}
}

namespace
{
	// Build a State on plane_hole.obj (2D): mesh + P1 bases only; material type irrelevant.
	std::shared_ptr<State> make_state_2d()
	{
		const std::string path = POLYFEM_DATA_DIR;
		json in_args = json({});
		in_args["geometry"]["mesh"] = path + "/plane_hole.obj";
		in_args["geometry"]["surface_selection"] = 7;
		in_args["materials"]["type"] = "NeoHookean";
		in_args["materials"]["E"] = 1e5;
		in_args["materials"]["nu"] = 0.3;
		// Time block avoids the "Static problem needs Dirichlet nodes" check
		in_args["time"]["dt"] = 0.001;
		in_args["time"]["tend"] = 1.0;

		auto state = std::make_shared<State>();
		state->init_logger("", spdlog::level::err, spdlog::level::off, false);
		state->init(in_args, true);
		state->load_mesh();
		test::VarFormTestAccess::prepare(*state->variational_formulation);
		return state;
	}

	// Set up a SumModel combining NeoHookean and InversionBarrier, both with E=1e5, nu=0.3.
	// This is the composable replacement for the old ModifiedNeoHookeanElasticity.
	std::shared_ptr<SumModel> make_modified_assembler(const Units &units)
	{
		auto a = std::make_shared<SumModel>();
		a->set_size(2);
		json mat;
		mat["type"] = "MaterialSum";
		mat["models"] = json::array();
		json neo_mat;
		neo_mat["type"] = "NeoHookean";
		neo_mat["E"] = 1e5;
		neo_mat["nu"] = 0.3;
		mat["models"].push_back(neo_mat);
		json barrier_mat;
		barrier_mat["type"] = "InversionBarrier";
		barrier_mat["E"] = 1e5;
		barrier_mat["nu"] = 0.3;
		mat["models"].push_back(barrier_mat);
		a->add_multimaterial(0, mat, units, test_resources());
		return a;
	}
} // namespace

// Gradient consistency: compare analytic gradient against central-difference of energy.
TEST_CASE("AMIPS absolute mode", "[assembler][amips]")
{
	const std::string path = POLYFEM_DATA_DIR;
	json in_args = json({});
	in_args["geometry"] = {};
	in_args["geometry"]["mesh"] = path + "/plane_hole.obj";
	in_args["geometry"]["surface_selection"] = 7;
	in_args["materials"] = {};
	in_args["materials"]["type"] = "AMIPS";
	in_args["materials"]["normalized"] = true;
	const int discr_order = GENERATE(1, 2);
	in_args["space"]["discr_order"] = discr_order;

	State state;
	state.init_logger("", spdlog::level::err, spdlog::level::off, false);
	state.init(in_args, true);
	state.load_mesh();
	test::VarFormTestAccess::prepare(*state.variational_formulation);
	const test::VarFormDebugData debug = test::VarFormTestAccess::debug_data(*state.variational_formulation);

	Units units;
	units.init(state.args["units"]);

	// The mode is a material parameter: element 0 measures distortion from its rest shape, element 1 from the regular element.
	const RowVectorNd origin = RowVectorNd::Zero(2);
	AMIPSEnergy amips;
	amips.set_size(2);
	amips.add_multimaterial(0, R"({"use_rest_pose": true, "weight": 1, "power": 1.0, "normalized": false})"_json, units, test_resources());
	amips.add_multimaterial(1, R"({"use_rest_pose": false, "weight": 1, "power": 1.0, "normalized": false})"_json, units, test_resources());
	REQUIRE(amips.real_def_grad(origin, 0, 0));
	REQUIRE(!amips.real_def_grad(origin, 0, 1));

	// An expression selects the mode per point: rest pose where x > 1.
	AMIPSEnergy amips_expr;
	amips_expr.set_size(2);
	amips_expr.add_multimaterial(0, R"json({"use_rest_pose": "if(x-1, 1, 0)", "weight": 1, "power": 1.0, "normalized": false})json"_json, units, test_resources());
	RowVectorNd right(2);
	right << 2, 0;
	REQUIRE(amips_expr.real_def_grad(right, 0, 0));
	REQUIRE(!amips_expr.real_def_grad(origin, 0, 0));

	Eigen::MatrixXd displacement(2 * debug.n_bases, 1);
	displacement.setRandom();
	displacement *= 1e-3;

	const int el_id = 1;
	const auto &bs = (*debug.bases)[el_id];
	const auto &gbs = (*debug.geometry_bases)[el_id];
	ElementAssemblyValues vals;
	vals.compute(el_id, false, bs, gbs);
	const QuadratureVector da = vals.det.array() * vals.quadrature.weights.array();
	const NonLinearAssemblerData data(vals, 0, 0, displacement, displacement, da);

	if (discr_order > 1)
	{
		// A per-element AMIPS is defined only on straight simplices with linear displacement.
		REQUIRE_THROWS(amips.compute_energy(data));
		return;
	}

	// The energy is the element's AMIPS against the regular element, with no rest-volume factor.
	Eigen::Matrix2d G;
	for (int k = 0; k < 2; ++k)
	{
		const auto &g0 = vals.basis_values[0].global[0];
		const auto &gk = vals.basis_values[k + 1].global[0];
		for (int d = 0; d < 2; ++d)
			G(d, k) = (gk.node(d) + displacement(gk.index * 2 + d)) - (g0.node(d) + displacement(g0.index * 2 + d));
	}
	Eigen::Matrix2d S;
	S << 1, 0.5, 0, std::sqrt(3) / 2;
	const Eigen::Matrix2d J = G * S.inverse();
	REQUIRE(amips.compute_energy(data) == Catch::Approx((J.transpose() * J).trace() / J.determinant()).epsilon(1e-12));

	// Gradient and Hessian match central differences.
	const Eigen::VectorXd grad = amips.assemble_gradient(data);
	const Eigen::MatrixXd hess = assemble_local_hessian(amips, data);
	const double h = 1e-7;
	for (int a = 0; a < 3; ++a)
	{
		for (int d = 0; d < 2; ++d)
		{
			const int i = vals.basis_values[a].global[0].index * 2 + d;
			Eigen::MatrixXd xp = displacement, xm = displacement;
			xp(i) += h;
			xm(i) -= h;
			const NonLinearAssemblerData dp(vals, 0, 0, xp, xp, da);
			const NonLinearAssemblerData dm(vals, 0, 0, xm, xm, da);

			const double fd_grad = (amips.compute_energy(dp) - amips.compute_energy(dm)) / (2 * h);
			REQUIRE(grad(a * 2 + d) == Catch::Approx(fd_grad).epsilon(1e-5).margin(1e-6 * grad.cwiseAbs().maxCoeff()));

			const Eigen::VectorXd fd_hess = (amips.assemble_gradient(dp) - amips.assemble_gradient(dm)) / (2 * h);
			for (int k = 0; k < fd_hess.size(); ++k)
				REQUIRE(hess(k, a * 2 + d) == Catch::Approx(fd_hess(k)).epsilon(1e-5).margin(1e-6 * hess.cwiseAbs().maxCoeff()));
		}
	}

	// The autodiff-stress path agrees with the closed-form one.
	struct StressAutodiffAMIPS : public AMIPSEnergy
	{
		StressAutodiffAMIPS() { autodiff_type_ = AutodiffType::STRESS; }
	};
	StressAutodiffAMIPS amips_ad;
	amips_ad.set_size(2);
	amips_ad.add_multimaterial(0, R"({"use_rest_pose": true, "weight": 1, "power": 1.0, "normalized": false})"_json, units, test_resources());
	amips_ad.add_multimaterial(1, R"({"use_rest_pose": false, "weight": 1, "power": 1.0, "normalized": false})"_json, units, test_resources());
	REQUIRE((amips_ad.assemble_gradient(data) - grad).norm() <= 1e-10 * grad.norm());
	REQUIRE((assemble_local_hessian(amips_ad, data) - hess).norm() <= 1e-10 * hess.norm());

	// Absolute mode has no stress: the stress output is NaN, the deformation gradient is not.
	Eigen::MatrixXd local_pts(1, 2);
	local_pts << 1. / 3, 1. / 3;
	Eigen::MatrixXd stress, def_grad;
	amips.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::CAUCHY, stress);
	amips.compute_stress_tensor(OutputData(0, el_id, bs, gbs, local_pts, displacement), ElasticityTensorType::F, def_grad);
	REQUIRE(stress.array().isNaN().all());
	REQUIRE(def_grad.allFinite());
}

TEST_CASE("AMIPS arbitrary power", "[assembler][amips][amips_power]")
{
	const int dim = GENERATE(2, 3);
	const bool use_rest_pose = GENERATE(false, true);
	const int sample = GENERATE(0, 1, 2);
	const double power = GENERATE(-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0);
	const bool normalized = GENERATE(false, true);
	const double normalization = normalized ? dim : 1;
	CAPTURE(dim, use_rest_pose, sample, power, normalized);

	using Matrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3>;
	const RowVectorNd p = RowVectorNd::Zero(dim);
	AMIPSEnergy powered;
	powered.set_size(dim);
	Units units;
	powered.add_multimaterial(0, json{{"use_rest_pose", use_rest_pose}, {"weight", 1.7}, {"power", power}, {"normalized", normalized}}, units, test_resources());
	const auto gradient = [&](const Matrix &F) { return powered.gradient(p, 0, 0, F); };
	const auto hessian = [&](const Matrix &F) { return powered.hessian(p, 0, 0, F); };

	// Columns are the edges of a unit regular simplex.
	Matrix reference = Matrix::Identity(dim, dim);
	if (!use_rest_pose)
	{
		reference(0, 1) = 0.5;
		reference(1, 1) = std::sqrt(3.) / 2;
		if (dim == 3)
		{
			reference(0, 2) = 0.5;
			reference(1, 2) = 0.5 / std::sqrt(3.);
			reference(2, 2) = std::sqrt(2. / 3.);
		}
	}
	const auto energy = [&](Matrix F) { return powered.elastic_energy(p, 0, 0, F); };

	Matrix deformation = Matrix::Identity(dim, dim);
	if (sample != 0)
	{
		deformation(0, 0) = 1.2;
		deformation(1, 1) = 0.8;
		deformation(0, 1) = 0.3;
		deformation(1, 0) = -0.1;
		if (dim == 3)
		{
			deformation(2, 2) = 1.1;
			deformation(0, 2) = -0.2;
			deformation(2, 1) = 0.15;
		}
		if (sample == 2)
			deformation *= 0.6;
	}
	const Matrix F = deformation * reference;
	REQUIRE(F.determinant() > 0);
	const Matrix grad = gradient(F);
	const Eigen::MatrixXd hess = hessian(F);
	REQUIRE(grad.allFinite());
	REQUIRE(hess.allFinite());
	require_approx_matrix(hess, hess.transpose(), 1e-10);

	// Compare with the chain rule applied to the unweighted power-one energy.
	AMIPSEnergy original;
	original.set_size(dim);
	original.add_multimaterial(0, json{{"use_rest_pose", use_rest_pose}, {"weight", 1}, {"power", 1.0}, {"normalized", false}}, units, test_resources());
	Matrix original_F = F; // elastic_energy applies the reference transform in place.
	const double original_energy = original.elastic_energy(p, 0, 0, original_F);
	const Matrix original_grad = original.gradient(p, 0, 0, F);
	const Eigen::MatrixXd original_hess = original.hessian(p, 0, 0, F);
	Eigen::VectorXd original_grad_flat(dim * dim);
	for (int i = 0; i < dim; ++i)
		for (int j = 0; j < dim; ++j)
			original_grad_flat(i * dim + j) = original_grad(i, j);

	// Include a non-unit weight to verify it is applied after exponentiation.
	REQUIRE(energy(F) == Catch::Approx(1.7 * std::pow(original_energy / normalization, power)).margin(1e-10));
	const double scale = 1.7 * std::pow(normalization, -power);
	require_approx_matrix(grad, scale * power * std::pow(original_energy, power - 1) * original_grad, 1e-10);
	require_approx_matrix(hess,
						  scale * (power * (power - 1) * std::pow(original_energy, power - 2) * original_grad_flat * original_grad_flat.transpose() + power * std::pow(original_energy, power - 1) * original_hess), 1e-9);
	if (sample == 0)
	{
		REQUIRE(energy(F) == Catch::Approx(1.7 * std::pow(dim / normalization, power)));
		REQUIRE(grad.norm() < 1e-10);
	}

	const double step = 1e-6;
	const double gradient_margin = 1e-7 * std::max(1.0, energy(F));
	for (int i = 0; i < dim; ++i)
		for (int j = 0; j < dim; ++j)
		{
			CAPTURE(i, j);
			Matrix plus = F, minus = F;
			plus(i, j) += step;
			minus(i, j) -= step;
			REQUIRE(grad(i, j) == Catch::Approx((energy(plus) - energy(minus)) / (2 * step)).margin(gradient_margin));
			const Matrix fd_hess = (gradient(plus) - gradient(minus)) / (2 * step);
			// The generator flattens F in row-major order, unlike Eigen's default storage.
			for (int k = 0; k < dim; ++k)
				for (int l = 0; l < dim; ++l)
					REQUIRE(hess(k * dim + l, i * dim + j) == Catch::Approx(fd_hess(k, l)).margin(1e-6));
		}
}

TEST_CASE("modified-neohookean-gradient", "[assembler]")
{
	auto state = make_state_2d();
	const test::VarFormDebugData debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
	Units units;
	units.init(state->args["units"]);
	auto assembler = make_modified_assembler(units);

	const int dim = 2;
	const int el_id = 0;
	const auto &bs = (*debug.bases)[el_id];
	ElementAssemblyValues vals;
	vals.compute(el_id, false, bs, bs);
	const QuadratureVector da = vals.det.array() * vals.quadrature.weights.array();
	const int n_local = static_cast<int>(vals.basis_values.size());

	// Correct global DOF vector size
	Eigen::MatrixXd x0(debug.n_bases * dim, 1);
	const double eps = 1e-7;

	for (int trial = 0; trial < 5; ++trial)
	{
		x0.setRandom();
		x0 /= 20.0; // keep J > 0 in all trials

		const Eigen::VectorXd grad = assembler->assemble_gradient(NonLinearAssemblerData(vals, 0, 0, x0, x0, da));

		for (int i = 0; i < n_local; ++i)
		{
			REQUIRE(vals.basis_values[i].global.size() == 1);
			const int g = vals.basis_values[i].global[0].index;
			for (int d = 0; d < dim; ++d)
			{
				Eigen::MatrixXd xp = x0, xm = x0;
				xp(g * dim + d) += eps;
				xm(g * dim + d) -= eps;
				const double ep = assembler->compute_energy(NonLinearAssemblerData(vals, 0, 0, xp, xp, da));
				const double em = assembler->compute_energy(NonLinearAssemblerData(vals, 0, 0, xm, xm, da));
				REQUIRE(grad(i * dim + d) == Catch::Approx((ep - em) / (2.0 * eps)).margin(1e-5));
			}
		}
	}
}

// Hessian consistency: compare analytic hessian against central-difference of gradient.
TEST_CASE("modified-neohookean-hessian", "[assembler]")
{
	auto state = make_state_2d();
	const test::VarFormDebugData debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
	Units units;
	units.init(state->args["units"]);
	auto assembler = make_modified_assembler(units);

	const int dim = 2;
	const int el_id = 0;
	const auto &bs = (*debug.bases)[el_id];
	ElementAssemblyValues vals;
	vals.compute(el_id, false, bs, bs);
	const QuadratureVector da = vals.det.array() * vals.quadrature.weights.array();
	const int n_local = static_cast<int>(vals.basis_values.size());

	Eigen::MatrixXd x0(debug.n_bases * dim, 1);
	const double eps = 1e-5;

	for (int trial = 0; trial < 3; ++trial)
	{
		x0.setRandom();
		x0 /= 20.0;

		const Eigen::MatrixXd hess = assemble_local_hessian(*assembler, NonLinearAssemblerData(vals, 0, 0, x0, x0, da));

		for (int i = 0; i < n_local; ++i)
		{
			const int g = vals.basis_values[i].global[0].index;
			for (int di = 0; di < dim; ++di)
			{
				Eigen::MatrixXd xp = x0, xm = x0;
				xp(g * dim + di) += eps;
				xm(g * dim + di) -= eps;
				const Eigen::VectorXd gp = assembler->assemble_gradient(NonLinearAssemblerData(vals, 0, 0, xp, xp, da));
				const Eigen::VectorXd gm = assembler->assemble_gradient(NonLinearAssemblerData(vals, 0, 0, xm, xm, da));
				const Eigen::VectorXd fd_col = (gp - gm) / (2.0 * eps);

				for (int j = 0; j < n_local; ++j)
				{
					for (int dj = 0; dj < dim; ++dj)
						REQUIRE(hess(j * dim + dj, i * dim + di) == Catch::Approx(fd_col(j * dim + dj)).margin(1e-4));
				}
			}
		}
	}
}

// Barrier is zero when J >= 0.5: at zero displacement, energy == NeoHookean energy.
TEST_CASE("modified-neohookean-barrier-zero", "[assembler]")
{
	auto state = make_state_2d();
	const test::VarFormDebugData debug = test::VarFormTestAccess::debug_data(*state->variational_formulation);
	Units units;
	units.init(state->args["units"]);
	auto modified = make_modified_assembler(units);

	NeoHookeanElasticity neo;
	neo.set_size(2);
	json mat;
	mat["type"] = "NeoHookean";
	mat["E"] = 1e5;
	mat["nu"] = 0.3;
	neo.add_multimaterial(0, mat, units, test_resources());

	const int el_id = 0;
	const auto &bs = (*debug.bases)[el_id];
	ElementAssemblyValues vals;
	vals.compute(el_id, false, bs, bs);
	const QuadratureVector da = vals.det.array() * vals.quadrature.weights.array();

	// At zero displacement J = 1 >> 0.5 → barrier = 0 → energies match
	const Eigen::MatrixXd x_zero = Eigen::MatrixXd::Zero(debug.n_bases * 2, 1);
	const NonLinearAssemblerData data(vals, 0, 0, x_zero, x_zero, da);

	REQUIRE(modified->compute_energy(data) == Catch::Approx(neo.compute_energy(data)).margin(1e-14));

	const Eigen::VectorXd g_mod = modified->assemble_gradient(data);
	const Eigen::VectorXd g_neo = neo.assemble_gradient(data);
	for (int i = 0; i < g_mod.size(); ++i)
		REQUIRE(g_mod(i) == Catch::Approx(g_neo(i)).margin(1e-14));
}

// Barrier activates below J=0.5: at large compression e_mod > e_neo.
TEST_CASE("modified-neohookean-barrier-active", "[assembler]")
{
	// Single known triangle: vertices at (0,0),(1,0),(0,1). DOFs are 0,1,2.
	Eigen::MatrixXd V(3, 2);
	V << 0, 0,
		1, 0,
		0, 1;
	Eigen::MatrixXi F(1, 3);
	F << 0, 1, 2;

	json in_args;
	in_args["geometry"][0]["mesh"] = "";
	in_args["materials"]["type"] = "NeoHookean";
	in_args["materials"]["E"] = 1e5;
	in_args["materials"]["nu"] = 0.3;
	in_args["time"]["dt"] = 0.001;
	in_args["time"]["tend"] = 1.0;

	State state;
	state.init_logger("", spdlog::level::err, spdlog::level::off, false);
	state.init(in_args, false);
	state.set_mesh(V, F);
	test::VarFormTestAccess::prepare(*state.variational_formulation);

	const auto debug = test::VarFormTestAccess::debug_data(*state.variational_formulation);
	Units units;
	units.init(state.args["units"]);

	auto modified = make_modified_assembler(units);
	NeoHookeanElasticity neo;
	neo.set_size(2);
	json mat;
	mat["type"] = "NeoHookean";
	mat["E"] = 1e5;
	mat["nu"] = 0.3;
	neo.add_multimaterial(0, mat, units, test_resources());

	const auto &bs = (*debug.bases)[0];
	ElementAssemblyValues vals;
	vals.compute(0, false, bs, bs);
	const QuadratureVector da = vals.det.array() * vals.quadrature.weights.array();

	// u = (s-1)*V, packed as [u0x,u0y, u1x,u1y, u2x,u2y].
	// DOFs 0,1,2 correspond directly to triangle vertices 0,1,2.
	auto make_x = [&](double s) {
		Eigen::MatrixXd x = Eigen::MatrixXd::Zero(6, 1);
		for (int i = 0; i < 3; ++i)
		{
			x(i * 2) = (s - 1.0) * V(i, 0);
			x(i * 2 + 1) = (s - 1.0) * V(i, 1);
		}
		return x;
	};

	// Zero displacement: barrier inactive, energies equal.
	{
		const auto x = make_x(1.0);
		const NonLinearAssemblerData data(vals, 0, 0, x, x, da);
		REQUIRE(modified->compute_energy(data) == Catch::Approx(neo.compute_energy(data)).margin(1e-14));
	}

	// s=0.9: J=0.81 > 0.5, barrier inactive, energies equal.
	{
		const auto x = make_x(0.9);
		const NonLinearAssemblerData data(vals, 0, 0, x, x, da);
		REQUIRE(modified->compute_energy(data) == Catch::Approx(neo.compute_energy(data)).margin(1e-10));
	}

	// s=0.6: J=0.36 < 0.5, barrier active, e_mod > e_neo.
	{
		const auto x = make_x(0.6);
		const NonLinearAssemblerData data(vals, 0, 0, x, x, da);
		REQUIRE(std::isfinite(modified->compute_energy(data)));
		REQUIRE(modified->compute_energy(data) > neo.compute_energy(data));
	}
}

TEST_CASE("local Hessian storage switches and reuses buffers", "[assembler][local_hessian]")
{
	LocalHessian hessian;
	REQUIRE(hessian.rows() == 0);
	REQUIRE(hessian.cols() == 0);

	const auto is_inline = [&]() {
		return hessian.visit([](const auto &H) {
			return std::decay_t<decltype(H)>::MaxRowsAtCompileTime != Eigen::Dynamic;
		});
	};
	const auto data_pointer = [&]() {
		return std::as_const(hessian).visit([](const auto &H) -> const double * { return H.data(); });
	};

	hessian.resize(LocalHessian::SmallDofs, LocalHessian::SmallDofs);
	REQUIRE(is_inline());
	const double *inline_data = data_pointer();
	hessian.assign(Eigen::MatrixXd::Identity(12, 12));
	REQUIRE(data_pointer() == inline_data);
	REQUIRE(std::as_const(hessian).visit([](const auto &H) { return H.isIdentity(); }));

	// A P4 tetrahedron has 35 nodes and 105 displacement DOFs.
	hessian.resize(105, 105);
	REQUIRE_FALSE(is_inline());
	const double *dynamic_data = data_pointer();
	REQUIRE(hessian.rows() == 105);
	REQUIRE(hessian.cols() == 105);

	hessian.resize(12, 12);
	REQUIRE(is_inline());
	REQUIRE(data_pointer() == inline_data);
	hessian.resize(105, 105);
	REQUIRE(data_pointer() == dynamic_data);

	// Mixed-space blocks may be rectangular, with only one dimension over the bound.
	for (const auto &[rows, cols] : std::vector<std::pair<int, int>>{{12, 105}, {105, 12}})
	{
		hessian.resize(rows, cols);
		REQUIRE_FALSE(is_inline());
		REQUIRE(hessian.rows() == rows);
		REQUIRE(hessian.cols() == cols);
		hessian.visit([](auto &H) { H.setConstant(2.0); });
		REQUIRE(std::as_const(hessian).visit([](const auto &H) { return H.sum(); }) == 2.0 * rows * cols);
	}
}

TEST_CASE("local Hessian assembly reuses storage across element orders", "[assembler][elasticity][local_hessian]")
{
	NeoHookeanElasticity assembler;
	assembler.set_size(3);
	assembler.add_multimaterial(0, {{"E", 12.0}, {"nu", 0.23}}, Units(), test_resources());
	LocalHessian hessian;
	const double *large_buffer = nullptr;
	for (const int n_bases : {4, 35, 4, 35})
	{
		CAPTURE(n_bases);
		const SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(3, n_bases);
		const NonLinearAssemblerData data(fixture.vals, 0.2, 0.01, fixture.x, fixture.x_prev, fixture.da);
		hessian.visit([](auto &H) { H.setConstant(std::numeric_limits<double>::quiet_NaN()); });
		assembler.assemble_hessian(data, hessian);
		REQUIRE(hessian.rows() == 3 * n_bases);
		REQUIRE(hessian.cols() == 3 * n_bases);
		REQUIRE(std::as_const(hessian).visit([](const auto &H) { return H.allFinite(); }));

		const Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(fixture.x.size(), -0.2, 0.3);
		const double eps = 1e-6;
		const Eigen::MatrixXd plus = fixture.x + eps * direction;
		const Eigen::MatrixXd minus = fixture.x - eps * direction;
		const Eigen::VectorXd difference = (assembler.assemble_gradient(NonLinearAssemblerData(fixture.vals, 0.2, 0.01, plus, fixture.x_prev, fixture.da))
											- assembler.assemble_gradient(NonLinearAssemblerData(fixture.vals, 0.2, 0.01, minus, fixture.x_prev, fixture.da)))
										   / (2 * eps);
		const Eigen::VectorXd product = hessian.visit([&](const auto &H) -> Eigen::VectorXd { return H * direction; });
		require_approx_vector(product, difference, 1e-7);

		if (n_bases == 35)
		{
			const double *buffer = std::as_const(hessian).visit([](const auto &H) -> const double * { return H.data(); });
			if (large_buffer)
				REQUIRE(buffer == large_buffer);
			large_buffer = buffer;
		}
	}
}

TEST_CASE("neo hookean spatial material parameters", "[assembler][elasticity]")
{
	const int dim = GENERATE(2, 3);
	const SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(dim, dim + 1);
	const NonLinearAssemblerData data(fixture.vals, 0.2, 0.01, fixture.x, fixture.x_prev, fixture.da);
	NeoHookeanElasticity fast;
	ConfigurableNeoHookeanAutodiff reference;
	fast.set_size(dim);
	reference.set_size(dim);
	reference.set_autodiff_type(AutodiffType::FULL);
	const json material = {{"E", "12 + x + 2*y + 3*z + t"}, {"nu", "0.2 + 0.01*x"}};
	fast.add_multimaterial(0, material, Units(), test_resources());
	reference.add_multimaterial(0, material, Units(), test_resources());
	REQUIRE(fast.compute_energy(data) == Catch::Approx(reference.compute_energy(data)).margin(1e-10));
	require_approx_vector(fast.assemble_gradient(data), reference.assemble_gradient(data), 1e-8);
	require_approx_matrix(assemble_local_hessian(fast, data), assemble_local_hessian(reference, data), 1e-7);
}

void check_neo_hookean_synthetic_nonlinear_branch(const int dim, const int n_bases)
{
	CAPTURE(dim);
	CAPTURE(n_bases);

	Units units;
	NeoHookeanElasticity fast;
	ConfigurableNeoHookeanAutodiff full;
	ConfigurableNeoHookeanAutodiff stress;
	fast.set_size(dim);
	full.set_size(dim);
	stress.set_size(dim);
	full.set_autodiff_type(AutodiffType::FULL);
	stress.set_autodiff_type(AutodiffType::STRESS);

	const json material = {{"E", 12.0}, {"nu", 0.23}};
	fast.add_multimaterial(0, material, units, test_resources());
	full.add_multimaterial(0, material, units, test_resources());
	stress.add_multimaterial(0, material, units, test_resources());

	const SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(dim, n_bases);
	const NonLinearAssemblerData data(fixture.vals, 0.2, 0.01, fixture.x, fixture.x_prev, fixture.da);

	REQUIRE(fast.compute_energy(data) == Catch::Approx(full.compute_energy(data)).margin(1e-10));
	require_approx_vector(fast.assemble_gradient(data), full.assemble_gradient(data), 1e-8);
	require_approx_vector(stress.assemble_gradient(data), full.assemble_gradient(data), 1e-8);

	const Eigen::MatrixXd fast_hessian = assemble_local_hessian(fast, data);
	REQUIRE(fast_hessian.rows() == dim * n_bases);
	REQUIRE(fast_hessian.cols() == dim * n_bases);
	REQUIRE(fast_hessian.allFinite());

	if (dim * n_bases < 60)
	{
		const Eigen::MatrixXd full_hessian = assemble_local_hessian(full, data);
		require_approx_matrix(fast_hessian, full_hessian, 1e-7);
		require_approx_matrix(assemble_local_hessian(stress, data), full_hessian, 1e-7);
	}
	else
	{
		require_approx_matrix(fast_hessian, fast_hessian.transpose(), 1e-10);
	}
}

void check_generic_elastic_autodiff_mode(const int dim, const int n_bases)
{
	CAPTURE(dim);
	CAPTURE(n_bases);

	Units units;
	ConfigurableVolumePenalty full;
	ConfigurableVolumePenalty stress;
	ConfigurableVolumePenalty no_ad;
	full.set_size(dim);
	stress.set_size(dim);
	no_ad.set_size(dim);
	full.set_autodiff_type(AutodiffType::FULL);
	stress.set_autodiff_type(AutodiffType::STRESS);
	no_ad.set_autodiff_type(AutodiffType::NONE);

	const json material = {{"k", 3.0}};
	full.add_multimaterial(0, material, units, test_resources());
	stress.add_multimaterial(0, material, units, test_resources());
	no_ad.add_multimaterial(0, material, units, test_resources());

	const SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(dim, n_bases);
	const NonLinearAssemblerData data(fixture.vals, 0.2, 0.01, fixture.x, fixture.x_prev, fixture.da);

	REQUIRE(stress.compute_energy(data) == Catch::Approx(full.compute_energy(data)).margin(1e-12));
	REQUIRE(no_ad.compute_energy(data) == Catch::Approx(full.compute_energy(data)).margin(1e-12));
	require_approx_vector(stress.assemble_gradient(data), full.assemble_gradient(data), 1e-9);
	require_approx_vector(no_ad.assemble_gradient(data), full.assemble_gradient(data), 1e-9);
	const Eigen::MatrixXd full_hessian = assemble_local_hessian(full, data);
	require_approx_matrix(assemble_local_hessian(stress, data), full_hessian, 1e-8);
	require_approx_matrix(assemble_local_hessian(no_ad, data), full_hessian, 1e-8);
}

#define POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE(DIM, N_BASES)                                                          \
	TEST_CASE("neo hookean synthetic nonlinear branches " #DIM "d " #N_BASES " bases", "[assembler][elasticity]") \
	{                                                                                                             \
		check_neo_hookean_synthetic_nonlinear_branch(DIM, N_BASES);                                               \
	}

POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE(2, 3)
POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE(2, 6)
POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE(2, 10)
POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE(2, 5)
POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE(3, 4)
POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE(3, 10)
POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE(3, 20)
POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE(3, 5)

#undef POLYFEM_NEO_HOOKEAN_SYNTHETIC_CASE

TEST_CASE("neo hookean basis-block Hessian contraction", "[assembler][elasticity]")
{
	const int dim = GENERATE(2, 3);
	const std::vector<int> basis_counts = dim == 2 ? std::vector<int>{3, 6, 10, 5, 15} : std::vector<int>{4, 10, 20, 5, 35};
	for (const int n_bases : basis_counts)
	{
		CAPTURE(dim, n_bases);
		SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(dim, n_bases);
		constexpr int n_pts = 3;
		fixture.vals.val.resize(n_pts, dim);
		fixture.vals.jac_it.resize(n_pts);
		fixture.vals.det.resize(n_pts);
		fixture.vals.quadrature.weights.resize(n_pts);
		fixture.da.resize(n_pts);
		for (int p = 0; p < n_pts; ++p)
		{
			Eigen::MatrixXd jac_it = Eigen::MatrixXd::Identity(dim, dim);
			for (int r = 0; r < dim; ++r)
			{
				fixture.vals.val(p, r) = 0.1 * (p + 1) * (r + 1);
				for (int c = 0; c < dim; ++c)
					jac_it(r, c) += 0.03 * (p + 1) * (r + 1) / (c + 1);
			}
			fixture.vals.jac_it[p] = jac_it;
			fixture.vals.det(p) = 1.0 / jac_it.determinant();
			fixture.vals.quadrature.weights(p) = 0.2 * (p + 1);
			fixture.da(p) = fixture.vals.det(p) * fixture.vals.quadrature.weights(p);
		}
		fixture.vals.quadrature.points = fixture.vals.val;
		for (int i = 0; i < n_bases; ++i)
		{
			auto &basis = fixture.vals.basis_values[i];
			basis.val = Eigen::MatrixXd::Constant(n_pts, 1, 1.0 / n_bases);
			basis.grad.resize(n_pts, dim);
			basis.grad_t_m.resize(n_pts, dim);
			for (int p = 0; p < n_pts; ++p)
			{
				for (int d = 0; d < dim; ++d)
					basis.grad(p, d) = 0.15 * std::sin(1.7 * (i + 1) * (d + 1) + 0.6 * p);
				basis.grad_t_m.row(p) = basis.grad.row(p) * fixture.vals.jac_it[p];
			}
		}
		for (int i = 0; i < fixture.x.rows(); ++i)
			fixture.x(i) = 0.1 * std::sin(0.7 * (i + 1));

		Units units;
		NeoHookeanElasticity fast;
		ConfigurableNeoHookeanAutodiff reference;
		fast.set_size(dim);
		reference.set_size(dim);
		reference.set_autodiff_type(AutodiffType::STRESS);
		const json material = {{"E", 12.0}, {"nu", 0.23}};
		fast.add_multimaterial(0, material, units, test_resources());
		reference.add_multimaterial(0, material, units, test_resources());
		const NonLinearAssemblerData data(fixture.vals, 0.2, 0.01, fixture.x, fixture.x_prev, fixture.da);
		const Eigen::MatrixXd hessian = assemble_local_hessian(fast, data);
		require_approx_matrix(hessian, assemble_local_hessian(reference, data), 1e-9);
		require_approx_matrix(hessian, hessian.transpose(), 1e-12);
	}
}

#define POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE(DIM, N_BASES)                                             \
	TEST_CASE("generic elastic autodiff modes " #DIM "d " #N_BASES " bases", "[assembler][elasticity]") \
	{                                                                                                   \
		check_generic_elastic_autodiff_mode(DIM, N_BASES);                                              \
	}

POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE(2, 3)
POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE(2, 6)
POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE(2, 10)

TEST_CASE("Navier-Stokes Newton and Picard operators", "[assembler][navier_stokes]")
{
	constexpr int dim = 2;
	constexpr int n_bases = 3;
	NavierStokesVelocity assembler;
	assembler.set_size(dim);

	const SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(dim, n_bases);
	const auto convection_residual = [&](const Eigen::VectorXd &x) {
		const Eigen::MatrixXd x_matrix = x;
		const NonLinearAssemblerData data(
			fixture.vals, 0.2, 0.01, x_matrix, fixture.x_prev, fixture.da);
		assembler.set_picard(true);
		return (assemble_local_hessian(assembler, data) * x).eval();
	};

	const Eigen::VectorXd x = fixture.x;
	const NonLinearAssemblerData data(
		fixture.vals, 0.2, 0.01, fixture.x, fixture.x_prev, fixture.da);
	assembler.set_picard(false);
	const Eigen::MatrixXd newton = assemble_local_hessian(assembler, data);
	assembler.set_picard(true);
	const Eigen::MatrixXd picard = assemble_local_hessian(assembler, data);

	Eigen::MatrixXd finite_difference(newton.rows(), newton.cols());
	const double eps = 1e-7;
	for (int j = 0; j < x.size(); ++j)
	{
		Eigen::VectorXd plus = x;
		Eigen::VectorXd minus = x;
		plus(j) += eps;
		minus(j) -= eps;
		finite_difference.col(j) =
			(convection_residual(plus) - convection_residual(minus)) / (2 * eps);
	}

	require_approx_matrix(newton, finite_difference, 1e-8);
	REQUIRE((newton - picard).norm() > 1e-10);
	require_approx_vector(picard * x, convection_residual(x), 1e-12);
}

TEST_CASE("ALE Navier-Stokes local Jacobian blocks", "[assembler][navier_stokes][ale]")
{
	constexpr int dim = 2;
	constexpr int n_bases = 3;
	const SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(dim, n_bases);

	NavierStokesFSIVelocity velocity;
	NavierStokesFSIMixed mixed;
	NavierStokesFSIInertia inertia;
	for (MultiSpacesNLAssembler *assembler : std::vector<MultiSpacesNLAssembler *>{&velocity, &mixed, &inertia})
	{
		assembler->set_size(dim);
		assembler->add_multimaterial(
			0,
			{{"viscosity", "0.7 + 0.2*x - 0.1*y"}, {"rho", "1.3 - 0.1*x + 0.05*y"}},
			Units(), test_resources());
	}
	const NavierStokesFSIAssemblerData::BodyForceEvaluator body_force = [](
																			const int, const Eigen::MatrixXd &points, const double time, Eigen::MatrixXd &values) {
		values.resize(points.rows(), points.cols());
		values.col(0) = points.col(0).array().square() + time;
		values.col(1) = points.col(0).array() - 0.5 * points.col(1).array();
	};

	std::array<Eigen::VectorXd, 3> x = {{fixture.x.col(0),
										 Eigen::VectorXd::LinSpaced(n_bases, 0.01, 0.03),
										 Eigen::VectorXd::LinSpaced(n_bases * dim, -0.02, 0.025)}};
	std::array<Eigen::VectorXd, 3> x_prev = {{fixture.x_prev.col(0),
											  Eigen::VectorXd::Zero(n_bases),
											  Eigen::VectorXd::Zero(n_bases * dim)}};
	Eigen::VectorXd velocity_tilde = 0.8 * x[0];
	Eigen::VectorXd mesh_velocity = 0.4 * x[2];

	const auto make_data = [&](const bool picard) {
		NavierStokesFSIAssemblerData::Values vals = {
			std::cref(fixture.vals), std::cref(fixture.vals), std::cref(fixture.vals)};
		NavierStokesFSIAssemblerData::Coefficients current = {
			std::cref(x[0]), std::cref(x[1]), std::cref(x[2])};
		NavierStokesFSIAssemblerData::Coefficients previous = {
			std::cref(x_prev[0]), std::cref(x_prev[1]), std::cref(x_prev[2])};
		return NavierStokesFSIAssemblerData(
			std::move(vals), std::move(current), std::move(previous),
			0.2, 0.1, fixture.da, velocity_tilde, mesh_velocity,
			0.4, 0.1, true, picard, body_force);
	};
	const auto residual = [&]() {
		const auto data = make_data(false);
		return (velocity.assemble_gradient(data) + mixed.assemble_gradient(data) + inertia.assemble_gradient(data)).eval();
	};

	const auto data = make_data(false);
	for (const int row : {0, 1})
		for (const int col : {0, 1, 2})
		{
			CAPTURE(row, col);
			Eigen::MatrixXd jacobian = assemble_local_hessian(velocity, data, row, col)
									   + assemble_local_hessian(mixed, data, row, col)
									   + assemble_local_hessian(inertia, data, row, col);
			const int row_offset = row == 0 ? 0 : n_bases * dim;
			const int row_size = row == 0 ? n_bases * dim : n_bases;
			Eigen::MatrixXd finite_difference(row_size, x[col].size());
			for (int j = 0; j < x[col].size(); ++j)
			{
				const double h = 1e-7;
				x[col](j) += h;
				if (col == 2)
					mesh_velocity(j) += 0.4 * h;
				const Eigen::VectorXd plus = residual();
				x[col](j) -= 2 * h;
				if (col == 2)
					mesh_velocity(j) -= 0.8 * h;
				const Eigen::VectorXd minus = residual();
				x[col](j) += h;
				if (col == 2)
					mesh_velocity(j) += 0.4 * h;
				finite_difference.col(j) = (plus.segment(row_offset, row_size) - minus.segment(row_offset, row_size)) / (2 * h);
			}
			require_approx_matrix(jacobian, finite_difference, col == 2 ? 2e-7 : 1e-8);
		}

	const auto picard_data = make_data(true);
	const Eigen::MatrixXd full = assemble_local_hessian(velocity, data, 0, 0);
	const Eigen::MatrixXd picard = assemble_local_hessian(velocity, picard_data, 0, 0);
	REQUIRE((full - picard).norm() > 1e-10);
}

TEST_CASE("the viscous stress of ALE Navier-Stokes is the viscosity times the velocity gradient", "[assembler][navier_stokes][ale]")
{
	constexpr int dim = 2;
	constexpr int n_bases = 3;
	const double viscosity = 0.7;

	// Linear basis functions on the triangle (0, 0), (1, 0), (0, 1)
	SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(dim, n_bases);
	Eigen::Matrix<double, n_bases, dim> gradients;
	gradients << -1, -1, 1, 0, 0, 1;
	for (int i = 0; i < n_bases; ++i)
		fixture.vals.basis_values[i].grad = fixture.vals.basis_values[i].grad_t_m = gradients.row(i);

	// The rigid rotation v = (-y, x): the symmetric gradient is zero, the gradient is not.
	Eigen::Matrix2d grad_v;
	grad_v << 0, -1, 1, 0;
	Eigen::VectorXd rotation(n_bases * dim);
	rotation << 0, 0, 0, 1, -1, 0;

	NavierStokesFSIVelocity assembler;
	assembler.set_size(dim);
	assembler.add_multimaterial(0, {{"viscosity", viscosity}, {"rho", 1.0}}, Units(), test_resources());

	const Eigen::VectorXd pressure = Eigen::VectorXd::Zero(n_bases);
	const Eigen::VectorXd zero = Eigen::VectorXd::Zero(n_bases * dim);
	// The mesh moves with the fluid, so that there is no convection.
	const NavierStokesFSIAssemblerData data(
		{std::cref(fixture.vals), std::cref(fixture.vals), std::cref(fixture.vals)},
		{std::cref(rotation), std::cref(pressure), std::cref(zero)},
		{std::cref(zero), std::cref(pressure), std::cref(zero)},
		0, 1, fixture.da, zero, rotation, 0, 1, false, false);

	Eigen::VectorXd expected(n_bases * dim);
	for (int i = 0; i < n_bases; ++i)
		expected.segment(i * dim, dim) = fixture.da(0) * viscosity * grad_v * gradients.row(i).transpose();
	require_approx_vector(assembler.assemble_gradient(data).head(n_bases * dim), expected, 1e-12);
}

TEST_CASE("ALE identity mapping reproduces Navier-Stokes", "[assembler][navier_stokes][ale]")
{
	constexpr int dim = 2;
	constexpr int n_bases = 3;
	const SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(dim, n_bases);
	const int velocity_size = n_bases * dim;

	NavierStokesFSIVelocity ale_velocity;
	NavierStokesFSIMixed ale_mixed;
	ale_velocity.set_size(dim);
	ale_mixed.set_size(dim);
	ale_velocity.add_multimaterial(0, {{"viscosity", 0.7}, {"rho", 1.0}}, Units(), test_resources());

	std::array<Eigen::VectorXd, 3> x = {{fixture.x.col(0),
										 Eigen::VectorXd::LinSpaced(n_bases, -0.03, 0.02),
										 Eigen::VectorXd::Zero(velocity_size)}};
	std::array<Eigen::VectorXd, 3> previous = {{Eigen::VectorXd::Zero(velocity_size),
												Eigen::VectorXd::Zero(n_bases),
												Eigen::VectorXd::Zero(velocity_size)}};
	NavierStokesFSIAssemblerData::Values values = {
		std::cref(fixture.vals), std::cref(fixture.vals), std::cref(fixture.vals)};
	NavierStokesFSIAssemblerData::Coefficients coefficients = {
		std::cref(x[0]), std::cref(x[1]), std::cref(x[2])};
	NavierStokesFSIAssemblerData::Coefficients previous_coefficients = {
		std::cref(previous[0]), std::cref(previous[1]), std::cref(previous[2])};
	const NavierStokesFSIAssemblerData data(
		std::move(values), std::move(coefficients), std::move(previous_coefficients),
		0.2, 0.1, fixture.da, previous[0], previous[2], 0, 1, false, false);

	StokesVelocity stokes;
	NavierStokesVelocity navier_stokes;
	StokesMixed stokes_mixed;
	stokes.set_size(dim);
	navier_stokes.set_size(dim);
	stokes_mixed.set_size(dim);
	stokes.add_multimaterial(0, {{"viscosity", 0.7}}, Units(), test_resources());

	Eigen::MatrixXd stiffness = Eigen::MatrixXd::Zero(velocity_size, velocity_size);
	for (int i = 0; i < n_bases; ++i)
		for (int j = 0; j < n_bases; ++j)
		{
			const LinearAssemblerData linear_data(fixture.vals, 0.2, i, j, fixture.da);
			const auto local = stokes.assemble(linear_data);
			stiffness.block(i * dim, j * dim, dim, dim) =
				Eigen::Map<const Eigen::MatrixXd>(local.data(), dim, dim);
		}
	const NonLinearAssemblerData nonlinear_data(
		fixture.vals, 0.2, 0.1, fixture.x, fixture.x_prev, fixture.da);
	navier_stokes.set_picard(true);
	const Eigen::VectorXd expected_velocity =
		(stiffness + assemble_local_hessian(navier_stokes, nonlinear_data)) * x[0];
	const Eigen::VectorXd actual_velocity =
		ale_velocity.assemble_gradient(data).head(velocity_size);
	require_approx_vector(actual_velocity, expected_velocity, 1e-12);

	Eigen::MatrixXd coupling = Eigen::MatrixXd::Zero(velocity_size, n_bases);
	for (int i = 0; i < n_bases; ++i)
		for (int j = 0; j < n_bases; ++j)
		{
			const MixedAssemblerData mixed_data(fixture.vals, fixture.vals, 0.2, i, j, fixture.da);
			coupling.block(j * dim, i, dim, 1) = stokes_mixed.assemble(mixed_data);
		}
	Eigen::VectorXd expected_mixed(velocity_size + n_bases);
	expected_mixed << coupling * x[1], coupling.transpose() * x[0];
	const Eigen::VectorXd actual_mixed =
		ale_mixed.assemble_gradient(data).head(velocity_size + n_bases);
	require_approx_vector(actual_mixed, expected_mixed, 1e-12);
}
POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE(2, 5)
POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE(3, 4)
POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE(3, 10)
POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE(3, 20)
POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE(3, 5)

#undef POLYFEM_GENERIC_ELASTIC_AUTODIFF_CASE

TEST_CASE("generic elastic stress product operations", "[assembler][elasticity]")
{
	ConfigurableVolumePenalty assembler;
	assembler.set_size(3);
	assembler.set_autodiff_type(AutodiffType::STRESS);
	Units units;
	assembler.add_multimaterial(0, {{"k", 3.0}}, units, test_resources());

	Eigen::MatrixXd grad_u(3, 3);
	grad_u << 0.03, 0.01, 0.00,
		-0.02, 0.02, 0.01,
		0.00, -0.01, 0.04;
	Eigen::MatrixXd local_pt(1, 3);
	local_pt << 0.1, 0.2, 0.3;
	Eigen::MatrixXd global_pt(1, 3);
	global_pt << 0.4, 0.5, 0.6;
	const OptAssemblerData opt_data(0.2, 0.01, 0, local_pt, global_pt, grad_u);

	Eigen::MatrixXd stress;
	Eigen::MatrixXd mat_result;
	assembler.compute_stress_grad_multiply_mat(opt_data, Eigen::Matrix3d::Identity(), stress, mat_result);
	REQUIRE(stress.rows() == 3);
	REQUIRE(stress.cols() == 3);
	REQUIRE(mat_result.rows() == 3);
	REQUIRE(mat_result.cols() == 3);

	Eigen::MatrixXd stress_again;
	Eigen::MatrixXd stress_result;
	assembler.compute_stress_grad_multiply_stress(opt_data, stress_again, stress_result);
	require_approx_matrix(stress_again, stress, 1e-12);

	Eigen::MatrixXd expected_stress_result_stress;
	Eigen::MatrixXd expected_stress_result;
	assembler.compute_stress_grad_multiply_mat(opt_data, stress, expected_stress_result_stress, expected_stress_result);
	require_approx_matrix(expected_stress_result_stress, stress, 1e-12);
	require_approx_matrix(stress_result, expected_stress_result, 1e-12);

	const Eigen::RowVector3d row_vect(1, 2, 3);
	Eigen::MatrixXd row_stress;
	Eigen::MatrixXd row_result;
	assembler.compute_stress_grad_multiply_vect(opt_data, row_vect, row_stress, row_result);
	REQUIRE(row_result.rows() == 9);
	REQUIRE(row_result.cols() == 3);
	require_approx_matrix(row_stress, stress, 1e-12);

	const Eigen::Vector3d col_vect(1, -1, 2);
	Eigen::MatrixXd col_stress;
	Eigen::MatrixXd col_result;
	assembler.compute_stress_grad_multiply_vect(opt_data, col_vect, col_stress, col_result);
	REQUIRE(col_result.rows() == 9);
	REQUIRE(col_result.cols() == 3);
	require_approx_matrix(col_stress, stress, 1e-12);
}

TEST_CASE("elasticity utilities conversions stresses and dispatch", "[assembler][elasticity]")
{
	for (const bool is_volume : {false, true})
	{
		const double E = 12.0;
		const double nu = 0.23;
		const double lambda = convert_to_lambda(is_volume, E, nu);
		const double mu = convert_to_mu(E, nu);

		REQUIRE(convert_to_E(is_volume, lambda, mu) == Catch::Approx(E).margin(1e-12));
		REQUIRE(convert_to_nu(is_volume, lambda, mu) == Catch::Approx(nu).margin(1e-12));

		const double eps = 1e-6;
		Eigen::Matrix2d numeric_d_lame;
		numeric_d_lame(0, 0) = (convert_to_lambda(is_volume, E + eps, nu) - convert_to_lambda(is_volume, E - eps, nu)) / (2 * eps);
		numeric_d_lame(0, 1) = (convert_to_lambda(is_volume, E, nu + eps) - convert_to_lambda(is_volume, E, nu - eps)) / (2 * eps);
		numeric_d_lame(1, 0) = (convert_to_mu(E + eps, nu) - convert_to_mu(E - eps, nu)) / (2 * eps);
		numeric_d_lame(1, 1) = (convert_to_mu(E, nu + eps) - convert_to_mu(E, nu - eps)) / (2 * eps);
		require_approx_matrix(d_lambda_mu_d_E_nu(is_volume, E, nu), numeric_d_lame, 1e-6);

		Eigen::Matrix2d numeric_d_young;
		numeric_d_young(0, 0) = (convert_to_E(is_volume, lambda + eps, mu) - convert_to_E(is_volume, lambda - eps, mu)) / (2 * eps);
		numeric_d_young(0, 1) = (convert_to_E(is_volume, lambda, mu + eps) - convert_to_E(is_volume, lambda, mu - eps)) / (2 * eps);
		numeric_d_young(1, 0) = (convert_to_nu(is_volume, lambda + eps, mu) - convert_to_nu(is_volume, lambda - eps, mu)) / (2 * eps);
		numeric_d_young(1, 1) = (convert_to_nu(is_volume, lambda, mu + eps) - convert_to_nu(is_volume, lambda, mu - eps)) / (2 * eps);
		require_approx_matrix(d_E_nu_d_lambda_mu(is_volume, lambda, mu), numeric_d_young, 1e-6);
	}

	Eigen::Matrix2d stress2;
	stress2 << 2.0, 0.5,
		0.25, 3.0;
	const double expected_vm2 = std::sqrt(std::fabs(stress2(0, 0) * stress2(0, 0) - stress2(0, 0) * stress2(1, 1) + stress2(1, 1) * stress2(1, 1) + 3.0 * stress2(0, 1) * stress2(1, 0)));
	REQUIRE(von_mises_stress_for_stress_tensor(stress2) == Catch::Approx(expected_vm2).margin(1e-12));

	Eigen::Matrix3d stress3;
	stress3 << 2.0, 0.5, -0.25,
		0.5, 3.0, 0.75,
		-0.25, 0.75, 4.0;
	double expected_vm3 = 0.5 * std::pow(stress3(0, 0) - stress3(1, 1), 2) + 3.0 * stress3(0, 1) * stress3(1, 0);
	expected_vm3 += 0.5 * std::pow(stress3(2, 2) - stress3(1, 1), 2) + 3.0 * stress3(2, 1) * stress3(2, 1);
	expected_vm3 += 0.5 * std::pow(stress3(2, 2) - stress3(0, 0), 2) + 3.0 * stress3(2, 0) * stress3(2, 0);
	REQUIRE(von_mises_stress_for_stress_tensor(stress3) == Catch::Approx(std::sqrt(std::fabs(expected_vm3))).margin(1e-12));

	Eigen::Matrix3d F;
	F << 1.2, 0.1, 0.0,
		0.0, 0.9, 0.2,
		0.1, 0.0, 1.1;
	require_approx_matrix(pk1_from_cauchy(stress3, F), F.determinant() * stress3 * F.inverse().transpose(), 1e-12);
	require_approx_matrix(pk2_from_cauchy(stress3, F), F.determinant() * F.inverse() * stress3 * F.inverse().transpose(), 1e-12);

	Eigen::Matrix3d nan_F = F;
	nan_F(0, 0) = std::numeric_limits<double>::quiet_NaN();
	REQUIRE(std::isnan(pk1_from_cauchy(stress3, nan_F)(0, 0)));
	REQUIRE(std::isnan(pk2_from_cauchy(stress3, nan_F)(0, 0)));

	Eigen::Matrix3d nan_stress = stress3;
	nan_stress(0, 0) = std::numeric_limits<double>::quiet_NaN();
	require_approx_matrix(pk1_from_cauchy(nan_stress, F), F, 1e-12);
	require_approx_matrix(pk2_from_cauchy(nan_stress, F), F, 1e-12);

	const SyntheticNonlinearElement fixture = make_synthetic_nonlinear_element(3, 4);
	const Eigen::MatrixXd local_pts = fixture.vals.quadrature.points;
	Eigen::MatrixXd expected_grad = Eigen::MatrixXd::Zero(3, 3);
	for (std::size_t j = 0; j < fixture.vals.basis_values.size(); ++j)
	{
		const auto &basis = fixture.vals.basis_values[j];
		for (int d = 0; d < 3; ++d)
			for (const auto &g : basis.global)
				expected_grad.row(d) += g.val * basis.grad.row(0) * fixture.x(g.index * 3 + d);
	}

	Eigen::MatrixXd displacement_grad = Eigen::MatrixXd::Zero(3, 3);
	compute_diplacement_grad(3, fixture.vals, local_pts, 0, fixture.x, displacement_grad);
	require_approx_matrix(displacement_grad, expected_grad, 1e-12);

	const ElementBases bases = make_synthetic_element_bases(3, 4);
	displacement_grad.setZero();
	compute_diplacement_grad(3, bases, fixture.vals, local_pts, 0, fixture.x, displacement_grad);
	require_approx_matrix(displacement_grad, expected_grad, 1e-12);

	const NonLinearAssemblerData data(fixture.vals, 0.2, 0.01, fixture.x, fixture.x_prev, fixture.da);
	const auto g6 = [](const NonLinearAssemblerData &) { return tagged_gradient_energy<6>(6); };
	const auto g8 = [](const NonLinearAssemblerData &) { return tagged_gradient_energy<8>(8); };
	const auto g12 = [](const NonLinearAssemblerData &) { return tagged_gradient_energy<12>(12); };
	const auto g18 = [](const NonLinearAssemblerData &) { return tagged_gradient_energy<18>(18); };
	const auto g24 = [](const NonLinearAssemblerData &) { return tagged_gradient_energy<24>(24); };
	const auto g30 = [](const NonLinearAssemblerData &) { return tagged_gradient_energy<30>(30); };
	const auto g60 = [](const NonLinearAssemblerData &) { return tagged_gradient_energy<60>(60); };
	const auto g81 = [](const NonLinearAssemblerData &) { return tagged_gradient_energy<81>(81); };
	const auto gN = [](const NonLinearAssemblerData &) { return tagged_small_gradient_energy(7, 7); };
	const auto gBigN = [](const NonLinearAssemblerData &) { return tagged_big_gradient_energy(SMALL_N + 2, 101); };
	const auto gn = [](const NonLinearAssemblerData &) { return tagged_dynamic_gradient_energy(5, 202); };

	for (const auto &[product, tag] : std::vector<std::pair<int, double>>{{6, 6}, {8, 8}, {12, 12}, {18, 18}, {24, 24}, {30, 30}, {60, 60}, {81, 81}})
	{
		const Eigen::VectorXd grad = gradient_from_energy(product, 1, data, g6, g8, g12, g18, g24, g30, g60, g81, gN, gBigN, gn);
		REQUIRE(grad.size() == product);
		REQUIRE(grad(0) == Catch::Approx(tag));
	}
	REQUIRE(gradient_from_energy(7, 1, data, g6, g8, g12, g18, g24, g30, g60, g81, gN, gBigN, gn)(0) == Catch::Approx(7));
	REQUIRE(gradient_from_energy(SMALL_N + 2, 1, data, g6, g8, g12, g18, g24, g30, g60, g81, gN, gBigN, gn)(0) == Catch::Approx(101));
	REQUIRE(gradient_from_energy(BIG_N + 1, 1, data, g6, g8, g12, g18, g24, g30, g60, g81, gN, gBigN, gn)(0) == Catch::Approx(202));

	const auto h6 = [](const NonLinearAssemblerData &) { return tagged_hessian_energy<6>(6); };
	const auto h8 = [](const NonLinearAssemblerData &) { return tagged_hessian_energy<8>(8); };
	const auto h12 = [](const NonLinearAssemblerData &) { return tagged_hessian_energy<12>(12); };
	const auto h18 = [](const NonLinearAssemblerData &) { return tagged_hessian_energy<18>(18); };
	const auto h24 = [](const NonLinearAssemblerData &) { return tagged_hessian_energy<24>(24); };
	const auto h30 = [](const NonLinearAssemblerData &) { return tagged_hessian_energy<30>(30); };
	const auto h60 = [](const NonLinearAssemblerData &) { return tagged_hessian_energy<60>(60); };
	const auto h81 = [](const NonLinearAssemblerData &) { return tagged_hessian_energy<81>(81); };
	const auto hN = [](const NonLinearAssemblerData &) { return tagged_small_hessian_energy(7, 7); };
	const auto hn = [](const NonLinearAssemblerData &) { return tagged_dynamic_hessian_energy(5, 202); };
	const auto evaluate_hessian = [&](const int size, const int n_bases, const NonLinearAssemblerData &data, const auto &...functions) {
		LocalHessian hessian;
		hessian_from_energy(size, n_bases, data, hessian, functions...);
		return hessian.visit([](const auto &H) -> Eigen::MatrixXd { return H; });
	};

	for (const auto &[product, tag] : std::vector<std::pair<int, double>>{{6, 6}, {8, 8}, {12, 12}, {18, 18}, {24, 24}, {30, 30}})
	{
		const Eigen::MatrixXd hessian = evaluate_hessian(product, 1, data, h6, h8, h12, h18, h24, h30, h60, h81, hN, hn);
		REQUIRE(hessian.rows() == product);
		REQUIRE(hessian.cols() == product);
		REQUIRE(hessian(0, 0) == Catch::Approx(tag));
	}
#ifdef WIN32
	REQUIRE(evaluate_hessian(7, 1, data, h6, h8, h12, h18, h24, h30, h60, h81, hN, hn)(0, 0) == Catch::Approx(202));
	REQUIRE(evaluate_hessian(60, 1, data, h6, h8, h12, h18, h24, h30, h60, h81, hN, hn)(0, 0) == Catch::Approx(202));
	REQUIRE(evaluate_hessian(81, 1, data, h6, h8, h12, h18, h24, h30, h60, h81, hN, hn)(0, 0) == Catch::Approx(202));
#else
	REQUIRE(evaluate_hessian(7, 1, data, h6, h8, h12, h18, h24, h30, h60, h81, hN, hn)(0, 0) == Catch::Approx(7));
	REQUIRE(evaluate_hessian(60, 1, data, h6, h8, h12, h18, h24, h30, h60, h81, hN, hn)(0, 0) == Catch::Approx(60));
	REQUIRE(evaluate_hessian(81, 1, data, h6, h8, h12, h18, h24, h30, h60, h81, hN, hn)(0, 0) == Catch::Approx(81));
#endif
	REQUIRE(evaluate_hessian(SMALL_N + 2, 1, data, h6, h8, h12, h18, h24, h30, h60, h81, hN, hn)(0, 0) == Catch::Approx(202));
}

TEST_CASE("material parameter helpers", "[assembler][mat_params]")
{
	SECTION("generic scalar parameters")
	{
		GenericMatParam parameter("coefficient");
		CHECK_FALSE(parameter.is_constant());
		parameter.add_multimaterial(0, {{"coefficient", 2.5}}, "", test_resources());
		parameter.add_multimaterial(1, {{"coefficient", "x + 2*y + t"}}, "", test_resources());

		RowVectorNd point(2);
		point << 3, 4;
		REQUIRE(parameter(point, 5, 0) == Catch::Approx(2.5));
		REQUIRE(parameter(point, 5, 1) == Catch::Approx(16));
		REQUIRE(parameter(3, 4, 7, 5, 1) == Catch::Approx(16));
		CHECK_FALSE(parameter.is_constant());
		parameter.add_multimaterial(1, {{"coefficient", 3.0}}, "", test_resources());
		CHECK(parameter.is_constant());
		CHECK_FALSE(parameter.is_time_dependent());
		parameter.add_multimaterial(0, {{"coefficient", "t"}}, "", test_resources());
		CHECK_FALSE(parameter.is_constant());
		CHECK(parameter.is_time_dependent());
	}

	SECTION("generic parameter arrays")
	{
		GenericMatParams parameters("coefficients");
		parameters.add_multimaterial(0, {{"unused", 1}}, "", test_resources());
		REQUIRE(parameters.size() == 0);

		parameters.add_multimaterial(0, {{"coefficients", json::array({1.0, "x + y"})}}, "", test_resources());
		parameters.add_multimaterial(1, {{"coefficients", json::array({3.0, 4.0})}}, "", test_resources());
		REQUIRE(parameters.size() == 2);
		REQUIRE(parameters[0](0, 0, 0, 0, 0) == Catch::Approx(1));
		REQUIRE(parameters[1](2, 5, 0, 0, 0) == Catch::Approx(7));
		REQUIRE(parameters[0](0, 0, 0, 0, 1) == Catch::Approx(3));
		REQUIRE(parameters[1](0, 0, 0, 0, 1) == Catch::Approx(4));
		CHECK(parameters[0].is_constant());
		CHECK_FALSE(parameters[1].is_constant());
		CHECK_FALSE(parameters[1].is_time_dependent()); // Spatial variation only.
		parameters.add_multimaterial(0, {{"coefficients", json::array({1.0, 2.0})}}, "", test_resources());
		CHECK(parameters[1].is_constant());
		parameters.add_multimaterial(1, {{"coefficients", json::array({"t", 4.0})}}, "", test_resources());
		CHECK_FALSE(parameters[0].is_constant());
		CHECK(parameters[0].is_time_dependent());
		parameters.add_multimaterial(1, {{"coefficients", json::array({3.0, 4.0})}}, "", test_resources());
		CHECK_FALSE(parameters[0].is_time_dependent());
		CHECK(parameters[0].is_constant());
	}

	SECTION("elasticity tensors")
	{
		ElasticityTensor tensor;
		tensor.resize(2);
		tensor.set_from_lambda_mu(2, 3);
		REQUIRE(tensor(0, 0) == Catch::Approx(8));
		REQUIRE(tensor(1, 0) == Catch::Approx(2));
		REQUIRE(tensor(2, 2) == Catch::Approx(3));

		const std::array<double, 3> strain = {{1, 2, 3}};
		REQUIRE(tensor.compute_stress<3>(strain, 0) == Catch::Approx(12));

		tensor.set_from_entries({10, 2, 0, 20, 0, 5});
		REQUIRE(tensor(0, 0) == Catch::Approx(10));
		REQUIRE(tensor(0, 1) == Catch::Approx(2));
		REQUIRE(tensor(2, 2) == Catch::Approx(5));

		Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 6, 6> rotation(3, 3);
		rotation << 0, 1, 0, 1, 0, 0, 0, 0, 1;
		tensor.rotate_stiffness(rotation);
		REQUIRE(tensor(0, 0) == Catch::Approx(20));
		tensor.unrotate_stiffness();
		REQUIRE(tensor(0, 0) == Catch::Approx(10));

		tensor.set_from_young_poisson(100, 0.25);
		REQUIRE(tensor(0, 0) == Catch::Approx(100.0 / (1 - 0.25 * 0.25)));

		ElasticityTensor tensor3d;
		tensor3d.resize(3);
		tensor3d.set_from_lambda_mu(2, 3);
		REQUIRE(tensor3d(0, 0) == Catch::Approx(8));
		REQUIRE(tensor3d(0, 2) == Catch::Approx(2));
		REQUIRE(tensor3d(5, 5) == Catch::Approx(3));
	}

	SECTION("fiber directions")
	{
		FiberDirection identity;
		identity.resize(3);
		identity.add_multimaterial(0, json::array(), "", test_resources());
		REQUIRE_FALSE(identity.has_rotation(0));
		REQUIRE(identity(0, 0, 0, 0, 0, 0, 0, 0).isApprox(Eigen::Matrix3d::Identity()));

		FiberDirection fibers;
		fibers.resize(3);
		fibers.add_multimaterial(0, json::array({0, 1, 0, 1, 0, 0, 0, 0, 1}), "", test_resources());
		REQUIRE(fibers.has_rotation(0));
		const auto direction = fibers(0, 0, 0, 0, 0, 0, 0, 0);
		REQUIRE(direction(0, 1) == Catch::Approx(1));
		REQUIRE(direction(1, 0) == Catch::Approx(1));
		const auto voigt = fibers.stiffness_rotation_voigt(0, 0, 0, 0, 0, 0, 0, 0);
		REQUIRE(voigt.rows() == 6);
		REQUIRE(voigt.cols() == 6);
		REQUIRE(voigt(0, 1) == Catch::Approx(1));
		REQUIRE(voigt(1, 0) == Catch::Approx(1));
	}
}

TEST_CASE("density and Lame parameter helpers", "[assembler][mat_params]")
{
	SECTION("Lame parameters")
	{
		LameParameters plane_stress;
		plane_stress.add_multimaterial(0, {{"E", 100.0}, {"nu", 0.25}}, false, "", test_resources());
		double lambda = 0;
		double mu = 0;
		plane_stress.lambda_mu(0, 0, 0, 0, 0, 0, 0, 0, lambda, mu);
		REQUIRE(lambda == Catch::Approx(100.0 * 0.25 / (1 - 0.25 * 0.25)));
		REQUIRE(mu == Catch::Approx(40));

		LameParameters volume;
		volume.add_multimaterial(0, {{"young", 100.0}, {"nu", 0.25}}, true, "", test_resources());
		volume.lambda_mu(0, 0, 0, 0, 0, 0, 0, 0, lambda, mu);
		REQUIRE(lambda == Catch::Approx(40));
		REQUIRE(mu == Catch::Approx(40));

		LameParameters direct;
		direct.add_multimaterial(0, {{"lambda", 7.0}, {"mu", 11.0}}, true, "", test_resources());
		direct.lambda_mu(0, 0, 0, 0, 0, 0, 0, 0, lambda, mu);
		REQUIRE(lambda == Catch::Approx(7));
		REQUIRE(mu == Catch::Approx(11));
		direct.lambda_mat_ = Eigen::VectorXd::Constant(1, 13);
		direct.mu_mat_ = Eigen::VectorXd::Constant(1, 17);
		direct.lambda_mu(0, 0, 0, 0, 0, 0, 0, 0, lambda, mu);
		REQUIRE(lambda == Catch::Approx(13));
		REQUIRE(mu == Catch::Approx(17));
	}

	SECTION("densities")
	{
		Density density;
		CHECK(density.is_constant());
		density.add_multimaterial(0, {{"rho", 2.5}}, "", test_resources());
		CHECK(density.is_constant());
		density.add_multimaterial(1, {{"density", 3.0}}, "", test_resources());
		CHECK(density.is_constant()); // Constants may differ between materials.
		CHECK_FALSE(density.is_time_dependent());
		density.add_multimaterial(1, {{"density", "x + y"}}, "", test_resources());
		CHECK_FALSE(density.is_constant());
		REQUIRE(density(0, 0, 0, 0, 0, 0, 0, 0) == Catch::Approx(2.5));
		CHECK_FALSE(density.is_time_dependent());
		REQUIRE(density(0, 0, 0, 2, 3, 0, 0, 1) == Catch::Approx(5));

		Eigen::Vector2d param(0, 0);
		Eigen::Vector2d point(2, 3);
		REQUIRE(density(param, point, 0, 1) == Catch::Approx(5));

		NoDensity no_density;
		CHECK(no_density.is_constant());
		CHECK_FALSE(no_density.is_time_dependent());
		REQUIRE(no_density(param, point, 0, 42) == Catch::Approx(1));
		REQUIRE_THROWS(no_density.add_multimaterial(0, json::object(), "", test_resources()));
		density.add_multimaterial(1, {{"rho", 5.0}}, "", test_resources());
		CHECK(density.is_constant());
		density.add_multimaterial(0, {{"rho", "t"}}, "", test_resources());
		CHECK_FALSE(density.is_constant());
		CHECK(density.is_time_dependent());
		density.add_multimaterial(0, {{"rho", 2.5}}, "", test_resources());
		CHECK_FALSE(density.is_time_dependent());
		CHECK(density.is_constant());
	}

	SECTION("thermal mass density")
	{
		ThermalMassDensity density;
		CHECK_FALSE(density.is_constant());
		density.add_multimaterial(0, {{"rho", 3.0}, {"heat_capacity", 4.0}}, "", "", test_resources());
		CHECK(density.is_constant());
		REQUIRE(density(0, 0, 0, 0, 0, 0, 0, 0) == Catch::Approx(12));
		CHECK_FALSE(density.is_time_dependent());

		RowVectorNd point(3);
		point << 1, 2, 3;
		REQUIRE(density.rho(point, 0, 0) == Catch::Approx(3));
		REQUIRE(density.heat_capacity(point, 0, 0) == Catch::Approx(4));
		density.add_multimaterial(0, {{"rho", 3.0}, {"heat_capacity", "4+t"}}, "", "", test_resources());
		CHECK_FALSE(density.is_constant());
		CHECK(density.is_time_dependent());
		density.add_multimaterial(0, {{"rho", 3.0}, {"heat_capacity", 4.0}}, "", "", test_resources());
		CHECK(density.is_constant());
		CHECK_FALSE(density.is_time_dependent());
	}
}

TEST_CASE("mass evaluates constant density once per quadrature loop", "[assembler][constant_inputs]")
{
	class CountingDensity : public Density
	{
	public:
		explicit CountingDensity(int dependence) : dependence_(dependence) {}
		bool is_constant() const override { return dependence_ == 0; }
		bool is_time_dependent() const override { return dependence_ == 2; }
		double operator()(double, double, double, double x, double, double, double t, int) const override
		{
			++calls;
			return 3 + (dependence_ == 1 ? x : dependence_ == 2 ? t
																: 0);
		}
		mutable int calls = 0;

	private:
		int dependence_;
	};
	const int dim = GENERATE(2, 3);
	const int dependence = GENERATE(0, 1, 2);
	const bool constant = dependence == 0;
	const bool empty = GENERATE(false, true);
	CAPTURE(dim, dependence, empty);
	auto density = std::make_shared<CountingDensity>(dependence);
	Mass mass(density);
	mass.set_size(dim);
	ElementAssemblyValues vals;
	vals.element_id = 0;
	vals.val = Eigen::MatrixXd::Zero(3, dim);
	vals.val.col(0) << 0.1, 0.2, 0.3;
	vals.quadrature.points = vals.val;
	vals.basis_values.resize(2);
	vals.basis_values[0].val = Eigen::Vector3d(0.2, 0.3, 0.5);
	vals.basis_values[1].val = Eigen::Vector3d(0.8, 0.7, 0.5);
	QuadratureVector da;
	if (!empty)
	{
		da.resize(3);
		da << 0.1, 0.2, 0.3;
	}
	const double t = 0.4;
	const auto actual = mass.assemble(LinearAssemblerData(vals, t, 0, 1, da));
	double expected = 0;
	for (int q = 0; q < da.size(); ++q)
		expected += (3 + (dependence == 1 ? vals.val(q, 0) : dependence == 2 ? t
																			 : 0))
					* vals.basis_values[0].val(q) * vals.basis_values[1].val(q) * da(q);
	CHECK(density->calls == (empty ? 0 : constant ? 1
												  : 3));
	REQUIRE(actual.size() == dim * dim);
	for (int i = 0; i < dim; ++i)
		for (int j = 0; j < dim; ++j)
			CHECK(actual(i * dim + j) == Catch::Approx(i == j ? expected : 0).margin(1e-15));
}

TEST_CASE("assembler utility factories and metadata", "[assembler][assembler_utils]")
{
	REQUIRE(AssemblerUtils::other_assembler_name("Bilaplacian") == "BilaplacianAux");
	REQUIRE(AssemblerUtils::other_assembler_name("Stokes") == "StokesPressure");
	REQUIRE(AssemblerUtils::other_assembler_name("NavierStokes") == "StokesPressure");
	REQUIRE(AssemblerUtils::other_assembler_name("OperatorSplitting") == "StokesPressure");
	REQUIRE(AssemblerUtils::other_assembler_name("IncompressibleLinearElasticity") == "IncompressibleLinearElasticityPressure");
	REQUIRE(AssemblerUtils::other_assembler_name("Laplacian").empty());

	const std::vector<std::string> formulations = {
		"Helmholtz", "Laplacian", "Electrostatics", "Bilaplacian", "BilaplacianAux",
		"LinearElasticity", "HookeLinearElasticity", "IncompressibleLinearElasticity",
		"IncompressibleLinearElasticityPressure", "SaintVenant", "NeoHookean",
		"IsochoricNeoHookean", "MooneyRivlin", "MooneyRivlin3Param",
		"MooneyRivlin3ParamSymbolic", "MultiModels", "MaterialSum", "UnconstrainedOgden",
		"IncompressibleOgden", "VolumePenalty", "HGOFiber", "ActiveFiber", "Stokes",
		"StokesPressure", "NavierStokes", "OperatorSplitting", "AMIPS", "FixedCorotational"};
	for (const std::string &formulation : formulations)
		REQUIRE(AssemblerUtils::make_assembler(formulation) != nullptr);
	REQUIRE_THROWS(AssemblerUtils::make_assembler("not-an-assembler"));

	REQUIRE(AssemblerUtils::make_mixed_assembler("Bilaplacian")->name() == "BilaplacianMixed");
	REQUIRE(AssemblerUtils::make_mixed_assembler("IncompressibleLinearElasticity")->name() == "IncompressibleLinearElasticityMixed");
	REQUIRE(AssemblerUtils::make_mixed_assembler("Stokes")->name() == "StokesMixed");
	REQUIRE(AssemblerUtils::make_mixed_assembler("NavierStokes")->name() == "StokesMixed");
	REQUIRE(AssemblerUtils::make_mixed_assembler("OperatorSplitting")->name() == "StokesMixed");
	REQUIRE_THROWS(AssemblerUtils::make_mixed_assembler("Laplacian"));
	REQUIRE(AssemblerUtils::make_mixed_nl_assembler("ThermoElasticity")->name() == "ThermoElasticity");
	REQUIRE_THROWS(AssemblerUtils::make_mixed_nl_assembler("Laplacian"));

	using BasisType = AssemblerUtils::BasisType;
	REQUIRE(AssemblerUtils::quadrature_order("Mass", 0, BasisType::SIMPLEX_LAGRANGE, 2) == 1);
	REQUIRE(AssemblerUtils::quadrature_order("Mass", 2, BasisType::CUBE_LAGRANGE, 3) == 4);
	REQUIRE(AssemblerUtils::quadrature_order("Mass", 2, BasisType::SPLINE, 2) == 5);
	REQUIRE(AssemblerUtils::quadrature_order("NavierStokes", 2, BasisType::SIMPLEX_LAGRANGE, 2) == 3);
	REQUIRE(AssemblerUtils::quadrature_order("NavierStokes", 2, BasisType::CUBE_LAGRANGE, 2) == 4);
	REQUIRE(AssemblerUtils::quadrature_order("NavierStokes", 2, BasisType::SPLINE, 2) == 5);
	REQUIRE(AssemblerUtils::quadrature_order("Laplacian", 2, BasisType::SIMPLEX_LAGRANGE, 2) == 2);
	REQUIRE(AssemblerUtils::quadrature_order("Laplacian", 2, BasisType::PRISM_LAGRANGE, 3) == 4);
	REQUIRE(AssemblerUtils::quadrature_order("Laplacian", 2, BasisType::POLY, 2) == 3);

	const auto elastic_materials = AssemblerUtils::elastic_materials();
	REQUIRE(std::find(elastic_materials.begin(), elastic_materials.end(), "NeoHookean") != elastic_materials.end());
	REQUIRE(AssemblerUtils::is_elastic_material("LinearElasticity"));
	REQUIRE_FALSE(AssemblerUtils::is_elastic_material("Laplacian"));
}

TEST_CASE("merge mixed assembler matrices", "[assembler][assembler_utils]")
{
	StiffnessMatrix velocity(2, 2);
	velocity.insert(0, 0) = 2;
	velocity.insert(1, 1) = 3;
	StiffnessMatrix mixed(2, 1);
	mixed.insert(0, 0) = 5;
	mixed.insert(1, 0) = 7;
	StiffnessMatrix pressure(1, 1);
	pressure.insert(0, 0) = 11;

	StiffnessMatrix result;
	AssemblerUtils::merge_mixed_matrices(1, 1, 2, false, velocity, mixed, pressure, result);
	Eigen::Matrix3d expected;
	expected << 2, 0, 5, 0, 3, 7, 5, 7, 11;
	REQUIRE(Eigen::MatrixXd(result).isApprox(expected));

	AssemblerUtils::merge_mixed_matrices(1, 1, 2, true, velocity, mixed, pressure, result);
	Eigen::Matrix4d expected_with_average = Eigen::Matrix4d::Zero();
	expected_with_average.topLeftCorner<3, 3>() = expected;
	expected_with_average(2, 3) = 1;
	expected_with_average(3, 2) = 1;
	REQUIRE(Eigen::MatrixXd(result).isApprox(expected_with_average));
}

TEST_CASE("assembler material dispatch", "[assembler]")
{
	Units units;
	RecordingAssembler assembler;

	const io::FileSystemIO root_resources("/root/path");
	assembler.set_materials({4, 4}, {{"value", 3}}, units, root_resources);
	REQUIRE(assembler.indices == std::vector<int>{0});
	REQUIRE(assembler.materials[0]["value"] == 3);
	REQUIRE(assembler.resource_roots[0] == root_resources.describe(""));

	assembler.indices.clear();
	assembler.materials.clear();
	assembler.resource_roots.clear();
	const json materials = json::array({{{"id", json::array({7, 9})}, {"value", 70}},
										{{"id", 8}, {"value", 80}}});
	const io::FileSystemIO material_resources("/materials");
	assembler.set_materials({7, 8, 9, 10}, materials, units, material_resources);
	REQUIRE(assembler.indices == std::vector<int>{0, 1, 2});
	REQUIRE(assembler.materials[0]["value"] == 70);
	REQUIRE(assembler.materials[1]["value"] == 80);
	REQUIRE(assembler.materials[2]["value"] == 70);
	REQUIRE(assembler.resource_roots == std::vector<std::string>(3, material_resources.describe("")));
}

TEST_CASE("per-body material arrays use body-local element indices", "[assembler]")
{
	Units units;
	Mass mass;
	mass.set_size(3);

	const json materials = json::array({{{"id", 7}, {"rho", json::array({10.0, 11.0})}},
										{{"id", 8}, {"rho", json::array({20.0, 21.0})}}});
	mass.set_materials({7, 8, 7, 8}, materials, units, test_resources());

	const Eigen::RowVector3d p = Eigen::RowVector3d::Zero();
	CHECK(mass.density()(p, p, 0, 0) == 10.0);
	CHECK(mass.density()(p, p, 0, 1) == 20.0);
	CHECK(mass.density()(p, p, 0, 2) == 11.0);
	CHECK(mass.density()(p, p, 0, 3) == 21.0);
}

TEST_CASE("amips_power_default", "[assembler]")
{
	const std::string path = POLYFEM_DATA_DIR;
	json in_args = json({});
	in_args["geometry"] = {};
	in_args["geometry"]["mesh"] = path + "/plane_hole.obj";
	in_args["geometry"]["surface_selection"] = 7;

	in_args["materials"] = {};
	in_args["materials"]["type"] = "AMIPS";

	State state;
	state.init_logger("", spdlog::level::err, spdlog::level::off, false);
	state.init(in_args, true);
	state.load_mesh();
	test::VarFormTestAccess::prepare(*state.variational_formulation);
	const auto debug = test::VarFormTestAccess::debug_data(*state.variational_formulation);
	Units units;
	units.init(state.args["units"]);

	AMIPSEnergy no_power, with_power;
	no_power.set_size(2);
	with_power.set_size(2);

	// Input validation supplies the schema default before direct assembler setup.
	json params_no_power = state.args["materials"];
	REQUIRE(params_no_power["power"] == 1.0);
	REQUIRE(params_no_power["normalized"] == false);
	json params_with_power = {{"type", "AMIPS"}, {"weight", 1.0}, {"power", 1.0}, {"normalized", false}};

	no_power.add_multimaterial(0, params_no_power, units, test_resources());
	with_power.add_multimaterial(0, params_with_power, units, test_resources());

	const int el_id = 0;
	const auto &bs = (*debug.bases)[el_id];
	ElementAssemblyValues vals;
	vals.compute(el_id, false, bs, bs);
	const QuadratureVector da = vals.det.array() * vals.quadrature.weights.array();

	Eigen::MatrixXd displacement(2 * debug.n_bases, 1);
	for (int rand = 0; rand < 10; ++rand)
	{
		displacement.setRandom();
		const NonLinearAssemblerData data(vals, 0, 0, displacement, displacement, da);
		const double e1 = no_power.compute_energy(data);
		const double e2 = with_power.compute_energy(data);
		if (std::isnan(e1))
			REQUIRE(std::isnan(e2));
		else
			REQUIRE(e1 == Catch::Approx(e2).margin(1e-12));
	}
}

TEST_CASE("amips_power_squared", "[assembler]")
{
	AMIPSEnergy base_amips, power2_amips;
	base_amips.set_size(2);
	power2_amips.set_size(2);

	json params_base = {{"type", "AMIPS"}, {"weight", 1.0}, {"power", 1.0}, {"normalized", false}};
	json params_power2 = {{"type", "AMIPS"}, {"weight", 1.0}, {"power", 2.0}, {"normalized", false}};

	Units units;
	base_amips.add_multimaterial(0, params_base, units, test_resources());
	power2_amips.add_multimaterial(0, params_power2, units, test_resources());

	Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> F(2, 2);
	F.setIdentity();
	F(0, 0) = 1.1;
	F(0, 1) = 0.1;
	F(1, 0) = 0.0;
	F(1, 1) = 0.9;

	Eigen::RowVectorXd p = Eigen::RowVectorXd::Zero(2);

	auto F1 = F;
	auto F2 = F;
	const double e = base_amips.elastic_energy<double>(p, 0, 0, F1);
	const double e2 = power2_amips.elastic_energy<double>(p, 0, 0, F2);

	REQUIRE(e2 == Catch::Approx(e * e).margin(1e-12));
}

TEST_CASE("amips_power_cubed_gradient_hessian_fd", "[assembler]")
{
	AMIPSEnergy amips;
	const int dim = GENERATE(2, 3);
	const double power = GENERATE(1.0, 2.0, 3.0);
	const bool rest_pose = GENERATE(false, true);
	amips.set_size(dim);

	json params_power3 = {{"type", "AMIPS"}, {"power", power}, {"use_rest_pose", rest_pose}, {"weight", 1.7}, {"normalized", false}};
	Units units;
	amips.add_multimaterial(0, params_power3, units, test_resources());

	Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> F(dim, dim);
	F.setIdentity();
	F(0, 0) = 1.1;
	F(0, 1) = 0.1;
	F(1, 0) = 0.0;
	F(1, 1) = 0.9;

	Eigen::RowVectorXd p = Eigen::RowVectorXd::Zero(dim);

	auto F0 = F;
	const double e0 = amips.elastic_energy<double>(p, 0, 0, F0);
	REQUIRE_FALSE(std::isnan(e0));

	const auto grad = amips.gradient(p, 0, 0, F);
	const auto hess = amips.hessian(p, 0, 0, F);

	const double h = 1e-6;
	Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> fd_grad(dim, dim);
	for (int i = 0; i < dim; ++i)
	{
		for (int j = 0; j < dim; ++j)
		{
			auto Fp = F, Fm = F;
			Fp(i, j) += h;
			Fm(i, j) -= h;
			const double ep = amips.elastic_energy<double>(p, 0, 0, Fp);
			const double em = amips.elastic_energy<double>(p, 0, 0, Fm);
			fd_grad(i, j) = (ep - em) / (2 * h);
		}
	}

	for (int i = 0; i < dim; ++i)
		for (int j = 0; j < dim; ++j)
			REQUIRE(grad(i, j) == Catch::Approx(fd_grad(i, j)).margin(1e-6).epsilon(1e-4));

	Eigen::MatrixXd fd_hess(dim * dim, dim * dim);
	for (int i = 0; i < dim; ++i)
	{
		for (int j = 0; j < dim; ++j)
		{
			auto Fp = F, Fm = F;
			Fp(i, j) += h;
			Fm(i, j) -= h;
			const auto gp = amips.gradient(p, 0, 0, Fp);
			const auto gm = amips.gradient(p, 0, 0, Fm);
			const auto col = (gp - gm) / (2 * h);
			for (int a = 0; a < dim; ++a)
				for (int b = 0; b < dim; ++b)
					fd_hess(a * dim + b, i * dim + j) = col(a, b);
		}
	}

	for (int r = 0; r < dim * dim; ++r)
		for (int c = 0; c < dim * dim; ++c)
			REQUIRE(hess(r, c) == Catch::Approx(fd_hess(r, c)).margin(1e-4).epsilon(1e-3));
}

TEST_CASE("amips_power_multi_element", "[assembler]")
{
	AMIPSEnergy amips;
	amips.set_size(2);

	json params0 = {{"type", "AMIPS"}, {"weight", 1.0}, {"power", 1.0}, {"normalized", false}};
	json params1 = {{"type", "AMIPS"}, {"weight", 1.0}, {"power", 1.0}, {"normalized", false}};
	json params2 = {{"type", "AMIPS"}, {"weight", 1.0}, {"power", 2.0}, {"normalized", false}};

	Units units;
	amips.add_multimaterial(0, params0, units, test_resources());
	amips.add_multimaterial(1, params1, units, test_resources());
	amips.add_multimaterial(2, params2, units, test_resources());

	Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3> F(2, 2);
	F.setIdentity();
	F(0, 0) = 1.1;
	F(0, 1) = 0.1;
	F(1, 0) = 0.0;
	F(1, 1) = 0.9;

	Eigen::RowVectorXd p = Eigen::RowVectorXd::Zero(2);

	auto F0 = F, F1 = F, F2 = F;
	const double e0 = amips.elastic_energy<double>(p, 0, 0, F0);
	const double e1 = amips.elastic_energy<double>(p, 0, 1, F1);
	const double e2 = amips.elastic_energy<double>(p, 0, 2, F2);

	REQUIRE(e0 == Catch::Approx(e1).margin(1e-12));
	REQUIRE(e0 != Catch::Approx(1.0).margin(1e-8));

	REQUIRE(e2 == Catch::Approx(e1 * e1).margin(1e-12));
}

TEST_CASE("element values have defined members before compute", "[assembler]")
{
	// Unused memory is not zero in general: fill it to make missing initializers visible.
	alignas(ElementAssemblyValues) unsigned char memory[sizeof(ElementAssemblyValues)];
	std::memset(memory, 0x5a, sizeof(memory));

	ElementAssemblyValues *values = new (memory) ElementAssemblyValues;
	CHECK_FALSE(values->is_volume_);
	CHECK(values->element_id == -1);
	const ElementAssemblyValues copy = *values;
	CHECK(copy.element_id == -1);
	values->~ElementAssemblyValues();
}
