#include <atomic>
#include <numeric>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include <polyfem/utils/par_for.hpp>
#include "Jacobian.hpp"
#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/io/Evaluator.hpp>

#ifdef POLYFEM_WITH_MISO
#include "EigenAdapters.hpp"
#include <algorithms/solve.hpp>
#include <algorithms/minimize.hpp>
#include <algorithms/batch-minimize.hpp>
#include <tight/Rounding.hpp>
using namespace miso;
#endif

using namespace polyfem::assembler;

namespace polyfem::utils
{
	namespace
	{
		/// Displaced positions of the points local_pts of one element
		Eigen::MatrixXd displaced_points(const int dim, const Eigen::MatrixXd &local_pts, const basis::ElementBases &basis, const basis::ElementBases &gbasis, const Eigen::VectorXd &u)
		{
			Eigen::MatrixXd cp = Eigen::MatrixXd::Zero(local_pts.rows(), dim);
			ElementAssemblyValues vals;
			vals.compute(0, dim == 3, local_pts, basis, gbasis);
			for (std::size_t j = 0; j < vals.basis_values.size(); ++j)
				for (const auto &g : vals.basis_values[j].global)
					cp += g.val * vals.basis_values[j].val * u.segment(g.index * dim, dim).transpose();

			Eigen::MatrixXd mapped;
			gbasis.eval_geom_mapping(local_pts, mapped);
			cp += mapped;
			return cp;
		}
	} // namespace

	Eigen::MatrixXd extract_nodes(const int dim, const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases, const Eigen::VectorXd &u, int order, int n_elem)
	{
		if (n_elem < 0)
			n_elem = bases.size();
		Eigen::MatrixXd local_pts;
		if (dim == 3)
			autogen::p_nodes_3d(order, local_pts);
		else
			autogen::p_nodes_2d(order, local_pts);
		const int n_basis_per_cell = local_pts.rows();
		Eigen::MatrixXd cp(n_elem * n_basis_per_cell, dim);
		for (int e = 0; e < n_elem; ++e)
			cp.middleRows(e * n_basis_per_cell, n_basis_per_cell) = displaced_points(dim, local_pts, bases[e], gbases[e], u);
		return cp;
	}

	Eigen::MatrixXd extract_nodes(const int dim, const basis::ElementBases &basis, const basis::ElementBases &gbasis, const Eigen::VectorXd &u, int order)
	{
		Eigen::MatrixXd local_pts;
		if (dim == 3)
			autogen::p_nodes_3d(order, local_pts);
		else
			autogen::p_nodes_2d(order, local_pts);

		Eigen::MatrixXd cp;
		gbasis.eval_geom_mapping(local_pts, cp);

		ElementAssemblyValues vals;
		vals.compute(0, dim == 3, local_pts, basis, gbasis);
		for (std::size_t j = 0; j < vals.basis_values.size(); ++j)
			for (const auto &g : vals.basis_values[j].global)
				cp += g.val * vals.basis_values[j].val * u.segment(g.index * dim, dim).transpose();

		return cp;
	}

	Eigen::MatrixXd refined_nodes(const int dim, const int i)
	{
		Eigen::MatrixXd A(dim + 1, dim);
		if (dim == 2)
		{
			A << 0., 0.,
				1., 0.,
				0., 1.;
			switch (i)
			{
			case 0:
				break;
			case 1:
				A.col(0).array() += 1;
				break;
			case 2:
				A.col(1).array() += 1;
				break;
			case 3:
				A.array() -= 1;
				A *= -1;
				break;
			default:
				throw std::runtime_error("Invalid node index");
			}
		}
		else
		{
			A << 0, 0, 0,
				1, 0, 0,
				0, 1, 0,
				0, 0, 1;
			switch (i)
			{
			case 0:
				break;
			case 1:
				A.col(0).array() += 1;
				break;
			case 2:
				A.col(1).array() += 1;
				break;
			case 3:
				A.col(2).array() += 1;
				break;
			case 4:
			{
				Eigen::VectorXd tmp = 1. - A.col(0).array() - A.col(1).array();
				A.col(2) += A.col(1);
				A.col(1) = A.col(0);
				A.col(0) = tmp;
				break;
			}
			case 5:
			{
				Eigen::VectorXd tmp = 1. - A.col(0).array();
				A.col(1) += A.col(0);
				A.col(0) = tmp;
				break;
			}
			case 6:
			{
				Eigen::VectorXd tmp0 = A.col(0);
				Eigen::VectorXd tmp1 = A.col(1);
				A.col(0) = tmp1;
				A.col(1) = 1. - tmp0.array() - tmp1.array();
				A.col(2) += tmp0 + tmp1;
				break;
			}
			case 7:
			{
				Eigen::VectorXd tmp = A.col(1);
				A.col(0) += tmp;
				A.col(1) = 1. - tmp.array();
				A.col(2) += tmp;
				break;
			}
			default:
				throw std::runtime_error("Invalid node index");
			}
		}
		return A / 2;
	}

	Eigen::VectorXd robust_evaluate_jacobian(
		const int order,
		const Eigen::MatrixXd &cp,
		const Eigen::MatrixXd &uv)
	{
#ifdef POLYFEM_WITH_MISO
		const int dim = cp.cols();
		Eigen::VectorXd result(uv.rows());

		// TODO: replace with constant function evaluator (same as used for P=1 static validity)
		std::vector<Eigen::MatrixXd> grads(cp.rows(), Eigen::MatrixXd::Zero(uv.rows(), dim));
		for (int bid = 0; bid < cp.rows(); bid++)
		{
			if (dim == 2)
				autogen::p_grad_basis_value_2d(false, order, bid, uv, grads[bid]);
			else
				autogen::p_grad_basis_value_3d(false, order, bid, uv, grads[bid]);
		}
		for (int k = 0; k < uv.rows(); k++)
		{
			Eigen::MatrixXd jac_mat = Eigen::MatrixXd::Zero(dim, dim);
			for (int bid = 0; bid < cp.rows(); bid++)
				jac_mat += cp.row(bid).transpose() * grads[bid].row(k);
			result(k) = jac_mat.determinant();
		}
		return result;
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian evaluation!");
		return Eigen::VectorXd::Zero(uv.rows());
#endif
	}

#ifdef POLYFEM_WITH_MISO
	namespace
	{
		// Every element is checked as a map of this order, which contains the lower ones.
		int max_order(const std::vector<basis::ElementBases> &bases, const std::vector<basis::ElementBases> &gbases)
		{
			// Bases at the interface of two orders have no order of their own: look at all of them.
			int order = 1;
			for (const auto *list : {&bases, &gbases})
				for (const basis::ElementBases &element : *list)
					for (const basis::Basis &b : element.bases)
						order = std::max(order, b.order());
			return order;
		}

		void build_tree(Tree &tree, const std::vector<unsigned> &path, unsigned n_spatial)
		{
			// Space-time child i maps to spatial child i/2 (even=lower t, odd=upper t).
			// Children beyond 2*n_spatial are time-only subdivisions and are skipped.
			Tree *dst = &tree;
			for (const auto idx : path)
			{
				if (idx < 2 * n_spatial)
				{
					dst->add_children(n_spatial);
					dst = &(dst->child(idx / 2));
				}
				// else: time-only subdivision, skip
			}
		}
	} // anonymous namespace
#endif // POLYFEM_WITH_MISO

	// Debug utility: counts elements with invalid Jacobian in a given configuration.
	// Not used in the solve loop; called for diagnostics and visualization.
	std::vector<int> count_invalid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const unsigned max_iter)
	{
		std::vector<int> invalidList;
#ifdef POLYFEM_WITH_MISO
		// The interval arithmetic needs upward rounding; the caller's mode comes back at the end.
		tight::roundUpward([&] {
			const int order = max_order(bases, gbases);
			const Eigen::MatrixXd cp = extract_nodes(dim, bases, gbases, u, order);
			const int n_elem = static_cast<int>(bases.size());
			const int n_per = cp.rows() / n_elem;

			auto run_solve = [&](auto problem, int e) {
				Parameters params;
				params.constraintEpsilon.assign(1, 0.0);
				params.maxIter = max_iter;
				params.findOne = true;
				Info info;
				auto sols = solve(std::move(problem), params, &info);
				if (!info.success())
					logger().warn("Jacobian solve gave up at element {} after {} iterations", e, info.numIterations);
				return !sols.empty();
			};

			for (int e = 0; e < n_elem; ++e)
			{
				const int o = e * n_per;
				bool invalid = false;
				if (dim == 2)
				{
					switch (order)
					{
					case 1:
						invalid = JacEval_P1Tri(rv<3>(cp, o, 0, tri1_perm), rv<3>(cp, o, 1, tri1_perm)) <= 0;
						break;
					case 2:
						invalid = run_solve(make_p2tri_val(cp, o), e);
						break;
					case 3:
						invalid = run_solve(make_p3tri_val(cp, o), e);
						break;
					case 4:
						invalid = run_solve(make_p4tri_val(cp, o), e);
						break;
					default:
						throw std::invalid_argument("Order not supported");
					}
				}
				else
				{
					switch (order)
					{
					case 1:
						invalid = JacEval_P1Tet(rv<4>(cp, o, 0, tet1_perm), rv<4>(cp, o, 1, tet1_perm), rv<4>(cp, o, 2, tet1_perm)) <= 0;
						break;
					case 2:
						invalid = run_solve(make_p2tet_val(cp, o), e);
						break;
					case 3:
						invalid = run_solve(make_p3tet_val(cp, o), e);
						break;
					default:
						throw std::invalid_argument("Order not supported");
					}
				}
				if (invalid)
					invalidList.push_back(e);
			}
		});
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian check!");
#endif
		return invalidList;
	}

	std::tuple<bool, int, Tree>
	is_valid(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u,
		const double threshold,
		const unsigned max_iter)
	{
#ifdef POLYFEM_WITH_MISO
		// The interval arithmetic needs upward rounding; the caller's mode comes back at the end.
		return tight::roundUpward([&]() -> std::tuple<bool, int, Tree> {
			const int order = max_order(bases, gbases);
			const int n_elem = static_cast<int>(bases.size());
			Eigen::MatrixXd local_pts;
			if (dim == 3)
				autogen::p_nodes_3d(order, local_pts);
			else
				autogen::p_nodes_2d(order, local_pts);

			auto run_solve = [threshold, max_iter](auto problem, int e) {
				Parameters params;
				params.constraintEpsilon.assign(1, threshold);
				params.maxIter = max_iter;
				params.findOne = true;
				Info info;
				auto sols = solve(std::move(problem), params, &info);
				if (!info.success())
				{
					logger().warn("Jacobian solve gave up at element {} after {} iterations", e, info.numIterations);
					return true; // ambiguous counts as invalid
				}
				return !sols.empty();
			};

			const auto is_invalid = [&](const int e) {
				const Eigen::MatrixXd cp = displaced_points(dim, local_pts, bases[e], gbases[e], u);
				const int o = 0; // first row of the nodes of the element
				bool invalid = false;
				if (dim == 2)
				{
					switch (order)
					{
					case 1:
						invalid = JacEval_P1Tri(rv<3>(cp, o, 0, tri1_perm), rv<3>(cp, o, 1, tri1_perm)) <= threshold;
						break;
					case 2:
						invalid = run_solve(make_p2tri_val(cp, o), e);
						break;
					case 3:
						invalid = run_solve(make_p3tri_val(cp, o), e);
						break;
					case 4:
						invalid = run_solve(make_p4tri_val(cp, o), e);
						break;
					default:
						throw std::invalid_argument("Order not supported");
					}
				}
				else
				{
					switch (order)
					{
					case 1:
						invalid = JacEval_P1Tet(rv<4>(cp, o, 0, tet1_perm), rv<4>(cp, o, 1, tet1_perm), rv<4>(cp, o, 2, tet1_perm)) <= threshold;
						break;
					case 2:
						invalid = run_solve(make_p2tet_val(cp, o), e);
						break;
					case 3:
						invalid = run_solve(make_p3tet_val(cp, o), e);
						break;
					default:
						throw std::invalid_argument("Order not supported");
					}
				}
				return invalid;
			};

			// Elements after an invalid one are skipped, so this is the first one for any number of threads.
			std::atomic<int> first_invalid = n_elem;
			maybe_parallel_for(n_elem, [&](int start, int end, int) {
				tight::roundUpward([&] { // each thread has its own rounding mode
					for (int e = start; e < end && e < first_invalid; ++e)
					{
						if (!is_invalid(e))
							continue;
						int previous = first_invalid;
						while (e < previous && !first_invalid.compare_exchange_weak(previous, e))
							;
						return;
					}
				});
			});
			if (first_invalid < n_elem)
				return {false, first_invalid, Tree{}};
			return {true, -1, Tree{}};
		});
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian check!");
		return {false, -1, Tree{}};
#endif
	}

	std::tuple<double, int, double, Tree> max_time_step(
		const int dim,
		const std::vector<basis::ElementBases> &bases,
		const std::vector<basis::ElementBases> &gbases,
		const Eigen::VectorXd &u1,
		const Eigen::VectorXd &u2,
		double precision,
		double threshold,
		const unsigned max_iter)
	{
#ifdef POLYFEM_WITH_MISO
		// The interval arithmetic needs upward rounding; the caller's mode comes back at the end.
		return tight::roundUpward([&]() -> std::tuple<double, int, double, Tree> {
			const int order = max_order(bases, gbases);
			const Eigen::MatrixXd cp1 = extract_nodes(dim, bases, gbases, u1, order);
			const Eigen::MatrixXd cp2 = extract_nodes(dim, bases, gbases, u2, order);
			const int n_elem = static_cast<int>(bases.size());
			const int n_per = cp1.rows() / n_elem;

			double step = 1.0;
			int invalid_id = -1;
			double invalid_step = 1.0;
			Tree tree;

			// Spatial split: 2^dim children (ignore time subdivisions)
			const unsigned n_children = (dim == 2) ? 4u : 8u;

			// Build a vector of all per-element problems (same type for all elements) and
			// run a single batch_minimize over the entire mesh.
			auto run_batch = [&](auto factory) {
				using ProblemType = decltype(factory(0));
				std::vector<ProblemType> problems;
				problems.reserve(n_elem);
				for (int e = 0; e < n_elem; ++e)
					problems.push_back(factory(e * n_per));

				Parameters params;
				params.targetPrecision = precision;
				params.constraintEpsilon.assign(1, threshold);
				params.maxIter = max_iter;
				params.requiredMinimum = 0.;
				params.minBoxWidth = 0.;
				Info info;
				auto result = batch_minimize(std::move(problems), params, &info);
				const double t_lo = lower(result);
				if (!info.success())
				{
					if (t_lo <= 0)
						logger().error("Jacobian batch_minimize gave up with step size 0 after {} iterations", info.numIterations);
					else
						logger().warn("Jacobian batch_minimize gave up after {} iterations (step={})", info.numIterations, t_lo);
				}
				if (t_lo < step)
				{
					step = t_lo;
					invalid_id = info.pathToFeasibleId ? static_cast<int>(*info.pathToFeasibleId) : -1;
					invalid_step = upper(result);
					tree = Tree{};
					build_tree(tree, info.pathToFeasible, n_children);
				}
			};

			if (dim == 2)
			{
				switch (order)
				{
				case 1:
					run_batch([&](int o) { return make_p1tri_cgv(cp1, cp2, o); });
					break;
				case 2:
					run_batch([&](int o) { return make_p2tri_cgv(cp1, cp2, o); });
					break;
				case 3:
					run_batch([&](int o) { return make_p3tri_cgv(cp1, cp2, o); });
					break;
				case 4:
					run_batch([&](int o) { return make_p4tri_cgv(cp1, cp2, o); });
					break;
				default:
					throw std::invalid_argument("Order not supported");
				}
			}
			else
			{
				switch (order)
				{
				case 1:
					run_batch([&](int o) { return make_p1tet_cgv(cp1, cp2, o); });
					break;
				case 2:
					run_batch([&](int o) { return make_p2tet_cgv(cp1, cp2, o); });
					break;
				case 3:
					run_batch([&](int o) { return make_p3tet_cgv(cp1, cp2, o); });
					break;
				default:
					throw std::invalid_argument("Order not supported");
				}
			}
			return {step, invalid_id, invalid_step, tree};
		});
#else
		log_and_throw_error("Enable Bezier or Miso library to allow robust Jacobian check!");
		return {1.0, -1, 1.0, Tree{}};
#endif
	}
} // namespace polyfem::utils
