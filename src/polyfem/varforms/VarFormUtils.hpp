#pragma once

#include <polyfem/Common.hpp>

#include <polyfem/assembler/ElementAssemblyValues.hpp>
#include <polyfem/assembler/Problem.hpp>
#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/io/Evaluator.hpp>
#include <polyfem/io/OutputData.hpp>
#include <polyfem/mesh/LocalBoundary.hpp>
#include <polyfem/utils/BoundarySampler.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MatrixUtils.hpp>
#include <polyfem/varforms/FESpace.hpp>

#include <unsupported/Eigen/SparseExtra>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace polyfem::varform::internal
{
	/// The first material if the input has a list of them.
	inline json first_material(const json &materials)
	{
		return materials.is_array() ? materials.front() : materials;
	}

	/// Turns the projection of the Hessian off in the parameters of every Newton solver.
	inline void disable_newton_psd_projection(json &solver_params)
	{
		const auto disable_for_newton = [](json &params) {
			if (!params.contains("Newton") || params["Newton"].is_null())
				params["Newton"] = json::object();
			params["Newton"]["use_psd_projection"] = false;
		};

		if (solver_params.contains("solver") && solver_params["solver"].is_array())
		{
			for (json &strategy : solver_params["solver"])
			{
				const std::string type = strategy.value("type", "");
				if (type == "Newton" || type == "SparseNewton" || type == "sparse_newton"
					|| type == "DenseNewton" || type == "dense_newton")
					disable_for_newton(strategy);
			}
		}
		else
		{
			disable_for_newton(solver_params);
		}
	}

	/// The parameters of the nonlinear solver. The matrix of a residual is not a Hessian, so it is not projected,
	/// and the residual is not the gradient of the value of the problem, so the line search only compares its norms.
	inline json solver_params_for_residual_mode(const json &solver_params, const bool is_residual)
	{
		json params = solver_params;
		if (is_residual)
		{
			disable_newton_psd_projection(params);
			params["line_search"]["method"] = "ResidualBacktracking";
		}
		return params;
	}

	/// Block-diagonal matrix with the blocks a and b.
	inline StiffnessMatrix block_diag(const StiffnessMatrix &a, const StiffnessMatrix &b)
	{
		std::vector<Eigen::Triplet<double>> entries;
		entries.reserve(a.nonZeros() + b.nonZeros());

		for (int k = 0; k < a.outerSize(); ++k)
			for (StiffnessMatrix::InnerIterator it(a, k); it; ++it)
				entries.emplace_back(it.row(), it.col(), it.value());

		for (int k = 0; k < b.outerSize(); ++k)
			for (StiffnessMatrix::InnerIterator it(b, k); it; ++it)
				entries.emplace_back(a.rows() + it.row(), a.cols() + it.col(), it.value());

		StiffnessMatrix out(a.rows() + b.rows(), a.cols() + b.cols());
		out.setFromTriplets(entries.begin(), entries.end());
		out.makeCompressed();
		return out;
	}

	/// Identity of the given size in place of a mass matrix that is not assembled.
	inline StiffnessMatrix identity_mass(const int size)
	{
		return utils::sparse_identity(size, size);
	}

	/// Points of an element where gradients are evaluated. The bases of pyramids are rational, their
	/// gradients lose all digits close to the apex, where the limit depends on the direction.
	inline Eigen::MatrixXd gradient_points(const mesh::Mesh &mesh, const int element_id, const Eigen::MatrixXd &local_points)
	{
		Eigen::MatrixXd points = local_points;
		if (mesh.is_pyramid(element_id))
			points.col(2) = points.col(2).cwiseMin(1 - 1e-2);
		return points;
	}

	inline bool sample_scalar_field(
		const mesh::Mesh &mesh,
		const std::vector<basis::ElementBases> &field_bases,
		const std::vector<basis::ElementBases> &gbases,
		const io::OutputSample &sample,
		const Eigen::MatrixXd &dof_values,
		Eigen::MatrixXd &values,
		Eigen::MatrixXd *gradients = nullptr)
	{
		if (dof_values.size() <= 0)
			return false;

		const bool has_element_samples =
			sample.local_points.rows() > 0
			&& sample.local_points.rows() == sample.element_ids.size();

		if (has_element_samples)
		{
			values.resize(sample.local_points.rows(), 1);
			if (gradients)
				gradients->resize(sample.local_points.rows(), mesh.dimension());
			for (int i = 0; i < sample.local_points.rows(); ++i)
			{
				const int element_id = sample.element_ids(i);
				if (element_id < 0)
				{
					values(i) = 0;
					if (gradients)
						gradients->row(i).setZero();
					continue;
				}

				Eigen::MatrixXd local_sol, local_grad;
				io::Evaluator::interpolate_at_local_vals(
					mesh, 1, field_bases, gbases,
					element_id, sample.local_points.row(i), dof_values, local_sol, local_grad);
				values(i) = local_sol(0);
				if (gradients)
					gradients->row(i) = local_grad;
			}
			return true;
		}

		if (sample.node_ids.size() > 0)
		{
			values.resize(sample.node_ids.size(), 1);
			for (int i = 0; i < sample.node_ids.size(); ++i)
			{
				const int node_id = sample.node_ids(i);
				if (node_id < 0 || node_id >= dof_values.rows())
					return false;
				values(i) = dof_values(node_id);
			}
			return true;
		}

		return false;
	}

	inline void expand_primary_matrix(
		const int full_size,
		const StiffnessMatrix &primary,
		StiffnessMatrix &expanded)
	{
		std::vector<Eigen::Triplet<double>> blocks;
		blocks.reserve(primary.nonZeros());
		for (int k = 0; k < primary.outerSize(); ++k)
		{
			for (StiffnessMatrix::InnerIterator it(primary, k); it; ++it)
				blocks.emplace_back(it.row(), it.col(), it.value());
		}

		expanded.resize(full_size, full_size);
		expanded.setFromTriplets(blocks.begin(), blocks.end());
		expanded.makeCompressed();
	}

	/// Append the reference solution at the samples and the distance of the sampled solution from it.
	inline void append_exact_solution(
		const assembler::Problem &problem,
		const io::OutputSample &sample,
		const io::OutputFieldOptions &options,
		const Eigen::MatrixXd &values,
		std::vector<io::OutputField> &fields)
	{
		if (!problem.has_exact_sol() || sample.points.rows() != values.rows())
			return;

		Eigen::MatrixXd exact;
		problem.exact(sample.points, sample.time, exact);
		if (exact.rows() != values.rows() || exact.cols() != values.cols())
			return;

		if (options.export_field("exact"))
			fields.push_back({"exact", exact, io::OutputField::Association::Point});
		if (options.export_field("error"))
			fields.push_back({"error", (values - exact).rowwise().norm(), io::OutputField::Association::Point});
	}

	/// Write a matrix in the Matrix Market format, nothing if the path is empty.
	inline void write_matrix_market(const std::string &path, const StiffnessMatrix &matrix)
	{
		if (!path.empty() && !Eigen::saveMarket(matrix, path))
			logger().error("Failed to write to file: {}", path);
	}

	/// Throws if an entry of one of these lists of boundary_conditions names the FE space.
	inline void reject_conditions_on_space(
		const json &args,
		const std::vector<std::string> &fields,
		const int fe_space_id,
		const std::string &reason)
	{
		const json conditions = args.value("boundary_conditions", json::object());
		for (const std::string &field : fields)
		{
			if (!conditions.contains(field) || !conditions[field].is_array())
				continue;
			for (const json &entry : conditions[field])
				if (entry.is_object() && entry.value("fe_space", -1) == fe_space_id)
					log_and_throw_error("boundary_conditions.{} with fe_space {} is not supported: {}", field, fe_space_id, reason);
		}
	}

	/// Whether the pressure of a flow is determined only up to a constant. A constant pressure does
	/// work on a free velocity dof if the integral of phi_i * n over the boundary is not zero.
	inline bool is_pressure_level_free(
		const mesh::Mesh &mesh,
		const FESpace &velocity_space,
		const VarFormBoundaryState &boundary,
		const QuadratureOrders &boundary_samples)
	{
		const int dim = mesh.dimension();
		std::vector<bool> is_fixed(velocity_space.n_bases * dim, false);
		for (const int dof : boundary.boundary_nodes)
			is_fixed[dof] = true;

		Eigen::VectorXd integral = Eigen::VectorXd::Zero(is_fixed.size());
		Eigen::VectorXd absolute = Eigen::VectorXd::Zero(is_fixed.size());
		assembler::ElementAssemblyValues vals;
		Eigen::MatrixXd uv, points, normals;
		Eigen::VectorXd weights;
		for (const mesh::LocalBoundary &lb : boundary.total_local_boundary)
		{
			const int e = lb.element_id();
			for (int i = 0; i < lb.size(); ++i)
			{
				if (!utils::BoundarySampler::boundary_quadrature(lb, boundary_samples, mesh, i, false, uv, points, normals, weights))
					continue;
				vals.compute(e, mesh.is_volume(), points, velocity_space.basis_list()[e], velocity_space.geometry_basis_list()[e]);
				for (int q = 0; q < weights.size(); ++q)
				{
					const Eigen::RowVectorXd normal = (normals.row(q) * vals.jac_it[q]).normalized();
					for (const assembler::AssemblyValues &phi : vals.basis_values)
						for (const auto &global : phi.global)
							for (int d = 0; d < dim; ++d)
							{
								const double value = global.val * phi.val(q) * weights(q);
								integral(global.index * dim + d) += value * normal(d);
								absolute(global.index * dim + d) += std::abs(value);
							}
				}
			}
		}

		// The bases of interior nodes are zero on the boundary only up to roundoff
		const double roundoff = 1e-12 * (absolute.size() > 0 ? absolute.maxCoeff() : 0.);
		for (int dof = 0; dof < integral.size(); ++dof)
			if (!is_fixed[dof] && std::abs(integral(dof)) > std::max(roundoff, 1e-8 * absolute(dof)))
				return false;
		return true;
	}

	/// Throws if x is not a solution of A x = b, for example because the linear solver needs a
	/// positive definite matrix. The term with the norm of A allows for the roundoff of a direct solver.
	inline void check_linear_solution(
		const StiffnessMatrix &A,
		const Eigen::VectorXd &x,
		const Eigen::VectorXd &b,
		const std::string &solver_name)
	{
		const double error = (A * x - b).norm();
		logger().debug("Solver error: {}", error);
		if (!(error <= 1e-4 * b.norm() + 1e-10 * A.norm() * x.norm()))
			log_and_throw_error(
				"The linear solver {} did not solve the system: the norm of the residual is {}, the one of the right-hand side {}. "
				"Select another solver with /solver/linear/solver, for example Eigen::SparseLU.",
				solver_name, error, b.norm());
	}
} // namespace polyfem::varform::internal
