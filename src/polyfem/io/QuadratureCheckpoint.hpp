#pragma once

#include <polyfem/io/Checkpoint.hpp>
#include <polyfem/solver/forms/BernsteinValidityForm.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/assembler/AssemblyValsCache.hpp>
#include <algorithm>
#include <set>

namespace polyfem::io
{
	// Subdivision paths determine the exact Jensen integration domains. Reuse
	// child() to reconstruct their matrices, vertices and degenerate corners.
	struct BernsteinCheckpoint
	{
		using Form = solver::BernsteinValidityForm;
		static constexpr auto path = "/checkpoint/state/bernstein_leaf_paths";

		static void save(CheckpointWriter &writer, const Form &form)
		{
			std::vector<int> data{1, form.dim_, form.order_, int(form.elements_.size()), int(form.quad_w_.size())};
			for (const auto &element : form.elements_)
			{
				data.push_back(int(element.leaves.size()));
				for (const auto &leaf : element.leaves)
				{
					data.push_back(int(leaf.path.size()));
					data.insert(data.end(), leaf.path.begin(), leaf.path.end());
				}
			}
			writer.write_int_vector(path, data);
		}

		static void restore(const CheckpointReader &reader, Form &form)
		{
			if (!reader.exists(path))
			{
				logger().warn("No Bernstein paths in checkpoint. Recertifying from root elements.");
				return;
			}
			const auto data = reader.read_int_vector(path);
			size_t i = 0;
			auto next = [&]() {
				if (i >= data.size())
					log_and_throw_error("Truncated Bernstein checkpoint.");
				return data[i++];
			};
			if (next() != 1 || next() != form.dim_ || next() != form.order_
				|| next() != int(form.elements_.size()) || next() != form.quad_w_.size() || form.initialized_)
				log_and_throw_error("Incompatible Bernstein checkpoint.");
			const int arity = 1 << form.dim_;
			for (auto &element : form.elements_)
			{
				const int count = next();
				if (count < 1 || size_t(count) > data.size() - i)
					log_and_throw_error("Invalid Bernstein leaf count.");
				std::set<Form::Path> branches, leaves;
				std::vector<Form::Leaf> restored;
				for (int l = 0; l < count; ++l)
				{
					const int depth = next();
					if (depth < 0 || depth > std::max(form.params_.max_depth, form.params_.certify_depth))
						log_and_throw_error("Invalid Bernstein path depth.");
					auto leaf = element.leaves.front();
					for (int d = 0; d < depth; ++d)
					{
						const int c = next();
						if (c < 0 || c >= arity || leaves.count(leaf.path))
							log_and_throw_error("Invalid Bernstein child path.");
						branches.insert(leaf.path);
						leaf = form.child(leaf, c);
					}
					if (branches.count(leaf.path) || !leaves.insert(leaf.path).second)
						log_and_throw_error("Overlapping Bernstein leaves.");
					restored.push_back(std::move(leaf));
				}
				if (leaves.size() != 1 + (arity - 1) * branches.size())
					log_and_throw_error("Incomplete Bernstein partition.");
				// init() consumes a stack. Preserve summation order while still
				// running its collapse check and certification on the loaded state.
				std::reverse(restored.begin(), restored.end());
				element.leaves = std::move(restored);
			}
			if (i != data.size())
				log_and_throw_error("Trailing Bernstein checkpoint data.");
			logger().info("Restored {} Bernstein leaves before certification", form.n_leaves());
		}
	};
}

namespace polyfem::io
{
	// For ordinary conservative AMIPS, finish() clears the refinement trees
	// but leaves the live point sets on the bases. Save that same state.
	struct AdaptiveRuleCheckpoint
	{
		static constexpr auto path = "/checkpoint/state/quadrature";
		static constexpr auto counts = "/checkpoint/state/quadrature_sizes";

		static void save(CheckpointWriter &writer, const std::vector<basis::ElementBases> &bases)
		{
			std::vector<int> sizes;
			std::vector<double> values;
			for (const auto &basis : bases)
			{
				quadrature::Quadrature q;
				basis.compute_quadrature(q);
				sizes.push_back(q.size());
				values.insert(values.end(), q.points.data(), q.points.data() + q.points.size());
				values.insert(values.end(), q.weights.data(), q.weights.data() + q.size());
			}
			writer.write_int_vector(counts, sizes);
			writer.write_vector(path, values);
		}

		static void restore(const CheckpointReader &reader, int dim, std::vector<basis::ElementBases> &bases,
							const std::vector<basis::ElementBases> &geometry, assembler::AssemblyValsCache &cache)
		{
			const auto sizes = reader.read_int_vector(counts);
			const auto values = reader.read_vector(path);
			if (sizes.size() != bases.size())
				log_and_throw_error("Quadrature element count mismatch.");
			size_t i = 0;
			for (size_t e = 0; e < bases.size(); ++e)
			{
				const int n = sizes[e];
				if (n <= 0 || size_t(n) > (values.size() - i) / (dim + 1))
					log_and_throw_error("Invalid quadrature size.");
				quadrature::Quadrature q;
				q.points = Eigen::Map<const Eigen::MatrixXd>(values.data() + i, n, dim);
				i += size_t(n) * dim;
				q.weights = Eigen::Map<const Eigen::VectorXd>(values.data() + i, n);
				i += n;
				if (!q.points.allFinite() || !q.weights.allFinite() || q.weights.minCoeff() <= 0)
					log_and_throw_error("Invalid checkpoint quadrature.");
				bases[e].set_quadrature([q](quadrature::Quadrature &rule) { rule = q; });
				if (cache.is_initialized())
					cache.update(e, dim == 3, bases[e], geometry[e]);
			}
			if (i != values.size())
				log_and_throw_error("Trailing quadrature values.");
			logger().info("Restored {} AMIPS quadrature points", values.size() / (dim + 1));
		}
	};
}
