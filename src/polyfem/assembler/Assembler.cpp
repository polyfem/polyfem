#include "Assembler.hpp"
#include "MatParams.hpp"

#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <igl/Timer.h>

#include <ipc/utils/eigen_ext.hpp>

#include <algorithm>
#include <cmath>
#include <set>
#include <type_traits>
#include <utility>

namespace polyfem::assembler
{
	using namespace basis;
	using namespace quadrature;
	using namespace utils;

	const MatrixNd &ElasticityAssembler::OutputStress::inverse()
	{
		if (!inverse_ready_)
		{
			inverse_ = deformation_.inverse();
			inverse_ready_ = true;
		}
		return inverse_;
	}

	double ElasticityAssembler::OutputStress::determinant()
	{
		if (!determinant_ready_)
		{
			determinant_ = native_type == ElasticityTensorType::PK1
							   ? utils::determinant(deformation_)
							   : deformation_.determinant();
			determinant_ready_ = true;
		}
		return determinant_;
	}

	const MatrixNd &ElasticityAssembler::OutputStress::tensor(const ElasticityTensorType type)
	{
		if (type == ElasticityTensorType::F)
			return deformation_;
		if (type == native_type)
			return native;
		// Preserve the existing Cauchy-to-PK behavior for NaN inputs.
		if (native_type == ElasticityTensorType::CAUCHY && (native.hasNaN() || deformation_.hasNaN()))
			return deformation_;
		const int index = static_cast<int>(type);
		assert(index >= 0 && index < 3);
		if (!computed_[index])
		{
			if (native_type == ElasticityTensorType::PK1)
			{
				if (type == ElasticityTensorType::CAUCHY)
					tensors_[index] = (native * deformation_.transpose()) / determinant();
				else
					tensors_[index] = inverse() * native;
			}
			else if (type == ElasticityTensorType::PK1)
				tensors_[index] = determinant() * native * inverse().transpose();
			else
				tensors_[index] = determinant() * inverse() * native * inverse().transpose();
			computed_[index] = true;
		}
		return tensors_[index];
	}

	bool ElasticityAssembler::evaluate_output_stress(
		const OutputData &data, const bool need_stress, const bool need_energy,
		const std::function<void(Eigen::Index, OutputStress &)> &emit) const
	{
		assert(data.fun.cols() == 1);
		ElementAssemblyValues vals;
		vals.compute(data.el_id, size() == 3, data.local_pts, data.bs, data.gbs);
		MatrixNd gradient(size(), size());
		for (Eigen::Index p = 0; p < data.local_pts.rows(); ++p)
		{
			gradient.setZero();
			for (int j = 0; j < data.bs.bases.size(); ++j)
				for (int d = 0; d < size(); ++d)
					for (const auto &global : data.bs.bases[j].global())
						gradient.row(d) += global.val * vals.basis_values[j].grad.row(p) * data.fun(global.index * size() + d);
			gradient = (gradient * vals.jac_it[p]).eval();
			const MatrixNd deformation = MatrixNd::Identity(size(), size()) + gradient;
			OutputStress stress(deformation);
			stress.needs_stress = need_stress;
			stress.needs_energy = need_energy;
			if (data.free_stretch && (need_stress || need_energy))
			{
				const double stretch = (*data.free_stretch)(p);
				const MatrixNd elastic_deformation = deformation / stretch;
				OutputStress elastic(elastic_deformation);
				elastic.needs_stress = need_stress;
				elastic.needs_energy = need_energy;
				if (!compute_output_stress(data, vals, p, elastic_deformation - MatrixNd::Identity(size(), size()), elastic))
					return false;
				stress.energy = elastic.energy;
				stress.has_stress = elastic.has_stress;
				if (need_stress && elastic.has_stress)
				{
					stress.native = elastic.tensor(ElasticityTensorType::PK1) / stretch;
					stress.native_type = ElasticityTensorType::PK1;
				}
			}
			else if ((need_stress || need_energy) && !compute_output_stress(data, vals, p, gradient, stress))
				return false;
			emit(p, stress);
		}
		return true;
	}

	void ElasticityAssembler::assign_stress_tensor(
		const OutputData &data, const int all_size, const ElasticityTensorType &type,
		Eigen::MatrixXd &all, const std::function<Eigen::MatrixXd(const Eigen::MatrixXd &)> &fun) const
	{
		all.resize(data.local_pts.rows(), all_size);
		Eigen::MatrixXd tensor(size(), size());
		const bool supported = evaluate_output_stress(data, type != ElasticityTensorType::F && type != ElasticityTensorType::ENERGY,
													  type == ElasticityTensorType::ENERGY, [&](Eigen::Index p, OutputStress &stress) {
														  if (type == ElasticityTensorType::ENERGY)
															  all(p, 0) = stress.energy;
														  else if (type != ElasticityTensorType::F && !stress.has_stress)
															  all.row(p).setConstant(std::nan(""));
														  else
														  {
															  tensor = stress.tensor(type);
															  all.row(p) = fun(tensor);
														  }
													  });
		if (!supported)
			log_and_throw_error("Output stress is not implemented by {}", name());
	}

	void ElasticityAssembler::compute_scalar_value(const OutputData &data, std::vector<NamedMatrix> &result) const
	{
		compute_output_values(data, &result, nullptr);
	}

	void ElasticityAssembler::compute_tensor_value(const OutputData &data, std::vector<NamedMatrix> &result) const
	{
		compute_output_values(data, nullptr, &result);
	}

	void ElasticityAssembler::compute_output_values(
		const OutputData &data, std::vector<NamedMatrix> *scalar, std::vector<NamedMatrix> *tensor) const
	{
		if (!scalar && !tensor)
			return;
		if (scalar)
		{
			scalar->clear();
			scalar->emplace_back("von_mises", Eigen::MatrixXd(data.local_pts.rows(), 1));
		}
		if (tensor)
		{
			tensor->clear();
			for (const char *field : {"cauchy_stress", "pk1_stress", "pk2_stress", "F"})
				tensor->emplace_back(field, Eigen::MatrixXd(data.local_pts.rows(), size() * size()));
			tensor->emplace_back("energy", Eigen::MatrixXd(data.local_pts.rows(), 1));
		}
		const bool supported = evaluate_output_stress(data, true, tensor != nullptr, [&](Eigen::Index p, OutputStress &stress) {
			if (scalar)
				(*scalar)[0].second(p) = stress.has_stress
											 ? von_mises_stress_for_stress_tensor(stress.tensor(ElasticityTensorType::CAUCHY))
											 : std::nan("");
			if (tensor)
			{
				for (int k = 0; k < 3; ++k)
				{
					if (stress.has_stress)
					{
						const auto &value = stress.tensor(static_cast<ElasticityTensorType>(k));
						(*tensor)[k].second.row(p) = Eigen::Map<const Eigen::RowVectorXd>(value.data(), size() * size());
					}
					else
						(*tensor)[k].second.row(p).setConstant(std::nan(""));
				}
				const auto &F = stress.deformation();
				(*tensor)[3].second.row(p) = Eigen::Map<const Eigen::RowVectorXd>(F.data(), size() * size());
				(*tensor)[4].second(p) = stress.energy;
			}
		});
		if (!supported)
		{
			if (scalar)
				compute_von_mises_stresses(data, (*scalar)[0].second);
			if (tensor)
			{
				for (int k = 0; k < 4; ++k)
					compute_stress_tensor(data, static_cast<ElasticityTensorType>(k), (*tensor)[k].second);
				compute_energy_density(data, (*tensor)[4].second);
			}
		}
	}

	namespace
	{
		template <int Dimension, int BasisCount, typename Matrix>
		void add_unit_weight_hessian(const Eigen::MatrixBase<Matrix> &hessian,
									 const int n_bases, const int dimension, SparseMatrixCache::CachedElementWriter writer)
		{
			const int nb = BasisCount == Eigen::Dynamic ? n_bases : BasisCount;
			const int dim = Dimension == Eigen::Dynamic ? dimension : Dimension;
			// Match the basis-pair/component order used to build the sparse mapping.
			for (int i = 0; i < nb; ++i)
				for (int j = 0; j < nb; ++j)
					for (int n = 0; n < dim; ++n)
						for (int m = 0; m < dim; ++m)
							writer.add(hessian(i * dim + m, j * dim + n));
		}

		class LocalThreadMatStorage
		{
		public:
			std::unique_ptr<MatrixCache> cache = nullptr;
			ElementAssemblyValues vals;
			QuadratureVector da;
			LocalHessian hessian;

			LocalThreadMatStorage() = delete;

			LocalThreadMatStorage(const int buffer_size, const int rows, const int cols)
			{
				init(buffer_size, rows, cols);
			}

			LocalThreadMatStorage(const int buffer_size, const MatrixCache &c)
			{
				init(buffer_size, c);
			}

			LocalThreadMatStorage(const LocalThreadMatStorage &other)
				: cache(other.cache->copy()), vals(other.vals), da(other.da), hessian(other.hessian)
			{
			}

			LocalThreadMatStorage &operator=(const LocalThreadMatStorage &other)
			{
				assert(other.cache != nullptr);
				cache = other.cache->copy();
				vals = other.vals;
				da = other.da;
				hessian = other.hessian;
				return *this;
			}

			void init(const int buffer_size, const int rows, const int cols)
			{
				// assert(rows == cols);
				// cache = std::make_unique<DenseMatrixCache>();
				auto sparse_cache = std::make_unique<SparseMatrixCache>();
				sparse_cache->disable_mapping(); // these matrices are assembled once
				cache = std::move(sparse_cache);
				cache->reserve(buffer_size);
				cache->init(rows, cols);
			}

			void init(const int buffer_size, const MatrixCache &c)
			{
				if (cache == nullptr)
					cache = c.copy();
				cache->reserve(buffer_size);
				cache->init(c);
			}
		};

		class LocalThreadVecStorage
		{
		public:
			Eigen::MatrixXd vec;
			ElementAssemblyValues vals;
			QuadratureVector da;

			LocalThreadVecStorage(const int size)
			{
				vec.resize(size, 1);
				vec.setZero();
			}
		};

		class LocalThreadScalarStorage
		{
		public:
			double val;
			ElementAssemblyValues vals;
			QuadratureVector da;

			LocalThreadScalarStorage()
			{
				val = 0;
			}
		};

		void split_mixed_solution(
			const MixedNLAssembler::SolutionSplitter &split_solution,
			const Eigen::MatrixXd &x,
			const int phi_ndof,
			const int psi_ndof,
			Eigen::MatrixXd &x_phi,
			Eigen::MatrixXd &x_psi)
		{
			assert(split_solution);

			split_solution(x, x_phi, x_psi);

			assert(x_phi.rows() == phi_ndof);
			assert(x_phi.cols() == 1);
			assert(x_psi.rows() == psi_ndof);
			assert(x_psi.cols() == 1);
		}

		void split_mixed_previous_solution(
			const MixedNLAssembler::SolutionSplitter &split_solution,
			const Eigen::MatrixXd &x,
			const int phi_ndof,
			const int psi_ndof,
			Eigen::MatrixXd &x_phi,
			Eigen::MatrixXd &x_psi)
		{
			if (x.size() == 0)
			{
				x_phi.resize(0, 1);
				x_psi.resize(0, 1);
				return;
			}

			split_mixed_solution(split_solution, x, phi_ndof, psi_ndof, x_phi, x_psi);
		}

		std::pair<const ElementAssemblyValues &, const ElementAssemblyValues &> compute_mixed_element_values(
			const int el_index,
			const bool is_volume,
			const ElementBases &psi_basis,
			const ElementBases &phi_basis,
			const ElementBases &gbasis,
			const AssemblyValsCache &psi_cache,
			const AssemblyValsCache &phi_cache,
			ElementAssemblyValues &psi_scratch,
			ElementAssemblyValues &phi_scratch)
		{
			const auto *psi_vals = &psi_cache.get_or_compute(el_index, is_volume, psi_basis, gbasis, psi_scratch);
			const auto *phi_vals = &phi_cache.get_or_compute(el_index, is_volume, phi_basis, gbasis, phi_scratch);

			const auto same_quadrature = [&]() {
				if (psi_vals->quadrature.weights.size() != phi_vals->quadrature.weights.size())
					return false;
				if (psi_vals->quadrature.points.rows() != phi_vals->quadrature.points.rows()
					|| psi_vals->quadrature.points.cols() != phi_vals->quadrature.points.cols())
					return false;
				return (psi_vals->quadrature.points - phi_vals->quadrature.points).cwiseAbs().maxCoeff() < 1e-14;
			};

			if (same_quadrature())
				return {*psi_vals, *phi_vals};

			if (phi_vals->quadrature.weights.size() >= psi_vals->quadrature.weights.size())
			{
				const Quadrature quadrature = phi_vals->quadrature;
				psi_scratch.compute(el_index, is_volume, quadrature.points, psi_basis, gbasis);
				psi_scratch.quadrature = quadrature;
				psi_vals = &psi_scratch;
			}
			else
			{
				const Quadrature quadrature = psi_vals->quadrature;
				phi_scratch.compute(el_index, is_volume, quadrature.points, phi_basis, gbasis);
				phi_scratch.quadrature = quadrature;
				phi_vals = &phi_scratch;
			}

			assert(psi_vals->quadrature.weights.size() == phi_vals->quadrature.weights.size());
			assert(psi_vals->quadrature.points.rows() == phi_vals->quadrature.points.rows());
			return {*psi_vals, *phi_vals};
		}
	} // namespace

	void Assembler::set_materials(const std::vector<int> &body_ids, const json &body_params, const Units &units, const io::ResourceIO &resources)
	{
		if (!body_params.is_array())
		{
			this->add_multimaterial(0, body_params, units, resources);
			return;
		}

		std::map<int, json> materials;
		for (int i = 0; i < body_params.size(); ++i)
		{
			json mat = body_params[i];
			json id = mat["id"];
			if (id.is_array())
			{
				for (int j = 0; j < id.size(); ++j)
					materials[id[j]] = mat;
			}
			else
			{
				const int mid = id;
				materials[mid] = mat;
			}
		}

		std::set<int> missing;
		for (const int bid : body_ids)
			if (materials.count(bid) == 0)
				missing.insert(bid);
		if (!missing.empty())
			log_and_throw_error("Missing material parameters for the bodies {}", fmt::join(missing, ", "));

		std::map<int, int> body_element_count;
		std::vector<int> eid_to_eid_in_body(body_ids.size());
		for (int e = 0; e < body_ids.size(); ++e)
		{
			const int bid = body_ids[e];
			body_element_count.try_emplace(bid, 0);
			eid_to_eid_in_body[e] = body_element_count[bid]++;
		}

		for (int e = 0; e < body_ids.size(); ++e)
		{
			json tmp = materials.at(body_ids[e]);
			tmp[MATERIAL_ELEMENT_INDEX] = eid_to_eid_in_body[e];
			this->add_multimaterial(e, tmp, units, resources);
		}
	}

	LinearAssembler::LinearAssembler()
	{
	}

	void LinearAssembler::assemble(
		const bool is_volume,
		const int n_basis,
		const std::vector<ElementBases> &bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &cache,
		const double t,
		StiffnessMatrix &stiffness,
		const bool is_mass) const
	{
		assert(size() > 0);

		const long int max_triplets_size = long(1e7);
		const long int buffer_size = std::min(long(max_triplets_size), long(n_basis) * size());
		// #ifdef POLYFEM_WITH_TBB
		// 		buffer_size /= tbb::task_scheduler_init::default_num_threads();
		// #endif
		// logger().trace("buffer_size {}", buffer_size);
		try
		{
			stiffness.resize(n_basis * size(), n_basis * size());
			stiffness.setZero();

			auto storage = create_thread_storage(LocalThreadMatStorage(buffer_size, stiffness.rows(), stiffness.cols()));

			const int n_bases = int(bases.size());
			igl::Timer timer;
			timer.start();
			assert(cache.is_mass() == is_mass);

			// (potentially parallel) loop over elements
			// Note that n_bases is the number of elements since ach ElementBases object stores
			// all local basis functions on a given element
			maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
				LocalThreadMatStorage &local_storage = get_local_thread_storage(storage, thread_id);

				for (int e = start; e < end; ++e)
				{
					const ElementAssemblyValues &vals = cache.get_or_compute(e, is_volume, bases[e], gbases[e], local_storage.vals);

					const Quadrature &quadrature = vals.quadrature;

					assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
					local_storage.da = vals.det.array() * quadrature.weights.array();
					const int n_loc_bases = int(vals.basis_values.size());

					for (int i = 0; i < n_loc_bases; ++i)
					{
						// const AssemblyValues &values_i = vals.basis_values[i];
						// const Eigen::MatrixXd &gradi = values_i.grad_t_m;
						const auto &global_i = vals.basis_values[i].global;

						// loop over other bases up to the current one, taking advantage of symmetry
						for (int j = 0; j <= i; ++j)
						{
							// const AssemblyValues &values_j = vals.basis_values[j];
							// const Eigen::MatrixXd &gradj = values_j.grad_t_m;
							const auto &global_j = vals.basis_values[j].global;

							// compute local entry in stiffness matrix
							const auto stiffness_val = assemble(LinearAssemblerData(vals, t, i, j, local_storage.da));
							assert(stiffness_val.size() == size() * size());

							// igl::Timer t1; t1.start();
							// loop over dimensions of the problem
							for (int n = 0; n < size(); ++n)
							{
								for (int m = 0; m < size(); ++m)
								{
									const double local_value = stiffness_val(n * size() + m);

									// loop over the global nodes corresponding to local element (useful for non-conforming cases)
									for (size_t ii = 0; ii < global_i.size(); ++ii)
									{
										const auto gi = global_i[ii].index * size() + m;
										const auto wi = global_i[ii].val;

										for (size_t jj = 0; jj < global_j.size(); ++jj)
										{
											const auto gj = global_j[jj].index * size() + n;
											const auto wj = global_j[jj].val;

											// add local value to the global matrix (weighted by corresponding nodes)
											local_storage.cache->add_value(e, gi, gj, local_value * wi * wj);
											if (j < i)
											{
												local_storage.cache->add_value(e, gj, gi, local_value * wj * wi);
											}

											if (local_storage.cache->entries_size() >= max_triplets_size)
											{
												local_storage.cache->prune();
												logger().trace("cleaning memory. Current storage: {}. mat nnz: {}", local_storage.cache->capacity(), local_storage.cache->non_zeros());
											}
										}
									}
								}
							}

							// t1.stop();
							// if (!vals.has_parameterization) { logger().trace("-- t1: " {}, t1.getElapsedTime()); }
						}
					}

					// timer.stop();
					// if (!vals.has_parameterization) { logger().trace("-- Timer: {}", timer.getElapsedTime()); }
				}
			});

			timer.stop();
			logger().trace("done separate assembly {}s...", timer.getElapsedTime());

			// Assemble the stiffness matrix by concatenating the tuples in each local storage

			// Collect thread storages
			std::vector<LocalThreadMatStorage *> storages(storage.size());
			long int index = 0;
			for (auto &local_storage : storage)
			{
				storages[index++] = &local_storage;
			}

			timer.start();
			maybe_parallel_for(storages.size(), [&](int i) {
				storages[i]->cache->prune();
			});
			timer.stop();
			logger().trace("done pruning triplets {}s...", timer.getElapsedTime());

			// Prepares for parallel concatenation
			std::vector<long int> offsets(storage.size());

			index = 0;
			long int triplet_count = 0;
			for (auto &local_storage : storage)
			{
				offsets[index++] = triplet_count;
				triplet_count += local_storage.cache->triplet_count();
			}

			std::vector<Eigen::Triplet<double>> triplets;

			assert(storages.size() >= 1);
			if (storages[0]->cache->is_dense())
			{
				timer.start();
				// Serially merge local storages
				Eigen::MatrixXd tmp(stiffness);
				for (const LocalThreadMatStorage &local_storage : storage)
					tmp += dynamic_cast<const DenseMatrixCache &>(*local_storage.cache).mat();
				stiffness = tmp.sparseView();
				stiffness.makeCompressed();
				timer.stop();

				logger().trace("Serial assembly time: {}s...", timer.getElapsedTime());
			}
			else if (triplet_count >= triplets.max_size())
			{
				// Serial fallback version in case the vector of triplets cannot be allocated

				logger().warn("Cannot allocate space for triplets, switching to serial assembly.");

				timer.start();
				// Serially merge local storages
				for (LocalThreadMatStorage &local_storage : storage)
					stiffness += local_storage.cache->get_matrix(false); // will also prune
				stiffness.makeCompressed();
				timer.stop();

				logger().trace("Serial assembly time: {}s...", timer.getElapsedTime());
			}
			else
			{
				timer.start();
				triplets.resize(triplet_count);
				timer.stop();

				logger().trace("done allocate triplets {}s...", timer.getElapsedTime());
				logger().trace("Triplets Count: {}", triplet_count);

				timer.start();
				// Parallel copy into triplets
				maybe_parallel_for(storages.size(), [&](int i) {
					const SparseMatrixCache &cache = dynamic_cast<const SparseMatrixCache &>(*storages[i]->cache);
					long int offset = offsets[i];

					std::copy(cache.entries().begin(), cache.entries().end(), triplets.begin() + offset);
					offset += cache.entries().size();

					if (cache.mat().nonZeros() > 0)
					{
						long int count = 0;
						for (int k = 0; k < cache.mat().outerSize(); ++k)
						{
							for (StiffnessMatrix::InnerIterator it(cache.mat(), k); it; ++it)
							{
								assert(count < cache.mat().nonZeros());
								triplets[offset + count++] = Eigen::Triplet<double>(it.row(), it.col(), it.value());
							}
						}
					}
				});

				timer.stop();
				logger().trace("done concatenate triplets {}s...", timer.getElapsedTime());

				timer.start();
				// Sort and assemble
				stiffness.setFromTriplets(triplets.begin(), triplets.end());
				timer.stop();

				logger().trace("done setFromTriplets assembly {}s...", timer.getElapsedTime());
			}
		}
		catch (std::bad_alloc &ba)
		{
			log_and_throw_error("bad alloc {}", ba.what());
		}

		// stiffness.resize(n_basis*size(), n_basis*size());
		// stiffness.setFromTriplets(entries.begin(), entries.end());
	}

	MixedAssembler::MixedAssembler()
	{
	}

	void MixedAssembler::assemble(
		const bool is_volume,
		const int n_psi_basis,
		const int n_phi_basis,
		const std::vector<ElementBases> &psi_bases,
		const std::vector<ElementBases> &phi_bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &psi_cache,
		const AssemblyValsCache &phi_cache,
		const double t,
		StiffnessMatrix &stiffness) const
	{
		assert(size() > 0);
		assert(phi_bases.size() == psi_bases.size());

		const int max_triplets_size = int(1e7);
		const int buffer_size = std::min(long(max_triplets_size), long(std::max(n_psi_basis, n_phi_basis)) * std::max(rows(), cols()));
		// logger().debug("buffer_size {}", buffer_size);

		stiffness.resize(n_phi_basis * rows(), n_psi_basis * cols());
		stiffness.setZero();

		auto storage = create_thread_storage(LocalThreadMatStorage(buffer_size, stiffness.rows(), stiffness.cols()));

		const int n_bases = int(phi_bases.size());
		igl::Timer timer;
		timer.start();

		maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
			LocalThreadMatStorage &local_storage = get_local_thread_storage(storage, thread_id);
			ElementAssemblyValues psi_scratch, phi_scratch;

			for (int e = start; e < end; ++e)
			{
				const ElementAssemblyValues &psi_vals = psi_cache.get_or_compute(e, is_volume, psi_bases[e], gbases[e], psi_scratch);
				const ElementAssemblyValues &phi_vals = phi_cache.get_or_compute(e, is_volume, phi_bases[e], gbases[e], phi_scratch);

				const Quadrature &quadrature = phi_vals.quadrature;

				assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
				local_storage.da = phi_vals.det.array() * quadrature.weights.array();
				const int n_phi_loc_bases = int(phi_vals.basis_values.size());
				const int n_psi_loc_bases = int(psi_vals.basis_values.size());

				for (int i = 0; i < n_psi_loc_bases; ++i)
				{
					const auto &global_i = psi_vals.basis_values[i].global;

					for (int j = 0; j < n_phi_loc_bases; ++j)
					{
						const auto &global_j = phi_vals.basis_values[j].global;

						const auto stiffness_val = assemble(MixedAssemblerData(psi_vals, phi_vals, t, i, j, local_storage.da));
						assert(stiffness_val.size() == rows() * cols());

						// igl::Timer t1; t1.start();
						for (int n = 0; n < rows(); ++n)
						{
							for (int m = 0; m < cols(); ++m)
							{
								const double local_value = stiffness_val(n * cols() + m);

								for (size_t ii = 0; ii < global_i.size(); ++ii)
								{
									const auto gi = global_i[ii].index * cols() + m;
									const auto wi = global_i[ii].val;

									for (size_t jj = 0; jj < global_j.size(); ++jj)
									{
										const auto gj = global_j[jj].index * rows() + n;
										const auto wj = global_j[jj].val;

										local_storage.cache->add_value(e, gj, gi, local_value * wi * wj);

										if (local_storage.cache->entries_size() >= max_triplets_size)
										{
											local_storage.cache->prune();
											logger().debug("cleaning memory...");
										}
									}
								}
							}
						}
					}
				}
			}
		});

		timer.stop();
		logger().trace("done separate assembly {}s...", timer.getElapsedTime());

		timer.start();
		// Serially merge local storages
		for (LocalThreadMatStorage &local_storage : storage)
			stiffness += local_storage.cache->get_matrix(false); // will also prune
		stiffness.makeCompressed();
		timer.stop();
		logger().trace("done merge assembly {}s...", timer.getElapsedTime());

		// stiffness.resize(n_basis*size(), n_basis*size());
		// stiffness.setFromTriplets(entries.begin(), entries.end());
	}

	double MixedNLAssembler::assemble_energy(
		const bool is_volume,
		const int n_psi_basis,
		const int n_phi_basis,
		const std::vector<ElementBases> &psi_bases,
		const std::vector<ElementBases> &phi_bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &psi_cache,
		const AssemblyValsCache &phi_cache,
		const double t,
		const double dt,
		const Eigen::MatrixXd &x,
		const Eigen::MatrixXd &x_prev,
		const SolutionSplitter &split_solution) const
	{
		assert(size() > 0);
		assert(rows() > 0);
		assert(cols() > 0);
		assert(phi_bases.size() == psi_bases.size());
		assert(phi_bases.size() == gbases.size());

		const int phi_ndof = n_phi_basis * rows();
		const int psi_ndof = n_psi_basis * cols();
		Eigen::MatrixXd x_phi, x_psi;
		Eigen::MatrixXd x_phi_prev, x_psi_prev;
		split_mixed_solution(split_solution, x, phi_ndof, psi_ndof, x_phi, x_psi);
		split_mixed_previous_solution(split_solution, x_prev, phi_ndof, psi_ndof, x_phi_prev, x_psi_prev);

		auto storage = create_thread_storage(LocalThreadScalarStorage());
		const int n_bases = int(phi_bases.size());

		maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
			LocalThreadScalarStorage &local_storage = get_local_thread_storage(storage, thread_id);
			ElementAssemblyValues psi_scratch;

			for (int e = start; e < end; ++e)
			{
				const auto [psi_vals, phi_vals] = compute_mixed_element_values(
					e, is_volume,
					psi_bases[e], phi_bases[e], gbases[e],
					psi_cache, phi_cache,
					psi_scratch, local_storage.vals);

				const Quadrature &quadrature = phi_vals.quadrature;
				assert(psi_vals.quadrature.weights.size() == quadrature.weights.size());
				assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
				local_storage.da = phi_vals.det.array() * quadrature.weights.array();

				local_storage.val += compute_energy(
					MixedNonLinearAssemblerData(psi_vals, phi_vals, t, dt, x_phi, x_psi, x_phi_prev, x_psi_prev, local_storage.da));
			}
		});

		double res = 0;
		for (const LocalThreadScalarStorage &local_storage : storage)
			res += local_storage.val;
		return res;
	}

	Eigen::VectorXd MixedNLAssembler::assemble_energy_per_element(
		const bool is_volume,
		const int n_psi_basis,
		const int n_phi_basis,
		const std::vector<ElementBases> &psi_bases,
		const std::vector<ElementBases> &phi_bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &psi_cache,
		const AssemblyValsCache &phi_cache,
		const double t,
		const double dt,
		const Eigen::MatrixXd &x,
		const Eigen::MatrixXd &x_prev,
		const SolutionSplitter &split_solution) const
	{
		assert(size() > 0);
		assert(rows() > 0);
		assert(cols() > 0);
		assert(phi_bases.size() == psi_bases.size());
		assert(phi_bases.size() == gbases.size());

		const int phi_ndof = n_phi_basis * rows();
		const int psi_ndof = n_psi_basis * cols();
		Eigen::MatrixXd x_phi, x_psi;
		Eigen::MatrixXd x_phi_prev, x_psi_prev;
		split_mixed_solution(split_solution, x, phi_ndof, psi_ndof, x_phi, x_psi);
		split_mixed_previous_solution(split_solution, x_prev, phi_ndof, psi_ndof, x_phi_prev, x_psi_prev);

		auto storage = create_thread_storage(LocalThreadScalarStorage());
		const int n_bases = int(phi_bases.size());
		Eigen::VectorXd out(phi_bases.size());

		maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
			LocalThreadScalarStorage &local_storage = get_local_thread_storage(storage, thread_id);
			ElementAssemblyValues psi_scratch;

			for (int e = start; e < end; ++e)
			{
				const auto [psi_vals, phi_vals] = compute_mixed_element_values(
					e, is_volume,
					psi_bases[e], phi_bases[e], gbases[e],
					psi_cache, phi_cache,
					psi_scratch, local_storage.vals);

				const Quadrature &quadrature = phi_vals.quadrature;
				assert(psi_vals.quadrature.weights.size() == quadrature.weights.size());
				assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
				local_storage.da = phi_vals.det.array() * quadrature.weights.array();

				out(e) = compute_energy(
					MixedNonLinearAssemblerData(psi_vals, phi_vals, t, dt, x_phi, x_psi, x_phi_prev, x_psi_prev, local_storage.da));
			}
		});

#ifndef NDEBUG
		const double assemble_val = assemble_energy(
			is_volume, n_psi_basis, n_phi_basis,
			psi_bases, phi_bases, gbases,
			psi_cache, phi_cache, t, dt, x, x_prev, split_solution);
		assert(std::abs(assemble_val - out.sum()) < std::max(1e-10 * std::abs(assemble_val), 1e-10));
#endif

		return out;
	}

	void MixedNLAssembler::assemble_gradient(
		const bool is_volume,
		const int n_psi_basis,
		const int n_phi_basis,
		const std::vector<ElementBases> &psi_bases,
		const std::vector<ElementBases> &phi_bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &psi_cache,
		const AssemblyValsCache &phi_cache,
		const double t,
		const double dt,
		const Eigen::MatrixXd &x,
		const Eigen::MatrixXd &x_prev,
		const SolutionSplitter &split_solution,
		Eigen::MatrixXd &grad) const
	{
		assert(size() > 0);
		assert(rows() > 0);
		assert(cols() > 0);
		assert(phi_bases.size() == psi_bases.size());
		assert(phi_bases.size() == gbases.size());

		const int phi_ndof = n_phi_basis * rows();
		const int psi_ndof = n_psi_basis * cols();
		Eigen::MatrixXd x_phi, x_psi;
		Eigen::MatrixXd x_phi_prev, x_psi_prev;
		split_mixed_solution(split_solution, x, phi_ndof, psi_ndof, x_phi, x_psi);
		split_mixed_previous_solution(split_solution, x_prev, phi_ndof, psi_ndof, x_phi_prev, x_psi_prev);

		grad.resize(phi_ndof + psi_ndof, 1);
		grad.setZero();

		auto storage = create_thread_storage(LocalThreadVecStorage(grad.size()));
		const int n_bases = int(phi_bases.size());

		maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
			LocalThreadVecStorage &local_storage = get_local_thread_storage(storage, thread_id);
			ElementAssemblyValues psi_scratch;

			for (int e = start; e < end; ++e)
			{
				const auto [psi_vals, phi_vals] = compute_mixed_element_values(
					e, is_volume,
					psi_bases[e], phi_bases[e], gbases[e],
					psi_cache, phi_cache,
					psi_scratch, local_storage.vals);

				const Quadrature &quadrature = phi_vals.quadrature;
				assert(psi_vals.quadrature.weights.size() == quadrature.weights.size());
				assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
				local_storage.da = phi_vals.det.array() * quadrature.weights.array();

				const Eigen::VectorXd local_grad = compute_gradient(
					MixedNonLinearAssemblerData(psi_vals, phi_vals, t, dt, x_phi, x_psi, x_phi_prev, x_psi_prev, local_storage.da));

				const int n_phi_loc_bases = int(phi_vals.basis_values.size());
				const int n_psi_loc_bases = int(psi_vals.basis_values.size());
				assert(local_grad.size() == n_phi_loc_bases * rows() + n_psi_loc_bases * cols());

				for (int i = 0; i < n_phi_loc_bases; ++i)
				{
					const auto &global_i = phi_vals.basis_values[i].global;
					for (int d = 0; d < rows(); ++d)
					{
						const double local_value = local_grad(i * rows() + d);
						for (const auto &global : global_i)
							local_storage.vec(global.index * rows() + d) += local_value * global.val;
					}
				}

				const int local_psi_offset = n_phi_loc_bases * rows();
				for (int i = 0; i < n_psi_loc_bases; ++i)
				{
					const auto &global_i = psi_vals.basis_values[i].global;
					for (int d = 0; d < cols(); ++d)
					{
						const double local_value = local_grad(local_psi_offset + i * cols() + d);
						for (const auto &global : global_i)
							local_storage.vec(phi_ndof + global.index * cols() + d) += local_value * global.val;
					}
				}
			}
		});

		for (const LocalThreadVecStorage &local_storage : storage)
			grad += local_storage.vec;
	}

	void MixedNLAssembler::assemble_hessian(
		const bool is_volume,
		const int n_psi_basis,
		const int n_phi_basis,
		const bool project_to_psd,
		const std::vector<ElementBases> &psi_bases,
		const std::vector<ElementBases> &phi_bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &psi_cache,
		const AssemblyValsCache &phi_cache,
		const double t,
		const double dt,
		const Eigen::MatrixXd &x,
		const Eigen::MatrixXd &x_prev,
		const SolutionSplitter &split_solution,
		MatrixCache &mat_cache,
		StiffnessMatrix &hessian) const
	{
		assert(size() > 0);
		assert(rows() > 0);
		assert(cols() > 0);
		assert(phi_bases.size() == psi_bases.size());
		assert(phi_bases.size() == gbases.size());

		const int phi_ndof = n_phi_basis * rows();
		const int psi_ndof = n_psi_basis * cols();
		const int total_ndof = phi_ndof + psi_ndof;
		Eigen::MatrixXd x_phi, x_psi;
		Eigen::MatrixXd x_phi_prev, x_psi_prev;
		split_mixed_solution(split_solution, x, phi_ndof, psi_ndof, x_phi, x_psi);
		split_mixed_previous_solution(split_solution, x_prev, phi_ndof, psi_ndof, x_phi_prev, x_psi_prev);

		const int max_triplets_size = int(1e7);
		const int buffer_size = std::min(max_triplets_size, total_ndof);

		mat_cache.init(total_ndof);
		mat_cache.set_zero();

		auto storage = create_thread_storage(LocalThreadMatStorage(buffer_size, mat_cache));
		const int n_bases = int(phi_bases.size());

		maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
			LocalThreadMatStorage &local_storage = get_local_thread_storage(storage, thread_id);
			ElementAssemblyValues psi_scratch;

			for (int e = start; e < end; ++e)
			{
				const auto element_values = compute_mixed_element_values(
					e, is_volume,
					psi_bases[e], phi_bases[e], gbases[e],
					psi_cache, phi_cache,
					psi_scratch, local_storage.vals);
				const auto &psi_vals = element_values.first;
				const auto &phi_vals = element_values.second;

				const Quadrature &quadrature = phi_vals.quadrature;
				assert(psi_vals.quadrature.weights.size() == quadrature.weights.size());
				assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
				local_storage.da = phi_vals.det.array() * quadrature.weights.array();

				compute_hessian(
					MixedNonLinearAssemblerData(psi_vals, phi_vals, t, dt, x_phi, x_psi, x_phi_prev, x_psi_prev, local_storage.da), local_storage.hessian);
				local_storage.hessian.visit([&](auto &local_hessian) {
					const int n_phi_loc_bases = int(phi_vals.basis_values.size());
					const int n_psi_loc_bases = int(psi_vals.basis_values.size());
					const int local_size = n_phi_loc_bases * rows() + n_psi_loc_bases * cols();
					assert(local_hessian.rows() == local_size);
					assert(local_hessian.cols() == local_size);

					if (project_to_psd)
						local_hessian = ipc::project_to_psd(local_hessian);

					const auto local_index_data = [&](
													  const int local_index,
													  const std::vector<basis::Local2Global> *&global,
													  int &component,
													  int &component_count,
													  int &global_offset) {
						assert(local_index >= 0);
						assert(local_index < local_size);

						const int phi_local_size = n_phi_loc_bases * rows();
						if (local_index < phi_local_size)
						{
							const int basis_index = local_index / rows();
							global = &phi_vals.basis_values[basis_index].global;
							component = local_index % rows();
							component_count = rows();
							global_offset = 0;
							return;
						}

						const int psi_local_index = local_index - phi_local_size;
						const int basis_index = psi_local_index / cols();
						global = &psi_vals.basis_values[basis_index].global;
						component = psi_local_index % cols();
						component_count = cols();
						global_offset = phi_ndof;
					};

					for (int i = 0; i < local_size; ++i)
					{
						const std::vector<basis::Local2Global> *global_i = nullptr;
						int component_i = -1;
						int component_count_i = -1;
						int global_offset_i = -1;
						local_index_data(i, global_i, component_i, component_count_i, global_offset_i);

						for (int j = 0; j < local_size; ++j)
						{
							// Keep zeros: mat_cache reuses the pattern of the first assembly.
							const double local_value = local_hessian(i, j);

							const std::vector<basis::Local2Global> *global_j = nullptr;
							int component_j = -1;
							int component_count_j = -1;
							int global_offset_j = -1;
							local_index_data(j, global_j, component_j, component_count_j, global_offset_j);

							for (const auto &gi : *global_i)
							{
								const int row = global_offset_i + gi.index * component_count_i + component_i;
								for (const auto &gj : *global_j)
								{
									const int col = global_offset_j + gj.index * component_count_j + component_j;
									local_storage.cache->add_value(e, row, col, local_value * gi.val * gj.val);
								}
							}

							if (local_storage.cache->entries_size() >= max_triplets_size)
							{
								local_storage.cache->prune();
								logger().debug("cleaning memory...");
							}
						}
					}
				});
			}
		});

		for (LocalThreadMatStorage &local_storage : storage)
		{
			local_storage.cache->prune();
			mat_cache += *local_storage.cache;
		}
		hessian = mat_cache.get_matrix();
	}

	double NLAssembler::assemble_energy(
		const bool is_volume,
		const std::vector<ElementBases> &bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &cache,
		const double t,
		const double dt,
		const Eigen::MatrixXd &displacement,
		const Eigen::MatrixXd &displacement_prev) const
	{
		auto storage = create_thread_storage(LocalThreadScalarStorage());
		const int n_bases = int(bases.size());

		maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
			LocalThreadScalarStorage &local_storage = get_local_thread_storage(storage, thread_id);

			for (int e = start; e < end; ++e)
			{
				const ElementAssemblyValues &vals = cache.get_or_compute(e, is_volume, bases[e], gbases[e], local_storage.vals);

				const Quadrature &quadrature = vals.quadrature;

				assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
				local_storage.da = vals.det.array() * quadrature.weights.array();

				const double val = compute_energy(NonLinearAssemblerData(vals, t, dt, displacement, displacement_prev, local_storage.da));
				local_storage.val += val;
			}
		});

		double res = 0;
		// Serially merge local storages
		for (const LocalThreadScalarStorage &local_storage : storage)
			res += local_storage.val;
		return res;
	}

	Eigen::VectorXd NLAssembler::assemble_energy_per_element(
		const bool is_volume,
		const std::vector<ElementBases> &bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &cache,
		const double t,
		const double dt,
		const Eigen::MatrixXd &displacement,
		const Eigen::MatrixXd &displacement_prev) const
	{
		auto storage = create_thread_storage(LocalThreadScalarStorage());
		const int n_bases = int(bases.size());
		Eigen::VectorXd out(bases.size());

		maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
			LocalThreadScalarStorage &local_storage = get_local_thread_storage(storage, thread_id);

			for (int e = start; e < end; ++e)
			{
				const ElementAssemblyValues &vals = cache.get_or_compute(e, is_volume, bases[e], gbases[e], local_storage.vals);

				const Quadrature &quadrature = vals.quadrature;

				assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
				local_storage.da = vals.det.array() * quadrature.weights.array();

				const double val = compute_energy(NonLinearAssemblerData(vals, t, dt, displacement, displacement_prev, local_storage.da));
				out[e] = val;
			}
		});

#ifndef NDEBUG
		const double assemble_val = assemble_energy(
			is_volume, bases, gbases, cache, t, dt, displacement, displacement_prev);
		assert(std::abs(assemble_val - out.sum()) < std::max(1e-10 * assemble_val, 1e-10));
#endif

		return out;
	}

	void NLAssembler::assemble_gradient(
		const bool is_volume,
		const int n_basis,
		const std::vector<ElementBases> &bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &cache,
		const double t,
		const double dt,
		const Eigen::MatrixXd &displacement,
		const Eigen::MatrixXd &displacement_prev,
		Eigen::MatrixXd &rhs) const
	{
		rhs.resize(n_basis * size(), 1);
		rhs.setZero();

		auto storage = create_thread_storage(LocalThreadVecStorage(rhs.size()));

		const int n_bases = int(bases.size());

		maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
			LocalThreadVecStorage &local_storage = get_local_thread_storage(storage, thread_id);

			for (int e = start; e < end; ++e)
			{
				// igl::Timer timer; timer.start();

				const ElementAssemblyValues &vals = cache.get_or_compute(e, is_volume, bases[e], gbases[e], local_storage.vals);

				const Quadrature &quadrature = vals.quadrature;

				assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
				local_storage.da = vals.det.array() * quadrature.weights.array();
				const int n_loc_bases = int(vals.basis_values.size());

				const auto val = assemble_gradient(NonLinearAssemblerData(vals, t, dt, displacement, displacement_prev, local_storage.da));
				assert(val.size() == n_loc_bases * size());

				for (int j = 0; j < n_loc_bases; ++j)
				{
					const auto &global_j = vals.basis_values[j].global;

					// igl::Timer t1; t1.start();
					for (int m = 0; m < size(); ++m)
					{
						const double local_value = val(j * size() + m);

						for (size_t jj = 0; jj < global_j.size(); ++jj)
						{
							const auto gj = global_j[jj].index * size() + m;
							const auto wj = global_j[jj].val;

							local_storage.vec(gj) += local_value * wj;
						}
					}

					// t1.stop();
					// if (!vals.has_parameterization) { logger().trace("-- t1: ", t1.getElapsedTime()); }
				}

				// timer.stop();
				// if (!vals.has_parameterization) { logger().trace("-- Timer: ", timer.getElapsedTime()); }
			}
		});

		// Serially merge local storages
		for (const LocalThreadVecStorage &local_storage : storage)
			rhs += local_storage.vec;
	}

	void NLAssembler::assemble_hessian(
		const bool is_volume,
		const int n_basis,
		const bool project_to_psd,
		const std::vector<ElementBases> &bases,
		const std::vector<ElementBases> &gbases,
		const AssemblyValsCache &cache,
		const double t,
		const double dt,
		const Eigen::MatrixXd &displacement,
		const Eigen::MatrixXd &displacement_prev,
		MatrixCache &mat_cache,
		StiffnessMatrix &hess) const
	{
		const int dimension = size();
		const int max_triplets_size = int(1e7);
		const int buffer_size = std::min(long(max_triplets_size), long(n_basis) * size());
		// logger().trace("buffer_size {}", buffer_size);

		// hess.resize(n_basis * size(), n_basis * size());
		// hess.setZero();

		const auto *sparse_cache = dynamic_cast<const SparseMatrixCache *>(&mat_cache);
		const bool cached = sparse_cache && sparse_cache->mapping_size() > 0;

		mat_cache.init(n_basis * size());
		mat_cache.set_zero();

		auto storage = create_thread_storage(LocalThreadMatStorage(buffer_size, mat_cache));

		const int n_bases = int(bases.size());
		const bool has_basis_cache = cache.is_initialized();
		igl::Timer timer;
		timer.start();

		const auto assemble_elements = [&](auto dimension_tag) {
			constexpr int Dimension = decltype(dimension_tag)::value;
			const int dim = Dimension == Eigen::Dynamic ? dimension : Dimension;
			maybe_parallel_for(n_bases, [&](int start, int end, int thread_id) {
				LocalThreadMatStorage &local_storage = get_local_thread_storage(storage, thread_id);
				auto *cached_worker = cached ? dynamic_cast<SparseMatrixCache *>(local_storage.cache.get()) : nullptr;

				for (int e = start; e < end; ++e)
				{
					// Keep the uncached element data local to this iteration.
					ElementAssemblyValues uncached_values;
					if (!has_basis_cache)
						cache.compute(e, is_volume, bases[e], gbases[e], uncached_values);
					const ElementAssemblyValues &vals =
						has_basis_cache ? cache.cached_values(e) : uncached_values;
					auto &da = local_storage.da;

					const Quadrature &quadrature = vals.quadrature;

					assert(MAX_QUAD_POINTS == -1 || quadrature.weights.size() < MAX_QUAD_POINTS);
					da = vals.det.array() * quadrature.weights.array();
					const int n_loc_bases = int(vals.basis_values.size());

					auto &local_hessian = local_storage.hessian;
					assemble_hessian(NonLinearAssemblerData(vals, t, dt, displacement, displacement_prev, da), local_hessian);
					local_hessian.visit([&](auto &stiffness_val) {
						assert(stiffness_val.rows() == n_loc_bases * dim);
						assert(stiffness_val.cols() == n_loc_bases * dim);

						if (project_to_psd)
							stiffness_val = ipc::project_to_psd(stiffness_val);

						// bool has_nan = false;
						// for(int k = 0; k < stiffness_val.size(); ++k)
						// {
						// 	if(std::isnan(stiffness_val(k)))
						// 	{
						// 		has_nan = true;
						// 		break;
						// 	}
						// }

						// if(has_nan)
						// {
						// 	local_storage.entries.emplace_back(0, 0, std::nan(""));
						// 	break;
						// }

						// Visit contributions in the same order used to build the sparse mapping.
						const auto scatter_element = [&](auto add_value) {
							for (int i = 0; i < n_loc_bases; ++i)
							{
								const auto &global_i = vals.basis_values[i].global;

								for (int j = 0; j < n_loc_bases; ++j)
								// for(int j = 0; j <= i; ++j)
								{
									const auto &global_j = vals.basis_values[j].global;

									for (int n = 0; n < dim; ++n)
									{
										for (int m = 0; m < dim; ++m)
										{
											const double local_value = stiffness_val(i * dim + m, j * dim + n);

											for (size_t ii = 0; ii < global_i.size(); ++ii)
											{
												const auto gi = global_i[ii].index * dim + m;
												const auto wi = global_i[ii].val;

												for (size_t jj = 0; jj < global_j.size(); ++jj)
												{
													const auto gj = global_j[jj].index * dim + n;
													const auto wj = global_j[jj].val;

													add_value(gi, gj, local_value * wi * wj);
												}
											}
										}
									}
								}
							}
						};
						if (cached_worker && vals.has_single_unit_mapping())
						{
							auto writer = cached_worker->cached_element_writer(e);
							if constexpr (Dimension != Eigen::Dynamic)
							{
								if (n_loc_bases == Dimension + 1)
									add_unit_weight_hessian<Dimension, Dimension + 1>(stiffness_val, n_loc_bases, dim, writer);
								else
									add_unit_weight_hessian<Dimension, Eigen::Dynamic>(stiffness_val, n_loc_bases, dim, writer);
							}
							else
								add_unit_weight_hessian<Eigen::Dynamic, Eigen::Dynamic>(stiffness_val, n_loc_bases, dim, writer);
						}
						else if (cached_worker)
						{
							scatter_element([writer = cached_worker->cached_element_writer(e)](int, int, double value) mutable { writer.add(value); });
						}
						else
						{
							scatter_element([&](int gi, int gj, double value) {
								local_storage.cache->add_value(e, gi, gj, value);
								if (local_storage.cache->entries_size() >= max_triplets_size)
								{
									local_storage.cache->prune();
									logger().debug("cleaning memory...");
								}
							});
						}
					});
				}
			});
		};
		if (dimension == 2)
			assemble_elements(std::integral_constant<int, 2>{});
		else if (dimension == 3)
			assemble_elements(std::integral_constant<int, 3>{});
		else
			assemble_elements(std::integral_constant<int, Eigen::Dynamic>{});

		timer.stop();
		logger().trace("done separate assembly {}s...", timer.getElapsedTime());

		timer.start();

		// Serially merge local storages
		for (LocalThreadMatStorage &local_storage : storage)
		{
			local_storage.cache->prune();
			mat_cache += *local_storage.cache;
		}
		hess = mat_cache.get_matrix();

		timer.stop();
		logger().trace("done merge assembly {}s...", timer.getElapsedTime());
	}

	void ElasticityAssembler::set_use_robust_jacobian()
	{
#ifdef POLYFEM_WITH_MISO
		use_robust_jacobian = true;
#else
		logger().error("Enable Bezier library to use the robust Jacobian check!");
#endif
	}
} // namespace polyfem::assembler
