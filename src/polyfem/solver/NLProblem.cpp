#include "NLProblem.hpp"
#include <polyfem/solver/forms/ElasticForm.hpp>
#include <polyfem/solver/forms/BernsteinValidityForm.hpp>
#include <polyfem/utils/Experiments.hpp>
#include <polyfem/solver/EnergyTrace.hpp>
#include <algorithm>
#include <numeric>

#include <polyfem/io/OBJWriter.hpp>
#include <polyfem/utils/MatrixUtils.hpp>
#include <polyfem/utils/MatrixUtils.hpp>

#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>

#include <polysolve/linear/Solver.hpp>
#ifdef POLYSOLVE_WITH_SPQR
#include <Eigen/SPQRSupport>
#include <SuiteSparseQR.hpp>
#endif

#ifdef POLYFEM_WITH_ARMADILLO
#include <armadillo>
#endif

#include <igl/cat.h>
#include <igl/Timer.h>

#include <set>

/*
m \frac{\partial^2 u}{\partial t^2} = \psi = \text{div}(\sigma[u])\newline
u^{t+1} = u(t+\Delta t)\approx u(t) + \Delta t \dot u + \frac{\Delta t^2} 2 \ddot u \newline
= u(t) + \Delta t \dot u + \frac{\Delta t^2}{2} \psi\newline
M u^{t+1}_h \approx M u^t_h + \Delta t M v^t_h + \frac{\Delta t^2} {2} A u^{t+1}_h \newline
%
M (u^{t+1}_h - (u^t_h + \Delta t v^t_h)) - \frac{\Delta t^2} {2} A u^{t+1}_h
*/
// mü = ψ = div(σ[u])
// uᵗ⁺¹ = u(t + Δt) ≈ u(t) + Δtu̇ + ½Δt²ü = u(t) + Δtu̇ + ½Δt²ψ
// Muₕᵗ⁺¹ ≈ Muₕᵗ + ΔtMvₕᵗ ½Δt²Auₕᵗ⁺¹
// Root-finding form:
// M(uₕᵗ⁺¹ - (uₕᵗ + Δtvₕᵗ)) - ½Δt²Auₕᵗ⁺¹ = 0

namespace polyfem::solver
{

	namespace
	{
#ifdef POLYSOLVE_WITH_SPQR
		using SuiteSparseMatrix = Eigen::SparseMatrix<double, Eigen::ColMajor, SuiteSparse_long>;

		void fill_cholmod(SuiteSparseMatrix &mat, cholmod_sparse &cmat)
		{
			cmat.nzmax = mat.nonZeros();
			cmat.nrow = mat.rows();
			cmat.ncol = mat.cols();
			cmat.p = mat.outerIndexPtr();
			cmat.i = mat.innerIndexPtr();
			cmat.x = mat.valuePtr();
			cmat.z = 0;
			cmat.sorted = 1;
			cmat.packed = 1;
			cmat.nz = 0;
			cmat.dtype = 0;
			cmat.stype = -1;
			cmat.xtype = CHOLMOD_REAL;
			cmat.dtype = CHOLMOD_DOUBLE;
			cmat.stype = 0;
			cmat.itype = CHOLMOD_LONG;
		}
#endif

#ifdef POLYFEM_WITH_ARMADILLO
		arma::sp_mat fill_arma(const StiffnessMatrix &mat)
		{
			std::vector<unsigned long long> rowind_vect(mat.innerIndexPtr(), mat.innerIndexPtr() + mat.nonZeros());
			std::vector<unsigned long long> colptr_vect(mat.outerIndexPtr(), mat.outerIndexPtr() + mat.outerSize() + 1);
			std::vector<double> values_vect(mat.valuePtr(), mat.valuePtr() + mat.nonZeros());

			arma::dvec values(values_vect.data(), values_vect.size(), false);
			arma::uvec rowind(rowind_vect.data(), rowind_vect.size(), false);
			arma::uvec colptr(colptr_vect.data(), colptr_vect.size(), false);

			arma::sp_mat amat(rowind, colptr, values, mat.rows(), mat.cols(), false);

			return amat;
		}

		StiffnessMatrix fill_eigen(const arma::sp_mat &mat)
		{
			// convert to eigen sparse
			std::vector<long> outerIndexPtr(mat.row_indices, mat.row_indices + mat.n_nonzero);
			std::vector<long> innerIndexPtr(mat.col_ptrs, mat.col_ptrs + mat.n_cols + 1);

			const StiffnessMatrix out = Eigen::Map<const Eigen::SparseMatrix<double, Eigen::ColMajor, long>>(
				mat.n_rows, mat.n_cols, mat.n_nonzero, innerIndexPtr.data(), outerIndexPtr.data(), mat.values);
			return out;
		}
#endif

	} // namespace
	NLProblem::NLProblem(
		const int full_size,
		const std::vector<std::shared_ptr<Form>> &forms,
		const std::vector<std::shared_ptr<AugmentedLagrangianForm>> &penalty_forms,
		const std::shared_ptr<polysolve::linear::Solver> &solver,
		const bool is_residual)
		: FullNLProblem(forms, is_residual),
		  full_size_(full_size),
		  t_(0),
		  penalty_forms_(penalty_forms),
		  solver_(solver)
	{
		discover_dof_identifications();
		setup_constraints();
		use_reduced_size();
	}

	NLProblem::NLProblem(
		const int full_size,
		const double t,
		const std::vector<std::shared_ptr<Form>> &forms,
		const std::vector<std::shared_ptr<AugmentedLagrangianForm>> &penalty_forms,
		const std::shared_ptr<polysolve::linear::Solver> &solver,
		const double char_length,
		const double char_force,
		StiffnessMatrix lumped_mass,
		const int dimension,
		const bool is_residual)
		: FullNLProblem(forms, is_residual),
		  full_size_(full_size),
		  t_(t),
		  F0(char_force),
		  L(char_length),
		  dim(dimension),
		  lumped_mass_(lumped_mass.diagonal().asDiagonal()),
		  penalty_forms_(penalty_forms),
		  solver_(solver)
	{
		discover_dof_identifications();
		setup_constraints();
		use_reduced_size();

		double total_lumped_mass = 0;
		int num_nonzero_mass_entries = 0;
		for (int i = 0; i < lumped_mass_.diagonal().size(); i++)
		{
			if (lumped_mass_.diagonal()[i] > 0)
			{
				total_lumped_mass += lumped_mass_.diagonal()[i];
				num_nonzero_mass_entries++;
			}
		}
		const double avg_lumped_mass = total_lumped_mass / num_nonzero_mass_entries;
		for (int i = 0; i < lumped_mass_.diagonal().size(); i++)
		{
			if (lumped_mass_.diagonal()[i] == 0)
			{
				lumped_mass_.diagonal()[i] = avg_lumped_mass;
			}
		}
	}

	void NLProblem::discover_dof_identifications()
	{
		std::vector<std::pair<int, int>> pairs;
		for (const auto &form : forms_)
		{
			// The degenerate corners come with the elastic energy: the elastic
			// form's, or the Jensen bound's (JensenAMIPS material).
			const utils::DegenerateMesh *m = nullptr;
			if (const auto elastic = std::dynamic_pointer_cast<ElasticForm>(form))
				m = elastic->degenerate();
			else if (const auto jensen = std::dynamic_pointer_cast<BernsteinValidityForm>(form))
				m = jensen->degenerate();
			if (m)
				for (size_t e = 0; e < m->corners.size(); ++e)
				{
					const auto &c = m->corners[e];
					if (c.vertex < 0) continue;
					for (const int near_v : c.near_nodes)
						for (int k = 0; k < m->dim; ++k)
							pairs.emplace_back(m->dofs[e * m->n_per + c.vertex] * m->dim + k,
								m->dofs[e * m->n_per + near_v] * m->dim + k);
				}
		}
		build_dof_identifications(pairs);
	}

	void NLProblem::build_dof_identifications(const std::vector<std::pair<int, int>> &pairs)
	{
		representative_.clear();
		structural_roots_.clear();
		structural_index_.clear();
		structural_map_.resize(0, 0);
		identified_hessian_plan_ = IdentifiedHessianPlan();
		if (pairs.empty()) return;
		representative_.resize(full_size_);
		std::iota(representative_.begin(), representative_.end(), 0);
		auto root = [&](int i) {
			while (representative_[i] != i) i = representative_[i];
			return i;
		};
		for (const auto &[a, b] : pairs)
		{
			if (a < 0 || b < 0 || a >= full_size_ || b >= full_size_)
				log_and_throw_error("Invalid structural displacement identification {} {}", a, b);
			representative_[root(b)] = root(a);
		}
		for (int i = 0; i < full_size_; ++i) representative_[i] = root(i);
		std::vector<int> column(full_size_, -1);
		for (int i = 0; i < full_size_; ++i)
			if (representative_[i] == i)
			{
				column[i] = structural_roots_.size();
				structural_roots_.push_back(i);
			}
		structural_index_.resize(full_size_);
		for (int i = 0; i < full_size_; ++i) structural_index_[i] = column[representative_[i]];
		std::vector<Eigen::Triplet<double>> entries;
		for (int i = 0; i < full_size_; ++i) entries.emplace_back(i, structural_index_[i], 1.);
		structural_map_.resize(full_size_, structural_roots_.size());
		structural_map_.setFromTriplets(entries.begin(), entries.end());
	}

	void NLProblem::set_dof_identifications(const std::vector<std::pair<int, int>> &pairs)
	{
		build_dof_identifications(pairs);
		setup_constraints();
	}

	NLProblem::TVector NLProblem::canonicalize(const TVector &full) const
	{
		if (!has_identifications()) return full;
		TVector result = full;
		for (int i = 0; i < full_size_; ++i) result[i] = full[representative_[i]];
		return result;
	}

	void NLProblem::init(const TVector &x)
	{
		FullNLProblem::init(has_identifications() ? reduced_to_full(x) : x);
		adaptive_initialized_ = false;
		adaptive_prev_min_det_ = std::numeric_limits<double>::infinity();
		if (energy_trace::enabled())
		{
			++energy_trace::counters().solve;
			energy_trace::counters().state = -1;
		}
	}

	void NLProblem::trace_energies(const TVector &full, const TVector &reduced_grad) const
	{
		// Long format (one row per form) so that solves with different forms
		// share one file. Values are weighted, as the solver sees them.
		auto &c = energy_trace::counters();
		auto &out = energy_trace::csv("iterations.csv", "solve,state,form,value");
		double total = 0;
		for (const auto &f : forms_)
		{
			if (!f->enabled())
				continue;
			const double v = f->value(full);
			total += v;
			out << c.solve << ',' << c.state << ',' << f->name() << ',' << v << '\n';
			{
				// Gradient of the form alone, on the free dofs, as the solver sees it.
				Eigen::VectorXd g;
				f->first_derivative(full, g);
				const TVector gr = full_to_reduced_grad(g);
				out << c.solve << ',' << c.state << ',' << f->name() << "_grad_norm," << gr.norm() << '\n';
				out << c.solve << ',' << c.state << ',' << f->name() << "_grad_norm_inf," << gr.lpNorm<Eigen::Infinity>() << '\n';
			}
			if (std::dynamic_pointer_cast<ElasticForm>(f))
				out << c.solve << ',' << c.state << ",elastic_weight," << f->weight() << '\n';
		}
		out << c.solve << ',' << c.state << ",total," << total << '\n';
		out << c.solve << ',' << c.state << ",grad_norm," << reduced_grad.norm() << '\n';
		out << c.solve << ',' << c.state << ",grad_norm_inf," << reduced_grad.lpNorm<Eigen::Infinity>() << '\n';
		out.flush();
	}

	void NLProblem::update_adaptive_elastic_stiffness(const TVector &full)
	{
		const auto &opt = experiments::settings().adaptive_elastic_stiffness;
		if (!opt.enabled)
			return;
		std::shared_ptr<ElasticForm> ef;
		for (const auto &f : forms_)
			if (auto e = std::dynamic_pointer_cast<ElasticForm>(f))
				ef = e;
		if (!ef)
			return;

		// kappa multiplies the configured material weight: kmin = 1, kmax = max_scale.
		const double kmin = 1, kmax = std::max(1., opt.max_scale);
		const double min_det = ef->min_quadrature_det(full);
		if (!adaptive_initialized_)
		{
			// Once per solve (polysolve calls post_step with iteration 0 both
			// before and after the first step): balance the gradients.
			adaptive_initialized_ = true;
			TVector gB, gE = TVector::Zero(full.size()), g;
			ef->first_derivative(full, gB);
			gB /= ef->weight(); // at kappa = 1
			for (const auto &f : forms_)
			{
				if (f == ef || !f->enabled())
					continue;
				f->first_derivative(full, g);
				gE += g;
			}
			const double nB = gB.squaredNorm();
			double kappa = nB > 0 ? -gB.dot(gE) / nB : kmin;
			kappa = std::min(kmax, std::max(kmin, kappa));
			ef->set_weight(kappa);
			logger().info("Adaptive elastic stiffness: initial {:g} (min det F {:g})", kappa, min_det);
		}
		else if (adaptive_prev_min_det_ < opt.det_threshold && min_det < opt.det_threshold && min_det < adaptive_prev_min_det_)
		{
			const double prev = ef->weight();
			ef->set_weight(std::min(kmax, 2 * prev));
			if (ef->weight() != prev)
				logger().info("Adaptive elastic stiffness: {:g} -> {:g} (min det F {:g} -> {:g})", prev, ef->weight(), adaptive_prev_min_det_, min_det);
		}
		adaptive_prev_min_det_ = min_det;
	}

	double NLProblem::normalize_forms()
	{
		return 1;

		// double total_weight = 0;
		// for (const auto &f : forms_)
		// 	total_weight += f->weight();
		// if (al_phase())
		// {
		// 	for (const auto &f : penalty_forms_)
		// 		total_weight += f->weight() * f->lagrangian_weight();
		// }

		// logger().debug("Normalizing forms with scale: {}", total_weight);

		// for (auto &f : forms_)
		// 	f->set_scale(total_weight);
		// for (auto &f : penalty_forms_)
		// 	f->set_scale(total_weight);

		// return total_weight;
	}

	double NLProblem::grad_norm_rescaling(const polysolve::nonlinear::NormType norm_type) const
	{
		if (is_residual())
			return 1;

		switch (norm_type)
		{
		case polysolve::nonlinear::NormType::EUCLIDEAN:
			return 1;
		case polysolve::nonlinear::NormType::L2:
			return F0 * (dim == 2 ? L : std::pow(L, 1.5));
		case polysolve::nonlinear::NormType::Linf:
			return F0;
		default:
			break;
		}
		log_and_throw_error("Unrecognized norm type!");
	}

	double NLProblem::step_norm_rescaling(const polysolve::nonlinear::NormType norm_type) const
	{
		switch (norm_type)
		{
		case polysolve::nonlinear::NormType::EUCLIDEAN:
			return 1;
		case polysolve::nonlinear::NormType::L2:
			return dim == 2 ? L * L : std::pow(L, 2.5);
		case polysolve::nonlinear::NormType::Linf:
			return L;
		default:
			break;
		}
		log_and_throw_error("Unrecognized norm type!");
	}

	double NLProblem::energy_norm_rescaling(const polysolve::nonlinear::NormType norm_type) const
	{
		if (is_residual())
			return 1;

		const double density_scale = dim == 2 ? L * L : L * L * L;
		return F0 * density_scale * L;
	}

	double NLProblem::grad_norm(const TVector &grad, const polysolve::nonlinear::NormType norm_type) const
	{
		switch (norm_type)
		{
		case polysolve::nonlinear::NormType::EUCLIDEAN:
			return grad.norm();
		case polysolve::nonlinear::NormType::L2:
			return sqrt(grad.transpose() * current_lumped_mass().inverse() * grad);
		case polysolve::nonlinear::NormType::Linf:
			return (current_lumped_mass().inverse() * grad).cwiseAbs().maxCoeff();
		default:
			break;
		}
		log_and_throw_error("Unrecognized norm type!");
	}

	double NLProblem::step_norm(const TVector &x, const polysolve::nonlinear::NormType norm_type) const
	{
		switch (norm_type)
		{
		case polysolve::nonlinear::NormType::EUCLIDEAN:
			return x.norm();
		case polysolve::nonlinear::NormType::L2:
			return sqrt(x.transpose() * current_lumped_mass() * x);
		case polysolve::nonlinear::NormType::Linf:
			return x.cwiseAbs().maxCoeff();
		default:
			break;
		}
		log_and_throw_error("Unrecognized norm type!");
	}

	void NLProblem::setup_constraints()
	{
		use_constraint_projection_ = false;
		penalty_problem_.reset();
		Q1R1iTb_ = TVector::Zero(full_size_);
		if (penalty_forms_.empty())
		{
			reduced_size_ = structural_size();
			if (has_identifications()) { Q2_ = structural_map_; Q2t_ = Q2_.transpose(); }
			num_penalty_constraints_ = 0;
			return;
		}
		igl::Timer timer;

		if (penalty_forms_.size() == 1 && penalty_forms_.front()->has_projection())
		{
			Q2_ = penalty_forms_.front()->constraint_projection_matrix();
			use_constraint_projection_ = true;
			if (has_identifications())
			{
				// A supplied nullspace may already contain the collapse equalities.
				// Copy its repeated rows exactly, but only if they agree to roundoff.
				Eigen::SparseMatrix<double, Eigen::RowMajor> rows = Q2_;
				std::vector<Eigen::Triplet<double>> entries;
				for (int i = 0; i < full_size_; ++i)
				{
					const int r = representative_[i];
					if (i != r)
					{
						const Eigen::SparseMatrix<double, Eigen::RowMajor> difference = rows.row(i) - rows.row(r);
						if (difference.norm() > 1e-12 * std::max(1., rows.row(r).norm())) use_constraint_projection_ = false;
					}
					for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator it(rows, r); it; ++it)
						entries.emplace_back(i, it.col(), it.value());
				}
				if (use_constraint_projection_) Q2_.setFromTriplets(entries.begin(), entries.end());
			}
		}
		if (use_constraint_projection_)
		{
			Q2t_ = Q2_.transpose();

			reduced_size_ = Q2_.cols();
			num_penalty_constraints_ = full_size_ - reduced_size_;

			timer.start();
			StiffnessMatrix Q2tQ2 = Q2t_ * Q2_;
			if (reduced_size_ > 0)
			{
				solver_->analyze_pattern(Q2tQ2, Q2tQ2.rows());
				solver_->factorize(Q2tQ2);
			}
			timer.stop();
			logger().debug("Factorization and computation of Q2tQ2 took: {}", timer.getElapsedTime());

			std::vector<std::shared_ptr<Form>> tmp;
			tmp.insert(tmp.end(), penalty_forms_.begin(), penalty_forms_.end());
			penalty_problem_ = std::make_shared<FullNLProblem>(tmp);

			update_constraint_values();

			return;
		}

		std::vector<Eigen::Triplet<double>> Ae;
		int index = 0;
		for (const auto &f : penalty_forms_)
		{
			const auto &tmp = f->constraint_matrix();
			for (int i = 0; i < tmp.outerSize(); i++)
			{
				for (typename StiffnessMatrix::InnerIterator it(tmp, i); it; ++it)
				{
					Ae.emplace_back(index + it.row(), it.col(), it.value());
				}
			}
			index += tmp.rows();
		}
		StiffnessMatrix A(index, full_size_);
		A.setFromTriplets(Ae.begin(), Ae.end());
		if (has_identifications()) A = A * structural_map_;
		A.makeCompressed();

		if (A.rows() == 0 || (has_identifications() && A.norm() == 0))
		{
			for (const auto &f : penalty_forms_)
				if (f->constraint_value().norm() > 1e-10)
					log_and_throw_error("Constraint values conflict with shared displacements");
			reduced_size_ = structural_size();
			if (has_identifications()) { Q2_ = structural_map_; Q2t_ = Q2_.transpose(); }
			num_penalty_constraints_ = 0;
			return;
		}

		int constraint_size = std::min(A.rows(), A.cols());
		num_penalty_constraints_ = A.rows();
#ifdef POLYSOLVE_WITH_SPQR
		SuiteSparseMatrix At = A.transpose();
#else
		StiffnessMatrix At = A.transpose();
#endif
		At.makeCompressed();

		logger().debug("Constraint size: {} x {}", A.rows(), A.cols());

#ifdef POLYSOLVE_WITH_SPQR
		timer.start();

		cholmod_common cc;
		cholmod_l_start(&cc); // start CHOLMOD

		// const int ordering = 0; // all, except 3:given treated as 0:fixed
		const int ordering = SPQR_ORDERING_DEFAULT; // all, except 3:given treated as 0:fixed
		const double tol = SPQR_DEFAULT_TOL;
		SuiteSparse_long econ = At.rows();
		SuiteSparse_long *E; // permutation of 0:n-1, NULL if identity

		cholmod_sparse Ac, *Qc, *Rc;

		fill_cholmod(At, Ac);

		const auto rank = SuiteSparseQR<double>(ordering, tol, econ, &Ac,
												// outputs
												&Qc, &Rc, &E, &cc);

		if (!Rc)
			log_and_throw_error("Failed to factorize constraints matrix");

		const auto n = Rc->ncol;
		P_.resize(n);
		if (E)
		{
			for (long j = 0; j < n; j++)
				P_.indices()(j) = E[j];
		}
		else
			P_.setIdentity();

		if (Qc->stype != 0 || Qc->sorted != 1 || Qc->packed != 1 || Rc->stype != 0 || Rc->sorted != 1 || Rc->packed != 1)
			log_and_throw_error("Q and R must be unsymmetric sorted and packed");

		const SuiteSparseMatrix Q = Eigen::Map<SuiteSparseMatrix>(
			Qc->nrow, Qc->ncol, Qc->nzmax,
			static_cast<SuiteSparse_long *>(Qc->p), static_cast<SuiteSparse_long *>(Qc->i), static_cast<double *>(Qc->x));

		const SuiteSparseMatrix R = Eigen::Map<SuiteSparseMatrix>(
			Rc->nrow, Rc->ncol, Rc->nzmax,
			static_cast<SuiteSparse_long *>(Rc->p), static_cast<SuiteSparse_long *>(Rc->i), static_cast<double *>(Rc->x));

		cholmod_l_free_sparse(&Qc, &cc);
		cholmod_l_free_sparse(&Rc, &cc);
		std::free(E);
		cholmod_l_finish(&cc);

		timer.stop();
		logger().debug("QR took: {}", timer.getElapsedTime());
#else
		timer.start();

		// Eigen::SparseQR<StiffnessMatrix, Eigen::NaturalOrdering<int>> QR(At);
		Eigen::SparseQR<StiffnessMatrix, Eigen::COLAMDOrdering<int>> QR(At);

		timer.stop();
		logger().debug("QR took: {}", timer.getElapsedTime());

		if (QR.info() != Eigen::Success)
			log_and_throw_error("Failed to factorize constraints matrix");

		timer.start();
		StiffnessMatrix Q;
		Q = QR.matrixQ();
		timer.stop();
		logger().debug("Computation of Q took: {}", timer.getElapsedTime());

		const Eigen::SparseMatrix<double, Eigen::RowMajor> R = QR.matrixR();

		P_ = QR.colsPermutation();
#endif

		while (constraint_size > 0)
		{
			const StiffnessMatrix tmp = R.row(constraint_size - 1);
			if (tmp.nonZeros() != 0)
				break;
			--constraint_size;
		}
		if (constraint_size != num_penalty_constraints_)
			logger().warn("Matrix A is not full rank, constraint size: {} instead of {}", constraint_size, num_penalty_constraints_);

		reduced_size_ = structural_size() - constraint_size;

		timer.start();

		Q1_ = Q.leftCols(constraint_size);
		assert(Q1_.rows() == structural_size());
		assert(Q1_.cols() == constraint_size);

		Q2_ = Q.rightCols(reduced_size_);
		Q2t_ = Q2_.transpose();

		assert(Q2_.rows() == structural_size());
		assert(Q2_.cols() == reduced_size_);

		R1_ = R.topRows(constraint_size);
		assert(R1_.rows() == constraint_size);
		assert(R1_.cols() == num_penalty_constraints_);

		assert((Q1_.transpose() * Q2_).norm() < 1e-10);
		if (has_identifications())
		{
			Q1_ = structural_map_ * Q1_;
			Q2_ = structural_map_ * Q2_;
			Q2t_ = Q2_.transpose();
		}

		timer.stop();
		logger().debug("Getting Q1 Q2, R1 took: {}", timer.getElapsedTime());

		timer.start();

		// arma::sp_mat q2a = fill_arma(Q2_);
		// arma::sp_mat q2tq2 = q2a.t() * q2a;
		// const StiffnessMatrix Q2tQ2 = fill_eigen(q2tq2);
		StiffnessMatrix Q2tQ2 = Q2t_ * Q2_;
		timer.stop();
		logger().debug("Getting Q2'*Q2, took: {}", timer.getElapsedTime());

		timer.start();
		if (reduced_size_ > 0)
		{
			solver_->analyze_pattern(Q2tQ2, Q2tQ2.rows());
			solver_->factorize(Q2tQ2);
		}
		timer.stop();
		logger().debug("Factorization of Q2'*Q2 took: {}", timer.getElapsedTime());

#ifndef NDEBUG
		StiffnessMatrix test = R.bottomRows(reduced_size_);
		assert(test.nonZeros() == 0);

		StiffnessMatrix test1 = R1_.row(R1_.rows() - 1);
		assert(test1.nonZeros() != 0);
#endif

		// assert((Q1_ * R1_ - At * P_).norm() < 1e-10);

		std::vector<std::shared_ptr<Form>> tmp;
		tmp.insert(tmp.end(), penalty_forms_.begin(), penalty_forms_.end());
		penalty_problem_ = std::make_shared<FullNLProblem>(tmp);

		update_constraint_values();
	}

	void NLProblem::update_constraint_values()
	{
		if (penalty_forms_.empty())
		{
			assert(num_penalty_constraints_ == 0);
			return;
		}
		if (num_penalty_constraints_ == 0)
			return;

		if (use_constraint_projection_)
		{
			const TVector offset = penalty_forms_.front()->constraint_projection_vector();
			Q1R1iTb_ = canonicalize(offset);
			if ((Q1R1iTb_ - offset).norm() > 1e-10 * std::max(1., offset.norm()))
				log_and_throw_error("Constraint offsets conflict with declared shared displacements");
			return;
		}

		igl::Timer timer;
		timer.start();
		// x =  Q1 * R1^(-T) * P^T b  +  Q2 * y
		int index = 0;
		TVector constraint_values(num_penalty_constraints_);
		for (const auto &f : penalty_forms_)
		{
			constraint_values.segment(index, f->constraint_value().rows()) = f->constraint_value();
			index += f->constraint_value().rows();
		}
		constraint_values = P_.transpose() * constraint_values;

		Eigen::VectorXd sol;

		if (R1_.rows() == R1_.cols())
		{
			sol = R1_.transpose().triangularView<Eigen::Lower>().solve(constraint_values);
		}
		else
		{

#ifdef POLYSOLVE_WITH_SPQR
			SuiteSparseMatrix R1t = R1_.transpose();
			cholmod_common cc;
			cholmod_l_start(&cc); // start CHOLMOD
			cholmod_sparse R1tc;
			fill_cholmod(R1t, R1tc);

			cholmod_dense b;
			b.nrow = constraint_values.size();
			b.ncol = 1;
			b.nzmax = constraint_values.size();
			b.d = constraint_values.size();
			b.x = constraint_values.data();
			b.z = 0;
			b.xtype = CHOLMOD_REAL;
			b.dtype = 0;

			const int ordering = SPQR_ORDERING_DEFAULT; // all, except 3:given treated as 0:fixed
			const double tol = SPQR_DEFAULT_TOL;

			cholmod_dense *solc = SuiteSparseQR<double>(ordering, tol, &R1tc, &b, &cc);

			sol = Eigen::Map<Eigen::VectorXd>(static_cast<double *>(solc->x), solc->nrow);

			cholmod_l_free_dense(&solc, &cc);
			cholmod_l_finish(&cc);
#else
			Eigen::SparseQR<StiffnessMatrix, Eigen::COLAMDOrdering<int>> solver;
			solver.compute(R1_.transpose());
			if (solver.info() != Eigen::Success)
			{
				log_and_throw_error("Failed to factorize R1^T");
			}
			sol = solver.solve(constraint_values);
#endif
		}

		if (has_identifications() && (R1_.transpose() * sol - constraint_values).norm() > 1e-10 * std::max(1., constraint_values.norm()))
			log_and_throw_error("Constraint values conflict with shared displacements");
		assert((R1_.transpose() * sol - constraint_values).norm() < 1e-10);

		Q1R1iTb_ = canonicalize(Q1_ * sol);

		timer.stop();
		logger().debug("Computing Q1R1iTb took: {}", timer.getElapsedTime());
	}

	void NLProblem::init_lagging(const TVector &x)
	{
		FullNLProblem::init_lagging(reduced_to_full(x));

		if (penalty_problem_ && al_phase())
			penalty_problem_->init_lagging(reduced_to_full(x));
	}

	void NLProblem::update_lagging(const TVector &x, const int iter_num)
	{
		FullNLProblem::update_lagging(reduced_to_full(x), iter_num);

		if (penalty_problem_ && al_phase())
			penalty_problem_->update_lagging(reduced_to_full(x), iter_num);
	}

	void NLProblem::update_quantities(const double t, const TVector &x)
	{
		t_ = t;
		const TVector full = reduced_to_full(x);
		assert(full.size() == full_size_);
		for (auto &f : forms_)
			f->update_quantities(t, full);

		for (auto &f : penalty_forms_)
			f->update_quantities(t, full);

		if (!penalty_forms_.empty())
			update_constraint_values();
	}

	void NLProblem::line_search_begin(const TVector &x0, const TVector &x1)
	{
		FullNLProblem::line_search_begin(reduced_to_full(x0), reduced_to_full(x1));

		if (penalty_problem_ && al_phase())
			penalty_problem_->line_search_begin(reduced_to_full(x0), reduced_to_full(x1));
	}

	double NLProblem::max_step_size(const TVector &x0, const TVector &x1)
	{
		double max_step = FullNLProblem::max_step_size(reduced_to_full(x0), reduced_to_full(x1));

		if (penalty_problem_ && al_phase())
			max_step = std::min(max_step, penalty_problem_->max_step_size(reduced_to_full(x0), reduced_to_full(x1)));

		return max_step;
	}

	bool NLProblem::is_step_valid(const TVector &x0, const TVector &x1)
	{
		bool valid = FullNLProblem::is_step_valid(reduced_to_full(x0), reduced_to_full(x1));

		if (penalty_problem_ && valid && al_phase())
			valid = penalty_problem_->is_step_valid(reduced_to_full(x0), reduced_to_full(x1));

		return valid;
	}

	bool NLProblem::is_step_acceptable(const TVector &x0, const TVector &x1)
	{
		bool acceptable = FullNLProblem::is_step_acceptable(reduced_to_full(x0), reduced_to_full(x1));

		if (penalty_problem_ && acceptable && al_phase())
			acceptable = penalty_problem_->is_step_acceptable(reduced_to_full(x0), reduced_to_full(x1));

		return acceptable;
	}

	bool NLProblem::is_step_collision_free(const TVector &x0, const TVector &x1)
	{
		bool free = FullNLProblem::is_step_collision_free(reduced_to_full(x0), reduced_to_full(x1));

		if (penalty_problem_ && free && al_phase())
			free = penalty_problem_->is_step_collision_free(reduced_to_full(x0), reduced_to_full(x1));

		return free;
	}

	double NLProblem::energy(const TVector &x, EnergyComponents *components)
	{
		if (is_residual())
		{
			TVector residual;
			gradient(x, residual);
			return residual.squaredNorm();
		}

		const TVector full = reduced_to_full(x);
		double res = FullNLProblem::energy(full, components);

		if (penalty_problem_ && al_phase())
			res += sum_energies(penalty_problem_->forms(), full, components);

		return res;
	}

	void NLProblem::gradient(const TVector &x, TVector &grad)
	{
		FullNLProblem::gradient(reduced_to_full(x), grad);

		if (!al_phase() && reduced_size() != full_size())
		{
			if (can_project())
				penalty_forms_.front()->project_gradient(grad);
			else
				grad = Q2t_ * grad;
		}
		else if (penalty_problem_)
		{
			TVector tmp;
			penalty_problem_->gradient(reduced_to_full(x), tmp);
			grad += tmp;
		}
		if (al_phase() && has_identifications()) grad = structural_map_.transpose() * grad;
	}

	void NLProblem::hessian(const TVector &x, THessian &hessian)
	{
		FullNLProblem::hessian(reduced_to_full(x), hessian);

		if (!al_phase() && reduced_size() != full_size())
		{
			full_hessian_to_reduced_hessian(hessian);
		}
		else if (penalty_problem_)
		{
			THessian tmp;
			penalty_problem_->hessian(reduced_to_full(x), tmp);
			hessian += tmp;
		}
		if (al_phase() && has_identifications()) identify_hessian(hessian);
	}

	void NLProblem::identify_hessian(StiffnessMatrix &hessian)
	{
		using Index = StiffnessMatrix::StorageIndex;
		assert(hessian.rows() == full_size_ && hessian.cols() == full_size_);
		hessian.makeCompressed();
		IdentifiedHessianPlan &plan = identified_hessian_plan_;
		const int n = hessian.cols();
		const int m = structural_roots_.size();
		const Index nnz = hessian.nonZeros();
		const Index *outer = hessian.outerIndexPtr();
		const Index *inner = hessian.innerIndexPtr();

		const bool same_pattern = plan.outer.size() == size_t(n) + 1 && plan.inner.size() == size_t(nnz)
								  && std::equal(outer, outer + n + 1, plan.outer.begin())
								  && std::equal(inner, inner + nnz, plan.inner.begin());
		if (!same_pattern)
		{
			igl::Timer timer;
			timer.start();
			plan.outer.assign(outer, outer + n + 1);
			plan.inner.assign(inner, inner + nnz);

			// columns of H grouped by the column of S^T H S they land in
			plan.group_start.assign(m + 1, 0);
			for (int j = 0; j < n; ++j)
				++plan.group_start[structural_index_[j] + 1];
			std::partial_sum(plan.group_start.begin(), plan.group_start.end(), plan.group_start.begin());
			plan.group_columns.resize(n);
			std::vector<int> next(plan.group_start.begin(), plan.group_start.end() - 1);
			for (int j = 0; j < n; ++j)
				plan.group_columns[next[structural_index_[j]]++] = j;

			// sorted rows of each column of S^T H S
			std::vector<std::vector<Index>> rows(m);
			utils::maybe_parallel_for(m, [&](int start, int end, int) {
				for (int c = start; c < end; ++c)
				{
					std::vector<Index> &r = rows[c];
					for (int g = plan.group_start[c]; g < plan.group_start[c + 1]; ++g)
					{
						const int j = plan.group_columns[g];
						for (Index k = outer[j]; k < outer[j + 1]; ++k)
							r.push_back(structural_index_[inner[k]]);
					}
					std::sort(r.begin(), r.end());
					r.erase(std::unique(r.begin(), r.end()), r.end());
				}
			});

			plan.result_outer.resize(m + 1);
			plan.result_outer[0] = 0;
			for (int c = 0; c < m; ++c)
				plan.result_outer[c + 1] = plan.result_outer[c] + rows[c].size();
			plan.result_inner.resize(plan.result_outer[m]);
			plan.slot.resize(nnz);
			utils::maybe_parallel_for(m, [&](int start, int end, int) {
				for (int c = start; c < end; ++c)
				{
					const std::vector<Index> &r = rows[c];
					std::copy(r.begin(), r.end(), plan.result_inner.begin() + plan.result_outer[c]);
					for (int g = plan.group_start[c]; g < plan.group_start[c + 1]; ++g)
					{
						const int j = plan.group_columns[g];
						for (Index k = outer[j]; k < outer[j + 1]; ++k)
							plan.slot[k] = plan.result_outer[c] + Index(std::lower_bound(r.begin(), r.end(), Index(structural_index_[inner[k]])) - r.begin());
					}
				}
			});
			timer.stop();
			logger().debug("Identified Hessian pattern: {} x {} with {} nonzeros, from {} nonzeros ({:.3g}s)", m, m, plan.result_inner.size(), nnz, timer.getElapsedTime());
		}

		StiffnessMatrix result(m, m);
		result.resizeNonZeros(plan.result_inner.size());
		std::copy(plan.result_outer.begin(), plan.result_outer.end(), result.outerIndexPtr());
		Index *result_inner = result.innerIndexPtr();
		double *values = result.valuePtr();
		const double *hessian_values = hessian.valuePtr();
		utils::maybe_parallel_for(m, [&](int start, int end, int) {
			const Index begin = plan.result_outer[start], stop = plan.result_outer[end];
			std::copy(plan.result_inner.begin() + begin, plan.result_inner.begin() + stop, result_inner + begin);
			std::fill(values + begin, values + stop, 0.);
			for (int c = start; c < end; ++c)
				for (int g = plan.group_start[c]; g < plan.group_start[c + 1]; ++g)
				{
					const int j = plan.group_columns[g];
					for (Index k = outer[j]; k < outer[j + 1]; ++k)
						values[plan.slot[k]] += hessian_values[k];
				}
		});
		hessian = std::move(result);
	}

	void NLProblem::solution_changed(const TVector &newX)
	{
		FullNLProblem::solution_changed(reduced_to_full(newX));

		if (penalty_problem_ && al_phase())
			penalty_problem_->solution_changed(reduced_to_full(newX));
	}

	bool NLProblem::callback(const polysolve::nonlinear::Criteria &state, const TVector &x)
	{
		if (last_accepted_iterate_)
		{
			TVector full = reduced_to_full(x);
			if (full.allFinite())
				*last_accepted_iterate_ = {std::move(full), t_};
		}
		return FullNLProblem::callback(state, x);
	}

	void NLProblem::post_step(const polysolve::nonlinear::PostStepData &data)
	{
		update_adaptive_elastic_stiffness(reduced_to_full(data.x));

		FullNLProblem::post_step(polysolve::nonlinear::PostStepData(data.iter_num, data.solver_info, reduced_to_full(data.x), reduced_to_full(data.grad)));

		if (penalty_problem_ && al_phase())
			penalty_problem_->post_step(polysolve::nonlinear::PostStepData(data.iter_num, data.solver_info, reduced_to_full(data.x), reduced_to_full(data.grad)));

		if (energy_trace::enabled())
		{
			// After the forms' post_step, so the elastic energy is measured with
			// the quadrature the next line search starts from.
			++energy_trace::counters().state;
			trace_energies(reduced_to_full(data.x), data.grad);
		}

		// TODO: add me back
		static int nsolves = 0;
		if (data.iter_num == 0)
			nsolves++;
		// if (state && state->args["output"]["advanced"]["save_nl_solve_sequence"])
		// {
		// 	const Eigen::MatrixXd displacements = utils::unflatten(reduced_to_full(data.x), state->mesh->dimension());
		// 	io::OBJWriter::write(
		// 		state->resolve_output_path(fmt::format("nonlinear_solve{:04d}_iter{:04d}.obj", nsolves, data.iter_num)),
		// 		state->collision_mesh.displace_vertices(displacements),
		// 		state->collision_mesh.edges(), state->collision_mesh.faces());
		// }
	}

	NLProblem::TVector NLProblem::full_to_reduced(const TVector &full) const
	{
		if (has_identifications() && (al_phase() || num_penalty_constraints_ == 0))
		{
			if (full.size() == structural_size()) return full;
			TVector result(structural_size());
			for (int i = 0; i < result.size(); ++i) result[i] = full[structural_roots_[i]];
			return result;
		}
		// Reduced is already at the full size
		if (al_phase() || full.size() == current_size())
		{
			return full;
		}

		// Iterative solvers start from the given vector, so it must hold numbers.
		TVector reduced = TVector::Zero(reduced_size());
		if (reduced.size() == 0) return reduced;
		const TVector k = full - Q1R1iTb_;
		const TVector rhs = Q2t_ * k;
		solver_->solve(rhs, reduced);

#ifndef NDEBUG
		StiffnessMatrix Q2tQ2 = Q2t_ * Q2_;
		// std::cout << "err " << (Q2tQ2 * reduced - rhs).norm() << std::endl;
		assert((Q2tQ2 * reduced - rhs).norm() < 1e-8);
#endif

		return reduced;
	}

	NLProblem::TVector NLProblem::full_to_reduced_grad(const TVector &full) const
	{
		if (al_phase() && has_identifications()) return structural_map_.transpose() * full;
		TVector grad = full;
		if (can_project())
			penalty_forms_.front()->project_gradient(grad);
		else
			grad = Q2t_ * grad;

		return grad;
	}

	NLProblem::TVector NLProblem::full_to_reduced_diag(const TVector &full_diag) const
	{
		if (has_identifications() && (al_phase() || num_penalty_constraints_ == 0))
			return structural_map_.transpose() * full_diag;
		if (al_phase() || full_diag.size() == current_size())
		{
			return full_diag;
		}

		TVector diag = full_diag;
		if (can_project())
			penalty_forms_.front()->project_diag(diag);
		else
		{
			Eigen::SparseMatrix<double> reduced_mat = Q2t_ * diag.asDiagonal() * Q2_;
			diag = reduced_mat.diagonal();
		}

		return diag;
	}

	NLProblem::TVector NLProblem::reduced_to_full(const TVector &reduced) const
	{
		if (has_identifications())
		{
			if (reduced.size() == full_size_) return canonicalize(reduced);
			if (al_phase() || num_penalty_constraints_ == 0) return structural_map_ * reduced;
			return canonicalize(Q1R1iTb_ + Q2_ * reduced);
		}
		// Full is already at the reduced size
		if (al_phase() || full_size() == reduced.size())
		{
			return reduced;
		}

		// x =  Q1 * R1^(-T) * P^T b  +  Q2 * y

		const TVector full = Q1R1iTb_ + Q2_ * reduced;

#ifndef NDEBUG
		for (const auto &f : penalty_forms_)
		{
			// std::cout << f->compute_error(full) << std::endl;
			assert(f->compute_error(full) < 1e-8);
		}
#endif

		return full;
	}

	void NLProblem::full_hessian_to_reduced_hessian(StiffnessMatrix &hessian) const
	{
		if (can_project())
			penalty_forms_.front()->project_hessian(hessian);
		else
		{
			// arma::sp_mat q2a = fill_arma(Q2_);
			// arma::sp_mat ha = fill_arma(hessian);
			// arma::sp_mat q2thq2 = q2a.t() * ha * q2a;
			// hessian = fill_eigen(q2thq2);
			hessian = Q2t_ * hessian * Q2_;
			// remove numerical zeros
			hessian.prune([](const Eigen::Index &row, const Eigen::Index &col, const Scalar &value) {
				return std::abs(value) > 1e-10;
			});
		}
	}
} // namespace polyfem::solver
