#include "BernsteinIsometricForm.hpp"

#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>

namespace polyfem::solver
{
	namespace
	{
		constexpr double inf = std::numeric_limits<double>::infinity();

		// Small fixed-capacity matrices with closed-form determinant and cofactor
		// (as in BernsteinValidityForm.cpp).
		using Small = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3>;

		inline Small small_at(const double *p, const int dim)
		{
			Small M(dim, dim);
			for (int i = 0; i < dim; ++i)
				for (int d = 0; d < dim; ++d)
					M(i, d) = p[i * dim + d];
			return M;
		}

		inline double det_small(const Small &M)
		{
			if (M.rows() == 2)
				return M(0, 0) * M(1, 1) - M(0, 1) * M(1, 0);
			return M(0, 0) * (M(1, 1) * M(2, 2) - M(1, 2) * M(2, 1))
				   - M(0, 1) * (M(1, 0) * M(2, 2) - M(1, 2) * M(2, 0))
				   + M(0, 2) * (M(1, 0) * M(2, 1) - M(1, 1) * M(2, 0));
		}

		inline Small cofactor_small(const Small &M)
		{
			Small C(M.rows(), M.cols());
			if (M.rows() == 2)
			{
				C(0, 0) = M(1, 1);
				C(0, 1) = -M(1, 0);
				C(1, 0) = -M(0, 1);
				C(1, 1) = M(0, 0);
				return C;
			}
			for (int i = 0; i < 3; ++i)
			{
				const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
				for (int j = 0; j < 3; ++j)
				{
					const int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
					C(i, j) = M(i1, j1) * M(i2, j2) - M(i1, j2) * M(i2, j1);
				}
			}
			return C;
		}

		/// Gradient coefficients by component: out(j, c * n_q + b) = G(b, j * dim + c).
		Eigen::MatrixXd gradients_by_component(const Eigen::MatrixXd &G, const int dim)
		{
			const int nqc = G.rows(), n = G.cols() / dim;
			Eigen::MatrixXd out(n, dim * nqc);
			for (int j = 0; j < n; ++j)
				for (int c = 0; c < dim; ++c)
					for (int b = 0; b < nqc; ++b)
						out(j, c * nqc + b) = G(b, j * dim + c);
			return out;
		}

		void project_psd(Eigen::MatrixXd &H)
		{
			Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(0.5 * (H + H.transpose()));
			const Eigen::VectorXd ev = es.eigenvalues().cwiseMax(0.);
			H = es.eigenvectors() * ev.asDiagonal() * es.eigenvectors().transpose();
		}
	} // namespace

	BernsteinIsometricForm::BernsteinIsometricForm(const int n_bases,
												   std::vector<basis::ElementBases> &bases,
												   const std::vector<basis::ElementBases> &geom_bases,
												   const assembler::Assembler &assembler,
												   assembler::AssemblyValsCache &ass_vals_cache,
												   const double t, const double dt,
												   const bool is_volume,
												   const Params &params)
		: BernsteinValidityForm(n_bases, bases, geom_bases, assembler, ass_vals_cache, t, dt, is_volume, params, "JensenIsometric")
	{
		if (params_.bound != Bound::Jensen)
			log_and_throw_error("Bernstein isometric form: the bound option applies to the JensenAMIPS material only");

		// Barrier and normalization (the energy at the rotations: dim, or dim + 2 for the inverse barrier).
		const auto par = assembler_.parameters();
		const RowVectorNd uv = RowVectorNd::Zero(dim_);
		{
			const RowVectorNd p = geom_bases_[0].bases.front().global().front().node;
			barrier_ = par.at("barrier")(uv, p, 0, 0) != 0 ? Barrier::Inverse : Barrier::Log;
		}
		const double rest_value = dim_ + (barrier_ == Barrier::Inverse ? 2 : 0);
		for (size_t e = 0; e < elements_.size(); ++e)
		{
			const RowVectorNd p = geom_bases_[e].bases.front().global().front().node;
			elements_[e].normalization = par.at("normalized")(uv, p, 0, e) != 0 ? rest_value : 1;
		}

		logger().info("Bernstein isometric form (|F|^2 + h(det F), h(y) = {}, {}D): order {}, det J degree {} ({} coefficients per leaf), {} quadrature points, tau={} max_depth={} certify_depth={} rel_tol={} element_weight={} hessian={}",
					  barrier_ == Barrier::Inverse ? "2 / y" : "-2 log y", dim_, order_, det_basis_.degree(), det_basis_.size(), quad_w_.size(),
					  params_.tau, params_.max_depth, params_.certify_depth, params_.rel_tol, params_.mean_element_weight ? "mean" : "volume",
					  !params_.project_hessian ? "exact" : (params_.isometric_hessian == HessianMode::Semidefinite ? "semidefinite" : "projected"));
	}

	double BernsteinIsometricForm::barrier_value(const double b, double *d1, double *d2) const
	{
		if (barrier_ == Barrier::Inverse)
		{
			const double r = 1. / b;
			if (d1)
				*d1 = -2 * r * r;
			if (d2)
				*d2 = 4 * r * r * r;
			return 2 * r;
		}
		if (d1)
			*d1 = -2. / b;
		if (d2)
			*d2 = 2. / (b * b);
		return -2 * std::log(b);
	}

	void BernsteinIsometricForm::leaf_weights(const ElementData &ed, const Leaf &leaf, Eigen::VectorXd &c, double &constant) const
	{
		const RowMat VW = Bq_quad_ * (leaf.S * ed.Wc);
		Eigen::VectorXd cw(VW.rows());
		constant = 0;
		for (int k = 0; k < VW.rows(); ++k)
		{
			const double dW = det_small(small_at(VW.row(k).data(), dim_));
			const double wq = quad_w_(k) * leaf.volume_fraction;
			if (barrier_ == Barrier::Inverse)
				cw(k) = wq * dW * dW;
			else
			{
				cw(k) = wq * dW;
				constant += 2 * wq * dW * std::log(dW);
			}
		}
		c = quad_B_.transpose() * cw;
	}

	void BernsteinIsometricForm::update_weights()
	{
		weights_.resize(elements_.size());
		utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int) {
			for (int e = start; e < end; ++e)
			{
				const ElementData &ed = elements_[e];
				// leaves are only ever split: the same count means the same leaves
				if (weights_[e].size() == ed.leaves.size())
					continue;
				weights_[e].resize(ed.leaves.size());
				for (size_t l = 0; l < ed.leaves.size(); ++l)
					leaf_weights(ed, ed.leaves[l], weights_[e][l].c, weights_[e][l].constant);
			}
		});
	}

	void BernsteinIsometricForm::init(const Eigen::VectorXd &x)
	{
		BernsteinValidityForm::init(x);
		update_weights();
	}

	void BernsteinIsometricForm::post_step(const polysolve::nonlinear::PostStepData &data)
	{
		BernsteinValidityForm::post_step(data);
		update_weights();
	}

	double BernsteinIsometricForm::element_energy(const int e, const Eigen::MatrixXd &U, Eigen::VectorXd *grad, Eigen::MatrixXd *hess) const
	{
		const ElementData &ed = elements_[e];
		const int n = U.rows();
		const int N = n * dim_;
		const bool derivs = grad || hess;
		const bool coefficient_hessian = hess && !(params_.project_hessian && params_.isometric_hessian == HessianMode::Semidefinite);
		if (grad)
			grad->setZero(N);
		if (hess)
			hess->setZero(N, N);

		const auto &vinv = det_basis_.vinv();
		const int nb = det_basis_.size();
		const Eigen::MatrixXd Jc = jacobian_coefficients(ed, U);
		const bool cached = e < (int)weights_.size() && weights_[e].size() == ed.leaves.size();

		// barrier term, leaf by leaf
		double E = 0;
		RowMat VJlat, GLbuf, DD;
		Eigen::MatrixXd Jlbuf;
		Eigen::VectorXd cbuf, v(nb), w(nb);
		for (size_t l = 0; l < ed.leaves.size(); ++l)
		{
			const Leaf &leaf = ed.leaves[l];
			const bool root = leaf.path.empty(); // S = identity
			const bool lattice_grad = grad && !hess;
			const Eigen::VectorXd b = leaf_coefficients(leaf, Jc, lattice_grad ? &VJlat : nullptr);
			if (!(b.minCoeff() > 0))
				return inf;
			double K;
			if (cached)
				K = weights_[e][l].constant;
			else
				leaf_weights(ed, leaf, cbuf, K);
			const Eigen::VectorXd &c = cached ? weights_[e][l].c : cbuf;
			E += K;
			for (int m = 0; m < nb; ++m)
			{
				double d1, d2;
				E += c(m) * barrier_value(b(m), derivs ? &d1 : nullptr, derivs ? &d2 : nullptr);
				if (derivs)
				{
					v(m) = c(m) * d1; // dE / db
					w(m) = c(m) * d2; // d2E / db2
				}
			}
			if (!derivs)
				continue;

			if (lattice_grad)
			{
				// gradient only: through the lattice values, d = det J at the lattice points, b = vinv d
				const RowMat *GL = &GL_root_;
				if (!root)
				{
					GLbuf = Bq_lat_ * (leaf.S * Gc_);
					GL = &GLbuf;
				}
				DD.resize(nb, N);
				for (int m = 0; m < nb; ++m)
				{
					const Eigen::Map<const RowMat> Gm(GL->row(m).data(), n, dim_);
					Eigen::Map<RowMat> Dm(DD.row(m).data(), n, dim_);
					Dm.noalias() = Gm.lazyProduct(cofactor_small(small_at(VJlat.row(m).data(), dim_)).transpose());
				}
				grad->noalias() += DD.transpose() * (vinv.transpose() * v);
				continue;
			}

			// Hessian: gradients and second derivatives of b as products of Bernstein polynomials
			if (!root)
				Jlbuf = leaf.S * Jc;
			const Eigen::MatrixXd &Jl = root ? Jc : Jlbuf;
			const Eigen::MatrixXd DB = coefficient_gradients(Jl, root ? Gc_ : Eigen::MatrixXd(leaf.S * Gc_));
			if (grad)
				grad->noalias() += DB.transpose() * v;
			hess->noalias() += DB.transpose() * (w.asDiagonal() * DB);
			if (coefficient_hessian)
				add_coefficient_hessian(Jl, root ? Gbig_root_ : gradients_by_component(leaf.S * Gc_, dim_), v, *hess);
		}

		// D = int |F|^2 dV over the element, by quadrature
		{
			const RowMat VW = Bq_quad_ * ed.Wc;
			const RowMat VJ = Bq_quad_ * Jc;
			RowMat Gp(n, dim_), dTm(n, dim_);
			Eigen::MatrixXd GG;
			if (hess)
				GG.setZero(n, n);
			for (int k = 0; k < VW.rows(); ++k)
			{
				const Small Wk = small_at(VW.row(k).data(), dim_);
				const double dW = det_small(Wk);
				const Small Winv = cofactor_small(Wk).transpose() / dW;
				const Small F = small_at(VJ.row(k).data(), dim_).lazyProduct(Winv);
				const double wk = quad_w_(k) * dW;
				E += wk * F.squaredNorm();
				if (!derivs)
					continue;
				const Eigen::Map<const RowMat> Gk(GQ_root_.row(k).data(), n, dim_);
				Gp.noalias() = Gk.lazyProduct(Winv); // physical gradients
				if (grad)
				{
					dTm.noalias() = Gp.lazyProduct(F.transpose());
					const Eigen::Map<const Eigen::VectorXd> dT(dTm.data(), N); // d|F|^2 / dU / 2, node-major
					grad->noalias() += (2 * wk) * dT;
				}
				if (hess)
					GG.noalias() += (2 * wk) * Gp * Gp.transpose();
			}
			if (hess)
				for (int j = 0; j < n; ++j)
					for (int l = 0; l < n; ++l)
						for (int c = 0; c < dim_; ++c)
							(*hess)(j *dim_ + c, l * dim_ + c) += GG(j, l);
		}

		const double s = ed.material_weight / ed.normalization * (params_.mean_element_weight ? mean_volume_ / ed.volume : 1.);
		E *= s;
		if (grad)
			*grad *= s;
		if (hess)
			*hess *= s;
		if (hess && params_.project_hessian && params_.isometric_hessian == HessianMode::Projected && hess->size() > 0 && !hess->isZero(0))
			project_psd(*hess);
		return E;
	}

	double BernsteinIsometricForm::leaf_gap(const ElementData &ed, const Leaf &leaf, const Eigen::MatrixXd &Jc, double &estimate) const
	{
		// the barrier term's bound minus the barrier term by quadrature (D is the same in both)
		const Eigen::VectorXd b = leaf_coefficients(leaf, Jc);
		Eigen::VectorXd c;
		double bound;
		leaf_weights(ed, leaf, c, bound);
		for (int m = 0; m < b.size(); ++m)
		{
			if (!(b(m) > 0))
			{
				bound = inf;
				break;
			}
			bound += c(m) * barrier_value(b(m), nullptr, nullptr);
		}
		const RowMat VW = Bq_quad_ * (leaf.S * ed.Wc);
		const RowMat VJ = Bq_quad_ * (leaf.S * Jc);
		double D = 0, H = 0;
		for (int k = 0; k < VW.rows(); ++k)
		{
			const Small Wk = small_at(VW.row(k).data(), dim_), Jk = small_at(VJ.row(k).data(), dim_);
			const double dW = det_small(Wk);
			const double wk = quad_w_(k) * leaf.volume_fraction * dW;
			D += wk * Jk.lazyProduct(cofactor_small(Wk).transpose() / dW).squaredNorm();
			const double dJ = det_small(Jk);
			H += dJ > 0 ? wk * barrier_value(dJ / dW, nullptr, nullptr) : inf;
		}
		estimate = D + H;
		return bound - H;
	}
} // namespace polyfem::solver
