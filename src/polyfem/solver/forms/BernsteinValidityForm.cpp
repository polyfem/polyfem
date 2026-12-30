#include "BernsteinValidityForm.hpp"

#include <polyfem/quadrature/ConicalProductQuadrature.hpp>
#include <polyfem/quadrature/TetQuadrature.hpp>
#include <polyfem/quadrature/TriQuadrature.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include <polyfem/utils/Timer.hpp>

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <random>

namespace polyfem::solver
{
	namespace
	{
		constexpr double inf = std::numeric_limits<double>::infinity();

		Eigen::MatrixXd reference_vertices(const int dim)
		{
			Eigen::MatrixXd V = Eigen::MatrixXd::Zero(dim + 1, dim);
			for (int k = 1; k <= dim; ++k)
				V(k, k - 1) = 1;
			return V;
		}

		/// Barycentric coordinates (rows) of points P (rows, reference coordinates).
		Eigen::MatrixXd to_barycentric(const Eigen::MatrixXd &P)
		{
			Eigen::MatrixXd L(P.rows(), P.cols() + 1);
			L.col(0) = 1. - P.rowwise().sum().array();
			L.rightCols(P.cols()) = P;
			return L;
		}

		/// Vertices of child i (uniform split, as the elastic form's quadrature refinement) of simplex V.
		Eigen::MatrixXd child_vertices(const Eigen::MatrixXd &V, const int i)
		{
			const int dim = V.cols();
			return to_barycentric(utils::child_nodes(dim, utils::subdivision::Uniform, i)) * V;
		}

		/// Rest Jacobians W(i, d) = dX_i / dxi_d of the geometric map at reference points P.
		std::vector<Eigen::MatrixXd> rest_jacobians(const basis::ElementBases &gb, const Eigen::MatrixXd &P, const int dim)
		{
			std::vector<Eigen::MatrixXd> W(P.rows(), Eigen::MatrixXd::Zero(dim, dim));
			Eigen::MatrixXd grad;
			for (const auto &b : gb.bases)
			{
				b.eval_grad(P, grad);
				for (const auto &g : b.global())
					for (int m = 0; m < P.rows(); ++m)
						W[m].noalias() += g.val * g.node.transpose() * grad.row(m);
			}
			return W;
		}

		/// Small matrices (2 x 2, 3 x 3) without heap allocation, with closed-form
		/// determinant, cofactor and inverse (Eigen's dynamic-size ones go through LU).
		using Small = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3>;
		using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

		/// The dim x dim matrix stored row by row at p (entry (i, d) at i * dim + d).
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

		/// Cofactor matrix: d det(M) / dM, = det(M) M^-T.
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

		/// vec of an n x dim matrix in node-major order (index j * dim + a).
		inline Eigen::VectorXd node_major(const Eigen::MatrixXd &M)
		{
			const Eigen::MatrixXd T = M.transpose();
			return Eigen::Map<const Eigen::VectorXd>(T.data(), T.size());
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

	BernsteinValidityForm::BernsteinValidityForm(const int n_bases,
												 std::vector<basis::ElementBases> &bases,
												 const std::vector<basis::ElementBases> &geom_bases,
												 const assembler::Assembler &assembler,
												 const bool is_volume,
												 const Params &params)
		: BernsteinValidityForm(n_bases, bases, geom_bases, assembler, is_volume, params, "JensenAMIPS")
	{
	}

	BernsteinValidityForm::BernsteinValidityForm(const int n_bases,
												 std::vector<basis::ElementBases> &bases,
												 const std::vector<basis::ElementBases> &geom_bases,
												 const assembler::Assembler &assembler,
												 const bool is_volume,
												 const Params &params,
												 const std::string &material)
		: n_bases_(n_bases),
		  bases_(bases),
		  geom_bases_(geom_bases),
		  assembler_(assembler),
		  is_volume_(is_volume),
		  dim_(is_volume ? 3 : 2),
		  params_(params)
	{
		if (bases_.empty())
			log_and_throw_error("Bernstein validity form: no elements");

		n_local_ = bases_[0].bases.size();
		for (size_t e = 0; e < bases_.size(); ++e)
		{
			order_ = std::max(order_, bases_[e].bases.front().order());
			order_ = std::max(order_, geom_bases_[e].bases.front().order());
			if ((int)bases_[e].bases.size() != n_local_)
				log_and_throw_error("Bernstein validity form: elements must all have the same number of bases");
		}
		if (order_ < 1)
			log_and_throw_error("Bernstein validity form: invalid order {}", order_);
		const int q = order_ - 1;
		det_basis_ = utils::SimplexBernstein(dim_, dim_ * q);
		jac_basis_ = utils::SimplexBernstein(dim_, q);
		const int nq_coef = jac_basis_.size();

		// Degree-q basis at the det lattice points.
		Bq_lat_.resize(det_basis_.size(), nq_coef);
		for (int m = 0; m < det_basis_.size(); ++m)
			Bq_lat_.row(m) = jac_basis_.eval(det_basis_.lattice().row(m).transpose()).transpose();

		// Subdivision matrices: coefficients on child c = S_child_[c] * coefficients on the parent.
		const Eigen::MatrixXd ref = reference_vertices(dim_);
		for (int c = 0; c < (1 << dim_); ++c)
		{
			const Eigen::MatrixXd child_bary = to_barycentric(child_vertices(ref, c)); // child vertices, parent barycentrics
			const Eigen::MatrixXd pts = jac_basis_.lattice() * child_bary;              // child lattice, parent barycentrics
			Eigen::MatrixXd B(nq_coef, nq_coef);
			for (int m = 0; m < nq_coef; ++m)
				B.row(m) = jac_basis_.eval(pts.row(m).transpose()).transpose();
			S_child_.push_back(jac_basis_.vinv() * B);
		}

		// Reference gradients of the bases in degree-q Bernstein form (element 0's
		// bases; every element is checked to have the same functions).
		{
			const Eigen::MatrixXd P_jac = jac_basis_.lattice().rightCols(dim_);
			Eigen::MatrixXd vals(nq_coef, n_local_ * dim_), g;
			for (int j = 0; j < n_local_; ++j)
			{
				bases_[0].bases[j].eval_grad(P_jac, g);
				for (int m = 0; m < nq_coef; ++m)
					for (int d = 0; d < dim_; ++d)
						vals(m, j * dim_ + d) = g(m, d);
			}
			Gc_ = jac_basis_.vinv() * vals;

			const Eigen::MatrixXd P_lat = det_basis_.lattice().rightCols(dim_);
			const Eigen::MatrixXd G_lat = Bq_lat_ * Gc_;
			for (size_t e = 0; e < bases_.size(); ++e)
				for (int j = 0; j < n_local_; ++j)
				{
					bases_[e].bases[j].eval_grad(P_lat, g);
					for (int m = 0; m < g.rows(); ++m)
						if ((g.row(m) - G_lat.block(m, j * dim_, 1, dim_)).norm() > 1e-9 * (1 + g.row(m).norm()))
							log_and_throw_error("Bernstein validity form: basis {} of element {} is not a polynomial of degree {} matching element 0's", j, e, order_);
				}
		}

		// Quadrature for the volumes and for the Jensen numerators. The weights must
		// be positive: the Jensen bound needs every numerator Q_a >= 0, which
		// negative weights guarantee only where the quadrature is exact (straight
		// elements), and the Hessian factors sqrt(2 w_k h_k). Polyfem's rules stop
		// at order 15, whose tet rule (Grundmann-Moller) has negative weights; the
		// conical product rule covers those cases.
		const int qorder = params_.quadrature_order > 0
							   ? params_.quadrature_order
							   : std::max((dim_ + 2) * q, 1);
		quadrature::Quadrature quad;
		if (qorder <= 15)
		{
			if (dim_ == 3)
				quadrature::TetQuadrature().get_quadrature(qorder, quad);
			else
				quadrature::TriQuadrature().get_quadrature(qorder, quad);
		}
		if (qorder > 15 || !(quad.weights.array() > 0).all())
		{
			quadrature::conical_product_quadrature(dim_, qorder, quad);
			logger().debug("Bernstein validity form: conical product quadrature of order {} ({} points)", qorder, quad.weights.size());
		}
		if (!(quad.weights.array() > 0).all())
			log_and_throw_error("Bernstein validity form: the quadrature rule of order {} has non-positive weights; the Jensen bound requires positive weights", qorder);
		quad_w_ = quad.weights;
		ref_volume_ = quad.weights.sum();
		const Eigen::MatrixXd quad_bary = to_barycentric(quad.points);
		quad_B_.resize(quad.points.rows(), det_basis_.size());
		Bq_quad_.resize(quad.points.rows(), nq_coef);
		for (int k = 0; k < quad.points.rows(); ++k)
		{
			quad_B_.row(k) = det_basis_.eval(quad_bary.row(k).transpose()).transpose();
			Bq_quad_.row(k) = jac_basis_.eval(quad_bary.row(k).transpose()).transpose();
		}

		// Tables for the derivatives.
		GQ_root_ = Bq_quad_ * Gc_;
		GL_root_ = Bq_lat_ * Gc_;
		Gbig_root_ = gradients_by_component(Gc_, dim_);
		{
			const utils::SimplexBernstein sq(dim_, 2 * q), cof(dim_, (dim_ - 1) * q);
			prod_jj_ = product_table(jac_basis_, jac_basis_, sq);
			prod_cg_ = product_table(cof, jac_basis_, det_basis_);
			n_cof_ = cof.size();
		}

		// Structural zeros of a degenerate corner at leaf vertex v: the det lattice
		// point at v (kind 1), and with it the first ring around v (kind 2).
		{
			const int nd = det_basis_.degree();
			const Eigen::MatrixXd &L = det_basis_.lattice();
			for (int kind = 1; kind <= 2; ++kind)
			{
				zero_sets_[kind - 1].resize(dim_ + 1);
				zero_quad_factor_[kind - 1].resize(dim_ + 1);
				zero_quad_factor_smooth_[kind - 1].resize(dim_ + 1);
				for (int v = 0; v <= dim_; ++v)
				{
					auto &Z = zero_sets_[kind - 1][v];
					for (int m = 0; m < L.rows(); ++m)
					{
						const double nv = L(m, v) * nd; // multi-index entry at v
						if (std::abs(nv - nd) < 1e-9 || (kind == 2 && std::abs(nv - (nd - 1)) < 1e-9))
							Z.push_back(m);
					}
					Eigen::VectorXd s = Eigen::VectorXd::Ones(quad_B_.rows());
					for (const int m : Z)
						s -= quad_B_.col(m);
					zero_quad_factor_[kind - 1][v] = s.array().pow(-1 - 2. / dim_);
					zero_quad_factor_smooth_[kind - 1][v] = s.array().pow(-1 - 4. / dim_);
				}
			}
		}

		// Material parameters (the Jensen bound reimplements AMIPS; a subclass may
		// reimplement another material, which sets its own normalization).
		elements_.resize(bases_.size());
		const bool amips = material == "JensenAMIPS";
		{
			if (assembler_.name() != material)
				log_and_throw_error("{}: the material must be {}, not {}", amips ? "Jensen bound" : "Bernstein validity form", material, assembler_.name());
			const auto par = assembler_.parameters();
			for (size_t e = 0; e < bases_.size(); ++e)
			{
				const RowVectorNd p = geom_bases_[e].bases.front().global().front().node;
				const RowVectorNd uv = RowVectorNd::Zero(dim_);
				if (amips)
				{
					const double power = par.at("power")(uv, p, 0, e);
					const double use_rest = par.at("use_rest_pose")(uv, p, 0, e);
					if (power != 1)
						log_and_throw_error("Jensen bound: AMIPS power {} is not supported (only 1)", power);
					if (use_rest == 0)
						log_and_throw_error("Jensen bound: AMIPS without use_rest_pose is not supported");
				}
				elements_[e].material_weight = par.at("weight")(uv, p, 0, e);
				elements_[e].normalization = par.at("normalized")(uv, p, 0, e) != 0 ? dim_ : 1;
			}
		}

		for (size_t e = 0; e < bases_.size(); ++e)
			setup_element(e);
		{
			std::vector<double> vols;
			for (const auto &ed : elements_)
				vols.push_back(ed.volume);
			std::sort(vols.begin(), vols.end());
			const auto q = [&](double f) { return vols[std::min<size_t>(vols.size() - 1, f * vols.size())]; };
			mean_volume_ = std::accumulate(vols.begin(), vols.end(), 0.) / vols.size();
			logger().info("Bernstein validity form: rest volumes min {:g}, 1% {:g}, 10% {:g}, median {:g}, 90% {:g}, max {:g}",
						  vols.front(), q(0.01), q(0.1), q(0.5), q(0.9), vols.back());
			// Shape of the smallest elements: singular values of the rest Jacobian at the centroid.
			int n_tiny = 0;
			std::vector<std::pair<double, int>> by_vol;
			for (size_t e = 0; e < elements_.size(); ++e)
			{
				by_vol.emplace_back(elements_[e].volume, e);
				if (elements_[e].volume < 1e-6 * mean_volume_)
					++n_tiny;
			}
			std::sort(by_vol.begin(), by_vol.end());
			const Eigen::VectorXd centroid = Eigen::VectorXd::Constant(dim_ + 1, 1. / (dim_ + 1));
			const auto shape = [&](const int e) {
				const Eigen::MatrixXd Wm = matrices_at(jac_basis_.eval(centroid).transpose(), elements_[e].Wc)[0];
				Eigen::JacobiSVD<Eigen::MatrixXd> svd(Wm);
				return svd.singularValues();
			};
			std::vector<std::string> desc;
			for (const size_t i : {size_t(0), size_t(1), size_t(2), by_vol.size() / 20, by_vol.size() / 2})
			{
				if (i >= by_vol.size()) // meshes with fewer than 3 elements
					continue;
				const Eigen::VectorXd sv = shape(by_vol[i].second);
				desc.push_back(fmt::format("{} (vol {:.2g}): sigma [{:.2g}]", by_vol[i].second, by_vol[i].first, fmt::join(sv.data(), sv.data() + sv.size(), ", ")));
			}
			logger().info("Bernstein validity form: {} elements below 1e-6 of the mean volume; rest Jacobian singular values: {}", n_tiny, fmt::join(desc, "; "));
		}

		if (params_.final_check && !utils::conservative_check_supported(dim_, bases_, geom_bases_))
		{
			// final_check only reports; without a conservative check for these elements it would throw at the end of the solve
			logger().warn("Bernstein validity form: no conservative check for {}D elements of order {}; final_check skipped (the certificate still holds)", dim_, order_);
			params_.final_check = false;
		}

		if (!amips)
			return; // a subclass logs its own settings
		if (params_.bound == Bound::Jensen)
			logger().info("Bernstein validity form (Jensen bound of AMIPS, {}D): order {}, det J degree {} ({} coefficients per leaf), {} quadrature points, tau={} max_depth={} certify_depth={} rel_tol={} element_weight={}",
						  dim_, order_, det_basis_.degree(), det_basis_.size(), quad_w_.size(),
						  params_.tau, params_.max_depth, params_.certify_depth, params_.rel_tol, params_.mean_element_weight ? "mean" : "volume");
		else
			logger().info("Bernstein validity form (smooth bound of AMIPS, {}D): order {}, det J degree {} ({} coefficients per leaf), {} quadrature points, tau={} max_depth={} certify_depth={} rel_tol={} element_weight={} hessian={}",
						  dim_, order_, det_basis_.degree(), det_basis_.size(), quad_w_.size(),
						  params_.tau, params_.max_depth, params_.certify_depth, params_.rel_tol, params_.mean_element_weight ? "mean" : "volume",
						  !params_.project_hessian ? "exact" : (params_.smooth_hessian == SmoothHessian::Semidefinite ? "semidefinite" : "projected"));
	}

	void BernsteinValidityForm::set_constraint_info(const std::vector<int> &fixed_dofs,
													const std::vector<std::pair<std::string, std::vector<int>>> &penalty_dofs)
	{
		std::vector<std::pair<std::string, std::vector<int>>> sets{{"dirichlet", fixed_dofs}};
		sets.insert(sets.end(), penalty_dofs.begin(), penalty_dofs.end());
		assert(sets.size() < 31);

		// Corner nodes: the local basis that is 1 at reference corner c.
		const int nc = dim_ + 1;
		const Eigen::MatrixXd corners = reference_vertices(dim_);
		// A generic point on each facet (facet f is opposite corner f): a Lagrange basis lies on
		// the facet iff it does not vanish there.
		Eigen::MatrixXd facet_points(nc, dim_);
		for (int f = 0; f < nc; ++f)
		{
			facet_points.row(f).setZero();
			// generic barycentric weights on the facet's dim corners (summing to 1)
			const double w3[3] = {0.2, 0.3, 0.5}, w2[2] = {0.4, 0.6};
			const double *w = dim_ == 3 ? w3 : w2;
			for (int c = 0, i = 0; c < nc; ++c)
				if (c != f)
					facet_points.row(f) += w[i++] * corners.row(c);
		}
		corner_nodes_.setConstant(elements_.size(), nc, -1);
		corner_rest_.setZero(elements_.size(), nc * dim_);
		std::vector<std::vector<bool>> is_corner(elements_.size());
		std::vector<std::vector<int>> on_facets(elements_.size());
		utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int) {
			Eigen::MatrixXd val;
			for (int e = start; e < end; ++e)
			{
				const auto &bs = bases_[e].bases;
				is_corner[e].assign(bs.size(), false);
				on_facets[e].assign(bs.size(), 0);
				for (size_t j = 0; j < bs.size(); ++j)
				{
					bs[j].eval_basis(facet_points, val);
					for (int f = 0; f < nc; ++f)
						if (std::abs(val(f)) > 1e-10)
							on_facets[e][j] |= 1 << f;
					if (bs[j].global().size() != 1)
						continue;
					bs[j].eval_basis(corners, val);
					for (int c = 0; c < nc; ++c)
						if (val(c) > 0.5)
						{
							is_corner[e][j] = true;
							corner_nodes_(e, c) = bs[j].global()[0].index;
							corner_rest_.block(e, c * dim_, 1, dim_) = bs[j].global()[0].node.leftCols(dim_);
						}
				}
			}
		});

		// a node counts as fixed if all its dim dofs are in the set
		constraint_names_.clear();
		constraint_counts_.clear();
		corner_masks_.setZero(elements_.size(), nc);
		face_masks_.setZero(elements_.size(), nc);
		for (size_t k = 0; k < sets.size(); ++k)
		{
			const auto &[name, dofs] = sets[k];
			std::vector<int> per_node(n_bases_, 0);
			for (const int d : dofs)
				if (d >= 0 && d / dim_ < n_bases_)
					++per_node[d / dim_];
			const auto fixed = [&](const int node) { return node >= 0 && node < n_bases_ && per_node[node] >= dim_; };

			Eigen::MatrixXi counts = Eigen::MatrixXi::Zero(elements_.size(), 2);
			for (size_t e = 0; e < elements_.size(); ++e)
			{
				const auto &bs = bases_[e].bases;
				for (size_t j = 0; j < bs.size(); ++j)
				{
					bool f = !bs[j].global().empty();
					for (const auto &g : bs[j].global())
						f = f && fixed(g.index);
					counts(e, 1) += f;
					counts(e, 0) += f && is_corner[e][j];
				}
				for (int c = 0; c < nc; ++c)
					if (fixed(corner_nodes_(e, c)))
						corner_masks_(e, c) |= 1 << k;
				// facets whose nodes are all fixed
				int open_facets = 0;
				for (size_t j = 0; j < bs.size(); ++j)
				{
					bool f = !bs[j].global().empty();
					for (const auto &g : bs[j].global())
						f = f && fixed(g.index);
					if (!f)
						open_facets |= on_facets[e][j];
				}
				for (int c = 0; c < nc; ++c)
					if (!(open_facets & (1 << c)))
						face_masks_(e, c) |= 1 << k;
			}
			constraint_names_.push_back(name);
			constraint_counts_.push_back(counts);

			int n_nodes = 0;
			for (const int c : per_node)
				n_nodes += c >= dim_;
			std::vector<int> hist(nc + 1, 0);
			for (int e = 0; e < counts.rows(); ++e)
				++hist[std::min(counts(e, 0), nc)];
			logger().info("Bernstein validity: constraint '{}' fixes {} dofs, {} whole nodes; elements by number of fixed vertices (0..{}): [{}]",
						  name, dofs.size(), n_nodes, nc, fmt::join(hist, ", "));
		}
	}

	std::string BernsteinValidityForm::constraint_summary(const int e) const
	{
		std::string s;
		for (size_t k = 0; k < constraint_names_.size(); ++k)
			s += fmt::format(", {} {}v/{}n", constraint_names_[k], constraint_counts_[k](e, 0), constraint_counts_[k](e, 1));
		return s;
	}

	void BernsteinValidityForm::write_element_csv(const Eigen::VectorXd &x) const
	{
		const std::string path = "bernstein_elements.csv";
		std::ofstream out(path);
		const int nc = dim_ + 1;
		out << "element,volume_over_mean,min_b_over_J0,leaves";
		for (const auto &n : constraint_names_)
			out << "," << n << "_fixed_vertices," << n << "_fixed_nodes";
		// corners: global node, constraint bit mask (bit k = k-th constraint above), rest and current positions
		const char *xyz = "xyz";
		for (int c = 0; c < nc; ++c)
		{
			out << ",v" << c << ",mask" << c << ",fmask" << c;
			for (int d = 0; d < dim_; ++d)
				out << ",r" << xyz[d] << c;
			for (int d = 0; d < dim_; ++d)
				out << ",p" << xyz[d] << c;
		}
		out << "\n";
		out.precision(12);
		for (size_t e = 0; e < elements_.size(); ++e)
		{
			out << e << "," << elements_[e].volume / mean_volume_ << "," << element_min_coefficient(e, local_displacement(e, x)) << "," << elements_[e].leaves.size();
			for (const auto &c : constraint_counts_)
				out << "," << c(e, 0) << "," << c(e, 1);
			for (int c = 0; c < nc; ++c)
			{
				const int v = corner_nodes_(e, c);
				out << "," << v << "," << corner_masks_(e, c) << "," << face_masks_(e, c);
				for (int d = 0; d < dim_; ++d)
					out << "," << corner_rest_(e, c * dim_ + d);
				for (int d = 0; d < dim_; ++d)
					out << "," << corner_rest_(e, c * dim_ + d) + (v >= 0 ? x(v * dim_ + d) : 0.);
			}
			out << "\n";
		}
		logger().info("Bernstein validity: per-element data written to {}", path);
	}

	void BernsteinValidityForm::write_element_curves(const Eigen::VectorXd &x, const std::string &path) const
	{
		if (dim_ != 2)
			return;
		// samples along the edges v0 -> v1 -> v2 -> v0 of the reference triangle
		const int ns = 3 * order_ + 1;
		const Eigen::MatrixXd V = reference_vertices(dim_);
		Eigen::MatrixXd P(3 * ns, dim_);
		for (int k = 0; k < 3; ++k)
			for (int i = 0; i < ns; ++i)
				P.row(k * ns + i) = V.row(k) + (V.row((k + 1) % 3) - V.row(k)) * (double(i) / ns);
		std::ofstream out(path);
		out << "element,min_b_over_J0,volume_over_mean,n_samples,xy\n";
		out.precision(9);
		Eigen::MatrixXd val;
		for (size_t e = 0; e < elements_.size(); ++e)
		{
			Eigen::MatrixXd pos = Eigen::MatrixXd::Zero(P.rows(), dim_);
			for (const auto &b : geom_bases_[e].bases)
			{
				b.eval_basis(P, val);
				for (const auto &g : b.global())
					pos.noalias() += g.val * val * g.node.leftCols(dim_);
			}
			const Eigen::MatrixXd U = local_displacement(e, x);
			for (int j = 0; j < n_local_; ++j)
			{
				bases_[e].bases[j].eval_basis(P, val);
				pos.noalias() += val * U.row(j);
			}
			out << e << "," << element_min_coefficient(e, U) << "," << elements_[e].volume / mean_volume_ << "," << P.rows() << ",";
			for (int i = 0; i < P.rows(); ++i)
				out << (i ? " " : "") << pos(i, 0) << " " << pos(i, 1);
			out << "\n";
		}
		logger().info("Bernstein validity: element boundaries written to {}", path);
	}

	BernsteinValidityForm::Leaf BernsteinValidityForm::child(const Leaf &parent, const int c) const
	{
		Leaf leaf;
		leaf.path = parent.path;
		leaf.path.push_back(c);
		leaf.S = S_child_[c] * parent.S;
		leaf.vertices = child_vertices(parent.vertices, c);
		leaf.volume_fraction = parent.volume_fraction * std::ldexp(1., -dim_);
		if (parent.zero_vertex >= 0)
			for (int v = 0; v <= dim_; ++v)
				if (leaf.vertices.row(v) == parent.vertices.row(parent.zero_vertex)) // midpoint splits keep corners exact
				{
					leaf.zero_vertex = v;
					leaf.zero_kind = parent.zero_kind;
				}
		return leaf;
	}

	const std::vector<int> &BernsteinValidityForm::zero_set(const Leaf &leaf) const
	{
		static const std::vector<int> none;
		return leaf.zero_vertex < 0 ? none : zero_sets_[leaf.zero_kind - 1][leaf.zero_vertex];
	}

	double BernsteinValidityForm::leaf_min(const Leaf &leaf, const Eigen::VectorXd &b) const
	{
		const auto &Z = zero_set(leaf);
		if (Z.empty())
			return b.minCoeff();
		double m = inf;
		for (int a = 0; a < b.size(); ++a)
			if (std::find(Z.begin(), Z.end(), a) == Z.end())
				m = std::min(m, b(a));
		return m;
	}

	void BernsteinValidityForm::keep_collapsed(const int e, Eigen::MatrixXd &D) const
	{
		const ElementData &ed = elements_[e];
		for (const int near_v : ed.near_nodes)
			D.row(near_v) = D.row(ed.degenerate_vertex);
	}

	void BernsteinValidityForm::check_collapse(const Eigen::VectorXd &x) const
	{
		if (!degenerate_ || degenerate_->empty())
			return;
		for (size_t e = 0; e < elements_.size(); ++e)
		{
			const ElementData &ed = elements_[e];
			if (ed.degenerate_vertex < 0)
				continue;
			const Eigen::MatrixXd U = local_displacement(e, x);
			for (const int near_v : ed.near_nodes)
				if (U.row(near_v) != U.row(ed.degenerate_vertex))
					log_and_throw_error("Bernstein validity form: element {}: the control point collapsed onto local vertex {} has moved away from it "
										"(the degenerate corner's dofs must be identified by the solver)", e, ed.degenerate_vertex);
		}
	}

	void BernsteinValidityForm::set_degenerate(const utils::DegenerateMesh *m)
	{
		if (initialized_)
			log_and_throw_error("Bernstein validity form: set_degenerate after init");
		degenerate_ = m;
		if (!m || m->empty())
			return;
		if ((int)m->corners.size() != (int)elements_.size())
			log_and_throw_error("Bernstein validity form: {} degenerate corner entries for {} elements", m->corners.size(), elements_.size());
		int marked[3] = {0, 0, 0};
		double worst = 0;
		for (size_t e = 0; e < elements_.size(); ++e)
		{
			const auto &c = m->corners[e];
			ElementData &ed = elements_[e];
			if (c.vertex < 0)
				continue;
			if (c.near_nodes.empty() || c.near_nodes.size() > 2)
				log_and_throw_error("Bernstein validity form: element {} has {} control points collapsed at a corner (1 or 2 supported)", e, c.near_nodes.size());
			ed.degenerate_vertex = c.vertex;
			ed.near_nodes = c.near_nodes;
			for (auto &leaf : ed.leaves)
				if (leaf.path.empty())
				{
					leaf.zero_vertex = c.vertex;
					leaf.zero_kind = c.near_nodes.size();
				}
			++marked[c.near_nodes.size()];
			// The structural zeros must be zeros of the rest geometry.
			std::vector<Eigen::MatrixXd> Jl = matrices_at(Bq_lat_, ed.Wc);
			Eigen::VectorXd d(Jl.size());
			for (size_t k = 0; k < Jl.size(); ++k)
				d(k) = Jl[k].determinant();
			const Eigen::VectorXd b = det_basis_.vinv() * d;
			for (const int a : zero_sets_[c.near_nodes.size() - 1][c.vertex])
				worst = std::max(worst, std::abs(b(a)) / ed.J0);
		}
		logger().info("Bernstein validity form: {} elements with a degenerate corner ({} with one collapsed control point, {} with two); largest structural-zero coefficient at rest |b|/J0 = {:g}",
					  marked[1] + marked[2], marked[1], marked[2], worst);
		if (!(worst < 1e-8))
			log_and_throw_error("Bernstein validity form: a declared degenerate corner is not a zero of det J at rest (|b|/J0 = {:g})", worst);
	}

	void BernsteinValidityForm::setup_element(const int e)
	{
		ElementData &ed = elements_[e];
		Leaf root;
		root.S = Eigen::MatrixXd::Identity(jac_basis_.size(), jac_basis_.size());
		root.vertices = reference_vertices(dim_);
		ed.leaves.assign(1, root);

		// rest Jacobian in degree-q Bernstein form
		const auto W = rest_jacobians(geom_bases_[e], jac_basis_.lattice().rightCols(dim_), dim_);
		Eigen::MatrixXd vals(W.size(), dim_ * dim_);
		for (size_t m = 0; m < W.size(); ++m)
			for (int i = 0; i < dim_; ++i)
				for (int d = 0; d < dim_; ++d)
					vals(m, i * dim_ + d) = W[m](i, d);
		ed.Wc = jac_basis_.vinv() * vals;

		double vol = 0;
		const auto Wq = matrices_at(Bq_quad_, ed.Wc);
		for (size_t k = 0; k < Wq.size(); ++k)
			vol += quad_w_(k) * Wq[k].determinant();
		ed.volume = vol;
		ed.J0 = vol / ref_volume_;
		if (!(ed.J0 > 0))
			log_and_throw_error("Bernstein validity form: element {} has rest volume {}", e, vol);
	}

	Eigen::MatrixXd BernsteinValidityForm::local_displacement(const int e, const Eigen::VectorXd &x) const
	{
		const auto &bs = bases_[e];
		Eigen::MatrixXd U = Eigen::MatrixXd::Zero(bs.bases.size(), dim_);
		for (size_t i = 0; i < bs.bases.size(); ++i)
			for (const auto &g : bs.bases[i].global())
				U.row(i) += g.val * x.segment(g.index * dim_, dim_).transpose();
		return U;
	}

	Eigen::MatrixXd BernsteinValidityForm::jacobian_coefficients(const ElementData &ed, const Eigen::MatrixXd &U, const bool with_rest) const
	{
		// Jc(b, i * dim + d) = sum_j U(j, i) Gc_(b, j * dim + d)
		const int nq_coef = jac_basis_.size();
		Eigen::MatrixXd Jc(nq_coef, dim_ * dim_);
		for (int d = 0; d < dim_; ++d)
		{
			// the columns j * dim + d of Gc_
			const Eigen::Map<const Eigen::MatrixXd, 0, Eigen::OuterStride<>> Gd(Gc_.data() + d * nq_coef, nq_coef, n_local_, Eigen::OuterStride<>(dim_ * nq_coef));
			for (int i = 0; i < dim_; ++i)
				Jc.col(i * dim_ + d).noalias() = Gd * U.col(i);
		}
		if (with_rest)
			Jc += ed.Wc;
		return Jc;
	}

	std::vector<Eigen::MatrixXd> BernsteinValidityForm::matrices_at(const Eigen::MatrixXd &B, const Eigen::MatrixXd &C) const
	{
		const Eigen::MatrixXd V = B * C;
		std::vector<Eigen::MatrixXd> out(V.rows(), Eigen::MatrixXd(dim_, dim_));
		for (int m = 0; m < V.rows(); ++m)
			for (int i = 0; i < dim_; ++i)
				for (int d = 0; d < dim_; ++d)
					out[m](i, d) = V(m, i * dim_ + d);
		return out;
	}

	std::vector<Eigen::MatrixXd> BernsteinValidityForm::gradients_at(const Eigen::MatrixXd &B, const Leaf &leaf) const
	{
		const Eigen::MatrixXd V = B * (leaf.S * Gc_);
		std::vector<Eigen::MatrixXd> out(V.rows(), Eigen::MatrixXd(n_local_, dim_));
		for (int m = 0; m < V.rows(); ++m)
			for (int j = 0; j < n_local_; ++j)
				for (int d = 0; d < dim_; ++d)
					out[m](j, d) = V(m, j * dim_ + d);
		return out;
	}

	Eigen::VectorXd BernsteinValidityForm::leaf_coefficients(const Leaf &leaf, const Eigen::MatrixXd &Jc, RowMat *J) const
	{
		RowMat V = Bq_lat_ * (leaf.S * Jc); // lattice Jacobians, one per row
		Eigen::VectorXd d(V.rows());
		for (int m = 0; m < V.rows(); ++m)
			d(m) = det_small(small_at(V.row(m).data(), dim_));
		if (J)
			*J = std::move(V);
		Eigen::VectorXd b = det_basis_.vinv() * d;
		for (const int a : zero_set(leaf))
			b(a) = 0;
		return b;
	}

	std::vector<BernsteinValidityForm::ProductEntry> BernsteinValidityForm::product_table(const utils::SimplexBernstein &A, const utils::SimplexBernstein &B, const utils::SimplexBernstein &C)
	{
		// B^r_a B^s_b = C(r, a) C(s, b) / C(r + s, a + b) B^(r+s)_(a+b), C the multinomial coefficients
		const auto multinomial = [](const Eigen::MatrixXi &al, const int r) {
			double f = std::tgamma(al.row(r).sum() + 1.);
			for (int i = 0; i < al.cols(); ++i)
				f /= std::tgamma(al(r, i) + 1.);
			return f;
		};
		const int m = C.alpha().cols();
		std::map<std::vector<int>, int> index;
		for (int c = 0; c < C.size(); ++c)
		{
			std::vector<int> key(m);
			for (int i = 0; i < m; ++i)
				key[i] = C.alpha()(c, i);
			index[key] = c;
		}
		std::vector<ProductEntry> out;
		for (int a = 0; a < A.size(); ++a)
			for (int b = 0; b < B.size(); ++b)
			{
				std::vector<int> key(m);
				for (int i = 0; i < m; ++i)
					key[i] = A.alpha()(a, i) + B.alpha()(b, i);
				const int c = index.at(key);
				out.push_back({a, b, c, multinomial(A.alpha(), a) * multinomial(B.alpha(), b) / multinomial(C.alpha(), c)});
			}
		return out;
	}

	Eigen::MatrixXd BernsteinValidityForm::coefficient_gradients(const Eigen::MatrixXd &Jl, const Eigen::MatrixXd &Gl) const
	{
		const int D = dim_, n = Gl.cols() / D;
		// cofactor coefficients: Cf(s, i * dim + d) = d det / dJ_id, degree (dim - 1) q
		RowMat Cf = RowMat::Zero(n_cof_, D * D);
		if (D == 2)
		{
			Cf.col(0) = Jl.col(3);
			Cf.col(1) = -Jl.col(2);
			Cf.col(2) = -Jl.col(1);
			Cf.col(3) = Jl.col(0);
		}
		else
			for (const auto &t : prod_jj_)
				for (int i = 0; i < 3; ++i)
				{
					const int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
					for (int d = 0; d < 3; ++d)
					{
						const int d1 = (d + 1) % 3, d2 = (d + 2) % 3;
						Cf(t.c, i * 3 + d) += t.w * (Jl(t.a, i1 * 3 + d1) * Jl(t.b, i2 * 3 + d2) - Jl(t.a, i1 * 3 + d2) * Jl(t.b, i2 * 3 + d1));
					}
				}

		// DB(g, j * dim + i) = sum_d [cof(i, d) G(j, d)]_g
		const RowMat GlR = Gl;
		RowMat DB = RowMat::Zero(det_basis_.size(), n * D);
		double cw[9];
		for (const auto &t : prod_cg_)
		{
			const double *cf = Cf.row(t.a).data();
			for (int r = 0; r < D * D; ++r)
				cw[r] = t.w * cf[r];
			const double *g = GlR.row(t.b).data();
			double *out = DB.row(t.c).data();
			if (D == 3)
				for (int j = 0; j < n; ++j)
				{
					const double *gj = g + 3 * j;
					double *oj = out + 3 * j;
					oj[0] += gj[0] * cw[0] + gj[1] * cw[1] + gj[2] * cw[2];
					oj[1] += gj[0] * cw[3] + gj[1] * cw[4] + gj[2] * cw[5];
					oj[2] += gj[0] * cw[6] + gj[1] * cw[7] + gj[2] * cw[8];
				}
			else
				for (int j = 0; j < n; ++j)
				{
					const double *gj = g + 2 * j;
					double *oj = out + 2 * j;
					oj[0] += gj[0] * cw[0] + gj[1] * cw[1];
					oj[1] += gj[0] * cw[2] + gj[1] * cw[3];
				}
		}
		return DB;
	}

	void BernsteinValidityForm::add_coefficient_hessian(const Eigen::MatrixXd &Jl, const Eigen::MatrixXd &Gbig, const Eigen::VectorXd &v, Eigen::MatrixXd &H) const
	{
		// Block (a, b), a != b, of sum_g v_g d2 b_g / dU2: sum_{c != d} G_c Y_abcd G_d^T with
		// G_c(j, x) the coefficient x of G(j, c) and Y_abcd(x, y) = sum_g v_g [M_ab(c, d) B_x B_y]_g,
		// M_ab(c, d) = d2 det / dJ_ac dJ_bd: eps_ab eps_cd in 2D, eps_abe eps_cdf J_ef in 3D.
		const int D = dim_, nqc = jac_basis_.size(), n = Gbig.rows();
		const auto eps = [](const int i, const int j, const int k) { return (i - j) * (j - k) * (k - i) / 2; };
		// Y[ef](x, y) = sum_g v_g [J_ef B_x B_y]_g in 3D, Y[0](x, y) = sum_g v_g [B_x B_y]_g in 2D
		std::vector<Eigen::MatrixXd> Y(D == 3 ? 9 : 1, Eigen::MatrixXd::Zero(nqc, nqc));
		if (D == 2)
			for (const auto &t : prod_jj_)
				Y[0](t.a, t.b) += t.w * v(t.c);
		else
		{
			// u(s, ef) = sum_g v_g [J_ef B_s]_g, B_s of degree 2 q
			Eigen::MatrixXd u = Eigen::MatrixXd::Zero(n_cof_, 9);
			for (const auto &t : prod_cg_)
			{
				const double wv = t.w * v(t.c);
				for (int ef = 0; ef < 9; ++ef)
					u(t.a, ef) += wv * Jl(t.b, ef);
			}
			for (const auto &t : prod_jj_)
				for (int ef = 0; ef < 9; ++ef)
					Y[ef](t.a, t.b) += t.w * u(t.c, ef);
		}

		Eigen::MatrixXd Ybig(D * nqc, D * nqc), GY, blk;
		for (int a = 0; a < D; ++a)
			for (int b = a + 1; b < D; ++b)
			{
				Ybig.setZero();
				for (int c = 0; c < D; ++c)
					for (int d = 0; d < D; ++d)
					{
						if (c == d)
							continue;
						if (D == 2)
							Ybig.block(c * nqc, d * nqc, nqc, nqc) = double(eps(a, b, 2) * eps(c, d, 2)) * Y[0];
						else
						{
							const int e = 3 - a - b, f = 3 - c - d;
							Ybig.block(c * nqc, d * nqc, nqc, nqc) = double(eps(a, b, e) * eps(c, d, f)) * Y[e * 3 + f];
						}
					}
				GY.noalias() = Gbig * Ybig;
				blk.noalias() = GY * Gbig.transpose();
				for (int j = 0; j < n; ++j)
					for (int k = 0; k < n; ++k)
					{
						H(j * D + a, k * D + b) += blk(j, k);
						H(k * D + b, j * D + a) += blk(j, k);
					}
			}
	}

	double BernsteinValidityForm::element_min_coefficient(const int e, const Eigen::MatrixXd &U) const
	{
		const ElementData &ed = elements_[e];
		const Eigen::MatrixXd Jc = jacobian_coefficients(ed, U);
		double m = inf;
		for (const auto &leaf : ed.leaves)
			m = std::min(m, leaf_min(leaf, leaf_coefficients(leaf, Jc)));
		return m / ed.J0;
	}

	double BernsteinValidityForm::element_energy(const int e, const Eigen::MatrixXd &U, Eigen::VectorXd *grad, Eigen::MatrixXd *hess) const
	{
		if (params_.bound == Bound::Smooth)
		{
			double E = element_energy_smooth(e, U, grad, hess);
			if (!std::isfinite(E))
				return E;
			const ElementData &ed = elements_[e];
			const double s = ed.material_weight / ed.normalization * (params_.mean_element_weight ? mean_volume_ / ed.volume : 1.);
			E *= s;
			if (grad)
				*grad *= s;
			if (hess)
				*hess *= s;
			if (hess && params_.project_hessian && params_.smooth_hessian == SmoothHessian::Projected && hess->size() > 0 && !hess->isZero(0))
				project_psd(*hess);
			return E;
		}

		const ElementData &ed = elements_[e];
		const int n = U.rows();
		const int N = n * dim_;
		const bool derivs = grad || hess;
		if (grad)
			grad->setZero(N);
		if (hess)
			hess->setZero(N, N);

		double E = 0;
		const auto &vinv = det_basis_.vinv();
		const int nb = det_basis_.size();
		const Eigen::MatrixXd Jc = jacobian_coefficients(ed, U);
		const double a = 2. / dim_;
		// x^(1 + a) and x^-a, a = 2 / dim
		const auto pow_1a = [&](const double x) { return dim_ == 3 ? x * std::cbrt(x * x) : x * x; };
		const auto pow_ma = [&](const double x) { if (dim_ == 3) { const double c = std::cbrt(x); return 1. / (c * c); } return 1. / x; };
		RowMat VJlat, GQbuf, GLbuf, DD, Gp(n, dim_), dTm(n, dim_), dTw;
		Eigen::MatrixXd Jlbuf, A;

		for (const Leaf &leaf : ed.leaves)
		{
			const bool root = leaf.path.empty(); // S = identity
			const bool lattice_grad = grad && !hess;
			const Eigen::VectorXd b = leaf_coefficients(leaf, Jc, lattice_grad ? &VJlat : nullptr);
			if (!(leaf_min(leaf, b) > 0))
				return inf;
			const auto &Z = zero_set(leaf);
			const Eigen::VectorXd *zq = Z.empty() ? nullptr : &zero_quad_factor_[leaf.zero_kind - 1][leaf.zero_vertex];

			Eigen::VectorXd h(nb);
			for (int m = 0; m < nb; ++m)
				h(m) = pow_ma(b(m));
			for (const int m : Z)
				h(m) = 0;
			if (!root)
				Jlbuf = leaf.S * Jc;
			const Eigen::MatrixXd &Jl = root ? Jc : Jlbuf; // J coefficients on the leaf
			// rest and current Jacobians and (with derivatives) the reference gradients of
			// the bases at the quadrature points, one point per row
			const RowMat VW = Bq_quad_ * (root ? ed.Wc : Eigen::MatrixXd(leaf.S * ed.Wc));
			const RowMat VJ = Bq_quad_ * Jl;
			const RowMat *GQ = &GQ_root_;
			if (derivs && !root)
			{
				GQbuf = Bq_quad_ * (leaf.S * Gc_);
				GQ = &GQbuf;
			}
			const int nq = VW.rows();
			const Eigen::VectorXd hq = quad_B_ * h; // sum_a B_a h_a at the quadrature points
			Eigen::VectorXd wT(nq);                 // wk T_k

			// Hessian pieces stacked over the quadrature points, multiplied out after the loop:
			// dTw.row(k) = wk dT_k, A.cols(k) = sqrt(2 wk hk) Gp_k
			if (hess)
			{
				dTw.resize(nq, N);
				A.resize(n, nq * dim_);
			}
			for (int k = 0; k < nq; ++k)
			{
				const Small Wk = small_at(VW.row(k).data(), dim_);
				const double dW = det_small(Wk);
				const Small Winv = cofactor_small(Wk).transpose() / dW;
				const Small F = small_at(VJ.row(k).data(), dim_).lazyProduct(Winv);
				const double T = F.squaredNorm();
				const double hk = hq(k);
				const double wk = quad_w_(k) * leaf.volume_fraction * pow_1a(dW) * (zq ? (*zq)(k) : 1.);
				E += wk * T * hk;
				wT(k) = wk * T;
				if (!derivs)
					continue;
				const Eigen::Map<const RowMat> Gk(GQ->row(k).data(), n, dim_);
				Gp.noalias() = Gk.lazyProduct(Winv); // physical gradients
				dTm.noalias() = Gp.lazyProduct(F.transpose());
				dTm *= 2; // dT = d|F|^2 / dU, node-major
				const Eigen::Map<const Eigen::VectorXd> dT(dTm.data(), N);
				if (grad)
					grad->noalias() += (wk * hk) * dT;
				if (hess)
				{
					dTw.row(k) = wk * dT.transpose();
					A.middleCols(k * dim_, dim_) = std::sqrt(2 * wk * hk) * Gp;
				}
			}
			if (!derivs)
				continue;

			const Eigen::VectorXd Q = quad_B_.transpose() * wT; // sum_k wk T_k B_a(x_k)
			Eigen::VectorXd hp(nb), hpp(nb);
			for (int m = 0; m < nb; ++m)
			{
				hp(m) = -a * h(m) / b(m);
				hpp(m) = a * (a + 1) * h(m) / (b(m) * b(m));
			}
			for (const int m : Z)
				hp(m) = hpp(m) = 0;
			const Eigen::VectorXd v = Q.cwiseProduct(hp); // dE / db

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
			const Eigen::MatrixXd DB = coefficient_gradients(Jl, root ? Gc_ : Eigen::MatrixXd(leaf.S * Gc_));
			if (grad)
				grad->noalias() += DB.transpose() * v;
			{
				const Eigen::MatrixXd DQ = quad_B_.transpose() * dTw; // sum_k wk B(k) dT_k^T
				const Eigen::MatrixXd GG = A * A.transpose();         // sum_k 2 wk hk Gp_k Gp_k^T
				for (int j = 0; j < n; ++j)
					for (int l = 0; l < n; ++l)
						for (int c = 0; c < dim_; ++c)
							(*hess)(j * dim_ + c, l * dim_ + c) += GG(j, l);
				// DB^T diag(Q hpp) DB + DQ^T diag(hp) DB + DB^T diag(hp) DQ = DB^T X + X^T DB,
				// X = diag(Q hpp / 2) DB + diag(hp) DQ
				const Eigen::MatrixXd X = (0.5 * Q.cwiseProduct(hpp)).asDiagonal() * DB + hp.asDiagonal() * DQ;
				const Eigen::MatrixXd DBX = DB.transpose() * X;
				hess->noalias() += DBX + DBX.transpose();
			}
			add_coefficient_hessian(Jl, root ? Gbig_root_ : gradients_by_component(leaf.S * Gc_, dim_), v, *hess);
		}

		{
			// mean_element_weight: every element counts as much as an element of mean volume
			const double s = ed.material_weight / ed.normalization * (params_.mean_element_weight ? mean_volume_ / ed.volume : 1.);
			E *= s;
			if (grad)
				*grad *= s;
			if (hess)
				*hess *= s;
		}
		if (hess && params_.project_hessian && hess->size() > 0 && !hess->isZero(0))
			project_psd(*hess);
		return E;
	}

	double BernsteinValidityForm::element_energy_smooth(const int e, const Eigen::MatrixXd &U, Eigen::VectorXd *grad, Eigen::MatrixXd *hess) const
	{
		// Per leaf: E = sqrt(A S), A = sum_k wk T_k^2 (T = |F|^2, wk = quadrature weight times det W),
		// S = sum_a c_a b_a^-r (r = 4 / dim). With p = grad A / A and q = grad S / S:
		//   grad E = E / 2 (p + q),
		//   hess E = E / 2 (hess A / A + hess S / S) - E / 4 (p - q) (p - q)^T,
		//   hess S = DB^T diag(d2S / db2) DB + sum_a dS / db_a hess b_a.
		// The semidefinite Hessian leaves out the last sum: what remains is the Hessian of the
		// jointly convex function sqrt(A(x) S(b)) pulled back through x -> (x, b(x)).
		const ElementData &ed = elements_[e];
		const int n = U.rows();
		const int N = n * dim_;
		const bool derivs = grad || hess;
		const bool coefficient_hessian = hess && !(params_.project_hessian && params_.smooth_hessian == SmoothHessian::Semidefinite);
		if (grad)
			grad->setZero(N);
		if (hess)
			hess->setZero(N, N);

		double E = 0;
		const auto &vinv = det_basis_.vinv();
		const int nb = det_basis_.size();
		const Eigen::MatrixXd Jc = jacobian_coefficients(ed, U);
		const double r = 4. / dim_;
		// x^-r and x^(1 + r), r = 4 / dim
		const auto pow_mr = [&](const double x) { return dim_ == 3 ? 1. / (x * std::cbrt(x)) : 1. / (x * x); };
		const auto pow_1r = [&](const double x) { return dim_ == 3 ? x * x * std::cbrt(x) : x * x * x; };
		RowMat VJlat, GQbuf, GLbuf, DD, Gp(n, dim_), dTm(n, dim_), dTs;
		Eigen::MatrixXd Jlbuf, Gs;
		Eigen::VectorXd gA, gS;

		for (const Leaf &leaf : ed.leaves)
		{
			const bool root = leaf.path.empty(); // S = identity
			const bool lattice_grad = grad && !hess;
			const Eigen::VectorXd b = leaf_coefficients(leaf, Jc, lattice_grad ? &VJlat : nullptr);
			if (!(leaf_min(leaf, b) > 0))
				return inf;
			const auto &Z = zero_set(leaf);
			const Eigen::VectorXd *zq = Z.empty() ? nullptr : &zero_quad_factor_smooth_[leaf.zero_kind - 1][leaf.zero_vertex];

			if (!root)
				Jlbuf = leaf.S * Jc;
			const Eigen::MatrixXd &Jl = root ? Jc : Jlbuf; // J coefficients on the leaf
			const RowMat VW = Bq_quad_ * (root ? ed.Wc : Eigen::MatrixXd(leaf.S * ed.Wc));
			const RowMat VJ = Bq_quad_ * Jl;
			const RowMat *GQ = &GQ_root_;
			if (derivs && !root)
			{
				GQbuf = Bq_quad_ * (leaf.S * Gc_);
				GQ = &GQbuf;
			}
			const int nq = VW.rows();

			double A = 0;
			Eigen::VectorXd cw(nq); // quadrature weights of the c_a: weight det(W)^(1 + r) s^(-1 - r)
			if (derivs)
				gA.setZero(N);
			if (hess)
			{
				dTs.resize(nq, N);
				Gs.resize(n, nq * dim_);
			}
			for (int k = 0; k < nq; ++k)
			{
				const Small Wk = small_at(VW.row(k).data(), dim_);
				const double dW = det_small(Wk);
				const Small Winv = cofactor_small(Wk).transpose() / dW;
				const Small F = small_at(VJ.row(k).data(), dim_).lazyProduct(Winv);
				const double T = F.squaredNorm();
				const double wq = quad_w_(k) * leaf.volume_fraction;
				const double wk = wq * dW;
				A += wk * T * T;
				cw(k) = wq * pow_1r(dW) * (zq ? (*zq)(k) : 1.);
				if (!derivs)
					continue;
				const Eigen::Map<const RowMat> Gk(GQ->row(k).data(), n, dim_);
				Gp.noalias() = Gk.lazyProduct(Winv); // physical gradients
				dTm.noalias() = Gp.lazyProduct(F.transpose());
				dTm *= 2; // dT = d|F|^2 / dU, node-major
				const Eigen::Map<const Eigen::VectorXd> dT(dTm.data(), N);
				gA.noalias() += (2 * wk * T) * dT;
				if (hess)
				{
					// hess A = sum_k 2 wk (dT dT^T + T hess T), hess T = 2 Gp Gp^T in each component
					dTs.row(k) = std::sqrt(2 * wk) * dT.transpose();
					Gs.middleCols(k * dim_, dim_) = std::sqrt(4 * wk * T) * Gp;
				}
			}

			const Eigen::VectorXd c = quad_B_.transpose() * cw;
			double S = 0;
			Eigen::VectorXd vS(nb), wS(nb); // dS / db, d2S / db2
			for (int m = 0; m < nb; ++m)
			{
				if (!(b(m) > 0)) // a structural zero (every other coefficient is positive here)
				{
					vS(m) = wS(m) = 0;
					continue;
				}
				const double h = pow_mr(b(m));
				S += c(m) * h;
				vS(m) = -r * c(m) * h / b(m);
				wS(m) = r * (r + 1) * c(m) * h / (b(m) * b(m));
			}
			const double El = std::sqrt(A * S);
			E += El;
			if (!derivs)
				continue;

			if (lattice_grad)
			{
				// gradient only: grad S through the lattice values, d = det J at the lattice points, b = vinv d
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
				gS.noalias() = DD.transpose() * (vinv.transpose() * vS);
				grad->noalias() += (0.5 * El) * (gA / A + gS / S);
				continue;
			}

			// Hessian: gradients and second derivatives of b as products of Bernstein polynomials
			const Eigen::MatrixXd DB = coefficient_gradients(Jl, root ? Gc_ : Eigen::MatrixXd(leaf.S * Gc_));
			gS.noalias() = DB.transpose() * vS;
			const Eigen::VectorXd p = gA / A, q = gS / S;
			if (grad)
				grad->noalias() += (0.5 * El) * (p + q);
			if (hess)
			{
				Eigen::MatrixXd HA = dTs.transpose() * dTs; // sum_k 2 wk dT dT^T
				const Eigen::MatrixXd GG = Gs * Gs.transpose(); // sum_k 4 wk T Gp Gp^T
				for (int j = 0; j < n; ++j)
					for (int l = 0; l < n; ++l)
						for (int cc = 0; cc < dim_; ++cc)
							HA(j * dim_ + cc, l * dim_ + cc) += GG(j, l);
				const Eigen::MatrixXd HS = DB.transpose() * (wS.asDiagonal() * DB);
				const Eigen::VectorXd w = p - q;
				hess->noalias() += (0.5 * El / A) * HA;
				hess->noalias() += (0.5 * El / S) * HS;
				hess->noalias() -= (0.25 * El) * w * w.transpose();
				if (coefficient_hessian)
					add_coefficient_hessian(Jl, root ? Gbig_root_ : gradients_by_component(leaf.S * Gc_, dim_), ((0.5 * El / S) * vS).eval(), *hess);
			}
		}
		return E;
	}

	double BernsteinValidityForm::leaf_smooth_bound(const ElementData &ed, const Leaf &leaf, const Eigen::MatrixXd &Jc, const Eigen::VectorXd &b) const
	{
		const double r = 4. / dim_;
		const auto &Z = zero_set(leaf);
		const Eigen::VectorXd *zq = Z.empty() ? nullptr : &zero_quad_factor_smooth_[leaf.zero_kind - 1][leaf.zero_vertex];
		const RowMat VW = Bq_quad_ * (leaf.S * ed.Wc);
		const RowMat VJ = Bq_quad_ * (leaf.S * Jc);
		double A = 0;
		Eigen::VectorXd cw(VW.rows());
		for (int k = 0; k < VW.rows(); ++k)
		{
			const Small Wk = small_at(VW.row(k).data(), dim_);
			const double dW = det_small(Wk);
			const double T = small_at(VJ.row(k).data(), dim_).lazyProduct(cofactor_small(Wk).transpose() / dW).squaredNorm();
			const double wq = quad_w_(k) * leaf.volume_fraction;
			A += wq * dW * T * T;
			cw(k) = wq * std::pow(dW, 1 + r) * (zq ? (*zq)(k) : 1.);
		}
		const Eigen::VectorXd c = quad_B_.transpose() * cw;
		double S = 0;
		for (int m = 0; m < b.size(); ++m)
		{
			if (std::find(Z.begin(), Z.end(), m) != Z.end())
				continue;
			if (!(b(m) > 0))
				return inf;
			S += c(m) * std::pow(b(m), -r);
		}
		return std::sqrt(A * S);
	}

	void BernsteinValidityForm::assert_initialized() const
	{
		if (!initialized_)
			log_and_throw_error("Bernstein validity form used before init()");
	}

	double BernsteinValidityForm::value_unweighted(const Eigen::VectorXd &x) const
	{
		assert_initialized();
		auto storage = utils::create_thread_storage<double>(0.);
		utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int thread_id) {
			double &local = utils::get_local_thread_storage(storage, thread_id);
			for (int e = start; e < end; ++e)
				local += element_energy(e, local_displacement(e, x), nullptr, nullptr);
		});
		double E = 0;
		for (const double v : storage)
			E += v;
		return E;
	}

	Eigen::VectorXd BernsteinValidityForm::value_per_element_unweighted(const Eigen::VectorXd &x) const
	{
		assert_initialized();
		Eigen::VectorXd out(elements_.size());
		utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int) {
			for (int e = start; e < end; ++e)
				out(e) = element_energy(e, local_displacement(e, x), nullptr, nullptr);
		});
		return out;
	}

	void BernsteinValidityForm::first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const
	{
		assert_initialized();
		auto storage = utils::create_thread_storage<Eigen::VectorXd>(Eigen::VectorXd::Zero(x.size()));
		utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int thread_id) {
			Eigen::VectorXd &local = utils::get_local_thread_storage(storage, thread_id);
			Eigen::VectorXd g;
			for (int e = start; e < end; ++e)
			{
				const double E = element_energy(e, local_displacement(e, x), &g, nullptr);
				if (!std::isfinite(E))
				{
					local.setConstant(std::nan(""));
					continue;
				}
				const auto &bs = bases_[e].bases;
				for (size_t j = 0; j < bs.size(); ++j)
					for (const auto &gl : bs[j].global())
						local.segment(gl.index * dim_, dim_) += gl.val * g.segment(j * dim_, dim_);
			}
		});
		gradv.setZero(x.size());
		for (const auto &v : storage)
			gradv += v;
	}

	void BernsteinValidityForm::build_hessian_pattern(const int ndof)
	{
		POLYFEM_SCOPED_TIMER("bernstein validity: hessian pattern");
		const int n_el = elements_.size();
		const int nn = ndof / dim_;
		element_nodes_.assign(n_el, {});
		for (int e = 0; e < n_el; ++e)
			for (int j = 0; j < n_local_; ++j)
				for (const auto &g : bases_[e].bases[j].global())
					element_nodes_[e].push_back({j, int(g.index), g.val});

		// row nodes of each node's columns
		std::vector<std::vector<int>> col_nodes(nn);
		for (int e = 0; e < n_el; ++e)
			for (const auto &q : element_nodes_[e])
				for (const auto &p : element_nodes_[e])
					col_nodes[q.node].push_back(p.node);
		utils::maybe_parallel_for(nn, [&](int start, int end, int) {
			for (int g = start; g < end; ++g)
			{
				auto &v = col_nodes[g];
				std::sort(v.begin(), v.end());
				v.erase(std::unique(v.begin(), v.end()), v.end());
			}
		});

		// CSC pattern: column g * dim + c has rows r * dim + a for every row node r of node g
		long nnz = 0;
		for (int g = 0; g < nn; ++g)
			nnz += long(col_nodes[g].size()) * dim_ * dim_;
		if (nnz > std::numeric_limits<int>::max())
			log_and_throw_error("Bernstein validity form: Hessian with {} nonzeros", nnz);
		hessian_pattern_.resize(ndof, ndof);
		hessian_pattern_.resizeNonZeros(nnz);
		int *outer = hessian_pattern_.outerIndexPtr();
		int *inner = hessian_pattern_.innerIndexPtr();
		long k = 0;
		for (int g = 0; g < nn; ++g)
			for (int c = 0; c < dim_; ++c)
			{
				outer[g * dim_ + c] = k;
				for (const int r : col_nodes[g])
					for (int a = 0; a < dim_; ++a)
						inner[k++] = r * dim_ + a;
			}
		outer[ndof] = k;
		std::fill(hessian_pattern_.valuePtr(), hessian_pattern_.valuePtr() + nnz, 0.);

		block_rank_.assign(n_el, {});
		utils::maybe_parallel_for(n_el, [&](int start, int end, int) {
			for (int e = start; e < end; ++e)
			{
				const auto &en = element_nodes_[e];
				const int P = en.size();
				block_rank_[e].resize(P * P);
				for (int p = 0; p < P; ++p)
					for (int q = 0; q < P; ++q)
					{
						const auto &v = col_nodes[en[q].node];
						block_rank_[e][p * P + q] = std::lower_bound(v.begin(), v.end(), en[p].node) - v.begin();
					}
			}
		});

		// greedy coloring: elements sharing a node get different colors
		std::vector<std::vector<int>> node_elements(nn);
		for (int e = 0; e < n_el; ++e)
			for (const auto &p : element_nodes_[e])
				node_elements[p.node].push_back(e);
		std::vector<int> color(n_el, -1), stamp;
		colors_.clear();
		for (int e = 0; e < n_el; ++e)
		{
			for (const auto &p : element_nodes_[e])
				for (const int f : node_elements[p.node])
					if (color[f] >= 0)
						stamp[color[f]] = e;
			int c = 0;
			while (c < (int)stamp.size() && stamp[c] == e)
				++c;
			if (c == (int)stamp.size())
			{
				stamp.push_back(-1);
				colors_.emplace_back();
			}
			color[e] = c;
			colors_[c].push_back(e);
		}
		logger().debug("Bernstein validity form: Hessian pattern {} x {} with {} nonzeros; {} element colors", ndof, ndof, nnz, colors_.size());
	}

	void BernsteinValidityForm::second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const
	{
		assert_initialized();
		POLYFEM_SCOPED_TIMER("bernstein validity hessian");
		if (hessian_pattern_.rows() != x.size())
			log_and_throw_error("Bernstein validity form: Hessian pattern of size {} for {} dofs", hessian_pattern_.rows(), x.size());
		hessian = hessian_pattern_;
		double *values = hessian.valuePtr();
		const int *outer = hessian.outerIndexPtr();
		for (const auto &elems : colors_)
			utils::maybe_parallel_for(elems.size(), [&](int start, int end, int) {
				Eigen::MatrixXd H;
				for (int i = start; i < end; ++i)
				{
					const int e = elems[i];
					const double E = element_energy(e, local_displacement(e, x), nullptr, &H);
					if (!std::isfinite(E) || H.isZero(0))
						continue;
					const auto &en = element_nodes_[e];
					const int P = en.size();
					const int *rank = block_rank_[e].data();
					for (int q = 0; q < P; ++q)
						for (int c = 0; c < dim_; ++c)
						{
							const int col_start = outer[en[q].node * dim_ + c];
							const int hc = en[q].local * dim_ + c;
							for (int p = 0; p < P; ++p)
							{
								const double w = en[p].val * en[q].val;
								double *dst = values + col_start + rank[p * P + q] * dim_;
								const int hr = en[p].local * dim_;
								for (int a = 0; a < dim_; ++a)
									dst[a] += w * H(hr + a, hc);
							}
						}
				}
			});
	}

	void BernsteinValidityForm::assemble_hessian_triplets(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const
	{
		struct Local
		{
			std::vector<Eigen::Triplet<double>> triplets;
			StiffnessMatrix acc;
		};
		const int ndof = x.size();
		auto storage = utils::create_thread_storage<Local>(Local());
		utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int thread_id) {
			Local &local = utils::get_local_thread_storage(storage, thread_id);
			if (local.acc.rows() != ndof)
				local.acc.resize(ndof, ndof);
			Eigen::MatrixXd H;
			const auto flush = [&]() {
				StiffnessMatrix tmp(ndof, ndof);
				tmp.setFromTriplets(local.triplets.begin(), local.triplets.end());
				local.acc += tmp;
				local.triplets.clear();
			};
			for (int e = start; e < end; ++e)
			{
				const double E = element_energy(e, local_displacement(e, x), nullptr, &H);
				if (!std::isfinite(E) || H.isZero(0))
					continue;
				const auto &bs = bases_[e].bases;
				for (size_t j = 0; j < bs.size(); ++j)
					for (const auto &gj : bs[j].global())
						for (size_t k = 0; k < bs.size(); ++k)
							for (const auto &gk : bs[k].global())
								for (int a = 0; a < dim_; ++a)
									for (int c = 0; c < dim_; ++c)
									{
										const double v = gj.val * gk.val * H(j * dim_ + a, k * dim_ + c);
										if (v != 0)
											local.triplets.emplace_back(gj.index * dim_ + a, gk.index * dim_ + c, v);
									}
				if (local.triplets.size() > (1u << 22))
					flush();
			}
			flush();
		});
		hessian.resize(ndof, ndof);
		hessian.setZero();
		for (auto &l : storage)
			if (l.acc.rows() == ndof)
				hessian += l.acc;
	}

	void BernsteinValidityForm::init(const Eigen::VectorXd &x)
	{
		check_collapse(x);
		if (initialized_)
			return; // keep the trees across solves
		double time = 0;
		std::vector<int> splits(elements_.size(), 0), max_level(elements_.size(), 0);
		std::vector<char> failed_flag(elements_.size(), 0);
		{
			POLYFEM_SCOPED_TIMER("bernstein validity: certify", time);
			utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int) {
				for (int e = start; e < end; ++e)
				{
					ElementData &ed = elements_[e];
					const Eigen::MatrixXd Jc = jacobian_coefficients(ed, local_displacement(e, x));
					std::vector<Leaf> done, todo = std::move(ed.leaves);
					while (!todo.empty())
					{
						Leaf leaf = std::move(todo.back());
						todo.pop_back();
						if (leaf_min(leaf, leaf_coefficients(leaf, Jc)) > 0)
						{
							max_level[e] = std::max<int>(max_level[e], leaf.path.size());
							done.push_back(std::move(leaf));
							continue;
						}
						if ((int)leaf.path.size() >= params_.certify_depth)
						{
							// A single uncertified leaf rejects the element. Keep it for
							// diagnostics and avoid exponential work on inverted elements.
							failed_flag[e] = 1;
							done.push_back(std::move(leaf));
							break;
						}
						++splits[e];
						for (int c = 0; c < (1 << dim_); ++c)
							todo.push_back(child(leaf, c));
					}
					ed.leaves = std::move(done);
				}
			});
		}
		std::vector<int> failed;
		for (size_t e = 0; e < elements_.size(); ++e)
			if (failed_flag[e])
			{
				failed.push_back(e);
				diagnose(e, local_displacement(e, x));
			}
		if (!failed.empty())
		{
			std::vector<int> head(failed.begin(), failed.begin() + std::min<size_t>(failed.size(), 20));
			log_and_throw_error("Bernstein validity form: {} elements are not certified valid to depth {} (first: {})",
								failed.size(), params_.certify_depth, fmt::join(head, ", "));
		}
		build_hessian_pattern(x.size());
		initialized_ = true;
		if (std::getenv("POLYFEM_BERNSTEIN_SELFTEST"))
			self_test(x);

		int total_splits = 0, deepest = 0;
		std::vector<int> deep;
		for (size_t e = 0; e < elements_.size(); ++e)
		{
			total_splits += splits[e];
			deepest = std::max(deepest, max_level[e]);
			if (elements_[e].leaves.size() > 1)
				deep.push_back(e);
		}
		logger().info("Bernstein validity form: certified {} elements with {} leaves ({} splits in {} elements, max depth {}, {:.3f}s); min b/J0 = {:g}",
					  elements_.size(), n_leaves(), total_splits, deep.size(), deepest, time, min_relative_coefficient(x));
		for (const int e : deep)
			logger().debug("  element {}: {} leaves, depth {}, min b/J0 {:g}{}", e, elements_[e].leaves.size(), max_level[e],
						   element_min_coefficient(e, local_displacement(e, x)), constraint_summary(e));
		if (!constraint_names_.empty() && !element_csv_written_)
		{
			write_element_csv(x); // once, at the initial state
			write_element_curves(x, "bernstein_curves_initial.csv");
			element_csv_written_ = true;
		}
	}

	void BernsteinValidityForm::diagnose(const int e, const Eigen::MatrixXd &U) const
	{
		// Corner values (exact det J at the vertices) at rest and now, the
		// smallest coefficient, and the smallest sampled det J.
		const ElementData &ed = elements_[e];
		const Eigen::MatrixXd Z = Eigen::MatrixXd::Zero(U.rows(), U.cols());
		Leaf root;
		root.S = Eigen::MatrixXd::Identity(jac_basis_.size(), jac_basis_.size());
		root.vertices = reference_vertices(dim_);
		const Eigen::VectorXd b_rest = leaf_coefficients(root, jacobian_coefficients(ed, Z));
		const Eigen::MatrixXd Jc = jacobian_coefficients(ed, U);
		const Eigen::VectorXd b_now = leaf_coefficients(root, Jc);
		std::vector<double> c_rest, c_now;
		for (const int c : det_basis_.corners())
		{
			c_rest.push_back(b_rest(c) / ed.J0);
			c_now.push_back(b_now(c) / ed.J0);
		}
		double smin = inf;
		Eigen::RowVectorXd argmin;
		std::mt19937 rng(e);
		std::uniform_real_distribution<double> uni(0., 1.);
		for (int r = 0; r < 20000; ++r)
		{
			Eigen::VectorXd lam(dim_ + 1);
			for (int k = 0; k <= dim_; ++k)
				lam(k) = std::pow(uni(rng), 4); // bias towards the boundary and corners
			lam /= lam.sum();
			const Eigen::MatrixXd Jp = matrices_at(jac_basis_.eval(lam).transpose(), Jc)[0];
			const double d = Jp.determinant() / ed.J0;
			if (d < smin)
			{
				smin = d;
				argmin = lam.transpose();
			}
		}
		int deepest_bad = 0;
		double worst_leaf = inf;
		for (const auto &l : ed.leaves)
		{
			const double m = leaf_coefficients(l, Jc).minCoeff() / ed.J0;
			if (m <= 0)
				deepest_bad = std::max<int>(deepest_bad, l.path.size());
			worst_leaf = std::min(worst_leaf, m);
		}
		logger().warn("uncertified element {}: J0 {:g}; corner det J/J0 rest [{}] now [{}]; min b/J0 rest {:g} now {:g}; worst leaf {:g} (depth {}, {} leaves); sampled min det J/J0 {:g} at bary [{}]",
					  e, ed.J0, fmt::join(c_rest, ", "), fmt::join(c_now, ", "), b_rest.minCoeff() / ed.J0, b_now.minCoeff() / ed.J0,
					  worst_leaf, deepest_bad, ed.leaves.size(), smin, argmin);
	}

	BernsteinValidityForm::SelfTestResult BernsteinValidityForm::self_test(const Eigen::VectorXd &x)
	{
		SelfTestResult result;
		// min and max that keep a NaN, so that it fails the result instead of vanishing
		const auto nan_min = [](const double a, const double b) { return std::isnan(a) || std::isnan(b) ? NAN : std::min(a, b); };
		const auto nan_max = [](const double a, const double b) { return std::isnan(a) || std::isnan(b) ? NAN : std::max(a, b); };
		std::mt19937 rng(1234);
		std::uniform_real_distribution<double> uni(0., 1.);
		std::normal_distribution<double> normal(0., 1.);

		// test elements: the worst certified ones plus a few random ones
		std::vector<std::pair<double, int>> worst;
		for (size_t e = 0; e < elements_.size(); ++e)
			worst.emplace_back(element_min_coefficient(e, local_displacement(e, x)), e);
		std::sort(worst.begin(), worst.end());
		std::vector<int> test;
		for (size_t i = 0; i < std::min<size_t>(3, worst.size()); ++i)
			test.push_back(worst[i].second);
		// moderately distorted elements (min b/J0 in [1e-3, 0.1])
		for (size_t i = 0, k = 0; i < worst.size() && k < 3; ++i)
			if (worst[i].first >= 1e-3 && worst[i].first < 0.1)
			{
				test.push_back(worst[i].second);
				++k;
			}
		for (int i = 0; i < 2; ++i)
			test.push_back(std::uniform_int_distribution<int>(0, elements_.size() - 1)(rng));
		// one element per kind of degenerate corner
		for (size_t kind = 1; kind <= 2; ++kind)
			for (size_t e = 0; e < elements_.size(); ++e)
				if (elements_[e].near_nodes.size() == kind)
				{
					test.push_back(e);
					break;
				}
		for (const int e : test)
			logger().info("self-test: element {} min b/J0 {:g}, {} leaves", e, element_min_coefficient(e, local_displacement(e, x)), elements_[e].leaves.size());
		result.n_elements = test.size();

		const bool proj = params_.project_hessian;
		params_.project_hessian = false;
		const double a = 2. / dim_;

		for (const int e : test)
		{
			const ElementData &ed = elements_[e];
			const double len = std::pow(ed.J0, 1. / dim_); // reference-to-rest length scale
			Eigen::MatrixXd U = local_displacement(e, x);
			const int n = U.rows();
			{
				// Test away from x (at rest the gradient vanishes): move along a random
				// direction, half way to its certified step, so every leaf stays valid.
				Eigen::MatrixXd P(n, dim_);
				for (int i = 0; i < n; ++i)
					for (int d = 0; d < dim_; ++d)
						P(i, d) = normal(rng);
				keep_collapsed(e, P);
				P *= 0.3 * len / P.norm() * std::sqrt(double(n));
				const double tp = element_max_step(e, U, P);
				U += std::min(1., 0.5 * tp) * P;
			}
			const Eigen::MatrixXd Jc = jacobian_coefficients(ed, U);

			// 1. Bernstein form reproduces det J (evaluated with polyfem's bases) at random points of each leaf
			double err_exact = 0, scale = 0;
			bool lower_ok = true;
			for (const auto &leaf : ed.leaves)
			{
				const Eigen::VectorXd b = leaf_coefficients(leaf, Jc);
				for (int r = 0; r < 10; ++r)
				{
					Eigen::VectorXd lam(dim_ + 1);
					for (int k = 0; k <= dim_; ++k)
						lam(k) = -std::log(uni(rng) + 1e-300);
					lam /= lam.sum();
					const Eigen::MatrixXd P = lam.transpose() * leaf.vertices;
					const auto W = rest_jacobians(geom_bases_[e], P, dim_);
					Eigen::MatrixXd Jp = W[0];
					Eigen::MatrixXd g;
					for (int j = 0; j < n; ++j)
					{
						bases_[e].bases[j].eval_grad(P, g);
						Jp.noalias() += U.row(j).transpose() * g.row(0);
					}
					const double dJ = Jp.determinant();
					const double bern = det_basis_.eval(lam).dot(b);
					err_exact = std::max(err_exact, std::abs(dJ - bern));
					scale = std::max(scale, std::abs(dJ));
					if (dJ < leaf_min(leaf, b) - 1e-12 * scale && leaf.zero_vertex < 0)
						lower_ok = false;
				}
			}

			// 2. finite differences of the element energy
			Eigen::MatrixXd dU(n, dim_);
			for (int i = 0; i < n; ++i)
				for (int d = 0; d < dim_; ++d)
					dU(i, d) = normal(rng);
			keep_collapsed(e, dU);
			dU *= 1e-2 * len / dU.norm() * std::sqrt(double(n));
			{
				// keep every perturbation inside the certified region (b >= tau b0)
				const double tc = element_max_step(e, U, dU);
				if (tc < 1)
					dU *= 0.5 * tc;
			}
			Eigen::VectorXd g0, gp, gm;
			Eigen::MatrixXd H0;
			const double E0 = element_energy(e, U, &g0, &H0);
			const Eigen::VectorXd dv = node_major(dU);
			double best_g = inf, best_h = inf; // best over the step sizes (truncation vs roundoff)
			for (double hstep : {1e-2, 1e-3, 1e-4})
			{
				const double Ep = element_energy(e, U + hstep * dU, &gp, nullptr);
				const double Em = element_energy(e, U - hstep * dU, &gm, nullptr);
				const double fd_g = (Ep - Em) / (2 * hstep);
				const double an_g = g0.dot(dv);
				const Eigen::VectorXd fdh = (gp - gm) / (2 * hstep);
				const Eigen::VectorXd anh = H0 * dv;
				const double rel_g = std::abs(fd_g - an_g) / (std::abs(an_g) + 1e-300);
				const double rel_h = (fdh - anh).norm() / (anh.norm() + 1e-300);
				best_g = nan_min(best_g, rel_g);
				best_h = nan_min(best_h, rel_h);
				logger().info("self-test: element {} h {:g}: E {:.10g}, dE fd {:.10g} an {:.10g} (rel {:.2e}); |Hd fd - Hd| / |Hd| = {:.2e} (|Hd| {:.3e})",
							  e, hstep, E0, fd_g, an_g, rel_g, rel_h, anh.norm());
			}
			result.gradient_rel = nan_max(result.gradient_rel, best_g);
			result.hessian_rel = nan_max(result.hessian_rel, best_h);

			// 3. certified step along a random direction scaled to invert
			Eigen::MatrixXd D(n, dim_);
			for (int i = 0; i < n; ++i)
				for (int d = 0; d < dim_; ++d)
					D(i, d) = normal(rng);
			keep_collapsed(e, D);
			D *= len / D.norm() * std::sqrt(double(n));
			const double t = element_max_step(e, U, D);
			double worst_ratio = inf, at_t = inf;
			for (const auto &leaf : ed.leaves)
			{
				const Eigen::VectorXd b0 = leaf_coefficients(leaf, Jc);
				for (int k = 0; k <= 50; ++k)
				{
					const double tk = std::min(t, 1.) * k / 50.;
					const Eigen::VectorXd bt = leaf_coefficients(leaf, jacobian_coefficients(ed, U + tk * D));
					worst_ratio = nan_min(worst_ratio, leaf_min(leaf, bt.cwiseQuotient(params_.tau * b0)));
				}
				if (std::isfinite(t) && t <= 1)
					at_t = std::min(at_t, leaf_min(leaf, leaf_coefficients(leaf, jacobian_coefficients(ed, U + t * D)).cwiseQuotient(params_.tau * b0)));
			}
			logger().info("self-test: element {} ({} leaves) exact err {:.2e} (rel {:.2e}), lower bound {}; certified step {:g}: min b(t)/(tau b0) on [0,t] = {:.6f}, at t = {:.6f}",
						  e, ed.leaves.size(), err_exact, err_exact / (scale + 1e-300), lower_ok ? "ok" : "VIOLATED", t, worst_ratio, at_t);
			result.exact_rel = nan_max(result.exact_rel, err_exact / (scale + 1e-300));
			result.lower_bound_ok = result.lower_bound_ok && lower_ok;
			result.step_margin = nan_min(result.step_margin, worst_ratio);

			// 4. Jensen bound >= AMIPS by fine quadrature (each leaf split twice, order 10);
			// other bounds (subclasses) are checked by the unit tests
			if (assembler_.name() == "JensenAMIPS")
			{
				quadrature::Quadrature fq;
				if (dim_ == 3)
					quadrature::TetQuadrature().get_quadrature(10, fq);
				else
					quadrature::TriQuadrature().get_quadrature(10, fq);
				const Eigen::MatrixXd fbary = to_barycentric(fq.points);
				double fine = 0;
				for (const auto &leaf : ed.leaves)
				{
					std::vector<Leaf> subs{leaf};
					for (int level = 0; level < 2; ++level)
					{
						std::vector<Leaf> next;
						for (const auto &l : subs)
							for (int c = 0; c < (1 << dim_); ++c)
								next.push_back(child(l, c));
						subs = std::move(next);
					}
					for (const auto &l : subs)
					{
						const Eigen::MatrixXd P = fbary * l.vertices;
						const auto W = rest_jacobians(geom_bases_[e], P, dim_);
						for (int k = 0; k < P.rows(); ++k)
						{
							Eigen::MatrixXd Jk = W[k], g;
							for (int j = 0; j < n; ++j)
							{
								bases_[e].bases[j].eval_grad(P.row(k), g);
								Jk.noalias() += U.row(j).transpose() * g.row(0);
							}
							const Eigen::MatrixXd F = Jk * W[k].inverse();
							fine += fq.weights(k) * l.volume_fraction * W[k].determinant() * F.squaredNorm() / std::pow(F.determinant(), a);
						}
					}
				}
				fine *= ed.material_weight / ed.normalization * (params_.mean_element_weight ? mean_volume_ / ed.volume : 1.);
				logger().info("self-test: element {} Jensen bound {:.10g} vs fine-quadrature AMIPS {:.10g} (gap {:.3e}, {})",
							  e, E0, fine, (E0 - fine) / fine, E0 >= fine * (1 - 1e-8) ? "ok" : "VIOLATED");
				result.jensen_ok = result.jensen_ok && E0 >= fine * (1 - 1e-8);
			}
		}
		params_.project_hessian = proj;

		// 5. the Hessian assembly against the previous (triplet) assembly
		{
			StiffnessMatrix H1, H2;
			second_derivative_unweighted(x, H1);
			assemble_hessian_triplets(x, H2);
			const double d = (H1 - H2).norm(), n2 = H2.norm();
			logger().info("self-test: Hessian assembly: |H - H_triplets| / |H_triplets| = {:.2e} ({} vs {} nonzeros, |H| {:.3e}), {}",
						  d / (n2 + 1e-300), H1.nonZeros(), H2.nonZeros(), n2, d <= 1e-12 * n2 ? "ok" : "DIFFERENT");
			result.assembly_rel = d / (n2 + 1e-300);
		}
		return result;
	}

	int BernsteinValidityForm::n_leaves() const
	{
		int n = 0;
		for (const auto &ed : elements_)
			n += ed.leaves.size();
		return n;
	}

	double BernsteinValidityForm::min_relative_coefficient(const Eigen::VectorXd &x) const
	{
		auto storage = utils::create_thread_storage<double>(inf);
		utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int thread_id) {
			double &local = utils::get_local_thread_storage(storage, thread_id);
			for (int e = start; e < end; ++e)
				local = std::min(local, element_min_coefficient(e, local_displacement(e, x)));
		});
		double m = inf;
		for (const double v : storage)
			m = std::min(m, v);
		return m;
	}

	bool BernsteinValidityForm::is_step_valid(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const
	{
		check_collapse(x1);
		const bool valid = min_relative_coefficient(x1) > 0;
		if (!valid && params_.diagnostics && x0.size() > 0 && x0.sum() != last_blocked_x0_sum_)
		{
			// First rejection from this x0 (normally the full step): which elements block it?
			last_blocked_x0_sum_ = x0.sum();
			std::vector<std::pair<double, int>> t(elements_.size(), {inf, -1});
			utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int) {
				for (int e = start; e < end; ++e)
				{
					const Eigen::MatrixXd U0 = local_displacement(e, x0);
					const Eigen::MatrixXd D = local_displacement(e, x1) - U0;
					t[e] = {D.isZero(0) ? inf : element_max_step(e, U0, D), e};
				}
			});
			std::sort(t.begin(), t.end());
			int n[5] = {0, 0, 0, 0, 0};
			for (const auto &[te, e] : t)
				for (int k = 0; k < 5; ++k)
					if (te < std::pow(10., -k))
						++n[k];
			std::vector<std::string> worst;
			for (size_t i = 0; i < std::min<size_t>(6, t.size()) && t[i].first < 1; ++i)
				worst.push_back(fmt::format("{}: t {:.2g}, min b/J0 {:.2g}, {} leaves, volume/mean {:.2g}{}", t[i].second, t[i].first,
											element_min_coefficient(t[i].second, local_displacement(t[i].second, x0)), elements_[t[i].second].leaves.size(),
											elements_[t[i].second].volume / mean_volume_, constraint_summary(t[i].second)));
			logger().debug("Bernstein validity: step blocked; elements with certified step < 1, 0.1, 1e-2, 1e-3, 1e-4: {} {} {} {} {}; worst [{}]",
						   n[0], n[1], n[2], n[3], n[4], fmt::join(worst, "; "));

			// Blocked elements by number of fixed vertices, per constraint (thresholds 1e-2 and 1e-3).
			for (size_t k = 0; k < constraint_names_.size(); ++k)
				for (const double thr : {1e-2, 1e-3})
				{
					std::vector<int> hist(dim_ + 2, 0);
					for (const auto &[te, e] : t)
						if (te < thr)
							++hist[std::min(constraint_counts_[k](e, 0), dim_ + 1)];
					logger().debug("Bernstein validity: step blocked; elements with t < {:g} by '{}' fixed vertices (0..{}): [{}]",
								   thr, constraint_names_[k], dim_ + 1, fmt::join(hist, ", "));
				}

			// Per-element steps of the first blocked line searches, for offline analysis.
			static int n_dumped = 0;
			if (n_dumped < 5)
			{
				std::ofstream out(fmt::format("bernstein_blocked_{}.csv", n_dumped++));
				out << "element,t\n";
				out.precision(10);
				for (const auto &[te, e] : t)
					if (te < 1)
						out << e << "," << te << "\n";
			}
		}
		return valid;
	}

	double BernsteinValidityForm::element_max_step(const int e, const Eigen::MatrixXd &U0, const Eigen::MatrixXd &D) const
	{
		const ElementData &ed = elements_[e];
		const int nb = det_basis_.size();
		const Eigen::MatrixXd Jc = jacobian_coefficients(ed, U0);
		const Eigen::MatrixXd Dc = jacobian_coefficients(ed, D, false);
		double t = inf;
		Eigen::MatrixXd C(nb, dim_ + 1);
		for (const Leaf &leaf : ed.leaves)
		{
			const auto J = matrices_at(Bq_lat_, leaf.S * Jc);
			const auto Dm = matrices_at(Bq_lat_, leaf.S * Dc);
			for (int m = 0; m < nb; ++m)
				C.row(m) = utils::det_polynomial(J[m], Dm[m]).transpose();
			const Eigen::MatrixXd B = det_basis_.vinv() * C; // b_a(t) = sum_k B(a, k) t^k
			const auto &Z = zero_set(leaf);
			for (int a = 0; a < nb; ++a)
			{
				if (!Z.empty() && std::find(Z.begin(), Z.end(), a) != Z.end())
					continue; // stays 0 along directions that keep the collapse
				double c[4] = {0, 0, 0, 0};
				for (int k = 0; k <= dim_; ++k)
					c[k] = B(a, k);
				if (!(c[0] > 0))
					return 0;
				c[0] *= 1 - params_.tau;
				t = std::min(t, utils::smallest_root_in_unit_interval(c, dim_));
			}
		}
		return t;
	}

	double BernsteinValidityForm::max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const
	{
		assert_initialized();
		double time = 0;
		double t = inf;
		int arg = -1;
		{
			POLYFEM_SCOPED_TIMER("bernstein validity: certified step", time);
			auto storage = utils::create_thread_storage<std::pair<double, int>>({inf, -1});
			utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int thread_id) {
				auto &local = utils::get_local_thread_storage(storage, thread_id);
				for (int e = start; e < end; ++e)
				{
					const Eigen::MatrixXd U0 = local_displacement(e, x0);
					const Eigen::MatrixXd D = local_displacement(e, x1) - U0;
					if (D.isZero(0))
						continue;
					const double te = element_max_step(e, U0, D);
					if (te < local.first)
						local = {te, e};
				}
			});
			for (const auto &v : storage)
				if (v.first < t)
				{
					t = v.first;
					arg = v.second;
				}
		}
		max_step_time_ += time;
		++n_max_step_calls_;
		const double step = std::min(1., t);
		logger().debug("Bernstein validity: certified step {:g} (element {}, {:.3f}s)", step, step < 1 ? arg : -1, time);
		return step;
	}

	double BernsteinValidityForm::leaf_gap(const ElementData &ed, const Leaf &leaf, const Eigen::MatrixXd &Jc, double &estimate) const
	{
		// AMIPS: the Jensen or smooth bound minus AMIPS by quadrature
		const double a = 2. / dim_;
		const bool smooth = params_.bound == Bound::Smooth;
		const Eigen::VectorXd bl = leaf_coefficients(leaf, Jc);
		Eigen::VectorXd h = bl.array().pow(-a);
		for (const int m : zero_set(leaf))
			h(m) = 0;
		const Eigen::VectorXd *zq = leaf.zero_vertex < 0 ? nullptr : &zero_quad_factor_[leaf.zero_kind - 1][leaf.zero_vertex];
		const RowMat VW = Bq_quad_ * (leaf.S * ed.Wc);
		const RowMat VJ = Bq_quad_ * (leaf.S * Jc);
		double bound = 0, quad = 0;
		for (int k = 0; k < VW.rows(); ++k)
		{
			const Small Wk = small_at(VW.row(k).data(), dim_), Jk = small_at(VJ.row(k).data(), dim_);
			const double dW = det_small(Wk);
			const double wk = quad_w_(k) * leaf.volume_fraction * std::pow(dW, 1 + a);
			const double T = Jk.lazyProduct(cofactor_small(Wk).transpose() / dW).squaredNorm();
			const double dJ = det_small(Jk);
			if (!smooth)
				bound += wk * (zq ? (*zq)(k) : 1.) * T * quad_B_.row(k).dot(h);
			quad += dJ > 0 ? wk * T * std::pow(dJ, -a) : inf;
		}
		if (smooth)
			bound = leaf_smooth_bound(ed, leaf, Jc, bl);
		estimate = quad;
		return bound - quad;
	}

	int BernsteinValidityForm::refine_element(const int e, const Eigen::MatrixXd &U)
	{
		ElementData &ed = elements_[e];
		const int nc = 1 << dim_;
		const Eigen::MatrixXd Jc = jacobian_coefficients(ed, U);

		// Per-leaf gap between the bound and a quadrature estimate of the energy.
		std::vector<double> gaps(ed.leaves.size(), 0);
		double Ee = 0;
		for (size_t l = 0; l < ed.leaves.size(); ++l)
		{
			double quad = 0;
			gaps[l] = leaf_gap(ed, ed.leaves[l], Jc, quad);
			Ee += quad;
		}

		std::vector<Leaf> out;
		int split = 0;
		for (size_t l = 0; l < ed.leaves.size(); ++l)
		{
			Leaf &leaf = ed.leaves[l];
			bool do_split = false;
			// split where the bound overestimates AMIPS by more than rel_tol of the element's energy
			if ((int)leaf.path.size() < params_.max_depth)
				do_split = !(gaps[l] <= params_.rel_tol * Ee);

			if (do_split)
			{
				std::vector<Leaf> children;
				bool ok = true;
				for (int c = 0; c < nc && ok; ++c)
				{
					children.push_back(child(leaf, c));
					ok = leaf_min(children.back(), leaf_coefficients(children.back(), Jc)) > 0;
				}
				if (ok)
				{
					++split;
					for (auto &c : children)
						out.push_back(std::move(c));
					continue;
				}
				logger().debug("Bernstein validity: split of a leaf of element {} not certified in floating point; kept", e);
			}
			out.push_back(std::move(leaf));
		}
		ed.leaves = std::move(out);
		return split;
	}

	void BernsteinValidityForm::post_step(const polysolve::nonlinear::PostStepData &data)
	{
		check_collapse(data.x);
		last_x_ = data.x;
		if (!params_.refine)
		{
			logger().debug("Bernstein validity: iteration {}: min b/J0 = {:g}", data.iter_num, min_relative_coefficient(data.x));
			return;
		}
		double time = 0;
		std::vector<int> splits(elements_.size(), 0);
		{
			POLYFEM_SCOPED_TIMER("bernstein validity: refine", time);
			utils::maybe_parallel_for(elements_.size(), [&](int start, int end, int) {
				for (int e = start; e < end; ++e)
					splits[e] = refine_element(e, local_displacement(e, data.x));
			});
		}
		int split = 0, touched = 0;
		for (size_t e = 0; e < elements_.size(); ++e)
			if (splits[e] > 0)
			{
				split += splits[e];
				++touched;
			}
		logger().debug("Bernstein validity: iteration {}: split {} leaves in {} elements, {} leaves total, min b/J0 = {:g} ({:.3f}s)",
					   data.iter_num, split, touched, n_leaves(), min_relative_coefficient(data.x), time);
	}

	void BernsteinValidityForm::finish()
	{
		logger().info("Bernstein validity form: {} leaves, certified step {} calls, {:.3f}s total",
					  n_leaves(), n_max_step_calls_, max_step_time_);
		if (params_.final_check && last_x_.size() > 0)
		{
			double time = 0;
			bool valid = false;
			int id = -1;
			{
				POLYFEM_SCOPED_TIMER("final static check", time);
				std::tie(valid, id, std::ignore) = utils::is_valid(dim_, bases_, geom_bases_, last_x_, 0, 1'000'000, nullptr, degenerate_);
			}
			logger().info("Bernstein validity form: final static check (MiSo) {} (element {}, {:.3f}s); min b/J0 = {:g}",
						  valid ? "passed" : "FAILED", id, time, min_relative_coefficient(last_x_));
		}
		if (params_.diagnostics && last_x_.size() > 0)
			write_element_curves(last_x_, "bernstein_curves_final.csv"); // overwritten by each solve: the last one is the result
		n_max_step_calls_ = 0;
		max_step_time_ = 0;
	}
} // namespace polyfem::solver
