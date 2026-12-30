#pragma once

#include "Form.hpp"

#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/utils/BernsteinDet.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <limits>
#include <memory>
#include <vector>

namespace polyfem::io { struct BernsteinCheckpoint; }

namespace polyfem::solver
{
	/// @brief AMIPS replaced by an upper bound built on the Bernstein
	/// coefficients of det J ("option 2" of the report "Consistent inversion
	/// barriers for AMIPS on cubic triangles"), for simplices of any order in
	/// 2D and 3D. The bound is the energy, its finiteness certifies that no
	/// element is inverted, and the same coefficients give the line search its
	/// step limit, so energy, derivatives and line search share one validity test.
	///
	/// Every element carries a tree of sub-simplices (leaves). On a leaf, det J
	/// is a polynomial of degree dim (p - 1) whose Bernstein coefficients b are
	/// exact linear functions of det J at the leaf's lattice points; if all are
	/// positive, det J > 0 on the leaf. Along a search direction each b is a
	/// polynomial of degree dim in the step, so the largest step keeping every
	/// b >= tau b(0) has a closed form (max_step_size()).
	///
	/// AMIPS = int |F|^2 det(F)^(-2/dim) is bounded, by Jensen's inequality for
	/// h(y) = y^(-2/dim), by sum_s sum_a Q_a^s h(b_a^s) with
	/// Q_a^s = int_s B_a^s |F|^2 det(W)^(1 + 2/dim) by quadrature. The elastic
	/// form (quadrature AMIPS) is disabled while this form is on.
	///
	/// Leaves are refined after each accepted step (post_step()), never during a
	/// line search, and refining never un-certifies a leaf.
	///
	/// Degenerate corners (set_degenerate(), from solver/advanced/degenerate_edges):
	/// a control point collapsed onto a corner of the rest geometry, kept there by
	/// the solver's dof identification, makes det J vanish at that corner in every
	/// configuration. On the leaf touching the corner, the coefficients of det J at
	/// the corner (and, with two collapsed control points, the first ring around it,
	/// where the gradient of det J vanishes too) are then structural zeros: they are
	/// set to 0 and left out of the certificate, the step bound and the energy. All
	/// the others positive still gives det J > 0 on the leaf except at the corner.
	/// The Jensen bound is taken over the other coefficients with weights B_a / s,
	/// s = sum of their B_a, which multiplies the integrand by s^(-1 - 2/dim);
	/// det(W) / s stays bounded, as det W has the same zeros.
	///
	/// Two bounds share the trees, the certificate and the step limit (Params::bound):
	/// - Bound::Jensen (default): Jensen's inequality on the integrand,
	///   sum_s sum_a Q_a^s h(b_a^s) as above.
	/// - Bound::Smooth: Cauchy-Schwarz first, then Jensen on det(F)^(-4/dim).
	///   On a leaf, with the rest volume measure dV = det(W) dxi,
	///   int |F|^2 det(F)^(-2/dim) dV <= sqrt(A S), A = int |F|^4 dV and
	///   S = sum_a c_a b_a^(-4/dim), c_a = int_s B_a det(W)^(1 + 4/dim) dxi (times
	///   s^(-1 - 4/dim) at a degenerate corner). On a straight element this is
	///   |T| sqrt(<|F|^4> (1/n) sum_a (b_a / det W)^(-4/dim)). A depends on the
	///   displacement only through F and S only through b, and sqrt(A S) is jointly
	///   convex in (displacement, b): dropping the second derivatives of b from the
	///   Hessian leaves a positive semidefinite matrix without an eigenvalue projection
	///   (SmoothHessian::Semidefinite). That Hessian is cheaper but leaves out curvature
	///   that matters near the barrier, where Newton can stall with it, so the default is
	///   the exact Hessian projected per element (SmoothHessian::Projected).
	///
	/// Subclasses replace the energy by another bound on the same trees, certificate
	/// and step limit through two virtual functions: element_energy() and leaf_gap()
	/// (the refinement measure). BernsteinIsometricForm is one.
	class BernsteinValidityForm : public Form
	{
	public:
		/// The upper bound of AMIPS that is the energy (see the class comment).
		enum class Bound
		{
			Jensen, ///< sum_a Q_a b_a^(-2/dim) per leaf
			Smooth  ///< sqrt(A S) per leaf (Cauchy-Schwarz, then Jensen)
		};

		/// How the smooth bound makes its Hessian positive semidefinite (with project_hessian).
		enum class SmoothHessian
		{
			Semidefinite, ///< drop the second derivatives of the coefficients: PSD by construction
			Projected     ///< exact Hessian, projected to PSD per element (default)
		};

		struct Params
		{
			/// The bound used as the energy.
			Bound bound = Bound::Jensen;
			/// Hessian of the smooth bound when project_hessian is set.
			SmoothHessian smooth_hessian = SmoothHessian::Projected;
			/// Step margin: every coefficient stays >= tau times its value at the start of the step.
			double tau = 0.1;
			/// Deepest leaf the refinement after a step may create.
			int max_depth = 3;
			/// Deepest leaf the initial certification may create.
			int certify_depth = 16;
			/// Split a leaf whose bound minus quadrature estimate exceeds rel_tol times the element's energy.
			double rel_tol = 0.02;
			/// Refine after accepted steps.
			bool refine = true;
			/// Make each element's Hessian PSD: projection for the Jensen bound, smooth_hessian for the
			/// smooth bound. If false, the Hessian is exact.
			bool project_hessian = true;
			/// Quadrature order of the Jensen numerators (<= 0: exact for straight elements). The
			/// weights must be positive: where polyfem's rule of that order has non-positive
			/// weights (tetrahedra, order 15) or above order 15, a conical product rule is used.
			int quadrature_order = -1;
			/// Certify the result with the conservative static check (utils::is_valid) when the
			/// solve finishes; skipped, with a warning, for elements it does not support.
			bool final_check = true;
			/// Scale every element's AMIPS bound by the mean element volume instead of its own volume
			/// (every element counts as much as an element of mean size: stiffens small elements).
			bool mean_element_weight = true;
			/// Constraint statistics, step-blocking analysis and CSV dumps (see set_constraint_info).
			bool diagnostics = false;
		};

		BernsteinValidityForm(const int n_bases,
							  std::vector<basis::ElementBases> &bases,
							  const std::vector<basis::ElementBases> &geom_bases,
							  const assembler::Assembler &assembler,
							  const bool is_volume,
							  const Params &params);

		std::string name() const override { return "jensen_amips"; }

		void init(const Eigen::VectorXd &x) override;
		void finish() override;

		bool is_step_valid(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		void post_step(const polysolve::nonlinear::PostStepData &data) override;

		/// Degenerate corners (see the class comment); call before init(). The
		/// collapsed control points must be identified with their corner by the
		/// solver (NLProblem's dof identifications), so that they stay collapsed.
		void set_degenerate(const utils::DegenerateMesh *m);
		const utils::DegenerateMesh *degenerate() const { return degenerate_; }

		/// Smallest Bernstein coefficient over all leaves, divided by the element's J0.
		/// Structural zeros of degenerate corners are left out.
		double min_relative_coefficient(const Eigen::VectorXd &x) const;
		int n_leaves() const;

		const Params &params() const { return params_; }

		/// Diagnostics: the dofs fixed by Dirichlet conditions and, per soft constraint,
		/// the dofs it involves. Logs how many vertices of each element are fixed and
		/// adds it to the step-blocking diagnostic and to bernstein_elements.csv.
		void set_constraint_info(const std::vector<int> &fixed_dofs,
								 const std::vector<std::pair<std::string, std::vector<int>>> &penalty_dofs);

		/// Worst results of self_test() over the elements it checks.
		struct SelfTestResult
		{
			int n_elements = 0;          ///< elements checked
			double exact_rel = 0;        ///< |det J - Bernstein form| / max |det J|
			bool lower_bound_ok = true;  ///< det J >= the smallest coefficient on every leaf
			double gradient_rel = 0;     ///< finite differences vs gradient (best step size)
			double hessian_rel = 0;      ///< finite differences of the gradient vs Hessian (best step size)
			double step_margin = std::numeric_limits<double>::infinity(); ///< min over [0, min(certified step, 1)] of b(t) / (tau b(0)): >= 1
			bool jensen_ok = true;       ///< Jensen bound >= AMIPS by fine quadrature
			double assembly_rel = 0;     ///< Hessian assembly vs the triplet assembly
		};

		/// Checks on a few elements at configuration x (exactness of the Bernstein
		/// form, finite differences of the derivatives, the certified step, the
		/// Jensen bound, the Hessian assembly); logs and returns the results. Run
		/// by init() when the environment variable POLYFEM_BERNSTEIN_SELFTEST is set.
		SelfTestResult self_test(const Eigen::VectorXd &x);

		// ---- per-element evaluation, exposed for testing
		/// Energy, gradient (local dofs, node-major) and Hessian of element e; infinite if a leaf
		/// is not certified. Overridden by subclasses with another bound.
		virtual double element_energy(const int e, const Eigen::MatrixXd &U, Eigen::VectorXd *grad, Eigen::MatrixXd *hess) const;
		/// Local displacement (n_basis x dim) of element e.
		Eigen::MatrixXd local_displacement(const int e, const Eigen::VectorXd &x) const;

	protected:
		/// For subclasses: @p material is the only material type accepted (the public constructor's is JensenAMIPS).
		BernsteinValidityForm(const int n_bases,
							  std::vector<basis::ElementBases> &bases,
							  const std::vector<basis::ElementBases> &geom_bases,
							  const assembler::Assembler &assembler,
							  const bool is_volume,
							  const Params &params,
							  const std::string &material);

		double value_unweighted(const Eigen::VectorXd &x) const override;
		Eigen::VectorXd value_per_element_unweighted(const Eigen::VectorXd &x) const override;
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const override;

		friend struct polyfem::io::BernsteinCheckpoint;
		using Path = std::vector<int>;
		using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

		/// A leaf of an element's tree. The polynomials of degree q = order - 1
		/// (rest Jacobian, reference gradients of the bases, hence J) have
		/// Bernstein coefficients S * (root coefficients) on it, S the product of
		/// the de Casteljau subdivision matrices along its path.
		struct Leaf
		{
			Path path;
			Eigen::MatrixXd S;          ///< n_q x n_q
			Eigen::MatrixXd vertices;   ///< (dim + 1) x dim, reference coordinates
			double volume_fraction = 1; ///< |leaf| / |reference simplex|
			/// Local vertex at the element's degenerate corner, or -1.
			int zero_vertex = -1;
			/// Number of control points collapsed onto that corner (1 or 2).
			int zero_kind = 0;
		};

		struct ElementData
		{
			std::vector<Leaf> leaves;
			/// Degree-q Bernstein coefficients of the rest Jacobian on the element,
			/// one row per coefficient, W(i, d) at column i * dim + d.
			Eigen::MatrixXd Wc;
			double volume = 0; ///< rest volume
			double J0 = 1;     ///< mean rest det J
			double material_weight = 1;
			double normalization = 1;
			/// Degenerate corner: local vertex (-1 if none) and the local nodes collapsed onto it.
			int degenerate_vertex = -1;
			std::vector<int> near_nodes;
		};

		const int n_bases_;
		std::vector<basis::ElementBases> &bases_;
		const std::vector<basis::ElementBases> &geom_bases_;
		const assembler::Assembler &assembler_;
		const bool is_volume_;
		const int dim_;
		Params params_;

		int order_ = 0;
		int n_local_ = 0;                    ///< bases per element
		utils::SimplexBernstein det_basis_;  ///< degree dim (order - 1)
		utils::SimplexBernstein jac_basis_;  ///< degree order - 1
		Eigen::MatrixXd Gc_;                 ///< degree-q coefficients of the reference basis gradients: n_q x (n_local * dim), column j * dim + d
		std::vector<Eigen::MatrixXd> S_child_; ///< subdivision matrices of the degree-q basis, one per child
		Eigen::MatrixXd Bq_lat_;             ///< degree-q basis at the det lattice points (n_det x n_q)
		Eigen::MatrixXd Bq_quad_;            ///< degree-q basis at the quadrature points (nq x n_q)
		Eigen::MatrixXd quad_B_;             ///< det-degree basis at the quadrature points (nq x n_det)
		Eigen::VectorXd quad_w_;             ///< quadrature weights (sum = reference volume)

		// Constant tables for the derivatives: reference gradients of root leaves (S = identity)
		// and products of Bernstein bases.
		RowMat GQ_root_;            ///< Bq_quad_ * Gc_: one quadrature point per row (entry j * dim + d)
		RowMat GL_root_;            ///< Bq_lat_ * Gc_: one det lattice point per row
		Eigen::MatrixXd Gbig_root_; ///< Gc_ by component: (j, c * n_q + b) = Gc_(b, j * dim + c)
		struct ProductEntry
		{
			int a, b, c; ///< B_a B_b = w B_c
			double w;
		};
		std::vector<ProductEntry> prod_jj_; ///< degree q x degree q -> degree 2 q
		std::vector<ProductEntry> prod_cg_; ///< degree (dim - 1) q x degree q -> degree dim q (cofactor x gradient)
		int n_cof_ = 0;                     ///< size of the degree (dim - 1) q basis
		static std::vector<ProductEntry> product_table(const utils::SimplexBernstein &A, const utils::SimplexBernstein &B, const utils::SimplexBernstein &C);
		/// Bernstein coefficients (det basis) of d det(J) / dU, n_det x (n_local * dim) (column j * dim + i),
		/// from a leaf's J coefficients Jl (n_q x dim^2) and gradient coefficients Gl (n_q x (n_local * dim)).
		Eigen::MatrixXd coefficient_gradients(const Eigen::MatrixXd &Jl, const Eigen::MatrixXd &Gl) const;
		/// H += sum_a v_a d2 b_a / dU2, b the Bernstein coefficients of det J on a leaf with J coefficients Jl
		/// and gradient coefficients by component Gbig.
		void add_coefficient_hessian(const Eigen::MatrixXd &Jl, const Eigen::MatrixXd &Gbig, const Eigen::VectorXd &v, Eigen::MatrixXd &H) const;
		double ref_volume_ = 0;
		double mean_volume_ = 1; ///< mean rest volume of the elements

		std::vector<ElementData> elements_;
		bool initialized_ = false;

		// degenerate corners (set_degenerate)
		const utils::DegenerateMesh *degenerate_ = nullptr;
		/// Det-lattice indices of the structural zeros, [kind - 1][leaf vertex].
		std::vector<std::vector<int>> zero_sets_[2];
		/// s^(-1 - 2/dim) at the quadrature points, [kind - 1][leaf vertex].
		std::vector<Eigen::VectorXd> zero_quad_factor_[2];
		/// s^(-1 - 4/dim) at the quadrature points (smooth bound), [kind - 1][leaf vertex].
		std::vector<Eigen::VectorXd> zero_quad_factor_smooth_[2];
		/// Structural zeros of a leaf (empty for most leaves).
		const std::vector<int> &zero_set(const Leaf &leaf) const;
		/// Smallest coefficient of a leaf, structural zeros left out.
		double leaf_min(const Leaf &leaf, const Eigen::VectorXd &b) const;
		/// Keep a local displacement direction collapsed at element e's degenerate corner.
		void keep_collapsed(const int e, Eigen::MatrixXd &D) const;
		/// The structural zeros hold only if every collapsed control point has exactly its
		/// corner's displacement in x: throws otherwise.
		void check_collapse(const Eigen::VectorXd &x) const;

		// constraint diagnostics (set_constraint_info)
		std::vector<std::string> constraint_names_;     ///< "dirichlet", then the soft constraints
		std::vector<Eigen::MatrixXi> constraint_counts_; ///< per constraint: per element (fixed vertices, fixed nodes)
		Eigen::MatrixXi corner_nodes_;                   ///< per element: global node of each corner
		Eigen::MatrixXi corner_masks_;                   ///< per element and corner: bit k set if constraint k fixes it
		Eigen::MatrixXi face_masks_;                     ///< per element and face (opposite corner f): bit k set if constraint k fixes all its nodes
		bool element_csv_written_ = false;
		Eigen::MatrixXd corner_rest_;                    ///< per element: rest positions of the corners, (x, y, z) per corner
		std::string constraint_summary(const int e) const;
		void write_element_csv(const Eigen::VectorXd &x) const;
		/// 2D diagnostics: the deformed boundary of every element (samples along its edges) and its min b/J0, as CSV.
		void write_element_curves(const Eigen::VectorXd &x, const std::string &path) const;

		// Hessian assembly, built once by build_hessian_pattern(): the CSC pattern of
		// the node blocks, per element where each of its node blocks lands, and an
		// element coloring (no two elements of a color share a node), so that the
		// elements of a color add their blocks to the values in parallel without races.
		struct NodeEntry
		{
			int local;  ///< local basis
			int node;   ///< global node
			double val; ///< weight of the global node in the local basis
		};
		std::vector<std::vector<NodeEntry>> element_nodes_; ///< per element: the entries of bases[e].bases[j].global()
		std::vector<std::vector<int>> block_rank_;          ///< per element, (p, q) at p * P + q: rank of node p among the row nodes of node q's columns
		std::vector<std::vector<int>> colors_;              ///< elements of each color
		StiffnessMatrix hessian_pattern_;                   ///< all node blocks, values 0
		void build_hessian_pattern(const int ndof);
		/// The previous assembly (triplets), as a reference for the self-test.
		void assemble_hessian_triplets(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const;

		// statistics
		mutable long n_max_step_calls_ = 0;
		mutable double max_step_time_ = 0;
		mutable double last_blocked_x0_sum_ = std::numeric_limits<double>::quiet_NaN();
		Eigen::VectorXd last_x_; ///< last accepted solution, for the final check

		Leaf child(const Leaf &parent, const int c) const;
		void setup_element(const int e);
		/// Degree-q coefficients of J = W + U^T grad(phi) on the element (rows as Wc), or of U^T grad(phi) if with_rest is false.
		Eigen::MatrixXd jacobian_coefficients(const ElementData &ed, const Eigen::MatrixXd &U, const bool with_rest = true) const;
		/// Matrices (dim x dim) at points, from degree-q coefficients C (rows as Wc) and basis values B.
		std::vector<Eigen::MatrixXd> matrices_at(const Eigen::MatrixXd &B, const Eigen::MatrixXd &C) const;
		/// Reference gradients (n_local x dim) at points of a leaf.
		std::vector<Eigen::MatrixXd> gradients_at(const Eigen::MatrixXd &B, const Leaf &leaf) const;
		/// Bernstein coefficients of det J on one leaf, from the element's J coefficients Jc; optionally the lattice
		/// Jacobians, one per row (entry (i, d) at i * dim + d). Structural zeros are set to exactly 0.
		Eigen::VectorXd leaf_coefficients(const Leaf &leaf, const Eigen::MatrixXd &Jc, RowMat *J = nullptr) const;
		double element_min_coefficient(const int e, const Eigen::MatrixXd &U) const;
		/// element_energy for Bound::Smooth (unscaled: no material, normalization or element weight).
		double element_energy_smooth(const int e, const Eigen::MatrixXd &U, Eigen::VectorXd *grad, Eigen::MatrixXd *hess) const;
		/// The smooth bound sqrt(A S) of one leaf, from the element's J coefficients Jc and the leaf's coefficients b.
		double leaf_smooth_bound(const ElementData &ed, const Leaf &leaf, const Eigen::MatrixXd &Jc, const Eigen::VectorXd &b) const;
		double element_max_step(const int e, const Eigen::MatrixXd &U0, const Eigen::MatrixXd &D) const;
		/// Refinement measure of one leaf, from the element's J coefficients Jc: returns the bound on the
		/// leaf minus a quadrature estimate of the energy it bounds, and sets @p estimate to that estimate.
		/// Overridden by subclasses with another bound.
		virtual double leaf_gap(const ElementData &ed, const Leaf &leaf, const Eigen::MatrixXd &Jc, double &estimate) const;
		/// Split the leaves of element e where the bound is loose (rel_tol). Returns the number of leaves split.
		int refine_element(const int e, const Eigen::MatrixXd &U);
		void diagnose(const int e, const Eigen::MatrixXd &U) const;
		void assert_initialized() const;
	};
} // namespace polyfem::solver
