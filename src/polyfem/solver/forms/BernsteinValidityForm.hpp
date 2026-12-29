#pragma once

#include "ElasticForm.hpp"

#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/utils/BernsteinDet.hpp>

#include <limits>
#include <memory>
#include <vector>

namespace polyfem::solver
{
	/// @brief Elastic energy of the JensenAMIPS material, for simplices of any
	/// order in 2D and 3D. It is finite only where no element is inverted, and it
	/// also limits the line search's step.
	///
	/// Every element carries a tree of sub-simplices (leaves), refined after
	/// accepted steps (post_step()) and never during a line search.
	///
	/// Subclasses replace the energy through element_energy() and leaf_gap() (the
	/// refinement measure). BernsteinIsometricForm is one.
	class BernsteinValidityForm : public ElasticForm
	{
	public:
		/// Variant of the energy.
		enum class Bound
		{
			Jensen,
			Smooth
		};

		/// How a Hessian is made positive semidefinite (with project_hessian).
		enum class HessianMode
		{
			Semidefinite, ///< PSD approximation, without a projection
			Projected     ///< exact Hessian, projected to PSD per element (default)
		};

		/// The settings in solver/advanced/bernstein_validity, with the same defaults.
		struct Params
		{
			/// The bound used as the energy.
			Bound bound = Bound::Jensen;
			/// Hessian of the smooth bound when project_hessian is set.
			HessianMode smooth_hessian = HessianMode::Projected;
			/// Hessian of BernsteinIsometricForm when project_hessian is set.
			HessianMode isometric_hessian = HessianMode::Projected;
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
			/// smooth bound, isometric_hessian for BernsteinIsometricForm. If false, the Hessian is exact.
			bool project_hessian = true;
			/// Quadrature order (<= 0: exact for straight elements). The
			/// weights must be positive: where polyfem's rule of that order has non-positive
			/// weights (tetrahedra, order 15) or above order 15, a conical product rule is used.
			int quadrature_order = -1;
			/// Scale every element's energy by the mean element volume instead of its own volume
			/// (every element counts as much as an element of mean size: stiffens small elements).
			bool mean_element_weight = true;
		};

		BernsteinValidityForm(const int n_bases,
							  std::vector<basis::ElementBases> &bases,
							  const std::vector<basis::ElementBases> &geom_bases,
							  const assembler::Assembler &assembler,
							  assembler::AssemblyValsCache &ass_vals_cache,
							  const double t, const double dt,
							  const bool is_volume,
							  const Params &params);

		std::string name() const override { return "jensen_amips"; }

		void init(const Eigen::VectorXd &x) override;
		void finish() override;

		bool is_step_valid(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		void post_step(const polysolve::nonlinear::PostStepData &data) override;

		/// Smallest Bernstein coefficient over all leaves, divided by the element's J0.
		double min_relative_coefficient(const Eigen::VectorXd &x) const;
		int n_leaves() const;

		const Params &params() const { return params_; }

		/// Worst results of self_test() over the elements it checks.
		struct SelfTestResult
		{
			int n_elements = 0;                                           ///< elements checked
			double exact_rel = 0;                                         ///< |det J - Bernstein form| / max |det J|
			bool lower_bound_ok = true;                                   ///< det J >= the smallest coefficient on every leaf
			double gradient_rel = 0;                                      ///< finite differences vs gradient (best step size)
			double hessian_rel = 0;                                       ///< finite differences of the gradient vs Hessian (best step size)
			double step_margin = std::numeric_limits<double>::infinity(); ///< min over [0, min(certified step, 1)] of b(t) / (tau b(0)): >= 1
			bool jensen_ok = true;                                        ///< Jensen bound >= AMIPS by fine quadrature
			double assembly_rel = 0;                                      ///< Hessian assembly vs the triplet assembly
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
							  assembler::AssemblyValsCache &ass_vals_cache,
							  const double t, const double dt,
							  const bool is_volume,
							  const Params &params,
							  const std::string &material);

		double value_unweighted(const Eigen::VectorXd &x) const override;
		Eigen::VectorXd value_per_element_unweighted(const Eigen::VectorXd &x) const override;
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const override;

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
		};

		const int dim_;
		Params params_;

		int order_ = 0;
		int n_local_ = 0;                      ///< bases per element
		utils::SimplexBernstein det_basis_;    ///< degree dim (order - 1)
		utils::SimplexBernstein jac_basis_;    ///< degree order - 1
		Eigen::MatrixXd Gc_;                   ///< degree-q coefficients of the reference basis gradients: n_q x (n_local * dim), column j * dim + d
		std::vector<Eigen::MatrixXd> S_child_; ///< subdivision matrices of the degree-q basis, one per child
		Eigen::MatrixXd Bq_lat_;               ///< degree-q basis at the det lattice points (n_det x n_q)
		Eigen::MatrixXd Bq_quad_;              ///< degree-q basis at the quadrature points (nq x n_q)
		Eigen::MatrixXd quad_B_;               ///< det-degree basis at the quadrature points (nq x n_det)
		Eigen::VectorXd quad_w_;               ///< quadrature weights (sum = reference volume)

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

		Leaf child(const Leaf &parent, const int c) const;
		void setup_element(const int e);
		/// Degree-q coefficients of J = W + U^T grad(phi) on the element (rows as Wc), or of U^T grad(phi) if with_rest is false.
		Eigen::MatrixXd jacobian_coefficients(const ElementData &ed, const Eigen::MatrixXd &U, const bool with_rest = true) const;
		/// Matrices (dim x dim) at points, from degree-q coefficients C (rows as Wc) and basis values B.
		std::vector<Eigen::MatrixXd> matrices_at(const Eigen::MatrixXd &B, const Eigen::MatrixXd &C) const;
		/// Reference gradients (n_local x dim) at points of a leaf.
		std::vector<Eigen::MatrixXd> gradients_at(const Eigen::MatrixXd &B, const Leaf &leaf) const;
		/// Bernstein coefficients of det J on one leaf, from the element's J coefficients Jc; optionally the lattice
		/// Jacobians, one per row (entry (i, d) at i * dim + d).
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
