#pragma once

#include "Form.hpp"

#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/utils/BernsteinDet.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <limits>
#include <memory>
#include <vector>

namespace polyfem::solver
{
	class ElasticForm;

	/// @brief Validity certificate from the Bernstein coefficients of det J,
	/// used both as a barrier and as the step limit of the line search, so the
	/// energy, its derivatives and the line search share one validity test
	/// (see the report "Consistent inversion barriers for AMIPS on cubic
	/// triangles", here for simplices of any order in 2D and 3D).
	///
	/// Every element carries a tree of sub-simplices (leaves). On a leaf, det J
	/// is a polynomial of degree dim (p - 1) whose Bernstein coefficients b are
	/// exact linear functions of det J at the leaf's lattice points; if all are
	/// positive, det J > 0 on the leaf. Along a search direction each b is a
	/// polynomial of degree dim in the step, so the largest step keeping every
	/// b >= tau b(0) has a closed form (max_step_size()).
	///
	/// Two modes:
	///  - Barrier (option 1): adds kappa A_e sum_s w_s sum_a phi(b_a^s / J0_e),
	///    phi the clamped log barrier of IPC with threshold s_hat, to the
	///    quadrature AMIPS of the elastic form.
	///  - Jensen (option 2): replaces AMIPS by the upper bound
	///    sum_s sum_a Q_a^s h(b_a^s), h(y) = y^(-2/dim), from Jensen's
	///    inequality; Q_a^s = int_s B_a^s |F|^2 det(W)^(1 + 2/dim) by quadrature.
	///    The elastic form must be disabled.
	///
	/// Leaves are refined after each accepted step (post_step()), never during a
	/// line search, and refining never un-certifies a leaf.
	class BernsteinValidityForm : public Form
	{
	public:
		enum class Mode
		{
			Barrier,
			Jensen
		};

		struct Params
		{
			Mode mode = Mode::Barrier;
			/// Barrier stiffness (option 1).
			double kappa = 1;
			/// Barrier activation threshold on b / J0 (option 1).
			double s_hat = 0.1;
			/// Step margin: every coefficient stays >= tau times its value at the start of the step.
			double tau = 0.1;
			/// Deepest leaf the refinement after a step may create.
			int max_depth = 3;
			/// Deepest leaf the initial certification may create.
			int certify_depth = 5;
			/// Option 1 "rough integrand" trigger: split a leaf where the ratio of the
			/// largest to the smallest det F at its lattice points exceeds this (0 = off).
			double rough_ratio = 0;
			/// Option 2: split a leaf whose bound minus quadrature estimate exceeds rel_tol times the element's energy.
			double rel_tol = 0.02;
			/// Refine after accepted steps.
			bool refine = true;
			/// Project each element's Hessian to PSD.
			bool project_hessian = true;
			/// Quadrature order of the Jensen numerators (<= 0: exact for straight elements).
			int quadrature_order = -1;
			/// Option 1: use the leaves as quadrature cells of the elastic form.
			bool sync_elastic_quadrature = true;
			/// Certify the result with the conservative static check (utils::is_valid) when the solve finishes.
			bool final_check = true;
			/// IPC-style adaptive kappa (barrier mode): balance_stiffness() sets it from
			/// the gradients, post_step() doubles it while min b/J0 < kappa_threshold
			/// keeps decreasing. kappa above is the lower bound.
			bool adaptive_kappa = false;
			double kappa_max = 1e16;
			double kappa_threshold = 1e-6;
			/// Barrier mode: weight every leaf's barrier by 1 instead of its volume fraction.
			bool uniform_leaf_weight = false;
			/// Scale every element's barrier (barrier mode) or AMIPS bound (Jensen mode) by the mean element volume instead of its own volume.
			bool mean_element_weight = false;
			/// Constraint statistics, step-blocking analysis and CSV dumps (see set_constraint_info).
			bool diagnostics = false;
		};

		BernsteinValidityForm(const int n_bases,
							  std::vector<basis::ElementBases> &bases,
							  const std::vector<basis::ElementBases> &geom_bases,
							  const assembler::Assembler &assembler,
							  const bool is_volume,
							  const Params &params,
							  ElasticForm *elastic_form);

		std::string name() const override { return params_.mode == Mode::Barrier ? "bernstein_barrier" : "jensen_amips"; }

		void init(const Eigen::VectorXd &x) override;
		void finish() override;

		bool is_step_valid(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;
		void post_step(const polysolve::nonlinear::PostStepData &data) override;

		/// Smallest Bernstein coefficient over all leaves, divided by the element's J0.
		double min_relative_coefficient(const Eigen::VectorXd &x) const;
		int n_leaves() const;

		const Params &params() const { return params_; }

		/// Adaptive kappa: kappa minimizing |g_E + kappa g_B| for g_E the gradient of
		/// the other forms and g_B the barrier's at kappa = 1, both given on the free
		/// dofs (g_B as computed at the current kappa), clamped to [params.kappa, kappa_max].
		void balance_stiffness(const Eigen::VectorXd &grad_energy, const Eigen::VectorXd &grad_barrier);
		double kappa() const { return kappa_; }
		/// Diagnostics: the dofs fixed by Dirichlet conditions and, per soft constraint,
		/// the dofs it involves. Logs how many vertices of each element are fixed and
		/// adds it to the step-blocking diagnostic and to bernstein_elements.csv.
		void set_constraint_info(const std::vector<int> &fixed_dofs,
								 const std::vector<std::pair<std::string, std::vector<int>>> &penalty_dofs);

		/// Run the MiSo cross-check in finish() (e.g. off for intermediate solves).
		void set_final_check(const bool b) { params_.final_check = b; }

		/// Checks on a few elements at configuration x (exactness of the Bernstein
		/// form, finite differences of the derivatives, the certified step, the
		/// Jensen bound); logs the results. Run by init() when the environment
		/// variable POLYFEM_BERNSTEIN_SELFTEST is set.
		void self_test(const Eigen::VectorXd &x);

		// ---- per-element evaluation, exposed for testing
		/// Energy, gradient (local dofs, node-major) and Hessian of element e.
		double element_energy(const int e, const Eigen::MatrixXd &U, Eigen::VectorXd *grad, Eigen::MatrixXd *hess) const;
		/// Local displacement (n_basis x dim) of element e.
		Eigen::MatrixXd local_displacement(const int e, const Eigen::VectorXd &x) const;

	protected:
		double value_unweighted(const Eigen::VectorXd &x) const override;
		Eigen::VectorXd value_per_element_unweighted(const Eigen::VectorXd &x) const override;
		void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const override;

	private:
		using Path = std::vector<int>;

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

		const int n_bases_;
		std::vector<basis::ElementBases> &bases_;
		const std::vector<basis::ElementBases> &geom_bases_;
		const assembler::Assembler &assembler_;
		const bool is_volume_;
		const int dim_;
		Params params_;
		ElasticForm *elastic_form_;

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
		double ref_volume_ = 0;
		double mean_volume_ = 1; ///< mean rest volume of the elements

		std::vector<ElementData> elements_;
		bool initialized_ = false;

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
		double kappa_ = 1;                ///< current barrier stiffness
		double prev_min_coefficient_ = std::numeric_limits<double>::infinity();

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
		/// Bernstein coefficients of det J on one leaf, from the element's J coefficients Jc; optionally the lattice Jacobians.
		Eigen::VectorXd leaf_coefficients(const Leaf &leaf, const Eigen::MatrixXd &Jc, std::vector<Eigen::MatrixXd> *J = nullptr) const;
		double element_min_coefficient(const int e, const Eigen::MatrixXd &U) const;
		double element_max_step(const int e, const Eigen::MatrixXd &U0, const Eigen::MatrixXd &D) const;
		/// Split leaves of element e, according to the mode's criteria. Returns the number of leaves split.
		int refine_element(const int e, const Eigen::MatrixXd &U);
		void diagnose(const int e, const Eigen::MatrixXd &U) const;
		void sync_elastic(const int e) const;
		void assert_initialized() const;
	};
} // namespace polyfem::solver
