#pragma once

#include <functional>
#include <map>

#include "Form.hpp"

#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/assembler/Assembler.hpp>
#include <polyfem/assembler/AssemblyValsCache.hpp>

#include <polyfem/utils/Jacobian.hpp>
#include <polyfem/utils/MatrixCache.hpp>
#include <polyfem/utils/Types.hpp>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace polyfem::solver
{
	/// @brief Strategy used to keep elements from inverting.
	enum class ElementInversionCheck
	{
		/// @brief No geometric check: inversion is only noticed indirectly,
		/// when the energy/gradient sampled at the quadrature points turns
		/// non-finite. Cheap, but blind to inversion between sample points.
		Discrete,
		/// @brief Certify that each step the line search accepts is
		/// inversion-free (utils::is_valid). Substitute for the quadrature
		/// sampling above: it answers the same question, but over the whole
		/// element, and refines the quadrature where it finds a violation.
		ConservativeStatic,
		/// @brief Certify the whole segment between two configurations and
		/// return the largest inversion-free step (utils::max_time_step).
		/// Caps the step before the line search instead of testing a point.
		ConservativeContinuous,
	};
	NLOHMANN_JSON_SERIALIZE_ENUM(
		polyfem::solver::ElementInversionCheck,
		{{ElementInversionCheck::Discrete, "Discrete"},
		 {ElementInversionCheck::ConservativeStatic, "ConservativeStatic"},
		 {ElementInversionCheck::ConservativeContinuous, "ConservativeContinuous"}})

	/// @brief Does this strategy certify validity, rather than relying on
	/// sampled quantities turning non-finite?
	inline bool is_conservative(const ElementInversionCheck check)
	{
		return check != ElementInversionCheck::Discrete;
	}

	/// @brief Form of the elasticity potential and forces
	class ElasticForm : public Form
	{
		friend class ElasticForceDerivative;

	public:
		/// @brief Construct a new Elastic Form object
		/// @param state Reference to the simulation state
		ElasticForm(const int n_bases,
					std::vector<basis::ElementBases> &bases,
					const std::vector<basis::ElementBases> &geom_bases,
					const assembler::Assembler &assembler,
					assembler::AssemblyValsCache &ass_vals_cache,
					const double t, const double dt,
					const bool is_volume,
					const double jacobian_threshold = 0.,
					const ElementInversionCheck check_inversion = ElementInversionCheck::Discrete,
					const unsigned conservative_max_iter = 100000);

		std::string name() const override { return "elastic"; }
		std::string energy_name() const override { return assembler_.name(); }

		/// @brief Allow known zeros of det J at element corners (see
		/// utils::read_degenerate_edges for the file format). Requires a
		/// conservative check and cubic Bernstein elements. Once a file with at
		/// least one edge is loaded, every element is checked with the
		/// degenerate solvers and integrated with an interior quadrature rule
		/// of positive weights (utils::degenerate_quadrature), refined along
		/// the checks' subdivisions. Call before the first solve.
		/// @param input_to_node input mesh point row to polyfem node
		void load_degenerate_edges(const std::string &path, const Eigen::VectorXi &input_to_node);

		/// @brief Data of the degenerate checks, or null when not in use.
		const utils::DegenerateMesh *degenerate() const { return degenerate_.get(); }

	protected:
		/// @brief Compute the elastic potential value
		/// @param x Current solution
		/// @return Value of the elastic potential
		virtual double value_unweighted(const Eigen::VectorXd &x) const override;

		/// @brief Compute the value of the form multiplied with the weigth
		/// @param x Current solution
		/// @return Computed value
		Eigen::VectorXd value_per_element_unweighted(const Eigen::VectorXd &x) const override;

		/// @brief Compute the first derivative of the value wrt x
		/// @param[in] x Current solution
		/// @param[out] gradv Output gradient of the value wrt x
		virtual void first_derivative_unweighted(const Eigen::VectorXd &x, Eigen::VectorXd &gradv) const override;

		/// @brief Compute the second derivative of the value wrt x
		/// @param[in] x Current solution
		/// @param[out] hessian Output Hessian of the value wrt x
		void second_derivative_unweighted(const Eigen::VectorXd &x, StiffnessMatrix &hessian) const override;

	public:
		/// @brief Determine if a step from solution x0 to solution x1 is allowed
		/// @param x0 Current solution
		/// @param x1 Proposed next solution
		/// @return True if the step is allowed
		bool is_step_valid(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;

		/// @brief Checks if the step is inversion free
		/// @return True if the step is inversion free else false
		bool is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;

		/// @brief Static inversion check on a step the line search is about to
		/// accept (ConservativeStatic only). On rejection, refines the quadrature
		/// of the offending element towards the violation, so the energy there
		/// is no longer finite and the line search backs away from it.
		/// @return True if the step is inversion free
		bool is_step_acceptable(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;

		struct QuadratureSnapshot
		{
			quadrature::Quadrature rule;
			Eigen::VectorXd integration_weights;
			std::map<int, Eigen::RowVectorXd> limit_directions;
		};

		struct StaticRejection
		{
			Eigen::VectorXd current;
			Eigen::VectorXd trial;
			int element;
			int witness_depth;
			QuadratureSnapshot before_refinement;
		};

		/// Called with the rejection, the retained rule after refinement, and solve time.
		using StaticRejectionCallback = std::function<void(const StaticRejection &, const QuadratureSnapshot &, double)>;
		void set_static_rejection_callback(StaticRejectionCallback callback)
		{
			static_rejection_callback_ = std::move(callback);
		}
		void line_search_failed_after_rejection() override;
		void line_search_end() override { static_rejection_.reset(); }

		/// @brief Update time-dependent fields
		/// @param t Current time
		/// @param x Current solution at time t
		void update_quantities(const double t, const Eigen::VectorXd &x) override
		{
			t_ = t;
			x_prev_ = x;
		}

		/// @brief Determine the maximum step size allowable between the current and next solution
		/// @param x0 Current solution (step size = 0)
		/// @param x1 Next solution (step size = 1)
		/// @return Maximum allowable step size
		double max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1) const override;

		/// @brief Reset adaptive quadrature refinement after each complete nonlinear solve.
		void finish() override;

		/// @brief Commit the quadrature refinement candidate found by the
		/// most recent max_step_size() call, once the step is accepted.
		void post_step(const polysolve::nonlinear::PostStepData &data) override;
		bool direction_needs_recompute() override;
		bool rejection_kept_problem() override;

		/// @brief Replace element @p e's quadrature refinement tree and rebuild
		/// its quadrature (corner rule of the form's order on every leaf). Used by
		/// BernsteinValidityForm to integrate AMIPS on its certificate leaves.
		void set_quadrature_tree(const int e, const utils::Tree &tree);

		/// Smallest det F over the live quadrature points, from the same robust
		/// evaluation as robust AMIPS (ratio of the reference dets of the
		/// deformed and rest maps). Used by the adaptive elastic stiffness.
		double min_quadrature_det(const Eigen::VectorXd &x) const;

	private:
		const int n_bases_;
		std::vector<basis::ElementBases> &bases_;
		const std::vector<basis::ElementBases> &geom_bases_;

		const assembler::Assembler &assembler_; ///< Reference to the assembler
		assembler::AssemblyValsCache &ass_vals_cache_;
		double t_;
		const double jacobian_threshold_;
		const ElementInversionCheck check_inversion_;
		const unsigned conservative_max_iter_;
		const double dt_;
		const bool is_volume_;

		StiffnessMatrix cached_stiffness_;                      ///< Cached stiffness matrix for linear elasticity
		mutable std::unique_ptr<utils::MatrixCache> mat_cache_; ///< Matrix cache (mutable because it is modified in second_derivative_unweighted)

		/// @brief Compute the stiffness matrix (cached)
		void compute_cached_stiffness();

		/// @brief Merge a subdivision tree into quadrature_hierarchy_ for the
		/// given element and rebuild its live quadrature if it actually refined.
		/// Shared by post_step() (deferred commit, once a step is accepted) and
		/// max_step_size() (immediate commit, only when step == 0 -- such a step
		/// can never reach post_step(), so deferring it would just discard the
		/// refinement candidate and leave the next iteration stuck on the same
		/// too-coarse quadrature).
		/// @param max_depth Most levels to add in one merge. The continuous check
		/// adds two at a time; the static check merges its whole witness path,
		/// since only the deepest level puts a quadrature point on the violation.
		/// @return True if the quadrature of @p id changed.
		bool commit_refinement(const int id, utils::Tree &subdivision_tree, const int max_depth = 2) const;

		/// Energy of element @p e alone at @p x, with its live quadrature.
		double element_energy(const int e, const Eigen::VectorXd &x) const;

		// ---- experiments/deep_leaf_depth
		/// A directional node: quadrature point q evaluates the limit of F at the
		/// degenerate corner along dir; mass_det is |det grad X| for its mass.
		struct DirNode
		{
			int q;
			Eigen::RowVectorXd dir;
			double mass_det;
		};
		/// Per element: leaf path in quadrature_hierarchy_ -> unit direction from the corner.
		mutable std::vector<std::map<std::vector<int>, Eigen::RowVectorXd>> deep_dirs_;
		/// Per element: leaf path in quadrature_hierarchy_ -> point at the minimum of det F (reference coordinates), for deep leaves away from the corner.
		mutable std::vector<std::map<std::vector<int>, Eigen::RowVectorXd>> deep_pts_;
		/// Per element: the directional nodes of its live quadrature.
		mutable std::vector<std::vector<DirNode>> dir_nodes_;
		/// Configuration to locate the minimum at, and to check finiteness at.
		mutable Eigen::VectorXd deep_locate_x_, deep_guard_x_;
		/// Distance from the corner of the samples the limit of F is extrapolated from (reference coordinates).
		static constexpr double limit_r_ = 1e-3;
		bool deep_commit(const int id, const utils::Tree &witness) const;
		/// Rebuild element @p e's live quadrature from its tree (and its directional nodes).
		void rebuild_element_quadrature(const int e) const;
		const utils::DegenerateCorner &corner(const int e) const;
		int corner_basis(const int e) const;
		Eigen::MatrixXd local_disp(const int e, const Eigen::VectorXd &x) const;
		std::vector<Eigen::MatrixXd> limit_grads(const int e, const Eigen::MatrixXd &dirs) const;
		Eigen::VectorXd limit_det(const int e, const Eigen::MatrixXd &dirs, const Eigen::VectorXd &x) const;
		/// det F of element @p e at reference points @p P in configuration @p x (floating point).
		Eigen::VectorXd point_det(const int e, const Eigen::MatrixXd &P, const Eigen::VectorXd &x) const;

		Eigen::VectorXd x_prev_;

		/// @brief Rest positions of the control points (utils::rest_nodes),
		/// computed once so every conservative check sees the same numbers.
		Eigen::MatrixXd rest_nodes_;

		/// @brief Degenerate checks (load_degenerate_edges), or null.
		std::shared_ptr<const utils::DegenerateMesh> degenerate_;

		/// @brief Throw if the rest state is not certified valid. Deferred to the
		/// first check rather than done at construction, since degenerate
		/// corners, loaded after construction, change what valid means.
		void validate_rest() const;
		mutable bool rest_validated_ = false;

		mutable std::vector<utils::Tree> quadrature_hierarchy_;
		int quadrature_order_;

		/// @brief False when displacement and geometry are both linear. The
		/// Jacobian is then constant per element, so the conservative check
		/// still runs but there is nothing between quadrature points to refine
		/// towards: commit_refinement() is a no-op and the quadrature is left as
		/// the bases built it.
		bool refines_quadrature_ = false;

		/// @brief Pending (element id, subdivision tree) candidate from the
		/// last max_step_size() call; replaced (not accumulated) each call,
		/// committed in post_step() once a step is accepted.
		mutable std::optional<std::pair<int, utils::Tree>> pending_refinement_;
		mutable bool recompute_ = false; ///< see direction_needs_recompute()
		mutable bool kept_ = false;      ///< see rejection_kept_problem()
		mutable int retries_ = 0;        ///< recomputes requested since the last accepted step

		/// @brief Cumulative cost of the conservative checks, reported by
		/// finish() at the end of each nonlinear solve.
		///
		/// The two are called at very different rates -- the static check once
		/// per line-search trial point, the continuous one once per line search
		/// -- so the totals only mean something next to their call counts.
		mutable double static_check_time_ = 0;
		mutable double continuous_check_time_ = 0;
		mutable long static_check_calls_ = 0;
		mutable long continuous_check_calls_ = 0;
		mutable long static_check_rejections_ = 0;
		QuadratureSnapshot quadrature_snapshot(int element) const;
		StaticRejectionCallback static_rejection_callback_;
		mutable std::optional<StaticRejection> static_rejection_;
	};
} // namespace polyfem::solver
