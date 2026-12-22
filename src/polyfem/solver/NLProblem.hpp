#pragma once
#include <limits>
#include <optional>

#include <polyfem/solver/FullNLProblem.hpp>
#include <polyfem/solver/forms/lagrangian/AugmentedLagrangianForm.hpp>

#include <polyfem/utils/Logger.hpp>

namespace polysolve::linear
{
	class Solver;
}

namespace polyfem::solver
{
	class NLProblem : public FullNLProblem
	{
	public:
		using typename FullNLProblem::Scalar;
		using typename FullNLProblem::THessian;
		using typename FullNLProblem::TVector;

	protected:
		NLProblem(
			const int full_size,
			const std::vector<std::shared_ptr<Form>> &forms,
			const std::vector<std::shared_ptr<AugmentedLagrangianForm>> &penalty_forms,
			const std::shared_ptr<polysolve::linear::Solver> &solver,
			const bool is_residual = false);

	public:
		NLProblem(const int full_size,
				  const double t,
				  const std::vector<std::shared_ptr<Form>> &forms,
				  const std::vector<std::shared_ptr<AugmentedLagrangianForm>> &penalty_forms,
				  const std::shared_ptr<polysolve::linear::Solver> &solver,
				  const double char_length,
				  const double char_force,
				  StiffnessMatrix lumped_mass,
				  const int dimension,
				  const bool is_residual = false);
		virtual ~NLProblem() = default;

		// Structural equalities remain eliminated even in the AL phase.
		void set_dof_identifications(const std::vector<std::pair<int, int>> &pairs);
		void init(const TVector &x) override;
		virtual void gradient(const TVector &x, TVector &gradv) override;
		virtual void hessian(const TVector &x, THessian &hessian) override;

		virtual bool is_step_valid(const TVector &x0, const TVector &x1) override;
		virtual bool is_step_acceptable(const TVector &x0, const TVector &x1) override;
		virtual bool is_step_collision_free(const TVector &x0, const TVector &x1) override;
		virtual double max_step_size(const TVector &x0, const TVector &x1) override;
		void line_search_begin(const TVector &x0, const TVector &x1) override;
		virtual void post_step(const polysolve::nonlinear::PostStepData &data) override;
		bool callback(const polysolve::nonlinear::Criteria &state, const TVector &x) override;

		struct AcceptedIterate
		{
			TVector solution;
			double time = 0;
		};
		void track_accepted_iterates() { last_accepted_iterate_.emplace(); }
		const std::optional<AcceptedIterate> &last_accepted_iterate() const { return last_accepted_iterate_; }

		void solution_changed(const TVector &new_x) override;

		void init_lagging(const TVector &x) override;
		void update_lagging(const TVector &x, const int iter_num) override;

		// --------------------------------------------------------------------

		virtual void update_quantities(const double t, const TVector &x);

		int full_size() const { return full_size_; }
		int reduced_size() const { return reduced_size_; }

		void use_full_size() { current_size_ = CurrentSize::FULL_SIZE; }
		void use_reduced_size() { current_size_ = CurrentSize::REDUCED_SIZE; }

		TVector full_to_reduced(const TVector &full) const;
		virtual TVector full_to_reduced_grad(const TVector &full) const;
		virtual TVector full_to_reduced_diag(const TVector &full_diag) const;
		virtual TVector reduced_to_full(const TVector &reduced) const;

		void full_hessian_to_reduced_hessian(StiffnessMatrix &hessian) const;

		double normalize_forms() override;

		virtual double grad_norm_rescaling(const polysolve::nonlinear::NormType norm_type) const override;
		virtual double step_norm_rescaling(const polysolve::nonlinear::NormType norm_type) const override;
		virtual double energy_norm_rescaling(const polysolve::nonlinear::NormType norm_type) const override;
		virtual double grad_norm(const TVector &grad, const polysolve::nonlinear::NormType norm_type) const override;
		virtual double step_norm(const TVector &x, const polysolve::nonlinear::NormType norm_type) const override;

	protected:
		double energy(const TVector &x, EnergyComponents *components) override;

		const int full_size_; ///< Size of the full problem
		int reduced_size_;    ///< Size of the reduced problem

		enum class CurrentSize
		{
			FULL_SIZE,
			REDUCED_SIZE
		};
		CurrentSize current_size_; ///< Current size of the problem (either full or reduced size)
		int current_size() const
		{
			return current_size_ == CurrentSize::FULL_SIZE ? structural_size() : reduced_size();
		}

		Eigen::DiagonalMatrix<double, Eigen::Dynamic> current_lumped_mass() const
		{
			return full_to_reduced_diag(lumped_mass_.diagonal()).asDiagonal();
		}

		double t_;
		double F0;
		double L;
		int dim;
		Eigen::DiagonalMatrix<double, Eigen::Dynamic> lumped_mass_;

	protected:
		std::vector<std::shared_ptr<AugmentedLagrangianForm>> penalty_forms_;
		// The decomposion comes from sec 1.3 of https://www.cs.cornell.edu/courses/cs6241/2021sp/meetings/nb-2021-03-11.pdf
		StiffnessMatrix Q1_;                                         ///< Q1 block of the QR decomposition of the constraints matrix
		StiffnessMatrix Q2_;                                         ///< Q2 block of the QR decomposition of the constraints matrix
		StiffnessMatrix Q2t_;                                        ///< Q2 transpose
		StiffnessMatrix R1_;                                         ///< R1 block of the QR decomposition of the constraints matrix
		Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic> P_; ///< Permutation matrix of the QR decomposition of the constraints matrix
		TVector Q1R1iTb_;                                            ///< Q1_ * (R1_.transpose().triangularView<Eigen::Upper>().solve(constraint_values_))
		std::shared_ptr<polysolve::linear::Solver> solver_;

		std::shared_ptr<FullNLProblem> penalty_problem_;
		int num_penalty_constraints_ = 0;

		// S copies each independent displacement into all identified rows.
		StiffnessMatrix structural_map_;
		std::vector<int> structural_roots_, representative_;
		std::vector<int> structural_index_; ///< column of S for each full dof: S(i, structural_index_[i]) = 1

		/// S^T H S for the AL-phase Hessian. S has a single 1 per row, so the product only renames
		/// the indices of H and sums the entries that land on the same position. The plan for that
		/// is built once per pattern of H and reused while the pattern does not change.
		void identify_hessian(StiffnessMatrix &hessian);
		struct IdentifiedHessianPlan
		{
			std::vector<StiffnessMatrix::StorageIndex> outer, inner;               ///< pattern of H the plan was built for
			std::vector<StiffnessMatrix::StorageIndex> result_outer, result_inner; ///< pattern of S^T H S
			std::vector<StiffnessMatrix::StorageIndex> slot;                       ///< for each entry of H, its position in S^T H S
			std::vector<int> group_start, group_columns;                           ///< columns of H that land in each column of S^T H S
		};
		IdentifiedHessianPlan identified_hessian_plan_;
		bool use_constraint_projection_ = false;
		bool has_identifications() const { return !representative_.empty(); }
		int structural_size() const { return has_identifications() ? structural_map_.cols() : full_size_; }
		bool al_phase() const { return current_size_ == CurrentSize::FULL_SIZE; }
		bool can_project() const { return !has_identifications() && penalty_forms_.size() == 1 && penalty_forms_.front()->can_project(); }
		TVector canonicalize(const TVector &full) const;
		void build_dof_identifications(const std::vector<std::pair<int, int>> &pairs);
		void discover_dof_identifications();
		/// experiments/adaptive_elastic_stiffness: set (first call of a solve)
		/// or update (after an accepted step) the elastic form's weight.
		void update_adaptive_elastic_stiffness(const TVector &full);
		/// experiments/energy_trace: append every form's energy at @p full.
		void trace_energies(const TVector &full, const TVector &reduced_grad) const;
		bool adaptive_initialized_ = false;
		double adaptive_prev_min_det_ = std::numeric_limits<double>::infinity();
		void setup_constraints();
		void update_constraint_values();

	private:
		std::optional<AcceptedIterate> last_accepted_iterate_;
	};
} // namespace polyfem::solver
