#include "AdjointNLProblem.hpp"

#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>
#include <polyfem/Common.hpp>
#include <polyfem/optimization/VarFormDiff.hpp>
#include <polyfem/optimization/DiffCache.hpp>
#include <polyfem/optimization/var2sims/ShapeVariableToSimulation.hpp>
#ifdef POLYFEM_WITH_INFLATOR
#include <polyfem/optimization/var2sims/InflatedPeriodicShapeVariableToSimulation.hpp>
#endif
#include <polyfem/optimization/forms/AdjointForm.hpp>
#include <polyfem/utils/Logger.hpp>
#include <polyfem/utils/MaybeParallelFor.hpp>
#include <polyfem/utils/Timer.hpp>
#include <polyfem/utils/GeometryUtils.hpp>
#include <polyfem/utils/Types.hpp>
#include <polyfem/io/OBJWriter.hpp>
#include <polyfem/io/MshWriter.hpp>
#include <polyfem/mesh/SlimSmooth.hpp>

#include <Eigen/Core>
#include <spdlog/fmt/fmt.h>

#include <list>
#include <stack>
#include <fstream>
#include <iomanip>
#include <memory>
#include <string>
#include <vector>

namespace polyfem::solver
{
	namespace
	{

		Eigen::VectorXd get_updated_mesh_nodes(const VariableToSimulationGroup &variables_to_simulation, const std::shared_ptr<varform::DifferentiableVarForm> &current_varform, const Eigen::VectorXd &x)
		{
			Eigen::MatrixXd V;
			current_varform->get_vertices(V);
			Eigen::VectorXd X = utils::flatten(V);

			variables_to_simulation.compute_state_variable(ParameterType::Shape, *current_varform, x, X);
			variables_to_simulation.compute_state_variable(ParameterType::PeriodicShape, *current_varform, x, X);

			return X;
		}

		/// Whether some vertices of an optimized shape are not set by the shape variables.
		bool has_free_vertices(
			const VariableToSimulationGroup &variables_to_simulation,
			const std::vector<std::shared_ptr<varform::DifferentiableVarForm>> &all_varforms)
		{
			for (const auto &varform : all_varforms)
			{
				bool has_shape = false;
				Eigen::VectorXi is_set = Eigen::VectorXi::Zero(varform->get_mesh().n_vertices() * varform->get_mesh().dimension());
				for (const auto &mapping : variables_to_simulation.data)
				{
					if (!mapping->affects_varform(*varform))
						continue;
					if (mapping->parameter_type() == ParameterType::PeriodicShape)
					{
						has_shape = true;
						is_set.setOnes();
					}
					else if (const auto *shape = dynamic_cast<const ShapeVariableToSimulation *>(mapping.get()))
					{
						has_shape = true;
						for (const int vertex : shape->active_geometry_nodes())
							for (const int d : shape->active_dimensions())
								is_set(vertex * varform->get_mesh().dimension() + d) = 1;
					}
				}
				if (has_shape && is_set.minCoeff() == 0)
					return true;
			}
			return false;
		}

		// Class to represent a graph
		class Graph
		{
			int V; // No. of vertices'

			// adjacency lists
			std::vector<std::list<int>> adj;

			// A function used by topologicalSort
			void topologicalSortUtil(int v, std::vector<bool> &visited, std::stack<int> &Stack);

		public:
			Graph(int V); // Constructor

			// function to add an edge to graph
			void addEdge(int v, int w);

			// prints a Topological Sort of the complete graph
			std::vector<int> topologicalSort();
		};

		Graph::Graph(int V)
		{
			this->V = V;
			adj.resize(V);
		}

		void Graph::addEdge(int v, int w)
		{
			adj[v].push_back(w); // Add w to v’s list.
		}

		// A recursive function used by topologicalSort
		void Graph::topologicalSortUtil(int v, std::vector<bool> &visited,
										std::stack<int> &Stack)
		{
			// Mark the current node as visited.
			visited[v] = true;

			// Recur for all the vertices adjacent to this vertex
			std::list<int>::iterator i;
			for (i = adj[v].begin(); i != adj[v].end(); ++i)
				if (!visited[*i])
					topologicalSortUtil(*i, visited, Stack);

			// Push current vertex to stack which stores result
			Stack.push(v);
		}

		// The function to do Topological Sort. It uses recursive
		// topologicalSortUtil()
		std::vector<int> Graph::topologicalSort()
		{
			std::stack<int> Stack;

			// Mark all the vertices as not visited
			std::vector<bool> visited(V, false);

			// Call the recursive helper function to store Topological
			// Sort starting from all vertices one by one
			for (int i = 0; i < V; i++)
				if (visited[i] == false)
					topologicalSortUtil(i, visited, Stack);

			// Print contents of stack
			std::vector<int> sorted;
			while (Stack.empty() == false)
			{
				sorted.push_back(Stack.top());
				Stack.pop();
			}

			return sorted;
		}
	} // namespace

	AdjointNLProblem::AdjointNLProblem(std::shared_ptr<AdjointForm> form,
									   const VariableToSimulationGroup &variables_to_simulation,
									   const std::vector<std::shared_ptr<varform::DifferentiableVarForm>> &all_varforms,
									   const std::vector<std::shared_ptr<DiffCache>> &all_diff_caches,
									   const json &args,
									   std::function<bool()> remeshing_trigger)
		: FullNLProblem({form}),
		  form_(form),
		  variables_to_simulation_(variables_to_simulation),
		  all_varforms_(all_varforms),
		  all_diff_caches_(all_diff_caches),
		  save_freq(args["output"]["save_frequency"]),
		  enable_slim(args["solver"]["advanced"]["enable_slim"]),
		  solve_in_parallel(args["solver"]["advanced"]["solve_in_parallel"]),
		  remeshing_trigger_(std::move(remeshing_trigger))
	{
		cur_grad.setZero(0);
#ifdef POLYFEM_WITH_INFLATOR
		// Inflation can change connectivity, so fixed-connectivity mesh smoothing cannot be applied.
		for (const auto &mapping : variables_to_simulation_.data)
		{
			if (dynamic_cast<InflatedPeriodicShapeVariableToSimulation *>(mapping.get()) && enable_slim)
			{
				log_and_throw_adjoint_error("Inflated meshes require enable_slim=false.");
			}
		}
#endif

		if (enable_slim && !has_free_vertices(variables_to_simulation_, all_varforms_))
		{
			adjoint_logger().warn("enable_slim has no effect, because the shape variables set the positions of all vertices. Select only a part of the vertices with active_geometry_nodes, for example the boundary.");
			enable_slim = false;
		}

		if (enable_slim && args["solver"]["nonlinear"]["advanced"]["apply_gradient_fd"] != "None")
			adjoint_logger().warn("SLIM may affect the finite difference result!");

		if (args["solver"]["advanced"]["smooth_line_search"])
			adjoint_logger().warn("The option smooth_line_search has no effect. Use enable_slim to smooth the mesh after each step.");

		if (args["output"]["solution"] != "")
		{
			solution_ostream.open(args["output"]["solution"].get<std::string>(), std::ofstream::out);
			if (!solution_ostream.is_open())
				adjoint_logger().error("Cannot open solution file for writing!");
		}

		solve_in_order.clear();

		// Parse initial guess source. This is for incremental load where the initial solution
		// of certain state comes from another state.
		initial_guess_sources_.assign(all_varforms.size(), -1);
		for (int index = 0; index < all_varforms.size(); ++index)
		{
			int source = args["states"][index]["initial_guess"].get<int>();
			if (source < -1 || source >= int(all_varforms.size()))
				log_and_throw_adjoint_error(
					"\"initial_guess\" of state {} must be the index of a state or -1, but it is {} and there are {} state(s).",
					index, source, all_varforms.size());
			if (source >= 0 && solve_in_parallel)
				log_and_throw_adjoint_error(
					"State {} uses \"initial_guess\", which requires \"solve_in_parallel\" to be false.", index);
			initial_guess_sources_[index] = source;
		}
		{
			// Each state has at most one source, so a chain that is longer than the number of states is a cycle.
			for (int index = 0; index < all_varforms.size(); ++index)
			{
				int length = 0;
				for (int source = initial_guess_sources_[index]; source >= 0; source = initial_guess_sources_[source])
					if (++length > all_varforms.size())
						log_and_throw_adjoint_error("The \"initial_guess\" of state {} depends on itself.", index);
			}

			Graph G(all_varforms.size());
			for (int k = 0; k < all_varforms.size(); k++)
			{
				auto &arg = args["states"][k];
				if (arg["initial_guess"].get<int>() >= 0)
					G.addEdge(arg["initial_guess"].get<int>(), k);
			}

			solve_in_order = G.topologicalSort();
		}

		active_varform_mask.assign(all_varforms_.size(), false);
		for (int i = 0; i < all_varforms_.size(); i++)
		{
			for (const auto &v2sim : variables_to_simulation_.data)
			{
				if (v2sim->affects_varform(*all_varforms_[i]))
				{
					active_varform_mask[i] = true;
					break;
				}
			}
		}
		// A changed initial guess can select a different equilibrium branch even if the target's parameters are unchanged.
		for (const int index : solve_in_order)
			if (initial_guess_sources_[index] >= 0 && active_varform_mask[initial_guess_sources_[index]])
			{
				active_varform_mask[index] = true;
				// The equilibrium itself depends on the start with friction and with the normals of the previous solution.
				const json &state = all_varforms_[index]->get_args();
				const json &contact = state["contact"];
				const bool has_friction = contact["enabled"].get<bool>() && contact["friction_coefficient"] != 0;
				if (has_friction || !state["boundary_conditions"]["normal_aligned_neumann_boundary"].empty())
					log_and_throw_adjoint_error(
						"The \"initial_guess\" of state {} depends on the variables. This is not supported with {}.",
						index, has_friction ? "friction (contact/friction_coefficient)" : "boundary_conditions/normal_aligned_neumann_boundary");
			}
	}

	AdjointNLProblem::AdjointNLProblem(
		std::shared_ptr<AdjointForm> form,
		const std::vector<std::shared_ptr<AdjointForm>> &stopping_conditions,
		const VariableToSimulationGroup &variables_to_simulation,
		const std::vector<std::shared_ptr<varform::DifferentiableVarForm>> &all_varforms,
		const std::vector<std::shared_ptr<DiffCache>> &all_diff_caches,
		const json &args,
		std::function<bool()> remeshing_trigger)
		: AdjointNLProblem(
			  form, variables_to_simulation, all_varforms, all_diff_caches, args,
			  std::move(remeshing_trigger))
	{
		stopping_conditions_ = stopping_conditions;
	}

	void AdjointNLProblem::hessian(const Eigen::VectorXd &x, StiffnessMatrix &hessian)
	{
		log_and_throw_adjoint_error("Hessian not supported!");
	}

	double AdjointNLProblem::value(const Eigen::VectorXd &x)
	{
		return form_->value(x);
	}

	void AdjointNLProblem::gradient(const Eigen::VectorXd &x, Eigen::VectorXd &gradv)
	{
		if (cur_grad.size() == x.size())
			gradv = cur_grad;
		else
		{
			gradv.setZero(x.size());

			{
				POLYFEM_SCOPED_TIMER("adjoint solve");
				// Only the variables read the adjoints, each one those of the states that it affects.
				for (int i = 0; i < all_varforms_.size(); i++)
					if (active_varform_mask[i])
						solve_adjoint_cached(*all_varforms_[i], *all_diff_caches_[i], form_->compute_reduced_adjoint_rhs(x, *all_varforms_[i], *all_diff_caches_[i]));
			}

			{
				POLYFEM_SCOPED_TIMER("gradient assembly");
				form_->first_derivative(x, gradv);
				if (x.size() < 10)
				{
					adjoint_logger().trace("x {}", x.transpose());
					adjoint_logger().trace("gradient {}", gradv.transpose());
				}
			}

			cur_grad = gradv;
		}
	}

	bool AdjointNLProblem::is_step_valid(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1)
	{
		return form_->is_step_valid(x0, x1);
	}

	bool AdjointNLProblem::is_step_collision_free(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1)
	{
		return form_->is_step_collision_free(x0, x1);
	}

	double AdjointNLProblem::max_step_size(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1)
	{
		return form_->max_step_size(x0, x1);
	}

	void AdjointNLProblem::line_search_begin(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1)
	{
		form_->line_search_begin(x0, x1);
	}

	void AdjointNLProblem::line_search_end()
	{
		form_->line_search_end();
	}

	void AdjointNLProblem::post_step(const polysolve::nonlinear::PostStepData &data)
	{
		save_to_file(save_iter++, data.x);

		form_->post_step(data);
	}

	void AdjointNLProblem::save_to_file(const int iter_num, const Eigen::VectorXd &x0)
	{
		int id = 0;

		if (solution_ostream.is_open())
		{
			adjoint_logger().debug("Save solution at iteration {} to file...", iter_num);
			solution_ostream << iter_num << ": " << std::setprecision(16) << x0.transpose() << std::endl;
			solution_ostream.flush();
		}

		if (iter_num % save_freq != 0)
			return;
		adjoint_logger().info("Saving iteration {}", iter_num);
		for (int i = 0; i < all_varforms_.size(); ++i)
		{
			auto &varform = all_varforms_[i];
			auto &diff_cache = all_diff_caches_[i];

			bool save_vtu = true;
			bool save_rest_mesh = true;

			std::string vis_mesh_path = varform->output_file_path(fmt::format("opt_state_{:d}_iter_{:d}.vtu", id, iter_num));
			std::string mesh_ext = varform->get_mesh().is_volume() ? ".msh" : ".obj";
			std::string rest_mesh_path = varform->output_file_path(fmt::format("opt_state_{:d}_iter_{:d}" + mesh_ext, id, iter_num));
			id++;

			if (!save_vtu)
				continue;
			adjoint_logger().debug("Save final vtu to file {} ...", vis_mesh_path);

			double tend = 1;
			double dt = 1;
			if (!varform->get_args()["time"].is_null())
			{
				tend = varform->get_args()["time"]["tend"];
				dt = varform->get_args()["time"]["dt"];
			}

			Eigen::MatrixXd sol = diff_cache->u(-1);

			varform->save_vtu(vis_mesh_path, sol, tend, dt);

			if (!save_rest_mesh)
				continue;
			adjoint_logger().debug("Save rest mesh to file {} ...", rest_mesh_path);

			// If shape opt, save rest meshes as well
			Eigen::MatrixXd V;
			Eigen::MatrixXi F;
			varform->get_vertices(V);
			varform->get_elements(F);
			if (varform->get_mesh().is_volume())
				io::MshWriter::write(rest_mesh_path, V, F, varform->get_mesh().get_body_ids(), /*is_volume=*/true, /*binary=*/true);
			else
				io::OBJWriter::write(rest_mesh_path, V, F);
		}
	}

	void AdjointNLProblem::solution_changed(const Eigen::VectorXd &newX)
	{
		bool need_rebuild_basis = false;

		// update to new parameter and check if the new parameter is valid to solve
		for (const auto &v : variables_to_simulation_.data)
		{
			v->update(newX);
			if (v->parameter_type() == ParameterType::Shape || v->parameter_type() == ParameterType::PeriodicShape)
				need_rebuild_basis = true;
		}

		if (need_rebuild_basis)
		{
			for (const auto &varform : all_varforms_)
				varform->prepare();
		}

		// solve PDE
		solve_pde();

		form_->solution_changed(newX);
	}

	bool AdjointNLProblem::after_line_search_custom_operation(const Eigen::VectorXd &x0, const Eigen::VectorXd &x1)
	{
		if (!enable_slim)
			return false;

		// SLIM smoothing for shape optimization.

		std::vector<Eigen::MatrixXd> V_old;
		std::vector<Eigen::MatrixXd> V_new;
		for (const auto &varform : all_varforms_)
		{
			V_old.push_back(utils::unflatten(
				get_updated_mesh_nodes(variables_to_simulation_, varform, x0),
				varform->get_mesh().dimension()));
			V_new.push_back(utils::unflatten(
				get_updated_mesh_nodes(variables_to_simulation_, varform, x1),
				varform->get_mesh().dimension()));
		}

		std::vector<Eigen::MatrixXd> V_smooth;
		V_smooth.reserve(all_varforms_.size());
		for (int i = 0; i < all_varforms_.size(); ++i)
		{
			const auto &varform = all_varforms_[i];
			Eigen::MatrixXd V_out;
			Eigen::MatrixXi F;
			varform->get_elements(F);

			if (!polyfem::mesh::apply_slim(V_old[i], F, V_new[i], V_out, 50))
			{
				adjoint_logger().warn("SLIM failed; keeping the accepted unsmoothed step.");
				return false;
			}
			V_smooth.push_back(std::move(V_out));
		}

		for (int i = 0; i < all_varforms_.size(); ++i)
			all_varforms_[i]->set_vertex_positions(V_smooth[i]);

		adjoint_logger().debug("SLIM succeeded!");

		return true;
	}

	void AdjointNLProblem::solve_pde()
	{
		cur_grad.resize(0);

		if (solve_in_parallel)
		{
			adjoint_logger().info("Run simulations in parallel...");

			utils::maybe_parallel_for(all_varforms_.size(), [&](int start, int end, int thread_id) {
				for (int i = start; i < end; i++)
				{
					auto &varform = all_varforms_[i];
					auto &diff_cache = all_diff_caches_[i];
					if (active_varform_mask[i] || !diff_cache->is_current(*varform))
					{
						diff_cache->clear();
						const auto *initial_conditions = diff_cache->initial_condition_override ? &*diff_cache->initial_condition_override : nullptr;
						const varform::ForwardStepCallback post_step = [varform, diff_cache](const int step, const Eigen::MatrixXd &solution) {
							diff_cache->cache_transient(step, *varform, solution, nullptr);
						};
						Eigen::MatrixXd solution;
						varform->solve(solution, initial_conditions, post_step, true);
						diff_cache->set_complete(*varform);
					}
				}
			});
		}
		else
		{
			adjoint_logger().info("Run simulations in serial...");

			std::vector<bool> is_solved(all_varforms_.size(), false);
			for (int i : solve_in_order)
			{
				auto &varform = all_varforms_[i];
				auto &diff_cache = all_diff_caches_[i];
				const int source = initial_guess_sources_[i];
				if (active_varform_mask[i] || !diff_cache->is_current(*varform) || (source >= 0 && is_solved[source]))
				{
					diff_cache->clear();
					is_solved[i] = true;
					const auto *initial_conditions = diff_cache->initial_condition_override ? &*diff_cache->initial_condition_override : nullptr;
					varform::InitialConditionOverride continuation;
					if (source >= 0)
					{
						Eigen::MatrixXd target_vertices;
						Eigen::MatrixXd source_vertices;
						Eigen::MatrixXi target_elements;
						Eigen::MatrixXi source_elements;
						varform->get_vertices(target_vertices);
						all_varforms_[source]->get_vertices(source_vertices);
						varform->get_elements(target_elements);
						all_varforms_[source]->get_elements(source_elements);
						if (target_vertices.rows() != source_vertices.rows() || target_vertices.cols() != source_vertices.cols()
							|| target_elements.rows() != source_elements.rows() || target_elements.cols() != source_elements.cols()
							|| target_vertices != source_vertices || target_elements != source_elements
							|| varform->primary_space().disc_orders != all_varforms_[source]->primary_space().disc_orders
							|| varform->primary_space().n_bases != all_varforms_[source]->primary_space().n_bases)
							log_and_throw_adjoint_error("initial_guess states must use identical meshes and finite-element spaces.");
						// Continue from the source equilibrium; the target still solves its own prescribed macro strain.
						continuation.solution = all_diff_caches_[source]->u(0);
						continuation.displacement_gradient = all_diff_caches_[source]->disp_grad();
						initial_conditions = &continuation;
					}
					const varform::ForwardStepCallback post_step = [varform, diff_cache](const int step, const Eigen::MatrixXd &solution) {
						diff_cache->cache_transient(step, *varform, solution, nullptr);
					};
					Eigen::MatrixXd solution;
					varform->solve(solution, initial_conditions, post_step, true);
					diff_cache->set_complete(*varform);
				}
			}
		}
	}

	bool AdjointNLProblem::stop(const TVector &x)
	{
		if (remeshing_trigger_ && remeshing_trigger_())
			return true;

		if (stopping_conditions_.size() == 0)
			return false;

		for (auto &obj : stopping_conditions_)
		{
			obj->solution_changed(x);
			if (obj->value(x) > 0)
				return false;
		}
		return true;
	}

} // namespace polyfem::solver
