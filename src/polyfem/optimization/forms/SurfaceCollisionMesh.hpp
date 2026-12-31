#pragma once

#include <polyfem/basis/ElementBases.hpp>
#include <polyfem/varforms/diff/DifferentiableVarForm.hpp>

#include <ipc/collision_mesh.hpp>

#include <set>
#include <vector>

namespace polyfem::solver
{
	/// @brief The selected boundary ids of the sides that contain each node.
	/// @param bases basis functions of the nodes, on every element
	/// @param n_nodes number of nodes
	/// @param boundary_ids selected boundary ids
	std::vector<std::vector<int>> selected_boundary_ids_of_nodes(
		const varform::DifferentiableVarForm &varform,
		const std::vector<basis::ElementBases> &bases,
		const int n_nodes,
		const std::set<int> &boundary_ids);

	/// @brief True if two sorted lists of ids have a common element.
	bool have_common_id(const std::vector<int> &a, const std::vector<int> &b);

	/// @brief Collision mesh of the selected sides, where two vertices collide if no side id is common to both.
	ipc::CollisionMesh build_surface_collision_mesh(
		const varform::DifferentiableVarForm &varform,
		const std::vector<basis::ElementBases> &bases,
		const int n_bases,
		const std::set<int> &boundary_ids);
} // namespace polyfem::solver
