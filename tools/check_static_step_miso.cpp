#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <cmath>
#include <iostream>
#include <vector>

/// Reads from standard input the Jacobian threshold, the iteration limit, the dimension (2 or
/// 3) and the node count of one simplex element (3, 6, 10 or 15 for a triangle, 4, 10, 20 or 35
/// for a tetrahedron: the order follows), then one line per node: its lattice coordinates
/// (the reference coordinates times the order, integers) followed by its rest position, its
/// displacement at an accepted step and at the rejected one. Runs the static check on both
/// steps and confirms the transition from a valid to an invalid element.
int main()
{
	using polyfem::utils::StaticJacobianStatus;

	double threshold;
	unsigned max_iter;
	int dim, n_nodes;
	if (!(std::cin >> threshold >> max_iter >> dim >> n_nodes) || !std::isfinite(threshold) || max_iter == 0 || (dim != 2 && dim != 3))
	{
		std::cerr << "Expected a finite Jacobian threshold, a positive iteration limit, the dimension 2 or 3 and the node count.\n";
		return 2;
	}

	Eigen::MatrixXd points;
	int order = 0;
	for (int p = 1; p <= 4 && order == 0; ++p)
	{
		if (dim == 3)
			polyfem::autogen::p_nodes_3d(p, points);
		else
			polyfem::autogen::p_nodes_2d(p, points);
		if (points.rows() == n_nodes)
			order = p;
	}
	if (order == 0)
	{
		std::cerr << "The node count " << n_nodes << " is not that of a " << dim << "D simplex of order 1 to 4.\n";
		return 2;
	}

	Eigen::MatrixXd rest(n_nodes, dim), accepted(n_nodes, dim), rejected(n_nodes, dim);
	std::vector<bool> seen(n_nodes, false);
	for (int i = 0; i < n_nodes; ++i)
	{
		Eigen::RowVectorXi lattice(dim);
		for (int d = 0; d < dim; ++d)
			if (!(std::cin >> lattice(d)))
			{
				std::cerr << "Missing node of the order " << order << " simplex.\n";
				return 2;
			}
		int row = 0;
		while (row < points.rows() && (order * points.row(row)).array().round().cast<int>().matrix() != lattice)
			++row;
		if (row == points.rows() || seen[row])
		{
			std::cerr << "Unexpected or duplicate node of the order " << order << " simplex.\n";
			return 2;
		}
		seen[row] = true;
		for (auto *matrix : {&rest, &accepted, &rejected})
			for (int d = 0; d < dim; ++d)
				if (!(std::cin >> (*matrix)(row, d)) || !std::isfinite((*matrix)(row, d)))
				{
					std::cerr << "Expected finite rest and displacement coordinates.\n";
					return 2;
				}
	}

	const auto check = [&](const char *label, const Eigen::MatrixXd &displacement) {
		const auto status = polyfem::utils::check_element_static(rest, displacement, threshold, max_iter);
		std::cout << label << ": ";
		if (status == StaticJacobianStatus::Valid)
			std::cout << "valid\n";
		else
			std::cout << (status == StaticJacobianStatus::Invalid ? "invalid" : "inconclusive") << "\n";
		return status;
	};

	const auto start = check("Accepted", accepted);
	const auto end = check("Rejected", rejected);
	if (start == StaticJacobianStatus::Valid && end == StaticJacobianStatus::Invalid)
	{
		std::cout << "Confirmed the accepted-to-invalid transition.\n";
		return 0;
	}
	if (start == StaticJacobianStatus::Inconclusive || end == StaticJacobianStatus::Inconclusive)
		return 2;
	return 1;
}
