#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/utils/Jacobian.hpp>

#include <array>
#include <cmath>
#include <iostream>

int main()
{
	using polyfem::utils::StaticJacobianStatus;

	double threshold;
	unsigned max_iter;
	if (!(std::cin >> threshold >> max_iter) || !std::isfinite(threshold) || max_iter == 0)
	{
		std::cerr << "Expected a finite Jacobian threshold and a positive iteration limit.\n";
		return 2;
	}

	Eigen::MatrixXd points;
	polyfem::autogen::p_nodes_3d(3, points);
	Eigen::MatrixXd rest(20, 3), accepted(20, 3), rejected(20, 3);
	std::array<bool, 20> seen{};
	for (int i = 0; i < 20; ++i)
	{
		Eigen::RowVector3i lattice;
		if (!(std::cin >> lattice(0) >> lattice(1) >> lattice(2)))
		{
			std::cerr << "Missing cubic tetrahedron node.\n";
			return 2;
		}
		int row = 0;
		while (row < points.rows() && (3 * points.row(row)).array().round().cast<int>().matrix() != lattice)
			++row;
		if (row == points.rows() || seen[row])
		{
			std::cerr << "Unexpected or duplicate cubic tetrahedron node.\n";
			return 2;
		}
		seen[row] = true;
		for (auto *matrix : {&rest, &accepted, &rejected})
			for (int d = 0; d < 3; ++d)
				if (!(std::cin >> (*matrix)(row, d)) || !std::isfinite((*matrix)(row, d)))
				{
					std::cerr << "Expected finite rest and displacement coordinates.\n";
					return 2;
				}
	}

	const auto check = [&](const char *label, const Eigen::MatrixXd &displacement) {
		const auto [status, witness] = polyfem::utils::check_cubic_tet_static(rest, displacement, threshold, max_iter);
		std::cout << label << ": ";
		if (status == StaticJacobianStatus::Valid)
			std::cout << "valid\n";
		else
			std::cout << (status == StaticJacobianStatus::Invalid ? "invalid" : "inconclusive")
					  << " (witness depth " << witness.depth() << ")\n";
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
