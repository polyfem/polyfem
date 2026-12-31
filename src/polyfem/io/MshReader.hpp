#pragma once

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace polyfem::io
{
	class MshReader
	{
	public:
		static bool load(
			const std::string &path,
			Eigen::MatrixXd &vertices,
			Eigen::MatrixXi &cells,
			std::vector<std::vector<int>> &elements,
			std::vector<std::vector<double>> &weights,
			std::vector<int> &body_ids);

		static bool load(
			const std::string &path,
			Eigen::MatrixXd &vertices,
			Eigen::MatrixXi &cells,
			std::vector<std::vector<int>> &elements,
			std::vector<std::vector<double>> &weights,
			std::vector<int> &body_ids,
			std::vector<std::vector<int>> &boundary_elements,
			std::vector<int> &boundary_ids,
			int *cell_dimension = nullptr);

		static bool load(
			const std::string &path,
			Eigen::MatrixXd &vertices,
			Eigen::MatrixXi &cells,
			std::vector<std::vector<int>> &elements,
			std::vector<std::vector<double>> &weights,
			std::vector<int> &body_ids,
			std::vector<std::string> &node_data_name,
			std::vector<std::vector<double>> &node_data);

		/// @param[out] vertices       node positions; 2 columns if the cells are triangles or quads in the
		///                            plane z = 0, otherwise 3
		/// @param[out] cell_dimension 2 for triangles and quads, 3 for volume cells
		static bool load(
			const std::string &path,
			Eigen::MatrixXd &vertices,
			Eigen::MatrixXi &cells,
			std::vector<std::vector<int>> &elements,
			std::vector<std::vector<double>> &weights,
			std::vector<int> &body_ids,
			std::vector<std::vector<int>> &boundary_elements,
			std::vector<int> &boundary_ids,
			std::vector<std::string> &node_data_name,
			std::vector<std::vector<double>> &node_data,
			int *cell_dimension = nullptr);
	};
} // namespace polyfem::io
