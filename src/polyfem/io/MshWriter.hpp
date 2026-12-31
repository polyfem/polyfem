#pragma once

#include <polyfem/mesh/Mesh.hpp>

#include <string>

#include <Eigen/Core>

namespace polyfem::io
{
	class MshWriter
	{
	public:
		MshWriter() = delete;

		/// @brief saves the mesh
		/// @param[in] path output path
		/// @param[in] binary output binary or not; text files have only 6 significant digits
		static void write(
			const std::string &path,
			const mesh::Mesh &mesh,
			const bool binary);

		/// @brief saves the mesh
		/// @param[in] path output path
		/// @param[in] binary output binary or not; text files have only 6 significant digits
		static void write(
			const std::string &path,
			const Eigen::MatrixXd &points,
			const Eigen::MatrixXi &cells,
			const std::vector<int> &body_ids,
			const bool is_volume,
			const bool binary = true);

		/// @brief saves the mesh
		/// @param[in] path output path
		/// @param[in] binary output binary or not; text files have only 6 significant digits
		static void write(
			const std::string &path,
			const Eigen::MatrixXd &points,
			const std::vector<std::vector<int>> &cells,
			const std::vector<int> &body_ids,
			const bool is_volume,
			const bool binary = true);
	};
} // namespace polyfem::io
