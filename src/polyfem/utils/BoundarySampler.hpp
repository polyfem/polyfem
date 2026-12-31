#pragma once

#include <polyfem/mesh/Mesh.hpp>
#include <polyfem/mesh/LocalBoundary.hpp>

#include <Eigen/Dense>

#include <vector>

namespace polyfem
{
	namespace utils
	{
		class BoundarySampler
		{
		public:
			static void sample_parametric_quad_edge(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples);
			static void sample_parametric_tri_edge(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples);

			static void sample_parametric_quad_face(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples);
			static void sample_parametric_tri_face(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples);
			static void sample_parametric_prism_face(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples);
			static void sample_parametric_pyramid_face(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples);

			static void sample_polygon_edge(int face_id, int edge_id, int n_samples, const mesh::Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples);

			static void quadrature_for_quad_edge(int index, int order, const int gid, const mesh::Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights);
			static void quadrature_for_tri_edge(int index, int order, const int gid, const mesh::Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights);

			static void quadrature_for_quad_face(int index, int order, const int gid, const mesh::Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights);
			static void quadrature_for_tri_face(int index, int order, const int gid, const mesh::Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights);
			static void quadrature_for_prism_face(int index, int orderp, int orderq, const int gid, const mesh::Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights);
			static void quadrature_for_pyramid_face(int index, int orderp, const int gid, const mesh::Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights);

			static void quadrature_for_polygon_edge(int face_id, int edge_id, int order, const mesh::Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights);

			static void normal_for_quad_edge(int index, Eigen::MatrixXd &normal);
			static void normal_for_tri_edge(int index, Eigen::MatrixXd &normal);

			static void normal_for_quad_face(int index, Eigen::MatrixXd &normal);
			static void normal_for_tri_face(int index, Eigen::MatrixXd &normal);
			static void normal_for_prism_face(int index, Eigen::MatrixXd &normal);
			static void normal_for_pyramid_face(int index, Eigen::MatrixXd &normal);

			static void normal_for_polygon_edge(int face_id, int edge_id, const mesh::Mesh &mesh, Eigen::MatrixXd &normal);

			static Eigen::Matrix2d tri_local_node_coordinates_from_edge(int le);
			static Eigen::Matrix2d quad_local_node_coordinates_from_edge(int le);
			static Eigen::MatrixXd tet_local_node_coordinates_from_face(int lf);
			static Eigen::MatrixXd hex_local_node_coordinates_from_face(int lf);
			static Eigen::MatrixXd prism_local_node_coordinates_from_face(int lf);
			static Eigen::MatrixXd pyramid_local_node_coordinates_from_face(int lf);

			// sample boundary facet, uv are the weights of the corners of the facet, samples are global coordinates
			static bool sample_boundary(const mesh::LocalBoundary &local_boundary, const int n_samples, const mesh::Mesh &mesh, const bool skip_computation, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples, Eigen::VectorXi &global_primitive_ids);
			// compute quadrature for boundary facet, uv are the weights of the corners of the facet, samples are global coordinates
			static bool boundary_quadrature(const mesh::LocalBoundary &local_boundary, const QuadratureOrders &order, const mesh::Mesh &mesh, const bool skip_computation, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::MatrixXd &normals, Eigen::VectorXd &weights, Eigen::VectorXi &global_primitive_ids);
			// compute quadrature for one boundary facet, uv are the weights of the corners of the facet, samples are global coordinates
			static bool boundary_quadrature(const mesh::LocalBoundary &local_boundary, const QuadratureOrders &order, const mesh::Mesh &mesh, const int i, const bool skip_computation, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::MatrixXd &normal, Eigen::VectorXd &weights);

			/// @brief Replace the weights of boundary_quadrature by weights for the curved surface.
			///
			/// The weights of boundary_quadrature distribute the area of the flat facet evenly. This is exact only if the
			/// geometric map is affine on the facet, so not for curved facets and for quads that are not parallelograms.
			///
			/// @param[in] local_boundary boundary facets of one element
			/// @param[in] global_primitive_ids facet of every quadrature point
			/// @param[in] normals normals of the facets in the reference element, as from boundary_quadrature
			/// @param[in] jac_it Jacobians of the geometric map as in ElementAssemblyValues
			/// @param[in,out] weights weights of the quadrature points
			static void apply_surface_measure(
				const mesh::LocalBoundary &local_boundary,
				const Eigen::VectorXi &global_primitive_ids,
				const Eigen::MatrixXd &normals,
				const std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3>> &jac_it,
				Eigen::VectorXd &weights);
		};
	} // namespace utils
} // namespace polyfem
