#include "BoundarySampler.hpp"

#include <polyfem/quadrature/LineQuadrature.hpp>
#include <polyfem/quadrature/TriQuadrature.hpp>
#include <polyfem/quadrature/QuadQuadrature.hpp>
#include <polyfem/quadrature/PyramidQuadrature.hpp>

#include <polyfem/autogen/auto_p_bases.hpp>
#include <polyfem/autogen/auto_q_bases.hpp>
#include <polyfem/autogen/prism_bases.hpp>
#include <polyfem/autogen/auto_pyramid_bases.hpp>

#include <polyfem/mesh/mesh2D/CMesh2D.hpp>
#include <polyfem/mesh/mesh2D/NCMesh2D.hpp>

#include <polyfem/utils/RefElementSampler.hpp>

#include <cassert>

namespace polyfem
{
	using namespace mesh;
	using namespace quadrature;
	namespace utils
	{
		namespace
		{
			Eigen::RowVector2d quad_local_node_coordinates(int local_index)
			{
				assert(local_index >= 0 && local_index < 4);
				Eigen::MatrixXd p;
				polyfem::autogen::q_nodes_2d(1, p);
				return Eigen::RowVector2d(p(local_index, 0), p(local_index, 1));
			}

			Eigen::RowVector2d tri_local_node_coordinates(int local_index)
			{
				Eigen::MatrixXd p;
				polyfem::autogen::p_nodes_2d(1, p);
				return Eigen::RowVector2d(p(local_index, 0), p(local_index, 1));
			}

			Eigen::RowVector3d linear_tet_local_node_coordinates(int local_index)
			{
				Eigen::MatrixXd p;
				polyfem::autogen::p_nodes_3d(1, p);
				return Eigen::RowVector3d(p(local_index, 0), p(local_index, 1), p(local_index, 2));
			}

			Eigen::RowVector3d linear_hex_local_node_coordinates(int local_index)
			{
				Eigen::MatrixXd p;
				polyfem::autogen::q_nodes_3d(1, p);
				return Eigen::RowVector3d(p(local_index, 0), p(local_index, 1), p(local_index, 2));
			}

			Eigen::RowVector3d linear_prism_local_node_coordinates(int local_index)
			{
				Eigen::MatrixXd p;
				polyfem::autogen::prism_nodes_3d(1, 1, p);
				return Eigen::RowVector3d(p(local_index, 0), p(local_index, 1), p(local_index, 2));
			}

			Eigen::RowVector3d linear_pyramid_local_node_coordinates(int local_index)
			{
				Eigen::MatrixXd p;
				polyfem::autogen::pyramid_nodes_3d(1, p);
				return Eigen::RowVector3d(p(local_index, 0), p(local_index, 1), p(local_index, 2));
			}

			Eigen::Matrix2d quad_local_node_coordinates_from_edge(int le)
			{
				Eigen::Matrix2d res(2, 2);
				res.row(0) = quad_local_node_coordinates(le);
				res.row(1) = quad_local_node_coordinates((le + 1) % 4);

				return res;
			}

			Eigen::Matrix2d tri_local_node_coordinates_from_edge(int le)
			{
				Eigen::Matrix2d res(2, 2);
				res.row(0) = tri_local_node_coordinates(le);
				res.row(1) = tri_local_node_coordinates((le + 1) % 3);

				return res;
			}

			/// Weights of the four corners of a quad face for samples numbered as in the sample_parametric functions
			void quad_face_sample_weights(const Eigen::VectorXd &t, Eigen::MatrixXd &uv)
			{
				uv.resize(t.size() * t.size(), 4);
				for (int j = 0; j < t.size(); ++j)
					for (int i = 0; i < t.size(); ++i)
						uv.row(j * t.size() + i) << (1 - t(i)) * (1 - t(j)), (1 - t(i)) * t(j), t(i) * t(j), t(i) * (1 - t(j));
			}

			/// Appends rows; facets with fewer corners get zeros in the last columns
			void append_corner_weights(const Eigen::MatrixXd &tmp, Eigen::MatrixXd &uv)
			{
				const int rows = uv.rows(), cols = std::max(uv.cols(), tmp.cols());
				uv.conservativeResizeLike(Eigen::MatrixXd::Zero(rows + tmp.rows(), cols));
				uv.block(rows, 0, tmp.rows(), tmp.cols()) = tmp;
			}
		} // namespace

		Eigen::Matrix2d utils::BoundarySampler::quad_local_node_coordinates_from_edge(int le)
		{
			Eigen::Matrix2d res(2, 2);
			res.row(0) = quad_local_node_coordinates(le);
			res.row(1) = quad_local_node_coordinates((le + 1) % 4);

			return res;
		}

		Eigen::Matrix2d utils::BoundarySampler::tri_local_node_coordinates_from_edge(int le)
		{
			Eigen::Matrix2d res(2, 2);
			res.row(0) = tri_local_node_coordinates(le);
			res.row(1) = tri_local_node_coordinates((le + 1) % 3);

			return res;
		}

		Eigen::MatrixXd utils::BoundarySampler::tet_local_node_coordinates_from_face(int lf)
		{
			Eigen::Matrix<int, 4, 3> fv;
			fv.row(0) << 0, 1, 2;
			fv.row(1) << 0, 1, 3;
			fv.row(2) << 1, 2, 3;
			fv.row(3) << 2, 0, 3;

			Eigen::MatrixXd res(3, 3);
			for (int i = 0; i < 3; ++i)
				res.row(i) = linear_tet_local_node_coordinates(fv(lf, i));

			return res;
		}

		Eigen::MatrixXd utils::BoundarySampler::hex_local_node_coordinates_from_face(int lf)
		{
			Eigen::Matrix<int, 6, 4> fv;
			fv.row(0) << 0, 3, 7, 4;
			fv.row(1) << 1, 2, 6, 5;
			fv.row(2) << 0, 1, 5, 4;
			fv.row(3) << 3, 2, 6, 7;
			fv.row(4) << 0, 1, 2, 3;
			fv.row(5) << 4, 5, 6, 7;

			Eigen::MatrixXd res(4, 3);
			for (int i = 0; i < 4; ++i)
				res.row(i) = linear_hex_local_node_coordinates(fv(lf, i));

			return res;
		}

		Eigen::MatrixXd utils::BoundarySampler::prism_local_node_coordinates_from_face(int lf)
		{
			Eigen::Matrix<int, 5, 4> fv;
			fv.row(0) << 0, 1, 2, -1;
			fv.row(1) << 3, 4, 5, -1;

			fv.row(2) << 0, 1, 4, 3;
			fv.row(3) << 1, 2, 5, 4;
			fv.row(4) << 2, 0, 3, 5;

			const int nv = lf < 2 ? 3 : 4;
			Eigen::MatrixXd res(nv, 3);
			for (int i = 0; i < nv; ++i)
				res.row(i) = linear_prism_local_node_coordinates(fv(lf, i));

			return res;
		}

		Eigen::MatrixXd utils::BoundarySampler::pyramid_local_node_coordinates_from_face(int lf)
		{
			Eigen::Matrix<int, 5, 4> fv;
			fv.row(0) << 0, 3, 2, 1;
			fv.row(1) << 0, 1, 4, -1;
			fv.row(2) << 1, 2, 4, -1;
			fv.row(3) << 2, 3, 4, -1;
			fv.row(4) << 3, 0, 4, -1;

			const int nv = (lf == 0) ? 4 : 3; // 0 is quad face
			Eigen::MatrixXd res(nv, 3);
			for (int i = 0; i < nv; ++i)
				res.row(i) = linear_pyramid_local_node_coordinates(fv(lf, i));

			return res;
		}

		void utils::BoundarySampler::quadrature_for_quad_edge(int index, int order, int gid, const Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights)
		{
			auto endpoints = quad_local_node_coordinates_from_edge(index);

			Quadrature quad;
			LineQuadrature quad_rule;
			quad_rule.get_quadrature(order, quad);

			points.resize(quad.points.rows(), endpoints.cols());
			uv.resize(quad.points.rows(), 2);

			uv.col(0) = (1.0 - quad.points.array());
			uv.col(1) = quad.points.array();

			for (int c = 0; c < 2; ++c)
			{
				points.col(c) = (1.0 - quad.points.array()) * endpoints(0, c) + quad.points.array() * endpoints(1, c);
			}

			weights = quad.weights;
			weights *= mesh.edge_length(gid);
		}

		void utils::BoundarySampler::quadrature_for_tri_edge(int index, int order, int gid, const Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights)
		{
			auto endpoints = tri_local_node_coordinates_from_edge(index);

			Quadrature quad;
			LineQuadrature quad_rule;
			quad_rule.get_quadrature(order, quad);

			points.resize(quad.points.rows(), endpoints.cols());
			uv.resize(quad.points.rows(), 2);

			uv.col(0) = (1.0 - quad.points.array());
			uv.col(1) = quad.points.array();

			for (int c = 0; c < 2; ++c)
			{
				points.col(c) = (1.0 - quad.points.array()) * endpoints(0, c) + quad.points.array() * endpoints(1, c);
			}

			weights = quad.weights;
			weights *= mesh.edge_length(gid);
		}

		void utils::BoundarySampler::quadrature_for_quad_face(int index, int order, int gid, const Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights)
		{
			auto endpoints = hex_local_node_coordinates_from_face(index);

			Quadrature quad;
			QuadQuadrature quad_rule;
			quad_rule.get_quadrature(order, quad);

			const int n_pts = quad.points.rows();
			points.resize(n_pts, endpoints.cols());

			uv.resize(quad.points.rows(), 4);
			uv.col(0) = quad.points.col(1).array() * quad.points.col(0).array();
			uv.col(1) = quad.points.col(1).array() * (1 - quad.points.col(0).array());
			uv.col(2) = (1 - quad.points.col(1).array()) * (1 - quad.points.col(0).array());
			uv.col(3) = (1 - quad.points.col(1).array()) * quad.points.col(0).array();

			for (int i = 0; i < n_pts; ++i)
			{
				const double b1 = quad.points(i, 0);
				const double b2 = 1 - b1;

				const double b3 = quad.points(i, 1);
				const double b4 = 1 - b3;

				for (int c = 0; c < 3; ++c)
				{
					points(i, c) = b3 * (b1 * endpoints(0, c) + b2 * endpoints(1, c)) + b4 * (b1 * endpoints(3, c) + b2 * endpoints(2, c));
				}
			}

			weights = quad.weights;
			weights *= mesh.quad_area(gid);
		}

		void utils::BoundarySampler::quadrature_for_tri_face(int index, int order, int gid, const Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights)
		{
			auto endpoints = tet_local_node_coordinates_from_face(index);
			Quadrature quad;
			TriQuadrature quad_rule;
			quad_rule.get_quadrature(order, quad);

			const int n_pts = quad.points.rows();
			points.resize(n_pts, endpoints.cols());

			uv.resize(quad.points.rows(), 3);
			uv.col(0) = quad.points.col(0);
			uv.col(1) = 1 - quad.points.col(0).array() - quad.points.col(1).array();
			uv.col(2) = quad.points.col(1);

			for (int i = 0; i < n_pts; ++i)
			{
				const double b1 = quad.points(i, 0);
				const double b3 = quad.points(i, 1);
				const double b2 = 1 - b1 - b3;

				for (int c = 0; c < 3; ++c)
				{
					points(i, c) = b1 * endpoints(0, c) + b2 * endpoints(1, c) + b3 * endpoints(2, c);
				}
			}

			weights = quad.weights;
			// 2 * because weights sum to 1/2 already
			weights *= 2 * mesh.tri_area(gid);
		}

		void utils::BoundarySampler::quadrature_for_prism_face(int index, int orderp, int orderq, int gid, const Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights)
		{
			auto endpoints = prism_local_node_coordinates_from_face(index);

			if (index < 2)
			{
				Quadrature quad;
				TriQuadrature quad_rule;
				quad_rule.get_quadrature(orderp, quad);

				const int n_pts = quad.points.rows();
				points.resize(n_pts, endpoints.cols());

				uv.resize(quad.points.rows(), 3);
				uv.col(0) = quad.points.col(0);
				uv.col(1) = 1 - quad.points.col(0).array() - quad.points.col(1).array();
				uv.col(2) = quad.points.col(1);

				for (int i = 0; i < n_pts; ++i)
				{
					const double b1 = quad.points(i, 0);
					const double b3 = quad.points(i, 1);
					const double b2 = 1 - b1 - b3;

					for (int c = 0; c < 3; ++c)
					{
						points(i, c) = b1 * endpoints(0, c) + b2 * endpoints(1, c) + b3 * endpoints(2, c);
					}
				}

				weights = quad.weights;
				// 2 * because weights sum to 1/2 already
				weights *= 2 * mesh.tri_area(gid);
			}
			else
			{
				Quadrature quad;
				QuadQuadrature quad_rule;
				quad_rule.get_quadrature(orderq, quad);

				const int n_pts = quad.points.rows();
				points.resize(n_pts, endpoints.cols());

				uv.resize(quad.points.rows(), 4);
				uv.col(0) = quad.points.col(1).array() * quad.points.col(0).array();
				uv.col(1) = quad.points.col(1).array() * (1 - quad.points.col(0).array());
				uv.col(2) = (1 - quad.points.col(1).array()) * (1 - quad.points.col(0).array());
				uv.col(3) = (1 - quad.points.col(1).array()) * quad.points.col(0).array();

				for (int i = 0; i < n_pts; ++i)
				{
					const double b1 = quad.points(i, 0);
					const double b2 = 1 - b1;

					const double b3 = quad.points(i, 1);
					const double b4 = 1 - b3;

					for (int c = 0; c < 3; ++c)
					{
						points(i, c) = b3 * (b1 * endpoints(0, c) + b2 * endpoints(1, c)) + b4 * (b1 * endpoints(3, c) + b2 * endpoints(2, c));
					}
				}

				weights = quad.weights;
				weights *= mesh.quad_area(gid);
			}
		}

		void utils::BoundarySampler::quadrature_for_pyramid_face(int index, int orderp, int gid, const Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights)
		{
			auto endpoints = pyramid_local_node_coordinates_from_face(index);

			if (index > 0)
			{
				Quadrature quad;
				TriQuadrature quad_rule;
				quad_rule.get_quadrature(orderp, quad);

				const int n_pts = quad.points.rows();
				points.resize(n_pts, endpoints.cols());

				uv.resize(quad.points.rows(), 3);
				uv.col(0) = quad.points.col(0);
				uv.col(1) = 1 - quad.points.col(0).array() - quad.points.col(1).array();
				uv.col(2) = quad.points.col(1);

				for (int i = 0; i < n_pts; ++i)
				{
					const double b1 = quad.points(i, 0);
					const double b3 = quad.points(i, 1);
					const double b2 = 1 - b1 - b3;

					for (int c = 0; c < 3; ++c)
					{
						points(i, c) = b1 * endpoints(0, c) + b2 * endpoints(1, c) + b3 * endpoints(2, c);
					}
				}

				weights = quad.weights;
				// 2 * because weights sum to 1/2 already
				weights *= 2 * mesh.tri_area(gid);
			}
			else
			{
				Quadrature quad;
				QuadQuadrature quad_rule;
				quad_rule.get_quadrature(orderp, quad);

				const int n_pts = quad.points.rows();
				points.resize(n_pts, endpoints.cols());

				uv.resize(quad.points.rows(), 4);
				uv.col(0) = quad.points.col(1).array() * quad.points.col(0).array();
				uv.col(1) = quad.points.col(1).array() * (1 - quad.points.col(0).array());
				uv.col(2) = (1 - quad.points.col(1).array()) * (1 - quad.points.col(0).array());
				uv.col(3) = (1 - quad.points.col(1).array()) * quad.points.col(0).array();

				for (int i = 0; i < n_pts; ++i)
				{
					const double b1 = quad.points(i, 0);
					const double b2 = 1 - b1;

					const double b3 = quad.points(i, 1);
					const double b4 = 1 - b3;

					for (int c = 0; c < 3; ++c)
					{
						points(i, c) = b3 * (b1 * endpoints(0, c) + b2 * endpoints(1, c)) + b4 * (b1 * endpoints(3, c) + b2 * endpoints(2, c));
					}
				}

				weights = quad.weights;
				weights *= mesh.quad_area(gid);
			}
		}

		void utils::BoundarySampler::sample_parametric_quad_edge(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples)
		{
			auto endpoints = quad_local_node_coordinates_from_edge(index);
			const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(n_samples, 0, 1);
			samples.resize(n_samples, endpoints.cols());

			uv.resize(n_samples, 2);

			uv.col(0) = (1.0 - t.array());
			uv.col(1) = t.array();

			for (int c = 0; c < 2; ++c)
			{
				samples.col(c) = (1.0 - t.array()).matrix() * endpoints(0, c) + t * endpoints(1, c);
			}
		}

		void utils::BoundarySampler::sample_parametric_tri_edge(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples)
		{
			auto endpoints = tri_local_node_coordinates_from_edge(index);
			const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(n_samples, 0, 1);
			samples.resize(n_samples, endpoints.cols());

			uv.resize(n_samples, 2);

			uv.col(0) = (1.0 - t.array());
			uv.col(1) = t.array();

			for (int c = 0; c < 2; ++c)
			{
				samples.col(c) = (1.0 - t.array()).matrix() * endpoints(0, c) + t * endpoints(1, c);
			}
		}

		void utils::BoundarySampler::sample_parametric_quad_face(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples)
		{
			auto endpoints = hex_local_node_coordinates_from_face(index);
			const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(n_samples, 0, 1);
			samples.resize(n_samples * n_samples, endpoints.cols());
			Eigen::MatrixXd left(n_samples, endpoints.cols());
			Eigen::MatrixXd right(n_samples, endpoints.cols());

			quad_face_sample_weights(t, uv);

			for (int c = 0; c < 3; ++c)
			{
				left.col(c) = (1.0 - t.array()).matrix() * endpoints(0, c) + t * endpoints(1, c);
				right.col(c) = (1.0 - t.array()).matrix() * endpoints(3, c) + t * endpoints(2, c);
			}
			for (int c = 0; c < 3; ++c)
			{
				Eigen::MatrixXd x = (1.0 - t.array()).matrix() * left.col(c).transpose() + t * right.col(c).transpose();
				assert(x.size() == n_samples * n_samples);

				samples.col(c) = Eigen::Map<const Eigen::VectorXd>(x.data(), x.size());
			}
		}

		void utils::BoundarySampler::sample_parametric_tri_face(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples)
		{
			auto endpoints = tet_local_node_coordinates_from_face(index);
			const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(n_samples, 0, 1);
			samples.resize(n_samples * n_samples, endpoints.cols());

			uv.resize(n_samples * n_samples, 3);

			int counter = 0;
			for (int u = 0; u < n_samples; ++u)
			{
				for (int v = 0; v < n_samples; ++v)
				{
					if (t(u) + t(v) > 1)
						continue;

					uv(counter, 0) = t(u);
					uv(counter, 1) = t(v);
					uv(counter, 2) = 1 - t(u) - t(v);

					for (int c = 0; c < 3; ++c)
					{
						samples(counter, c) = t(u) * endpoints(0, c) + t(v) * endpoints(1, c) + (1 - t(u) - t(v)) * endpoints(2, c);
					}
					++counter;
				}
			}
			samples.conservativeResize(counter, 3);
			uv.conservativeResize(counter, 3);
		}

		void utils::BoundarySampler::sample_parametric_prism_face(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples)
		{
			auto endpoints = prism_local_node_coordinates_from_face(index);

			if (index < 2)
			{
				const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(n_samples, 0, 1);
				samples.resize(n_samples * n_samples, endpoints.cols());

				uv.resize(n_samples * n_samples, 3);

				int counter = 0;
				for (int u = 0; u < n_samples; ++u)
				{
					for (int v = 0; v < n_samples; ++v)
					{
						if (t(u) + t(v) > 1)
							continue;

						uv(counter, 0) = t(u);
						uv(counter, 1) = t(v);
						uv(counter, 2) = 1 - t(u) - t(v);

						for (int c = 0; c < 3; ++c)
						{
							samples(counter, c) = t(u) * endpoints(0, c) + t(v) * endpoints(1, c) + (1 - t(u) - t(v)) * endpoints(2, c);
						}
						++counter;
					}
				}
				samples.conservativeResize(counter, 3);
				uv.conservativeResize(counter, 3);
			}
			else
			{
				const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(n_samples, 0, 1);
				samples.resize(n_samples * n_samples, endpoints.cols());
				Eigen::MatrixXd left(n_samples, endpoints.cols());
				Eigen::MatrixXd right(n_samples, endpoints.cols());

				quad_face_sample_weights(t, uv);

				for (int c = 0; c < 3; ++c)
				{
					left.col(c) = (1.0 - t.array()).matrix() * endpoints(0, c) + t * endpoints(1, c);
					right.col(c) = (1.0 - t.array()).matrix() * endpoints(3, c) + t * endpoints(2, c);
				}
				for (int c = 0; c < 3; ++c)
				{
					Eigen::MatrixXd x = (1.0 - t.array()).matrix() * left.col(c).transpose() + t * right.col(c).transpose();
					assert(x.size() == n_samples * n_samples);

					samples.col(c) = Eigen::Map<const Eigen::VectorXd>(x.data(), x.size());
				}
			}
		}

		void utils::BoundarySampler::sample_parametric_pyramid_face(int index, int n_samples, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples)
		{
			auto endpoints = pyramid_local_node_coordinates_from_face(index);

			if (index > 0)
			{
				const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(n_samples, 0, 1);
				samples.resize(n_samples * n_samples, endpoints.cols());

				uv.resize(n_samples * n_samples, 3);

				int counter = 0;
				for (int u = 0; u < n_samples; ++u)
				{
					for (int v = 0; v < n_samples; ++v)
					{
						if (t(u) + t(v) > 1)
							continue;

						uv(counter, 0) = t(u);
						uv(counter, 1) = t(v);
						uv(counter, 2) = 1 - t(u) - t(v);

						for (int c = 0; c < 3; ++c)
						{
							samples(counter, c) = t(u) * endpoints(0, c) + t(v) * endpoints(1, c) + (1 - t(u) - t(v)) * endpoints(2, c);
						}
						++counter;
					}
				}
				samples.conservativeResize(counter, 3);
				uv.conservativeResize(counter, 3);

				// the bases are 0/0 at the apex
				RefElementSampler::avoid_pyramid_apex(samples);
			}
			else
			{
				const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(n_samples, 0, 1);
				samples.resize(n_samples * n_samples, endpoints.cols());
				Eigen::MatrixXd left(n_samples, endpoints.cols());
				Eigen::MatrixXd right(n_samples, endpoints.cols());

				quad_face_sample_weights(t, uv);

				for (int c = 0; c < 3; ++c)
				{
					left.col(c) = (1.0 - t.array()).matrix() * endpoints(0, c) + t * endpoints(1, c);
					right.col(c) = (1.0 - t.array()).matrix() * endpoints(3, c) + t * endpoints(2, c);
				}
				for (int c = 0; c < 3; ++c)
				{
					Eigen::MatrixXd x = (1.0 - t.array()).matrix() * left.col(c).transpose() + t * right.col(c).transpose();
					assert(x.size() == n_samples * n_samples);

					samples.col(c) = Eigen::Map<const Eigen::VectorXd>(x.data(), x.size());
				}
			}
		}

		void utils::BoundarySampler::sample_polygon_edge(int face_id, int edge_id, int n_samples, const Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples)
		{
			assert(!mesh.is_volume());

			const CMesh2D &mesh2d = dynamic_cast<const CMesh2D &>(mesh);

			auto index = mesh2d.get_index_from_face(face_id);

			bool found = false;
			for (int i = 0; i < mesh2d.n_face_vertices(face_id); ++i)
			{
				if (index.edge == edge_id)
				{
					found = true;
					break;
				}

				index = mesh2d.next_around_face(index);
			}

			assert(found);

			auto p0 = mesh2d.point(index.vertex);
			auto p1 = mesh2d.point(mesh2d.switch_edge(index).vertex);
			const Eigen::VectorXd t = Eigen::VectorXd::LinSpaced(n_samples, 0, 1);
			samples.resize(n_samples, p0.cols());

			uv.resize(n_samples, 2);

			uv.col(0) = (1.0 - t.array());
			uv.col(1) = t.array();

			for (int c = 0; c < 2; ++c)
			{
				samples.col(c) = (1.0 - t.array()) * p0(c) + t.array() * p1(c);
			}
		}

		void utils::BoundarySampler::quadrature_for_polygon_edge(int face_id, int edge_id, int order, const Mesh &mesh, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::VectorXd &weights)
		{
			assert(!mesh.is_volume());

			const CMesh2D &mesh2d = dynamic_cast<const CMesh2D &>(mesh);

			auto index = mesh2d.get_index_from_face(face_id);

			bool found = false;
			for (int i = 0; i < mesh2d.n_face_vertices(face_id); ++i)
			{
				if (index.edge == edge_id)
				{
					found = true;
					break;
				}

				index = mesh2d.next_around_face(index);
			}

			assert(found);

			auto p0 = mesh2d.point(index.vertex);
			auto p1 = mesh2d.point(mesh2d.switch_edge(index).vertex);
			Quadrature quad;
			LineQuadrature quad_rule;
			quad_rule.get_quadrature(order, quad);

			points.resize(quad.points.rows(), p0.cols());
			uv.resize(quad.points.rows(), 2);

			uv.col(0) = (1.0 - quad.points.array());
			uv.col(1) = quad.points.array();

			for (int c = 0; c < 2; ++c)
			{
				points.col(c) = (1.0 - quad.points.array()) * p0(c) + quad.points.array() * p1(c);
			}

			weights = quad.weights;
			weights *= mesh.edge_length(edge_id);
		}

		void utils::BoundarySampler::normal_for_quad_edge(int index, Eigen::MatrixXd &normal)
		{
			auto endpoints = quad_local_node_coordinates_from_edge(index);
			const Eigen::MatrixXd e = endpoints.row(0) - endpoints.row(1);
			normal.resize(1, 2);
			normal(0) = -e(1);
			normal(1) = e(0);
			normal.normalize();
		}

		void utils::BoundarySampler::normal_for_tri_edge(int index, Eigen::MatrixXd &normal)
		{
			auto endpoints = tri_local_node_coordinates_from_edge(index);
			const Eigen::MatrixXd e = endpoints.row(0) - endpoints.row(1);
			normal.resize(1, 2);
			normal(0) = -e(1);
			normal(1) = e(0);
			normal.normalize();
		}

		void utils::BoundarySampler::normal_for_quad_face(int index, Eigen::MatrixXd &normal)
		{
			auto endpoints = hex_local_node_coordinates_from_face(index);
			const Eigen::RowVector3d e1 = endpoints.row(0) - endpoints.row(1);
			const Eigen::RowVector3d e2 = endpoints.row(0) - endpoints.row(2);
			normal = e1.cross(e2);
			normal.normalize();

			if (index == 0 || index == 3 || index == 4)
				normal *= -1;
		}

		void utils::BoundarySampler::normal_for_tri_face(int index, Eigen::MatrixXd &normal)
		{
			auto endpoints = tet_local_node_coordinates_from_face(index);
			const Eigen::RowVector3d e1 = endpoints.row(0) - endpoints.row(1);
			const Eigen::RowVector3d e2 = endpoints.row(0) - endpoints.row(2);
			normal = e1.cross(e2);
			normal.normalize();

			if (index == 0)
				normal *= -1;
		}

		void utils::BoundarySampler::normal_for_prism_face(int index, Eigen::MatrixXd &normal)
		{
			auto endpoints = prism_local_node_coordinates_from_face(index);
			const Eigen::RowVector3d e1 = endpoints.row(0) - endpoints.row(1);
			const Eigen::RowVector3d e2 = endpoints.row(0) - endpoints.row(2);
			normal = e1.cross(e2);
			normal.normalize();

			if (index == 0)
				normal *= -1;
		}

		void utils::BoundarySampler::normal_for_pyramid_face(int index, Eigen::MatrixXd &normal)
		{
			auto endpoints = pyramid_local_node_coordinates_from_face(index);
			const Eigen::RowVector3d e1 = endpoints.row(0) - endpoints.row(1);
			const Eigen::RowVector3d e2 = endpoints.row(0) - endpoints.row(2);
			normal = e1.cross(e2);
			normal.normalize();
		}

		void utils::BoundarySampler::normal_for_polygon_edge(int face_id, int edge_id, const Mesh &mesh, Eigen::MatrixXd &normal)
		{
			assert(!mesh.is_volume());

			const CMesh2D &mesh2d = dynamic_cast<const CMesh2D &>(mesh);

			auto index = mesh2d.get_index_from_face(face_id);

			bool found = false;
			for (int i = 0; i < mesh2d.n_face_vertices(face_id); ++i)
			{
				if (index.edge == edge_id)
				{
					found = true;
					break;
				}

				index = mesh2d.next_around_face(index);
			}

			assert(found);

			auto p0 = mesh2d.point(index.vertex);
			auto p1 = mesh2d.point(mesh2d.switch_edge(index).vertex);
			const Eigen::MatrixXd e = p0 - p1;
			normal.resize(1, 2);
			normal(0) = -e(1);
			normal(1) = e(0);
			normal.normalize();
		}

		bool utils::BoundarySampler::boundary_quadrature(const LocalBoundary &local_boundary, const QuadratureOrders &order, const Mesh &mesh, const bool skip_computation, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::MatrixXd &normals, Eigen::VectorXd &weights, Eigen::VectorXi &global_primitive_ids)
		{
			uv.resize(0, 0);
			points.resize(0, 0);
			normals.resize(0, 0);
			weights.resize(0);
			global_primitive_ids.resize(0);

			for (int i = 0; i < local_boundary.size(); ++i)
			{
				const int gid = local_boundary.global_primitive_id(i);
				Eigen::MatrixXd tmp_p, tmp_uv, tmp_n;
				Eigen::VectorXd tmp_w;
				switch (local_boundary.type())
				{
				case BoundaryType::TRI_LINE:
					quadrature_for_tri_edge(local_boundary[i], order[0], gid, mesh, tmp_uv, tmp_p, tmp_w);
					normal_for_tri_edge(local_boundary[i], tmp_n);
					break;
				case BoundaryType::QUAD_LINE:
					quadrature_for_quad_edge(local_boundary[i], order[0], gid, mesh, tmp_uv, tmp_p, tmp_w);
					normal_for_quad_edge(local_boundary[i], tmp_n);
					break;
				case BoundaryType::QUAD:
					quadrature_for_quad_face(local_boundary[i], order[0], gid, mesh, tmp_uv, tmp_p, tmp_w);
					normal_for_quad_face(local_boundary[i], tmp_n);
					break;
				case BoundaryType::TRI:
					quadrature_for_tri_face(local_boundary[i], order[0], gid, mesh, tmp_uv, tmp_p, tmp_w);
					normal_for_tri_face(local_boundary[i], tmp_n);
					break;
				case BoundaryType::PRISM:
					quadrature_for_prism_face(local_boundary[i], order[0], order[1], gid, mesh, tmp_uv, tmp_p, tmp_w);
					normal_for_prism_face(local_boundary[i], tmp_n);
					break;
				case BoundaryType::PYRAMID:
					quadrature_for_pyramid_face(local_boundary[i], order[0], gid, mesh, tmp_uv, tmp_p, tmp_w);
					normal_for_pyramid_face(local_boundary[i], tmp_n);
					break;
				case BoundaryType::POLYGON:
					quadrature_for_polygon_edge(local_boundary.element_id(), local_boundary.global_primitive_id(i), order[0], mesh, tmp_uv, tmp_p, tmp_w);
					normal_for_polygon_edge(local_boundary.element_id(), local_boundary.global_primitive_id(i), mesh, tmp_n);
					break;
				case BoundaryType::INVALID:
					assert(false);
					break;
				default:
					assert(false);
				}

				append_corner_weights(tmp_uv, uv);

				points.conservativeResize(points.rows() + tmp_p.rows(), tmp_p.cols());
				points.bottomRows(tmp_p.rows()) = tmp_p;

				normals.conservativeResize(normals.rows() + tmp_p.rows(), tmp_p.cols());
				for (int k = normals.rows() - tmp_p.rows(); k < normals.rows(); ++k)
					normals.row(k) = tmp_n;

				weights.conservativeResize(weights.rows() + tmp_w.rows(), tmp_w.cols());
				weights.bottomRows(tmp_w.rows()) = tmp_w;

				global_primitive_ids.conservativeResize(global_primitive_ids.rows() + tmp_p.rows());
				global_primitive_ids.bottomRows(tmp_p.rows()).setConstant(gid);
			}

			assert(uv.rows() == global_primitive_ids.size());
			assert(points.rows() == global_primitive_ids.size());
			assert(normals.rows() == global_primitive_ids.size());
			assert(weights.size() == global_primitive_ids.size());

			return true;
		}

		bool utils::BoundarySampler::sample_boundary(const LocalBoundary &local_boundary, const int n_samples, const Mesh &mesh, const bool skip_computation, Eigen::MatrixXd &uv, Eigen::MatrixXd &samples, Eigen::VectorXi &global_primitive_ids)
		{
			uv.resize(0, 0);
			samples.resize(0, 0);
			global_primitive_ids.resize(0);

			for (int i = 0; i < local_boundary.size(); ++i)
			{
				Eigen::MatrixXd tmp, tmp_uv;
				switch (local_boundary.type())
				{
				case BoundaryType::TRI_LINE:
					sample_parametric_tri_edge(local_boundary[i], n_samples, tmp_uv, tmp);
					break;
				case BoundaryType::QUAD_LINE:
					sample_parametric_quad_edge(local_boundary[i], n_samples, tmp_uv, tmp);
					break;
				case BoundaryType::QUAD:
					sample_parametric_quad_face(local_boundary[i], n_samples, tmp_uv, tmp);
					break;
				case BoundaryType::TRI:
					sample_parametric_tri_face(local_boundary[i], n_samples, tmp_uv, tmp);
					break;
				case BoundaryType::PRISM:
					sample_parametric_prism_face(local_boundary[i], n_samples, tmp_uv, tmp);
					break;
				case BoundaryType::PYRAMID:
					sample_parametric_pyramid_face(local_boundary[i], n_samples, tmp_uv, tmp);
					break;
				case BoundaryType::POLYGON:
					sample_polygon_edge(local_boundary.element_id(), local_boundary.global_primitive_id(i), n_samples, mesh, tmp_uv, tmp);
					break;
				case BoundaryType::INVALID:
					assert(false);
					break;
				default:
					assert(false);
				}

				append_corner_weights(tmp_uv, uv);

				samples.conservativeResize(samples.rows() + tmp.rows(), tmp.cols());
				samples.bottomRows(tmp.rows()) = tmp;

				global_primitive_ids.conservativeResize(global_primitive_ids.rows() + tmp.rows());
				global_primitive_ids.bottomRows(tmp.rows()).setConstant(local_boundary.global_primitive_id(i));
			}

			assert(uv.rows() == global_primitive_ids.size());
			assert(samples.rows() == global_primitive_ids.size());

			return true;
		}

		bool utils::BoundarySampler::boundary_quadrature(const mesh::LocalBoundary &local_boundary, const QuadratureOrders &order, const mesh::Mesh &mesh, const int i, const bool skip_computation, Eigen::MatrixXd &uv, Eigen::MatrixXd &points, Eigen::MatrixXd &normals, Eigen::VectorXd &weights)
		{
			assert(local_boundary.size() > i);

			uv.resize(0, 0);
			points.resize(0, 0);
			weights.resize(0);
			const int gid = local_boundary.global_primitive_id(i);

			Eigen::MatrixXd normal;
			switch (local_boundary.type())
			{
			case BoundaryType::TRI_LINE:
				quadrature_for_tri_edge(local_boundary[i], order[0], gid, mesh, uv, points, weights);
				normal_for_tri_edge(local_boundary[i], normal);
				break;
			case BoundaryType::QUAD_LINE:
				quadrature_for_quad_edge(local_boundary[i], order[0], gid, mesh, uv, points, weights);
				normal_for_quad_edge(local_boundary[i], normal);
				break;
			case BoundaryType::QUAD:
				quadrature_for_quad_face(local_boundary[i], order[0], gid, mesh, uv, points, weights);
				normal_for_quad_face(local_boundary[i], normal);
				break;
			case BoundaryType::TRI:
				quadrature_for_tri_face(local_boundary[i], order[0], gid, mesh, uv, points, weights);
				normal_for_tri_face(local_boundary[i], normal);
				break;
			case BoundaryType::PRISM:
				quadrature_for_prism_face(local_boundary[i], order[0], order[1], gid, mesh, uv, points, weights);
				normal_for_prism_face(local_boundary[i], normal);
				break;
			case BoundaryType::PYRAMID:
				quadrature_for_pyramid_face(local_boundary[i], order[0], gid, mesh, uv, points, weights);
				normal_for_pyramid_face(local_boundary[i], normal);
				break;
			case BoundaryType::POLYGON:
				quadrature_for_polygon_edge(local_boundary.element_id(), gid, order[0], mesh, uv, points, weights);
				normal_for_polygon_edge(local_boundary.element_id(), gid, mesh, normal);
				break;
			case BoundaryType::INVALID:
				assert(false);
				break;
			default:
				assert(false);
			}

			normals.resize(points.rows(), normal.size());
			for (int k = 0; k < normals.rows(); ++k)
				normals.row(k) = normal;

			return true;
		}

		void utils::BoundarySampler::apply_surface_measure(
			const LocalBoundary &local_boundary,
			const Eigen::VectorXi &global_primitive_ids,
			const Eigen::MatrixXd &normals,
			const std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3>> &jac_it,
			Eigen::VectorXd &weights)
		{
			for (int i = 0; i < local_boundary.size(); ++i)
			{
				Eigen::MatrixXd corners; // of the facet in the reference element
				switch (local_boundary.type())
				{
				case BoundaryType::TRI_LINE:
					corners = tri_local_node_coordinates_from_edge(local_boundary[i]);
					break;
				case BoundaryType::QUAD_LINE:
					corners = quad_local_node_coordinates_from_edge(local_boundary[i]);
					break;
				case BoundaryType::TRI:
					corners = tet_local_node_coordinates_from_face(local_boundary[i]);
					break;
				case BoundaryType::QUAD:
					corners = hex_local_node_coordinates_from_face(local_boundary[i]);
					break;
				case BoundaryType::PRISM:
					corners = prism_local_node_coordinates_from_face(local_boundary[i]);
					break;
				case BoundaryType::PYRAMID:
					corners = pyramid_local_node_coordinates_from_face(local_boundary[i]);
					break;
				default:
					return; // no reference element
				}

				double reference_area = (corners.row(1) - corners.row(0)).norm();
				if (corners.cols() == 3)
				{
					const Eigen::RowVector3d e0 = corners.row(1) - corners.row(0);
					const Eigen::RowVector3d e1 = corners.row(2) - corners.row(1);
					reference_area = e0.cross(e1).norm() / (corners.rows() == 3 ? 2 : 1);
				}

				double flat_area = 0;
				for (int n = 0; n < weights.size(); ++n)
					if (global_primitive_ids(n) == local_boundary.global_primitive_id(i))
						flat_area += weights(n);

				// jac_it is the inverse Jacobian, and the normal belongs to a facet with area |det J| |J^-T n|.
				for (int n = 0; n < weights.size(); ++n)
					if (global_primitive_ids(n) == local_boundary.global_primitive_id(i))
						weights(n) *= reference_area / flat_area * (normals.row(n) * jac_it[n]).norm() / std::abs(jac_it[n].determinant());
			}
		}
	} // namespace utils
} // namespace polyfem
