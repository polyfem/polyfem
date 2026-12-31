#include "RefElementSampler.hpp"
#include <polyfem/mesh/MeshUtils.hpp>

#include <polyfem/quadrature/PolyhedronQuadrature.hpp>
#include <polyfem/utils/Logger.hpp>

#include <igl/predicates/ear_clipping.h>

#include <igl/edges.h>
#include <igl/boundary_loop.h>
#include <igl/doublearea.h>
#include <igl/upsample.h>

#ifdef POLYFEM_WITH_TRIANGLE
#include <igl/triangle/triangulate.h>
#endif

#include <algorithm>
#include <cassert>
#include <cmath>

namespace polyfem
{
	using namespace mesh;
	namespace utils
	{

		///
		/// Generate a canonical triangle/quad subdivided from a regular grid
		///
		/// @param[in]  n  			  n grid quads
		/// @param[in]  tri			  is a tri or a quad
		/// @param[out] V             #V x 2 output vertices positions
		/// @param[out] F             #F x 3 output triangle indices
		///
		void regular_2d_grid(const int n, bool tri, Eigen::MatrixXd &V, Eigen::MatrixXi &F)
		{

			V.resize(n * n, 2);
			F.resize((n - 1) * (n - 1) * 2, 3);
			const double delta = 1. / (n - 1.);
			std::vector<int> map(n * n, -1);

			int index = 0;
			for (int i = 0; i < n; ++i)
			{
				for (int j = 0; j < n; ++j)
				{
					if (tri && i + j >= n)
						continue;
					map[i + j * n] = index;
					V.row(index) << i * delta, j * delta;
					++index;
				}
			}

			V.conservativeResize(index, 2);

			std::array<int, 3> tmp;

			index = 0;
			for (int i = 0; i < n - 1; ++i)
			{
				for (int j = 0; j < n - 1; ++j)
				{
					tmp = {{map[i + j * n], map[i + 1 + j * n], map[i + (j + 1) * n]}};
					if (tmp[0] >= 0 && tmp[1] >= 0 && tmp[2] >= 0)
					{
						F.row(index) << tmp[0], tmp[1], tmp[2];
						++index;
					}

					tmp = {{map[i + 1 + j * n], map[i + 1 + (j + 1) * n], map[i + (j + 1) * n]}};
					if (tmp[0] >= 0 && tmp[1] >= 0 && tmp[2] >= 0)
					{
						F.row(index) << tmp[0], tmp[1], tmp[2];
						++index;
					}
				}
			}

			F.conservativeResize(index, 3);
		}

		namespace
		{
			void add_tet(const std::array<int, 4> &tmp, const Eigen::MatrixXd &V, int &index, Eigen::MatrixXi &T)
			{
				if (tmp[0] >= 0 && tmp[1] >= 0 && tmp[2] >= 0 && tmp[3] >= 0)
				{
					const Eigen::Vector3d e0 = V.row(tmp[1]) - V.row(tmp[0]);
					const Eigen::Vector3d e1 = V.row(tmp[2]) - V.row(tmp[0]);
					const Eigen::Vector3d e2 = V.row(tmp[3]) - V.row(tmp[0]);
					double vol = (e0.cross(e1)).dot(e2);
					if (std::abs(vol) < 1e-14)
						return;
					if (vol < 0)
						T.row(index) << tmp[0], tmp[1], tmp[2], tmp[3];
					else
						T.row(index) << tmp[0], tmp[1], tmp[3], tmp[2];
#ifndef NDEBUG
					const Eigen::Vector3d ed0 = V.row(T(index, 1)) - V.row(T(index, 0));
					const Eigen::Vector3d ed1 = V.row(T(index, 2)) - V.row(T(index, 0));
					const Eigen::Vector3d ed2 = V.row(T(index, 3)) - V.row(T(index, 0));
					assert((ed0.cross(ed1)).dot(ed2) < 0);
#endif
					++index;
				}
			}

		} // anonymous namespace

		///
		/// Generate a canonical tet/hex subdivided from a regular grid
		///
		/// @param[in]  n  			  n grid quads
		/// @param[in]  tet			  is a tet
		/// @param[in]  prism			  is a prism
		/// @param[in]  pyramid			  is a pyramid
		/// @param[out] V             #V x 3 output vertices positions
		/// @param[out] F             #F x 3 output triangle indices
		/// @param[out] T             #F x 4 output tet indices
		///
		void regular_3d_grid(const int nn,
							 bool tet,
							 bool prism,
							 bool pyramid,
							 Eigen::MatrixXd &V,
							 Eigen::MatrixXi &F,
							 Eigen::MatrixXi &T)
		{
			const int n = nn;
			const double delta = 1. / (n - 1.);

			if (pyramid)
			{
				T.resize((n - 1) * (n - 1) * (n - 1) * 6, 4);
				V.resize(n * n * (n - 1) + 1, 3);
				std::vector<int> map(n * n * n, -1);

				int index = 0;
				int apex_index = -1;
				for (int i = 0; i < n; ++i)
				{
					for (int j = 0; j < n; ++j)
					{
						for (int k = 0; k < n; ++k)
						{
							const int grid_index = (i + j * n) * n + k;
							if (k == n - 1)
							{
								if (apex_index < 0)
								{
									apex_index = index++;
									V.row(apex_index) << 0, 0, 1;
								}
								map[grid_index] = apex_index;
								continue;
							}

							const double z = k * delta;
							const double scale = 1.0 - z;
							map[grid_index] = index;
							V.row(index) << i * delta * scale, j * delta * scale, z;
							++index;
						}
					}
				}
				V.conservativeResize(index, 3);
				RefElementSampler::avoid_pyramid_apex(V);

				std::array<int, 8> indices;
				std::array<int, 4> tmp;
				index = 0;
				for (int i = 0; i < n - 1; ++i)
				{
					for (int j = 0; j < n - 1; ++j)
					{
						for (int k = 0; k < n - 1; ++k)
						{
							indices = {{(i + j * n) * n + k,
										(i + 1 + j * n) * n + k,
										(i + 1 + (j + 1) * n) * n + k,
										(i + (j + 1) * n) * n + k,

										(i + j * n) * n + k + 1,
										(i + 1 + j * n) * n + k + 1,
										(i + 1 + (j + 1) * n) * n + k + 1,
										(i + (j + 1) * n) * n + k + 1}};

							tmp = {{map[indices[1 - 1]], map[indices[2 - 1]], map[indices[4 - 1]], map[indices[5 - 1]]}};
							add_tet(tmp, V, index, T);

							tmp = {{map[indices[6 - 1]], map[indices[3 - 1]], map[indices[7 - 1]], map[indices[8 - 1]]}};
							add_tet(tmp, V, index, T);

							tmp = {{map[indices[5 - 1]], map[indices[2 - 1]], map[indices[6 - 1]], map[indices[4 - 1]]}};
							add_tet(tmp, V, index, T);

							tmp = {{map[indices[5 - 1]], map[indices[4 - 1]], map[indices[8 - 1]], map[indices[6 - 1]]}};
							add_tet(tmp, V, index, T);

							tmp = {{map[indices[4 - 1]], map[indices[2 - 1]], map[indices[6 - 1]], map[indices[3 - 1]]}};
							add_tet(tmp, V, index, T);

							tmp = {{map[indices[3 - 1]], map[indices[4 - 1]], map[indices[8 - 1]], map[indices[6 - 1]]}};
							add_tet(tmp, V, index, T);
						}
					}
				}

				T.conservativeResize(index, 4);

				F.resize(4 * index, 3);

				F.block(0, 0, index, 1) = T.col(1);
				F.block(0, 1, index, 1) = T.col(0);
				F.block(0, 2, index, 1) = T.col(2);

				F.block(index, 0, index, 1) = T.col(0);
				F.block(index, 1, index, 1) = T.col(1);
				F.block(index, 2, index, 1) = T.col(3);

				F.block(2 * index, 0, index, 1) = T.col(1);
				F.block(2 * index, 1, index, 1) = T.col(2);
				F.block(2 * index, 2, index, 1) = T.col(3);

				F.block(3 * index, 0, index, 1) = T.col(2);
				F.block(3 * index, 1, index, 1) = T.col(0);
				F.block(3 * index, 2, index, 1) = T.col(3);

				return;
			}

			T.resize((n - 1) * (n - 1) * (n - 1) * 6, 4);
			V.resize(n * n * n, 3);
			std::vector<int> map(n * n * n, -1);

			int index = 0;
			for (int i = 0; i < n; ++i)
			{
				for (int j = 0; j < n; ++j)
				{
					for (int k = 0; k < n; ++k)
					{
						if (tet && i + j + k >= n)
							continue;
						if (prism && i + j >= n)
							continue;
						// TODO
						map[(i + j * n) * n + k] = index;
						V.row(index) << i * delta, j * delta, k * delta;
						++index;
					}
				}
			}
			V.conservativeResize(index, 3);

			std::array<int, 8> indices;
			std::array<int, 4> tmp;
			index = 0;
			for (int i = 0; i < n - 1; ++i)
			{
				for (int j = 0; j < n - 1; ++j)
				{
					for (int k = 0; k < n - 1; ++k)
					{
						indices = {{(i + j * n) * n + k,
									(i + 1 + j * n) * n + k,
									(i + 1 + (j + 1) * n) * n + k,
									(i + (j + 1) * n) * n + k,

									(i + j * n) * n + k + 1,
									(i + 1 + j * n) * n + k + 1,
									(i + 1 + (j + 1) * n) * n + k + 1,
									(i + (j + 1) * n) * n + k + 1}};

						tmp = {{map[indices[1 - 1]], map[indices[2 - 1]], map[indices[4 - 1]], map[indices[5 - 1]]}};
						add_tet(tmp, V, index, T);

						tmp = {{map[indices[6 - 1]], map[indices[3 - 1]], map[indices[7 - 1]], map[indices[8 - 1]]}};
						add_tet(tmp, V, index, T);

						tmp = {{map[indices[5 - 1]], map[indices[2 - 1]], map[indices[6 - 1]], map[indices[4 - 1]]}};
						add_tet(tmp, V, index, T);

						tmp = {{map[indices[5 - 1]], map[indices[4 - 1]], map[indices[8 - 1]], map[indices[6 - 1]]}};
						add_tet(tmp, V, index, T);

						tmp = {{map[indices[4 - 1]], map[indices[2 - 1]], map[indices[6 - 1]], map[indices[3 - 1]]}};
						add_tet(tmp, V, index, T);

						tmp = {{map[indices[3 - 1]], map[indices[4 - 1]], map[indices[8 - 1]], map[indices[6 - 1]]}};
						add_tet(tmp, V, index, T);
					}
				}
			}

			T.conservativeResize(index, 4);

			F.resize(4 * index, 3);

			F.block(0, 0, index, 1) = T.col(1);
			F.block(0, 1, index, 1) = T.col(0);
			F.block(0, 2, index, 1) = T.col(2);

			F.block(index, 0, index, 1) = T.col(0);
			F.block(index, 1, index, 1) = T.col(1);
			F.block(index, 2, index, 1) = T.col(3);

			F.block(2 * index, 0, index, 1) = T.col(1);
			F.block(2 * index, 1, index, 1) = T.col(2);
			F.block(2 * index, 2, index, 1) = T.col(3);

			F.block(3 * index, 0, index, 1) = T.col(2);
			F.block(3 * index, 1, index, 1) = T.col(0);
			F.block(3 * index, 2, index, 1) = T.col(3);
		}

		void RefElementSampler::avoid_pyramid_apex(Eigen::MatrixXd &V)
		{
			constexpr double PYRAMID_APEX_EPS = 1e-8;

			assert(V.cols() == 3);
			for (int i = 0; i < V.rows(); ++i)
			{
				if (std::abs(V(i, 2) - 1.0) < PYRAMID_APEX_EPS)
					V(i, 2) = 1.0 - PYRAMID_APEX_EPS;
			}
		}

		void RefElementSampler::init(const bool is_volume, const int n_elements, double target_rel_area)
		{
			is_volume_ = is_volume;

			area_param_ = target_rel_area * n_elements;
#ifndef NDEBUG
			area_param_ *= 10.0;
#endif

			build();
		}

		void RefElementSampler::build()
		{
			using namespace Eigen;

			if (is_volume_)
			{
				// cube
				{
					MatrixXd pts(8, 3);
					pts << 0, 0, 0,
						0, 1, 0,
						1, 1, 0,
						1, 0, 0,

						// 4
						0, 0, 1,
						0, 1, 1,
						1, 1, 1,
						1, 0, 1;

					Eigen::MatrixXi faces(12, 3);
					faces << 1, 2, 0,
						0, 2, 3,

						5, 4, 6,
						4, 7, 6,

						1, 0, 4,
						1, 4, 5,

						2, 1, 5,
						2, 5, 6,

						3, 2, 6,
						3, 6, 7,

						0, 3, 7,
						0, 7, 4;

					regular_3d_grid(std::max(2., round(1. / pow(area_param_, 1. / 3.) + 1) / 2.), false, false, false, cube_points_, cube_faces_, cube_tets_);

					// Extract sampled edges matching the base element edges
					Eigen::MatrixXi edges(12, 2);
					edges << 0, 1,
						1, 2,
						2, 3,
						3, 0,

						4, 5,
						5, 6,
						6, 7,
						7, 4,

						0, 4,
						1, 5,
						2, 6,
						3, 7;
					igl::edges(cube_faces_, cube_edges_);
					extract_parent_edges(cube_points_, cube_edges_, pts, edges, cube_edges_);

					// Same local order as in FEMBasis3d
					cube_corners_.resize(8, 3);
					cube_corners_ << 0, 0, 0,
						1, 0, 0,
						1, 1, 0,
						0, 1, 0,
						0, 0, 1,
						1, 0, 1,
						1, 1, 1,
						0, 1, 1;
				}

				// tet
				{
					MatrixXd pts(4, 3);
					pts << 0, 0, 0,
						1, 0, 0,
						0, 1, 0,
						0, 0, 1;

					Eigen::MatrixXi faces(4, 3);
					faces << 0, 1, 2,

						3, 1, 0,
						2, 1, 3,
						0, 2, 3;

					regular_3d_grid(std::max(2., round(1. / pow(area_param_, 1. / 3.) + 1)), true, false, false, simplex_points_, simplex_faces_, simplex_tets_);

					// Extract sampled edges matching the base element edges
					Eigen::MatrixXi edges;
					igl::edges(faces, edges);
					igl::edges(simplex_faces_, simplex_edges_);
					extract_parent_edges(simplex_points_, simplex_edges_, pts, edges, simplex_edges_);

					// Same local order as in FEMBasis3d
					simplex_corners_.resize(4, 3);
					simplex_corners_ << 0, 0, 0,
						1, 0, 0,
						0, 1, 0,
						0, 0, 1;
				}

				// prism
				{
					MatrixXd pts(6, 3);
					pts << 0, 0, 0,
						0, 1, 0,
						1, 0, 0,
						0, 0, 1,
						0, 1, 1,
						1, 0, 1;

					regular_3d_grid(std::max(2., round(1. / pow(area_param_, 1. / 3.) + 1) / 2.),
									false, true, false, prism_points_, prism_faces_, prism_tets_);

					// Extract sampled edges matching the base element edges
					Eigen::MatrixXi edges(9, 2);
					edges << 0, 1,
						1, 2,
						2, 0,

						3, 4,
						4, 5,
						5, 3,

						0, 3,
						1, 4,
						2, 5;

					igl::edges(prism_faces_, prism_edges_);
					extract_parent_edges(prism_points_, prism_edges_, pts, edges, prism_edges_);

					// Same local order as in FEMBasis3d
					prism_corners_.resize(6, 3);
					prism_corners_ << 0, 0, 0,
						0, 1, 0,
						1, 0, 0,
						0, 0, 1,
						0, 1, 1,
						1, 0, 1;
				}

				// pyramid
				{
					MatrixXd pts(5, 3);
					pts << 0, 0, 0,
						1, 0, 0,
						1, 1, 0,
						0, 1, 0,
						0, 0, 1;

					regular_3d_grid(std::max(2., round(1. / pow(area_param_, 1. / 3.) + 1) / 2.),
									false, false, true, pyramid_points_, pyramid_faces_, pyramid_tets_);

					// Extract sampled edges matching the base element edges
					Eigen::MatrixXi edges(8, 2);
					edges << 0, 1,
						1, 2,
						2, 3,
						3, 0,
						0, 4,
						1, 4,
						2, 4,
						3, 4;

					igl::edges(pyramid_faces_, pyramid_edges_);
					Eigen::MatrixXd edge_pts = pts;
					avoid_pyramid_apex(edge_pts);
					extract_parent_edges(pyramid_points_, pyramid_edges_, edge_pts, edges, pyramid_edges_);

					// Same local order as in FEMBasis3d
					pyramid_corners_.resize(5, 3);
					pyramid_corners_ << 0, 0, 0,
						1, 0, 0,
						1, 1, 0,
						0, 1, 0,
						0, 0, 1;
				}
			}
			else
			{
				{
					MatrixXd pts(4, 2);
					pts << 0, 0,
						0, 1,
						1, 1,
						1, 0;

					MatrixXi E(4, 2);
					E << 0, 1,
						1, 2,
						2, 3,
						3, 0;

					regular_2d_grid(std::max(2., round(1. / sqrt(area_param_) + 1)), false, cube_points_, cube_faces_);

					// Extract sampled edges matching the base element edges
					igl::edges(cube_faces_, cube_edges_);
					extract_parent_edges(cube_points_, cube_edges_, pts, E, cube_edges_);

					// Same local order as in FEMBasis2d
					cube_corners_.resize(4, 2);
					cube_corners_ << 0, 0,
						1, 0,
						1, 1,
						0, 1;
				}
				{
					MatrixXd pts(3, 2);
					pts << 0, 0,
						0, 1,
						1, 0;

					MatrixXi E(3, 2);
					E << 0, 1,
						1, 2,
						2, 0;

					regular_2d_grid(std::max(2., round(1. / sqrt(area_param_) + 1)), true, simplex_points_, simplex_faces_);

					// Extract sampled edges matching the base element edges
					igl::edges(simplex_faces_, simplex_edges_);
					extract_parent_edges(simplex_points_, simplex_edges_, pts, E, simplex_edges_);

					// Same local order as in FEMBasis2d
					simplex_corners_.resize(3, 2);
					simplex_corners_ << 0, 0,
						1, 0,
						0, 1;
				}
			}
		}

		void RefElementSampler::sample_polygon(const Eigen::MatrixXd &poly, Eigen::MatrixXd &pts, Eigen::MatrixXi &faces, Eigen::MatrixXi &edges) const
		{
			// area_param_ is relative to the element, which has any size here.
			double polygon_area = 0;
			for (int i = 0; i < poly.rows(); ++i)
			{
				const Eigen::RowVector2d a = poly.row(i) - poly.row(0), b = poly.row((i + 1) % poly.rows()) - poly.row(0);
				polygon_area += (a(0) * b(1) - a(1) * b(0)) / 2;
			}
			const double max_area = area_param_ * std::abs(polygon_area);

#ifdef POLYFEM_WITH_TRIANGLE
			Eigen::MatrixXi E(poly.rows(), 2);
			const Eigen::MatrixXd H(0, 2);
			// Triangle does not read exponents.
			const std::string flags = fmt::format("Qzqa{:.30f}", max_area);

			for (int i = 0; i < poly.rows(); ++i)
				E.row(i) << i, (i + 1) % poly.rows();

			igl::triangle::triangulate(poly, E, H, flags, pts, faces);
#else

			const Eigen::MatrixXi rt = Eigen::MatrixXi::Zero(poly.rows(), 1);
			faces.resize(0, 0);
			Eigen::VectorXi I;
			Eigen::MatrixXd area;
			igl::predicates::ear_clipping(poly, rt, faces, I);

			igl::doublearea(poly, faces, area);

			// every refinement divides the area by 4, the largest triangle must become small enough
			const double largest_area = area.lpNorm<Eigen::Infinity>() / 2;
			const int n_refs = std::clamp(std::ceil(std::log2(largest_area / max_area) / 2 - 1e-6), 0., 6.);

			Eigen::MatrixXi new_faces;

			igl::upsample(poly, faces, pts, new_faces, n_refs);

			faces = new_faces;
#endif
			std::vector<int> loop;
			igl::default_num_threads(1);
			igl::boundary_loop(faces, loop);
			igl::default_num_threads(0);
			edges.resize(loop.size(), 2);
			for (int i = 0; i < loop.size(); ++i)
				edges.row(i) << loop[i], loop[(i + 1) % loop.size()];
		}

		void RefElementSampler::sample_polyhedron(const Eigen::MatrixXd &vertices, const Eigen::MatrixXi &f, Eigen::MatrixXd &pts, Eigen::MatrixXi &tets, Eigen::MatrixXi &faces) const
		{
			const Eigen::MatrixXd kernel = vertices.colwise().mean();

			polyfem::tertrahedralize_star_shaped_surface(vertices, f, kernel, pts, faces, tets);
		}
	} // namespace utils
} // namespace polyfem
