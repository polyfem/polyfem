////////////////////////////////////////////////////////////////////////////////
#include "Refinement.hpp"
#include "Navigation.hpp"
#include <polyfem/mesh/MeshUtils.hpp>
#include "PolygonUtils.hpp"
#include <polyfem/utils/Logger.hpp>

#include <iostream>
#include <vector>
#include <array>
#include <numeric>
////////////////////////////////////////////////////////////////////////////////

using namespace polyfem;

////////////////////////////////////////////////////////////////////////////////

namespace
{

	enum class PatternType
	{
		NOT_PERIODIC,    // Opposite borders do not match
		NOT_SYMMETRIC,   // At least one border is not symmetric along its bisector
		SIMPLE_PERIODIC, // Opposite borders match individually
		DOUBLE_PERIODIC, // All four borders match between each others
	};

	// -----------------------------------------------------------------------------

	// Determine the type of periodicity of the given pattern. This function rely
	// only on the input vertex positions, but does not check if the underlying
	// topology is consistent.
	//
	// @param[in]  V                 #V x 3 matrix of vertex positions
	// @param[in]  F                 #F x 3 matrix of triangle indexes
	// @param[out] border_vertices   List of vertices along each side
	//
	// @return     { Type of periodicity of the pattern. }
	//
	PatternType compute_pattern_type(
		const Eigen::MatrixXd &V, const Eigen::MatrixXi &F,
		std::array<Eigen::VectorXi, 4> &border_vertices)
	{
		Eigen::Vector2d lower = V.colwise().minCoeff().head<2>();
		Eigen::Vector2d upper = V.colwise().maxCoeff().head<2>();

		std::array<Eigen::MatrixXd, 2> border;

		// Compute vertices along the border. Sides are numbered as follows:
		//
		//        2
		//   v3 ----- v2
		//   |        |
		// 3 |        | 1
		//   |        |
		//   v0 ----- v1
		//        0
		// ↑y
		// └─→x
		for (int d = 0; d < 2; ++d)
		{
			std::vector<std::pair<double, int>> low, upp;
			for (int i = 0; i < V.rows(); ++i)
			{
				if (V(i, 1 - d) == lower[1 - d])
				{
					low.emplace_back(V(i, d), i);
				}
				if (V(i, 1 - d) == upper[1 - d])
				{
					upp.emplace_back(V(i, d), i);
				}
			}
			std::sort(low.begin(), low.end());
			std::sort(upp.begin(), upp.end());
			border_vertices[d ? 3 : 0].resize(low.size());
			for (size_t i = 0; i < low.size(); ++i)
			{
				border_vertices[d ? 3 : 0][i] = low[i].second;
			}
			border_vertices[d ? 1 : 2].resize(upp.size());
			for (size_t i = 0; i < upp.size(); ++i)
			{
				border_vertices[d ? 1 : 2][i] = upp[i].second;
			}
		}
		for (int i : {2, 3})
		{
			border_vertices[i].reverseInPlace();
		}

		// Check if borders have the same topology and geometry
		for (int d = 0; d < 2; ++d)
		{
			std::vector<double> low, upp;
			for (int i = 0; i < V.rows(); ++i)
			{
				if (V(i, d) == lower[d])
				{
					low.push_back(V(i, 1 - d));
				}
				if (V(i, d) == upper[d])
				{
					upp.push_back(V(i, 1 - d));
				}
			}
			std::sort(low.begin(), low.end());
			std::sort(upp.begin(), upp.end());
			if (low.size() != upp.size())
			{
				return PatternType::NOT_PERIODIC;
			}
			size_t n = low.size();
			border[d].resize(n, 2);
			for (size_t i = 0; i < n; ++i)
			{
				border[d](i, 0) = low[i];
				border[d](i, 1) = upp[i];
			}
			if (!border[d].col(0).isApprox(border[d].col(1)))
			{
				return PatternType::NOT_PERIODIC;
			}
		}

		// Check if borders are symmetric
		for (int d = 0; d < 2; ++d)
		{
			if (!(border[d].col(0).array() - lower[d]).isApprox(upper[d] - border[d].col(0).array().reverse()))
			{
				return PatternType::NOT_SYMMETRIC;
			}
		}

		// Check if horizontal and vertical borders are matching
		if (border[0].size() == border[1].size())
		{
			if (!border[0].col(0).isApprox(border[1].col(0)))
			{
				logger().warn("Pattern boundaries have the same number of vertices, but their position differ slighly.");
				Eigen::MatrixXd X(border[0].size(), 2);
				X.col(0) = border[0].col(0);
				X.col(1) = border[1].col(0);
			}
			return PatternType::DOUBLE_PERIODIC;
		}
		else
		{
			return PatternType::SIMPLE_PERIODIC;
		}

		return PatternType::SIMPLE_PERIODIC;
	}

	// -----------------------------------------------------------------------------

} // anonymous namespace

////////////////////////////////////////////////////////////////////////////////

bool polyfem::mesh::instantiate_pattern(
	const Eigen::MatrixXd &IV, const Eigen::MatrixXi &IQ,
	const Eigen::MatrixXd &PV, const Eigen::MatrixXi &PF,
	Eigen::MatrixXd &OV, Eigen::MatrixXi &OF, Eigen::VectorXi *SF,
	EvalParametersFunc evalFunc, GetAdjacentLocalEdge getAdjLocalEdge)
{
	// List of vertices along each border (from lv to (lv+1)%4)
	std::array<Eigen::VectorXi, 4> border_vertices;

	auto pattern = compute_pattern_type(PV, PF, border_vertices);
	// auto border = igl::is_border_vertex(IV, IQ);

	// Check input validity
	switch (pattern)
	{
	case PatternType::NOT_PERIODIC:
		logger().error("Pattern not periodic");
		return false;
	case PatternType::NOT_SYMMETRIC:
		logger().error("Pattern not symmetric");
		return false;
	case PatternType::SIMPLE_PERIODIC:
		logger().error("Pattern simple periodic");
		return false;
	case PatternType::DOUBLE_PERIODIC:
		// Not implemented
		break;
	default:
		logger().error("Unknown patter type");
		return false;
	}

	// Normalized coordinates (between 0 and 1 for barycentric coordinates)
	auto lower = PV.colwise().minCoeff();
	auto upper = PV.colwise().maxCoeff();
	Eigen::MatrixXd PVN = (PV.rowwise() - lower).array().rowwise() / (upper - lower).cwiseMax(1e-5).array();

	// If the eval function is undefined, don't do any remapping
	if (!evalFunc)
	{
		evalFunc = [&](const Eigen::MatrixXd &uv, Eigen::MatrixXd &mapped, int q) {
			const auto &u = uv.col(0).array();
			const auto &v = uv.col(1).array();
			Eigen::RowVector3d a = IV.row(IQ(q, 0));
			Eigen::RowVector3d b = IV.row(IQ(q, 1));
			Eigen::RowVector3d c = IV.row(IQ(q, 2));
			Eigen::RowVector3d d = IV.row(IQ(q, 3));
			mapped = ((1 - u) * (1 - v)).matrix() * a + (u * (1 - v)).matrix() * b + (u * v).matrix() * c + ((1 - u) * v).matrix() * d;
		};
	}

	// Mapped uv samples
	Eigen::MatrixXd mapped;

	// Instantiate (duplicating vertices)
	Eigen::MatrixXd P0 = PVN.row(0);
	evalFunc(P0, mapped, 0);
	Eigen::MatrixXd V(IQ.rows() * PV.rows(), mapped.cols());
	Eigen::MatrixXi F(IQ.rows() * PF.rows(), PF.cols());
	if (SF)
	{
		SF->resize(V.rows());
	}

	// Remapped vertex id (after duplicate removal)
	Eigen::VectorXi remap(V.rows());
	remap.setConstant(-1);

	for (int q = 0; q < IQ.rows(); ++q)
	{
		evalFunc(PVN, mapped, q);
		int v0 = (int)PVN.rows() * q;
		V.middleRows(v0, mapped.rows()) = mapped;
		int f0 = (int)PF.rows() * q;
		F.middleRows(f0, PF.rows()) = PF.array() + v0;
		if (SF)
		{
			SF->segment(v0, mapped.rows()).setConstant(q);
		}
	}

	// Stitch the vertices of adjacent quads
	int cnt = 0;
	for (int q1 = 0; q1 < IQ.rows(); ++q1)
	{
		const int v1 = (int)PVN.rows() * q1;
		for (int lv1 = 0; lv1 < 4; ++lv1)
		{
			const auto res = getAdjLocalEdge(q1, lv1);
			const int q2 = std::get<0>(res);
			const int v2 = (int)PVN.rows() * q2;
			const int lv2 = std::get<1>(res);
			const bool rev = std::get<2>(res);
			if (q2 > q1)
			{
				Eigen::VectorXi side1 = border_vertices[lv1].array() + v1;
				Eigen::VectorXi side2 = border_vertices[lv2].array() + v2;
				if (rev)
				{
					side2.reverseInPlace();
				}
				for (int ii = 0; ii < (int)side1.size(); ++ii)
				{
					const int x1 = side1[ii];
					const int x2 = side2[ii];
					if (remap(x1) < 0)
					{
						remap(x1) = cnt++;
					}
					remap(x2) = remap(x1);
				}
			}
		}
	}
	for (int v = 0; v < V.rows(); ++v)
	{
		if (remap(v) < 0)
		{
			remap(v) = cnt++;
		}
	}

	// OV = V;
	// OF = F;
	// return true;

	// Remap vertices according to 'remap'
	int num_remapped = remap.maxCoeff() + 1;
	OV.resize(num_remapped, V.cols());
	for (int v = 0; v < V.rows(); ++v)
	{
		OV.row(remap(v)) = V.row(v);
	}
	for (int f = 0; f < F.rows(); ++f)
	{
		for (int lv = 0; lv < F.cols(); ++lv)
		{
			int ov = F(f, lv);
			int nv = remap(ov);
			F(f, lv) = nv;
		}
	}
	OF = F;
	// Eigen::VectorXi I;
	// igl::remove_unreferenced(V, F, OV, OF, I);

	// Remap tags on vertices
	if (SF)
	{
		Eigen::VectorXi tmp = *SF;
		SF->resize(OV.rows());
		SF->setZero();
		for (int v = 0; v < V.rows(); ++v)
		{
			(*SF)(remap(v)) = tmp(v);
		}
	}

	return true;
}

////////////////////////////////////////////////////////////////////////////////

void polyfem::mesh::Polygons::polar_split(const Eigen::MatrixXd &IV, Eigen::MatrixXd &OV, std::vector<std::vector<int>> &OF, double t)
{
	assert(IV.cols() == 2 || IV.cols() == 3);
	Eigen::RowVector3d bary;
	if (is_star_shaped(IV, bary))
	{
		if (t == 0.0)
		{
			// Special case 1: collapse the remaining polygon into a single vertex
			OV.resize(IV.rows() + 1, IV.cols());
			OV.topRows(IV.rows()) = IV;
			OV.bottomRows(1) = bary.head(IV.cols());
			int n = (int)IV.rows();
			for (int i = 0; i < IV.rows(); ++i)
			{
				OF.push_back({i, (i + 1) % n, n});
			}
		}
		else if (t < 0.0)
		{
			throw std::invalid_argument("Value t should be >= 0.0.");
		}
		else if (t >= 1.0)
		{
			throw std::invalid_argument("Value t >= 1.0 would create degenerate elements.");
		}
		else
		{
			// Create 1-ring around the central point
			OV.resize(2 * IV.rows(), IV.cols());
			OV.topRows(IV.rows()) = IV;
			OV.bottomRows(IV.rows()) = (t * IV).rowwise() + (1.0 - t) * bary.head(IV.cols());
			int n = (int)IV.rows();
			OF.push_back({});
			for (int i = 0; i < IV.rows(); ++i)
			{
				OF.front().push_back(i + n);
				OF.push_back({i, (i + 1) % n, (i + 1) % n + n, i + n});
			}
		}
	}
	else
	{
		throw std::invalid_argument("Non star-shaped input polygon.");
	}
}

// -----------------------------------------------------------------------------

void polyfem::mesh::Polygons::catmul_clark_split(const Eigen::MatrixXd &IV, Eigen::MatrixXd &OV, std::vector<std::vector<int>> &OF)
{
	assert(IV.cols() == 2 || IV.cols() == 3);
	assert(IV.rows() % 2 == 0);
	Eigen::RowVector3d bary;
	if (is_star_shaped(IV, bary))
	{
		// Create 1-ring around the central point
		OV.resize(IV.rows() + 1, IV.cols());
		OV.topRows(IV.rows()) = IV;
		OV.bottomRows(1) = bary.head(IV.cols());
		int n = (int)IV.rows();
		for (int i = 1; i < IV.rows(); i += 2)
		{
			OF.push_back({i, (i + 1) % n, (i + 2) % n, n});
		}
	}
	else
	{
		throw std::invalid_argument("Non star-shaped input polygon.");
	}
}

// -----------------------------------------------------------------------------

void polyfem::mesh::Polygons::no_split(const Eigen::MatrixXd &IV, Eigen::MatrixXd &OV, std::vector<std::vector<int>> &OF)
{
	OV = IV;
	OF.clear();
	OF.push_back({});
	OF.front().resize(IV.rows());
	std::iota(OF.front().begin(), OF.front().end(), 0);
}

////////////////////////////////////////////////////////////////////////////////

void polyfem::mesh::refine_polygonal_mesh(const PolygonMesh &M_in, PolygonMesh &M_out, Polygons::SplitFunction split_func)
{
	using index_t = int;
	using Navigation::Index;

	// Step 0: Clear output mesh, and fill it with M_in's vertices
	assert(&M_in != &M_out);
	M_out = M_in;
	M_out.clear_edges();
	M_out.clear_facets();

	// Step 1: Iterate over facets and refine triangles and quads
	std::vector<int> edge_to_midpoint(M_in.n_edges(), -1);
	for (index_t f = 0; f < M_in.n_facets(); ++f)
	{
		index_t nv = M_in.n_facet_vertices(f);
		assert(nv > 2);
		Index idx = Navigation::get_index_from_face(M_in, f, 0);
		assert(Navigation::switch_vertex(M_in, idx).vertex == M_in.facet_vertex(f, 1));

		// Create mid-edge vertices
		for (index_t lv = 0; lv < M_in.n_facet_vertices(f); ++lv, idx = Navigation::next_around_face(M_in, idx))
		{
			assert(idx.vertex == M_in.facet_vertex(f, lv));
			if (edge_to_midpoint[idx.edge] == -1)
			{
				PolygonMesh::Point coords = 0.5 * (mesh_vertex(M_in, idx.vertex) + mesh_vertex(M_in, Navigation::switch_vertex(M_in, idx).vertex));
				edge_to_midpoint[idx.edge] = mesh_create_vertex(M_out, coords);
				assert(edge_to_midpoint[idx.edge] + 1 == M_out.n_vertices());
			}
		}

		if (/*nv == 3 ||*/ nv == 4)
		{
			// Create mid-face vertex
			index_t vf = mesh_create_vertex(M_out, facet_barycenter(M_in, f));
			assert(vf + 1 == M_out.n_vertices());

			// Create quads
			for (index_t lv = 0; lv < M_in.n_facet_vertices(f); ++lv)
			{
				idx = Navigation::get_index_from_face(M_in, f, lv);
				assert(Navigation::switch_vertex(M_in, idx).vertex == M_in.facet_vertex(f, (lv + 1) % M_in.n_facet_vertices(f)));
				int v1 = idx.vertex;
				int v12 = edge_to_midpoint[idx.edge];
				int v01 = edge_to_midpoint[Navigation::switch_edge(M_in, idx).edge];
				assert(v12 != -1 && v01 != -1);
				M_out.create_polygon({v1, v12, vf, v01});
			}
		}
		else if (nv == 3)
		{
			// Split triangles into 4 triangles (as refine_triangle_mesh does), so
			// mixed meshes keep their triangles; the edge midpoints are shared
			// with the neighbors.
			std::array<index_t, 3> mid;
			for (index_t lv = 0; lv < 3; ++lv)
			{
				idx = Navigation::get_index_from_face(M_in, f, lv);
				const int v1 = idx.vertex;
				const int v12 = edge_to_midpoint[idx.edge];
				const int v01 = edge_to_midpoint[Navigation::switch_edge(M_in, idx).edge];
				assert(v12 != -1 && v01 != -1);
				M_out.create_polygon({v1, v12, v01});
				mid[lv] = v12;
			}
			M_out.create_polygon({mid[0], mid[1], mid[2]});
		}
	}

	// Step 2: Create polygonal faces following vertices around holes
	for (index_t f = 0; f < M_in.n_facets(); ++f)
	{
		if (M_in.n_facet_vertices(f) <= 4)
		{
			continue;
		}
		std::vector<index_t> hole;
		{
			auto idx = Navigation::get_index_from_face(M_in, f, 0);
			for (index_t lv = 0; lv < M_in.n_facet_vertices(f); ++lv)
			{
				hole.push_back(idx.vertex);
				hole.push_back(edge_to_midpoint[idx.edge]);
				idx = Navigation::next_around_face(M_in, idx);
			}
		}

		// Subdivide the hole using polar refinement
		index_t n = hole.size();
		Eigen::MatrixXd P(n, 2), V;
		std::vector<std::vector<int>> F;
		for (index_t k = 0; k < n; ++k)
		{
			PolygonMesh::Point pk = polyfem::mesh::mesh_vertex(M_out, hole[k]);
			P.row(k) << pk[0], pk[1];
		}
		split_func(P, V, F);
		assert(V.rows() >= n);
		std::vector<int> remap(V.rows() - n);
		for (index_t k = n, lk = 0; k < V.rows(); ++k, ++lk)
		{
			PolygonMesh::Point qk = PolygonMesh::Point(V(k, 0), V(k, 1), 0);
			remap[lk] = mesh_create_vertex(M_out, qk);
		}
		for (const auto &poly : F)
		{
			std::vector<index_t> vertices;
			for (int vk : poly)
			{
				if (vk < (int)n)
				{
					vertices.push_back(hole[vk]);
				}
				else
				{
					vertices.push_back(remap[vk - n]);
				}
			}
			M_out.create_polygon(vertices);
		}
	}
}

////////////////////////////////////////////////////////////////////////////////

void polyfem::mesh::refine_triangle_mesh(const PolygonMesh &M_in, PolygonMesh &M_out)
{
	using index_t = int;
	using Navigation::Index;

	// Step 1: Clear output mesh, and fill it with M_in's vertices
	assert(&M_in != &M_out);
	M_out = M_in;
	M_out.clear_edges();
	M_out.clear_facets();

	// Step 2: Iterate over facets and refine triangles
	std::vector<int> edge_to_midpoint(M_in.n_edges(), -1);
	for (index_t f = 0; f < M_in.n_facets(); ++f)
	{
		index_t nv = M_in.n_facet_vertices(f);
		assert(nv == 3);
		Index idx = Navigation::get_index_from_face(M_in, f, 0);
		assert(Navigation::switch_vertex(M_in, idx).vertex == M_in.facet_vertex(f, 1));

		// Create mid-edge vertices
		for (index_t lv = 0; lv < M_in.n_facet_vertices(f); ++lv, idx = Navigation::next_around_face(M_in, idx))
		{
			assert(idx.vertex == M_in.facet_vertex(f, lv));
			if (edge_to_midpoint[idx.edge] == -1)
			{
				PolygonMesh::Point coords = 0.5 * (mesh_vertex(M_in, idx.vertex) + mesh_vertex(M_in, Navigation::switch_vertex(M_in, idx).vertex));
				edge_to_midpoint[idx.edge] = mesh_create_vertex(M_out, coords);
				assert(edge_to_midpoint[idx.edge] + 1 == M_out.n_vertices());
			}
		}

		// Create triangles
		std::array<index_t, 3> e2v;
		for (index_t lv = 0; lv < M_in.n_facet_vertices(f); ++lv)
		{
			idx = Navigation::get_index_from_face(M_in, f, lv);
			assert(Navigation::switch_vertex(M_in, idx).vertex == M_in.facet_vertex(f, (lv + 1) % M_in.n_facet_vertices(f)));
			int v1 = idx.vertex;
			int v12 = edge_to_midpoint[idx.edge];
			int v01 = edge_to_midpoint[Navigation::switch_edge(M_in, idx).edge];
			e2v[lv] = v12;
			assert(v12 != -1 && v01 != -1);
			M_out.create_polygon({v1, v12, v01});
		}
		M_out.create_polygon({e2v[0], e2v[1], e2v[2]});
	}
}
