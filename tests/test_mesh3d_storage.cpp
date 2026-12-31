#include <polyfem/mesh/mesh3D/CMesh3D.hpp>
#include <polyfem/mesh/mesh3D/Mesh3DStorage.hpp>
#include <polyfem/mesh/mesh3D/MeshProcessing3D.hpp>
#include <polyfem/mesh/MeshLoader.hpp>
#include <polyfem/mesh/MeshData.hpp>
#include <polyfem/mesh/MeshReader.hpp>
#include <polyfem/io/ResourceIO.hpp>
#include <polyfem/utils/Logger.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <spdlog/sinks/ostream_sink.h>

#include <algorithm>
#include <cmath>
#include <sstream>

using namespace polyfem;
using namespace polyfem::mesh;

TEST_CASE("jagged arrays store rows contiguously", "[mesh_test][mesh3d_storage]")
{
	JaggedArray<uint32_t> rows;
	CHECK(rows.size() == 0);
	rows.push_back({1, 2, 3});
	rows.push_back_filled(0, 0);
	rows.push_back(std::vector<int>{4, 5});
	REQUIRE(rows.size() == 3);
	CHECK(rows.n_entries() == 5);
	CHECK(rows.row_size(1) == 0);
	CHECK(rows[0].to_vector() == std::vector<uint32_t>{1, 2, 3});
	CHECK(rows[2].to_vector() == std::vector<uint32_t>{4, 5});

	rows[0][1] = 7;
	std::reverse(rows[2].begin(), rows[2].end());
	CHECK(rows[0].to_vector() == std::vector<uint32_t>{1, 7, 3});
	CHECK(rows[2].to_vector() == std::vector<uint32_t>{5, 4});

	JaggedArray<uint32_t> other;
	other.push_back({0, 1});
	rows.append(other, 10);
	REQUIRE(rows.size() == 4);
	CHECK(rows[3].to_vector() == std::vector<uint32_t>{10, 11});

	rows.assign_sizes({2, 0, 1}, 9);
	REQUIRE(rows.size() == 3);
	CHECK(rows[0].to_vector() == std::vector<uint32_t>{9, 9});
	CHECK(rows[1].empty());
	CHECK(rows[2].to_vector() == std::vector<uint32_t>{9});
}

namespace
{
	void check_storage_invariants(Mesh &mesh)
	{
		const Mesh3DStorage &M = dynamic_cast<CMesh3D &>(mesh).mesh_storge();
		REQUIRE(M.n_cells() == mesh.n_cells());
		CHECK(M.memory() > 0);

		const auto sorted = [](const auto &row) { return std::is_sorted(row.begin(), row.end()); };

		// Edges sorted by (min, max).
		for (int e = 0; e < M.n_edges(); ++e)
		{
			CHECK(M.edge_vs[e][0] < M.edge_vs[e][1]);
			if (e > 0)
				CHECK(M.edge_vs[e - 1] < M.edge_vs[e]);
			CHECK(sorted(M.edge_fs[e]));
			CHECK(sorted(M.edge_hs[e]));
		}
		// Face edges aligned with the face vertices; incident cells and slots.
		for (int f = 0; f < M.n_faces(); ++f)
		{
			const auto vs = M.face_vs[f];
			REQUIRE(M.face_es.row_size(f) == vs.size());
			for (int j = 0; j < vs.size(); ++j)
			{
				const auto &ev = M.edge_vs[M.face_es[f][j]];
				const uint32_t a = vs[j], b = vs[(j + 1) % vs.size()];
				CHECK(((ev[0] == a && ev[1] == b) || (ev[0] == b && ev[1] == a)));
			}
			REQUIRE(M.face_hs.row_size(f) >= 1);
			REQUIRE(M.face_hs.row_size(f) <= 2);
			CHECK(bool(M.face_boundary[f]) == (M.face_hs.row_size(f) == 1));
			CHECK(sorted(M.face_hs[f]));
			for (int k = 0; k < M.face_hs.row_size(f); ++k)
			{
				CHECK(M.cell_fs[M.face_hs[f][k]][M.face_hs_slot[f][k]] == f);
				CHECK(M.FH(k, f) == int(M.face_hs[f][k]));
			}
		}
		// Vertex incidence: sorted, and vertex_vs[v][k] is the other end of vertex_es[v][k].
		for (int v = 0; v < M.n_vertices(); ++v)
		{
			CHECK(sorted(M.vertex_es[v]));
			CHECK(sorted(M.vertex_fs[v]));
			CHECK(sorted(M.vertex_hs[v]));
			REQUIRE(M.vertex_vs.row_size(v) == M.vertex_es.row_size(v));
			for (int k = 0; k < M.vertex_es.row_size(v); ++k)
			{
				const auto &ev = M.edge_vs[M.vertex_es[v][k]];
				CHECK(M.vertex_vs[v][k] == (ev[0] == v ? ev[1] : ev[0]));
			}
		}
		// Cells: the faces' vertices, sorted edges, and every vertex knows the cell.
		for (int c = 0; c < M.n_cells(); ++c)
		{
			CHECK(sorted(M.cell_es[c]));
			REQUIRE(M.cell_fs_flag.row_size(c) == M.cell_fs.row_size(c));
			std::vector<uint32_t> face_vertices;
			for (const auto f : M.cell_fs[c])
				face_vertices.insert(face_vertices.end(), M.face_vs[f].begin(), M.face_vs[f].end());
			std::sort(face_vertices.begin(), face_vertices.end());
			face_vertices.erase(std::unique(face_vertices.begin(), face_vertices.end()), face_vertices.end());
			std::vector<uint32_t> cell_vertices = M.cell_vs[c].to_vector();
			std::sort(cell_vertices.begin(), cell_vertices.end());
			CHECK(cell_vertices == face_vertices);
			for (const auto v : M.cell_vs[c])
				CHECK(std::binary_search(M.vertex_hs[v].begin(), M.vertex_hs[v].end(), uint32_t(c)));
		}
	}

	/// Every flag of every cell switches back, and the lookups by vertices find it.
	void check_navigation(const Mesh &mesh)
	{
		const auto &m = dynamic_cast<const Mesh3D &>(mesh);
		for (int c = 0; c < m.n_cells(); ++c)
		{
			CHECK(m.get_index_from_element(c).element == c);
			CHECK(m.n_cell_edges(c) > 0);
			for (int le = 0; le < m.n_cell_edges(c); ++le)
				CHECK(m.cell_edge(c, le) < m.n_edges());
			for (int lf = 0; lf < m.n_cell_faces(c); ++lf)
			{
				const int f = m.cell_face(c, lf);
				for (int lv = 0; lv < m.n_face_vertices(f); ++lv)
				{
					const auto idx = m.get_index_from_element(c, lf, lv);
					REQUIRE(idx.element == c);
					REQUIRE(idx.face == f);
					const auto sv = m.switch_vertex(idx);
					CHECK(m.switch_vertex(sv).vertex == idx.vertex);
					CHECK(sv.edge == idx.edge);
					const auto se = m.switch_edge(idx);
					CHECK(m.switch_edge(se).edge == idx.edge);
					const auto sf = m.switch_face(idx);
					CHECK(sf.edge == idx.edge);
					CHECK(m.switch_face(sf).face == idx.face);
					const auto sc = m.switch_element(idx);
					CHECK((sc.element == -1) == m.is_boundary_face(f));
					if (sc.element >= 0)
						CHECK(m.switch_element(sc).element == c);

					const auto by_edge = m.get_index_from_element_edge(c, idx.vertex, sv.vertex);
					CHECK(by_edge.edge == idx.edge);
					CHECK(by_edge.vertex == idx.vertex);
					// The triangle-face lookup is defined for tets, prisms and
					// pyramids (4 or 5 faces), not for general polyhedra.
					if (m.n_face_vertices(f) == 3 && (m.n_cell_faces(c) == 4 || m.n_cell_faces(c) == 5))
					{
						const auto by_face = m.get_index_from_element_face(c, idx.vertex, sv.vertex, m.switch_vertex(se).vertex);
						CHECK(by_face.face == f);
					}
				}
				if (m.n_face_vertices(f) == 4)
					CHECK(m.quad_area(f) > 0);
			}
		}
		for (int e = 0; e < m.n_edges(); ++e)
		{
			const RowVectorNd bary = (m.point(m.edge_vertex(e, 0)) + m.point(m.edge_vertex(e, 1))) / 2;
			CHECK((m.edge_barycenter(e) - bary).norm() < 1e-12);
			std::vector<int> cells;
			m.get_edge_elements_neighs(e, cells);
			CHECK(!cells.empty());
		}
		for (int v = 0; v < m.n_vertices(); ++v)
		{
			std::vector<int> cells;
			m.get_vertex_elements_neighs(v, cells);
			CHECK(cells.size() == m.vertex_neighs(v).size());
		}
	}
} // namespace

TEST_CASE("3D mesh storage satisfies its documented invariants", "[mesh_test][mesh3d_storage]")
{
	const io::FileSystemIO resources(POLYFEM_DATA_DIR);
	for (const std::string path : {"contact/meshes/3D/simple/sphere/sphere1K.msh", "quad_test/hex.HYBRID", "contact/examples/3D/hex_tet/hexcube.msh", "contact/examples/3D/hex_tet/cube.msh"})
	{
		CAPTURE(path);
		auto mesh = MeshLoader(resources).load_fem(path, false);
		check_storage_invariants(*mesh);
		check_navigation(*mesh);

		// Red refinement (tets) or Catmull-Clark/polar refinement (the others).
		const int n_cells = mesh->n_cells();
		mesh->refine(1, 0.5);
		CHECK(mesh->n_cells() > n_cells);
		check_storage_invariants(*mesh);
		check_navigation(*mesh);
	}
}

TEST_CASE("3D mesh storage of prisms and pyramids", "[mesh_test][mesh3d_storage]")
{
	// A prism and, next to it, a pyramid.
	Eigen::MatrixXd vertices(11, 3);
	vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1,
		3, 0, 0, 4, 0, 0, 4, 1, 0, 3, 1, 0, 3.5, 0.5, 1;
	Eigen::MatrixXi cells(2, 6);
	cells << 0, 1, 2, 3, 4, 5,
		6, 7, 8, 9, 10, -1;
	auto mesh = Mesh::create(MeshData(vertices, cells));
	REQUIRE(mesh->n_cells() == 2);
	CHECK(mesh->is_prism(0));
	CHECK(mesh->is_pyramid(1));
	check_storage_invariants(*mesh);
	check_navigation(*mesh);

	// Out-of-range local ids wrap around.
	const auto &m = dynamic_cast<const Mesh3D &>(*mesh);
	const auto idx = m.get_index_from_element(0, 1, 2);
	const auto wrapped = m.get_index_from_element(2, 1 + m.n_cell_faces(0), 2 + m.n_face_vertices(idx.face));
	CHECK(wrapped.face == idx.face);
	CHECK(wrapped.vertex == idx.vertex);

	// Polar refinement of the non-hex cells.
	mesh->refine(1, 0.5);
	CHECK(mesh->n_cells() > 2);
	check_storage_invariants(*mesh);
	check_navigation(*mesh);
}

TEST_CASE("3D mesh storage of hex grids and hex interfaces", "[mesh_test][mesh3d_storage]")
{
	// A 3 x 3 x 3 grid of hexes: the center one is a regular interior cube.
	const int n = 3;
	Eigen::MatrixXd vertices((n + 1) * (n + 1) * (n + 1), 3);
	const auto vid = [&](int i, int j, int k) { return i + (n + 1) * (j + (n + 1) * k); };
	for (int k = 0; k <= n; ++k)
		for (int j = 0; j <= n; ++j)
			for (int i = 0; i <= n; ++i)
				vertices.row(vid(i, j, k)) << i, j, k;
	Eigen::MatrixXi cells(n * n * n, 8);
	for (int k = 0, c = 0; k < n; ++k)
		for (int j = 0; j < n; ++j)
			for (int i = 0; i < n; ++i, ++c)
				cells.row(c) << vid(i, j, k), vid(i + 1, j, k), vid(i + 1, j + 1, k), vid(i, j + 1, k),
					vid(i, j, k + 1), vid(i + 1, j, k + 1), vid(i + 1, j + 1, k + 1), vid(i, j + 1, k + 1);
	auto grid = Mesh::create(MeshData(vertices, cells));
	check_storage_invariants(*grid);
	check_navigation(*grid);
	CHECK(grid->elements_tag()[13] == ElementType::REGULAR_INTERIOR_CUBE);
	CHECK(grid->is_spline_compatible(13));

	// Pyramids on the top and bottom faces of a hex (every vertex of the hex
	// touches one): the hex is an interface cube. Appending a tet to the grid
	// (another type) gives a hybrid mesh.
	Eigen::MatrixXd hp_vertices(10, 3);
	hp_vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0.5, 0.5, 2, 0.5, 0.5, -1;
	Eigen::MatrixXi hp_cells(3, 8);
	hp_cells << 0, 1, 2, 3, 4, 5, 6, 7,
		4, 5, 6, 7, 8, -1, -1, -1,
		0, 3, 2, 1, 9, -1, -1, -1;
	auto hex_pyramid = Mesh::create(MeshData(hp_vertices, hp_cells));
	CHECK(hex_pyramid->elements_tag()[0] == ElementType::INTERFACE_CUBE);
	CHECK(hex_pyramid->is_pyramid(1));
	CHECK(hex_pyramid->is_pyramid(2));
	check_storage_invariants(*hex_pyramid);

	Eigen::MatrixXd tet_vertices(4, 3);
	tet_vertices << 5, 0, 0, 6, 0, 0, 5, 1, 0, 5, 0, 1;
	Eigen::MatrixXi tet(1, 4);
	tet << 0, 1, 2, 3;
	grid->append(Mesh::create(MeshData(tet_vertices, tet)));
	CHECK(grid->n_cells() == n * n * n + 1);
	CHECK(grid->is_simplex(n * n * n));
	check_storage_invariants(*grid);
	check_navigation(*grid);
}

TEST_CASE("3D mesh storage of an open surface", "[mesh_test][mesh3d_storage]")
{
	// A fan of six triangles around vertex 0: the spokes are interior edges,
	// the rim edges and vertices are on the boundary.
	Mesh3DStorage surface;
	surface.type = MeshType::TRI;
	surface.points.setZero(3, 7);
	const double pi = std::acos(-1.0);
	for (int k = 0; k < 6; ++k)
	{
		surface.points(0, k + 1) = std::cos(k * pi / 3);
		surface.points(1, k + 1) = std::sin(k * pi / 3);
		surface.face_vs.push_back({0u, uint32_t(k + 1), uint32_t(k + 1) % 6 + 1});
	}
	MeshProcessing3D::build_connectivity(surface);
	REQUIRE(surface.n_edges() == 12);
	for (int e = 0; e < surface.n_edges(); ++e)
		CHECK(bool(surface.edge_boundary[e]) == (surface.edge_vs[e][0] != 0));
	CHECK_FALSE(surface.vertex_boundary[0]);
	for (int v = 1; v < 7; ++v)
		CHECK(surface.vertex_boundary[v]);
	for (int v = 0; v < 7; ++v)
		CHECK(surface.vertex_fs.row_size(v) == (v == 0 ? 6 : 2));
}

TEST_CASE("3D mesh storage ignores hex flags on cells that are not hexes", "[mesh_test][mesh3d_storage]")
{
	// Two tets given with an explicit polyhedral topology, the first one
	// wrongly flagged as a hex.
	Eigen::MatrixXd vertices(8, 3);
	vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1,
		3, 0, 0, 4, 0, 0, 3, 1, 0, 3, 0, 1;
	Eigen::MatrixXi tets(2, 4);
	tets << 0, 1, 2, 3, 4, 5, 6, 7;
	const auto tet_mesh = Mesh::create(MeshData(vertices, tets));
	const auto &m = dynamic_cast<const Mesh3D &>(*tet_mesh);

	MeshData data(vertices, tets);
	data.faces.resize(m.n_faces());
	for (int f = 0; f < m.n_faces(); ++f)
		for (int j = 0; j < m.n_face_vertices(f); ++j)
			data.faces[f].push_back(m.face_vertex(f, j));
	data.cell_faces.resize(2);
	data.cell_face_orientations.resize(2);
	data.cell_kernel_points.resize(2, 3);
	for (int c = 0; c < 2; ++c)
	{
		for (int j = 0; j < m.n_cell_faces(c); ++j)
		{
			data.cell_faces[c].push_back(m.cell_face(c, j));
			data.cell_face_orientations[c].push_back(m.cell_face_orientation(c, j));
		}
		data.cell_kernel_points.row(c) = m.kernel(c);
	}
	data.cell_is_hex = {true, false};

	auto mesh = Mesh::create(data);
	REQUIRE(mesh->n_cells() == 2);
	CHECK_FALSE(mesh->is_cube(0));
	CHECK(mesh->is_simplex(0));
	CHECK(mesh->is_simplex(1));
	check_storage_invariants(*mesh);
	check_navigation(*mesh);
}

TEST_CASE("3D mesh storage ignores hex flags on hexahedra that are not cubes", "[mesh_test][mesh3d_storage]")
{
	// A tet with two corners cut off: eight vertices of degree 3 and six
	// faces, like a hex, but the faces are two triangles, two quads and two
	// pentagons. Faces are listed counterclockwise seen from outside.
	Eigen::MatrixXd vertices(8, 3);
	vertices << 0.25, 0, 0, 0, 0.25, 0, 0, 0, 0.25,
		0.75, 0, 0, 0.75, 0.25, 0, 0.75, 0, 0.25,
		0, 1, 0, 0, 0, 1;
	Eigen::MatrixXi cells(1, 8);
	cells << 0, 1, 2, 3, 4, 5, 6, 7;
	MeshData data(vertices, cells);
	data.faces = {{1, 6, 4, 3, 0}, {0, 3, 5, 7, 2}, {2, 7, 6, 1}, {4, 6, 7, 5}, {2, 1, 0}, {3, 4, 5}};
	data.cell_faces = {{0, 1, 2, 3, 4, 5}};
	data.cell_face_orientations = {std::vector<int>(6, 0)};
	data.cell_kernel_points = vertices.colwise().mean();
	data.cell_is_hex = {true};

	auto mesh = Mesh::create(data);
	REQUIRE(mesh->n_cells() == 1);
	CHECK_FALSE(mesh->is_cube(0));
	CHECK(mesh->n_cell_vertices(0) == 8);
	check_storage_invariants(*mesh);
	check_navigation(*mesh);
}

TEST_CASE("hex meshes are oriented so that every hex corner has a positive Jacobian", "[mesh_test][mesh3d_storage]")
{
	// Two hexes stacked along z, each optionally given mirrored (1 <-> 3,
	// 5 <-> 7): preparing the mesh makes the navigation order of both hexes
	// positively oriented (the corner tets of MeshProcessing3D::hex_tetra_table).
	Eigen::MatrixXd vertices(12, 3);
	vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0,
		0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1,
		0, 0, 2, 1, 0, 2, 1, 1, 2, 0, 1, 2;
	const int corners[8][4] = {{0, 3, 4, 1}, {1, 0, 5, 2}, {2, 1, 6, 3}, {3, 2, 7, 0}, {4, 7, 5, 0}, {5, 4, 6, 1}, {6, 5, 7, 2}, {7, 6, 4, 3}};
	for (const int mirrored : {0, 1, 2, 3}) // bit c: hex c is mirrored
	{
		CAPTURE(mirrored);
		Eigen::MatrixXi cells(2, 8);
		cells << 0, 1, 2, 3, 4, 5, 6, 7,
			4, 5, 6, 7, 8, 9, 10, 11;
		for (int c = 0; c < 2; ++c)
			if (mirrored & (1 << c))
			{
				std::swap(cells(c, 1), cells(c, 3));
				std::swap(cells(c, 5), cells(c, 7));
			}
		auto mesh = Mesh::create(MeshData(vertices, cells));
		REQUIRE(mesh->n_cells() == 2);
		const Mesh3DStorage &M = dynamic_cast<CMesh3D &>(*mesh).mesh_storge();
		for (int c = 0; c < 2; ++c)
		{
			CAPTURE(c);
			REQUIRE(mesh->is_cube(c));
			const auto hex = M.cell_vs[c];
			for (const auto &corner : corners)
			{
				Eigen::Matrix3d jacobian;
				for (int k = 0; k < 3; ++k)
					jacobian.col(k) = M.points.col(hex[corner[k + 1]]) - M.points.col(hex[corner[0]]);
				CHECK(jacobian.determinant() > 0);
			}
		}
		check_storage_invariants(*mesh);
		check_navigation(*mesh);
	}
}

namespace
{
	/// Mesh of polyhedra from the vertices of the faces of every cell, listed with the normal outside.
	std::unique_ptr<Mesh> polyhedra(const Eigen::MatrixXd &vertices, const std::vector<std::vector<std::vector<int>>> &cells)
	{
		std::stringstream faces, cell_faces;
		int n_faces = 0;
		for (const auto &cell : cells)
		{
			cell_faces << cell.size();
			for (int i = 0; i < cell.size(); ++i)
				cell_faces << " " << n_faces + i;
			cell_faces << "\n"
					   << cell.size();
			for (const auto &face : cell)
			{
				cell_faces << " 1";
				faces << face.size();
				for (const int v : face)
					faces << " " << v;
				faces << "\n";
				++n_faces;
			}
			cell_faces << "\n";
		}

		std::stringstream input;
		input << vertices.rows() << " " << n_faces << " " << 3 * cells.size() << "\n"
			  << vertices << "\n"
			  << faces.str() << cell_faces.str();
		for (int c = 0; c < cells.size(); ++c)
			input << "0\n";
		return Mesh::create(MeshReader::read_hybrid(input, "test.hybrid"));
	}

	/// Number of faces of the cells whose flag does not tell whether the face is listed with the normal outside.
	int n_wrong_orientations(const Mesh3D &mesh)
	{
		int n_wrong = 0;
		for (int c = 0; c < mesh.n_cells(); ++c)
		{
			const Eigen::RowVector3d center = mesh.cell_barycenter(c);
			for (int lf = 0; lf < mesh.n_cell_faces(c); ++lf)
			{
				const int f = mesh.cell_face(c, lf);
				const Eigen::RowVector3d face_center = mesh.face_barycenter(f);
				Eigen::RowVector3d normal = Eigen::RowVector3d::Zero();
				for (int lv = 0; lv < mesh.n_face_vertices(f); ++lv)
				{
					const Eigen::RowVector3d a = mesh.point(mesh.face_vertex(f, lv)) - face_center;
					const Eigen::RowVector3d b = mesh.point(mesh.face_vertex(f, (lv + 1) % mesh.n_face_vertices(f))) - face_center;
					normal += a.cross(b);
				}
				n_wrong += (normal.dot(face_center - center) > 0) != bool(mesh.cell_face_orientation(c, lf));
			}
		}
		return n_wrong;
	}

	std::vector<std::vector<int>> shift_vertices(std::vector<std::vector<int>> faces, const int offset)
	{
		for (auto &face : faces)
			for (int &v : face)
				v += offset;
		return faces;
	}

	const std::vector<std::vector<int>> octahedron = {{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4}, {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};

	Eigen::MatrixXd octahedron_vertices()
	{
		Eigen::MatrixXd vertices(6, 3);
		vertices << 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1;
		return vertices;
	}
} // namespace

TEST_CASE("the area of a quad does not depend on its first vertex", "[mesh_test][mesh3d_storage]")
{
	// Prism of height 1 over the quad (0,0), (2,0), (2,1), (0,3), which has area 4
	Eigen::MatrixXd vertices(8, 3);
	vertices << 0, 0, 0, 2, 0, 0, 2, 1, 0, 0, 3, 0,
		0, 0, 1, 2, 0, 1, 2, 1, 1, 0, 3, 1;
	for (int first = 0; first < 4; ++first)
	{
		CAPTURE(first);
		Eigen::MatrixXi cell(1, 8);
		for (int i = 0; i < 4; ++i)
		{
			cell(i) = (first + i) % 4;
			cell(4 + i) = 4 + (first + i) % 4;
		}
		const auto mesh = Mesh::create(MeshData(vertices, cell));
		const auto &mesh3d = dynamic_cast<const Mesh3D &>(*mesh);
		double total = 0;
		for (int f = 0; f < mesh3d.n_faces(); ++f)
		{
			if (std::abs(mesh3d.face_barycenter(f)(2) - 0.5) > 0.4)
				CHECK(mesh3d.quad_area(f) == Catch::Approx(4));
			total += mesh3d.quad_area(f);
		}
		CHECK(total == Catch::Approx(2 * 4 + 2 + 1 + 3 + std::sqrt(8)));
	}
}

TEST_CASE("prisms and pyramids are ordered for every list of faces", "[mesh_test][mesh3d_storage]")
{
	Eigen::MatrixXd vertices(6, 3);
	vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1;
	std::vector<std::vector<int>> prism = {{0, 2, 1}, {3, 4, 5}, {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}};

	Eigen::MatrixXd pyramid_vertices(5, 3);
	pyramid_vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0.5, 0.5, 1;
	std::vector<std::vector<int>> pyramid = {{0, 3, 2, 1}, {0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}};

	for (int first = 0; first < 5; ++first)
	{
		CAPTURE(first);
		std::rotate(prism.begin(), prism.begin() + 1, prism.end());
		std::rotate(pyramid.begin(), pyramid.begin() + 1, pyramid.end());

		{
			const auto mesh = polyhedra(vertices, {prism});
			const auto &m = dynamic_cast<const Mesh3D &>(*mesh);
			REQUIRE(m.is_prism(0));
			const auto v = m.get_ordered_vertices_from_prism(0);
			const auto p = [&](const int i) { return Eigen::RowVector3d(m.point(v[i])); };
			CHECK((p(1) - p(0)).cross(p(2) - p(0)).dot(p(3) - p(0)) == Catch::Approx(1));
			// The two triangles have the same order.
			for (int i = 1; i < 3; ++i)
				CHECK((p(3 + i) - p(i) - p(3) + p(0)).norm() < 1e-14);
		}
		{
			const auto mesh = polyhedra(pyramid_vertices, {pyramid});
			const auto &m = dynamic_cast<const Mesh3D &>(*mesh);
			REQUIRE(m.is_pyramid(0));
			const auto v = m.get_ordered_vertices_from_pyramid(0);
			const auto p = [&](const int i) { return Eigen::RowVector3d(m.point(v[i])); };
			CHECK(p(4)(2) == 1); // the apex is last
			CHECK((p(1) - p(0)).cross(p(3) - p(0)).dot(p(4) - p(0)) == Catch::Approx(1));
			CHECK((p(2) - p(1) - p(3) + p(0)).norm() < 1e-14);
		}
	}
}

TEST_CASE("polyhedra with the vertex count of a standard cell stay polyhedra", "[mesh_test][mesh3d_storage]")
{
	const auto mesh = polyhedra(octahedron_vertices(), {octahedron});
	CHECK_FALSE(mesh->is_prism(0));
	CHECK(mesh->is_polytope(0));

	// A square pyramid whose base is split into two triangles has 5 vertices and 6 triangles.
	Eigen::MatrixXd vertices(5, 3);
	vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0.5, 0.5, 1;
	const auto bipyramid = polyhedra(vertices, {{{0, 3, 2}, {0, 2, 1}, {0, 1, 4}, {1, 2, 4}, {2, 3, 4}, {3, 0, 4}}});
	CHECK_FALSE(bipyramid->is_pyramid(0));
	CHECK(bipyramid->is_polytope(0));
}

TEST_CASE("the tag of a hexahedron does not depend on its vertex order", "[mesh_test][mesh3d_storage]")
{
	// A pyramid touches four of the eight vertices, and all of them are on the boundary.
	Eigen::MatrixXd vertices(9, 3);
	vertices << 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 0.5, 0.5, 2;
	for (const std::vector<int> &hex : {std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}, std::vector<int>{7, 6, 5, 4, 3, 2, 1, 0}})
	{
		CAPTURE(hex.front());
		Eigen::MatrixXi cells(2, 8);
		cells << 0, 0, 0, 0, 0, 0, 0, 0,
			4, 5, 6, 7, 8, -1, -1, -1;
		for (int i = 0; i < 8; ++i)
			cells(0, i) = hex[i];
		CHECK(Mesh::create(MeshData(vertices, cells))->elements_tag()[0] == ElementType::INTERFACE_CUBE);
	}
}

TEST_CASE("refined polyhedra are oriented in every connected component", "[mesh_test][mesh3d_storage]")
{
	// Two separate octahedra; the faces of the second one are listed inside out.
	Eigen::MatrixXd vertices(12, 3);
	vertices << octahedron_vertices(), octahedron_vertices().rowwise() + Eigen::RowVector3d(5, 0, 0);
	auto inverted = shift_vertices(octahedron, 6);
	for (auto &face : inverted)
		std::reverse(face.begin(), face.end());

	const auto mesh = polyhedra(vertices, {octahedron, inverted});
	for (int level = 0; level < 2; ++level)
	{
		mesh->refine(1, 0.5);
		CAPTURE(level, mesh->n_cells());
		CHECK(n_wrong_orientations(dynamic_cast<const Mesh3D &>(*mesh)) == 0);
	}
}

TEST_CASE("refinement warns when it changes the cell type", "[mesh_test][mesh3d_storage]")
{
	const auto refine_messages = [](Mesh &mesh) {
		std::ostringstream messages;
		const auto level = logger().level();
		logger().set_level(spdlog::level::warn);
		logger().sinks().push_back(std::make_shared<spdlog::sinks::ostream_sink_mt>(messages));
		mesh.refine(1, 0.5);
		logger().sinks().pop_back();
		logger().set_level(level);
		return messages.str();
	};

	Eigen::MatrixXd vertices(6, 3);
	vertices << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1;
	Eigen::MatrixXi prism(1, 6), tet(1, 4);
	prism << 0, 1, 2, 3, 4, 5;
	tet << 0, 1, 2, 3;
	CHECK(refine_messages(*Mesh::create(MeshData(vertices, prism))).find("hexahedra and polyhedra") != std::string::npos);
	CHECK(refine_messages(*Mesh::create(MeshData(vertices.topRows(4), tet))).empty());
}
