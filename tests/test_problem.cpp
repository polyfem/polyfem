////////////////////////////////////////////////////////////////////////////////
#include <polyfem/mesh/MeshNodes.hpp>
#include <polyfem/assembler/Problem.hpp>
#include <polyfem/assembler/GenericProblem.hpp>
#include <polyfem/assembler/Laplacian.hpp>
#include <polyfem/assembler/Helmholtz.hpp>
#include <polyfem/assembler/LinearElasticity.hpp>
#include <polyfem/assembler/HookeLinearElasticity.hpp>
#include <polyfem/assembler/SaintVenantElasticity.hpp>
#include <polyfem/assembler/NeoHookeanElasticity.hpp>
#include <polyfem/basis/LagrangeBasis2d.hpp>

#include <polyfem/assembler/AssemblerUtils.hpp>
#include <polyfem/problem/KernelProblem.hpp>
#include <polyfem/problem/NodeProblem.hpp>
#include <polyfem/problem/ProblemFactory.hpp>
#include <polyfem/problem/StokesProblem.hpp>
#include <polyfem/io/MatrixIO.hpp>
#include <polyfem/Common.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
////////////////////////////////////////////////////////////////////////////////

using namespace polyfem;
using namespace polyfem::problem;
using namespace polyfem::assembler;
using namespace polyfem::basis;
using namespace polyfem::mesh;

const double k = 0.2;
const double lambda = 0.375, mu = 0.375;

namespace
{
	const io::ResourceIO &test_resources()
	{
		static const io::FileSystemIO resources(".");
		return resources;
	}

	class GenericTensorProblemAccess : public GenericTensorProblem
	{
	public:
		using GenericTensorProblem::GenericTensorProblem;
		using GenericTensorProblem::has_boundary;
	};

	class GenericScalarProblemAccess : public GenericScalarProblem
	{
	public:
		using GenericScalarProblem::GenericScalarProblem;
		using GenericScalarProblem::has_boundary;
	};

	std::unique_ptr<Mesh> tagged_triangle_mesh()
	{
		Eigen::MatrixXd vertices(3, 2);
		vertices << 0, 0,
			1, 0,
			0, 1;

		Eigen::MatrixXi cells(1, 3);
		cells << 0, 1, 2;

		auto mesh = Mesh::create(MeshData(vertices, cells));

		std::vector<int> boundary_ids(mesh->n_boundary_elements());
		for (int i = 0; i < mesh->n_boundary_elements(); ++i)
			boundary_ids[i] = i + 1;
		mesh->set_boundary_ids(boundary_ids);
		mesh->compute_node_ids([](const size_t node_id, const RowVectorNd &, const bool) {
			return int(node_id) + 1;
		});

		return mesh;
	}

	std::unique_ptr<Mesh> two_body_triangle_mesh()
	{
		Eigen::MatrixXd vertices(4, 2);
		vertices << 0, 0,
			1, 0,
			0, 1,
			1, 1;

		Eigen::MatrixXi cells(2, 3);
		cells << 0, 1, 2,
			1, 3, 2;

		auto mesh = Mesh::create(MeshData(vertices, cells));
		mesh->set_body_ids({5, 8});
		return mesh;
	}
} // namespace

json get_params()
{
	return {
		{"k", k},
		{"lambda", lambda},
		{"mu", mu}};
}

TEST_CASE("generic rhs time dependence classification", "[problem][constant_inputs]")
{
	GenericTensorProblem tensor("tensor");
	CHECK_FALSE(tensor.is_rhs_time_dependent());
	tensor.set_parameters({{"is_time_dependent", true}, {"rhs", {1, 2}}}, test_resources());
	CHECK_FALSE(tensor.is_constant_in_time());
	CHECK_FALSE(tensor.is_rhs_time_dependent());
	tensor.set_parameters({{"rhs", {"t", 2}}}, test_resources());
	CHECK(tensor.is_rhs_time_dependent());
	tensor.set_parameters({{"rhs", {"x", "y"}}}, test_resources());
	CHECK_FALSE(tensor.is_rhs_time_dependent());
	tensor.set_parameters({{"rhs", {3, 4}}}, test_resources());
	CHECK_FALSE(tensor.is_rhs_time_dependent());
	tensor.clear();
	tensor.set_parameters({{"rhs", json::array({{{"fe_space", 0}, {"value", {1, 2}}},
												{{"fe_space", 1}, {"value", {"x+t", 2}}}})}},
						  test_resources());
	CHECK_FALSE(tensor.is_rhs_time_dependent(0));
	CHECK(tensor.is_rhs_time_dependent(1));
	tensor.clear();
	tensor.set_parameters({{"rhs", json::array({{{"id", 5}, {"fe_space", 0}, {"value", {1, 2}}},
												{{"id", 8}, {"fe_space", 1}, {"value", {"t", 2}}}})}},
						  test_resources());
	CHECK_FALSE(tensor.is_rhs_time_dependent(0));
	CHECK(tensor.is_rhs_time_dependent(1));
	CHECK_FALSE(tensor.is_rhs_time_dependent(2)); // No load in this FE space.
	CHECK(tensor.is_rhs_time_dependent());

	GenericScalarProblem scalar("scalar");
	CHECK_FALSE(scalar.is_rhs_time_dependent());
	scalar.set_parameters({{"is_time_dependent", true}, {"rhs", 3}}, test_resources());
	CHECK_FALSE(scalar.is_constant_in_time());
	CHECK_FALSE(scalar.is_rhs_time_dependent());
	scalar.set_parameters({{"rhs", "x+y"}}, test_resources());
	CHECK_FALSE(scalar.is_rhs_time_dependent());
	scalar.set_parameters({{"rhs", "t"}}, test_resources());
	CHECK(scalar.is_rhs_time_dependent());
	scalar.clear();
	scalar.set_parameters({{"rhs", json::array({{{"id", 5}, {"fe_space", 0}, {"value", 3}},
												{{"id", 8}, {"fe_space", 1}, {"value", "x+t"}}})}},
						  test_resources());
	CHECK_FALSE(scalar.is_rhs_time_dependent(0));
	CHECK(scalar.is_rhs_time_dependent(1));
	CHECK_FALSE(scalar.is_rhs_time_dependent(2));
	CHECK(scalar.is_rhs_time_dependent());
}

TEST_CASE("boundary setup separates loads and constrained finite element spaces", "[problem][boundary]")
{
	const auto mesh = tagged_triangle_mesh();
	std::vector<ElementBases> bases;
	std::vector<LocalBoundary> all_boundary;
	std::map<int, InterfaceData> interfaces;
	std::shared_ptr<MeshNodes> mesh_nodes;
	const int n_bases = LagrangeBasis2d::build_bases(
		dynamic_cast<const Mesh2D &>(*mesh), "Laplacian", -1, -1, 2,
		false, false, false, false, false, bases, all_boundary, interfaces, mesh_nodes);
	REQUIRE(n_bases == 6);
	REQUIRE(all_boundary.size() == 1);
	REQUIRE(all_boundary.front().size() == 3);

	GenericTensorProblemAccess problem("GenericTensor");
	problem.set_parameters(
		{{"dirichlet_boundary", {{{"id", 1}, {"fe_space", 7}, {"value", {0, 0}}, {"dimension", {true, false}}, {"interpolation", json::array()}}, {{"id", 1}, {"fe_space", 8}, {"value", 0}, {"interpolation", json::array()}}, {{"id", 3}, {"fe_space", 8}, {"value", 0}, {"interpolation", json::array()}}}},
		 {"neumann_boundary", {{{"id", 2}, {"fe_space", 7}, {"value", {1, 2}}, {"interpolation", json::array()}}}},
		 {"pressure_boundary", {{{"id", 3}, {"value", 1}}}},
		 {"pressure_cavity", {{{"id", 2}, {"value", 1}}, {{"id", 3}, {"value", 1}}}}},
		test_resources());
	std::vector<LocalBoundary> selected;
	std::vector<int> nodes;
	problem.setup_bc(*mesh, BoundaryKind::Dirichlet, 7, bases, all_boundary, selected, nodes, 2);
	REQUIRE(selected.size() == 1);
	CHECK(mesh->get_boundary_id(selected.front().global_primitive_id(0)) == 1);
	REQUIRE(nodes.size() == 3);
	for (const int node : nodes)
		CHECK(node % 2 == 0);
	problem.setup_bc(*mesh, BoundaryKind::Dirichlet, 9, bases, all_boundary, selected, nodes, 2);
	CHECK(selected.empty());
	CHECK(nodes.empty());

	problem.setup_bc(*mesh, BoundaryKind::Neumann, 7, bases, all_boundary, selected, nodes, 2);
	REQUIRE(selected.size() == 1);
	REQUIRE(selected.front().size() == 1);
	CHECK(mesh->get_boundary_id(selected.front().global_primitive_id(0)) == 2);
	CHECK(nodes.empty());
	problem.setup_bc(*mesh, BoundaryKind::NormalAlignedNeumann, 7, all_boundary, selected);
	REQUIRE(selected.size() == 1);
	REQUIRE(selected.front().size() == 1);
	CHECK(mesh->get_boundary_id(selected.front().global_primitive_id(0)) == 3);
	CHECK(nodes.empty());

	std::unordered_map<int, std::vector<LocalBoundary>> cavities;
	problem.setup_bc(*mesh, BoundaryKind::PressureCavity, 7, all_boundary, cavities);
	REQUIRE(cavities.size() == 2);
	REQUIRE(cavities.count(2) == 1);
	REQUIRE(cavities.at(2).size() == 1);
	CHECK(cavities.at(2).front().size() == 1);
	REQUIRE(cavities.count(3) == 1);
	REQUIRE(cavities.at(3).size() == 1);
	CHECK(mesh->get_boundary_id(cavities.at(3).front().global_primitive_id(0)) == 3);

	// The scalar pressure field uses ordinary Dirichlet BCs on its own FE space.
	// Two quadratic edges share one node, giving five unique scalar DOFs.
	problem.setup_bc(*mesh, BoundaryKind::Dirichlet, 8, bases, all_boundary, selected, nodes, 1);
	REQUIRE(selected.size() == 1);
	CHECK(selected.front().size() == 2);
	REQUIRE(nodes.size() == 5);
	CHECK(std::is_sorted(nodes.begin(), nodes.end()));
	CHECK(std::adjacent_find(nodes.begin(), nodes.end()) == nodes.end());
	CHECK(nodes.front() >= 0);
	CHECK(nodes.back() < n_bases);
	CHECK(all_boundary.front().size() == 3);
}

namespace
{
	// Mesh nodes with node n on vertex n, finalized: their tags are the
	// node ids of the mesh.
	std::unique_ptr<mesh::MeshNodes> vertex_nodes(const mesh::Mesh &mesh)
	{
		auto nodes = std::make_unique<mesh::MeshNodes>(mesh, false, true, 0, 0);
		for (int v = 0; v < mesh.n_vertices(); ++v)
			nodes->node_id_from_vertex(v);
		nodes->finalize();
		return nodes;
	}
} // namespace

TEST_CASE("nodal boundary setup gives Dirichlet conditions precedence", "[problem][boundary]")
{
	const auto mesh = tagged_triangle_mesh();
	GenericTensorProblemAccess problem("GenericTensor");
	problem.set_parameters(
		{{"dirichlet_boundary", {{{"id", 1}, {"fe_space", 7}, {"value", {0, 0}}, {"interpolation", json::array()}}}},
		 {"nodal_neumann_boundary", {{{"id", 1}, {"fe_space", 7}, {"value", {1, 2}}, {"interpolation", json::array()}}, {{"id", 2}, {"fe_space", 7}, {"value", {1, 2}}, {"interpolation", json::array()}}}}},
		test_resources());
	std::vector<int> nodes;
	problem.setup_nodal_bc(vertex_nodes(*mesh).get(), BoundaryKind::Dirichlet, 7, 3, nodes);
	CHECK(nodes == std::vector<int>{0});
	problem.setup_nodal_bc(vertex_nodes(*mesh).get(), BoundaryKind::Neumann, 7, 3, nodes);
	CHECK(nodes == std::vector<int>{1});
	problem.setup_nodal_bc(vertex_nodes(*mesh).get(), BoundaryKind::Neumann, 8, 3, nodes);
	CHECK(nodes.empty());
}

TEST_CASE("generic tensor problem selects finite element space data", "[problem]")
{
	GenericTensorProblemAccess problem("GenericTensor");
	json params;
	params["rhs"] = json::array({
		{{"id", -1}, {"fe_space", 0}, {"value", json::array({"x + 1", 2})}},
		{{"fe_space", 1}, {"value", 300}},
	});
	params["dirichlet_boundary"] = json::array({
		{{"id", 1}, {"fe_space", 0}, {"value", json::array({0, 0})}, {"interpolation", json::array()}},
		{{"id", 2}, {"fe_space", 1}, {"value", 300}, {"interpolation", json::array()}},
	});
	problem.set_parameters(params, test_resources());

	Eigen::MatrixXd pts(2, 2);
	pts << 1, 2,
		3, 4;
	Eigen::MatrixXd values;
	Laplacian assembler;

	problem.rhs(assembler, pts, 0, values, 0);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(2, 2)));
	CHECK(values.row(1).isApprox(Eigen::RowVector2d(4, 2)));

	problem.rhs(assembler, pts, 0, values, 1);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 1);
	CHECK(values.array().isApproxToConstant(300));

	CHECK(problem.has_boundary(BoundaryKind::Dirichlet, 1, 0));
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Dirichlet, 1, 1));
	CHECK(problem.has_boundary(BoundaryKind::Dirichlet, 2, 1));
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Dirichlet, 2, 0));
}

TEST_CASE("generic tensor problem selects body rhs data", "[problem]")
{
	const auto mesh = two_body_triangle_mesh();
	GenericTensorProblemAccess problem("GenericTensor");
	json params;
	params["rhs"] = json::array({
		{{"id", 5}, {"value", json::array({"x + t", "2*y"})}},
		{{"id", 8}, {"fe_space", 1}, {"value", json::array({7, 8})}},
	});
	problem.set_parameters(params, test_resources());

	Eigen::MatrixXd pts(2, 2);
	pts << 1, 2,
		3, 4;
	Eigen::MatrixXd values;
	Laplacian assembler;

	problem.rhs(assembler, *mesh, 0, pts, 0.5, values, 0);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(1.5, 4)));
	CHECK(values.row(1).isApprox(Eigen::RowVector2d(3.5, 8)));

	problem.rhs(assembler, *mesh, 1, pts, 0, values, 1);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(7, 8)));
	CHECK(values.row(1).isApprox(Eigen::RowVector2d(7, 8)));

	CHECK_FALSE(problem.is_rhs_zero(0));
	CHECK_FALSE(problem.is_rhs_zero(1));
}

TEST_CASE("generic tensor problem evaluates explicit nodal neumann data by finite element space", "[problem]")
{
	const auto mesh = tagged_triangle_mesh();
	GenericTensorProblemAccess problem("GenericTensor");
	json params;
	params["neumann_boundary"] = json::array({
		{{"id", 1}, {"fe_space", 0}, {"value", json::array({100, 200})}, {"interpolation", json::array()}},
	});
	params["nodal_neumann_boundary"] = json::array({
		{{"id", 2}, {"fe_space", 0}, {"value", json::array({"x + 3", "y + 5"})}, {"interpolation", json::array()}},
		{{"id", 3}, {"fe_space", 1}, {"value", json::array({7, 11})}, {"interpolation", json::array()}},
	});
	problem.set_parameters(params, test_resources());

	CHECK(problem.has_boundary(BoundaryKind::Neumann, 1, 0));
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Neumann, 2, 0));
	CHECK(problem.has_nodal_neumann(0));
	CHECK(problem.has_nodal_neumann(1));
	CHECK_FALSE(problem.has_nodal_neumann(2));

	CHECK_FALSE(problem.is_nodal_neumann_boundary(0, mesh->get_node_id(0), 0));
	const int tagged_node = 1;
	CHECK(problem.is_nodal_neumann_boundary(tagged_node, mesh->get_node_id(tagged_node), 0));
	CHECK_FALSE(problem.is_nodal_neumann_boundary(tagged_node, mesh->get_node_id(tagged_node), 1));

	Eigen::MatrixXd values, normal;
	problem.neumann_nodal_value(*mesh, tagged_node, mesh->get_node_id(tagged_node), mesh->point(tagged_node), normal, 0, values, 0);
	REQUIRE(values.rows() == 1);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(4, 5)));

	problem.neumann_nodal_value(*mesh, 2, mesh->get_node_id(2), mesh->point(2), normal, 0, values, 1);
	REQUIRE(values.rows() == 1);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(7, 11)));
}

TEST_CASE("generic tensor problem evaluates nodal neumann matrix data", "[problem]")
{
	const auto mesh = tagged_triangle_mesh();
	const std::filesystem::path nodal_neumann_path = std::filesystem::temp_directory_path() / "polyfem_tensor_nodal_neumann.txt";
	{
		std::ofstream file(nodal_neumann_path);
		REQUIRE(file.is_open());
		file << "1 12 13\n"
			 << "2 14 15\n";
	}

	GenericTensorProblemAccess problem("GenericTensor");
	json params;
	params["root_path"] = "";
	params["nodal_neumann_boundary"] = json::array({nodal_neumann_path.string()});
	problem.set_parameters(params, test_resources());

	CHECK(problem.has_nodal_neumann(0));
	CHECK(problem.is_nodal_neumann_boundary(1, mesh->get_node_id(1), 0));

	Eigen::MatrixXd values, normal;
	problem.neumann_nodal_value(*mesh, 1, mesh->get_node_id(1), mesh->point(1), normal, 0, values, 0);
	REQUIRE(values.rows() == 1);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(12, 13)));

	problem.neumann_nodal_value(*mesh, 2, mesh->get_node_id(2), mesh->point(2), normal, 0, values, 0);
	REQUIRE(values.rows() == 1);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(14, 15)));

	std::filesystem::remove(nodal_neumann_path);
}

TEST_CASE("generic tensor problem evaluates reference boundary initial and update paths", "[problem]")
{
	auto mesh = tagged_triangle_mesh();
	mesh->set_body_ids({5});

	GenericTensorProblemAccess problem("GenericTensor");
	json params;
	params["is_time_dependent"] = true;
	params["reference"]["solution"] = json::array({"x + t", "y + 2*t"});
	params["reference"]["gradient"] = json::array({"1", "0", "0", "1"});
	params["dirichlet_boundary"] = json::array({
		{{"id", json::array({1, 2})},
		 {"value", json::array({"x + t", "y + 2*t"})},
		 {"dimension", json::array({true, false})},
		 {"interpolation", json::array({json{{"type", "none"}}, json{{"type", "none"}}})}},
	});
	params["neumann_boundary"] = json::array({
		{{"id", 1}, {"value", json::array({"x + 10", "y + 20"})}, {"interpolation", json::array()}},
	});
	params["normal_aligned_neumann_boundary"] = json::array({
		{{"id", 3}, {"value", 4}},
	});
	params["pressure_boundary"] = json::array({
		{{"id", 2}, {"value", "x + t"}},
	});
	params["pressure_cavity"] = json::array({
		{{"id", 9}, {"value", "t + 4"}},
	});
	params["solution"] = json::array({
		{{"id", 5}, {"value", json::array({"x + 1", "y + 2"})}},
	});
	params["velocity"] = json::array({
		{{"id", 5}, {"value", json::array({"x + 3", "y + 4"})}},
	});
	params["acceleration"] = json::array({
		{{"id", 5}, {"value", json::array({"x + 5", "y + 6"})}},
	});
	problem.set_parameters(params, test_resources());

	CHECK(problem.is_time_dependent());
	CHECK_FALSE(problem.is_constant_in_time());
	CHECK(problem.has_exact_sol());
	CHECK(problem.has_boundary(BoundaryKind::Dirichlet, 1, -1));
	CHECK(problem.has_boundary(BoundaryKind::Dirichlet, 2, -1));
	CHECK(problem.has_boundary(BoundaryKind::Neumann, 1, -1));
	CHECK(problem.has_boundary(BoundaryKind::Neumann, 3, -1));
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Neumann, 2, -1));
	CHECK_FALSE(problem.all_dimensions_dirichlet(-1));
	CHECK(problem.is_dimension_dirichet(1, 0, -1));
	CHECK_FALSE(problem.is_dimension_dirichet(1, 1, -1));

	Eigen::MatrixXd pts(2, 2);
	pts << 0.25, 0.5,
		0.75, 0.125;
	Eigen::MatrixXd values;
	problem.exact(pts, 2.0, values);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(2.25, 4.5)));
	CHECK(values.row(1).isApprox(Eigen::RowVector2d(2.75, 4.125)));

	problem.exact_grad(pts, 2.0, values);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 4);
	CHECK(values.row(0).isApprox(Eigen::RowVector4d(1, 0, 0, 1)));

	Eigen::MatrixXi boundary_ids(3, 1);
	boundary_ids << 0, 1, 2;
	problem.dirichlet_bc(*mesh, boundary_ids.topRows(2), Eigen::MatrixXd(), pts, 2.0, values);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(2.25, 4.5)));
	CHECK(values.row(1).isApprox(Eigen::RowVector2d(2.75, 4.125)));

	Eigen::MatrixXd normals(3, 2);
	normals << 1, 0,
		0, 1,
		0.6, 0.8;
	problem.neumann_bc(*mesh, boundary_ids, Eigen::MatrixXd(), pts.colwise().homogeneous(), normals, 1.0, values);
	REQUIRE(values.rows() == 3);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(10.25, 20.5)));
	CHECK(values.row(1).isZero(1e-12));
	CHECK(values.row(2).isApprox(Eigen::RowVector2d(2.4, 3.2)));

	problem.pressure_bc(*mesh, boundary_ids.topRows(2), Eigen::MatrixXd(), pts, normals.topRows(2), 2.0, values);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 1);
	CHECK(values(0, 0) == 0.0);
	CHECK(values(1, 0) == 2.75);
	CHECK(problem.pressure_cavity_bc(9, 3.0) == 7.0);

	Eigen::MatrixXi element_ids(2, 1);
	element_ids << 0, 0;
	problem.initial_solution(*mesh, element_ids, pts, values);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(1.25, 2.5)));
	CHECK(values.row(1).isApprox(Eigen::RowVector2d(1.75, 2.125)));
	problem.initial_velocity(*mesh, element_ids, pts, values);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(3.25, 4.5)));
	problem.initial_acceleration(*mesh, element_ids, pts, values);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(5.25, 6.5)));

	problem.update_pressure_boundary(2, 0, 8.5);
	problem.pressure_bc(*mesh, boundary_ids.topRows(2), Eigen::MatrixXd(), pts, normals.topRows(2), 2.0, values);
	CHECK(values(1, 0) == 8.5);

	Eigen::Vector2d updated_dirichlet;
	updated_dirichlet << 9.0, 10.0;
	problem.update_dirichlet_boundary(1, 0, updated_dirichlet);
	problem.dirichlet_bc(*mesh, boundary_ids.topRows(1), Eigen::MatrixXd(), pts.topRows(1), 2.0, values);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(9.0, 10.0)));
	REQUIRE_THROWS(problem.update_pressure_boundary(99, 0, 1.0));
	REQUIRE_THROWS(problem.update_dirichlet_boundary(99, 0, updated_dirichlet));

	problem.clear();
	CHECK_FALSE(problem.has_exact_sol());
	CHECK_FALSE(problem.is_time_dependent());
	CHECK(problem.might_have_no_dirichlet());
	Laplacian assembler;
	problem.rhs(assembler, pts, 0, values);
	CHECK(values.isZero(1e-12));
}

TEST_CASE("generic tensor problem updates nodal dirichlet matrix data", "[problem]")
{
	const auto mesh = tagged_triangle_mesh();
	const std::filesystem::path nodal_dirichlet_path = std::filesystem::temp_directory_path() / "polyfem_tensor_nodal_dirichlet.txt";
	{
		std::ofstream file(nodal_dirichlet_path);
		REQUIRE(file.is_open());
		file << "1 12 13\n"
			 << "2 14 15\n";
	}

	GenericTensorProblemAccess problem("GenericTensor");
	json params;
	params["root_path"] = "";
	params["dirichlet_boundary"] = json::array({nodal_dirichlet_path.string()});
	problem.set_parameters(params, test_resources());

	CHECK(problem.has_nodal_dirichlet(0));
	CHECK(problem.is_nodal_dirichlet_boundary(1, mesh->get_node_id(1), 0));
	CHECK(problem.is_nodal_dimension_dirichlet(1, mesh->get_node_id(1), 0, 0));

	Eigen::MatrixXd values;
	problem.dirichlet_nodal_value(*mesh, 1, mesh->get_node_id(1), mesh->point(1), 0, values, 0);
	REQUIRE(values.rows() == 1);
	REQUIRE(values.cols() == 2);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(12, 13)));

	Eigen::VectorXi node_map(3);
	node_map << 0, 2, 1;
	problem.update_nodes(node_map);
	problem.dirichlet_nodal_value(*mesh, 2, mesh->get_node_id(2), mesh->point(2), 0, values, 0);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(12, 13)));

	Eigen::VectorXi node_ids(1);
	node_ids << 1;
	Eigen::MatrixXd updated(1, 2);
	updated << 21, 22;
	problem.update_dirichlet_nodes(node_map, node_ids, updated);
	problem.dirichlet_nodal_value(*mesh, 2, mesh->get_node_id(2), mesh->point(2), 0, values, 0);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(21, 22)));

	// Another map converts the nodes of the file, not the converted ones.
	Eigen::VectorXi second_map(3);
	second_map << 2, 1, 0;
	problem.update_nodes(second_map);
	problem.dirichlet_nodal_value(*mesh, 1, mesh->get_node_id(1), mesh->point(1), 0, values, 0);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(21, 22)));
	problem.dirichlet_nodal_value(*mesh, 0, mesh->get_node_id(0), mesh->point(0), 0, values, 0);
	CHECK(values.row(0).isApprox(Eigen::RowVector2d(14, 15)));

	std::filesystem::remove(nodal_dirichlet_path);
}

TEST_CASE("generic scalar problem selects finite element space nodal data", "[problem]")
{
	const auto mesh = tagged_triangle_mesh();
	GenericScalarProblemAccess problem("GenericScalar");
	json params;
	params["rhs"] = json::array({
		{{"id", -1}, {"fe_space", 0}, {"value", "x + y + 1"}},
		{{"fe_space", 1}, {"value", 4}},
	});
	params["dirichlet_boundary"] = json::array({
		{{"id", 1}, {"fe_space", 0}, {"value", "x"}, {"interpolation", json::array()}},
		{{"id", 2}, {"fe_space", 1}, {"value", 8}, {"interpolation", json::array()}},
	});
	params["neumann_boundary"] = json::array({
		{{"id", 1}, {"fe_space", 0}, {"value", 42}, {"interpolation", json::array()}},
	});
	params["nodal_neumann_boundary"] = json::array({
		{{"id", 2}, {"fe_space", 0}, {"value", "x + 2"}, {"interpolation", json::array()}},
		{{"id", 3}, {"fe_space", 1}, {"value", 9}, {"interpolation", json::array()}},
	});
	problem.set_parameters(params, test_resources());

	Eigen::MatrixXd pts(2, 2);
	pts << 0, 0,
		2, 3;
	Eigen::MatrixXd values;
	Laplacian assembler;

	problem.rhs(assembler, pts, 0, values, 0);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 1);
	CHECK(values(0) == 1);
	CHECK(values(1) == 6);

	problem.rhs(assembler, pts, 0, values, 1);
	CHECK(values.array().isApproxToConstant(4));

	CHECK(problem.has_boundary(BoundaryKind::Dirichlet, 1, 0));
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Dirichlet, 1, 1));
	CHECK(problem.has_boundary(BoundaryKind::Neumann, 1, 0));
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Neumann, 2, 0));
	CHECK(problem.has_nodal_neumann(0));
	CHECK(problem.has_nodal_neumann(1));
	CHECK_FALSE(problem.has_nodal_neumann(2));

	CHECK_FALSE(problem.is_nodal_neumann_boundary(0, mesh->get_node_id(0), 0));
	const int tagged_node = 1;
	CHECK(problem.is_nodal_neumann_boundary(tagged_node, mesh->get_node_id(tagged_node), 0));
	CHECK_FALSE(problem.is_nodal_neumann_boundary(tagged_node, mesh->get_node_id(tagged_node), 1));

	Eigen::MatrixXd normal;
	problem.neumann_nodal_value(*mesh, tagged_node, mesh->get_node_id(tagged_node), mesh->point(tagged_node), normal, 0, values, 0);
	REQUIRE(values.rows() == 1);
	REQUIRE(values.cols() == 1);
	CHECK(values(0) == 3);

	problem.neumann_nodal_value(*mesh, 2, mesh->get_node_id(2), mesh->point(2), normal, 0, values, 1);
	REQUIRE(values.rows() == 1);
	REQUIRE(values.cols() == 1);
	CHECK(values(0) == 9);
}

TEST_CASE("generic scalar problem selects body rhs data", "[problem]")
{
	const auto mesh = two_body_triangle_mesh();
	GenericScalarProblemAccess problem("GenericScalar");
	json params;
	params["rhs"] = json::array({
		{{"id", 5}, {"value", "x + y + t"}},
		{{"id", 8}, {"fe_space", 1}, {"value", 4}},
	});
	problem.set_parameters(params, test_resources());

	Eigen::MatrixXd pts(2, 2);
	pts << 0, 1,
		2, 3;
	Eigen::MatrixXd values;
	Laplacian assembler;

	problem.rhs(assembler, *mesh, 0, pts, 0.25, values, 0);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 1);
	CHECK(values(0) == 1.25);
	CHECK(values(1) == 5.25);

	problem.rhs(assembler, *mesh, 1, pts, 0, values, 1);
	REQUIRE(values.rows() == 2);
	REQUIRE(values.cols() == 1);
	CHECK(values.array().isApproxToConstant(4));

	CHECK_FALSE(problem.is_rhs_zero(0));
	CHECK_FALSE(problem.is_rhs_zero(1));
}

TEST_CASE("generic scalar problem evaluates nodal neumann matrix data", "[problem]")
{
	const auto mesh = tagged_triangle_mesh();
	const std::filesystem::path nodal_neumann_path = std::filesystem::temp_directory_path() / "polyfem_scalar_nodal_neumann.txt";
	{
		std::ofstream file(nodal_neumann_path);
		REQUIRE(file.is_open());
		file << "1 12\n"
			 << "2 14\n";
	}

	GenericScalarProblemAccess problem("GenericScalar");
	json params;
	params["root_path"] = "";
	params["nodal_neumann_boundary"] = json::array({nodal_neumann_path.string()});
	problem.set_parameters(params, test_resources());

	CHECK(problem.has_nodal_neumann(0));
	CHECK(problem.is_nodal_neumann_boundary(1, mesh->get_node_id(1), 0));

	Eigen::MatrixXd values, normal;
	problem.neumann_nodal_value(*mesh, 1, mesh->get_node_id(1), mesh->point(1), normal, 0, values, 0);
	REQUIRE(values.rows() == 1);
	REQUIRE(values.cols() == 1);
	CHECK(values(0) == 12);

	problem.neumann_nodal_value(*mesh, 2, mesh->get_node_id(2), mesh->point(2), normal, 0, values, 0);
	REQUIRE(values.rows() == 1);
	REQUIRE(values.cols() == 1);
	CHECK(values(0) == 14);

	std::filesystem::remove(nodal_neumann_path);
}

namespace
{
	json bc(const json &id, const json &value)
	{
		return {{"id", id}, {"value", value}, {"interpolation", json::array()}};
	}

	std::filesystem::path write_nodal_file(const std::string &name, const std::string &content)
	{
		const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
		std::ofstream file(path);
		REQUIRE(file.is_open());
		file << content;
		return path;
	}
} // namespace

TEMPLATE_TEST_CASE("a condition on all sides leaves the interior nodes free", "[problem][boundary]", GenericTensorProblemAccess, GenericScalarProblemAccess)
{
	// Four triangles around the interior vertex 4.
	Eigen::MatrixXd vertices(5, 2);
	vertices << 0, 0, 1, 0, 1, 1, 0, 1, 0.5, 0.5;
	Eigen::MatrixXi cells(4, 3);
	cells << 0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4;
	const auto mesh = Mesh::create(MeshData(vertices, cells));

	const bool scalar = std::is_same_v<TestType, GenericScalarProblemAccess>;
	const json one = scalar ? json(1) : json({1, 1});
	TestType problem("problem");
	std::vector<int> nodes;

	SECTION("with point selections")
	{
		// Vertex 0 has the id 7, the other boundary vertices have no id.
		const bool interior_is_tagged = GENERATE(false, true);
		mesh->compute_node_ids([&](const size_t node, const RowVectorNd &, const bool is_boundary) {
			if (!is_boundary)
				return interior_is_tagged ? 8 : -1;
			return node == 0 ? 7 : std::numeric_limits<int>::max();
		});
		problem.set_parameters({{"dirichlet_boundary", json::array({bc("all", one)})}, {"nodal_neumann_boundary", json::array({bc(7, one), bc(8, one)})}}, test_resources());

		problem.setup_nodal_bc(vertex_nodes(*mesh).get(), BoundaryKind::Dirichlet, -1, 5, nodes);
		CHECK(std::find(nodes.begin(), nodes.end(), 4) == nodes.end());
		// The condition on the sides comes before the point load at a boundary vertex.
		problem.setup_nodal_bc(vertex_nodes(*mesh).get(), BoundaryKind::Neumann, -1, 5, nodes);
		CHECK(nodes == (interior_is_tagged ? std::vector<int>{4} : std::vector<int>{}));
	}

	SECTION("with values from a file")
	{
		const auto path = write_nodal_file("polyfem_all_and_nodal.txt", "2 5 6\n");
		problem.set_parameters({{"dirichlet_boundary", json::array({bc("all", one), path.string()})}}, test_resources());
		problem.setup_nodal_bc(vertex_nodes(*mesh).get(), BoundaryKind::Dirichlet, -1, 5, nodes);
		CHECK(nodes == std::vector<int>{2});
		Eigen::MatrixXd value;
		problem.dirichlet_nodal_value(*mesh, 2, -1, mesh->point(2), 0, value);
		CHECK(value(0) == 5);
		std::filesystem::remove(path);
	}
}

TEMPLATE_TEST_CASE("a file with nodal values does not constrain the id 0", "[problem][boundary]", GenericTensorProblemAccess, GenericScalarProblemAccess)
{
	const auto path = write_nodal_file("polyfem_nodal_only.txt", "2 5 6\n");
	TestType problem("problem");
	problem.set_parameters({{"dirichlet_boundary", json::array({path.string()})}}, test_resources());
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Dirichlet, 0, -1));
	CHECK_FALSE(problem.is_nodal_dirichlet_boundary(1, 0, -1));
	CHECK(problem.is_nodal_dirichlet_boundary(2, 0, -1));
	std::filesystem::remove(path);
}

TEST_CASE("a general rhs applies to the bodies without their own", "[problem]")
{
	const auto mesh = two_body_triangle_mesh(); // bodies 5 and 8
	const bool general_first = GENERATE(true, false);
	const bool general_has_id = GENERATE(true, false);
	CAPTURE(general_first, general_has_id);

	const auto entries = [&](const json &general_value, const json &body_value) {
		json general = {{"fe_space", -1}, {"value", general_value}};
		if (general_has_id)
			general["id"] = -1;
		const json body = {{"id", 8}, {"fe_space", -1}, {"value", body_value}};
		return general_first ? json::array({general, body}) : json::array({body, general});
	};

	const Eigen::MatrixXd pts = Eigen::MatrixXd::Constant(1, 2, 0.5);
	Eigen::MatrixXd values;
	Laplacian assembler;

	GenericTensorProblem tensor("tensor");
	tensor.set_parameters({{"rhs", entries({0, "9.81*(1+t)"}, {0, 0})}}, test_resources());
	tensor.rhs(assembler, *mesh, 0, pts, 0, values);
	CHECK(values.isApprox(Eigen::RowVector2d(0, 9.81)));
	tensor.rhs(assembler, *mesh, 1, pts, 0, values);
	CHECK(values.isZero());
	CHECK_FALSE(tensor.is_rhs_zero());
	CHECK(tensor.is_rhs_time_dependent());

	GenericScalarProblem scalar("scalar");
	scalar.set_parameters({{"rhs", entries("3*(1+t)", 0)}}, test_resources());
	scalar.rhs(assembler, *mesh, 0, pts, 0, values);
	CHECK(values(0) == 3);
	scalar.rhs(assembler, *mesh, 1, pts, 0, values);
	CHECK(values(0) == 0);
	CHECK_FALSE(scalar.is_rhs_zero());
	CHECK(scalar.is_rhs_time_dependent());
}

TEMPLATE_TEST_CASE("boundary ids start at 0 and all selects every side", "[problem][boundary]", GenericTensorProblemAccess, GenericScalarProblemAccess)
{
	const bool scalar = std::is_same_v<TestType, GenericScalarProblemAccess>;
	const json value = scalar ? json(3) : json({3, 4});
	const json pressure = {{"id", 0}, {"value", 1}};

	TestType problem("problem");
	problem.set_parameters(
		{{"dirichlet_boundary", json::array({bc(0, value)})},
		 {"neumann_boundary", json::array({bc(0, value)})},
		 {"pressure_boundary", json::array({pressure})},
		 {"pressure_cavity", json::array({pressure})}},
		test_resources());
	CHECK(problem.has_boundary(BoundaryKind::Dirichlet, 0, -1));
	CHECK(problem.has_boundary(BoundaryKind::Neumann, 0, -1));
	CHECK(problem.has_boundary(BoundaryKind::NormalAlignedNeumann, 0, -1) == !scalar);
	CHECK(problem.has_boundary(BoundaryKind::PressureCavity, 0, -1) == !scalar);
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Dirichlet, 1, -1));
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Dirichlet, -1, -1));
}

TEMPLATE_TEST_CASE("a Neumann condition can apply to all sides", "[problem][boundary]", GenericTensorProblemAccess, GenericScalarProblemAccess)
{
	const bool scalar = std::is_same_v<TestType, GenericScalarProblemAccess>;
	const json value = scalar ? json(3) : json({3, 4});

	const auto mesh = tagged_triangle_mesh();
	TestType problem("problem");
	problem.set_parameters({{"neumann_boundary", json::array({bc("all", value)})}}, test_resources());
	CHECK(problem.has_boundary(BoundaryKind::Neumann, 2, -1));
	CHECK_FALSE(problem.has_boundary(BoundaryKind::Neumann, -1, -1));
	Eigen::MatrixXi side(1, 1);
	side << 1;
	Eigen::MatrixXd values;
	const Eigen::MatrixXd pts = Eigen::MatrixXd::Constant(1, 2, 0.5);
	problem.neumann_bc(*mesh, side, Eigen::MatrixXd(), pts, pts, 0, values);
	CHECK(values(0) == 3);

	// A point load needs a point selection.
	CHECK_THROWS(problem.set_parameters({{"nodal_neumann_boundary", json::array({bc("all", value)})}}, test_resources()));
}

TEMPLATE_TEST_CASE("point loads on the same id can differ between finite element spaces", "[problem][boundary]", GenericTensorProblemAccess, GenericScalarProblemAccess)
{
	const bool scalar = std::is_same_v<TestType, GenericScalarProblemAccess>;
	const auto mesh = tagged_triangle_mesh();
	json loads = json::array({bc(2, scalar ? json(3) : json({3, 4})), bc(2, 5)});
	loads[0]["fe_space"] = 0;
	loads[1]["fe_space"] = 1;

	TestType problem("problem");
	problem.set_parameters({{"nodal_neumann_boundary", loads}}, test_resources());

	Eigen::MatrixXd value;
	for (const int fe_space : {0, 1})
	{
		CAPTURE(fe_space);
		REQUIRE(problem.is_nodal_neumann_boundary(1, 2, fe_space));
		CHECK(problem.has_nodal_neumann(fe_space));
		problem.neumann_nodal_value(*mesh, 1, 2, mesh->point(1), Eigen::MatrixXd(), 0, value, fe_space);
		CHECK(value(0) == (fe_space == 0 ? 3 : 5));
	}
}

TEST_CASE("scalar problems accept values in a list of one entry", "[problem]")
{
	const auto mesh = tagged_triangle_mesh();
	Eigen::MatrixXi side(1, 1);
	side << 0;
	Eigen::MatrixXd pts(1, 2);
	pts << 0.25, 0.5;
	Eigen::MatrixXd values;

	for (const json &value : std::vector<json>{5, json::array({5}), "20*x", json::array({"20*x"})})
	{
		CAPTURE(value);
		GenericScalarProblem problem("scalar");
		problem.set_parameters(
			{{"rhs", value},
			 {"dirichlet_boundary", json::array({bc(1, value)})},
			 {"neumann_boundary", json::array({bc(1, value)})},
			 {"nodal_neumann_boundary", json::array({bc(1, value)})},
			 {"solution", json::array({json{{"id", mesh->get_body_id(0)}, {"value", value}}})}},
			test_resources());
		problem.dirichlet_bc(*mesh, side, Eigen::MatrixXd(), pts, 0, values);
		CHECK(values(0) == 5);
		problem.neumann_bc(*mesh, side, Eigen::MatrixXd(), pts, pts, 0, values);
		CHECK(values(0) == 5);
		problem.neumann_nodal_value(*mesh, 0, 1, pts, pts, 0, values);
		CHECK(values(0) == 5);
		problem.rhs(Laplacian(), pts, 0, values);
		CHECK(values(0) == 5);
		problem.initial_solution(*mesh, side, pts, values);
		CHECK(values(0) == 5);
	}

	GenericScalarProblem several("scalar");
	several.set_parameters({{"dirichlet_boundary", json::array({bc(1, {1, 2})})}}, test_resources());
	CHECK_THROWS(several.dirichlet_bc(*mesh, side, Eigen::MatrixXd(), pts, 0, values));

	// A list of values over time needs one time per value.
	json table = bc(1, {1, 2});
	table["time_reference"] = {0, 0.1};
	GenericScalarProblem problem("scalar");
	problem.set_parameters({{"dirichlet_boundary", json::array({table})}}, test_resources());
	problem.dirichlet_bc(*mesh, side, Eigen::MatrixXd(), pts, 0.1, values);
	CHECK(values(0) == 2);
}

namespace
{
	json with_unit(const double value, const std::string &unit)
	{
		return {{"value", value}, {"unit", unit}};
	}
} // namespace

TEST_CASE("loads and boundary values are converted to the units of the simulation", "[problem][units]")
{
	Units units;
	units.init({{"length", "mm"}, {"mass", "g"}, {"time", "ms"}, {"temperature", "K"}, {"characteristic_length", 1}});
	// 1 m = 1e3 mm, 1 m/s = 1 mm/ms, 1 m/s^2 = 1e-3 mm/ms^2, 1 Pa = 1e-6 g/(mm ms^2), 1 N = 1 g mm/ms^2

	const auto mesh = tagged_triangle_mesh();
	Eigen::MatrixXi side(1, 1), next_side(1, 1);
	side << 0;
	next_side << 1;
	const Eigen::MatrixXd pts = Eigen::MatrixXd::Constant(1, 2, 0.5);
	Eigen::MatrixXd normals(1, 2), values;
	normals << 0, 1;

	for (const std::string formulation : {"LinearElasticity", "NavierStokes"})
	{
		CAPTURE(formulation);
		const bool fluid = formulation == "NavierStokes";
		const auto assembler = AssemblerUtils::make_assembler(formulation);
		const auto problem = [&](const std::string &key, const json &value) {
			GenericTensorProblem res("tensor");
			res.set_parameters({{key, value}}, test_resources());
			res.set_units(*assembler, units);
			return res;
		};

		problem("rhs", {with_unit(9.81, "m/s^2"), 0}).rhs(*assembler, pts, 0, values);
		CHECK(values(0) == Catch::Approx(9.81e-3));
		problem("rhs", json::array({json{{"id", mesh->get_body_id(0)}, {"value", {with_unit(9.81, "m/s^2"), 0}}},
									json{{"id", 77}, {"value", {0, 0}}}}))
			.rhs(*assembler, *mesh, 0, pts, 0, values);
		CHECK(values(0) == Catch::Approx(9.81e-3));

		problem("dirichlet_boundary", json::array({bc(1, {with_unit(2, fluid ? "m/s" : "m"), 0})})).dirichlet_bc(*mesh, side, Eigen::MatrixXd(), pts, 0, values);
		CHECK(values(0) == Catch::Approx(fluid ? 2 : 2e3));
		problem("neumann_boundary", json::array({bc(1, {with_unit(3, "Pa"), 0})})).neumann_bc(*mesh, side, Eigen::MatrixXd(), pts, normals, 0, values);
		CHECK(values(0) == Catch::Approx(3e-6));
		problem("nodal_neumann_boundary", json::array({bc(1, {with_unit(4, "N"), 0})})).neumann_nodal_value(*mesh, 0, 1, pts, normals, 0, values);
		CHECK(values(0) == Catch::Approx(4));
		problem("normal_aligned_neumann_boundary", json::array({json{{"id", 2}, {"value", with_unit(5, "Pa")}}})).neumann_bc(*mesh, next_side, Eigen::MatrixXd(), pts, normals, 0, values);
		CHECK(values(1) == Catch::Approx(5e-6));
		problem("pressure_boundary", json::array({json{{"id", 1}, {"value", with_unit(6, "Pa")}}})).pressure_bc(*mesh, side, Eigen::MatrixXd(), pts, normals, 0, values);
		CHECK(values(0) == Catch::Approx(6e-6));
	}
}

TEST_CASE("updates of boundary values are in the units of the simulation", "[problem][units]")
{
	Units units;
	units.init({{"length", "m"}, {"mass", "kg"}, {"time", "s"}, {"temperature", "K"}, {"characteristic_length", 1}});
	const auto mesh = tagged_triangle_mesh();
	Eigen::MatrixXi side(1, 1);
	side << 0;
	const Eigen::MatrixXd pts = Eigen::MatrixXd::Constant(1, 2, 0.5);
	Eigen::MatrixXd normals(1, 2);
	normals << 0, 1;
	const std::vector<double> times = {0, 0.1, 0.2};

	const auto values = [&](GenericTensorProblem &problem, const double t) {
		Eigen::MatrixXd displacement, pressure;
		problem.dirichlet_bc(*mesh, side, Eigen::MatrixXd(), pts, t, displacement);
		problem.pressure_bc(*mesh, side, Eigen::MatrixXd(), pts, normals, t, pressure);
		return Eigen::RowVector3d(displacement(0), displacement(1), pressure(0));
	};
	const auto make = [&](const json &x, const json &y, const json &pressure, const bool table) {
		json dirichlet = bc(1, {x, y}), load = {{"id", 1}, {"value", pressure}};
		if (table)
			dirichlet["time_reference"] = load["time_reference"] = times;
		GenericTensorProblem problem("tensor");
		problem.set_parameters({{"dirichlet_boundary", json::array({dirichlet})}, {"pressure_boundary", json::array({load})}}, test_resources());
		problem.set_units(*AssemblerUtils::make_assembler("LinearElasticity"), units);
		return problem;
	};
	const auto check_updates = [&](GenericTensorProblem problem) {
		const Eigen::RowVector3d initial(1e-3, 0.5, 2e3);
		for (const double t : times)
			CHECK((values(problem, t) - initial).norm() < 1e-9);
		problem.update_dirichlet_boundary(1, 1, Eigen::Vector2d(0.25, 0.75), times);
		problem.update_pressure_boundary(1, 1, 5, times);
		CHECK((values(problem, 0) - initial).norm() < 1e-9);
		CHECK((values(problem, 0.1) - Eigen::RowVector3d(0.25, 0.75, 5)).norm() < 1e-12);
		CHECK((values(problem, 0.2) - initial).norm() < 1e-9);
	};

	SECTION("constants")
	{
		check_updates(make(with_unit(1, "mm"), 0.5, with_unit(2, "kPa"), false));
	}
	SECTION("a formula without variables")
	{
		check_updates(make({{"value", "2-1"}, {"unit", "mm"}}, 0.5, {{"value", "4/2"}, {"unit", "kPa"}}, false));
	}
	SECTION("one value per time step")
	{
		check_updates(make({{"value", {1, 1, 1}}, {"unit", "mm"}}, {0.5, 0.5, 0.5}, {{"value", {2, 2, 2}}, {"unit", "kPa"}}, true));
	}
	SECTION("without times")
	{
		GenericTensorProblem problem = make(with_unit(1, "mm"), 0.5, with_unit(2, "kPa"), false);
		problem.update_dirichlet_boundary(1, 0, Eigen::Vector2d(0.25, 0.75));
		problem.update_pressure_boundary(1, 0, 5);
		CHECK((values(problem, 0) - Eigen::RowVector3d(0.25, 0.75, 5)).norm() < 1e-12);
	}
}

TEST_CASE("temperatures are converted to the units of the simulation", "[problem][units]")
{
	Units units;
	units.init({{"length", "m"}, {"mass", "kg"}, {"time", "s"}, {"temperature", "mK"}, {"characteristic_length", 1}});
	const auto mesh = tagged_triangle_mesh();
	Eigen::MatrixXi side(1, 1), next_side(1, 1);
	side << 0;
	next_side << 1;
	const Eigen::MatrixXd pts = Eigen::MatrixXd::Constant(1, 2, 0.5);
	Eigen::MatrixXd values;

	GenericScalarProblem temperature("ThermoElasticTemperature");
	temperature.set_parameters(
		{{"dirichlet_boundary", json::array({bc(1, with_unit(2, "K"))})},
		 {"neumann_boundary", json::array({bc(2, with_unit(4, "kW/m^2"))})},
		 {"rhs", with_unit(5, "MW/m^3")},
		 {"solution", json::array({json{{"id", mesh->get_body_id(0)}, {"value", with_unit(3, "K")}}})}},
		test_resources());
	temperature.set_units(Laplacian("conductivity"), units);
	temperature.dirichlet_bc(*mesh, side, Eigen::MatrixXd(), pts, 0, values);
	CHECK(values(0) == Catch::Approx(2000));
	temperature.initial_solution(*mesh, side, pts, values);
	CHECK(values(0) == Catch::Approx(3000));
	temperature.neumann_bc(*mesh, next_side, Eigen::MatrixXd(), pts, pts, 0, values);
	CHECK(values(0) == Catch::Approx(4e3));
	temperature.rhs(Laplacian("conductivity"), pts, 0, values);
	CHECK(values(0) == Catch::Approx(5e6));
}

TEST_CASE("invalid numbers of components are rejected", "[problem]")
{
	const auto set = [](const json &params) {
		GenericTensorProblem problem("tensor");
		problem.set_parameters(params, test_resources());
	};
	CHECK_THROWS(set({{"reference", {{"solution", {1, 2, 3, 4}}}}}));
	CHECK_THROWS(set({{"reference", {{"solution", {1, 2}}, {"gradient", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0}}}}}));

	json two_interpolations = bc(1, {1, 2, 3});
	two_interpolations["interpolation"] = json::array({json{{"type", "linear"}}, json{{"type", "linear"}}});
	CHECK_THROWS(set({{"dirichlet_boundary", json::array({two_interpolations})}}));
	CHECK_THROWS(set({{"neumann_boundary", json::array({two_interpolations})}}));
	CHECK_THROWS(set({{"nodal_neumann_boundary", json::array({two_interpolations})}}));

	GenericScalarProblem scalar("scalar");
	CHECK_THROWS(scalar.set_parameters({{"reference", {{"solution", 1}, {"gradient", {0, 0, 0, 0}}}}}, test_resources()));

	// In mixed problems, the same list has vectors for one space and numbers for the other.
	json vector = bc(1, {1, 2, 3}), number = bc(2, json::array({1}));
	vector["fe_space"] = 0;
	number["fe_space"] = 1;
	for (const std::string key : {"dirichlet_boundary", "neumann_boundary", "nodal_neumann_boundary"})
	{
		CAPTURE(key);
		GenericScalarProblem temperature("scalar");
		temperature.set_parameters({{key, json::array({vector, number})}}, test_resources());
		CHECK_NOTHROW(temperature.check_components(1, 1));
		CHECK_THROWS(temperature.check_components(1, 0));
		GenericTensorProblem displacement("tensor");
		displacement.set_parameters({{key, json::array({vector, number})}}, test_resources());
		CHECK_NOTHROW(displacement.check_components(3, 0));
		CHECK_THROWS(displacement.check_components(3, 1));
	}
}

TEST_CASE("components of a boundary cannot get lost in a second entry", "[problem][boundary]")
{
	const auto set = [](const std::string &key, const json &value) {
		GenericTensorProblem problem("tensor");
		problem.set_parameters({{key, value}}, test_resources());
	};
	json first = bc(1, {1, 0}), second = bc(1, {0, 2});
	first["dimension"] = {true, false};
	second["dimension"] = {false, true};
	CHECK_THROWS(set("dirichlet_boundary", json::array({first, second})));

	// Entries for different finite element spaces are independent.
	first["fe_space"] = 0;
	second["fe_space"] = 1;
	CHECK_NOTHROW(set("dirichlet_boundary", json::array({first, second})));

	const json cavity = {{"id", 1}, {"value", 1}}, other = {{"id", 1}, {"value", 2}};
	CHECK_THROWS(set("pressure_cavity", json::array({cavity, other})));
}

TEST_CASE("updates of unknown boundaries and time steps throw an exception", "[problem]")
{
	GenericTensorProblem problem("tensor");
	json table = bc(1, json::array({json::array({1, 2}), json::array({3, 4})}));
	table["time_reference"] = {0, 0.1};
	const json pressure = {{"id", 1}, {"value", {1, 2}}, {"time_reference", {0, 0.1}}};
	problem.set_parameters({{"dirichlet_boundary", json::array({table})}, {"pressure_boundary", json::array({pressure})}}, test_resources());

	const Eigen::VectorXd value = Eigen::Vector2d(5, 6);
	CHECK_NOTHROW(problem.update_dirichlet_boundary(1, 1, value));
	CHECK_NOTHROW(problem.update_pressure_boundary(1, 1, 5));
	CHECK_THROWS_AS(problem.update_dirichlet_boundary(99, 0, value), std::exception);
	CHECK_THROWS_AS(problem.update_pressure_boundary(99, 0, 5), std::exception);
	CHECK_THROWS_AS(problem.update_dirichlet_boundary(1, 2, value), std::exception);
	CHECK_THROWS_AS(problem.update_pressure_boundary(1, 2, 5), std::exception);
}

TEST_CASE("the update of one time step keeps the values of the other steps", "[problem]")
{
	const auto mesh = tagged_triangle_mesh();
	const auto times = json::array({0, 0.1, 0.2});
	const auto setup = [&](GenericTensorProblem &problem, const json &x, const json &y, const json &pressure) {
		json displacement = bc(1, json::array({x, y})), load = {{"id", 1}, {"value", pressure}};
		displacement["time_reference"] = load["time_reference"] = times;
		problem.set_parameters({{"is_time_dependent", true}, {"dirichlet_boundary", json::array({displacement})}, {"pressure_boundary", json::array({load})}}, test_resources());
	};
	// The displacement and the pressure at the three times
	const auto values = [&](const GenericTensorProblem &problem) {
		Eigen::MatrixXi ids = Eigen::MatrixXi::Zero(1, 1);
		while (mesh->get_boundary_id(ids(0)) != 1)
			++ids(0);
		const Eigen::MatrixXd point = Eigen::MatrixXd::Zero(1, 2);
		Eigen::MatrixXd result(3, 3), value;
		for (int i = 0; i < 3; ++i)
		{
			problem.dirichlet_bc(*mesh, ids, Eigen::MatrixXd(), point, times[i], value);
			result.row(i).head(2) = value;
			problem.pressure_bc(*mesh, ids, Eigen::MatrixXd(), point, point, times[i], value);
			result(i, 2) = value(0);
		}
		return result;
	};

	GenericTensorProblem numbers("numbers");
	setup(numbers, {1, 2, 3}, {4, 5, 6}, {7, 8, 9});
	numbers.update_dirichlet_boundary(1, 1, Eigen::Vector2d(-2, -5));
	numbers.update_pressure_boundary(1, 2, -9);
	Eigen::MatrixXd expected(3, 3);
	expected << 1, 4, 7, -2, -5, 8, 3, 6, -9;
	CHECK(values(numbers).isApprox(expected));

	GenericTensorProblem expressions("expressions");
	setup(expressions, {"t", "2*t", "3*t"}, {"1+t", "2+t", "3+t"}, {"1", "10*t", "20*t"});
	CHECK_THROWS_AS(expressions.update_dirichlet_boundary(1, 1, Eigen::Vector2d(-2, -5)), std::exception);
	CHECK_THROWS_AS(expressions.update_pressure_boundary(1, 2, -9), std::exception);
	expected << 0, 1, 1, 0.2, 2.1, 1, 0.6, 3.2, 4;
	CHECK(values(expressions).isApprox(expected));
}

TEST_CASE("nodal values follow the last reordering and update", "[problem]")
{
	const auto mesh = tagged_triangle_mesh();
	// A component that is not a number is free.
	Eigen::MatrixXd rows(3, 3);
	rows << 0, 1, 2, 2, 5, std::numeric_limits<double>::quiet_NaN(), 1, 3, 4;
	const auto path = std::filesystem::temp_directory_path() / "polyfem_nodal_lookup.bin";
	REQUIRE(io::write_matrix(path.string(), rows));
	GenericTensorProblem problem("tensor");
	problem.set_parameters({{"dirichlet_boundary", json::array({path.string()})}, {"nodal_neumann_boundary", json::array({path.string()})}}, test_resources());

	Eigen::VectorXi order(3);
	order << 1, 0, 2;
	problem.update_nodes(order);
	const auto value = [&](const int node) {
		Eigen::MatrixXd res;
		problem.dirichlet_nodal_value(*mesh, node, -1, mesh->point(node), 0, res);
		return Eigen::RowVector2d(res);
	};
	CHECK(value(0) == Eigen::RowVector2d(3, 4));
	CHECK(value(1) == Eigen::RowVector2d(1, 2));
	CHECK_FALSE(problem.all_dimensions_dirichlet(-1));
	CHECK(problem.is_nodal_dimension_dirichlet(0, -1, 1, -1));
	CHECK_FALSE(problem.is_nodal_dimension_dirichlet(2, -1, 1, -1));
	Eigen::MatrixXd load;
	problem.neumann_nodal_value(*mesh, 0, -1, mesh->point(0), Eigen::MatrixXd(), 0, load);
	CHECK(Eigen::RowVector2d(load) == Eigen::RowVector2d(3, 4));

	// The update fixes the free component, so all given components are constrained.
	problem.update_dirichlet_nodes(order, Eigen::VectorXi::Constant(1, 2), Eigen::RowVector2d(7, 8));
	CHECK(value(2) == Eigen::RowVector2d(7, 8));
	CHECK(problem.all_dimensions_dirichlet(-1));
	std::filesystem::remove(path);
}

TEMPLATE_TEST_CASE("a cleared problem is empty", "[problem]", GenericTensorProblem, GenericScalarProblem)
{
	const auto mesh = tagged_triangle_mesh();
	const bool is_scalar = std::is_same_v<TestType, GenericScalarProblem>;
	const json value = is_scalar ? json(5) : json{5, 5};
	TestType problem("problem");
	json params = {
		{"is_time_dependent", true},
		{"rhs", value},
		{"reference", {{"solution", value}, {"gradient", is_scalar ? json{0, 0} : json{0, 0, 0, 0}}}},
		{"dirichlet_boundary", json::array({bc(1, value)})},
		{"neumann_boundary", json::array({bc(2, value)})}};
	for (const std::string key : {"solution", "velocity", "acceleration"})
		params[key] = json::array({bc(mesh->get_body_id(0), value)});
	problem.set_parameters(params, test_resources());

	const Eigen::MatrixXi element = Eigen::MatrixXi::Zero(1, 1);
	const Eigen::MatrixXd pt = Eigen::MatrixXd::Constant(1, 2, 0.25);
	Eigen::MatrixXd values;
	problem.initial_solution(*mesh, element, pt, values);
	REQUIRE(values.minCoeff() == 5);

	problem.clear();
	problem.initial_solution(*mesh, element, pt, values);
	CHECK(values.norm() == 0);
	problem.initial_velocity(*mesh, element, pt, values);
	CHECK(values.norm() == 0);
	problem.initial_acceleration(*mesh, element, pt, values);
	CHECK(values.norm() == 0);
	CHECK(problem.is_rhs_zero());
	CHECK_FALSE(problem.has_exact_sol());
	CHECK_FALSE(problem.is_time_dependent());
	Eigen::MatrixXd gradient = Eigen::MatrixXd::Ones(1, is_scalar ? 2 : 4);
	problem.exact_grad(pt, 0, gradient);
	CHECK(gradient.norm() == 0);
}

TEST_CASE("a reference solution without a gradient gives defined gradients", "[problem]")
{
	// exact_grad keeps the memory of a matrix with the right size.
	const Eigen::MatrixXd pts = Eigen::MatrixXd::Constant(2, 2, 0.5);
	Eigen::MatrixXd grad = Eigen::MatrixXd::Constant(2, 2, 1e10);
	GenericScalarProblem scalar("scalar");
	scalar.set_parameters({{"reference", {{"solution", "x"}}}}, test_resources());
	scalar.exact_grad(pts, 0, grad);
	CHECK(grad == Eigen::MatrixXd::Zero(2, 2));

	grad = Eigen::MatrixXd::Constant(2, 4, 1e10);
	GenericTensorProblem tensor("tensor");
	tensor.set_parameters({{"reference", {{"solution", {"x", "y"}}}}}, test_resources());
	tensor.exact_grad(pts, 0, grad);
	CHECK(grad == Eigen::MatrixXd::Zero(2, 4));
}

TEST_CASE("gradients of the preset problems match finite differences of their solutions", "[problem]")
{
	const int dim = GENERATE(2, 3);
	const double t = 0.3, h = 1e-5;
	Eigen::MatrixXd pts(2, 3);
	pts << 0.3, 0.45, 0.2,
		0.65, 0.4, 0.75;
	pts.conservativeResize(2, dim);

	for (const std::string &name : ProblemFactory::factory().get_problem_names())
	{
		const auto problem = ProblemFactory::factory().get_problem(name);
		if (!problem->has_exact_sol())
			continue;
		CAPTURE(name, dim);
		problem->set_parameters({{"viscosity", 0.02}, {"formulation", "LinearElasticity"}}, test_resources());

		const int n_values = problem->is_scalar() ? 1 : dim;
		Eigen::MatrixXd grad = Eigen::MatrixXd::Constant(2, n_values * dim, 1e10), plus, minus;
		problem->exact_grad(pts, t, grad);
		REQUIRE(grad.rows() == 2);
		REQUIRE(grad.cols() == n_values * dim);
		for (int d = 0; d < dim; ++d)
		{
			Eigen::MatrixXd shift = Eigen::MatrixXd::Zero(2, dim);
			shift.col(d).setConstant(h);
			problem->exact(pts + shift, t, plus);
			problem->exact(pts - shift, t, minus);
			const Eigen::MatrixXd fd = (plus - minus) / (2 * h);
			REQUIRE(fd.cols() == n_values);
			for (int c = 0; c < n_values; ++c)
			{
				CAPTURE(d, c);
				for (int i = 0; i < fd.rows(); ++i)
					CHECK(grad(i, c * dim + d) == Catch::Approx(fd(i, c)).epsilon(1e-6).margin(1e-6));
			}
		}
	}
}

TEST_CASE("right-hand sides of the preset problems match finite differences of their solutions", "[problem]")
{
	const int dim = GENERATE(2, 3);
	const double t = 0.3, h = 1e-5, E = 7, nu = 0.3;
	const double lambda = E * nu / ((1 + nu) * (1 - (dim - 1) * nu)), mu = E / (2 * (1 + nu));
	Eigen::MatrixXd pts(2, 3);
	pts << 0.3, 0.45, 0.2,
		0.65, 0.4, 0.75;
	pts.conservativeResize(2, dim);

	Laplacian laplacian;
	LinearElasticity elasticity;
	for (Assembler *assembler : std::initializer_list<Assembler *>{&laplacian, &elasticity})
	{
		const int size = assembler == &laplacian ? 1 : dim;
		assembler->set_size(size);
		assembler->add_multimaterial(0, {{"E", E}, {"nu", nu}, {"rho", 1}}, Units(), test_resources());
	}

	for (const std::string &name : ProblemFactory::factory().get_problem_names())
	{
		const auto problem = ProblemFactory::factory().get_problem(name);
		const bool elastic = name.find("lastic") != std::string::npos;
		// The bilaplacian and the fluid presets belong to other equations.
		if (!problem->has_exact_sol() || (!problem->is_scalar() && !elastic) || name == "BilaplacianProblemWithSolution")
			continue;
		CAPTURE(name, dim);
		problem->set_parameters({{"formulation", "LinearElasticity"}, {"E", E}, {"nu", nu}}, test_resources());

		const int size = problem->is_scalar() ? 1 : dim;
		// Divergence of the gradient or of the stress, minus the time derivative.
		Eigen::MatrixXd expected = Eigen::MatrixXd::Zero(2, size);
		if (problem->is_scalar() && problem->is_time_dependent())
		{
			Eigen::MatrixXd plus, minus;
			problem->exact(pts, t + h, plus);
			problem->exact(pts, t - h, minus);
			expected = (minus - plus) / (2 * h);
		}
		for (int d = 0; d < dim; ++d)
		{
			Eigen::MatrixXd shift = Eigen::MatrixXd::Zero(2, dim);
			shift.col(d).setConstant(h);
			Eigen::MatrixXd plus, minus;
			problem->exact_grad(pts + shift, t, plus);
			problem->exact_grad(pts - shift, t, minus);
			const Eigen::MatrixXd derivative = (plus - minus) / (2 * h);
			for (int i = 0; i < 2; ++i)
			{
				const Eigen::MatrixXd g = derivative.row(i).reshaped(dim, size).transpose();
				if (size == 1)
					expected(i, 0) += g(0, d);
				else
					expected.row(i) += (mu * (g + g.transpose()) + lambda * g.trace() * Eigen::MatrixXd::Identity(dim, dim)).col(d).transpose();
			}
		}

		Eigen::MatrixXd rhs;
		problem->rhs(size == 1 ? static_cast<const Assembler &>(laplacian) : elasticity, pts, t, rhs);
		REQUIRE(rhs.rows() == 2);
		REQUIRE(rhs.cols() == size);
		CAPTURE(rhs, expected);
		CHECK((rhs - expected).norm() < 1e-5 * std::max(1., expected.norm()));
	}
}

TEST_CASE("unknown preset problems are rejected", "[problem]")
{
	CHECK_THROWS(ProblemFactory::factory().get_problem("Frank"));
}

TEST_CASE("the function of TestProblem is not its type", "[problem]")
{
	Eigen::MatrixXd pts(1, 2);
	pts << 0.3, 0.4;
	const auto exact = [&](const json &params) {
		const auto problem = ProblemFactory::factory().get_problem("TestProblem");
		problem->set_parameters(params, test_resources());
		Eigen::MatrixXd values;
		problem->exact(pts, 0, values);
		return values(0);
	};

	// r^a sin(a theta), a = pi / omega, at r = 0.5 and theta = atan(4/3)
	const double omega = 7 * M_PI / 4, a = M_PI / omega;
	CHECK(exact({{"type", "TestProblem"}}) == Catch::Approx(std::pow(0.5, a) * std::sin(a * std::atan2(0.4, 0.3))));
	CHECK(exact({{"type", "TestProblem"}, {"function", "peak"}, {"x_c", 0.3}, {"y_c", 0.3}, {"alpha", 2}}) == Catch::Approx(std::exp(-2 * 0.01)));
	CHECK_THROWS(exact({{"type", "TestProblem"}, {"function", "missing"}}));
}

TEST_CASE("the kernel problem reads its parameters", "[problem]")
{
	const Laplacian assembler;
	Eigen::MatrixXd pts(1, 2), values;
	pts << 0.3, 0.4;

	// The values that the input file gets if only the type is set.
	const json defaults = {{"type", "Kernel"}, {"n_kernels", 0}, {"kernel_distance", 0}, {"kernel_weights", ""}};
	KernelProblem problem("Kernel", assembler);
	DiffScalarBase::setVariableCount(9); // as an assembly on the same thread does
	problem.exact(pts, 1, values);
	const double expected = values(0);
	REQUIRE_NOTHROW(problem.set_parameters(defaults, test_resources()));
	problem.exact(pts, 1, values);
	CHECK(values(0) == expected);

	// Two point sources per side at the distance d: sum of log(r) / (2 pi), up to the sign.
	const double d = 0.1;
	problem.set_parameters({{"n_kernels", 2}, {"kernel_distance", d}, {"kernel_weights", ""}}, test_resources());
	problem.exact(pts, 1, values);
	double sum = 0;
	for (const double s : {0., 1.})
		for (const Eigen::Vector2d &p : {Eigen::Vector2d(-d, s), Eigen::Vector2d(1 + d, s), Eigen::Vector2d(s, -d), Eigen::Vector2d(s, 1 + d)})
			sum += std::log((pts.row(0).transpose() - p).norm()) / (2 * M_PI);
	CHECK(std::abs(values(0)) == Catch::Approx(std::abs(sum)));
}

TEST_CASE("the Flow preset keeps its obstacle", "[problem]")
{
	class FlowAccess : public Flow
	{
	public:
		using Flow::Flow;
		using Problem::has_boundary;
	};

	FlowAccess flow("Flow");
	flow.set_parameters({{"inflow_amout", 1}}, test_resources());
	for (const int id : {1, 3, 7})
		CHECK(flow.has_boundary(BoundaryKind::Dirichlet, id, -1));
	CHECK_FALSE(flow.has_boundary(BoundaryKind::Dirichlet, 2, -1));

	flow.set_parameters({{"obstacle", {2, "4:5"}}}, test_resources());
	for (const int id : {1, 2, 3, 4, 5})
		CHECK(flow.has_boundary(BoundaryKind::Dirichlet, id, -1));
	CHECK_FALSE(flow.has_boundary(BoundaryKind::Dirichlet, 7, -1));

	// A single id is the same as a list with one entry.
	for (const json &id : {json(5), json("5:5")})
	{
		flow.set_parameters({{"obstacle", id}}, test_resources());
		CHECK(flow.has_boundary(BoundaryKind::Dirichlet, 5, -1));
		CHECK_FALSE(flow.has_boundary(BoundaryKind::Dirichlet, 4, -1));
	}

	class UnitFlowAccess : public UnitFlowWithObstacle
	{
	public:
		using Problem::has_boundary;
		using UnitFlowWithObstacle::UnitFlowWithObstacle;
	};
	UnitFlowAccess unit_flow("UnitFlowWithObstacle");
	unit_flow.set_parameters({{"no_slip", 9}}, test_resources());
	CHECK(unit_flow.has_boundary(BoundaryKind::Dirichlet, 9, -1));
}

TEST_CASE("the Node preset has Neumann values", "[problem]")
{
	// Side, Dirichlet (1) or Neumann (0), values at the nodes.
	const auto path = write_nodal_file("polyfem_node_preset.txt", "0 1 5 5\n1 0 3 7\n2 1 5 5\n");
	const auto mesh = tagged_triangle_mesh(); // the side i has the id i + 1
	NodeProblem problem("Node");
	problem.set_parameters(
		{{"values", path.string()},
		 {"dirichlet_boundary", json::array({json{{"id", 1}}, json{{"id", 3}}})},
		 {"neumann_boundary", json::array({json{{"id", 2}}})}},
		test_resources());
	problem.init(*mesh);

	Eigen::MatrixXi side(1, 1);
	side << 1;
	Eigen::MatrixXd uv(1, 2), values;
	uv << 0.25, 0.75;
	problem.neumann_bc(*mesh, side, uv, uv, uv, 0, values);
	CHECK(values(0) == Catch::Approx(0.25 * 3 + 0.75 * 7));
	std::filesystem::remove(path);
}

TEST_CASE("static exact problems are independent of time", "[problem]")
{
	const auto name = GENERATE("Franke", "FrankeOld", "ElasticExact");
	const int dimension = GENERATE(2, 3);
	const double time = GENERATE(0.0, 0.37, 2.0);
	CAPTURE(name, dimension, time);

	Eigen::MatrixXd pts(3, dimension);
	pts.col(0) << 0.2, 0.5, 0.8;
	pts.col(1) << 0.3, 0.6, 0.4;
	if (dimension == 3)
		pts.col(2) << 0.4, 0.7, 0.2;

	const auto problem = ProblemFactory::factory().get_problem(name);
	std::unique_ptr<Assembler> assembler;
	if (problem->is_scalar())
		assembler = std::make_unique<Laplacian>();
	else
		assembler = std::make_unique<LinearElasticity>();
	assembler->set_size(dimension);
	assembler->add_multimaterial(0, get_params(), Units(), test_resources());

	Eigen::MatrixXd expected, actual;
	problem->exact(pts, 1, expected);
	REQUIRE(expected.norm() > 0);
	problem->exact(pts, time, actual);
	CHECK(actual.isApprox(expected, 1e-12));

	problem->exact_grad(pts, 1, expected);
	REQUIRE(expected.norm() > 0);
	problem->exact_grad(pts, time, actual);
	CHECK(actual.isApprox(expected, 1e-12));

	problem->rhs(*assembler, pts, 1, expected);
	REQUIRE(expected.norm() > 0);
	problem->rhs(*assembler, pts, time, actual);
	CHECK(actual.isApprox(expected, 1e-12));
}

TEST_CASE("franke 2d", "[problem]")
{
	Eigen::MatrixXd pts(400, 2);
	Eigen::MatrixXd other;
	pts.setRandom();

	const auto &probl = ProblemFactory::factory().get_problem("Franke");
	const json params = get_params();

	auto x = pts.col(0).array();
	auto y = pts.col(1).array();

	Eigen::MatrixXd fx;

	// fun
	{

		auto cx2 = (9 * x - 2) * (9 * x - 2);
		auto cy2 = (9 * y - 2) * (9 * y - 2);

		auto cx1 = (9 * x + 1) * (9 * x + 1);
		auto cx7 = (9 * x - 7) * (9 * x - 7);

		auto cy3 = (9 * y - 3) * (9 * y - 3);
		auto cx4 = (9 * x - 4) * (9 * x - 4);

		auto cy7 = (9 * y - 7) * (9 * y - 7);

		Eigen::MatrixXd val = (3. / 4.) * exp(-(1. / 4.) * cx2 - (1. / 4.) * cy2) + (3. / 4.) * exp(-(1. / 49.) * cx1 - (9. / 10.) * y - 1. / 10.) + (1. / 2.) * exp(-(1. / 4.) * cx7 - (1. / 4.) * cy3) - (1. / 5.) * exp(-cx4 - cy7);
		fx = val;

		probl->exact(pts, 1, other);
		Eigen::MatrixXd diff = (other - val);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	// grad
	{
		Eigen::MatrixXd gradX = -0.243e3 / 0.8e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.2e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y) * x + 0.27e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.2e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y) - 0.243e3 / 0.98e2 * exp(-0.81e2 / 0.49e2 * x * x - 0.18e2 / 0.49e2 * x - 0.59e2 / 0.490e3 - 0.9e1 / 0.10e2 * y) * x - 0.27e2 / 0.98e2 * exp(-0.81e2 / 0.49e2 * x * x - 0.18e2 / 0.49e2 * x - 0.59e2 / 0.490e3 - 0.9e1 / 0.10e2 * y) - 0.81e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.29e2 / 0.2e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y) * x + 0.63e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.29e2 / 0.2e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y) + 0.162e3 / 0.5e1 * exp(-0.81e2 * x * x - 0.81e2 * y * y + 0.72e2 * x + 0.126e3 * y - 0.65e2) * x - 0.72e2 / 0.5e1 * exp(-0.81e2 * x * x - 0.81e2 * y * y + 0.72e2 * x + 0.126e3 * y - 0.65e2);
		Eigen::MatrixXd gradY = -0.243e3 / 0.8e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.2e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y) * y + 0.27e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.2e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y) - 0.27e2 / 0.40e2 * exp(-0.81e2 / 0.49e2 * x * x - 0.18e2 / 0.49e2 * x - 0.59e2 / 0.490e3 - 0.9e1 / 0.10e2 * y) - 0.81e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.29e2 / 0.2e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y) * y + 0.27e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.29e2 / 0.2e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y) + 0.162e3 / 0.5e1 * exp(-0.81e2 * x * x - 0.81e2 * y * y + 0.72e2 * x + 0.126e3 * y - 0.65e2) * y - 0.126e3 / 0.5e1 * exp(-0.81e2 * x * x - 0.81e2 * y * y + 0.72e2 * x + 0.126e3 * y - 0.65e2);

		probl->exact_grad(pts, 1, other);

		Eigen::MatrixXd diff = (other.col(0) - gradX);
		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		diff = (other.col(1) - gradY);
		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	// rhs
	{
		auto cx2 = (9 * x - 2) * (9 * x - 2);
		auto cy2 = (9 * y - 2) * (9 * y - 2);

		auto cx1 = (9 * x + 1) * (9 * x + 1);
		auto cx7 = (9 * x - 7) * (9 * x - 7);

		auto cy3 = (9 * y - 3) * (9 * y - 3);
		auto cx4 = (9 * x - 4) * (9 * x - 4);

		auto cy7 = (9 * y - 7) * (9 * y - 7);

		auto s1 = (-40.5 * x + 9) * (-40.5 * x + 9);
		auto s2 = (-162. / 49. * x - 18. / 49.) * (-162. / 49. * x - 18. / 49.);
		auto s3 = (-40.5 * x + 31.5) * (-40.5 * x + 31.5);
		auto s4 = (-162. * x + 72) * (-162 * x + 72);

		auto s5 = (-40.5 * y + 9) * (-40.5 * y + 9);
		auto s6 = (-40.5 * y + 13.5) * (-40.5 * y + 13.5);
		auto s7 = (-162 * y + 126) * (-162 * y + 126);

		Eigen::MatrixXd rhs = 243. / 4. * (-0.25 * cx2 - 0.25 * cy2).exp() - 0.75 * s1 * (-0.25 * cx2 - 0.25 * cy2).exp() + 36693. / 19600. * (-1. / 49. * cx1 - 0.9 * y - 0.1).exp() - 0.75 * s2 * (-1. / 49 * cx1 - 0.9 * y - 0.1).exp() + 40.5 * (-0.25 * cx7 - 0.25 * cy3).exp() - 0.5 * s3 * (-0.25 * cx7 - 0.25 * cy3).exp() - 324. / 5. * (-cx4 - cy7).exp() + 0.2 * s4 * (-cx4 - cy7).exp() - 0.75 * s5 * (-0.25 * cx2 - 0.25 * cy2).exp() - 0.5 * s6 * (-0.25 * cx7 - 0.25 * cy3).exp() + 0.2 * s7 * (-cx4 - cy7).exp();
		rhs *= -1;

		Units units;

		Helmholtz helmholtz;
		helmholtz.set_size(2);
		helmholtz.add_multimaterial(0, params, units, test_resources());

		Laplacian laplacian;
		laplacian.set_size(2);
		laplacian.add_multimaterial(0, params, units, test_resources());

		probl->rhs(laplacian, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		rhs += k * k * fx;
		probl->rhs(helmholtz, pts, 1, other);
		diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
}

TEST_CASE("franke 3d", "[problem]")
{
	Eigen::MatrixXd pts(400, 3);
	Eigen::MatrixXd other;
	pts.setRandom();

	const auto &probl = ProblemFactory::factory().get_problem("Franke");
	const json params = get_params();

	auto x = pts.col(0).array();
	auto y = pts.col(1).array();
	auto z = pts.col(2).array();

	Eigen::MatrixXd fx;

	/// fun
	{
		auto cx2 = (9 * x - 2) * (9 * x - 2);
		auto cy2 = (9 * y - 2) * (9 * y - 2);
		auto cz2 = (9 * z - 2) * (9 * z - 2);

		auto cx1 = (9 * x + 1) * (9 * x + 1);
		auto cx7 = (9 * x - 7) * (9 * x - 7);

		auto cy3 = (9 * y - 3) * (9 * y - 3);
		auto cx4 = (9 * x - 4) * (9 * x - 4);
		auto cy7 = (9 * y - 7) * (9 * y - 7);

		auto cz5 = (9 * z - 5) * (9 * z - 5);

		Eigen::MatrixXd val =
			3. / 4. * exp(-1. / 4. * cx2 - 1. / 4. * cy2 - 1. / 4. * cz2) + 3. / 4. * exp(-1. / 49. * cx1 - 9. / 10. * y - 1. / 10. - 9. / 10. * z - 1. / 10.) + 1. / 2. * exp(-1. / 4. * cx7 - 1. / 4. * cy3 - 1. / 4. * cz5) - 1. / 5. * exp(-cx4 - cy7 - cz5);
		probl->exact(pts, 1, other);
		Eigen::MatrixXd diff = (other - val);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		fx = val;
	}

	// grad
	{
		Eigen::MatrixXd gradX = -0.243e3 / 0.8e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.3e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y - 0.81e2 / 0.4e1 * z * z + 0.9e1 * z) * x + 0.27e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.3e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y - 0.81e2 / 0.4e1 * z * z + 0.9e1 * z) - 0.243e3 / 0.98e2 * exp(-0.81e2 / 0.49e2 * x * x - 0.18e2 / 0.49e2 * x - 0.54e2 / 0.245e3 - 0.9e1 / 0.10e2 * y - 0.9e1 / 0.10e2 * z) * x - 0.27e2 / 0.98e2 * exp(-0.81e2 / 0.49e2 * x * x - 0.18e2 / 0.49e2 * x - 0.54e2 / 0.245e3 - 0.9e1 / 0.10e2 * y - 0.9e1 / 0.10e2 * z) - 0.81e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.83e2 / 0.4e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y - 0.81e2 / 0.4e1 * z * z + 0.45e2 / 0.2e1 * z) * x + 0.63e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.83e2 / 0.4e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y - 0.81e2 / 0.4e1 * z * z + 0.45e2 / 0.2e1 * z) + 0.162e3 / 0.5e1 * exp(-0.81e2 * x * x - 0.81e2 * y * y - 0.81e2 * z * z + 0.72e2 * x + 0.126e3 * y + 0.90e2 * z - 0.90e2) * x - 0.72e2 / 0.5e1 * exp(-0.81e2 * x * x - 0.81e2 * y * y - 0.81e2 * z * z + 0.72e2 * x + 0.126e3 * y + 0.90e2 * z - 0.90e2);
		Eigen::MatrixXd gradY = -0.243e3 / 0.8e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.3e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y - 0.81e2 / 0.4e1 * z * z + 0.9e1 * z) * y + 0.27e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.3e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y - 0.81e2 / 0.4e1 * z * z + 0.9e1 * z) - 0.27e2 / 0.40e2 * exp(-0.81e2 / 0.49e2 * x * x - 0.18e2 / 0.49e2 * x - 0.54e2 / 0.245e3 - 0.9e1 / 0.10e2 * y - 0.9e1 / 0.10e2 * z) - 0.81e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.83e2 / 0.4e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y - 0.81e2 / 0.4e1 * z * z + 0.45e2 / 0.2e1 * z) * y + 0.27e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.83e2 / 0.4e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y - 0.81e2 / 0.4e1 * z * z + 0.45e2 / 0.2e1 * z) + 0.162e3 / 0.5e1 * exp(-0.81e2 * x * x - 0.81e2 * y * y - 0.81e2 * z * z + 0.72e2 * x + 0.126e3 * y + 0.90e2 * z - 0.90e2) * y - 0.126e3 / 0.5e1 * exp(-0.81e2 * x * x - 0.81e2 * y * y - 0.81e2 * z * z + 0.72e2 * x + 0.126e3 * y + 0.90e2 * z - 0.90e2);
		Eigen::MatrixXd gradZ = -0.243e3 / 0.8e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.3e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y - 0.81e2 / 0.4e1 * z * z + 0.9e1 * z) * z + 0.27e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.9e1 * x - 0.3e1 - 0.81e2 / 0.4e1 * y * y + 0.9e1 * y - 0.81e2 / 0.4e1 * z * z + 0.9e1 * z) - 0.27e2 / 0.40e2 * exp(-0.81e2 / 0.49e2 * x * x - 0.18e2 / 0.49e2 * x - 0.54e2 / 0.245e3 - 0.9e1 / 0.10e2 * y - 0.9e1 / 0.10e2 * z) - 0.81e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.83e2 / 0.4e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y - 0.81e2 / 0.4e1 * z * z + 0.45e2 / 0.2e1 * z) * z + 0.45e2 / 0.4e1 * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.83e2 / 0.4e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y - 0.81e2 / 0.4e1 * z * z + 0.45e2 / 0.2e1 * z) + 0.162e3 / 0.5e1 * exp(-0.81e2 * x * x - 0.81e2 * y * y - 0.81e2 * z * z + 0.72e2 * x + 0.126e3 * y + 0.90e2 * z - 0.90e2) * z - 0.18e2 * exp(-0.81e2 * x * x - 0.81e2 * y * y - 0.81e2 * z * z + 0.72e2 * x + 0.126e3 * y + 0.90e2 * z - 0.90e2);

		probl->exact_grad(pts, 1, other);

		Eigen::MatrixXd diff = (other.col(0) - gradX);
		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		diff = (other.col(1) - gradY);
		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		diff = (other.col(2) - gradZ);
		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	// rhs
	{
		Eigen::MatrixXd rhs = (787648050 * x * x + 787648050 * y * y + 787648050 * z * z - 1225230300 * x - 525098700 * y - 875164500 * z + 748751850) * exp(-0.81e2 / 0.4e1 * x * x + 0.63e2 / 0.2e1 * x - 0.83e2 / 0.4e1 - 0.81e2 / 0.4e1 * y * y + 0.27e2 / 0.2e1 * y - 0.81e2 / 0.4e1 * z * z + 0.45e2 / 0.2e1 * z) / 0.960400e6 + (1181472075 * x * x + 1181472075 * y * y + 1181472075 * z * z - 525098700 * x - 525098700 * y - 525098700 * z + 87516450) * exp(-0.81e2 / 0.4e1 * x * x + (9 * x) - 0.3e1 - 0.81e2 / 0.4e1 * y * y + (9 * y) - 0.81e2 / 0.4e1 * z * z + (9 * z)) / 0.960400e6 + (-5040947520 * x * x - 5040947520 * y * y - 5040947520 * z * z + 4480842240 * x + 7841473920 * y + 5601052800 * z - 5507701920) * exp((-81 * x * x - 81 * y * y - 81 * z * z + 72 * x + 126 * y + 90 * z - 90)) / 0.960400e6 + 0.19683e5 / 0.2401e4 * exp(-0.81e2 / 0.49e2 * x * x - 0.18e2 / 0.49e2 * x - 0.54e2 / 0.245e3 - 0.9e1 / 0.10e2 * y - 0.9e1 / 0.10e2 * z) * ((x * x) + 0.2e1 / 0.9e1 * x - 0.2299e4 / 0.16200e5);
		// rhs*=-1;

		Units units;

		Helmholtz helmholtz;
		helmholtz.set_size(3);
		helmholtz.add_multimaterial(0, params, units, test_resources());

		Laplacian laplacian;
		laplacian.set_size(3);
		laplacian.add_multimaterial(0, params, units, test_resources());

		probl->rhs(laplacian, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		rhs += k * k * fx;
		probl->rhs(helmholtz, pts, 1, other);
		diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
}

TEST_CASE("linear", "[problem]")
{
	Eigen::MatrixXd pts(400, 2);
	Eigen::MatrixXd other;
	pts.setRandom();

	const auto &probl = ProblemFactory::factory().get_problem("Linear");
	const json params = get_params();

	auto x = pts.col(0).array();
	auto y = pts.col(1).array();

	{
		Eigen::MatrixXd val = x;
		probl->exact(pts, 1, other);
		Eigen::MatrixXd diff = (other - val);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	{

		Eigen::MatrixXd gradX = x;
		Eigen::MatrixXd gradY = x;
		gradX.setOnes();
		gradY.setZero();

		probl->exact_grad(pts, 1, other);

		Eigen::MatrixXd diff = (other.col(0) - gradX);
		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		diff = (other.col(1) - gradY);
		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	Units units;

	Helmholtz helmholtz;
	helmholtz.set_size(2);
	helmholtz.add_multimaterial(0, params, units, test_resources());

	Laplacian laplacian;
	laplacian.set_size(2);
	laplacian.add_multimaterial(0, params, units, test_resources());

	{
		Eigen::MatrixXd rhs = x;
		rhs.setZero();

		probl->rhs(laplacian, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	{
		Eigen::MatrixXd rhs = k * k * x;

		probl->rhs(helmholtz, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
}

TEST_CASE("quadratic", "[problem]")
{
	Eigen::MatrixXd pts(400, 2);
	Eigen::MatrixXd other;
	pts.setRandom();

	const auto &probl = ProblemFactory::factory().get_problem("Quadratic");

	const json params = get_params();

	auto x = pts.col(0).array();
	auto y = pts.col(1).array();

	{
		Eigen::MatrixXd val = x * x;
		probl->exact(pts, 1, other);
		Eigen::MatrixXd diff = (other - val);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	{

		Eigen::MatrixXd gradX = 2 * x;
		Eigen::MatrixXd gradY = x;
		gradY.setZero();

		probl->exact_grad(pts, 1, other);

		Eigen::MatrixXd diff = (other.col(0) - gradX);
		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		diff = (other.col(1) - gradY);
		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	Units units;

	Helmholtz helmholtz;
	helmholtz.set_size(2);
	helmholtz.add_multimaterial(0, params, units, test_resources());

	Laplacian laplacian;
	laplacian.set_size(2);
	laplacian.add_multimaterial(0, params, units, test_resources());

	{
		Eigen::MatrixXd rhs = x;
		rhs.setConstant(2);

		probl->rhs(laplacian, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	{
		Eigen::MatrixXd rhs = k * k * x * x + 2;

		probl->rhs(helmholtz, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
}

TEST_CASE("zero bc 2d", "[problem]")
{
	Eigen::MatrixXd pts(400, 2);
	Eigen::MatrixXd other;
	pts.setRandom();

	const auto &probl = ProblemFactory::factory().get_problem("Zero_BC");
	const json params = get_params();

	auto x = pts.col(0).array();
	auto y = pts.col(1).array();

	{
		Eigen::MatrixXd val = (1 - x) * x * x * y * (1 - y) * (1 - y);
		probl->exact(pts, 1, other);
		Eigen::MatrixXd diff = (other - val);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	Units units;

	Laplacian laplacian;
	laplacian.set_size(2);
	laplacian.add_multimaterial(0, params, units, test_resources());

	{
		Eigen::MatrixXd rhs = -4 * x * y * (1 - y) * (1 - y) + 2 * (1 - x) * y * (1 - y) * (1 - y) - 4 * (1 - x) * x * x * (1 - y) + 2 * (1 - x) * x * x * y;

		probl->rhs(laplacian, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
}

TEST_CASE("zero bc 3d", "[problem]")
{
	Eigen::MatrixXd pts(40, 3);
	Eigen::MatrixXd other;
	pts.setRandom();

	const auto &probl = ProblemFactory::factory().get_problem("Zero_BC");
	const json params = get_params();

	auto x = pts.col(0).array();
	auto y = pts.col(1).array();
	auto z = pts.col(2).array();

	{
		Eigen::MatrixXd val = (1 - x) * x * x * y * (1 - y) * (1 - y) * z * (1 - z);
		probl->exact(pts, 1, other);
		Eigen::MatrixXd diff = (other - val);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
	Units units;

	Laplacian laplacian;
	laplacian.set_size(3);
	laplacian.add_multimaterial(0, params, units, test_resources());

	{
		Eigen::MatrixXd rhs = (0.2e1 * pow(x, 0.3e1) - 0.2e1 * x * x + (6 * z * z - 6 * z) * x - (2 * z * z) + (2 * z)) * pow(y, 0.3e1) + (-0.4e1 * pow(x, 0.3e1) + 0.4e1 * x * x + (-12 * z * z + 12 * z) * x + (4 * z * z) - (4 * z)) * y * y + ((6 * z * z - 6 * z + 2) * pow(x, 0.3e1) + (-6 * z * z + 6 * z - 2) * x * x + (6 * z * z - 6 * z) * x - (2 * z * z) + (2 * z)) * y - 0.4e1 * x * x * z * (z - 1) * (x - 0.1e1);
		probl->rhs(laplacian, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
}

TEST_CASE("elasticity 2d", "[problem]")
{
	Eigen::MatrixXd pts(400, 2);
	Eigen::MatrixXd other;
	pts.setRandom();

	const auto &probl = ProblemFactory::factory().get_problem("ElasticExact");
	const json params = get_params();

	auto x = pts.col(0).array();
	auto y = pts.col(1).array();

	// fun
	{
		Eigen::MatrixXd val(pts.rows(), pts.cols());
		val.col(0) = (y * y * y + x * x + x * y) / 50.;
		val.col(1) = (3 * x * x * x * x + x * y * y + x) / 50.;

		probl->exact(pts, 1, other);
		Eigen::MatrixXd diff = (other - val);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
	Units units;

	LinearElasticity le;
	le.set_size(2);
	le.add_multimaterial(0, params, units, test_resources());

	HookeLinearElasticity ho;
	ho.set_size(2);
	ho.add_multimaterial(0, params, units, test_resources());

	SaintVenantElasticity sv;
	sv.set_size(2);
	sv.add_multimaterial(0, params, units, test_resources());

	NeoHookeanElasticity nh;
	nh.set_size(2);
	nh.add_multimaterial(0, params, units, test_resources());

	// rhs
	{
		Eigen::MatrixXd rhs(pts.rows(), pts.cols());
		rhs.col(0) = (1. / 25. * (y + 1)) * lambda + (1. / 25. * (4. * y + 2)) * mu;
		rhs.col(1) = (1. / 50. * (36 * x * x + 4 * x + 1)) * mu + (1. / 25.) * x * lambda + (1. / 50.) * lambda;

		probl->rhs(le, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		probl->rhs(ho, pts, 1, other);
		diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	// rhs
	{
		Eigen::MatrixXd rhs(pts.rows(), pts.cols());
		// Evaluate the generated formulas pointwise. Vectorizing these expressions
		// creates expression trees large enough to exhaust MSVC's Release optimizer.
		for (int i = 0; i < pts.rows(); ++i)
		{
			const double x = pts(i, 0);
			const double y = pts(i, 1);
			rhs(i, 0) = (432 * lambda * y + 1008 * lambda + 2016 * mu) * pow(x, 0.6e1) / 0.125000e6 + ((864 * mu + 432 * lambda) * y + 43248 * mu + 21600 * lambda) * pow(x, 0.5e1) / 0.125000e6 + ((24 * lambda + 168 * mu) * y + 1200 * mu) * pow(x, 0.4e1) / 0.125000e6 + ((144 * lambda + 288 * mu) * pow(y, 3) + (192 * mu + 96 * lambda) * y * y + (76 * lambda + 8 * mu) * y + 3192 * mu + 96 * lambda) * pow(x, 0.3e1) / 0.125000e6 + ((120 * mu + 60 * lambda) * pow(y, 3) + (9012 * mu + 1812 * lambda) * y * y + (114 * mu + 57 * lambda) * y + 3838 * mu + 1917 * lambda) * x * x / 0.125000e6 + ((120 * mu + 60 * lambda) * pow(y, 3) + (1130 * lambda + 2160 * mu) * y * y + (1436 * mu + 1016 * lambda) * y + 1500 * mu + 700 * lambda) * x / 0.125000e6 + ((90 * lambda + 168 * mu) * pow(y, 5)) / 0.125000e6 + ((20 * mu + 10 * lambda) * pow(y, 4)) / 0.125000e6 + ((24 * mu + 21 * lambda) * pow(y, 3)) / 0.125000e6 + ((1410 * mu + 705 * lambda) * y * y) / 0.125000e6 + ((20600 * mu + 5303 * lambda) * y) / 0.125000e6 + 0.5051e4 / 0.62500e5 * mu + 0.5001e4 / 0.125000e6 * lambda;
			rhs(i, 1) = (15552 * mu + 7776 * lambda) * pow(x, 0.8e1) / 0.125000e6 + (144 * lambda + 288 * mu) * pow(x, 0.7e1) / 0.125000e6 + 0.324e3 / 0.15625e5 * (y * y + 1) * (mu + lambda / 0.2e1) * pow(x, 0.5e1) + ((192 * lambda + 384 * mu) * y * y + 144 * mu * y + 300 * mu + 174 * lambda) * pow(x, 0.4e1) / 0.125000e6 + ((156 * lambda + 132 * mu) * y * y + (15792 * mu + 6096 * lambda) * y + 9602 * mu + 4805 * lambda) * pow(x, 0.3e1) / 0.125000e6 + ((108 * mu + 216 * lambda) * pow(y, 4) + (144 * lambda + 288 * mu) * y * y + (4816 * mu + 2408 * lambda) * y + 90108 * mu + 254 * lambda) * x * x / 0.125000e6 + ((54 * lambda + 108 * mu) * pow(y, 4) + 48 * mu * pow(y, 3) + (35 * mu + 18 * lambda) * y * y + (500 * lambda + 912 * mu) * y + 10211 * mu + 5106 * lambda) * x / 0.125000e6 + ((3 * lambda + 21 * mu) * pow(y, 4)) / 0.125000e6 + ((3104 * mu + 1102 * lambda) * pow(y, 3)) / 0.125000e6 + ((509 * mu + 103 * lambda) * y * y) / 0.125000e6 + ((754 * mu + 252 * lambda) * y) / 0.125000e6 + 0.27e2 / 0.1250e4 * mu + 0.13e2 / 0.625e3 * lambda;
		}

		probl->rhs(sv, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	// rhs
	{
		Eigen::MatrixXd rhs(pts.rows(), pts.cols());
		// Evaluate the generated formulas pointwise. Vectorizing these expressions
		// creates expression trees large enough to exhaust MSVC's Release optimizer.
		for (int i = 0; i < pts.rows(); ++i)
		{
			const double x = pts(i, 0);
			const double y = pts(i, 1);
			rhs(i, 0) = (-0.43200e5 * lambda * (pow(x, 0.6e1) * y - pow(x, 0.5e1) / 0.18e2 - 0.5e1 / 0.36e2 * pow(x, 0.4e1) * y - 0.25e2 / 0.18e2 * pow(x, 0.4e1) + pow(x, 0.3e1) * y / 0.6e1 - 0.125e3 / 0.36e2 * pow(x, 0.3e1) - 0.449e3 / 0.72e2 * x * x * y * y - x * x / 0.216e3 + 0.25e2 / 0.216e3 * x * y * y + 0.149e3 / 0.216e3 * x * y - 0.25e2 / 0.216e3 * x + pow(y, 0.5e1) / 0.72e2 + pow(y, 0.3e1) / 0.48e2 + 0.2503e4 / 0.432e3 * y + 0.1225e4 / 0.216e3) * log(-0.3e1 * pow(y, 0.4e1) + (-0.36e2 * pow(x, 0.3e1) + x - 0.3e1) * y * y + (0.4e1 * x * x + 0.100e3 * x + 0.50e2) * y - 0.12e2 * pow(x, 0.4e1) + 0.99e2 * x + 0.2500e4) + 0.86400e5 * lambda * (pow(x, 0.6e1) * y - pow(x, 0.5e1) / 0.18e2 - 0.5e1 / 0.36e2 * pow(x, 0.4e1) * y - 0.25e2 / 0.18e2 * pow(x, 0.4e1) + pow(x, 0.3e1) * y / 0.6e1 - 0.125e3 / 0.36e2 * pow(x, 0.3e1) - 0.449e3 / 0.72e2 * x * x * y * y - x * x / 0.216e3 + 0.25e2 / 0.216e3 * x * y * y + 0.149e3 / 0.216e3 * x * y - 0.25e2 / 0.216e3 * x + pow(y, 0.5e1) / 0.72e2 + pow(y, 0.3e1) / 0.48e2 + 0.2503e4 / 0.432e3 * y + 0.1225e4 / 0.216e3) * (log(0.2e1) + 0.2e1 * log(0.5e1)) + 0.144e3 / 0.25e2 * mu * (0.3e1 * y + 0.1e1) * pow(x, 0.8e1) + 0.864e3 / 0.25e2 * y * y * mu * (0.3e1 * y + 0.1e1) * pow(x, 0.7e1) + 0.48e2 / 0.25e2 * y * (0.81e2 * mu * pow(y, 0.4e1) + 0.27e2 * mu * pow(y, 0.3e1) - 0.6e1 * mu * y + 0.22500e5 * lambda + 0.22498e5 * mu) * pow(x, 0.6e1) - 0.24e2 / 0.25e2 * (0.36e2 * mu * pow(y, 0.4e1) + 0.15e2 * mu * pow(y, 0.3e1) + 0.301e3 * mu * y * y + 0.397e3 * mu * y + 0.2500e4 * lambda + 0.2599e4 * mu) * pow(x, 0.5e1) - 0.16e2 / 0.5e1 * (0.270e3 * mu * pow(y, 0.4e1) + 0.354e3 * mu * pow(y, 0.3e1) + 0.133e3 * mu * y * y + 0.1875e4 * lambda * y + 0.4140e4 * mu * y + 0.18750e5 * lambda + 0.19500e5 * mu) * pow(x, 0.4e1) + 0.8e1 / 0.25e2 * (0.81e2 * mu * pow(y, 0.7e1) + 0.27e2 * mu * pow(y, 0.6e1) + 0.81e2 * mu * pow(y, 0.5e1) - 0.1320e4 * mu * pow(y, 0.4e1) - 0.67649e5 * mu * pow(y, 0.3e1) - 0.22103e5 * mu * y * y + 0.22500e5 * lambda * y + 0.22599e5 * mu * y - 0.468750e6 * lambda - 0.468750e6 * mu) * pow(x, 0.3e1) - (0.72e2 * mu * pow(y, 0.6e1) + 0.21e2 * mu * pow(y, 0.5e1) - 0.529e3 * mu * pow(y, 0.4e1) - 0.31970e5 * mu * pow(y, 0.3e1) + 0.6735000e7 * lambda * y * y + 0.6605002e7 * mu * y * y - 0.69203e5 * mu * y + 0.5000e4 * lambda - 0.4801e4 * mu) * x * x / 0.25e2 + 0.2e1 / 0.25e2 * (-0.9e1 * mu * pow(y, 0.7e1) - 0.903e3 * mu * pow(y, 0.6e1) - 0.1200e4 * mu * pow(y, 0.5e1) - 0.1050e4 * mu * pow(y, 0.4e1) + 0.21359e5 * mu * pow(y, 0.3e1) + 0.62500e5 * lambda * y * y + 0.834553e6 * mu * y * y + 0.372500e6 * lambda * y + 0.1369950e7 * mu * y - 0.62500e5 * lambda + 0.185000e6 * mu) * x + 0.27e2 / 0.25e2 * mu * pow(y, 0.9e1) + 0.9e1 / 0.25e2 * mu * pow(y, 0.8e1) + 0.54e2 / 0.25e2 * mu * pow(y, 0.7e1) - 0.882e3 / 0.25e2 * mu * pow(y, 0.6e1) + 0.3e1 / 0.25e2 * (-0.10091e5 * mu + 0.5000e4 * lambda) * pow(y, 0.5e1) - 0.15891e5 / 0.25e2 * mu * pow(y, 0.4e1) + 0.36e2 * (-0.17e2 * mu + 0.25e2 * lambda) * pow(y, 0.3e1) + 0.29500e5 * mu * y * y + 0.100e3 * (0.10103e5 * mu + 0.2503e4 * lambda) * y + 0.495000e6 * mu + 0.245000e6 * lambda) * pow(0.36e2 * pow(x, 0.3e1) * y * y + 0.12e2 * pow(x, 0.4e1) + 0.3e1 * pow(y, 0.4e1) - 0.4e1 * x * x * y - x * y * y - 0.100e3 * x * y + 0.3e1 * y * y - 0.99e2 * x - 0.50e2 * y - 0.2500e4, -0.2e1);
			rhs(i, 1) = (0.7200e4 * (pow(x, 0.4e1) * y - pow(x, 0.4e1) / 0.3e1 - 0.5e1 / 0.4e1 * pow(x, 0.3e1) * y * y + 0.25e2 * pow(x, 0.3e1) * y - pow(x, 0.3e1) / 0.18e2 - 0.9e1 / 0.4e1 * x * x * pow(y, 0.4e1) - 0.25e2 / 0.9e1 * x * x + x * pow(y, 0.3e1) / 0.3e1 - x * y * y / 0.144e3 - 0.11e2 / 0.18e2 * x * y - 0.1667e4 / 0.48e2 * x + 0.5e1 / 0.48e2 * pow(y, 0.4e1) + 0.25e2 / 0.4e1 * pow(y, 0.3e1) + 0.101e3 / 0.48e2 * y * y + 0.125e3 / 0.72e2 * y - 0.625e3 / 0.36e2) * lambda * log(-0.3e1 * pow(y, 0.4e1) + (-0.36e2 * pow(x, 0.3e1) + x - 0.3e1) * y * y + (0.4e1 * x * x + 0.100e3 * x + 0.50e2) * y - 0.12e2 * pow(x, 0.4e1) + 0.99e2 * x + 0.2500e4) - 0.14400e5 * (pow(x, 0.4e1) * y - pow(x, 0.4e1) / 0.3e1 - 0.5e1 / 0.4e1 * pow(x, 0.3e1) * y * y + 0.25e2 * pow(x, 0.3e1) * y - pow(x, 0.3e1) / 0.18e2 - 0.9e1 / 0.4e1 * x * x * pow(y, 0.4e1) - 0.25e2 / 0.9e1 * x * x + x * pow(y, 0.3e1) / 0.3e1 - x * y * y / 0.144e3 - 0.11e2 / 0.18e2 * x * y - 0.1667e4 / 0.48e2 * x + 0.5e1 / 0.48e2 * pow(y, 0.4e1) + 0.25e2 / 0.4e1 * pow(y, 0.3e1) + 0.101e3 / 0.48e2 * y * y + 0.125e3 / 0.72e2 * y - 0.625e3 / 0.36e2) * lambda * (log(0.2e1) + 0.2e1 * log(0.5e1)) + 0.2592e4 / 0.25e2 * mu * pow(x, 0.10e2) + 0.144e3 / 0.25e2 * mu * (0.108e3 * y * y + 0.1e1) * pow(x, 0.9e1) + 0.864e3 / 0.25e2 * (0.27e2 * pow(y, 0.3e1) + y - 0.2e1) * y * mu * pow(x, 0.8e1) + 0.48e2 / 0.25e2 * (0.27e2 * pow(y, 0.4e1) - 0.108e3 * pow(y, 0.3e1) - 0.9e1 * y * y - 0.902e3 * y - 0.891e3) * mu * pow(x, 0.7e1) - 0.24e2 / 0.25e2 * (0.5412e4 * pow(y, 0.3e1) + 0.5281e4 * y * y + 0.1000e4 * y + 0.45099e5) * mu * pow(x, 0.6e1) + 0.16e2 / 0.25e2 * (0.243e3 * pow(y, 0.6e1) + 0.243e3 * pow(y, 0.4e1) - 0.4491e4 * pow(y, 0.3e1) - 0.202040e6 * y * y + 0.816e3 * y - 0.3750e4) * mu * pow(x, 0.5e1) - 0.2e1 / 0.25e2 * (-0.108e3 * mu * pow(y, 0.6e1) + 0.216e3 * mu * pow(y, 0.5e1) - 0.117e3 * mu * pow(y, 0.4e1) + 0.212e3 * mu * pow(y, 0.3e1) - 0.5782e4 * mu * y * y + 0.90000e5 * lambda * y - 0.268596e6 * mu * y - 0.30000e5 * lambda - 0.118209e6 * mu) * pow(x, 0.4e1) + (-0.108e3 * mu * pow(y, 0.6e1) - 0.10824e5 * mu * pow(y, 0.5e1) - 0.10799e5 * mu * pow(y, 0.4e1) - 0.8824e4 * mu * pow(y, 0.3e1) + 0.225000e6 * lambda * y * y + 0.494906e6 * mu * y * y - 0.4500000e7 * lambda * y + 0.4718000e7 * mu * y + 0.10000e5 * lambda + 0.8929801e7 * mu) * pow(x, 0.3e1) / 0.25e2 + 0.2e1 / 0.25e2 * (0.81e2 * mu * pow(y, 0.8e1) + 0.159e3 * mu * pow(y, 0.6e1) - 0.3000e4 * mu * pow(y, 0.5e1) + 0.202500e6 * lambda * pow(y, 0.4e1) + 0.67281e5 * mu * pow(y, 0.4e1) - 0.2950e4 * mu * pow(y, 0.3e1) - 0.105297e6 * mu * y * y + 0.2504950e7 * mu * y + 0.250000e6 * lambda + 0.56747500e8 * mu) * x * x - (-0.9e1 * mu * pow(y, 0.8e1) - 0.18e2 * mu * pow(y, 0.6e1) + 0.300e3 * mu * pow(y, 0.5e1) + 0.14991e5 * mu * pow(y, 0.4e1) + 0.60000e5 * lambda * pow(y, 0.3e1) + 0.60300e5 * mu * pow(y, 0.3e1) - 0.1250e4 * lambda * y * y + 0.11250e5 * mu * y * y - 0.110000e6 * lambda * y - 0.360000e6 * mu * y - 0.6251250e7 * lambda - 0.12501250e8 * mu) * x / 0.25e2 - 0.50e2 * (0.15e2 * pow(y, 0.4e1) + 0.900e3 * pow(y, 0.3e1) + 0.303e3 * y * y + 0.250e3 * y - 0.2500e4) * (mu + lambda)) * pow(0.36e2 * pow(x, 0.3e1) * y * y + 0.12e2 * pow(x, 0.4e1) + 0.3e1 * pow(y, 0.4e1) - 0.4e1 * x * x * y - x * y * y - 0.100e3 * x * y + 0.3e1 * y * y - 0.99e2 * x - 0.50e2 * y - 0.2500e4, -0.2e1);
		}

		probl->rhs(nh, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
}

TEST_CASE("elasticity 3d", "[problem]")
{
	Eigen::MatrixXd pts(400, 3);
	Eigen::MatrixXd other;
	pts.setRandom();

	const auto &probl = ProblemFactory::factory().get_problem("ElasticExact");
	const json params = get_params();

	auto x = pts.col(0).array();
	auto y = pts.col(1).array();
	auto z = pts.col(2).array();

	/// fun
	{
		Eigen::MatrixXd val(pts.rows(), pts.cols());
		val.col(0) = (x * y + x * x + y * y * y + 6 * z) / 80.;
		val.col(1) = (z * x - z * z * z + x * y * y + 3 * x * x * x * x) / 80.;
		val.col(2) = (x * y * z + z * z * y * y - 2 * x) / 80.;

		probl->exact(pts, 1, other);
		Eigen::MatrixXd diff = (other - val);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	Units units;

	LinearElasticity le;
	le.set_size(3);
	le.add_multimaterial(0, params, units, test_resources());

	HookeLinearElasticity ho;
	ho.set_size(3);
	ho.add_multimaterial(0, params, units, test_resources());

	SaintVenantElasticity sv;
	sv.set_size(3);
	sv.add_multimaterial(0, params, units, test_resources());

	// rhs
	{
		Eigen::MatrixXd rhs(pts.rows(), pts.cols());
		rhs.col(0) = (1. / 80 * (3 * y + 2)) * lambda + (1. / 80) * mu * (9 * y + 4);
		rhs.col(1) = (1. / 80 * (36 * x * x + 5 * x + 1 + (4 * y - 6) * z)) * mu + (3. / 80. * ((4. / 3.) * y * z + x + 1. / 3.)) * lambda;
		rhs.col(2) = (1. / 40. * (2 * y * y + z * z)) * mu + (1. / 40.) * y * y * lambda;

		probl->rhs(le, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);

		probl->rhs(ho, pts, 1, other);
		diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}

	// rhs
	{
		Eigen::MatrixXd rhs(pts.rows(), pts.cols());
		// Evaluate the generated formulas pointwise. Vectorizing these expressions
		// creates expression trees large enough to exhaust MSVC's Release optimizer.
		for (int i = 0; i < pts.rows(); ++i)
		{
			const double x = pts(i, 0);
			const double y = pts(i, 1);
			const double z = pts(i, 2);
			rhs(i, 0) = ((36 * lambda + 36 * mu) * z * z + 168 * mu + 90 * lambda) * pow(y, 0.5e1) / 0.512000e6 + (0.24e2 * (mu + 0.5e1 / 0.4e1 * lambda) * z * x + (4 * lambda * z * z) + ((52 * mu + 26 * lambda) * z) + (20 * mu) + (10 * lambda)) * pow(y, 0.4e1) / 0.512000e6 + ((144 * lambda + 288 * mu) * pow(x, 0.3e1) + (123 * mu + 66 * lambda) * x * x + ((8 * lambda + 12 * mu) * z * z + (-28 * mu + 8 * lambda) * z + 145 * mu + 73 * lambda) * x + ((48 * mu + 24 * lambda) * pow(z, 4)) + ((3 * mu + 6 * lambda) * z * z) + ((2092 * lambda + 1280 * mu) * z) + (14 * mu) + (9 * lambda)) * pow(y, 0.3e1) / 0.512000e6 + ((192 * mu + 96 * lambda) * pow(x, 0.3e1) + ((6 * lambda + 8 * mu) * z + 14414 * mu + 2895 * lambda) * x * x + ((36 * mu + 18 * lambda) * pow(z, 3) - 12 * mu * z + 3732 * mu + 2590 * lambda) * x + (4 * lambda * pow(z, 4)) + ((80 * mu + 50 * lambda) * pow(z, 3)) + ((2 * mu + lambda) * z * z) + ((310 * lambda - 1916 * mu) * z) + (3932 * mu) + (2169 * lambda)) * y * y / 0.512000e6 + (0.432e3 * lambda * pow(x, 0.6e1) + (864 * mu + 432 * lambda) * pow(x, 0.5e1) + (24 * lambda + 168 * mu) * pow(x, 0.4e1) + ((-72 * mu + 72 * lambda) * z + 9 * mu + 5 * lambda) * pow(x, 0.3e1) + ((6 * mu + 3 * lambda) * z * z + (60 * mu + 36 * lambda) * z + 42 * mu + 24 * lambda) * x * x + ((8 * mu + 4 * lambda) * pow(z, 4) + (8 * lambda + 8 * mu) * pow(z, 3) + (20 * lambda + 52 * mu) * z * z + (322 * lambda + 328 * mu) * z + 2429 * mu + 1935 * lambda) * x + (27 * lambda * pow(z, 4)) + ((320 * mu + 160 * lambda) * pow(z, 3)) - (21 * mu * z * z) + ((-8 * mu - 4 * lambda) * z) + (58764 * mu) + (19788 * lambda)) * y / 0.512000e6 + (2016 * mu + 1008 * lambda) * pow(x, 0.6e1) / 0.512000e6 + (69168 * mu + 34560 * lambda) * pow(x, 0.5e1) / 0.512000e6 + (-144 * mu * z + 1920 * mu) * pow(x, 0.4e1) / 0.512000e6 + ((-5568 * mu + 96 * lambda) * z + 5088 * mu + 72 * lambda) * pow(x, 0.3e1) / 0.512000e6 + ((4 * mu + 2 * lambda) * pow(z, 3) + (-646 * mu + 3 * lambda) * z * z + (2886 * lambda + 5770 * mu) * z + 448 * mu + 260 * lambda) * x * x / 0.512000e6 + ((18 * mu + 68 * lambda) * z * z + (-398 * mu - 38 * lambda) * z + 2320 * mu + 1200 * lambda) * x / 0.512000e6 + 0.9e1 / 0.512000e6 * lambda * pow(z, 4) + ((216 * mu + 108 * lambda) * pow(z, 3)) / 0.512000e6 + ((-78 * mu - 239 * lambda) * z * z) / 0.512000e6 + ((166 * mu + 6 * lambda) * z) / 0.512000e6 + 0.321e3 / 0.6400e4 * mu + 0.321e3 / 0.12800e5 * lambda;
			rhs(i, 1) = (15552 * mu + 7776 * lambda) * pow(x, 0.8e1) / 0.512000e6 + (144 * lambda + 288 * mu) * pow(x, 0.7e1) / 0.512000e6 - 0.27e2 / 0.16000e5 * (mu + lambda / 0.2e1) * z * pow(x, 0.6e1) + 0.81e2 / 0.16000e5 * (mu + lambda / 0.2e1) * (y * y + z) * pow(x, 0.5e1) + ((12 * mu + 30 * lambda) * z * z + (48 * mu + 24 * lambda) * z + (396 * mu + 222 * lambda) * y * y + 0.144e3 * mu * y + (336 * mu) + (192 * lambda)) * pow(x, 0.4e1) / 0.512000e6 + (0.48e2 * y * (mu + 2 * lambda) * pow(z, 0.3e1) + (-550 * mu - 251 * lambda) * z * z + ((48 * mu + 96 * lambda) * pow(y, 0.3e1) + (-144 * mu - 72 * lambda) * y * y + mu + lambda) * z + (86 * mu + 159 * lambda) * y * y + (26112 * mu + 13536 * lambda) * y + (15364 * mu) + (7686 * lambda)) * pow(x, 0.3e1) / 0.512000e6 + ((0.72e2 * lambda * y * y + (162 * lambda) + (324 * mu)) * pow(z, 0.4e1) + ((16 * mu + 8 * lambda) * y - (3 * mu) - (6 * lambda)) * pow(z, 0.3e1) + (0.72e2 * lambda * pow(y, 0.4e1) + (36 * mu + 18 * lambda) * y * y + (6 * lambda + 8 * mu) * y + (96 * mu) + (48 * lambda)) * z * z + ((16 * lambda + 16 * mu) * pow(y, 0.3e1) + (5853 * lambda + 186 * mu) * y * y + (-144 * mu - 72 * lambda) * y - (18 * mu) - (24 * lambda)) * z + (108 * mu + 216 * lambda) * pow(y, 0.4e1) + (4 * mu + 2 * lambda) * pow(y, 0.3e1) + (72 * mu + 36 * lambda) * y * y + (7936 * mu + 4248 * lambda) * y + (230544 * mu) + (1040 * lambda)) * x * x / 0.512000e6 + (((24 * mu + 12 * lambda) * y * y + (-24 * mu - 30 * lambda) * y + (18 * mu) + (9 * lambda)) * pow(z, 0.4e1) + ((8 * lambda + 12 * mu) * y * y + (429 * mu) + (215 * lambda)) * pow(z, 0.3e1) + ((20 * lambda + 24 * mu) * pow(y, 0.4e1) + (-36 * mu - 18 * lambda) * pow(y, 0.3e1) + (4 * lambda + 7 * mu) * y * y + (162 * mu) + lambda) * z * z + ((8 * mu + 4 * lambda) * pow(y, 0.4e1) + (1434 * lambda + 1304 * mu) * y * y + (-1460 * lambda - 2880 * mu) * y + (13 * mu) - (953 * lambda)) * z + (109 * mu + 55 * lambda) * pow(y, 0.4e1) + 0.48e2 * mu * pow(y, 0.3e1) + (339 * mu + 170 * lambda) * y * y + (1470 * mu + 798 * lambda) * y + (32356 * mu) + (19400 * lambda)) * x / 0.512000e6 + ((-36 * mu - 36 * lambda) * y * y - (162 * mu) - (81 * lambda)) * pow(z, 0.5e1) / 0.512000e6 + ((644 * mu + 322 * lambda) * y - (480 * mu)) * pow(z, 0.4e1) / 0.512000e6 + ((-48 * mu - 24 * lambda) * pow(y, 0.4e1) + (12 * mu + 2 * lambda) * pow(y, 0.3e1) + (-3 * mu - 6 * lambda) * y * y - (22 * mu) - (9 * lambda)) * pow(z, 0.3e1) / 0.512000e6 + ((642 * lambda + 968 * mu) * pow(y, 0.3e1) + (-2924 * mu - 1452 * lambda) * y * y + (98 * lambda - 22 * mu) * y - (36 * mu)) * z * z / 0.512000e6 + ((4 * mu + 2 * lambda) * pow(y, 0.5e1) + (-30 * lambda - 6 * mu) * pow(y, 0.4e1) - 0.3e1 * mu * y * y + (25522 * lambda + 26964 * mu) * y - (38456 * mu) - (120 * lambda)) * z / 0.512000e6 + (17 * mu + 3 * lambda) * pow(y, 0.4e1) / 0.512000e6 + (5044 * mu + 1842 * lambda) * pow(y, 0.3e1) / 0.512000e6 + (800 * mu + 160 * lambda) * y * y / 0.512000e6 + (92 * mu + 80 * lambda) * y / 0.512000e6 + 0.11e2 / 0.800e3 * mu + lambda / 0.80e2;
			rhs(i, 2) = ((24 * mu + 12 * lambda) * z * z + 10 * lambda) * pow(y, 0.6e1) / 0.512000e6 + 0.3e1 / 0.64000e5 * (mu + lambda / 0.2e1) * z * x * pow(y, 0.5e1) + (((80 * mu + 40 * lambda) * pow(z, 4)) + ((55 * lambda + 104 * mu) * z * z) + ((1922 * mu + 964 * lambda) * z) + 0.24e2 * lambda * pow(x, 0.3e1) + (7 * lambda + 6 * mu) * x * x + 0.6e1 * lambda * x + lambda) * pow(y, 0.4e1) / 0.512000e6 + (0.96e2 * (mu + lambda / 0.2e1) * x * pow(z, 3) + ((72 * mu + 36 * lambda) * x * x + (52 * mu + 26 * lambda) * x + (207 * mu) - (9 * lambda)) * z + (805 * lambda + 963 * mu) * x + (160 * lambda)) * pow(y, 0.3e1) / 0.512000e6 + (((24 * mu + 12 * lambda) * pow(z, 6)) + ((50 * lambda + 100 * mu) * pow(z, 4)) + (-0.216e3 * mu * x * x - 0.84e2 * mu * x + (1606 * lambda) + (3204 * mu)) * pow(z, 3) + ((192 * mu + 72 * lambda) * pow(x, 0.3e1) + (60 * mu + 30 * lambda) * x * x + (4 * mu) + (6 * lambda)) * (z * z) + ((48 * lambda + 96 * mu) * pow(x, 0.3e1) + 0.20e2 * mu * x * x + 0.30e2 * mu * x + (1640 * mu) + (322 * lambda)) * z + 0.144e3 * lambda * pow(x, 0.6e1) + (-66 * lambda - 142 * mu) * x * x + (52 * mu + 308 * lambda) * x + (25754 * mu) + (12914 * lambda)) * y * y / 0.512000e6 + (0.24e2 * (mu + lambda / 0.2e1) * x * pow(z, 5) + ((40 * mu + 20 * lambda) * x - (2919 * mu) - (15 * lambda)) * pow(z, 3) + (-0.252e3 * mu * pow(x, 0.3e1) + (5802 * mu + 36 * lambda) * x * x + (3536 * mu + 1770 * lambda) * x + (160 * mu) + (320 * lambda)) * (z * z) + ((864 * mu + 432 * lambda) * pow(x, 0.5e1) + (24 * lambda + 168 * mu) * pow(x, 0.4e1) + (12 * mu + 6 * lambda) * pow(x, 0.3e1) + (704 * mu + 8 * lambda) * x + (320 * mu) + (160 * lambda)) * z + (72 * mu + 12 * lambda) * pow(x, 0.4e1) + 0.6e1 * mu * pow(x, 0.3e1) + 0.12e2 * mu * x + (1912 * mu) - (644 * lambda)) * y / 0.512000e6 + 0.9e1 / 0.512000e6 * pow(z, 6) * lambda + ((6 * mu + 3 * lambda) * x * x - 0.6e1 * lambda * x + lambda) * pow(z, 4) / 0.512000e6 + (0.24e2 * lambda * pow(x, 0.3e1) + (1440 * lambda) + (2880 * mu)) * pow(z, 3) / 0.512000e6 + (0.144e3 * lambda * pow(x, 0.6e1) + (-8638 * mu + 6 * lambda) * x * x + (-1448 * mu + 316 * lambda) * x + (46 * lambda) + (12986 * mu)) * (z * z) / 0.512000e6 + (0.4944e4 * mu * pow(x, 0.3e1) + (504 * mu + 250 * lambda) * x * x + (-724 * mu - 400 * lambda) * x + (80 * lambda) + (80 * mu)) * z / 0.512000e6 + (-1728 * mu - 864 * lambda) * pow(x, 0.5e1) / 0.512000e6 - 0.3e1 / 0.32000e5 * mu * pow(x, 0.4e1) + (3840 * mu + 960 * lambda) * pow(x, 0.3e1) / 0.512000e6 + 0.83e2 / 0.128000e6 * mu * x * x + (-20 * mu - 12 * lambda) * x / 0.512000e6 + mu / 0.1600e4 - lambda / 0.1600e4;
		}

		probl->rhs(sv, pts, 1, other);
		Eigen::MatrixXd diff = (other - rhs);

		REQUIRE(diff.array().abs().maxCoeff() < 1e-10);
	}
}
