#include "SmallScene.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

using namespace polyfem;
using namespace polyfem::test;

TEST_CASE("small scenes reproduce a linear solution on every cell type", "[small_scene]")
{
	const Cell cell = GENERATE(Cell::Triangle, Cell::Quad, Cell::Tet, Cell::Hex, Cell::Prism);
	const bool is_volume = cell != Cell::Triangle && cell != Cell::Quad;
	CAPTURE(int(cell));

	const TempDirectory directory;
	json args = small_scene(directory.write("mesh.msh", grid_mesh(cell, 2)), {{"type", "Laplacian"}});
	args["boundary_conditions"]["dirichlet_boundary"] = json::array();
	for (int side = 1; side <= (is_volume ? 6 : 4); ++side)
		args["boundary_conditions"]["dirichlet_boundary"].push_back({{"id", side}, {"value", is_volume ? "1+x-2*y+3*z" : "1+x-2*y"}});

	const SceneResult result = run_scene(args);

	// The only free node is the center of the domain.
	REQUIRE(result.solution.size() == (is_volume ? 27 : 9));
	const double center = is_volume ? 2.0 : 0.5;
	CHECK((result.solution.array() - center).abs().minCoeff() == Catch::Approx(0).margin(1e-10));
	CHECK(result.solution.sum() == Catch::Approx(center * double(result.solution.size())));
}
