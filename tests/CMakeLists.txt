# ###############################################################################
# Tests
# ###############################################################################

set(test_sources
  test_assembler.cpp
  test_bases.cpp
  test_bernstein_validity.cpp
  test_clipping.cpp
  test_cmesh.cpp
  test_mesh3d_storage.cpp
  test_mesh_geometry.cpp
  test_mesh_readers.cpp
  test_mmg_remesh.cpp
  test_collision_proxy.cpp
  test_contact_forms.cpp
  test_geometry_utils.cpp
  test_growth_elasticity.cpp
  test_growth_law.cpp
  test_hdf5.cpp
  test_interpolation.cpp
  test_jacobian.cpp
  test_jensen_amips.cpp
  test_matrix.cpp
  test_ncmesh.cpp
  test_normal.cpp
  test_navier_stokes_forms.cpp
  test_output.cpp
  test_periodic_boundary.cpp
  test_problem.cpp
  test_quadratic_penalty.cpp
  test_quadrature.cpp
  test_rbf.cpp
  test_tbb.cpp
  test_time_integrators.cpp
  test_utils.cpp
  test_varform_factory.cpp
  verify_run.cpp
  test_hgo_dispersion.cpp
)

if(POLYFEM_WITH_OPTIMIZATION)
  list(APPEND test_sources
    test_diff.cpp
    test_opt.cpp
    test_form_derivatives.cpp
    test_parametrizations.cpp
  )
endif()

add_executable(unit_tests ${test_sources})
# set_property(TARGET unit_tests PROPERTY COMPILE_WARNING_AS_ERROR ON)

################################################################################
# Required Libraries
################################################################################

target_link_libraries(unit_tests PUBLIC polyfem::polyfem)

include(polyfem_warnings)
target_link_libraries(unit_tests PUBLIC polyfem::warnings)

include(catch2)
target_link_libraries(unit_tests PUBLIC Catch2::Catch2WithMain)

include(finite_diff)
target_link_libraries(unit_tests PUBLIC finitediff::finitediff)

include(polyfem_data)
target_link_libraries(unit_tests PUBLIC polyfem::data)

include(polyfem_pref)
target_link_libraries(unit_tests PUBLIC polyfem::pref)

include(polyfem_polyspline)
target_link_libraries(unit_tests PUBLIC polyfem::polyspline)

include(polyfem_diff)
target_link_libraries(unit_tests PUBLIC polyfem::diff)

# The Jacobian tests walk miso's generated subdomains directly, to check that
# their subdivision numbering matches polyfem's quadrature refinement.
if(TARGET miso)
    target_link_libraries(unit_tests PRIVATE miso)
    polyfem_use_miso_intervals(unit_tests "${CMAKE_CURRENT_SOURCE_DIR}/test_jacobian.cpp")
endif()

################################################################################
# Compiler options
################################################################################

target_compile_definitions(unit_tests PUBLIC -DPOLYFEM_TEST_DIR=\"${CMAKE_SOURCE_DIR}/tests\")
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(POLYFEM_TEST_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}" CACHE FILEPATH "Python executable used by integration tests")
target_compile_definitions(unit_tests PUBLIC
  POLYFEM_SOURCE_DIR=\"${CMAKE_SOURCE_DIR}\"
  POLYFEM_TEST_PYTHON_EXECUTABLE=\"${POLYFEM_TEST_PYTHON_EXECUTABLE}\")

target_compile_definitions(unit_tests PUBLIC CATCH_CONFIG_ENABLE_BENCHMARKING)

################################################################################
# Register tests
################################################################################

FetchContent_GetProperties(catch2)
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(Catch)

# Register tests
set(PARSE_CATCH_TESTS_ADD_TO_CONFIGURE_DEPENDS ON)
catch_discover_tests(unit_tests ADD_TAGS_AS_LABELS EXTRA_ARGS --rng-seed 1)

add_test(NAME package_json_hdf5
  COMMAND "${POLYFEM_TEST_PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_package_json_hdf5.py")
