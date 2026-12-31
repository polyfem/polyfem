# data (https://github.com/polyfem/polyfem-data)
# License: MIT

if(TARGET polyfem::polyspline)
    return()
endif()

include(ExternalProject)

set(POLYFEM_POLYSPLINE_DIR "${PROJECT_SOURCE_DIR}/polyspline-data/" CACHE PATH "Where should polyfem download and look for polyspline data?")


ExternalProject_Add(
    polyfem_polyspline_download
    PREFIX ${FETCHCONTENT_BASE_DIR}/polyfem-test-polyspline
    SOURCE_DIR ${POLYFEM_POLYSPLINE_DIR}
    # The fork until the pull request with these values is merged into polyfem/Poly-Spline-Finite-Element-Method
    GIT_REPOSITORY https://github.com/danielepanozzo/Poly-Spline-Finite-Element-Method
    GIT_TAG 0a6ceece1e2574ec87ccdee09f3679af4ad9e17a
    CONFIGURE_COMMAND ""
    BUILD_COMMAND ""
    INSTALL_COMMAND ""
    LOG_DOWNLOAD ON
)

# Create a dummy target for convenience
add_library(polyfem_polyspline INTERFACE)
add_library(polyfem::polyspline ALIAS polyfem_polyspline)

add_dependencies(polyfem_polyspline polyfem_polyspline_download)

target_compile_definitions(polyfem_polyspline INTERFACE POLYFEM_POLYSPLINE_DIR=\"${POLYFEM_POLYSPLINE_DIR}\")
