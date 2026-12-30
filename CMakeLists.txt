# Detects whether this is a top-level project
get_directory_property(HAS_PARENT PARENT_DIRECTORY)
if(HAS_PARENT)
    set(POLYFEM_TOPLEVEL_PROJECT OFF)
else()
    set(POLYFEM_TOPLEVEL_PROJECT ON)
endif()

# Check required CMake version
set(REQUIRED_CMAKE_VERSION "3.25.0")
if(POLYFEM_TOPLEVEL_PROJECT)
    cmake_minimum_required(VERSION ${REQUIRED_CMAKE_VERSION})
    if(CMAKE_VERSION VERSION_GREATER_EQUAL "4.0.0")
        message(WARNING "CMake version is ${CMAKE_VERSION}, setting stuff for dependencies.")
        SET(CMAKE_POLICY_VERSION_MINIMUM ${REQUIRED_CMAKE_VERSION})
        set(POLYSOLVE_WITH_AMGCL OFF CACHE BOOL "Use AMGCL for solving linear systems")
    endif()
else()
    # Don't use cmake_minimum_required here to avoid implicitly overriding parent policies
    if(${CMAKE_VERSION} VERSION_LESS ${REQUIRED_CMAKE_VERSION})
        message(FATAL_ERROR "CMake required version to build PolyFEM is ${REQUIRED_CMAKE_VERSION}")
    endif()
endif()

# Include user-provided default options if available. We do that before the main
# `project()` so that we can define the C/C++ compilers from the option file.
if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/PolyFEMOptions.cmake)
    message(STATUS "Using local options file: ${CMAKE_CURRENT_SOURCE_DIR}/PolyFEMOptions.cmake")
    include(${CMAKE_CURRENT_SOURCE_DIR}/PolyFEMOptions.cmake)
endif()

# Enable ccache if available
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  option(POLYFEM_WITH_CCACHE "Enable ccache when building PolyFEM" ${POLYFEM_TOPLEVEL_PROJECT})
else()
  option(POLYFEM_WITH_CCACHE "Enable ccache when building PolyFEM" OFF)
endif()
if(POLYFEM_WITH_CCACHE AND CCACHE_PROGRAM)
  message(STATUS "Enabling Ccache support")
  set(ccacheEnv
    CCACHE_BASEDIR=${CMAKE_BINARY_DIR}
    CCACHE_SLOPPINESS=clang_index_store,include_file_ctime,include_file_mtime,locale,pch_defines,time_macros
  )
  foreach(lang IN ITEMS C CXX)
    set(CMAKE_${lang}_COMPILER_LAUNCHER
      ${CMAKE_COMMAND} -E env ${ccacheEnv} ${CCACHE_PROGRAM}
    )
  endforeach()
endif()

################################################################################
# CMake Policies
################################################################################

cmake_policy(SET CMP0054 NEW) # Only interpret if() arguments as variables or keywords when unquoted.
cmake_policy(SET CMP0076 NEW) # target_sources() command converts relative paths to absolute.
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
  cmake_policy(SET CMP0135 NEW) # Set the timestamps of all extracted contents to the time of the extraction.
endif()

################################################################################
project(PolyFEM DESCRIPTION "A polyvalent C++ FEM library" LANGUAGES C CXX)

# Polyfem options
set(POLYFEM_SMALL_N  80 CACHE STRING "Maximum length for stack-allocated vectors (gradient + Hessian).")
set(POLYFEM_BIG_N   1000 CACHE STRING "Maximum length for stack-allocated vectors (gradient only).")

# Polyfem options for enabling/disabling optional libraries
option(POLYFEM_WITH_APP "Generate the application with gui" OFF)
option(POLYFEM_WITH_CUDA "Build with cuda support" OFF)
option(POLYFEM_WITH_OPTIMIZATION "Build adjoint optimization support" ON)
option(POLYFEM_WITH_INFLATOR "Build the isolated microstructure inflator library" OFF)
option(POLYFEM_WITH_TESTS     "Build tests"                                 ON)
option(POLYFEM_WITH_CLIPPER   "Use clipper, necessary for polygonal bases"  ON)
option(POLYFEM_WITH_MMG       "Build MMG utils for remeshing"              OFF)
option(POLYFEM_WITH_TRIANGLE  "Build target igl_restricted::triangle"      OFF)
option(POLYFEM_WITH_MISO "Use miso-generated code for Jacobian check"       ON)
option(POLYFEM_WITH_OPENMP "Compile PolyFEM (and its dependents) with OpenMP, e.g. for multithreaded Eigen products" OFF)
option(POLYFEM_BUILD_DOCS     "Build documentation using Doxygen"          OFF)
option(POLYFEM_REGENERATE_AUTOGEN    "Generate the python autogen files" OFF)
set(POLYFEM_THREADING "TBB" CACHE STRING "Multithreading library to use (options: CPP, TBB, NONE)")
set_property(CACHE POLYFEM_THREADING PROPERTY STRINGS "CPP" "TBB" "NONE")
option(POLYFEM_CODE_COVERAGE "Enable coverage reporting" OFF)
option(POLYFEM_WITH_PYTHON "Enable Python interpreter support" ON)
option(POLYFEM_SILENCE_DEP_WARNINGS "Silence all compiler warnings for dependencies" OFF)
option(POLYFEM_PORTABLE_BUILD "Avoid host-specific CPU instruction flags in dependencies" OFF)

if(POLYFEM_WITH_OPTIMIZATION AND NOT POLYFEM_WITH_MMG)
    message(STATUS "Enabling MMG because optimization support requires remeshing")
    set(POLYFEM_WITH_MMG ON CACHE BOOL "Build MMG utils for remeshing" FORCE)
endif()

if(POLYFEM_PORTABLE_BUILD)
    set(CMAKE_DISABLE_FIND_PACKAGE_AVX ON CACHE BOOL "Disable AVX autodetection for portable builds" FORCE)

    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        set(SIMD_C_FLAGS "-msse4.2" CACHE STRING "Flags used for compiling C programs with SIMD support" FORCE)
        set(SIMD_CXX_FLAGS "-msse4.2" CACHE STRING "Flags used for compiling C++ programs with SIMD support" FORCE)
    else()
        set(IPC_TOOLKIT_WITH_SIMD OFF CACHE BOOL "Enable SIMD" FORCE)
    endif()
endif()

add_library(polyfem_coverage_config INTERFACE)
if(POLYFEM_CODE_COVERAGE AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  # Add required flags (GCC & LLVM/Clang)
  target_compile_options(polyfem_coverage_config INTERFACE
    -g         # generate debug info
    --coverage # sets all required flags
  )
  target_link_options(polyfem_coverage_config INTERFACE --coverage)
endif()

# Set default minimum C++ standard
if(POLYFEM_TOPLEVEL_PROJECT)
    set(CMAKE_CXX_STANDARD 17 CACHE STRING "C++ standard to use" FORCE)
    set(CMAKE_CXX_STANDARD_REQUIRED ON CACHE BOOL "Require the selected C++ standard" FORCE)
    set(CMAKE_CXX_EXTENSIONS OFF CACHE BOOL "Disable compiler-specific C++ extensions" FORCE)
endif()

### Configuration
set(POLYFEM_SOURCE_DIR "${PROJECT_SOURCE_DIR}/src/polyfem")
set(POLYFEM_INCLUDE_DIR "${PROJECT_SOURCE_DIR}/src")

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/polyfem/")
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake/recipes/")

# General CMake utils
include(polyfem_autogen)
include(polyfem_cpm_cache)
include(polyfem_use_colors)

# Generate position independent code by default
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if (POLYFEM_SILENCE_DEP_WARNINGS)
  include(polyfem_silence_dep_warnings)
endif()

################################################################################
# Polyfem library
################################################################################

# Add an empty library and fill in the list of sources in `src/CMakeLists.txt`.
add_library(polyfem)
add_library(polyfem::polyfem ALIAS polyfem)

target_link_libraries(polyfem PUBLIC polyfem_coverage_config)

# Must be call in the same "CMakeLists.txt" where add_library(polyfem ...) is called
polyfem_autogen(polyfem eigs.py auto_eigs)
polyfem_autogen(polyfem p_bases.py auto_p_bases)
polyfem_autogen(polyfem q_bases.py auto_q_bases)
polyfem_autogen(polyfem elasticity_rhs.py auto_elasticity_rhs)

# Add source and header files to polyfem
add_subdirectory("${POLYFEM_SOURCE_DIR}")

# Public include directory for PolyFEM
target_include_directories(polyfem PUBLIC "${POLYFEM_INCLUDE_DIR}")

# Use C++17
target_compile_features(polyfem PUBLIC cxx_std_17)

# No limit yay
target_compile_definitions(polyfem PUBLIC -DEIGEN_STACK_ALLOCATION_LIMIT=0)

# 8MB
# target_compile_definitions(polyfem PUBLIC -DEIGEN_STACK_ALLOCATION_LIMIT=8388608)

# Max stack-size small vectors (for gradient and Hessian)
target_compile_definitions(polyfem PUBLIC -DPOLYFEM_SMALL_N=${POLYFEM_SMALL_N})
target_compile_definitions(polyfem PUBLIC -DPOLYFEM_BIG_N=${POLYFEM_BIG_N})

if(POLYFEM_WITH_OPTIMIZATION)
    target_compile_definitions(polyfem PUBLIC POLYFEM_WITH_OPTIMIZATION)
endif()


if (MSVC)
    add_compile_options(/bigobj)
endif ()

################################################################################
# CUDA
################################################################################

if (POLYFEM_WITH_CUDA)
  # If CMAKE_CUDA_ARCHITECTURES was not specified, set it to native.
  if(DEFINED CMAKE_CUDA_ARCHITECTURES)
    message(STATUS "CMAKE_CUDA_ARCHITECTURES was specified, skipping auto-detection")
  else()
    message(STATUS "CMAKE_CUDA_ARCHITECTURES was not specified, set it to native")
    set(CMAKE_CUDA_ARCHITECTURES "native")
  endif()
  message(STATUS "Targeting CUDA_ARCHITECTURES \"${CMAKE_CUDA_ARCHITECTURES}\"")

  # Enable CUDA support
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  # Enalbe CUDA support for libraries.
  set(IPC_TOOLKIT_WITH_CUDA ON)
  set(POLYSOLVE_WITH_CUDA ON)
endif()

################################################################################
# Required libraries
################################################################################

# polysolve
include(polysolve)
target_link_libraries(polyfem PUBLIC polysolve::polysolve)

# libigl
include(libigl)
target_link_libraries(polyfem PUBLIC igl::core igl::predicates)


# IPC Toolkit
include(ipc_toolkit)
target_link_libraries(polyfem PUBLIC ipc::toolkit)

# System libraries (threads and dynamic loading)
find_package(Threads REQUIRED)
target_link_libraries(polyfem PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

# OpenMP (opt-in)
if(POLYFEM_WITH_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(polyfem PUBLIC OpenMP::OpenMP_CXX)
endif()

if(MSVC OR MSYS)
    # Do not define min()/max() macros (they break std::min/std::max) and
    # expose M_PI and friends.
    target_compile_definitions(polyfem PUBLIC NOMINMAX _USE_MATH_DEFINES)
endif()

# Threading
if(POLYFEM_THREADING STREQUAL "CPP")
    # IPC Toolkit uses TBB internally even when PolyFEM uses C++ threads.
    target_link_libraries(polyfem PUBLIC TBB::tbb)
    target_compile_definitions(polyfem PUBLIC POLYFEM_WITH_CPP_THREADS)
    # These definitions help avoid problems with GCC using TBB backend
    target_compile_definitions(polyfem PUBLIC PSTL_USE_PARALLEL_POLICIES=0)
    target_compile_definitions(polyfem PUBLIC _GLIBCXX_USE_TBB_PAR_BACKEND=0)
elseif(POLYFEM_THREADING STREQUAL "TBB")
    include(onetbb)
    target_link_libraries(polyfem PUBLIC TBB::tbb)
    target_compile_definitions(polyfem PUBLIC -DPOLYFEM_WITH_TBB)
endif()


if(POLYFEM_WITH_TRIANGLE)
    target_link_libraries(polyfem PUBLIC igl_restricted::triangle)
    target_compile_definitions(polyfem PUBLIC -DPOLYFEM_WITH_TRIANGLE)
endif()

# SimpleBVH
include(simple_bvh)
target_link_libraries(polyfem PUBLIC simple_bvh::simple_bvh)

# MSHIO
include(mshio)
target_link_libraries(polyfem PUBLIC mshio)

if(TARGET SuiteSparse::SPQR)
    target_link_libraries(polyfem PRIVATE SuiteSparse::SPQR)
endif()

if(POLYFEM_WITH_ARMADILLO)
    include(armadillo)
    target_link_libraries(polyfem PRIVATE armadillo::armadillo)
    target_compile_definitions(polyfem PRIVATE -DPOLYFEM_WITH_ARMADILLO)
endif()

# Nanospline
include(nanospline)
target_link_libraries(polyfem PUBLIC nanospline)

# paraviewo (includes HDF5 and h5pp)
include(paraviewo)
target_link_libraries(polyfem PUBLIC paraviewo::paraviewo)

# Jacobian
if(POLYFEM_WITH_MISO)
    include(hocgv_miso)
    target_link_libraries(polyfem PRIVATE miso)
    target_compile_definitions(polyfem PUBLIC POLYFEM_WITH_MISO)
    # Jacobian.cpp computes with the interval arithmetic in tight's headers, which needs a compiler
    # that respects the rounding mode (tight aborts without it). hocgv-miso links tight privately,
    # so tight's own flag does not reach us: it is set here, for this file only.
    set_source_files_properties(src/polyfem/utils/Jacobian.cpp PROPERTIES
        COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/fp:strict,-frounding-math>")
endif()

# spdlog
include(spdlog)
target_link_libraries(polyfem PUBLIC spdlog::spdlog)

# TinyExpr library
include(tinyexpr)
target_link_libraries(polyfem PUBLIC tinyexpr::tinyexpr)

# JSON Specification Engine library
include(jse)
target_link_libraries(polyfem PUBLIC jse::jse)

# natsort library
include(natsort)
target_link_libraries(polyfem PUBLIC natsort::natsort)

# GLOB library
include(glob)
target_link_libraries(polyfem PUBLIC Glob::Glob)

# units
include(units)
target_link_libraries(polyfem PUBLIC units::units)

# YAML library
include(yaml)
target_link_libraries(polyfem PUBLIC yaml-cpp::yaml-cpp)



################################################################################
# JSON specifications
################################################################################

set(POLYFEM_JSON_SPEC_DIR "${PROJECT_SOURCE_DIR}/json-specs")
set(POLYFEM_GENERATED_INCLUDE_DIR "${PROJECT_BINARY_DIR}/generated")
set(POLYFEM_EMBEDDED_SPEC_DIR "${POLYFEM_GENERATED_INCLUDE_DIR}/polyfem/embedded_spec")

jse_add_spec(polyfem_spec
	ALIAS polyfem::spec
	INPUT "${POLYFEM_JSON_SPEC_DIR}/input-spec.json"
	OUTPUT "${POLYFEM_EMBEDDED_SPEC_DIR}/polyfem.hpp"
	LINK_SPECS polysolve::linear::spec polysolve::polysolve::spec
)

jse_add_spec(polyfem_opt_spec
	ALIAS polyfem::opt_spec
	INPUT "${POLYFEM_JSON_SPEC_DIR}/opt-input-spec.json"
	OUTPUT "${POLYFEM_EMBEDDED_SPEC_DIR}/polyfem_opt.hpp"
	LINK_SPECS polysolve::linear::spec polysolve::polysolve::spec
)

jse_add_spec(polyfem_objective_spec
	ALIAS polyfem::objective_spec
	INPUT "${POLYFEM_JSON_SPEC_DIR}/objective-spec.json"
	OUTPUT "${POLYFEM_EMBEDDED_SPEC_DIR}/polyfem_objective.hpp"
	LINK_SPECS polysolve::linear::spec polysolve::polysolve::spec
)

jse_add_spec(polyfem_dirichlet_spec
	ALIAS polyfem::dirichlet_spec
	INPUT "${POLYFEM_JSON_SPEC_DIR}/dirichlet-boundary-condition.json"
	OUTPUT "${POLYFEM_EMBEDDED_SPEC_DIR}/polyfem_dirichlet.hpp"
)

target_include_directories(polyfem PRIVATE "$<BUILD_INTERFACE:${POLYFEM_GENERATED_INCLUDE_DIR}>")
add_dependencies(polyfem polyfem_spec polyfem_opt_spec polyfem_objective_spec polyfem_dirichlet_spec)
target_link_libraries(polyfem PUBLIC polyfem::spec polyfem::opt_spec polyfem::objective_spec polyfem::dirichlet_spec)

################################################################################
# Optional libraries
################################################################################

if(POLYFEM_WITH_PYTHON)
    find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
    include(pybind11)
    target_link_libraries(polyfem PUBLIC pybind11::embed Python3::Python)
    target_compile_definitions(polyfem PUBLIC POLYFEM_WITH_PYTHON)
    target_compile_definitions(polyfem PUBLIC POLYFEM_PYTHON_EXECUTABLE="${Python3_EXECUTABLE}")
endif()

if(POLYFEM_WITH_INFLATOR)
    include(inflator)
    target_link_libraries(polyfem PRIVATE inflator::inflator)
    target_compile_definitions(polyfem PUBLIC POLYFEM_WITH_INFLATOR)
endif()

# # MMG wrapper
if(POLYFEM_WITH_MMG)
    include(mmg_remesh)
    target_link_libraries(polyfem PUBLIC mmg::mmg)
    target_compile_definitions(polyfem PUBLIC -DPOLYFEM_WITH_MMG)
endif()

if(POLYFEM_WITH_CLIPPER)
    include(clipper)
    target_link_libraries(polyfem PUBLIC clipper::clipper)
    target_compile_definitions(polyfem PUBLIC -DPOLYFEM_WITH_CLIPPER)
endif()

include(polyclipper)
target_link_libraries(polyfem PUBLIC PolyClipper::PolyClipper)

# Extra warnings (link this here so it has top priority)
include(polyfem_warnings)
target_link_libraries(polyfem PRIVATE polyfem::warnings)

################################################################################
# Polyfem binary
################################################################################

# Main executable
if(POLYFEM_TOPLEVEL_PROJECT)
    add_executable(${PROJECT_NAME}_bin src/polyfem/main.cpp)

    target_compile_features(${PROJECT_NAME}_bin PUBLIC cxx_std_14)

    target_link_libraries(${PROJECT_NAME}_bin PUBLIC polyfem::polyfem polyfem::warnings)

    include(cli11)
    target_link_libraries(${PROJECT_NAME}_bin PUBLIC CLI11::CLI11)

    add_executable(${PROJECT_NAME}_nc_mesh tools/generate_nc_mesh.cpp)
    target_include_directories(${PROJECT_NAME}_nc_mesh PRIVATE "${PROJECT_BINARY_DIR}/generated")
    target_link_libraries(${PROJECT_NAME}_nc_mesh PRIVATE polyfem::polyfem polyfem::warnings CLI11::CLI11)

    if(NOT (${CMAKE_VERSION} VERSION_LESS "3.6.0"))
        set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT ${PROJECT_NAME}_bin)
    endif()

    if(POLYFEM_BUILD_DOCS)
        # check if Doxygen is installed
        find_package(Doxygen)
        if (DOXYGEN_FOUND)
            add_custom_target(polyfem_doc_doxygen ALL
                COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                COMMENT "Generating API documentation with Doxygen"
                VERBATIM)
        else (DOXYGEN_FOUND)
            message("Doxygen need to be installed to generate the doxygen documentation")
        endif (DOXYGEN_FOUND)
    endif()
endif()

################################################################################
# Tests
################################################################################

# Compile extras only if this is a top-level project
if(POLYFEM_TOPLEVEL_PROJECT AND POLYFEM_WITH_TESTS)
    include(CTest)
    enable_testing()
    add_subdirectory(tests)
endif()


if(POLYFEM_WITH_APP)
    add_subdirectory(app)
endif()
