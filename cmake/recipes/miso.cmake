# miso (the miso2 repository on GitLab; it replaces the old miso entirely): robust
# solve, minimize and earliest-time searches over polynomials in
# Bernstein form, with interval arithmetic and branch and bound. It certifies
# the Jacobian determinant of an element (polyfem::miso in
# src/polyfem/miso/Validity.cpp). It brings its own interval library (tight).
#
# miso is C++20 and sets -frounding-math (GCC, clang) or /fp:strict (MSVC) on
# its interface; tight sets the flags of the SIMD instruction set it is
# configured for (its cache variable TIGHT_SIMD: AUTO, AVX2, SSE2, ARMNEON or
# NONE; AUTO, the default, picks the configuring machine's). Every target
# linking miso compiles with them, which is why only the one translation unit in
# src/polyfem/miso links it. A portable build asks for SSE2 on x86-64, which
# every x86-64 processor runs.

if(TARGET miso2::miso2)
    return()
endif()

message(STATUS "Third-party: creating target 'miso2::miso2'")

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _miso_processor)
if(POLYFEM_PORTABLE_BUILD AND _miso_processor MATCHES "^(x86_64|amd64)$" AND NOT DEFINED TIGHT_SIMD)
    set(TIGHT_SIMD "SSE2" CACHE STRING "SIMD instruction set of tight and miso (AUTO, AVX2, SSE2, ARMNEON, NONE)")
endif()

include(CPM)
CPMAddPackage("gl:minimize-solve/miso2#43a82c22b122d2fb5b566b84fec854d88c8c9b51")
