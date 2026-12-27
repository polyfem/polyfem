# libigl (https://github.com/libigl/libigl)
# License: MPL

#
# Copyright 2020 Adobe. All rights reserved.
# This file is licensed to you under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy
# of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under
# the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR REPRESENTATIONS
# OF ANY KIND, either express or implied. See the License for the specific language
# governing permissions and limitations under the License.
#

if(TARGET igl::core)
    return()
endif()

message(STATUS "Third-party: creating target 'igl::core'")

set(LIBIGL_PREDICATES ON CACHE BOOL "Use exact predicates" FORCE)

include(CMakeDependentOption)
cmake_dependent_option(LIBIGL_RESTRICTED_TRIANGLE "Build target igl_restricted::triangle" ON "POLYFEM_WITH_TRIANGLE" ON)

include(CPM)
# libigl main, with two fixes this build needs:
#   - libigl#2615: Shewchuk's predicates are included as <libigl_predicates.h>, since hypre also has a
#     predicates.h on the include path, and the SVD preamble includes xmmintrin.h.
#   - libigl#2614: igl::parallel_for no longer hangs in a process forked after its first use.
CPMAddPackage(
    NAME libigl
    GITHUB_REPOSITORY "libigl/libigl"
    GIT_TAG "6ef11ac680bb75910698443206ef8de21899f03d"
)
