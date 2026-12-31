# PolySolve (https://github.com/polyfem/polysolve)
# License: MIT

if(TARGET polysolve)
    return()
endif()

message(STATUS "Third-party: creating target 'polysolve'")

include(CPM)

CPMDeclarePackage(eigen NAME eigen GIT_REPOSITORY https://eigen.googlesource.com/mirror GIT_TAG 5.0.1 DOWNLOAD_ONLY ON)
# Polysolve's pull request 140 (step-acceptance-hooks), polysolve main plus one commit:
# the line search's step_along rounds once per coefficient (fma) and product_rounded_down
# caps the step, which the continuous inversion check's certificate rests on. Move the
# pin to polysolve main once it merges.
CPMAddPackage("gh:polyfem/polysolve#ad8fdaf07e7717ccba5fcd01a173aa8e11fa533d")
