# PolySolve (https://github.com/polyfem/polysolve)
# License: MIT

if(TARGET polysolve)
    return()
endif()

message(STATUS "Third-party: creating target 'polysolve'")

include(CPM)

CPMDeclarePackage(eigen NAME eigen GIT_REPOSITORY https://eigen.googlesource.com/mirror GIT_TAG 5.0.1 DOWNLOAD_ONLY ON)
# The head of polysolve's pull request 140 (step-acceptance-hooks): a problem may
# reject a step the line search accepts (is_step_acceptable, rejection_kept_problem).
# Move the pin to polysolve main once it merges.
CPMAddPackage("gh:polyfem/polysolve#f0e4b0598497e4c083c8debc2f8bbc5139316eb8")
