# IPC Toolkit (https://github.com/ipc-sim/ipc-toolkit)
# License: MIT

if(TARGET ipc::toolkit)
    return()
endif()

message(STATUS "Third-party: creating target 'ipc::toolkit'")

include(CPM)
CPMAddPackage(
	NAME "ipc-toolkit"
	GIT_REPOSITORY https://github.com/ipc-sim/ipc-toolkit.git
	GIT_TAG "f6df02035036629f4b7a526e577fdc25c1d29a94"
	OPTIONS "IPC_TOOLKIT_WITH_CUDA ${POLYFEM_WITH_CUDA}"
)
