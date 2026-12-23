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
	GIT_TAG "d06fc84bb4d4b5a200c5b2100c8ed6313cbf8790"
	OPTIONS "IPC_TOOLKIT_WITH_CUDA OFF"
)
