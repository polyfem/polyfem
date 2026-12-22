# misolib (https://gitlab.com/minimize-solve/misolib)
# License: none specified upstream

if(TARGET misolib::misolib)
    return()
endif()

message(STATUS "Third-party: creating target 'misolib::misolib'")

include(CPM)
CPMAddPackage("gl:minimize-solve/misolib#eb707d9503c0eaab0187f9ff03389e6160615d21")
