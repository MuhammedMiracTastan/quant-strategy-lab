cmake_minimum_required(VERSION 3.18)
project(quant_strategy_lab_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_cpp_simulator cpp/simulator_bindings.cpp)
target_link_libraries(_cpp_simulator PRIVATE Threads::Threads)

if(MSVC)
    target_compile_options(_cpp_simulator PRIVATE /O2 /Ob2 /Oi /Ot /fp:precise /W4 /external:anglebrackets /external:W0 /EHsc)
else()
    target_compile_options(_cpp_simulator PRIVATE -O3 -fno-fast-math -Wall -Wextra -Wpedantic)
endif()

set_target_properties(_cpp_simulator PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/engine"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/engine"
)
