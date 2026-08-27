cmake_minimum_required(VERSION 3.17)

# Project name and version
project(Accel-Sim
        VERSION 1.2.0 
        DESCRIPTION "Accel-Sim" 
        HOMEPAGE_URL https://github.com/accel-sim/accel-sim-framework
        LANGUAGES CXX)

# Specify the C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Enable position-independent code for all targets (required for shared libraries/Python module)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if($ENV{ACCELSIM_CONFIG} STREQUAL "debug")
    set(CMAKE_BUILD_TYPE Debug)
else()
    set(CMAKE_BUILD_TYPE Release)
endif()

# Remove -DNDEBUG from Release and RelWithDebInfo to keep assertions enabled
string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
string(REPLACE "-DNDEBUG" "" CMAKE_CXX_FLAGS_RELWITHDEBINFO "${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")

# check envrionment variable string compare
if(${CMAKE_BUILD_TYPE} STREQUAL "Debug" OR ${CMAKE_BUILD_TYPE} STREQUAL "RelWithDebInfo")
    add_compile_definitions(DEBUG=1)
    # add_compile_options(-Wall -O0 -g3 -fPIC)
else()
    add_compile_definitions(DEBUG=0)
endif()

# Uncomment to enable debug symbols and frame pointers for profiling (perf, gdb, vtune)
# add_compile_options(-g -fno-omit-frame-pointer)

# run command
execute_process(
    COMMAND git log --abbrev-commit -n 1
    COMMAND head -1
    COMMAND sed -re "s/commit (.*)/\\1/"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE GIT_COMMIT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    )
execute_process(
    COMMAND git diff --numstat
    COMMAND wc
    COMMAND sed -re "s/^\\s+([0-9]+).*/\\1./"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE GIT_FILES_CHANGED_A
    OUTPUT_STRIP_TRAILING_WHITESPACE
    )
execute_process(
    COMMAND git diff --numstat --cached
    COMMAND wc
    COMMAND sed -re "s/^\\s+([0-9]+).*/\\1/"
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    OUTPUT_VARIABLE GIT_FILES_CHANGED
    OUTPUT_STRIP_TRAILING_WHITESPACE
    )
execute_process(
    COMMAND date +"%y-%m-%d-%H-%M-%S"
    OUTPUT_VARIABLE TIME
    OUTPUT_STRIP_TRAILING_WHITESPACE
    )
string(REPLACE "\"" "" TIME ${TIME})
set(ACCELSIM_BUILD accelsim-commit-${GIT_COMMIT}_modified_${GIT_FILES_CHANGED_A}${GIT_FILES_CHANGED}_${TIME})

file(WRITE ${CMAKE_BINARY_DIR}/accelsim_version.h "const char *g_accelsim_version=\"${ACCELSIM_BUILD}\";")

add_subdirectory($ENV{GPGPUSIM_ROOT})
add_subdirectory(trace-driven)
add_subdirectory(trace-parser)
add_subdirectory(extern/pybind11)


include_directories($ENV{CUDA_INSTALL_PATH}/include)
include_directories($ENV{GPGPUSIM_ROOT}/libcuda)
include_directories($ENV{GPGPUSIM_ROOT}/src)
include_directories(${CMAKE_BINARY_DIR})
include_directories(ISA_Def)
include_directories(trace-driven)
include_directories(trace-parser)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../util/tracer_nvbit/tracer_tool)


add_executable(accel-sim.out accel-sim.cc main.cc)
add_library(dysharp_extension OBJECT
    dysharp/dysharp_tracker.cc
    dysharp/dysharp_accelsim_runtime.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/../../booksim2/src/dysharp_switch.cpp)
target_include_directories(dysharp_extension PUBLIC
    dysharp
    ${CMAKE_CURRENT_SOURCE_DIR}/../../booksim2/src
    $ENV{GPGPUSIM_ROOT}/src)
target_sources(accel-sim.out PRIVATE $<TARGET_OBJECTS:dysharp_extension>)
target_link_libraries(accel-sim.out PUBLIC cuda ptxsim gpgpusim intersim accelwattch entrypoint)
target_link_libraries(accel-sim.out PUBLIC -lm -lz -lGL -pthread)
target_link_libraries(accel-sim.out PUBLIC trace-driven trace-parser)

pybind11_add_module(accel_sim ./accel-sim.cc ./python_wrapper/python_wrapper.cc)
target_sources(accel_sim PRIVATE $<TARGET_OBJECTS:dysharp_extension>)
target_link_libraries(accel_sim PRIVATE cuda ptxsim gpgpusim intersim accelwattch entrypoint)
target_link_libraries(accel_sim PRIVATE trace-driven trace-parser)

find_program(STUBGEN_EXECUTABLE NAMES stubgen
             HINTS $ENV{HOME}/.local/bin)
if(STUBGEN_EXECUTABLE)
    add_custom_target(gen_pyi ALL
        COMMAND ${STUBGEN_EXECUTABLE} -m accel_sim -o .
        DEPENDS accel_sim
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
        )
else()
    add_custom_target(gen_pyi ALL
        COMMAND ${CMAKE_COMMAND} -E echo
                "stubgen not installed - Python module built without .pyi"
        DEPENDS accel_sim
        )
endif()


install(TARGETS accel-sim.out DESTINATION ${CMAKE_SOURCE_DIR}/bin/$ENV{ACCELSIM_CONFIG})
