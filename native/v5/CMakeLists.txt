cmake_minimum_required(VERSION 3.22)
set(CMAKE_CUDA_ARCHITECTURES "86;89" CACHE STRING "Target compute capabilities")
project(ggf_v5 LANGUAGES CXX CUDA)

set(GGF_OPT_LEVEL 3 CACHE STRING "Optimization level, 0 to 3")
if(NOT GGF_OPT_LEVEL MATCHES "^[0-3]$")
	message(FATAL_ERROR "GGF_OPT_LEVEL must be 0 to 3")
endif()

add_library(ggf_v5 SHARED ggf_v5_path_a.cu ggf_v5_path_b.cu)
target_compile_options(ggf_v5 PRIVATE "-O${GGF_OPT_LEVEL}" -std=c++20
	"--ptxas-options=--opt-level=${GGF_OPT_LEVEL},--warn-on-spills,--warn-on-local-memory-usage,--warning-as-error")
