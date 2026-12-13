# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if (CUBQL_HAVE_CUDA OR CUBQL_HAVE_HIP)
  add_executable(cubql_morton_sort_range morton_sort_range.cu)
  if (CUBQL_USE_HIP)
    set_source_files_properties(morton_sort_range.cu PROPERTIES LANGUAGE HIP)
  endif()
  target_link_libraries(cubql_morton_sort_range PRIVATE cuBQL)
  target_compile_definitions(cubql_morton_sort_range PRIVATE CUBQL_HAVE_CUDA=1)
  set_target_properties(cubql_morton_sort_range PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  add_test(NAME cubql_morton_sort_range COMMAND cubql_morton_sort_range)

  add_executable(cubql_builder_leaves builder_leaves.cu)
  if (CUBQL_USE_HIP)
    set_source_files_properties(builder_leaves.cu PROPERTIES LANGUAGE HIP)
  endif()
  target_link_libraries(cubql_builder_leaves PRIVATE cuBQL_cuda_float3)
  add_test(NAME cubql_builder_leaves COMMAND cubql_builder_leaves)
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)

foreach(header fixedAnyShapeQuery fixedBoxQuery fixedRadiusQuery shrinkingRadiusQuery rayQueries)
  add_library(cuBQL_header_${header} OBJECT public_header_compile.cpp)
  target_include_directories(cuBQL_header_${header} PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_definitions(cuBQL_header_${header} PRIVATE
    CUBQL_TEST_HEADER="cuBQL/traversal/${header}.h")
  target_compile_features(cuBQL_header_${header} PRIVATE cxx_std_17)
endforeach()

add_executable(cuBQL_traversal_smoke_cases traversal_smoke_cases.cpp)
target_include_directories(cuBQL_traversal_smoke_cases PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_features(cuBQL_traversal_smoke_cases PRIVATE cxx_std_17)
add_test(NAME cuBQL_traversal_smoke_cases COMMAND cuBQL_traversal_smoke_cases)
add_executable(cuBQL_public_traversal_regression public_traversal_regression.cpp)
target_include_directories(cuBQL_public_traversal_regression PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_features(cuBQL_public_traversal_regression PRIVATE cxx_std_17)
add_test(NAME cuBQL_public_traversal_regression COMMAND cuBQL_public_traversal_regression)
set_tests_properties(cuBQL_traversal_smoke_cases cuBQL_public_traversal_regression
  PROPERTIES LABELS "runtime;cpu")

add_test(NAME cuBQL_no_crt_nvrtc_compile_only
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_nvrtc.py
          ${PROJECT_SOURCE_DIR})
set_tests_properties(cuBQL_no_crt_nvrtc_compile_only PROPERTIES
  SKIP_RETURN_CODE 77 LABELS "compile-only;no-crt")

# Uses Warp's NVRTC compiler, so this also works without an NVCC toolchain.
option(CUBQL_RUN_WARP_TESTS "Compile and execute no-CRT tests through installed Warp" OFF)
set(CUBQL_WARP_TEST_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}" CACHE FILEPATH
    "Python interpreter with warp-lang installed for the optional integration test")
if (CUBQL_RUN_WARP_TESTS)
  add_test(NAME cuBQL_warp_no_crt
    COMMAND ${CUBQL_WARP_TEST_PYTHON_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_warp.py
            ${PROJECT_SOURCE_DIR})
  set_tests_properties(cuBQL_warp_no_crt PROPERTIES
    SKIP_RETURN_CODE 77 LABELS "runtime;gpu;warp;no-crt" RUN_SERIAL TRUE)
endif()

if (CUBQL_HAVE_CUDA)
  option(CUBQL_RUN_GPU_TESTS "Run traversal tests on a CUDA device" OFF)
  add_executable(cuBQL_traversal_smoke_gpu traversal_smoke_gpu.cu)
  target_include_directories(cuBQL_traversal_smoke_gpu PRIVATE ${PROJECT_SOURCE_DIR})
  if (CUBQL_RUN_GPU_TESTS)
    add_test(NAME cuBQL_traversal_smoke_gpu COMMAND cuBQL_traversal_smoke_gpu)
    set_tests_properties(cuBQL_traversal_smoke_gpu PROPERTIES
      SKIP_RETURN_CODE 77 LABELS "runtime;gpu")
  endif()
  # Object libraries are built for compilation coverage, never run by CTest.
  add_library(cuBQL_no_crt_device_cores_compile_only OBJECT no_crt_device_cores.cu)
  target_include_directories(cuBQL_no_crt_device_cores_compile_only PRIVATE ${PROJECT_SOURCE_DIR})
  add_library(cuBQL_public_traversal_compile_only OBJECT public_traversal_compile.cu)
  target_include_directories(cuBQL_public_traversal_compile_only PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(cuBQL_public_traversal_compile_only PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>)
endif()
