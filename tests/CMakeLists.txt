# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if (CUBQL_HAVE_CUDA)
  add_executable(cubql_morton_sort_range morton_sort_range.cu)
  target_link_libraries(cubql_morton_sort_range PRIVATE cuBQL)
  target_compile_definitions(cubql_morton_sort_range PRIVATE CUBQL_HAVE_CUDA=1)
  set_target_properties(cubql_morton_sort_range PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  add_test(NAME cubql_morton_sort_range COMMAND cubql_morton_sort_range)
endif()

foreach(header fixedAnyShapeQuery fixedBoxQuery fixedRadiusQuery shrinkingRadiusQuery rayQueries)
  add_library(cuBQL_header_${header} OBJECT public_header_compile.cpp)
  target_include_directories(cuBQL_header_${header} PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_definitions(cuBQL_header_${header} PRIVATE
    CUBQL_TEST_HEADER="cuBQL/traversal/${header}.h")
  target_compile_features(cuBQL_header_${header} PRIVATE cxx_std_17)
endforeach()

if (CUBQL_HAVE_CUDA)
  add_library(cuBQL_public_traversal_compile_only OBJECT public_traversal_compile.cu)
  target_include_directories(cuBQL_public_traversal_compile_only PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(cuBQL_public_traversal_compile_only PRIVATE
    $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--extended-lambda>)
endif()
