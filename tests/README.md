<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Traversal tests

From the cuBQL repository root:

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build
```

| Source files (under `tests/`) | CMake target / CTest name | What it covers |
| --- | --- | --- |
| `public_header_compile.cpp` | `cuBQL_header_<header>` (build only; one per header) | Compiles `fixedAnyShapeQuery.h`, `fixedBoxQuery.h`, `fixedRadiusQuery.h`, `shrinkingRadiusQuery.h`, `rayQueries.h` independently. |
| `public_traversal_compile.cu` | `cuBQL_public_traversal_compile_only` (build only) | Instantiates the public queries covered at this stage with NVCC. |
