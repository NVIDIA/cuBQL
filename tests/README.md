<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Traversal tests

From the cuBQL repository root:

```sh
cmake -S . -B build -DBUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

| Source files (under `tests/`) | CMake target / CTest name | What it covers |
| --- | --- | --- |
| `traversal_smoke_cases.cpp`, `traversal_smoke_cases.h` | `cuBQL_traversal_smoke_cases` (both) | Runs the extracted cores on small binary and wide BVHs on CPU. |
| `public_header_compile.cpp` | `cuBQL_header_<header>` (build only; one per header) | Compiles each public traversal header independently. |
| `public_traversal_compile.cu` | `cuBQL_public_traversal_compile_only` (build only) | Instantiates public traversal templates with NVCC. |
| `no_crt_device_cores.cu`, `traversal_smoke_cases.h` | `cuBQL_no_crt_device_cores_compile_only` (build only) | Instantiates the extracted cores with NVCC. |
| `test_nvrtc.py`, `no_crt_device_cores.cu`, `traversal_smoke_cases.h` | `cuBQL_no_crt_nvrtc_compile_only` (CTest) | Verifies that the cores compile in NVRTC without standard-library headers. |
| `check_warp.py`, `warp_no_crt.cu`, `traversal_smoke_cases.h` | `cuBQL_warp_no_crt` (CTest) | Compiles the cores with Warp’s `WP_NO_CRT` JIT and runs the shared cases on a CUDA device. |

## Run the Warp integration test

On Linux with a CUDA GPU, install `warp-lang` in a virtual environment and run
the opt-in test. This example uses Warp 1.19.0, the version validated with these
tests. The Warp test does not need NVCC. You can add `-DCUBQL_DISABLE_CUDA=ON`
to skip cuBQL's native CUDA build; it does not disable Warp's GPU execution.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install warp-lang==1.19.0

cmake -S . -B build-warp -DBUILD_TESTING=ON \
  -DCUBQL_RUN_WARP_TESTS=ON \
  -DCUBQL_WARP_TEST_PYTHON_EXECUTABLE="$PWD/.venv/bin/python"
ctest --test-dir build-warp -R '^cuBQL_warp_no_crt$' --output-on-failure
```

The Warp test is skipped if Warp or a CUDA device is unavailable.
