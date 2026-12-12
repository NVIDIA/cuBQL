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
| `public_traversal_regression.cpp` | `cuBQL_public_traversal_regression` (both) | Checks that the leaf and primitive APIs agree and that wrappers preserve behavior such as the returned ray bound. |
| `public_header_compile.cpp` | `cuBQL_header_<header>` (build only; one per header) | Compiles each public traversal header independently. |
| `public_traversal_compile.cu` | `cuBQL_public_traversal_compile_only` (build only) | Instantiates public traversal templates with NVCC. |
| `no_crt_device_cores.cu`, `traversal_smoke_cases.h` | `cuBQL_no_crt_device_cores_compile_only` (build only) | Instantiates the extracted cores with NVCC. |
| `test_nvrtc.py`, `no_crt_device_cores.cu`, `traversal_smoke_cases.h` | `cuBQL_no_crt_nvrtc_compile_only` (CTest) | Verifies that the cores compile in NVRTC without standard-library headers. |
| `traversal_smoke_gpu.cu`, `traversal_smoke_cases.h` | `cuBQL_traversal_smoke_gpu` (both) | Runs shared cases on a CUDA device. Enable the CTest entry with `-DCUBQL_RUN_GPU_TESTS=ON` in a CUDA-enabled build. |
| `check_warp.py`, `warp_no_crt.cu`, `traversal_smoke_cases.h` | `cuBQL_warp_no_crt` (CTest) | Compiles the cores with Warp’s `WP_NO_CRT` JIT and runs the shared cases on a CUDA device. |

## Binary shrinking-radius layout adapter

**Correctness.** `cuBQL_public_traversal_regression` compares the native and
adapter entry points on the same native BVH and primitive-ID buffers, with
the same queries and callbacks. It checks leaf slices, primitive visit
order, and early termination. Both entry points use the same traversal core,
so this comparison cannot detect a bug shared by both paths.

`layout_adapter_cases.h` also exercises a reordered node layout. Its packed
metadata check uses bit 40 of the 48-bit offset and a nonzero 16-bit count to
verify decoding without truncation or overlap. It does not use that offset
to index a BVH; inner-child indices remain 32-bit.

**Performance.** CTest does not measure adapter overhead. The separate GH200
benchmark compares the adapter against the unchanged no-CRT baseline using
the same native tree, queries, and callbacks.

## Run all tests, including GPU tests

The native CUDA and Warp traversal smoke tests are opt-in. To run both, use
a CUDA GPU, a CUDA toolkit with NVCC, and the Python environment with
`warp-lang` installed as shown below.

```sh
cmake -S . -B build-all -DBUILD_TESTING=ON \
  -DCUBQL_RUN_GPU_TESTS=ON \
  -DCUBQL_RUN_WARP_TESTS=ON \
  -DCUBQL_WARP_TEST_PYTHON_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build-all
ctest --test-dir build-all --output-on-failure
```

The build runs the compile-only targets; unfiltered CTest runs all registered
tests. Leave cuBQL's native CUDA build enabled for this configuration.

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
