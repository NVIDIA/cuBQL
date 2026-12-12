// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Warp's NVRTC path compiles the smoke-test calls with WP_NO_CRT.
// check_warp.py then launches this kernel and requires zero failures.
#define WP_NO_CRT
#include "builtin.h"

// Shared with the CPU and CUDA smoke tests: small BVHs, callbacks, and checks
// that call all seven extracted traversal cores. Including only the core
// headers would not instantiate those calls or give this kernel cases to run.
#include "traversal_smoke_cases.h"

extern "C" __global__ void cubql_warp_no_crt_probe(int *failures)
{
  if (blockIdx.x || blockIdx.y || blockIdx.z ||
      threadIdx.x || threadIdx.y || threadIdx.z) return;
  *failures = traversal_smoke_tests::run();
}
