// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// COMPILE ONLY: NVCC and include-free NVRTC instantiate this kernel but do
// not launch it. WP_NO_CRT documents the consumer contract; the virtual-header
// NVRTC test, not this define alone, enforces the absence of CRT headers.
// If launched manually, result must point to one writable device integer.
#define WP_NO_CRT
#include "cuBQL/traversal/fixedAnyShapeQuery_device.h"
#include "cuBQL/traversal/shrinkingRadiusQuery_device.h"
#include "cuBQL/traversal/wideFixedAnyShapeQuery_device.h"
#include "cuBQL/traversal/wideShrinkingRadiusQuery_device.h"
#include "cuBQL/traversal/wideShrinkingRayQuery_device.h"
#include "cuBQL/traversal/twoLevelShrinkingRayQuery_device.h"
#include "cuBQL/traversal/shrinkingRayQuery_device.h"

#include "traversal_smoke_cases.h"
extern "C" __global__ void cubql_no_crt_device_cores_probe(int *result)
{
  // Only one thread writes the result, even if a larger grid is launched.
  if (blockIdx.x || blockIdx.y || blockIdx.z ||
      threadIdx.x || threadIdx.y || threadIdx.z) return;
  *result = traversal_smoke_tests::run();
}
