// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#if defined(__CUDACC__) || defined(__HIPCC__)
#define CUBQL_DEVICE_CORE_CALLABLE __host__ __device__
#else
#define CUBQL_DEVICE_CORE_CALLABLE
#endif

namespace cuBQL { namespace shrinkingRayQuery { namespace twoLevel { namespace device {

using uint32_t = unsigned int;
static_assert(sizeof(uint32_t) == 4 && uint32_t(-1) == 0xffffffffu,
              "cuBQL traversal requires a 32-bit unsigned integer");

// Match math/math.h: device scalar builtins, host standard-library rules.
template<typename T>
CUBQL_DEVICE_CORE_CALLABLE inline T min(T a, T b)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return ::min(a,b);
#else
  return b < a ? b : a;
#endif
}

// This is primitive expansion only; TLAS/BLAS traversal remains in the public header.
template<typename T, typename IntersectPrimLambda>
CUBQL_DEVICE_CORE_CALLABLE inline T forEachPrim(
    const IntersectPrimLambda &intersectPrim, const uint32_t *primIDs, int offset, int count,
    T currentTMax)
{
  for (int i = 0; i < count; ++i) {
    int primIdx = offset+i;
    if (primIDs) primIdx = primIDs[primIdx];
    currentTMax = min(currentTMax,intersectPrim(primIdx));
  }
  return currentTMax;
}
}}}}
#undef CUBQL_DEVICE_CORE_CALLABLE
