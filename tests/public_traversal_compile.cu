// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// COMPILE ONLY: NVCC instantiation of the normal public API, not WP_NO_CRT.
// These kernels are not launched by CTest. If launched manually, provide a
// valid device BVH and an initialized device counter shared by all threads.
#include <cuda_runtime.h>
#include "cuBQL/traversal/fixedBoxQuery.h"
#include "cuBQL/traversal/fixedRadiusQuery.h"
#include "cuBQL/traversal/shrinkingRadiusQuery.h"
#include "cuBQL/traversal/rayQueries.h"

template<typename BVH>
__device__ void instantiate(BVH bvh, unsigned int *count)
{
  auto visit = [count] __device__ (unsigned int) {
    atomicAdd(count,1u); return CUBQL_CONTINUE_TRAVERSAL;
  };
  auto shrink = [count] __device__ (unsigned int) { atomicAdd(count,1u); return 10.f; };
  cuBQL::fixedBoxQuery::forEachPrim(
      visit,bvh,cuBQL::box3f(cuBQL::vec3f(-1),cuBQL::vec3f(1)));
  cuBQL::shrinkingRadiusQuery::forEachPrim(shrink,bvh,cuBQL::vec3f(0),10.f);
  cuBQL::ray3f ray(cuBQL::vec3f(0),cuBQL::vec3f(1,0,0),0,10);
  cuBQL::fixedRayQuery::forEachPrim(visit,bvh,ray);
  cuBQL::shrinkingRayQuery::forEachPrim(shrink,bvh,ray);
}

extern "C" __global__ void binary_public_probe(cuBQL::bvh3f bvh, unsigned int *count)
{
  instantiate(bvh,count);
  auto visit = [count] __device__ (unsigned int) {
    atomicAdd(count,1u); return CUBQL_CONTINUE_TRAVERSAL;
  };
  cuBQL::fixedRadiusQuery::forEachPrim(visit,bvh,cuBQL::vec3f(0),10.f);
  cuBQL::fixedRayQuery::forEachPrim(
      visit,bvh,cuBQL::AxisAlignedRay<0,1>(cuBQL::vec3f(0),0,10));
}

template<typename BVH>
__device__ void instantiateTwoLevel(BVH bvh, unsigned int *count)
{
  auto enter = [bvh] __device__ (cuBQL::ray3f &, BVH &blas, int) { blas = bvh; };
  auto leave = [] __device__ () {};
  auto shrink = [count] __device__ (unsigned int) { atomicAdd(count,1u); return 10.f; };
  cuBQL::ray3f ray(cuBQL::vec3f(0),cuBQL::vec3f(1,0,0),0,10);
  cuBQL::shrinkingRayQuery::twoLevel::forEachPrim(enter,leave,shrink,bvh,ray);
}

extern "C" __global__ void two_level_public_probe(
    cuBQL::bvh3f bvh, unsigned int *count) { instantiateTwoLevel(bvh,count); }
extern "C" __global__ void wide4_two_level_public_probe(
    cuBQL::WideBVH<float,3,4> bvh, unsigned int *count) { instantiateTwoLevel(bvh,count); }
extern "C" __global__ void wide8_two_level_public_probe(
    cuBQL::WideBVH<float,3,8> bvh, unsigned int *count) { instantiateTwoLevel(bvh,count); }

extern "C" __global__ void wide2_public_probe(
    cuBQL::WideBVH<float,3,2> bvh, unsigned int *count) { instantiate(bvh,count); }
extern "C" __global__ void wide4_public_probe(
    cuBQL::WideBVH<float,3,4> bvh, unsigned int *count) { instantiate(bvh,count); }
extern "C" __global__ void wide8_public_probe(
    cuBQL::WideBVH<float,3,8> bvh, unsigned int *count) { instantiate(bvh,count); }
