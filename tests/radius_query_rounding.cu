// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! makes sure that radius queries find a point that is inside the
    query ball by less than a float's rounding error. For that,
    fSqrDistance_rd must never return more than the exact distance;
    it must not return much less, either, or nothing gets culled */

#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include "cuBQL/bvh.h"
#include "cuBQL/traversal/fixedRadiusQuery.h"
#include "cuBQL/traversal/shrinkingRadiusQuery.h"
#include <cstdio>
#include <random>
#include <vector>

// no 'using namespace cuBQL': with recent CUDA versions, cuBQL::cuda
// then clashes with ::cuda in the code that nvcc generates
template<int D> using vec = cuBQL::vec_t<float,D>;
template<int D> using box = cuBQL::box_t<float,D>;
template<int D> using binary_bvh = cuBQL::bvh_t<float,D>;
template<int D> using wide_bvh = cuBQL::WideBVH<float,D,4>;

/*! everything that can go wrong for a given point; the wide BVH
    comes last because it is checked only on the device */
enum { FIXED_MISSED, SHRINKING_MISSED, TOO_LARGE, TOO_SMALL, WIDE_MISSED,
       NUM_CHECKS };
const char *const checkNames[NUM_CHECKS]
= { "missed by fixedRadiusQuery", "missed by shrinkingRadiusQuery",
    "fSqrDistance_rd too large", "fSqrDistance_rd too small",
    "missed by wide shrinkingRadiusQuery" };

template<int D> __cubql_both
double exactSqrDistance(vec<D> a, vec<D> b)
{
  double sum = 0.;
  for (int i=0;i<D;i++)
    sum += (double(a[i])-b[i])*(double(a[i])-b[i]);
  return sum;
}

/*! square radius of the smallest ball around 'query' that still has
    'point' inside */
template<int D> __cubql_both
float smallestSqrRadius(vec<D> point, vec<D> query)
{
  double exact = exactSqrDistance(point,query);
  float sqrRadius = float(exact);
  return sqrRadius <= exact ? nextafterf(sqrRadius,CUBQL_INF) : sqrRadius;
}

template<int D> __cubql_both
bool foundByFixed(binary_bvh<D> bvh,
                  vec<D> query, float sqrRadius, uint32_t pointID)
{
  bool found = false;
  auto perPrim = [&](uint32_t primID) {
    found |= (primID == pointID);
    return CUBQL_CONTINUE_TRAVERSAL;
  };
  cuBQL::fixedRadiusQuery::forEachPrim(perPrim,bvh,query,sqrRadius);
  return found;
}

template<typename BVH, int D> __cubql_both
bool foundByShrinking(BVH bvh,
                      vec<D> query, float sqrRadius, uint32_t pointID)
{
  bool found = false;
  auto perPrim = [&](uint32_t primID) {
    found |= (primID == pointID);
    return sqrRadius;
  };
  cuBQL::shrinkingRadiusQuery::forEachPrim(perPrim,bvh,query,sqrRadius);
  return found;
}

/*! returns a bit mask of the checks that failed for given point, which
    is prim 'pointID' in the bvh */
template<int D> __cubql_both
int check(binary_bvh<D> bvh, vec<D> point, vec<D> query, uint32_t pointID)
{
  const float  sqrRadius = smallestSqrRadius(point,query);
  const double exact     = exactSqrDistance(point,query);

  box<D> pointBox(point), queryBox(query);
  const float pointPoint = fSqrDistance_rd(query,point);
  const float pointToBox = fSqrDistance_rd(query,pointBox);
  const float boxToBox   = fSqrDistance_rd(queryBox,pointBox);

  // doubles have their own overloads
  cuBQL::vec_t<double,D> pointD, queryD;
  for (int i=0;i<D;i++) { pointD[i] = point[i]; queryD[i] = query[i]; }
  const float pointToBoxD
    = fSqrDistance_rd(queryD,cuBQL::box_t<double,D>(pointD));

  const double tooSmall = exact*(1.-2e-6);
  int failed = 0;
  if (!foundByFixed(bvh,query,sqrRadius,pointID))
    failed |= 1<<FIXED_MISSED;
  if (!foundByShrinking(bvh,query,sqrRadius,pointID))
    failed |= 1<<SHRINKING_MISSED;
  if (pointPoint > exact || pointToBox > exact || boxToBox > exact)
    failed |= 1<<TOO_LARGE;
  if (pointPoint < tooSmall || pointToBox < tooSmall || boxToBox < tooSmall
      || pointToBoxD < tooSmall)
    failed |= 1<<TOO_SMALL;
  return failed;
}

template<int D>
__global__ void checkOnDevice(binary_bvh<D> bvh,
                              wide_bvh<D> wideBVH,
                              const vec<D> *points,
                              const vec<D> *queries,
                              int numPoints,
                              int *failed)
{
  int tid = threadIdx.x+blockIdx.x*blockDim.x;
  if (tid >= numPoints) return;

  vec<D> point = points[tid], query = queries[tid];
  failed[tid] = check(bvh,point,query,tid);
  if (!foundByShrinking(wideBVH,query,smallestSqrRadius(point,query),tid))
    failed[tid] |= 1<<WIDE_MISSED;
}

bool report(const char *where, int D, int makeLeafThreshold,
            const std::vector<int> &failed, int numChecks)
{
  bool ok = true;
  for (int i=0;i<numChecks;i++) {
    int numFailed = 0;
    for (int f : failed) numFailed += (f >> i) & 1;
    if (numFailed)
      printf("  %s: %i of %i\n",checkNames[i],numFailed,(int)failed.size());
    ok = ok && !numFailed;
  }
  printf("%s, %iD, makeLeafThreshold %i: %s\n",
         where,D,makeLeafThreshold,ok?"ok":"FAILED");
  return ok;
}

/*! one query next to each point, on both device and host */
template<int D>
bool test(int makeLeafThreshold)
{
  int numPoints = 100000;

  vec<D> *points = 0, *queries = 0;
  box<D> *boxes = 0;
  int *d_failed = 0;
  CUBQL_CUDA_CALL(MallocManaged((void**)&points,numPoints*sizeof(*points)));
  CUBQL_CUDA_CALL(MallocManaged((void**)&queries,numPoints*sizeof(*queries)));
  CUBQL_CUDA_CALL(MallocManaged((void**)&boxes,numPoints*sizeof(*boxes)));
  CUBQL_CUDA_CALL(MallocManaged((void**)&d_failed,numPoints*sizeof(int)));

  std::mt19937 rng(D);
  std::uniform_real_distribution<float> position(0.f,1.f), offset(-.01f,.01f);
  for (int i=0;i<numPoints;i++) {
    for (int d=0;d<D;d++) {
      points[i][d]  = position(rng);
      queries[i][d] = points[i][d]+offset(rng);
    }
    boxes[i] = box<D>(points[i]);
  }

  cuBQL::BuildConfig config(makeLeafThreshold);
  binary_bvh<D> bvh;
  wide_bvh<D> wideBVH;
  cuBQL::gpuBuilder(bvh,(const box<D>*)boxes,numPoints,config);
  cuBQL::gpuBuilder(wideBVH,(const box<D>*)boxes,numPoints,config);
  checkOnDevice<<<cuBQL::divRoundUp(numPoints,1024),1024>>>
    (bvh,wideBVH,points,queries,numPoints,d_failed);
  CUBQL_CUDA_SYNC_CHECK();
  std::vector<int> failed(d_failed,d_failed+numPoints);
  bool ok = report("device",D,makeLeafThreshold,failed,NUM_CHECKS);
  cuBQL::cuda::free(bvh);
  cuBQL::cuda::free(wideBVH);

  // there is no host builder for wide BVHs
  cuBQL::cpuBuilder(bvh,(const box<D>*)boxes,numPoints,config);
  for (int i=0;i<numPoints;i++)
    failed[i] = check(bvh,points[i],queries[i],i);
  ok = report("host",D,makeLeafThreshold,failed,WIDE_MISSED) && ok;
  cuBQL::cpu::freeBVH(bvh);

  CUBQL_CUDA_CALL(Free(points));
  CUBQL_CUDA_CALL(Free(queries));
  CUBQL_CUDA_CALL(Free(boxes));
  CUBQL_CUDA_CALL(Free(d_failed));
  return ok;
}

int main(int, char **)
{
  bool ok = true;
  for (int makeLeafThreshold : { 1,16 }) {
    ok = test<2>(makeLeafThreshold) && ok;
    ok = test<3>(makeLeafThreshold) && ok;
    ok = test<4>(makeLeafThreshold) && ok;
    ok = test<6>(makeLeafThreshold) && ok;
  }
  return ok ? 0 : 1;
}
