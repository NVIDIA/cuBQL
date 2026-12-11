// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// CPU checks for public query contracts on small synthetic configurations.
#include "cuBQL/traversal/fixedBoxQuery.h"
#include "cuBQL/traversal/fixedRadiusQuery.h"
#include "cuBQL/traversal/shrinkingRadiusQuery.h"
#include "cuBQL/traversal/rayQueries.h"
#include <cstdio>
#include <vector>
#include <cstring>
#include <limits>

using namespace cuBQL;
static int failures = 0;
static void compare(const char *name, const std::vector<unsigned int> &a,
                    const std::vector<unsigned int> &b)
{
  if (a != b) {
    std::fprintf(stderr, "%s: callback sequence mismatch\n", name);
    ++failures;
  }
}

template<typename BVH> void queries(BVH bvh, int trial)
{
  const float radius = float(trial % 11);
  const vec3f point(float(trial % 3),0,0);
  const box3f box(point-vec3f(radius),point+vec3f(radius));
  std::vector<unsigned int> reference, actual;
  const bool stop = trial % 4 == 0;
  auto prim = [&](unsigned int id) {
    actual.push_back(id);
    return stop ? CUBQL_TERMINATE_TRAVERSAL : CUBQL_CONTINUE_TRAVERSAL;
  };
  auto leaf = [&](const uint32_t *ids, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      reference.push_back(ids[i]);
      if (stop) return CUBQL_TERMINATE_TRAVERSAL;
    }
    return CUBQL_CONTINUE_TRAVERSAL;
  };
  fixedBoxQuery::forEachLeaf(leaf,bvh,box);
  fixedBoxQuery::forEachPrim(prim,bvh,box);
  compare("fixed box",reference,actual);
  reference.clear(); actual.clear();
  auto shrinkPrim = [&](unsigned int id) {
    actual.push_back(id);
    return stop ? -1.f : float((id % 5) + 1);
  };
  auto shrinkLeaf = [&](const uint32_t *ids, size_t count) {
    float result = radius;
    for (size_t i = 0; i < count; ++i) {
      reference.push_back(ids[i]);
      const float next = stop ? -1.f : float((ids[i] % 5) + 1);
      result = min(result,next);
      if (BVH::node_width == 1 && next < 0) break;
    }
    return result;
  };
  shrinkingRadiusQuery::forEachLeaf(shrinkLeaf,bvh,point,radius);
  shrinkingRadiusQuery::forEachPrim(shrinkPrim,bvh,point,radius);
  compare("shrinking radius",reference,actual);
  reference.clear(); actual.clear();
  ray_t<float> ray;
  ray.origin = vec3f(-1,0,0);
  ray.direction = vec3f(1,0,0); // Also exercises zero-direction normalization.
  ray.tMin = 0;
  ray.tMax = radius;
  fixedRayQuery::forEachLeaf(leaf,bvh,ray);
  fixedRayQuery::forEachPrim(prim,bvh,ray);
  compare("fixed ray",reference,actual);
  reference.clear(); actual.clear();
  ray_t<float> actualRay = ray;
  auto rayPrim = [&](unsigned int id) {
    actual.push_back(id);
    return min(actualRay.tMax,float(id % 5 + 1));
  };
  auto rayLeaf = [&](const uint32_t *ids, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      reference.push_back(ids[i]);
      ray.tMax = min(ray.tMax,float(ids[i] % 5 + 1));
    }
    return ray.tMax;
  };
  const float leafTMax = shrinkingRayQuery::forEachLeaf(rayLeaf,bvh,ray);
  shrinkingRayQuery::forEachPrim(rayPrim,bvh,actualRay);
  compare("shrinking ray",reference,actual);
  if (leafTMax != ray.tMax || leafTMax != actualRay.tMax) {
    std::fprintf(stderr, "shrinking ray: final bound mismatch\n");
    ++failures;
  }
}

template<int W> void wide()
{
  using BVH = WideBVH<float,3,W>;
  typename BVH::Node nodes[2] = {};
  uint32_t ids[] = {9,4,7,3,1,8};
  BVH bvh;
  bvh.nodes = nodes; bvh.primIDs = ids;
  for (int trial = 0; trial < 100; ++trial) {
    for (int n = 0; n < 2; ++n)
      for (int c = 0; c < W; ++c) nodes[n].children[c].valid = false;
    for (int c = 0; c < 2; ++c) {
      auto &child = nodes[0].children[c];
      child.valid = true;
      const float x = float((trial + 3*c) % 7);
      child.bounds = box3f(vec3f(x,-1,-1),vec3f(x+1,1,1));
      child.offset = 2*c; child.count = 2;
    }
    if (trial % 2) {
      nodes[1].children[0] = nodes[0].children[0];
      nodes[0].children[0].count = 0;
      nodes[0].children[0].offset = 1;
    }
    queries(bvh,trial);
  }
}

static void binary()
{
  bvh3f::Node nodes[4] = {};
  uint32_t ids[] = {9,4,7,3};
  bvh3f bvh;
  bvh.nodes = nodes; bvh.primIDs = ids;
  nodes[0].admin.offset = 2; nodes[0].admin.count = 0;
  for (int trial = 0; trial < 100; ++trial) {
    for (int c = 0; c < 2; ++c) {
      const float x = float((trial + 3*c) % 7);
      nodes[2+c].bounds = box3f(vec3f(x,-1,-1),vec3f(x+1,1,1));
      nodes[2+c].admin.offset = 2*c; nodes[2+c].admin.count = 2;
    }
    queries(bvh,trial);
    std::vector<unsigned int> a,b;
    auto leaf = [&](const uint32_t *p, size_t n) {
      for (size_t i = 0; i < n; ++i) a.push_back(p[i]);
      return CUBQL_CONTINUE_TRAVERSAL;
    };
    auto prim = [&](unsigned int id) { b.push_back(id); return CUBQL_CONTINUE_TRAVERSAL; };
    fixedRadiusQuery::forEachLeaf(leaf,bvh,vec3f(0),float(trial%11));
    fixedRadiusQuery::forEachPrim(prim,bvh,vec3f(0),float(trial%11));
    compare("fixed radius",a,b);
    a.clear(); b.clear();
    AxisAlignedRay<0,1> axisRay(vec3f(-1,0,0),0,float(trial%11));
    fixedRayQuery::forEachLeaf(leaf,bvh,axisRay);
    fixedRayQuery::forEachPrim(prim,bvh,axisRay);
    compare("axis-aligned ray",a,b);
    a.clear(); b.clear();
    auto nodeDistance = [](const bvh3f::Node &node) {
      return sqrDistance(node.bounds,vec3f(0));
    };
    auto radiusLeaf = [&](const uint32_t *p, size_t n) {
      for (size_t i = 0; i < n; ++i) a.push_back(p[i]);
      return 100.f;
    };
    auto radiusPrim = [&](unsigned int id) { b.push_back(id); return 100.f; };
    shrinkingRadiusQuery::forEachLeaf(radiusLeaf,nodeDistance,bvh,100.f);
    shrinkingRadiusQuery::forEachPrim(radiusPrim,nodeDistance,bvh,100.f);
    compare("node-callback radius",a,b);
  }
}

template<typename T> void twoLevel()
{
  using BVH = BinaryBVH<T,3>;
  typename BVH::Node tlasNodes[1] = {}, blasNodes[1] = {};
  uint32_t instance = 0, ids[] = {9,4};
  tlasNodes[0].admin.count = 1;
  blasNodes[0].admin.count = 2;
  BVH tlas, blas;
  tlas.nodes = tlasNodes; tlas.primIDs = &instance;
  blas.nodes = blasNodes; blas.primIDs = ids;
  for (int mapped = 0; mapped < 2; ++mapped) {
    blas.primIDs = mapped ? ids : nullptr;
    std::vector<unsigned int> reference, actual;
    ray_t<T> ray(vec_t<T,3>(0),vec_t<T,3>(1,0,0),T(0),T(10));
    ray_t<T> actualRay = ray;
    int enters = 0, leaves = 0;
    auto enter = [&](ray_t<T> &, BVH &destination, int) {
      ++enters; destination = blas;
    };
    auto leave = [&]() { ++leaves; };
    const T hit = T(1) + T(1)/T(1099511627776ull);
    auto processLeaf = [&](const uint32_t *p, int offset, int count) {
      for (int i = 0; i < count; ++i) {
        reference.push_back(p ? p[offset+i] : offset+i);
        ray.tMax = min(ray.tMax,hit);
      }
      return ray.tMax;
    };
    auto processPrim = [&](unsigned int id) {
      actual.push_back(id);
      // The second callback must see the shrink performed by the first.
      if (actual.size() == 2 && actualRay.tMax != hit) ++failures;
      return min(actualRay.tMax,hit);
    };
    shrinkingRayQuery::twoLevel::forEachLeaf(enter,leave,processLeaf,tlas,ray);
    shrinkingRayQuery::twoLevel::forEachPrim(enter,leave,processPrim,tlas,actualRay);
    compare("two-level ray",reference,actual);
    if (enters != 2 || leaves != 2 || ray.tMax != actualRay.tMax) ++failures;
  }
}

template<typename T> void scalarRules()
{
  const T nan = std::numeric_limits<T>::quiet_NaN();
  const T inf = std::numeric_limits<T>::infinity();
  const T values[] = {T(0),-T(0),T(1),T(-1),inf,-inf,nan};
  for (T a : values) for (T b : values) {
    const T low = std::min(a,b), high = std::max(a,b);
    const T results[] = {
      shrinkingRadiusQuery::device::min(a,b),
      shrinkingRadiusQuery::device::max(a,b),
      shrinkingRadiusQuery::wideDevice::min(a,b),
      shrinkingRadiusQuery::wideDevice::max(a,b),
      shrinkingRayQuery::wideDevice::min(a,b),
      shrinkingRayQuery::wideDevice::max(a,b),
      shrinkingRayQuery::twoLevel::device::min(a,b)
    };
    for (int i = 0; i < 7; ++i) {
      const T expected = i == 1 || i == 3 || i == 5 ? high : low;
      if (std::memcmp(&results[i],&expected,sizeof(T))) {
        std::fprintf(stderr,"Scalar min/max differs from upstream host rules\n");
        ++failures;
      }
    }
  }
}

template<typename BVH> void statusQueries()
{
  typename BVH::Node nodes[3] = {};
  uint32_t ids[] = {31,17};
  BVH bvh;
  bvh.nodes = nodes; bvh.primIDs = ids;
  const box3f bounds(vec3f(-1),vec3f(1));
  if constexpr (BVH::node_width == 1) {
    nodes[0].admin.offset = 1;
    for (int i = 1; i < 3; ++i) {
      nodes[i].admin.offset = i-1;
      nodes[i].admin.count = 1;
      nodes[i].bounds = bounds;
    }
  } else {
    for (int i = 0; i < 2; ++i) {
      auto &child = nodes[0].children[i];
      child.valid = true; child.offset = i; child.count = 1;
      child.bounds = bounds;
    }
  }
  for (int status : {CUBQL_CONTINUE_TRAVERSAL,CUBQL_TERMINATE_TRAVERSAL,2,-1}) {
    const int expected = status == CUBQL_TERMINATE_TRAVERSAL ? 1 : 2;
    int count = 0;
    auto leaf = [&](const uint32_t *,size_t) { ++count; return status; };
    auto prim = [&](unsigned int) { ++count; return status; };
    fixedBoxQuery::forEachLeaf(leaf,bvh,bounds);
    if (count != expected) ++failures;
    count = 0;
    fixedBoxQuery::forEachPrim(prim,bvh,bounds);
    if (count != expected) ++failures;
    const ray_t<float> ray(vec3f(-2,0,0),vec3f(1,0,0),0,10);
    count = 0;
    fixedRayQuery::forEachLeaf(leaf,bvh,ray);
    if (count != expected) ++failures;
    count = 0;
    fixedRayQuery::forEachPrim(prim,bvh,ray);
    if (count != expected) ++failures;
    if constexpr (BVH::node_width == 1) {
      count = 0;
      fixedRadiusQuery::forEachLeaf(leaf,bvh,vec3f(0),10.f);
      if (count != expected) ++failures;
      count = 0;
      fixedRadiusQuery::forEachPrim(prim,bvh,vec3f(0),10.f);
      if (count != expected) ++failures;
    }
  }
  if constexpr (BVH::node_width == 1) {
    int count = 0;
    auto leaf = [&](const uint32_t *,size_t) { ++count; return 10.f; };
    auto node = [&](typename BVH::Node &candidate) {
      candidate.bounds.lower.y += 0.25f;
      return 0.f;
    };
    shrinkingRadiusQuery::forEachLeaf(leaf,node,bvh,10.f);
    if (count != 2 || nodes[1].bounds.lower.y != -0.75f
        || nodes[2].bounds.lower.y != -0.75f) ++failures;
  }
}

// The binary shrinking-radius traversal guards its 64-entry stack. At the
// limit it must visit every leaf; one more pending sibling must stop traversal
// before a callback. Do not exercise overflow on the unchecked traversals.
static void binaryRadiusStackGuard()
{
  for (int depth : {64, 65}) {
    bvh3f::Node nodes[131] = {};
    uint32_t id = 0;
    bvh3f bvh;
    bvh.nodes = nodes;
    bvh.primIDs = &id;
    bvh.numNodes = 2 * depth + 1;
    bvh.numPrims = 1;
    nodes[0].admin.offset = 1;
    for (int i = 0; i < depth; ++i) {
      auto &nearNode = nodes[1 + 2 * i];
      auto &farNode = nodes[2 + 2 * i];
      nearNode.admin.offset = i + 1 == depth ? 0 : 3 + 2 * i;
      nearNode.admin.count = i + 1 == depth ? 1 : 0;
      farNode.admin.count = 1;
      nearNode.bounds = box3f(vec3f(0), vec3f(0));
      farNode.bounds = box3f(vec3f(1), vec3f(1));
    }
    int visits = 0;
    auto leaf = [&](const uint32_t *, size_t) { ++visits; return 10.f; };
    auto distance = [](const bvh3f::Node &node) {
      return sqrDistance(node.bounds, vec3f(0));
    };
    shrinkingRadiusQuery::forEachLeaf(leaf, distance, bvh, 10.f);
    const int expected = depth == 64 ? 65 : 0;
    if (visits != expected) {
      std::fprintf(stderr, "binary radius stack: depth %d, expected %d visits, got %d\n",
                   depth, expected, visits);
      ++failures;
    }
  }
}

int main()
{
  binary(); wide<2>(); wide<4>(); wide<8>(); twoLevel<float>(); twoLevel<double>();
  scalarRules<float>(); scalarRules<double>();
  binaryRadiusStackGuard();
  statusQueries<bvh3f>();
  statusQueries<WideBVH<float,3,2>>();
  statusQueries<WideBVH<float,3,4>>();
  statusQueries<WideBVH<float,3,8>>();
  return failures ? 1 : 0;
}
