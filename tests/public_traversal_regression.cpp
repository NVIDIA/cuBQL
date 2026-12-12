// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// CPU checks for public query contracts on small synthetic configurations.
#include "cuBQL/traversal/fixedBoxQuery.h"
#include "cuBQL/traversal/fixedRadiusQuery.h"
#include "cuBQL/traversal/shrinkingRadiusQuery.h"
#include "cuBQL/traversal/shrinkingRadiusQuery_layout.h"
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

// Change only the entry point: both calls read the exact same native node and
// primitive-ID buffers and use the same distance and visit callback objects.
// The no-CRT smoke suite separately tests a non-native packed layout.
static void sameBufferRadiusAdapter(bvh3f bvh, int trial)
{
  const vec3f point(float(trial % 3),0,0);
  const float radius = float(trial % 11);
  auto distance = [&](const bvh3f::Node &node) {
    return sqrDistance(node.bounds,point);
  };
  auto readAdmin = [](const bvh3f::Node &node) {
    return node.admin.offsetAndCountBits;
  };
  for (bool stop : {false,true}) {
    const float nextRadius = stop ? -1.f : 0.25f;
    std::vector<unsigned int> trace, expected;
    auto leaf = [&](const uint32_t *ids, uint32_t count) {
      trace.push_back(unsigned(ids-bvh.primIDs));
      trace.push_back(count);
      return nextRadius;
    };
    auto prim = [&](uint32_t id) {
      trace.push_back(id);
      return nextRadius;
    };
    shrinkingRadiusQuery::device::forEachLeaf(leaf,bvh.nodes,bvh.primIDs,distance,radius);
    expected.swap(trace);
    shrinkingRadiusQuery::layout::forEachLeaf(leaf,bvh.nodes,bvh.primIDs,readAdmin,distance,radius);
    compare("same-buffer radius adapter leaf slices",expected,trace);

    trace.clear();
    expected.clear();
    shrinkingRadiusQuery::device::forEachPrim(prim,bvh.nodes,bvh.primIDs,distance,radius);
    expected.swap(trace);
    shrinkingRadiusQuery::layout::forEachPrim(prim,bvh.nodes,bvh.primIDs,readAdmin,distance,radius);
    compare("same-buffer radius adapter primitive visits",expected,trace);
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
    sameBufferRadiusAdapter(bvh,trial);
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

/*! collapses (cpu-built) binary BVH into an equivalent wide one */
template<typename T, int W>
static void collapse(std::vector<typename WideBVH<T,3,W>::Node> &wide,
                     const BinaryBVH<T,3> &binary, int wideID, uint32_t rootID)
{
  std::vector<uint32_t> ids = { rootID };
  for (size_t i = 0; i < ids.size() && (int)ids.size() < W;) {
    const auto admin = binary.nodes[ids[i]].admin;
    if (admin.count) { ++i; continue; }
    ids[i] = (uint32_t)admin.offset;
    ids.push_back((uint32_t)admin.offset+1);
    i = 0;
  }
  for (int c = 0; c < W; ++c) {
    typename WideBVH<T,3,W>::Node::Child child = {};
    if (c < (int)ids.size()) {
      const auto node = binary.nodes[ids[c]];
      child.valid = 1;
      child.bounds = node.bounds;
      child.count = node.admin.count;
      child.offset = node.admin.offset;
      if (!node.admin.count) {
        child.offset = wide.size();
        wide.push_back({});
        collapse<T,W>(wide,binary,(int)child.offset,ids[c]);
      }
    }
    wide[wideID].children[c] = child;
  }
}

/*! compares closest hits (on axis-aligned boxes, in translated
  instances) found by wide two-level traversal to brute force */
template<typename T, int W> void wideTwoLevel()
{
  using Binary = BinaryBVH<T,3>;
  using Wide = WideBVH<T,3,W>;
  using vec3 = vec_t<T,3>;
  using box3 = box_t<T,3>;
  uint32_t seed = 1;
  auto rnd = [&]() {
    seed = seed*1664525u+1013904223u;
    return T(seed >> 8)/T(1<<24);
  };
  auto rndVec = [&](T scale) {
    const T x = scale*rnd(), y = scale*rnd(), z = scale*rnd();
    return vec3(x,y,z);
  };
  struct Level {
    std::vector<box3> boxes;
    Binary binary;
    std::vector<typename Wide::Node> nodes;
    Wide wide;
    void build(int leafSize) {
      BuildConfig config;
      config.makeLeafThreshold = leafSize;
      cpuBuilder(binary,boxes.data(),(uint32_t)boxes.size(),config);
      nodes.assign(1,{});
      collapse<T,W>(nodes,binary,0,0);
      wide.nodes = nodes.data();
      wide.numNodes = (uint32_t)nodes.size();
      wide.primIDs = binary.primIDs;
      wide.numPrims = binary.numPrims;
    }
  };
  // includes BLASes whose root is a leaf
  const int numPrims[] = {1,3,20,500};
  Level blas[4], tlas;
  for (int b = 0; b < 4; ++b) {
    for (int i = 0; i < numPrims[b]; ++i) {
      const vec3 lower = rndVec(T(1));
      blas[b].boxes.push_back(box3(lower,lower+rndVec(T(.1))));
    }
    blas[b].build(4);
  }
  std::vector<vec3> offsets;
  for (int i = 0; i < 100; ++i) {
    offsets.push_back(rndVec(T(5)));
    const box3 bounds = blas[i%4].binary.nodes[0].bounds;
    tlas.boxes.push_back(box3(bounds.lower+offsets[i],bounds.upper+offsets[i]));
  }
  tlas.build(1);

  int numHits = 0;
  for (int r = 0; r < 2000; ++r) {
    const vec3 org = rndVec(T(6));
    vec3 dir = rndVec(T(2))-vec3(T(1));
    if (r % 5 == 0) dir = vec3(T(0),T(0),T(r % 2 ? 1 : -1));
    const ray_t<T> initial(org,dir,T(0),T(100));

    int inst = -1, enters = 0, leaves = 0;
    auto intersect = [&](int instID, uint32_t primID, ray_t<T> ray) {
      if (ray.direction.x == T(0)) ray.direction.x = T(1e-20);
      if (ray.direction.y == T(0)) ray.direction.y = T(1e-20);
      if (ray.direction.z == T(0)) ray.direction.z = T(1e-20);
      T t;
      return rayIntersectsBox(t,ray,rcp(ray.direction),
                              blas[instID%4].boxes[primID]) ? t : ray.tMax;
    };
    T expected = initial.tMax;
    for (int i = 0; i < (int)offsets.size(); ++i)
      for (uint32_t p = 0; p < blas[i%4].boxes.size(); ++p) {
        ray_t<T> ray = initial;
        ray.origin = org-offsets[i];
        expected = min(expected,intersect(i,p,ray));
      }
    ray_t<T> ray = initial;
    auto enter = [&](ray_t<T> &blasRay, Wide &destination, int instID) {
      if (inst != -1) ++failures;
      inst = instID; ++enters;
      blasRay.origin = blasRay.origin-offsets[instID];
      destination = blas[instID%4].wide;
    };
    auto leave = [&]() { inst = -1; ++leaves; };
    auto prim = [&](uint32_t primID) { return intersect(inst,primID,ray); };
    shrinkingRayQuery::twoLevel::forEachPrim(enter,leave,prim,tlas.wide,ray);
    if (ray.tMax != expected || enters != leaves || inst != -1
        || ray.origin.x != org.x || ray.origin.y != org.y || ray.origin.z != org.z) {
      std::fprintf(stderr,"wide two-level ray (width %d): mismatch\n",W);
      ++failures;
    }
    numHits += expected < initial.tMax;
  }
  if (numHits < 200) {
    std::fprintf(stderr,"wide two-level ray: only %d rays hit anything\n",numHits);
    ++failures;
  }
  for (auto &level : blas) cpu::freeBVH(level.binary);
  cpu::freeBVH(tlas.binary);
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
  wideTwoLevel<float,2>(); wideTwoLevel<float,4>(); wideTwoLevel<float,8>();
  wideTwoLevel<double,4>(); wideTwoLevel<double,8>();
  scalarRules<float>(); scalarRules<double>();
  binaryRadiusStackGuard();
  statusQueries<bvh3f>();
  statusQueries<WideBVH<float,3,2>>();
  statusQueries<WideBVH<float,3,4>>();
  statusQueries<WideBVH<float,3,8>>();
  return failures ? 1 : 0;
}
