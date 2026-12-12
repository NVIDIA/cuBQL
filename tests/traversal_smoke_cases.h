// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Small expected-result checks shared by the CPU, CUDA, and Warp smoke tests.
// Keep detailed behavioral regressions in public_traversal_regression.cpp.
#pragma once

#include "cuBQL/traversal/fixedAnyShapeQuery_device.h"
#include "cuBQL/traversal/shrinkingRadiusQuery_device.h"
#include "cuBQL/traversal/shrinkingRayQuery_device.h"
#include "cuBQL/traversal/wideFixedAnyShapeQuery_device.h"
#include "cuBQL/traversal/wideShrinkingRadiusQuery_device.h"
#include "cuBQL/traversal/wideShrinkingRayQuery_device.h"
#include "cuBQL/traversal/twoLevelShrinkingRayQuery_device.h"

// Mirrors cuBQL's __cubql_both for host and CUDA without including its math headers.
#if defined(__CUDACC__)
#define TEST_CALLABLE __host__ __device__
#else
#define TEST_CALLABLE
#endif

namespace layout_adapter_tests { TEST_CALLABLE int run(); }

namespace traversal_smoke_tests {

// Test node types and callback recording.
struct Node {
  // Test-only stand-in for BinaryBVH::Node::Admin. Native cuBQL overlays its
  // 48-bit offset and 16-bit count with a packed 64-bit word in a union.
  // Warp's tested CUDA 12.0 NVRTC rejects the anonymous struct in that union,
  // so this fixture keeps just the bitfields. The library type is unchanged;
  // public_traversal_regression.cpp tests the real cuBQL node type on CPU.
  //
  // The constructor accepts (count << 48) | offset to keep synthetic tree
  // initialization compact. This encoding is a fixture convenience, not a
  // new packed-word traversal interface.
  struct Admin {
    unsigned long long offset : 48;
    unsigned long long count : 16;

    TEST_CALLABLE Admin(unsigned long long bits = 0)
        : offset(bits), count(bits >> 48)
    {}
  };

  static_assert(sizeof(Admin) == 8, "native Admin field layout requires eight bytes");

  // Aggregate initializer order: admin, distance, offset, count, valid.
  // Binary cases use admin; wide cases use the separate offset/count fields.
  Admin admin;
  float distance;
  unsigned int offset, count;
  bool valid;
};

template<int W>
struct WideNode {
  using Child = Node;
  Node children[W];
};

struct Record {
  unsigned int ids[2];
  int count = 0;

  TEST_CALLABLE void clear() { count = 0; }

  TEST_CALLABLE void add(unsigned int id)
  {
    if (count < 2)
      ids[count] = id;
    ++count;
  }

  // Check the visit count and, when present, the first two entries.
  TEST_CALLABLE bool is(int n, unsigned int first, unsigned int second = 0) const
  {
    return count == n && (!n || ids[0] == first) && (n < 2 || ids[1] == second);
  }
  TEST_CALLABLE bool containsPair(unsigned int first, unsigned int second) const
  {
    return is(2, first, second) || is(2, second, first);
  }
};

// Synthetic node-query callbacks.
struct Overlaps {
  TEST_CALLABLE bool operator()(const Node &n) const
  {
    return n.distance <= 10.f;
  }
};

struct Distance {
  TEST_CALLABLE float operator()(const Node &n) const
  {
    return n.distance;
  }
};

template<typename T>
struct Intersect {
  T *limit;

  TEST_CALLABLE bool operator()(const Node &n, T &d) const
  {
    d = T(n.distance);
    return d <= *limit;
  }
};

// Leaf/primitive callbacks record visits and optionally stop or shrink.
struct Visit {
  Record *record;
  bool stop;

  TEST_CALLABLE bool operator()(unsigned int id) const
  {
    record->add(id);
    return stop;
  }
};

// Leaf callbacks receive a slice of the ID array, not the individual IDs.
// Encode its offset and count in one entry for these single-digit fixtures:
// offset 0, count 1 is 1; offset 1, count 1 is 11.
TEST_CALLABLE inline unsigned int leafTag(const unsigned int *primIDs,
                                          unsigned int count,
                                          const unsigned int *base)
{
  return (unsigned int)(primIDs - base) * 10 + count;
}

struct LeafVisit {
  Record *record;
  bool stop;
  const unsigned int *base;

  TEST_CALLABLE bool operator()(const unsigned int *primIDs, unsigned int count) const
  {
    record->add(leafTag(primIDs, count, base));
    return stop;
  }
};

template<typename T>
struct LeafShrink {
  Record *record;
  T *limit;
  T next;
  const unsigned int *base;

  TEST_CALLABLE T operator()(const unsigned int *primIDs, unsigned int count) const
  {
    record->add(leafTag(primIDs, count, base));
    *limit = next;
    return next;
  }
};

template<typename T>
struct Shrink {
  Record *record;
  T *limit;
  T next;

  TEST_CALLABLE T operator()(unsigned int id) const
  {
    record->add(id);
    *limit = next;
    return next;
  }
};

// Exercise all three wide cores with both leaf and primitive callbacks.
template<int W, typename T>
TEST_CALLABLE int wideCases()
{
  WideNode<W> nodes[2] = {};
  // IDs are deliberately different from their array offsets (0, 1, 2).
  // The root starts with two leaves: far ID 31 at distance 9, then near ID 17
  // at distance 1. ID 42 is reached only after adding an inner node below.
  const unsigned int ids[] = {31, 17, 42};
  nodes[0].children[0] = Node{0, 9, 0, 1, true};
  nodes[0].children[1] = Node{0, 1, 1, 1, true};
  Record r;
  cuBQL::fixedAnyShapeQuery::wideDevice::forEachLeaf<WideNode<W>, W>(
      LeafVisit{&r, false, ids}, nodes, ids, Overlaps{});
  if (!r.containsPair(1, 11))
    return 10;

  // The near leaf shrinks the radius to 2, excluding the far leaf.
  r.clear();
  float leafRadius = 10;
  cuBQL::shrinkingRadiusQuery::wideDevice::forEachLeaf<WideNode<W>, W>(
      LeafShrink<float>{&r, &leafRadius, 2, ids}, nodes, ids, Distance{}, 10);
  if (!r.is(1, 11))
    return 11;

  r.clear();
  T leafLimit = 10;
  cuBQL::shrinkingRayQuery::wideDevice::forEachLeaf<WideNode<W>, W, T>(
      LeafVisit{&r, false, ids}, nodes, ids, Intersect<T>{&leafLimit});
  if (!r.containsPair(11, 1))
    return 12;

  r.clear();
  cuBQL::fixedAnyShapeQuery::wideDevice::forEachPrim<WideNode<W>, W>(
      Visit{&r, false}, nodes, ids, Overlaps{});
  if (!r.containsPair(31, 17))
    return 1;

  r.clear();
  float radius = 10;
  cuBQL::shrinkingRadiusQuery::wideDevice::forEachPrim<WideNode<W>, W>(
      Shrink<float>{&r, &radius, 2}, nodes, ids, Distance{}, 10);
  if (!r.is(1, 17))
    return 3;
  T limit = 10;

  // Stopping at the first hit makes near-first ordering observable.
  r.clear();
  cuBQL::shrinkingRayQuery::wideDevice::forEachPrim<WideNode<W>, W, T>(
      Visit{&r, true}, nodes, ids, Intersect<T>{&limit});
  if (!r.is(1, 17))
    return 6;
  // Replace the root leaves with an inner child pointing at nodes[1] and an
  // invalid child. The nested leaf starts at ids[1] and spans IDs 17 and 42.
  nodes[0].children[0] = Node{0, 0, 1, 0, true};
  nodes[0].children[1].valid = false;
  nodes[1].children[0] = Node{0, 0, 1, 2, true};

  r.clear();
  cuBQL::fixedAnyShapeQuery::wideDevice::forEachPrim<WideNode<W>, W>(
      Visit{&r, false}, nodes, ids, Overlaps{});
  if (!r.containsPair(17, 42))
    return 7;

  return 0;
}

// Binary traversal and two-level primitive expansion.
template<typename T>
TEST_CALLABLE int binaryCases()
{
  Node nodes[] = {
      {1, 0, 0, 0, true},
      {(1ull << 48), 9, 0, 1, true},
      {(1ull << 48) | 1, 1, 1, 1, true}
  };
  unsigned int ids[] = {31, 17};
  Record r;
  cuBQL::fixedAnyShapeQuery::device::forEachLeaf(
      LeafVisit{&r, false, ids}, nodes, ids, Overlaps{});
  if (!r.containsPair(1, 11))
    return 9;

  r.clear();
  float leafRadius = 10;
  cuBQL::shrinkingRadiusQuery::device::forEachLeaf(
      LeafShrink<float>{&r, &leafRadius, 2, ids}, nodes, ids, Distance{}, 10);
  if (!r.is(1, 11))
    return 10;

  r.clear();
  T leafLimit = 10;
  const T leafResult = cuBQL::shrinkingRayQuery::device::forEachLeaf(
      LeafShrink<T>{&r, &leafLimit, T(2), ids}, nodes, ids, Intersect<T>{&leafLimit}, T(10));
  if (!r.is(1, 11) || leafResult != T(2))
    return 11;

  r.clear();
  cuBQL::fixedAnyShapeQuery::device::forEachPrim(
      Visit{&r, false}, nodes, ids, Overlaps{});
  if (!r.containsPair(31, 17))
    return 1;

  r.clear();
  float radius = 10;
  cuBQL::shrinkingRadiusQuery::device::forEachPrim(
      Shrink<float>{&r, &radius, 2}, nodes, ids, Distance{}, 10);
  if (!r.is(1, 17))
    return 3;
  T limit = 10;

  r.clear();
  cuBQL::shrinkingRayQuery::device::forEachPrim(
      Shrink<T>{&r, &limit, T(2)}, nodes, ids, Intersect<T>{&limit}, T(10));
  if (!r.is(1, 17))
    return 4;
  // The two-level core expands a leaf, independent of the outer traversal.
  r.clear();
  const T nextLimit = T(2);
  const T result = cuBQL::shrinkingRayQuery::twoLevel::device::forEachPrim(
      Shrink<T>{&r, &limit, nextLimit}, ids, 0, 2, T(10));
  if (!r.containsPair(31, 17) || result != nextLimit)
    return 7;

  return 0;
}

// Each group returns zero on success, or a code identifying its first failure.
TEST_CALLABLE int run()
{
  // Binary and wide traversal smoke cases, with both ray scalar types.
  int failures = binaryCases<float>() != 0;
  failures += binaryCases<double>() != 0;

  failures += wideCases<2, float>() != 0;
  failures += wideCases<4, float>() != 0;
  failures += wideCases<8, float>() != 0;
  failures += wideCases<2, double>() != 0;
  failures += wideCases<4, double>() != 0;
  failures += wideCases<8, double>() != 0;

  failures += layout_adapter_tests::run() != 0;
  return failures;
}
}
#include "layout_adapter_cases.h"
#undef TEST_CALLABLE
