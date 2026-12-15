// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cuBQL/traversal/shrinkingRadiusQuery_layout.h"

namespace layout_adapter_tests {
struct Record {
  unsigned int ids[4] = {};
  int count = 0;

  TEST_CALLABLE void add(unsigned int id) {
    if (count < 4) ids[count] = id;
    ++count;
  }
};

// Deliberately unlike a cuBQL node: padding and metadata are reordered.
struct RawNode {
  int tag;
  float lower, upper;
  unsigned long long metadata;
};
struct ReadAdmin {
  TEST_CALLABLE unsigned long long operator()(const RawNode &node) const {
    return node.metadata;
  }
};
struct Distance {
  float point;
  TEST_CALLABLE float operator()(const RawNode &node) const {
    float d = point < node.lower ? node.lower-point :
              point > node.upper ? point-node.upper : 0.f;
    return d*d;
  }
};
TEST_CALLABLE float position(unsigned int id)
{
  return id == 37 ? .5f : id == 11 ? 2.2f : id == 29 ? 2.8f : 3.4f;
}
struct Visit {
  Record *record;
  float point;
  bool stop;
  TEST_CALLABLE float operator()(unsigned int id) const {
    record->add(id);
    const float d = point-position(id);
    return stop ? -1.f : d*d;
  }
};
struct LeafVisit {
  Record *record;
  const unsigned int *base;
  float point, radius;
  bool stop;
  TEST_CALLABLE float operator()(const unsigned int *ids, unsigned int count) const {
    // Compare pointer/count as well as primitive visit traces.
    record->add(unsigned(ids-base)*10+count);
    float result = radius;
    for (unsigned int i=0; i<count; ++i) {
      float d = point-position(ids[i]);
      float next = d*d;
      if (next < result) result = next;
    }
    return stop ? -1.f : result;
  }
};
TEST_CALLABLE bool equal(const Record &a, const Record &b)
{
  if (a.count != b.count || a.count > 4) return false;
  for (int i=0; i<a.count; ++i)
    if (a.ids[i] != b.ids[i]) return false;
  return true;
}
TEST_CALLABLE int run()
{
  const unsigned int ids[] = {37,11,29,5};
  RawNode raw[] = {{0,0,4,1}, {1,0,1,1ull<<48}, {2,2,4,3},
                   {3,2,3,(2ull<<48)|1}, {4,3,4,(1ull<<48)|3}};
  const float points[] = {-2.f,-.5f,.5f,1.5f,2.5f,3.5f,8.f};
  const float radii[] = {0.f,.25f,1.f,10.f,100.f};
  for (int shape=0; shape<3; ++shape) {
    // Inner tree, root leaf, and equal-distance children respectively.
    raw[0].metadata = shape == 1 ? (4ull<<48) : 1;
    raw[2].lower = shape == 2 ? 0.f : 2.f;
    raw[2].upper = shape == 2 ? 1.f : 4.f;
    for (float point : points) for (float radius : radii) {
      traversal_smoke_tests::Node native[5] = {};
      for (int i=0; i<5; ++i) {
        native[i].admin = traversal_smoke_tests::Node::Admin(raw[i].metadata);
        native[i].distance = Distance{point}(raw[i]);
      }
      for (int stop=0; stop<2; ++stop) {
        Record a{},b{},c{},d{};
        cuBQL::shrinkingRadiusQuery::device::forEachPrim(
            Visit{&a,point,bool(stop)},native,ids,traversal_smoke_tests::Distance{},radius);
        cuBQL::shrinkingRadiusQuery::layout::forEachPrim(
            Visit{&b,point,bool(stop)},raw,ids,ReadAdmin{},Distance{point},radius);
        cuBQL::shrinkingRadiusQuery::device::forEachLeaf(
            LeafVisit{&c,ids,point,radius,bool(stop)},native,ids,traversal_smoke_tests::Distance{},radius);
        cuBQL::shrinkingRadiusQuery::layout::forEachLeaf(
            LeafVisit{&d,ids,point,radius,bool(stop)},raw,ids,ReadAdmin{},Distance{point},radius);
        if (!equal(a,b) || !equal(c,d)) return 1;
        if (shape == 1 &&
            (b.count != (stop ? 1 : 4) || b.ids[0] != 37 ||
             (!stop && (b.ids[1] != 11 || b.ids[2] != 29 || b.ids[3] != 5))))
          return 2;
      }
    }
  }
  // Check decoding only: bit 40 catches accidental truncation to 32 bits,
  // and the nonzero count checks that the upper 16 bits stay separate.
  // This synthetic offset is never dereferenced. The shared traversal still
  // uses 32-bit inner-child indices, just like the native traversal.
  const RawNode high{0,0,1,(7ull<<48)|(1ull<<40)|13};
  const ReadAdmin read{};
  using PackedAdmin = cuBQL::shrinkingRadiusQuery::layout::detail::PackedAdmin<ReadAdmin>;
  const auto bits = PackedAdmin{read}(high);
  if (PackedAdmin::offset(bits) != ((1ull<<40)|13) || PackedAdmin::count(bits) != 7) return 3;
  return 0;
}
}
