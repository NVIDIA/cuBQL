// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "cuBQL/traversal/shrinkingRadiusQuery_device.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define CUBQL_LAYOUT_CALLABLE __host__ __device__
#else
#define CUBQL_LAYOUT_CALLABLE
#endif

namespace cuBQL {
  namespace shrinkingRadiusQuery {
    namespace layout {

using uint32_t = device::uint32_t;
using uint64_t = unsigned long long;
static_assert(sizeof(uint64_t) == 8 && uint64_t(-1) == 0xffffffffffffffffull,
              "cuBQL packed node adapter requires a 64-bit unsigned integer");

namespace detail {
  template<typename ReadAdmin> struct PackedAdmin {
    const ReadAdmin &readAdmin;

    template<typename Node>
    CUBQL_LAYOUT_CALLABLE uint64_t operator()(const Node &node) const
    {
      return readAdmin(node);
    }

    CUBQL_LAYOUT_CALLABLE static uint64_t offset(uint64_t bits)
    {
      return bits & ((uint64_t(1)<<48)-1);
    }

    CUBQL_LAYOUT_CALLABLE static uint32_t count(uint64_t bits)
    {
      return bits >> 48;
    }

    CUBQL_LAYOUT_CALLABLE static void clearCount(uint64_t &bits)
    {
      bits = offset(bits);
    }
  };
}

/*! Read-only adapter for consumer-owned binary nodes (for example Warp).
    readAdmin(node) returns cuBQL's packed 48-bit offset / 16-bit count.
    sqrDistance(node) receives the original consumer node, not a reinterpreted
    cuBQL node. Primitive IDs and leaf pointer/count callbacks remain native.
    No tree copy, allocation, standard library, or runtime headers are needed.
    The squared radius, pruning, order, and negative-result termination rules
    are exactly those of the shared native shrinking-radius traversal.
*/
template<typename Node, typename ReadAdmin, typename NodeLambda, typename LeafLambda>
CUBQL_LAYOUT_CALLABLE inline void forEachLeaf(
    const LeafLambda &perLeaf, const Node *nodes, const uint32_t *primIDs,
    const ReadAdmin &readAdmin, const NodeLambda &sqrDistance, float sqrMaxSearchRadius)
{
  device::forEachLeaf(
      perLeaf,nodes,primIDs,sqrDistance,sqrMaxSearchRadius,detail::PackedAdmin<ReadAdmin>{readAdmin});
}

template<typename Node, typename ReadAdmin, typename NodeLambda, typename Lambda>
CUBQL_LAYOUT_CALLABLE inline void forEachPrim(
    const Lambda &perPrim, const Node *nodes, const uint32_t *primIDs,
    const ReadAdmin &readAdmin, const NodeLambda &sqrDistance, float sqrMaxSearchRadius)
{
  device::forEachPrim(
      perPrim,nodes,primIDs,sqrDistance,sqrMaxSearchRadius,detail::PackedAdmin<ReadAdmin>{readAdmin});
}

    } // ::cuBQL::shrinkingRadiusQuery::layout
  } // ::cuBQL::shrinkingRadiusQuery
} // ::cuBQL

#undef CUBQL_LAYOUT_CALLABLE
