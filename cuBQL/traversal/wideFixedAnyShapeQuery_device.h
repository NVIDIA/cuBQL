// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Same header-free callback status constants as fixedAnyShapeQuery.h.
#define CUBQL_TERMINATE_TRAVERSAL 1
#define CUBQL_CONTINUE_TRAVERSAL  0
#if defined(__CUDACC__) || defined(__HIPCC__)
#define CUBQL_DEVICE_CORE_CALLABLE __host__ __device__
#else
#define CUBQL_DEVICE_CORE_CALLABLE
#endif

namespace cuBQL { namespace fixedAnyShapeQuery { namespace wideDevice {

// Header-free spellings of the integer types used by the upstream traversal.
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
static_assert(sizeof(uint32_t) == 4 && uint32_t(-1) == 0xffffffffu,
              "cuBQL traversal requires a 32-bit unsigned integer");
static_assert(sizeof(uint64_t) == 8 && uint64_t(-1) == 0xffffffffffffffffull,
              "cuBQL traversal requires a 64-bit unsigned integer");

// Visit children in index order; CUBQL_TERMINATE_TRAVERSAL from Lambda terminates immediately.
template<typename Node, int W, typename Overlaps, typename Lambda>
CUBQL_DEVICE_CORE_CALLABLE inline void forEachLeaf(
    const Lambda &lambdaToCallOnEachLeaf, const Node *nodes,
    const uint32_t *primIDs, const Overlaps &overlaps)
{
      struct StackEntry {
        uint64_t nodeID:48;
        uint64_t childID:16;
      };
      StackEntry traversalStack[64], *stackPtr = traversalStack;
      StackEntry current;
      current.nodeID = 0;
      current.childID = 0;
      typename Node::Child child;
      while (/* while there may be more leaves to find */true) {
        while (/* while we have not reached a leaf */true) {
          child = nodes[current.nodeID].children[current.childID];
          if (!child.valid
              ||
              !overlaps(child)) {
            if (current.childID+1 < W)
              current.childID = current.childID+1;
            else if (stackPtr > traversalStack)
              current = *--stackPtr;
            else
              return;
          } else if (child.count == 0) {
            if (current.childID+1 < W) {
              current.childID++;
              *stackPtr++ = current;
            }
            // .. then point current to first child of down-node
            current.nodeID = child.offset;
            current.childID = 0;
          } else
            break;
        }

        // we DID reach a leaf!
        int leafResult
          = lambdaToCallOnEachLeaf(primIDs+child.offset,(uint32_t)child.count);
        if (leafResult == CUBQL_TERMINATE_TRAVERSAL)
          return;
        if (current.childID+1 < W)
          current.childID = current.childID+1;
        else if (stackPtr > traversalStack)
          current = *--stackPtr;
        else
          /// nothing more to do!
          return;
      }
    }
// Primitive expansion shares the leaf traversal; no second BVH walk.
template<typename Node, int W, typename Overlaps, typename Lambda>
CUBQL_DEVICE_CORE_CALLABLE inline void forEachPrim(const Lambda &perPrim, const Node *nodes, const uint32_t *primIDs, const Overlaps &overlaps)
{
  auto perLeaf = [&](const uint32_t *leafPrims, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
      if (perPrim(leafPrims[i]) == CUBQL_TERMINATE_TRAVERSAL)
        return CUBQL_TERMINATE_TRAVERSAL;
    return CUBQL_CONTINUE_TRAVERSAL;
  };
  ::cuBQL::fixedAnyShapeQuery::wideDevice::forEachLeaf<Node,W>(perLeaf,nodes,primIDs,overlaps);
}

}}}
#undef CUBQL_DEVICE_CORE_CALLABLE
