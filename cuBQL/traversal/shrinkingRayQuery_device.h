// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Dependency-free binary-BVH primitive traversal core for shrinking-ray queries.

#if defined(__CUDACC__) || defined(__HIPCC__)
#define CUBQL_DEVICE_CORE_CALLABLE __host__ __device__
#else
#define CUBQL_DEVICE_CORE_CALLABLE
#endif

namespace cuBQL {
  namespace shrinkingRayQuery {
    namespace device {

// Header-free spellings of the integer types used by the upstream traversal.
using uint32_t = unsigned int;
static_assert(sizeof(uint32_t) == 4 && uint32_t(-1) == 0xffffffffu,
              "cuBQL traversal requires a 32-bit unsigned integer");

      /*! IntersectNode writes the child entry distance and returns whether it
          overlaps the current ray. Lambda(primIDs,count) returns the updated ray tMax. */
      template<typename Node, typename T, typename IntersectNode, typename Lambda>
      CUBQL_DEVICE_CORE_CALLABLE inline T forEachLeaf(const Lambda &lambdaToCallOnEachLeaf, const Node *nodes,
                                                          const uint32_t *primIDs,
                                                          const IntersectNode &intersectNode,
                                                          T initialTMax)
      {
    using scalar_t = T;
    using node_t = Node;
    using node_admin_t = typename node_t::Admin;
    T tMax = initialTMax;
    struct StackEntry {
      uint32_t idx;
    };
    enum { stackDepth = 64 };
    node_admin_t traversalStack[stackDepth], *stackPtr = traversalStack;
    node_admin_t node = nodes[0].admin;
    T distStack[stackDepth], *distStackPtr = distStack;

    // ------------------------------------------------------------------
    // traverse until there's nothing left to traverse:
    // ------------------------------------------------------------------
    while (true) {

      // ------------------------------------------------------------------
      // traverse INNER nodes downward; breaking out if we either find
      // a leaf within the current search radius, or found a dead-end
      // at which we need to pop
      // ------------------------------------------------------------------
      while (true) {
        if (node.count != 0)
          // it's a boy! - seriously: this is not a inner node, step
          // out of down-travesal and let leaf code pop in.
          break;

        uint32_t n0Idx = (uint32_t)node.offset+0;
        uint32_t n1Idx = (uint32_t)node.offset+1;
        node_t n0 = nodes[n0Idx];
        node_t n1 = nodes[n1Idx];
        T node_t0 = 0.f, node_t1 = 0.f;
        bool o0 = intersectNode(n0,node_t0);
        bool o1 = intersectNode(n1,node_t1);

        if (o0) {
          if (o1) {
            *stackPtr++
              = (node_t0 < node_t1) ? n1.admin : n0.admin;
            *distStackPtr++
              = (node_t0 < node_t1) ? node_t1 : node_t0;
            node = (node_t0 < node_t1) ? n0.admin : n1.admin;
          } else {
            node = n0.admin;
          }
        } else {
          if (o1) {
            node = n1.admin;
          } else {
            // both children are too far away; this is a dead end
            node.count = 0;
            break;
          }
        }
      }

      if (node.count != 0) {
        // we're at a valid leaf: call the lambda and see if that gave
        // us a enw, closer cull radius
        tMax
          = lambdaToCallOnEachLeaf(primIDs+node.offset,node.count);
      }
      // ------------------------------------------------------------------
      // pop next un-traversed node from stack, discarding any nodes
      // that are more distant than whatever query radius we now have
      // ------------------------------------------------------------------

      while (true) {
        if (stackPtr == traversalStack)
          return tMax;
        scalar_t tFromStack = *--distStackPtr;
        if (tFromStack >= tMax) {
          --stackPtr;
          continue;
        }
        node = *--stackPtr;
        break;
      }
    }
  }

      // Primitive expansion shares the leaf traversal; no second BVH walk.
      template<typename Node, typename T, typename IntersectNode, typename Lambda>
      CUBQL_DEVICE_CORE_CALLABLE inline void forEachPrim(const Lambda &perPrim, const Node *nodes, const uint32_t *primIDs, const IntersectNode &intersectNode, T initialTMax)
      {
        auto perLeaf = [&](const uint32_t *leafPrims, uint32_t count) {
          T result = initialTMax;
          for (uint32_t i = 0; i < count; ++i)
            result = perPrim(leafPrims[i]);
          return result;
        };
        ::cuBQL::shrinkingRayQuery::device::forEachLeaf(
            perLeaf,nodes,primIDs,intersectNode,initialTMax);
      }

    } // ::cuBQL::shrinkingRayQuery::device
  } // ::cuBQL::shrinkingRayQuery
} // ::cuBQL

#undef CUBQL_DEVICE_CORE_CALLABLE
