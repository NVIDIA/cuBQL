// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Same header-free callback status constants as fixedAnyShapeQuery.h.
#define CUBQL_TERMINATE_TRAVERSAL 1
#define CUBQL_CONTINUE_TRAVERSAL  0

// Dependency-free binary-BVH primitive traversal core for fixed-shape queries.
// It intentionally has no standard-library, CUDA/HIP runtime, or cuBQL includes.

#if defined(__CUDACC__) || defined(__HIPCC__)
#define CUBQL_DEVICE_CORE_CALLABLE __host__ __device__
#else
#define CUBQL_DEVICE_CORE_CALLABLE
#endif

namespace cuBQL {
  namespace fixedAnyShapeQuery {
    namespace device {

// Header-free spellings of the integer types used by the upstream traversal.
using uint32_t = unsigned int;
static_assert(sizeof(uint32_t) == 4 && uint32_t(-1) == 0xffffffffu,
              "cuBQL traversal requires a 32-bit unsigned integer");

      /*! Visits leaves in a binary BVH whose nodes pass overlaps().

          Expected signatures:
            bool overlaps(const Node &node);
            int perLeaf(const uint32_t *primIDs, uint32_t count); // CUBQL_{CONTINUE|TERMINATE}_TRAVERSAL
      */
      template<typename Node, typename Overlaps, typename Lambda>
      CUBQL_DEVICE_CORE_CALLABLE inline void forEachLeaf(const Lambda &lambdaToCallOnEachLeaf, const Node *nodes,
                                                          const uint32_t *primIDs,
                                                          const Overlaps &overlaps)
      {
      typename Node::Admin traversalStack[64], *stackPtr = traversalStack;
      typename Node::Admin node = nodes[0].admin;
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
          Node n0 = nodes[n0Idx];
          Node n1 = nodes[n1Idx];
          bool o0 = overlaps(n0);
          bool o1 = overlaps(n1);

          if (o0) {
            if (o1) {
              *stackPtr++ = n1.admin;
            } else {
            }
            node = n0.admin;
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
          int leafResult
            = lambdaToCallOnEachLeaf(primIDs+node.offset,(uint32_t)node.count);
          if (leafResult == CUBQL_TERMINATE_TRAVERSAL)
            return;
        }
        // ------------------------------------------------------------------
        // pop next un-traversed node from stack, discarding any nodes
        // that are more distant than whatever query radius we now have
        // ------------------------------------------------------------------
        if (stackPtr == traversalStack)
          return;
        node = *--stackPtr;
      }
    }

      // Primitive expansion shares the leaf traversal; no second BVH walk.
      template<typename Node, typename Overlaps, typename Lambda>
      CUBQL_DEVICE_CORE_CALLABLE inline void forEachPrim(const Lambda &perPrim, const Node *nodes, const uint32_t *primIDs, const Overlaps &overlaps)
      {
        auto perLeaf = [&](const uint32_t *leafPrims, uint32_t count) {
          for (uint32_t i = 0; i < count; ++i)
            if (perPrim(leafPrims[i]) == CUBQL_TERMINATE_TRAVERSAL)
        return CUBQL_TERMINATE_TRAVERSAL;
          return CUBQL_CONTINUE_TRAVERSAL;
        };
        ::cuBQL::fixedAnyShapeQuery::device::forEachLeaf(perLeaf,nodes,primIDs,overlaps);
      }

    } // ::cuBQL::fixedAnyShapeQuery::device
  } // ::cuBQL::fixedAnyShapeQuery
} // ::cuBQL

#undef CUBQL_DEVICE_CORE_CALLABLE
