// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Dependency-free binary-BVH shrinking-radius traversal core. This header has
// no standard-library or cuBQL math dependencies so runtime compilers can use
// it with consumer-owned node and vector types.

#if defined(__CUDACC__) || defined(__HIPCC__)
#define CUBQL_DEVICE_CORE_CALLABLE __host__ __device__
#else
#define CUBQL_DEVICE_CORE_CALLABLE
#endif

namespace cuBQL {
  namespace shrinkingRadiusQuery {
    namespace device {

// Header-free spellings of the integer types used by the upstream traversal.
using uint32_t = unsigned int;
static_assert(sizeof(uint32_t) == 4 && uint32_t(-1) == 0xffffffffu,
              "cuBQL traversal requires a 32-bit unsigned integer");

// Match math/math.h: device scalar builtins, host standard-library rules.
template<typename T>
CUBQL_DEVICE_CORE_CALLABLE inline T min(T a, T b)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return ::min(a,b);
#else
  return b < a ? b : a;
#endif
}

template<typename T>
CUBQL_DEVICE_CORE_CALLABLE inline T max(T a, T b)
{
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return ::max(a,b);
#else
  return a < b ? b : a;
#endif
}

      // Keep native reads as direct field loads. Alternate layouts supply
      // the same operations on their own metadata representation.
      template<typename Node> struct NativeAdmin {
        using Admin = typename Node::Admin;
        CUBQL_DEVICE_CORE_CALLABLE Admin operator()(const Node &node) const { return node.admin; }
        CUBQL_DEVICE_CORE_CALLABLE static auto offset(const Admin &node) { return node.offset; }
        CUBQL_DEVICE_CORE_CALLABLE static auto count(const Admin &node) { return node.count; }
        CUBQL_DEVICE_CORE_CALLABLE static void clearCount(Admin &node) { node.count = 0; }
      };

      /*! Iterate over candidate leaves in a binary cuBQL BVH while the
        callback shrinks the squared search radius. Node provides the native
        Node::Admin type and admin.offset/admin.count fields. The distance
        callback avoids requiring cuBQL's higher-level math types.

        Leaf callbacks receive (primitiveIDs, primitiveCount), as in the public API.
        Expected signatures are:
          float sqrDistance(const Node &node);
          float perLeaf(const uint32_t *primIDs, uint32_t count);
      */
      template<typename Node, typename NodeLambda, typename LeafLambda, typename Access = NativeAdmin<Node>>
      CUBQL_DEVICE_CORE_CALLABLE inline void forEachLeaf(const LeafLambda &lambdaToExecuteForEachCandidateLeaf, Node *nodes,
                                                          const uint32_t *primIDs,
                                                          const NodeLambda &lambdaToExecuteForEachCandidateNode,
                                                          float sqrMaxSearchRadius, const Access &admin = {})
      {
      float sqrCullDist = sqrMaxSearchRadius;
      // Preserve upstream's 8-byte layout without its anonymous union,
      // which Warp's bundled NVRTC does not accept in this template.
      struct alignas(8) StackEntry {
        uint32_t idx;
        float    dist;
      };
      const int stackSize = 64;
      StackEntry traversalStack[stackSize], *stackPtr = traversalStack;
      auto node = admin(nodes[0]);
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
          if (Access::count(node) != 0)
            // it's a boy! - seriously: this is not a inner node, step
            // out of down-travesal and let leaf code pop in.
            break;

          uint32_t n0Idx = (uint32_t)Access::offset(node)+0;
          uint32_t n1Idx = (uint32_t)Access::offset(node)+1;
          Node &n0 = nodes[n0Idx];
          Node &n1 = nodes[n1Idx];
          float d0 = lambdaToExecuteForEachCandidateNode(n0);
          float d1 = lambdaToExecuteForEachCandidateNode(n1);
          if (min(d0,d1) >= sqrCullDist) {
            // both children are too far away; this is a dead end
            Access::clearCount(node);
            break;
          }

          uint32_t farID;
          if (d0 < d1) {
            // go left side, possibly pop right side
            node = admin(n0);
            farID = n1Idx;
          } else {
            // go left side, possibly pop right side
            node = admin(n1);
            farID = n0Idx;
          }
          float farChildDist = max(d0,d1);
          bool  bothInRange = (farChildDist < sqrCullDist);
          if (bothInRange) {
            if (stackPtr >= traversalStack+stackSize) {
              return;
            }
            *stackPtr++ = StackEntry{ farID, farChildDist }; }
        }

        if (Access::count(node) != 0) {
          // we're at a valid leaf: call the lambda and see if that gave
          // us a enw, closer cull radius
          float leafResult
            = lambdaToExecuteForEachCandidateLeaf(primIDs+Access::offset(node),Access::count(node));
          if (leafResult < 0.f) return;
          sqrCullDist = min(sqrCullDist,leafResult);
        }
        // ------------------------------------------------------------------
        // pop next un-traversed node from stack, discarding any nodes
        // that are more distant than whatever query radius we now have
        // ------------------------------------------------------------------
        while (true) {
          if (stackPtr == traversalStack)
            return;
          StackEntry fromStack = *--stackPtr;
          if (fromStack.dist <= sqrCullDist) {
            node = admin(nodes[fromStack.idx]);
            // found one!
            break;
          }
          // discard this one, it's too far away (apparently the search
          // radius has shrunk since we pushed this node
          continue;
        }
      }
    }

      // Primitive expansion shares the leaf traversal; no second BVH walk.
      template<typename Node, typename NodeLambda, typename Lambda, typename Access = NativeAdmin<Node>>
      CUBQL_DEVICE_CORE_CALLABLE inline void forEachPrim(const Lambda &perPrim, Node *nodes, const uint32_t *primIDs, const NodeLambda &sqrDistance, float sqrMaxSearchRadius, const Access &admin = {})
      {
        auto perLeaf = [&](const uint32_t *leafPrims, uint32_t count) {
          float result = sqrMaxSearchRadius;
          for (uint32_t i = 0; i < count; ++i) {
            const float next = perPrim(leafPrims[i]);
            if (next < 0.f) return next;
            result = min(result,next);
          }
          return result;
        };
        ::cuBQL::shrinkingRadiusQuery::device::forEachLeaf(
            perLeaf,nodes,primIDs,sqrDistance,sqrMaxSearchRadius,admin);
      }

    } // ::cuBQL::shrinkingRadiusQuery::device
  } // ::cuBQL::shrinkingRadiusQuery
} // ::cuBQL

#undef CUBQL_DEVICE_CORE_CALLABLE
