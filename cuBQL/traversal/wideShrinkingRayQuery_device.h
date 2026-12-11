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

namespace cuBQL { namespace shrinkingRayQuery { namespace wideDevice {

// Header-free spellings of the integer types used by the upstream traversal.
using uint32_t = unsigned int;
using uint64_t = unsigned long long;
static_assert(sizeof(uint32_t) == 4 && uint32_t(-1) == 0xffffffffu,
              "cuBQL traversal requires a 32-bit unsigned integer");
static_assert(sizeof(uint64_t) == 8 && uint64_t(-1) == 0xffffffffffffffffull,
              "cuBQL traversal requires a 64-bit unsigned integer");

// Native CUDA bit-casts avoid byte-wise device code. The portable fallback
// is alias-safe and needs no CRT headers.
// Sorting the unsigned packed key preserves the original tie/float-bit order.
CUBQL_DEVICE_CORE_CALLABLE inline uint32_t distanceKey(float value)
{
#if defined(__CUDA_ARCH__)
  return __float_as_uint(value);
#else
  static_assert(sizeof(float) == sizeof(uint32_t), "32-bit distance key required");
  uint32_t result;
  const unsigned char *source = reinterpret_cast<const unsigned char *>(&value);
  unsigned char *target = reinterpret_cast<unsigned char *>(&result);
  for (uint32_t i = 0; i < sizeof(float); ++i) target[i] = source[i];
  return result;
#endif
}
CUBQL_DEVICE_CORE_CALLABLE inline float keyDistance(uint64_t key)
{
#if defined(__CUDA_ARCH__)
  return __uint_as_float((uint32_t)(key >> 32));
#else
  const uint32_t bits = (uint32_t)(key >> 32);
  float result;
  const unsigned char *source = reinterpret_cast<const unsigned char *>(&bits);
  unsigned char *target = reinterpret_cast<unsigned char *>(&result);
  for (uint32_t i = 0; i < sizeof(float); ++i) target[i] = source[i];
  return result;
#endif
}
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

template<int N> struct log_of { enum { value = -1 }; };
template<> struct log_of< 2> { enum { value = 1 }; };
template<> struct log_of< 4> { enum { value = 2 }; };
template<> struct log_of< 8> { enum { value = 3 }; };
template<> struct log_of<16> { enum { value = 4 }; };
template<> struct log_of<32> { enum { value = 5 }; };

template<int N>
struct ChildOrder {
  CUBQL_DEVICE_CORE_CALLABLE inline void clear(int i) { v[i] = (uint64_t)-1; }
  CUBQL_DEVICE_CORE_CALLABLE inline void set(int i, float dist, uint32_t payload)
  { v[i] = ((uint64_t)distanceKey(dist)<<32) | payload; }

  uint64_t v[N];
};

template<int N>
CUBQL_DEVICE_CORE_CALLABLE inline void sort(ChildOrder<N> &children)
{
// #pragma unroll
  for (int i=N-1;i>0;--i) {
// #pragma unroll
    for (int j=0;j<i;j++) {
      uint64_t c0 = children.v[j+0];
      uint64_t c1 = children.v[j+1];
      children.v[j+0] = min(c0,c1);
      children.v[j+1] = max(c0,c1);
    }
  }
}

// Preserve the original fixed-width, packed-key child ordering. Deferred
// leaves are not re-tested; Lambda updates its ray itself or terminates.
template<typename Node, int W, typename T, typename Intersect, typename Lambda>
CUBQL_DEVICE_CORE_CALLABLE inline void forEachLeaf(
    const Lambda &lambdaToCallOnEachLeaf, const Node *nodes, const uint32_t *primIDs, const Intersect &intersect)
{
    using node_t = Node;

      int traversalStack[64], * stackPtr = traversalStack;
      int nodeID = 0;

      ChildOrder<W> childOrder;

      // ------------------------------------------------------------------
      // traverse until there's nothing left to traverse:
      // ------------------------------------------------------------------
      while (true) {
          while (true) {
              while (nodeID == -1) {
                  if (stackPtr == traversalStack)
                      return;
                  nodeID = *--stackPtr;
                  // pop....
              }
              if (nodeID & (1u << 31))
                  break;

              node_t const& node = nodes[nodeID];
#pragma unroll
              for (int c = 0; c < W; c++) {
                  const auto child = node.children[c];
                  if (!node.children[c].valid)
                      childOrder.clear(c);
                  else {
                      T dist2;
                      bool o = intersect(child,dist2);
                      if (!o)
                          childOrder.clear(c);
                      else {
                          uint32_t payload = child.count ?
                              ((1u << 31) | (nodeID << log_of<W>::value) | c) : child.offset;
                          childOrder.set(c, dist2, payload);
                      }
                  }
              }
              sort(childOrder);
#pragma unroll
              for (int c = W - 1; c > 0; --c) {
                  uint64_t coc = childOrder.v[c];
                  if (coc != (uint64_t)(-1)) {
                      *stackPtr++ = coc;
                  }
              }
              if (childOrder.v[0] == (uint64_t)(-1)) {
                  nodeID = -1;
                  continue;
              }
              nodeID = (uint32_t)childOrder.v[0];
          }

          int c = nodeID & ((1 << log_of<W>::value) - 1);
          int n = (nodeID & 0x7fffffff) >> log_of<W>::value;
          int offset = nodes[n].children[c].offset;
          int count = nodes[n].children[c].count;

          if (count != 0) {
              // we're at a valid leaf: call the lambda and see if that gave
              // us a new, closer cull radius
              if (lambdaToCallOnEachLeaf(primIDs+offset,count) == CUBQL_TERMINATE_TRAVERSAL) return;
          }
          nodeID = -1;
      }
      return;
  }
template<typename Node, int W, typename T, typename Intersect, typename Lambda>
CUBQL_DEVICE_CORE_CALLABLE inline void forEachPrim(
    const Lambda &perPrim, const Node *nodes,
    const uint32_t *primIDs, const Intersect &intersect)
{
  auto perLeaf = [&](const uint32_t *leafPrims, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
      if (perPrim(leafPrims[i]) == CUBQL_TERMINATE_TRAVERSAL)
        return CUBQL_TERMINATE_TRAVERSAL;
    return CUBQL_CONTINUE_TRAVERSAL;
  };
  ::cuBQL::shrinkingRayQuery::wideDevice::forEachLeaf<Node,W,T>(perLeaf,nodes,primIDs,intersect);
}
}}}
#undef CUBQL_DEVICE_CORE_CALLABLE
