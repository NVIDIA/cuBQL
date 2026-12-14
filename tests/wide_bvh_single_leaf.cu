// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! makes sure that wide BVHes get built properly even if the binary
    BVH they're made from has only a single (leaf) node, see
    https://github.com/NVIDIA/cuBQL/issues/64 */

#define CUBQL_GPU_BUILDER_IMPLEMENTATION 1
#include "cuBQL/bvh.h"
#include <cstdio>
#include <vector>

using namespace cuBQL;

/*! builds wide BVH over given number of prims, and checks that each
    prim is reachable exactly once */
template<int WIDTH>
bool test(int numPrims, int makeLeafThreshold)
{
  using bvh_t = WideBVH<float,3,WIDTH>;

  std::vector<box3f> h_boxes(numPrims);
  for (int i=0;i<numPrims;i++) {
    h_boxes[i].lower = vec3f(float(i));
    h_boxes[i].upper = vec3f(i+1.f);
  }
  box3f *d_boxes = 0;
  CUBQL_CUDA_CALL(Malloc((void**)&d_boxes,numPrims*sizeof(box3f)));
  CUBQL_CUDA_CALL(Memcpy(d_boxes,h_boxes.data(),numPrims*sizeof(box3f),
                         cudaMemcpyHostToDevice));

  BuildConfig config;
  config.makeLeafThreshold = makeLeafThreshold;
  DeviceMemoryResource memResource;
  bvh_t bvh;
  gpuBuilder(bvh,(const box3f*)d_boxes,numPrims,config,0,memResource);

  std::vector<typename bvh_t::Node> nodes(bvh.numNodes);
  std::vector<uint32_t> primIDs(bvh.numPrims);
  CUBQL_CUDA_CALL(Memcpy(nodes.data(),bvh.nodes,nodes.size()*sizeof(nodes[0]),
                         cudaMemcpyDeviceToHost));
  CUBQL_CUDA_CALL(Memcpy(primIDs.data(),bvh.primIDs,
                         primIDs.size()*sizeof(primIDs[0]),
                         cudaMemcpyDeviceToHost));
  ::cuBQL::cuda::free(bvh,0,memResource);
  CUBQL_CUDA_CALL(Free(d_boxes));

  std::vector<int> timesFound(numPrims);
  bool ok = true;
  for (auto &node : nodes)
    for (auto &child : node.children) {
      if (!child.valid) continue;
      if (child.count == 0) {
        ok = ok && child.offset < nodes.size();
        continue;
      }
      for (size_t i=0;i<child.count;i++) {
        const size_t idx = child.offset+i;
        if (idx >= primIDs.size() || primIDs[idx] >= (uint32_t)numPrims)
          ok = false;
        else
          timesFound[primIDs[idx]]++;
      }
    }
  for (int n : timesFound) ok = ok && n == 1;
  printf("width %i, %i prim(s), makeLeafThreshold %i: %s\n",
         WIDTH,numPrims,makeLeafThreshold,ok?"ok":"FAILED");
  return ok;
}

template<int WIDTH>
bool testAll()
{
  bool ok = true;
  // root is a leaf:
  ok = test<WIDTH>(1,0) && ok;
  ok = test<WIDTH>(5,8) && ok;
  // root is an inner node:
  ok = test<WIDTH>(2,0) && ok;
  ok = test<WIDTH>(5,0) && ok;
  ok = test<WIDTH>(100,0) && ok;
  return ok;
}

int main(int, char **)
{
  bool ok = testAll<4>();
  ok = testAll<8>() && ok;
  return ok ? 0 : 1;
}
