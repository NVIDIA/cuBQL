// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// SMOKE EXECUTION TEST: NVCC-built driver runs synthetic cases on a CUDA GPU.
// This uses CUDA runtime headers; it is not Warp's actual JIT compiler path.
#include <cuda_runtime.h>
#include <cstdio>
#define WP_NO_CRT
#include "traversal_smoke_cases.h"

__global__ void runTraversalSmokeCases(int *failures)
{
  if (blockIdx.x || blockIdx.y || blockIdx.z ||
      threadIdx.x || threadIdx.y || threadIdx.z) return;
  *failures = traversal_smoke_tests::run();
}

int main()
{
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
  int *deviceFailures = nullptr;
  if (cudaMalloc(&deviceFailures,sizeof(int)) != cudaSuccess) return 1;
  runTraversalSmokeCases<<<1,1>>>(deviceFailures);
  int failures = -1;
  const cudaError_t status = cudaMemcpy(
      &failures,deviceFailures,sizeof(int),cudaMemcpyDeviceToHost);
  cudaFree(deviceFailures);
  if (status != cudaSuccess) {
    std::fprintf(stderr,"CUDA traversal smoke test failed: %s\n",cudaGetErrorString(status));
    return 1;
  }
  if (failures) std::fprintf(stderr,"%d GPU traversal smoke test groups failed\n",failures);
  return failures ? 1 : 0;
}
