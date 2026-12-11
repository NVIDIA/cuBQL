// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "traversal_smoke_cases.h"
#include <cstdio>
int main()
{
  const int failures = traversal_smoke_tests::run();
  if (failures) std::fprintf(stderr, "%d traversal smoke test groups failed\n", failures);
  return failures ? 1 : 0;
}
