// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Compile each public header in its own TU so preceding includes cannot hide
// missing dependencies in the integrated leaf adapters.
// CMake sets CUBQL_TEST_HEADER to the header path for each build target.
#include CUBQL_TEST_HEADER
