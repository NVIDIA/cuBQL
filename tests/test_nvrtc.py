#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""COMPILE ONLY: instantiate traversal calls using only virtual headers.

WP_NO_CRT alone does not restrict NVCC/NVRTC. Deliberately supply no filesystem
include paths, and verify that adding a standard-library dependency fails.
No PTX is loaded and no CUDA kernel is launched. This is not Warp's JIT.
"""
import ctypes as c
import ctypes.util
from pathlib import Path
import sys

root = Path(sys.argv[1])
try:
    nvrtc = c.CDLL(ctypes.util.find_library("nvrtc") or "libnvrtc.so")
except OSError as error:
    print(f"NVRTC unavailable: {error}")
    sys.exit(77)

nvrtc.nvrtcCreateProgram.argtypes = [
    c.POINTER(c.c_void_p), c.c_char_p, c.c_char_p, c.c_int,
    c.POINTER(c.c_char_p), c.POINTER(c.c_char_p)]
nvrtc.nvrtcCompileProgram.argtypes = [c.c_void_p, c.c_int, c.POINTER(c.c_char_p)]
nvrtc.nvrtcGetProgramLogSize.argtypes = [c.c_void_p, c.POINTER(c.c_size_t)]
nvrtc.nvrtcGetProgramLog.argtypes = [c.c_void_p, c.c_void_p]
nvrtc.nvrtcDestroyProgram.argtypes = [c.POINTER(c.c_void_p)]

headers = sorted((root / "cuBQL/traversal").glob("*_device.h"))
headers.append(root / "cuBQL/traversal/shrinkingRadiusQuery_layout.h")
headers.extend(root / "tests" / name for name in
               ("traversal_smoke_cases.h", "layout_adapter_cases.h"))
names = [(p.name if p.parent.name == "tests" else str(p.relative_to(root))).encode()
         for p in headers]
contents = [p.read_bytes() for p in headers]
array = c.c_char_p * len(headers)


def compile_source(source):
    program = c.c_void_p()
    status = nvrtc.nvrtcCreateProgram(
        c.byref(program), source, b"probe.cu", len(headers),
        array(*contents), array(*names))
    if status:
        raise RuntimeError(f"nvrtcCreateProgram failed: {status}")
    try:
        options = [b"--std=c++17", b"--device-as-default-execution-space"]
        status = nvrtc.nvrtcCompileProgram(
            program, len(options), (c.c_char_p * len(options))(*options))
        size = c.c_size_t()
        nvrtc.nvrtcGetProgramLogSize(program, c.byref(size))
        log = c.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(program, log)
        return status, log.value.decode()
    finally:
        nvrtc.nvrtcDestroyProgram(c.byref(program))


source = (root / "tests/no_crt_device_cores.cu").read_bytes()
status, log = compile_source(source)
if status:
    raise SystemExit(f"Include-free template instantiation failed ({status}):\n{log}")
status, log = compile_source(b"#include <vector>\n" + source)
if not status or "vector" not in log:
    raise SystemExit("Negative control did not reject the standard-library include")
print("COMPILE ONLY (no kernel execution): all seven cores instantiated through NVRTC without filesystem include paths; "
      "standard-library negative control rejected.")
