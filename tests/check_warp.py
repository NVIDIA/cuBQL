#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run candidate traversal smoke cases through Warp's WP_NO_CRT NVRTC path.

Warp is an optional test dependency, not a cuBQL dependency. Missing Warp or
CUDA returns skip code 77; --require turns unavailable prerequisites into a
failure for CI. Compiler errors, unsupported Warp interfaces, and incorrect
GPU results always fail. No installed Warp/cuBQL files are modified.
"""
import argparse
import ctypes
import importlib
import importlib.util
import inspect
from pathlib import Path
import shutil
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path,
                        default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--require", action="store_true")
    args = parser.parse_args()

    def unavailable(message):
        print(("FAIL: " if args.require else "SKIP: ") + message)
        return 1 if args.require else 77

    try:
        import warp as wp
    except ModuleNotFoundError as error:
        if error.name != "warp":
            raise
        return unavailable("install warp-lang in the test Python environment")

    # Warp has moved these modules between releases. Keep the low-level API
    # dependency explicit; never silently replace this with a plain NVRTC test.
    prefix = "warp._src" if importlib.util.find_spec("warp._src") else "warp"
    build = importlib.import_module(prefix + ".build")
    context = importlib.import_module(prefix + ".context")
    parameters = inspect.signature(build.build_cuda).parameters
    if "use_precompiled_headers" not in parameters or not hasattr(build, "warp_home"):
        raise RuntimeError("unsupported Warp build API: test must explicitly disable PCH")

    root = args.root.resolve()
    original_home = build.warp_home
    builtin = Path(original_home) / "native/builtin.h"
    if not builtin.is_file():
        raise RuntimeError(f"Warp native headers are unavailable: {builtin}")

    with tempfile.TemporaryDirectory(prefix="cubql-warp-no-crt-") as directory:
        work = Path(directory)
        original_cache = wp.config.kernel_cache_dir
        wp.config.kernel_cache_dir = str(work / "cache")
        module = None
        device = None
        try:
            wp.init()
            if not wp.get_cuda_devices():
                return unavailable("no CUDA device available to Warp")
            device = wp.get_device(args.device)
            if not device.is_cuda:
                raise RuntimeError("Warp no-CRT execution requires a CUDA device")

            # An isolated include overlay selects this checkout's cores, while
            # builtin.h and its own relative includes come from installed Warp.
            native = work / "headers/native"
            traversal = native / "cuBQL/traversal"
            traversal.mkdir(parents=True)
            for header in (root / "cuBQL/traversal").glob("*_device.h"):
                shutil.copyfile(header, traversal / header.name)
            shutil.copyfile(root / "tests/traversal_smoke_cases.h", native / "traversal_smoke_cases.h")
            adapter = root / "cuBQL/traversal/shrinkingRadiusQuery_layout.h"
            shutil.copyfile(adapter, traversal / adapter.name)
            cases = root / "tests/layout_adapter_cases.h"
            shutil.copyfile(cases, native / cases.name)
            (native / "builtin.h").write_text(
                f'#include "{builtin.resolve().as_posix()}"\n', encoding="utf-8")
            source = work / "warp_no_crt.cu"
            shutil.copyfile(root / "tests/warp_no_crt.cu", source)
            output = work / "warp_no_crt.ptx"
            build.warp_home = str(work / "headers")
            options = {"use_precompiled_headers": False}
            if "pch_dir" in parameters:
                options["pch_dir"] = None
            build.build_cuda(str(source), device.arch, str(output), **options)
            module = build.load_cuda(str(output), device)
            if not module:
                raise RuntimeError("Warp could not load the candidate CUDA module")
            core = context.runtime.core
            kernel = core.wp_cuda_get_kernel(
                device.context, module, b"cubql_warp_no_crt_probe")
            if not kernel:
                raise RuntimeError("Warp could not find the candidate probe kernel")
            # A sentinel prevents an unexecuted/no-op kernel from passing.
            failures = wp.full(1, -1, dtype=wp.int32, device=device)
            pointer = ctypes.c_void_p(failures.ptr)
            arguments = (ctypes.c_void_p * 1)(ctypes.addressof(pointer))
            status = core.wp_cuda_launch_kernel(
                device.context, kernel, 1, 0, 1, 0, 1, 0, arguments,
                device.stream.cuda_stream, None)
            if status:
                raise RuntimeError(f"Warp kernel launch failed: {status}")
            wp.synchronize_device(device)
            result = int(failures.numpy()[0])
            if result != 0:
                raise RuntimeError(f"Warp no-CRT traversal smoke checks failed: {result}")
            print(f"PASS: candidate traversal smoke cases compiled and executed through Warp "
                  f"{wp.__version__} WP_NO_CRT on {device.name}, PCH disabled")
            return 0
        finally:
            if module:
                context.runtime.core.wp_cuda_unload_module(device.context, module)
            build.warp_home = original_home
            wp.config.kernel_cache_dir = original_cache


if __name__ == "__main__":
    raise SystemExit(main())
