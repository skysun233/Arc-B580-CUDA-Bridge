"""GEMM & Batched 3D GEMM GFLOPS benchmark for Arc-B580-CUDA-Bridge v0.5 vs PyTorch XPU."""
from __future__ import annotations

import ctypes as c
import json
import os
import statistics
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent


def bench_arc_cublas(sizes: list[int]) -> tuple[list[dict], dict]:
    os.add_dll_directory(str(BASE))
    rt = c.CDLL(str(BASE / "arc_cudart_v5.dll"))
    bl = c.CDLL(str(BASE / "arc_cublas_v5.dll"))

    cudaMalloc = rt.cudaMalloc
    cudaMalloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t]
    cudaFree = rt.cudaFree
    cudaFree.argtypes = [c.c_void_p]
    cudaMemcpy = rt.cudaMemcpy
    cudaMemcpy.argtypes = [c.c_void_p, c.c_void_p, c.c_size_t, c.c_int]
    cudaEventCreate = rt.cudaEventCreate
    cudaEventCreate.argtypes = [c.POINTER(c.c_void_p)]
    cudaEventDestroy = rt.cudaEventDestroy
    cudaEventDestroy.argtypes = [c.c_void_p]
    cudaEventRecord = rt.cudaEventRecord
    cudaEventRecord.argtypes = [c.c_void_p, c.c_void_p]
    cudaEventSynchronize = rt.cudaEventSynchronize
    cudaEventSynchronize.argtypes = [c.c_void_p]
    cudaEventElapsedTime = rt.cudaEventElapsedTime
    cudaEventElapsedTime.argtypes = [c.POINTER(c.c_float), c.c_void_p, c.c_void_p]
    cudaDeviceSynchronize = rt.cudaDeviceSynchronize

    cublasCreate = bl.cublasCreate_v2
    cublasCreate.argtypes = [c.POINTER(c.c_void_p)]
    cublasDestroy = bl.cublasDestroy_v2
    cublasDestroy.argtypes = [c.c_void_p]
    cublasSgemm = bl.cublasSgemm_v2
    cublasSgemm.argtypes = [
        c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int,
        c.POINTER(c.c_float), c.c_void_p, c.c_int, c.c_void_p, c.c_int,
        c.POINTER(c.c_float), c.c_void_p, c.c_int,
    ]
    cublasSgemmStridedBatched = bl.cublasSgemmStridedBatched
    cublasSgemmStridedBatched.argtypes = [
        c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int,
        c.POINTER(c.c_float), c.c_void_p, c.c_int, c.c_longlong,
        c.c_void_p, c.c_int, c.c_longlong,
        c.POINTER(c.c_float), c.c_void_p, c.c_int, c.c_longlong,
        c.c_int,
    ]

    handle = c.c_void_p()
    assert cublasCreate(c.byref(handle)) == 0
    ev0, ev1 = c.c_void_p(), c.c_void_p()
    assert cudaEventCreate(c.byref(ev0)) == 0
    assert cudaEventCreate(c.byref(ev1)) == 0

    results = []
    batched_res = {}
    alpha, beta = c.c_float(1.0), c.c_float(0.0)
    try:
        for n in sizes:
            nbytes = n * n * 4
            dA, dB, dC = c.c_void_p(), c.c_void_p(), c.c_void_p()
            assert cudaMalloc(c.byref(dA), nbytes) == 0
            assert cudaMalloc(c.byref(dB), nbytes) == 0
            assert cudaMalloc(c.byref(dC), nbytes) == 0

            host_buf = (c.c_float * (n * n))()
            for idx in range(min(len(host_buf), 4096)):
                host_buf[idx] = 0.01 * ((idx % 17) + 1)
            assert cudaMemcpy(dA, host_buf, nbytes, 1) == 0
            assert cudaMemcpy(dB, host_buf, nbytes, 1) == 0

            assert cublasSgemm(handle, 0, 0, n, n, n, c.byref(alpha), dA, n, dB, n, c.byref(beta), dC, n) == 0
            assert cudaDeviceSynchronize() == 0

            iters = 5 if n <= 1024 else 3
            times = []
            for _ in range(iters):
                cudaEventRecord(ev0, None)
                assert cublasSgemm(handle, 0, 0, n, n, n, c.byref(alpha), dA, n, dB, n, c.byref(beta), dC, n) == 0
                cudaEventRecord(ev1, None)
                cudaEventSynchronize(ev1)
                ms = c.c_float()
                cudaEventElapsedTime(c.byref(ms), ev0, ev1)
                times.append(float(ms.value))

            med_ms = statistics.median(times)
            gflops = (2.0 * n * n * n) / (med_ms * 1e6)
            results.append({"size": n, "median_ms": round(med_ms, 3), "gflops": round(gflops, 2)})

            cudaFree(dA)
            cudaFree(dB)
            cudaFree(dC)

        # Batched 3D single-launch benchmark: 16 x 256 x 256 x 256
        batch, bn = 16, 256
        stride = bn * bn
        total_elems = batch * stride
        nbytes = total_elems * 4
        dA, dB, dC = c.c_void_p(), c.c_void_p(), c.c_void_p()
        assert cudaMalloc(c.byref(dA), nbytes) == 0
        assert cudaMalloc(c.byref(dB), nbytes) == 0
        assert cudaMalloc(c.byref(dC), nbytes) == 0
        host_buf = (c.c_float * total_elems)()
        for idx in range(min(total_elems, 4096)):
            host_buf[idx] = 0.01 * ((idx % 17) + 1)
        assert cudaMemcpy(dA, host_buf, nbytes, 1) == 0
        assert cudaMemcpy(dB, host_buf, nbytes, 1) == 0

        assert cublasSgemmStridedBatched(handle, 0, 0, bn, bn, bn, c.byref(alpha), dA, bn, stride, dB, bn, stride, c.byref(beta), dC, bn, stride, batch) == 0
        assert cudaDeviceSynchronize() == 0

        b_times = []
        for _ in range(10):
            cudaEventRecord(ev0, None)
            assert cublasSgemmStridedBatched(handle, 0, 0, bn, bn, bn, c.byref(alpha), dA, bn, stride, dB, bn, stride, c.byref(beta), dC, bn, stride, batch) == 0
            cudaEventRecord(ev1, None)
            cudaEventSynchronize(ev1)
            ms = c.c_float()
            cudaEventElapsedTime(c.byref(ms), ev0, ev1)
            b_times.append(float(ms.value))

        med_ms = statistics.median(b_times)
        gflops = (2.0 * batch * bn * bn * bn) / (med_ms * 1e6)
        batched_res = {"shape": "16x256x256x256", "median_ms": round(med_ms, 3), "gflops": round(gflops, 2)}
        cudaFree(dA)
        cudaFree(dB)
        cudaFree(dC)
    finally:
        cudaEventDestroy(ev0)
        cudaEventDestroy(ev1)
        cublasDestroy(handle)
    return results, batched_res


def bench_torch_xpu(sizes: list[int]) -> tuple[list[dict], dict]:
    results = []
    dev = torch.device("xpu:0")
    for n in sizes:
        a = torch.randn((n, n), dtype=torch.float32, device=dev)
        b = torch.randn((n, n), dtype=torch.float32, device=dev)
        _ = a @ b
        torch.xpu.synchronize()

        iters = 5 if n <= 1024 else 3
        times = []
        for _ in range(iters):
            e0 = torch.xpu.Event(enable_timing=True)
            e1 = torch.xpu.Event(enable_timing=True)
            e0.record()
            _ = a @ b
            e1.record()
            torch.xpu.synchronize()
            times.append(float(e0.elapsed_time(e1)))
        med_ms = statistics.median(times)
        gflops = (2.0 * n * n * n) / (med_ms * 1e6)
        results.append({"size": n, "median_ms": round(med_ms, 3), "gflops": round(gflops, 2)})
        del a, b
        torch.xpu.empty_cache()

    batch, bn = 16, 256
    ba = torch.randn((batch, bn, bn), dtype=torch.float32, device=dev)
    bb = torch.randn((batch, bn, bn), dtype=torch.float32, device=dev)
    _ = torch.bmm(ba, bb)
    torch.xpu.synchronize()
    b_times = []
    for _ in range(10):
        e0 = torch.xpu.Event(enable_timing=True)
        e1 = torch.xpu.Event(enable_timing=True)
        e0.record()
        _ = torch.bmm(ba, bb)
        e1.record()
        torch.xpu.synchronize()
        b_times.append(float(e0.elapsed_time(e1)))
    med_ms = statistics.median(b_times)
    gflops = (2.0 * batch * bn * bn * bn) / (med_ms * 1e6)
    batched_xpu = {"shape": "16x256x256x256", "median_ms": round(med_ms, 3), "gflops": round(gflops, 2)}
    del ba, bb
    torch.xpu.empty_cache()
    return results, batched_xpu


def main() -> int:
    sizes = [512, 1024, 2048]
    arc_res, arc_batched = bench_arc_cublas(sizes)
    xpu_res, xpu_batched = bench_torch_xpu(sizes)
    payload = {
        "device": torch.xpu.get_device_name(0),
        "sizes": sizes,
        "arc_cublas_v5_zig_spirv": arc_res,
        "torch_xpu_onednn_fp32": xpu_res,
        "batched_16x256x256x256": {
            "arc_cublas_v5_3d_single_launch": arc_batched,
            "torch_xpu_bmm": xpu_batched,
        },
    }
    out = BASE / "bench-v0.5.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
