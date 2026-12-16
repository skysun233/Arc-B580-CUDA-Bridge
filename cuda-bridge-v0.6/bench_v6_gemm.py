"""FP32 / FP16 / BF16 GEMM & Batched GFLOPS benchmark for Arc-B580-CUDA-Bridge v0.6."""
from __future__ import annotations

import ctypes as c
import json
import os
import statistics
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parent


def bench_bridge_v6() -> dict:
    os.add_dll_directory(str(BASE))
    rt = c.CDLL(str(BASE / "arc_cudart_v6.dll"))
    bl = c.CDLL(str(BASE / "arc_cublas_v6.dll"))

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
    cublasGemmEx = bl.cublasGemmEx
    cublasGemmEx.argtypes = [
        c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int,
        c.c_void_p, c.c_void_p, c.c_int, c.c_int,
        c.c_void_p, c.c_int, c.c_int,
        c.c_void_p, c.c_void_p, c.c_int, c.c_int,
        c.c_int, c.c_int,
    ]
    cublasGemmStridedBatchedEx = bl.cublasGemmStridedBatchedEx
    cublasGemmStridedBatchedEx.argtypes = [
        c.c_void_p, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int,
        c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_longlong,
        c.c_void_p, c.c_int, c.c_int, c.c_longlong,
        c.c_void_p, c.c_void_p, c.c_int, c.c_int, c.c_longlong,
        c.c_int, c.c_int, c.c_int,
    ]

    handle = c.c_void_p()
    assert cublasCreate(c.byref(handle)) == 0
    ev0, ev1 = c.c_void_p(), c.c_void_p()
    assert cudaEventCreate(c.byref(ev0)) == 0
    assert cudaEventCreate(c.byref(ev1)) == 0

    alpha, beta = c.c_float(1.0), c.c_float(0.0)
    CUBLAS_COMPUTE_32F = 68

    out = {"fp32": [], "fp16": [], "bf16": [], "batched_16x256x256x256_fp16": {}}
    try:
        for dtype_name, dt_id, eb, sizes in (
            ("fp32", 0, 4, [512, 1024, 2048]),
            ("fp16", 2, 2, [1024, 2048]),
            ("bf16", 14, 2, [1024, 2048]),
        ):
            for n in sizes:
                nbytes = n * n * eb
                dA, dB, dC = c.c_void_p(), c.c_void_p(), c.c_void_p()
                assert cudaMalloc(c.byref(dA), nbytes) == 0
                assert cudaMalloc(c.byref(dB), nbytes) == 0
                assert cudaMalloc(c.byref(dC), nbytes) == 0
                host = (c.c_uint8 * nbytes)()
                assert cudaMemcpy(dA, host, nbytes, 1) == 0
                assert cudaMemcpy(dB, host, nbytes, 1) == 0

                assert cublasGemmEx(
                    handle, 0, 0, n, n, n,
                    c.byref(alpha), dA, dt_id, n, dB, dt_id, n,
                    c.byref(beta), dC, dt_id, n, CUBLAS_COMPUTE_32F, 0
                ) == 0
                assert cudaDeviceSynchronize() == 0

                iters = 5 if n <= 1024 else 3
                times = []
                for _ in range(iters):
                    cudaEventRecord(ev0, None)
                    assert cublasGemmEx(
                        handle, 0, 0, n, n, n,
                        c.byref(alpha), dA, dt_id, n, dB, dt_id, n,
                        c.byref(beta), dC, dt_id, n, CUBLAS_COMPUTE_32F, 0
                    ) == 0
                    cudaEventRecord(ev1, None)
                    cudaEventSynchronize(ev1)
                    ms = c.c_float()
                    cudaEventElapsedTime(c.byref(ms), ev0, ev1)
                    times.append(float(ms.value))

                med_ms = statistics.median(times)
                gflops = (2.0 * n * n * n) / (med_ms * 1e6)
                out[dtype_name].append({"size": n, "median_ms": round(med_ms, 3), "gflops": round(gflops, 2)})
                cudaFree(dA); cudaFree(dB); cudaFree(dC)

        # 3D single-launch batched FP16 GEMM (16 x 256 x 256 x 256)
        batch, bn = 16, 256
        stride = bn * bn
        nbytes = batch * stride * 2
        dA, dB, dC = c.c_void_p(), c.c_void_p(), c.c_void_p()
        assert cudaMalloc(c.byref(dA), nbytes) == 0
        assert cudaMalloc(c.byref(dB), nbytes) == 0
        assert cudaMalloc(c.byref(dC), nbytes) == 0
        assert cublasGemmStridedBatchedEx(
            handle, 0, 0, bn, bn, bn,
            c.byref(alpha), dA, 2, bn, stride, dB, 2, bn, stride,
            c.byref(beta), dC, 2, bn, stride, batch, CUBLAS_COMPUTE_32F, 0
        ) == 0
        assert cudaDeviceSynchronize() == 0
        b_times = []
        for _ in range(10):
            cudaEventRecord(ev0, None)
            assert cublasGemmStridedBatchedEx(
                handle, 0, 0, bn, bn, bn,
                c.byref(alpha), dA, 2, bn, stride, dB, 2, bn, stride,
                c.byref(beta), dC, 2, bn, stride, batch, CUBLAS_COMPUTE_32F, 0
            ) == 0
            cudaEventRecord(ev1, None)
            cudaEventSynchronize(ev1)
            ms = c.c_float()
            cudaEventElapsedTime(c.byref(ms), ev0, ev1)
            b_times.append(float(ms.value))
        med_ms = statistics.median(b_times)
        gflops = (2.0 * batch * bn * bn * bn) / (med_ms * 1e6)
        out["batched_16x256x256x256_fp16"] = {"median_ms": round(med_ms, 3), "gflops": round(gflops, 2)}
        cudaFree(dA); cudaFree(dB); cudaFree(dC)
    finally:
        cudaEventDestroy(ev0)
        cudaEventDestroy(ev1)
        cublasDestroy(handle)
    return out


def main() -> int:
    res = {
        "device": torch.xpu.get_device_name(0),
        "arc_cublas_v6": bench_bridge_v6(),
    }
    out = BASE / "bench-v0.6-bridge.json"
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
