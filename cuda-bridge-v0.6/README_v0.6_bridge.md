# Arc-B580-CUDA-Bridge v0.6 (Module 2: Native CUDA 12 / cuBLASLt / Half-Precision / LLM Decode Bridge)

Native Level Zero + SPIR-V (`kernels_v6.spv`) translation layer allowing unmodified Windows CUDA 12 C/C++ binaries (such as `llama.cpp`, GGML, custom CUDA runners) to execute on **Intel Arc B580 (Xe2)** via drop-in DLL aliases (`nvcuda.dll`, `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`).

## What's New in v0.6 (Module 2)

1. **FP16 & BF16 GEMM + 3D Strided Batched GEMM (`kernels_v6.zig`, `cublas_v6.c`)**
   - `cublasHgemm`, `cublasSgemmEx`, `cublasGemmEx`, `cublasGemmStridedBatchedEx` across NN/NT/TN/TT layouts for FP32, FP16 (`CUDA_R_16F`), and BF16 (`CUDA_R_16BF`).
   - Built with `-target spirv64-opencl -mcpu=generic+v1_2+int64+int16+int8 -O ReleaseFast` so native 16-bit/8-bit global stores/loads execute cleanly without sub-word alignment corruption.
2. **Decode GEMV + GGML `Q4_0` Dequantize-GEMV (`kernels_v6.zig`, `cublas_v6.c`)**
   - `gemv_f32`, `gemv_f16`, `gemv_bf16`, `cublasSgemv_v2`, and `gemv_q4_0_f32` (direct 18-byte `block_q4_0` dequantization in kernel for LLM token generation).
3. **LLM Attention & Positional Kernels (`kernels_v6.zig`, `bridge_v6.c`)**
   - `rope_f32` (NeoX rotary positional embedding), `causal_sdpa_f32` (grouped-query causal scaled dot-product attention), `fused_add_rmsnorm_f32`.
4. **cuBLASLt (`arc_cublaslt_v6.dll` -> `cublasLt64_12.dll`)**
   - Implements `cublasLtCreate/Destroy`, matmul/layout/preference descriptor create/destroy/set, `cublasLtMatmulAlgoGetHeuristic`, and `cublasLtMatmul`.
5. **CUDA 12 Async Stream-Ordered Memory Pool (`arc_cuda_v6.dll`, `arc_cudart_v6.dll`)**
   - `cuDeviceGetDefaultMemPool` / `cudaDeviceGetDefaultMemPool`, `cuMemPoolTrimTo` / `cudaMemPoolTrimTo`, `cuMemPoolSetAttribute` / `cuMemPoolGetAttribute`, `cuMemAllocAsync` / `cudaMallocAsync`, `cuMemFreeAsync` / `cudaFreeAsync` (`POOL_LIMIT=256`, `DEVICE_ALLOC_LIMIT=2048`).
6. **CUDA 12 Drop-in Aliases (`make_dropin_aliases.ps1` -> `dropin_cuda12\`)**
   - Generates `nvcuda.dll`, `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll` (and companion `arc_cuda_v6.dll`, `arc_cublas_v6.dll`, `kernels_v6.spv`).

## Verified Results on Intel Arc B580 (`11,875.6 MB` VRAM, `ARC_CUDA_DISABLE_CACHE=1`)

From `verify-v0.6-bridge.json` (`test_v6_cuda_c.exe`):
- `result`: `"pass"` (zero compiler warnings, zero IGC register spills)
- `cuda12_mempool_ok`: `true` (`mempool_unpooled_us = 10.03`, `mempool_pooled_us = 0.08`, **`127.0x`** speedup)
- `fp16_4modes_max_abs_err`: `2.44140625e-04`
- `bf16_4modes_max_abs_err`: `7.62939453e-06`
- `cublaslt_fp32_max_abs_err`: `5.36441803e-07`
- `cublaslt_fp16_max_abs_err`: `2.44140625e-04`
- `gemv_f32_4096_max_abs_err`: `3.57627869e-06`
- `gemv_f16_4096_max_abs_err`: `4.88281250e-04` (`10.62 GB/s`)
- `gemv_bf16_4096_max_abs_err`: `7.62939453e-06`
- `gemv_q4_0_4096_max_abs_err`: `1.90734863e-06` (`18.08 GB/s`)
- `rope_f32_max_abs_err`: `2.98023224e-08`
- `causal_sdpa_f32_gqa_max_abs_err`: `2.98023224e-08`
- `batched_3d_fp16_max_abs_err`: `3.81469727e-06`
- `cuda_graph_50_no_sync_ok`: `true`

From `bench-v0.6-bridge.json` (`bench_v6_gemm.py`):
- `fp32`: 512 -> `2.175 ms` (`123.39 GFLOPS`), 1024 -> `0.37 ms` (`5804.32 GFLOPS`), 2048 -> `9.15 ms` (`1877.6 GFLOPS`)
- `fp16`: 1024 -> `6.921 ms` (`310.3 GFLOPS`), 2048 -> `28.255 ms` (`608.03 GFLOPS`)
- `bf16`: 1024 -> `4.657 ms` (`461.14 GFLOPS`), 2048 -> `9.875 ms` (`1739.8 GFLOPS`)
- `batched_16x256x256x256_fp16`: `4.696 ms` (`114.32 GFLOPS`)

## Usage

1. Rebuild from source (optional — prebuilt DLLs and SPV are included):
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\build_v6.ps1
   powershell -ExecutionPolicy Bypass -File .\make_dropin_aliases.ps1
   ```
2. Put `dropin_cuda12\` ahead of your target CUDA 12 executable's working directory or `PATH`, or copy the DLLs + `kernels_v6.spv` next to the `.exe`.
3. Verify locally:
   ```powershell
   $env:ARC_CUDA_DISABLE_CACHE = "1"
   .\test_v6_cuda_c.exe
   ```
