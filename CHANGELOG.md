# Changelog

## [v0.7.0-rc.2](./cuda-bridge-v0.7.0-rc.2/README.md)

- Added a standalone Windows x64 bridge for the tested CUDA Strata 0.1.77 Q4-lite binary on Intel Arc B580. This continues the [rc.1 source](https://github.com/skysun233/Arc-B580-CUDA-Bridge/tree/7b71fa573d19d4d2ecb1738dd7d9a1579e281a7c/cuda-bridge-v0.7).
- Added batched prompt processing, vectorized Q8 MMVQ for one to four columns, sliced GDN updates and expert graph replay tests.
- Included a text profile generator with a compatibility option, source checksums and standalone regression tests. Existing v0.6 and Python compatibility directories are unchanged.

## v0.6 (2026-12-16)

### Module 2: Native CUDA 12 / cuBLASLt / Half-Precision / LLM Decode Bridge (`cuda-bridge-v0.6`)
- Added FP16 (`CUDA_R_16F`) & BF16 (`CUDA_R_16BF`) GEMM and 3D strided batched GEMM kernels across NN/NT/TN/TT layouts (`kernels_v6.zig`, `cublas_v6.c`: `cublasHgemm`, `cublasSgemmEx`, `cublasGemmEx`, `cublasGemmStridedBatchedEx`).
- Fixed odd-index 16-bit SPIR-V global memory stores by compiling `kernels_v6.zig` with `-target spirv64-opencl -mcpu=generic+v1_2+int64+int16+int8 -O ReleaseFast` (zero IGC register spills, zero C compiler `-Werror` warnings).
- Added decode GEMV kernels (`gemv_f32`, `gemv_f16`, `gemv_bf16`, `cublasSgemv_v2`) and direct GGML `Q4_0` quantized GEMV (`gemv_q4_0_f32`), plus LLM attention/positional primitives (`rope_f32`, GQA `causal_sdpa_f32`, `fused_add_rmsnorm_f32`).
- Added `arc_cublaslt_v6.dll` (`cublaslt_v6.c`) implementing `cublasLtCreate/Destroy`, matmul/layout/preference descriptors, `cublasLtMatmulAlgoGetHeuristic`, and `cublasLtMatmul`.
- Added CUDA 12 stream-ordered async memory pool in `arc_cuda_v6.dll` & `arc_cudart_v6.dll` (`cuDeviceGetDefaultMemPool`, `cuMemPoolTrimTo`, `cuMemPoolSetAttribute`, `cuMemPoolGetAttribute`, `cuMemAllocAsync`, `cuMemFreeAsync` + `cuda*` runtime counterparts).
- Added `make_dropin_aliases.ps1` generating standard CUDA 12 drop-in aliases (`nvcuda.dll`, `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`).
- Verified on Intel Arc B580 (`ARC_CUDA_DISABLE_CACHE=1`, `verify-v0.6-bridge.json`): `result = "pass"`, `cuda12_mempool_ok = true` (`10.03 us -> 0.08 us`, `127.0x`), `fp16_4modes_max_abs_err = 2.44140625e-04`, `bf16_4modes_max_abs_err = 7.62939453e-06`, `cublaslt_fp32_max_abs_err = 5.36441803e-07`, `cublaslt_fp16_max_abs_err = 2.44140625e-04`, `gemv_f16_4096_gbps = 10.62`, `gemv_q4_0_4096_max_abs_err = 1.90734863e-06` (`18.08 GB/s`), `rope_f32 = 2.98e-08`, `causal_sdpa_f32_gqa = 2.98e-08`, `batched_3d_fp16 = 3.81e-06`, `cuda_graph_50_no_sync_ok = true`.
- Benchmarked GEMM (`bench-v0.6-bridge.json`): FP32 `1024^3` `0.37 ms` (`5,804.32 GFLOPS`), FP16 `2048^3` `28.255 ms` (`608.03 GFLOPS`), BF16 `2048^3` `9.875 ms` (`1,739.80 GFLOPS`), `batched_16x256x256x256_fp16` `4.696 ms` (`114.32 GFLOPS`).

### Modules 1 & 3: Python Full-Ecosystem CUDA->XPU Compat Layer & Doctor (`cuda-ai-compat-v0.6`)
- Added `arc_b580_compat/` zero-code-change Python compat layer extending `v0.5` training shims with `get_device_capability() -> (8, 6)`, device properties, `mem_get_info`, `ipc_collect`, `CUDAGraph`, `torch.load`/`safetensors` mapping, plus tail-inserted `sys.meta_path` shims for `flash_attn`, `xformers`, `pynvml`, `bitsandbytes` (`Linear4bit` NF4/FP4 QLoRA, `Linear8bitLt`, `PagedAdamW8bit`), and `onnxruntime`.
- Added `b580_cuda_doctor.ps1` (`doctor-v0.6.json`) and preset launcher `run_cuda_ai_on_b580.ps1` (`-Preset general | llm-train | image | video-h3`).
- Verified (`verify-v0.6-compat.json`): `result = "pass"`, `flash_attn` GQA causal FP32 `3.6e-07` / BF16 `0.012421`, `xformers` `3.6e-07`, `bitsandbytes` NF4 memory ratio `0.1328` vs FP32 (`qlora_loss_start = 0.41145 -> 0.0024`), `transformers_llama_bf16` (`2,229,504` params, 20 steps, `loss 7.6761 -> 1.0763`, steady `90.16 ms/step` = `5,679.0 tok/s`, peak VRAM `61.1 MiB`).

## v0.5 (2026-12-16)
- Added CUDA Graphs capture/replay backed by closed Level Zero Regular Command Lists (`cuStreamBeginCapture(_v2)`, `cuStreamEndCapture`, `cuStreamIsCapturing`, `cuGraphInstantiate(WithFlags)`, `cuGraphLaunch`, `cuGraphDestroy`, `cuGraphExecDestroy`), with `zeCommandListImmediateAppendCommandListsExp` fast path + async `IN_ORDER` `ze_command_queue_handle_t` fallback and refcounted in-flight protection.
- Added cross-stream `cuStreamWaitEvent` / `cudaStreamWaitEvent` (`zeCommandListAppendWaitOnEvents`).
- Added single-launch 3D batched SGEMM kernels (`sgemm_batched_{nn,nt,tn,tt}_f32` via `@workGroupId(2)`) in `kernels_v5.zig` / `cublas_v5.c` (with `stride = 0` broadcast support), plus `cublasGetStream_v2`, `cublasSgemmEx`, `cublasGemmEx`.
- Added fused `fused_add_rmsnorm_f32` kernel cleanly compiling with zero IGC register spills.
- Verified on Intel Arc B580: `result = "pass"`, 50-launch unsynced graph integrity (`back_to_back_50_no_sync_ok = true`), 50-node graph replay `0.898 us/node` (`2.17x` GPU speedup over eager), `16x256^3` 3D batched GEMM `5,317.77 GFLOPS` (`3.27x` faster than `torch.bmm`), `512^3` GEMM `2,908.29 GFLOPS` (`6.52x` faster than `torch_xpu`), Transformer layer max error `5.96e-08`.
- Bundled `cuda-train-shim` zero-code-change CUDA->XPU PyTorch local training shim (FP32 `88,728.7 tok/s`, BF16 AMP `90,519.2 tok/s` + `-12.3%` VRAM, FP16 `GradScaler` verified on 4-layer Causal Transformer + LoRA).

## v0.4 (2026-12-09 ~ 2026-12-16)
- Added standard CUDA Runtime C ABI (`arc_cudart_v4.dll`) and cuBLAS C ABI (`arc_cublas_v4.dll`) backed by Zig `0.14.1` SPIR-V compute kernels (`kernels_v4.zig`), plus standalone CUDA C Transformer layer verification (`test_v4_cuda_c.c`).
- Fixed interior device pointer offset tracking (`find_dev_range`), `cudaMemcpyDefault` auto-direction (`cuPointerIsDevice`), explicit `lda/ldb/ldc` strides, and `OpEntryPoint` matching.
- Eliminated IGC register-spill warnings completely (`0` spills) using 1-step 4x4 SSA FMA under default 128-GRF after A/B rejecting global 256-GRF (`-ze-opt-large-register-file`) and `64x64` SLM+barrier regression candidates.

## v0.3
- Added in-memory SPIR-V module loader `cuModuleLoadDataSized()` and FP32 compute kernels (`saxpy_f32`, `relu_f32`, `add/sub/mul_f32`), hitting `364.13 GB/s` effective memory bandwidth on `saxpy_f32`.

## v0.2
- Rewrote `cuInit` symbol loading, added `IN_ORDER` async immediate command lists, GPU hardware timestamp events, persistent pinned staging pool (`g_staging`), `.bmgbin` native binary cache, and SPIR-V kernel argument introspection (`14.50x` cold load speedup, `3.92x` DtoH bandwidth speedup).

## v0.1
- Initial synchronous CUDA Driver API -> Level Zero prototype.
