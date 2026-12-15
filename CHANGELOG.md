# Changelog (`v0.1 -> v0.5`)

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
