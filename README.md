# Arc-B580-CUDA-Bridge

## v0.7.0-rc.1 · Strata Q4-lite on B580

[源码与复现步骤](cuda-bridge-v0.7/README.md) · [预编译包](https://github.com/skysun233/Arc-B580-CUDA-Bridge/releases/tag/v0.7.0-rc.1)

原版 CUDA Strata 0.1.77 在 Arc B580 上完成 Qwen4-35B-A3B IQ4_XS 文本推理。新增 MMVQ、GR、GDN、MoE、QSA 等内核和 CPU 专家同步。当前仅验证单设备串行请求。128K 是配置上限，批量 MMQ 尚未完成。v0.6 仍为稳定版。

面向 **Intel Arc B580 (Xe2 / Battlemage, 11.60 GiB VRAM, Level Zero)** 的双轨 CUDA 转译与全生态兼容项目（`v0.1 -> v0.6`）：同时覆盖 **原生 CUDA 12 / cuBLAS / cuBLASLt C/C++ 转译桥** 与 **PyTorch / HF / QLoRA / ComfyUI 零改动 Python AI 兼容层**。

---

## 一、核心架构（`v0.6` 三模块完整版）

1. **`cuda-bridge-v0.6/` — 原生 C + Zig SPIR-V CUDA 12 转译桥（模块二）**
   - **`arc_cuda_v6.dll` (`bridge_v6.c`)**：CUDA Driver API → Level Zero（全异步有序命令列表、`cuStreamBeginCapture` / `cuGraphInstantiate` / `cuGraphLaunch` 闭环重放、`cuStreamWaitEvent`，新增 CUDA 12 流有序异步内存池 `cuDeviceGetDefaultMemPool` / `cuMemPoolTrimTo` / `cuMemAllocAsync` / `cuMemFreeAsync`）。
   - **`arc_cudart_v6.dll` (`cudart_v6.c`)**：CUDA Runtime 12 ABI（含 `cudaMallocAsync`、`cudaFreeAsync`、`cudaDeviceGetDefaultMemPool`、`cudaMemPoolTrimTo`、CUDA Graphs 与 `cudaMemcpyDefault`）。
   - **`arc_cublas_v6.dll` (`cublas_v6.c`)** & **`arc_cublaslt_v6.dll` (`cublaslt_v6.c`)**：表驱动 `cublasHgemm`、`cublasSgemmEx`、`cublasGemmEx`、`cublasGemmStridedBatchedEx`、`cublasSgemv_v2`，以及 `cublasLtMatmulAlgoGetHeuristic` / `cublasLtMatmul`。
   - **`kernels_v6.zig` -> `kernels_v6.spv`**：Zig `0.14.1`（`-target spirv64-opencl -mcpu=generic+v1_2+int64+int16+int8 -O ReleaseFast`）零寄存器溢出核库，支持 FP32/FP16/BF16 GEMM（4 种转置）与 3D Batched GEMM、`gemv_{f32,f16,bf16}`、GGML `gemv_q4_0_f32`、NeoX `rope_f32`、GQA 因果 `causal_sdpa_f32` 与 `fused_add_rmsnorm_f32`。
   - **`make_dropin_aliases.ps1` (`dropin_cuda12/`)**：生成标准 CUDA 12 零改动替换 DLL（`nvcuda.dll`、`cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`）。

2. **`cuda-ai-compat-v0.6/` — Python 全生态零改动兼容层 & 环境体检器（模块一 + 模块三）**
   - **`arc_b580_compat/`**：完整保留 `v0.5` `cuda-train-shim` 训练重定向能力，补全 `get_device_capability() -> (8, 6)`、属性代理、`mem_get_info`、`CUDAGraph` 兼容、`torch.load` / `safetensors` 设备映射，以及尾插式 `sys.meta_path` 兼容垫片（`flash_attn`、`xformers`、`pynvml`、`bitsandbytes` NF4/FP4/INT8/`PagedAdamW8bit`、`onnxruntime`）。
   - **`b580_cuda_doctor.ps1` & `run_cuda_ai_on_b580.ps1`**：硬件/驱动/Torch-XPU 一键体检与预设启动器（`-Preset general | llm-train | image | video-h3`）。

3. **历史保留基线（原样冻结）**
   - **`cuda-bridge-v0.5/`** & **`cuda-train-shim/`**：`v0.5` 发布基线完整保留，未做改动。

---

## 二、版本演进与真机实测亮点（Intel Arc B580）

| 版本 | 里程碑能力 | 关键真机实测结果 |
|---|---|---|
| `v0.1` | 基础同步 CUDA Driver 原型 | 冷加载 `13.387 ms`，32 MiB HtoD `3.530 GB/s` |
| `v0.2` | 异步有序列表 + 持久 Pinned Staging + `.bmgbin` 缓存 | 冷加载 `0.923 ms`（**14.5×**），32 MiB DtoH `13.154 GB/s`（**3.92×**） |
| `v0.3` | 内存 SPIR-V (`cuModuleLoadDataSized`) + FP32 算子 | 4M 元素 `saxpy_f32` 等效显存带宽 `364.13 GB/s` |
| `v0.4` | `cudart` + `cublas` + Zig 4×4 GEMM + 独立 CUDA C Transformer 层 + 零溢出优化 | 0 IGC spill，`512³` `2,837.94 GFLOPS`（`4.27×` vs `torch_xpu`），Transformer 单层误差 `5.96e-08` |
| `v0.5` | CUDA Graphs 闭环重放 + 单次 3D Batched SGEMM + `fused_add_rmsnorm_f32` + 本地训练垫片 | 50 节点重放提速 `2.17×` (`0.898 μs/node`)；`16×256³` Batched `5,317.77 GFLOPS`；LoRA 训练 `90,519.2 tok/s` |
| **`v0.6`** | **FP16/BF16 GEMM + GGML `Q4_0` GEMV + RoPE/SDPA + `cuBLASLt` + CUDA 12 内存池 + Python 全生态兼容** | **`cudaMallocAsync` 池化 `10.03 -> 0.08 μs`（`127.0×`）；`Q4_0` Decode `1.91e-06`（`18.08 GB/s`）；RoPE/SDPA `2.98e-08`；FP32 `1024³` `5,804.32 GFLOPS` / BF16 `2048³` `1,739.80 GFLOPS`；QLoRA NF4 显存占比 `13.28%`，HF Llama `5,679.0 tok/s`** |

---

## 三、本地构建与复现验证

```powershell
# 1. 构建 v0.6 原生 CUDA 12 转译桥（模块二）并生成 CUDA 12 drop-in DLL
powershell -ExecutionPolicy Bypass -File .\cuda-bridge-v0.6\build_v6.ps1
powershell -ExecutionPolicy Bypass -File .\cuda-bridge-v0.6\make_dropin_aliases.ps1

# 2. 运行 v0.6 CUDA C 全套真机验证（零 PyTorch 依赖，零 IGC 寄存器溢出）
cd .\cuda-bridge-v0.6
$env:ARC_CUDA_DISABLE_CACHE = "1"
.\test_v6_cuda_c.exe

# 3. 运行 FP32 / FP16 / BF16 / Batched GEMM 基准（需 PyTorch XPU 环境）
python .\cuda-bridge-v0.6\bench_v6_gemm.py

# 4. 运行 Python 全生态体检与端到端验证（模块一 + 模块三）
powershell -ExecutionPolicy Bypass -File .\cuda-ai-compat-v0.6\b580_cuda_doctor.ps1
powershell -ExecutionPolicy Bypass -File .\cuda-ai-compat-v0.6\run_cuda_ai_on_b580.ps1 -Preset llm-train .\cuda-ai-compat-v0.6\test_cuda_ai_compat_e2e.py
```

详细测试数据见 [CHANGELOG.md](./CHANGELOG.md)、[OPTIMIZATION_REPORT.md](./OPTIMIZATION_REPORT.md)、[cuda-bridge-v0.6/README_v0.6_bridge.md](./cuda-bridge-v0.6/README_v0.6_bridge.md) 与 [cuda-ai-compat-v0.6/README_v0.6.md](./cuda-ai-compat-v0.6/README_v0.6.md)。
