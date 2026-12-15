# Arc-B580-CUDA-Bridge (`v0.5`)

面向 **Intel Arc B580 (Xe2 / Battlemage, 11.60 GiB VRAM, Level Zero)** 的轻量级 CUDA 转译层与本地 PyTorch CUDA→XPU 零改动训练垫片项目记录仓（`v0.1 → v0.5`）。

---

## 一、核心架构（双轨演进）

1. **`cuda-bridge-v0.5/` — 原生 C + Zig SPIR-V CUDA 转译层**
   - **`arc_cuda_v5.dll` (`bridge_v5.c`)**：CUDA Driver API → Level Zero（全异步有序命令列表 + GPU 硬件时间戳 + `.bmgbin` 原生缓存 + 内部指针偏移 + **`cuStreamBeginCapture` / `cuGraphInstantiate` / `cuGraphLaunch` 闭环常规命令列表重放** + `cuStreamWaitEvent`）。
   - **`arc_cudart_v5.dll` (`cudart_v5.c`)**：标准 CUDA Runtime C ABI 转发层（含 CUDA Graphs 与 `cudaMemcpyDefault`）。
   - **`arc_cublas_v5.dll` (`cublas_v5.c`)**：列主序 `cublasSgemm_v2` 全 4 种转置组合、`cublasSgemmEx`、`@workGroupId(2)` **单次 3D 发射 `cublasSgemmStridedBatched`**（支持广播 `stride = 0`）与 `cublasSaxpy_v2`。
   - **`kernels_v5.zig` (`kernels_v5.spv`)**：Zig `0.14.1`（`-target spirv64-opencl -O ReleaseFast`）零寄存器溢出核库（1-step 4×4 SSA FMA SGEMM、3D Batched SGEMM、`fused_add_rmsnorm_f32`、`rmsnorm_f32`、`softmax_f32`、`silu_mul_f32`、`vec_add_f32`、`saxpy_f32`、`relu_f32`）。

2. **`cuda-train-shim/` — 零改动 PyTorch CUDA 本地训练垫片**
   - **`train_cuda_xpu_shim.py` + `sitecustomize.py` + `run_cuda_train_on_b580.ps1`**：无需修改训练脚本源码，透明将 `torch.cuda.*`、`torch.amp` / `torch.cuda.amp`、`GradScaler`、`AdamW(fused=True)`、`DataLoader(pin_memory=True)` 等重定向至 Intel XPU（默认优先 BF16 AMP）。

---

## 二、版本演进与真机实测亮点（Intel Arc B580）

| 版本 | 里程碑能力 | 关键真机实测结果 |
|---|---|---|
| `v0.1` | 基础同步 CUDA Driver 原型 | 冷加载 `13.387 ms`，32 MiB HtoD `3.530 GB/s` |
| `v0.2` | 异步有序列表 + 持久 Pinned Staging + `.bmgbin` 缓存 | 冷加载 `0.923 ms`（**14.5×**），32 MiB DtoH `13.154 GB/s`（**3.92×**） |
| `v0.3` | 内存 SPIR-V (`cuModuleLoadDataSized`) + FP32 算子 | 4M 元素 `saxpy_f32` 等效显存带宽 `364.13 GB/s` |
| `v0.4` | `cudart` + `cublas` + Zig 4×4 GEMM + 独立 CUDA C Transformer 层 + 零溢出优化 | 0 IGC spill，`512³` `2,837.94 GFLOPS`（`4.27×` vs `torch_xpu`），Transformer 单层误差 `5.96e-08` |
| **`v0.5`** | **CUDA Graphs 闭环重放 + 单次 3D Batched SGEMM + `fused_add_rmsnorm_f32` + 本地训练垫片** | **50 节点微核重放 GPU 提速 `2.17×` (`0.898 μs/node`)；`16×256³` Batched GEMM `5,317.77 GFLOPS`（`3.27×` vs `torch.bmm`）；`512³` `2,908.29 GFLOPS`（`6.52×` vs `torch_xpu`）；LoRA 训练 `90,519.2 tok/s`（BF16 AMP）** |

---

## 三、本地构建与复现验证

```powershell
# 1. 构建 v0.5（需要本地 toolchains\zig-0.14.1 与 level-zero headers，可按 build_v5.ps1 内路径调整）
powershell -ExecutionPolicy Bypass -File .\cuda-bridge-v0.5\build_v5.ps1

# 2. 运行独立 CUDA C 验证套件（零 PyTorch 依赖）
cd .\cuda-bridge-v0.5
.\test_v5_cuda_c.exe

# 3. 运行 GEMM / Batched GEMM 对照基准（需 PyTorch XPU 环境）
python .\cuda-bridge-v0.5\bench_v5_gemm.py

# 4. 使用 B580 直接运行标准 CUDA PyTorch 训练脚本
powershell -ExecutionPolicy Bypass -File .\cuda-train-shim\run_cuda_train_on_b580.ps1 .\cuda-train-shim\test_cuda_train_e2e.py
```

详细测试报告见 [CHANGELOG.md](./CHANGELOG.md) 与 [OPTIMIZATION_REPORT.md](./OPTIMIZATION_REPORT.md)。
