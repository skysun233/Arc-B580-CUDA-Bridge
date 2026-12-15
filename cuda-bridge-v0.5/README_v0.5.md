# Arc-B580-CUDA-Bridge v0.5（含本地 AI CUDA→XPU 训练垫片）

本压缩包专为 **Intel Arc B580 (Xe2 / Battlemage, Level Zero)** 打造，提供两大组件：
1. **`cuda-bridge-v0.5/`**：原生 C + Zig SPIR-V CUDA Driver / Runtime / cuBLAS 转译层（新增 **CUDA Graphs 闭环重放**、**单次 3D Batched SGEMM**、`fused_add_rmsnorm_f32`、`cudaStreamWaitEvent`、`cublasSgemmEx`）。
2. **`cuda-train-shim/`**：零改动 PyTorch CUDA 本地训练重定向垫片，让未修改的标准 CUDA 训练脚本（FP32 / BF16 AMP / FP16 GradScaler / LoRA / Fused AdamW）直接运行在 Intel Arc B580 上。

---

## 一、`v0.5` 核心升级特性

- **CUDA Graphs 闭环重放（借鉴 Level Zero Regular Command List 架构）**
  - 实现 `cudaStreamBeginCapture` / `cudaStreamEndCapture` / `cudaStreamIsCapturing` / `cudaGraphInstantiate(WithFlags)` / `cudaGraphLaunch` / `cudaGraphDestroy` / `cudaGraphExecDestroy` 与驱动层对应 `cu*` 接口。
  - 优先通过 `zeCommandListImmediateAppendCommandListsExp` 将闭合常规命令列表追加到流，不支持时自动降级到专用异步有序 `ze_command_queue_handle_t`（可用环境变量 `ARC_CUDA_GRAPH_MODE=queue` 强制切换）。
  - 使用引用计数与 `done_ev` 在途保护，支持 `cudaGraphDestroy()` 先于 `cudaGraphLaunch()` 调用以及连续 50 次无中间同步 `cudaGraphLaunch()` 零竞争执行。
- **单次 3D Batched SGEMM（`cublasSgemmStridedBatched`）**
  - 当 `batchCount > 1` 且步长非负时，在 SPIR-V 内核中通过 `@workGroupId(2)` 一次性 3D 发射全批次（支持 `stride = 0` 广播与任意非对齐矩阵尺寸），消除宿主端循环提交开销。
- **Transformer 算子融合与扩展 ABI**
  - 新增 `fused_add_rmsnorm_f32`（残差相加 + RMSNorm 合并单核）、`cudaStreamWaitEvent` / `cuStreamWaitEvent`（跨流事件同步）、`cublasGetStream_v2`、`cublasSgemmEx`、`cublasGemmEx`（FP32）。
  - 保持默认 128-GRF 零寄存器溢出配置（IGC 编译 **0 条 spill 警告**）。

---

## 二、真机实测结果（Intel Arc B580）

- **全功能 C 验证（`test_v5_cuda_c.exe` -> `verify-v0.5.json`）**：
  - `result = "pass"`，内部指针偏移、4 模式非对齐 Strided SGEMM（误差 `2.15e-06` + 哨兵完整）、3D Batched SGEMM（含广播误差 `7.15e-07`）、`fused_add_rmsnorm_f32`（误差 `4.77e-07`）、跨流 `cudaStreamWaitEvent`、50 次无同步连续 `cudaGraphLaunch` 全部通过；
  - 完整 Transformer 单层前向（`seq=64, d=512, ff=1024`）3 种模式最大绝对误差均为 **`5.96e-08`**；
  - **50 节点微内核链重放（`vec_add_f32 × 50`）**：Eager `1.814 μs/node`（GPU `0.0851 ms`）提升至 CUDA Graph **`0.898 μs/node`**（GPU **`0.0393 ms`**，GPU 执行提速 **`2.17×`** / 端到端提速 **`2.02×`**）。
- **FP32 GEMM 与 3D Batched 算力对照（`bench_v5_gemm.py` -> `bench-v0.5.json`）**：
  - `512 × 512 × 512`：**`0.092 ms`（`2,908.29 GFLOPS`）** vs `torch.xpu` oneDNN `0.602 ms`（`446.15 GFLOPS`），快 **`6.52×`**；
  - `1024 × 1024 × 1024`：**`0.375 ms`（`5,725.46 GFLOPS`）** vs `0.312 ms`（`6,888.02 GFLOPS`）；
  - `2048 × 2048 × 2048`：**`2.751 ms`（`6,244.7 GFLOPS`）** vs `1.453 ms`（`11,821.44 GFLOPS`）；
  - **`16 × 256 × 256 × 256` 3D Batched SGEMM**：**`0.101 ms`（`5,317.77 GFLOPS`）** vs `torch.bmm` (`0.33 ms` / `1,628.81 GFLOPS`)，快 **`3.27×`**。
- **CUDA 本地 AI 训练垫片（`cuda-train-shim\test_cuda_train_e2e.py` -> `bench-cuda-train.json`）**：
  - 4 层 Transformer + LoRA（零 `"xpu"` 字样 CUDA 训练脚本）：`FP32` `23.08 ms/step`（`88,728.7 tok/s`，loss `8.5448 -> 0.0002`）、`BF16 AMP` `22.63 ms/step`（`90,519.2 tok/s`，峰值显存降 `12.3%` 至 `442.1 MiB`）、`FP16 GradScaler` 通过。

---

## 三、快速自测命令

1. **运行独立 C/CUDA 验证套件（无需 Python / PyTorch）**：
   ```powershell
   cd .\cuda-bridge-v0.5
   .\test_v5_cuda_c.exe
   ```
   （首次编译/验证可选 `$env:ARC_CUDA_DISABLE_CACHE="1"; .\test_v5_cuda_c.exe` 检查 IGC 编译零警告）

2. **运行算力基准对照（需已安装 `torch` XPU 环境）**：
   ```powershell
   python .\cuda-bridge-v0.5\bench_v5_gemm.py
   ```

3. **用 B580 直接运行标准 PyTorch CUDA 本地训练脚本**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File ".\cuda-train-shim\run_cuda_train_on_b580.ps1" "你的CUDA训练脚本.py"
   ```
   （若你的 `torch` XPU 虚拟环境不在默认路径，可用 `-PythonExe "你的python.exe路径"` 指定）
