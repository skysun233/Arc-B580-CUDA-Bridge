# Intel Arc B580 CUDA 转译层性能优化报告

## 1. 优化总览与双线架构

本轮围绕两条核心链路完成实质性性能优化并做真机前后对照基准测试（目标 GPU：`Intel(R) Arc(TM) B580 Graphics`，PCI ID `8086:e20b`，显存 `11.60 GiB`，Level Zero Loader `1.32.0`）：

1. **Track 1（底层二进制 CUDA Driver API 转译库）：`Arc-B580-CUDA-Bridge v0.1 -> v0.2`**
   - 源码与编译产物：`cuda-bridge-v0.2\bridge_v2.c` -> `cuda-bridge-v0.2\arc_cuda_v2.dll`（Zig `0.14.1` `-O3 -Wall -Wextra -Werror` 零警告构建，`192,000` 字节，SHA-256 `6077F0B898E88C4D27FEAAA9C67DE73204C9C766DF2268AE7A974D5CA04ADA46`）。
   - 核心优化项：
     1. `cuInit` 一次性全量解析 Level Zero 函数指针表（`ZeTable`），热路径零 `GetProcAddress`；
     2. 使用 `ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS` + `ZE_COMMAND_QUEUE_FLAG_IN_ORDER` 异步有序即时命令列表，消除每次 Kernel 发射隐式阻塞，并实现 `cuStream*`、`cuEvent*`（基于 `zeCommandListAppendWriteGlobalTimestamp` GPU 硬件时间戳）、`cuMemcpyHtoDAsync_v2` / `cuMemcpyDtoHAsync_v2` / `cuMemcpyDtoDAsync_v2`；
     3. 持久化固定主机中转池（`g_staging` 按需幂次扩容至Context销毁）+ `cuMemHostAlloc` 零拷贝直通（消除 `v0.1` 每次拷贝 `zeMemAllocHost/zeMemFree` 分配释放）；
     4. 原生机器码磁盘缓存（`zeModuleGetNativeBinary` + `ZE_MODULE_FORMAT_NATIVE`，按 SPIR-V FNV-1a 哈希与设备/驱动版本落盘 `.bmgbin`）；
     5. SPIR-V 参数布局通用解析（`infer_spirv_kernel_args`）及容量扩展（`1024` 设备分配、`64` 模块、`256` 核函数、`64` 流/事件）。

2. **Track 2（PyTorch / ComfyUI CUDA 垫片与 XPU 运行时）：`comfyui-cuda-compat`**
   - `xpu_cuda_shim.py`：安装期缓存 `torch` / `_XPU_DEV_0` / `_BF16_SUPPORTED`（消除热路径重复 `import torch`）、调用栈文件名分类 O(1) 缓存（`_FILE_DECISION_CACHE`）、非 CUDA 参数零拷贝快路径返回、`COMFY_XPU_CUDA_SHIM_QUIET=1` 静默跳过日志锁、B580 AMP 默认优先 `bfloat16`。
   - `start-comfyui-b580.ps1`：新增并默认启用 `SYCL_CACHE_PERSISTENT=1`（持久化至 `sycl_cache\`）、`UR_LOADER_USE_LEVEL_ZERO_V2=1`、静默高速垫片模式，以及 `-AttnBackend`（`cute` / `torch`）。

---

## 2. Track 1 真机压测对照（`Arc-B580-CUDA-Bridge v0.1` vs `v0.2`）

> 注：同机 `NVIDIA Tesla P4`（`nvcuda.dll`）因当前非管理员沙箱权限限制，运行 `nvidia-smi` 与 `cuInit(0)` 均返回权限不足/错误 `100`，故外部 NVIDIA 实测基线未纳入本次非管理员沙箱采集。

| 基准项 | `v0.1` 基线 | `v0.2` 默认模式<br>（普通内存+单次同步） | `v0.2` 全异步模式<br>（Stream 批发射+Pinned+缓存命中） | `v0.2` 极限提升倍数 |
|---|---|---|---|---|
| 冷加载 `vector.spv` (`module_load_cold_ms`) | `13.387 ms` | `1.705 ms` | **`0.923 ms`**（`.bmgbin` 命中） | **14.50×** |
| 热重加载 (`module_load_warm_ms`) | `2.763 ms` | `2.438 ms` | **`2.096 ms`** | **1.32×** |
| 小核发射延迟 (`small_launch`, 1024 elem) | `6.25 μs`（同步） | `6.46 μs`（同步） | **`2.80 μs`**（Stream 批发射） | **2.23×** |
| `4 MiB` HtoD 拷贝带宽 | `6.215 GB/s` (`0.629 ms`) | `6.402 GB/s` (`0.610 ms`) | **`12.538 GB/s`** (`0.312 ms`) | **2.02×** |
| `4 MiB` DtoH 拷贝带宽 | `7.609 GB/s` (`0.513 ms`) | `7.570 GB/s` (`0.516 ms`) | **`12.759 GB/s`** (`0.306 ms`) | **1.68×** |
| `32 MiB` HtoD 拷贝带宽 | `3.530 GB/s` (`8.853 ms`) | `4.930 GB/s` (`6.339 ms`) | **`12.903 GB/s`** (`2.422 ms`) | **3.66×** |
| `32 MiB` DtoH 拷贝带宽 | `3.352 GB/s` (`9.324 ms`) | `4.844 GB/s` (`6.451 ms`) | **`13.154 GB/s`** (`2.376 ms`) | **3.92×** |
| `1,000,003` 元素端到端 (`HtoD+Compute+DtoH`) | `2.328 ms` | `1.715 ms` | **`0.894 ms`**（最小 `0.891 ms`） | **2.60×** |

### 正确性与新特性验证（`test_v2_features.py`）
- **`18/18` 回归全通过**：`1 / 63 / 64 / 65 / 1,025 / 1,000,003` × 3 次与尾部哨兵 `0xDEADBEEF` 全检零误差；
- **异步批处理 + GPU 事件计时**：`50` 次连续 `262,144` 元素核函数发射由 `cuEventElapsedTime` 测得总耗时 **`0.2151 ms`**；
- **原生缓存产物**：首轮加载自动生成 `4,768` 字节 `.bmgbin` 缓存文件。

---

## 2.5 Track 1 进阶：`Arc-B580-CUDA-Bridge v0.3`（FP32 内核转译与 WDDM 传输排查）

- **源码与构建产物**：[bridge_v3.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/bridge_v3.c) -> [arc_cuda_v3.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/arc_cuda_v3.dll)（Zig `0.14.1` `-O3 -Wall -Wextra -Werror` 零警告构建，`191,488` 字节，SHA-256 `6100594BC86F18C0FD13E6A485B279EAFD561A99A841263BA8CC46EBC559AFF1`）。
- **核心能力升级（[translate_v3.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/translate_v3.py) & `bridge_v3.c`）**：
  1. 新增 **`cuModuleLoadDataSized()`** 与 SPIR-V 魔数 (`0x07230203`) 检测，支持从内存字节流直接加载由 `translate_v3.py` 实时翻译的 SPIR-V 内核；
  2. 新增 **FP32 计算内建算子**（`saxpy_f32`、`relu_f32`、`add/sub/mul_f32`），并修复 Intel IGC 编译要求：严格锁定 `GlobalInvocationId` / `%11`、函数 ID `%12`、`f32` 类型 `%30` 布局消除 `undefined reference to 'gVar'`，并修正 `OpFOrdGreaterThan` 操作码为 `186`（原 `182` 为 `OpFOrdNotEqual`）；
  3. **WDDM Ring-Staging 负优化排查与回退**：在 Windows WDDM + Level Zero `1.32.0` 上对比了 `2 MiB` 与 `8 MiB` 双缓冲事件轮询 Ring Staging 方案，实测均因频繁 `zeEventHostReset`/`zeEventHostSynchronize` 显著慢于 `v0.2` 的单块持久 `g_staging`（`8 MiB` ring 32 MiB 带宽跌至 `1.62 / 2.30 GB/s`，`e2e_1m 10.71 ms`；`2 MiB` ring 为 `4.56 / 4.48 GB/s`，`e2e_1m 3.68 ms`），因此 `v0.3` 已回退并保留单块持久 `g_staging` + `cuMemHostAlloc` 零拷贝直通路径。
- **FP32 真机正确性与显存带宽实测（[test_v3_fp32.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/test_v3_fp32.py) / [fp32-verify.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/fp32-verify.json)）**：
  - `u32` 历史回归：**`18/18` 全通过**；
  - `4,194,304` 元素 **`saxpy_f32`**：最大绝对误差 **`1.91e-06`**，GPU 实测耗时 **`0.1287 ms`**，等效显存带宽达 **`364.13 GB/s`**；
  - `4,194,304` 元素 **`relu_f32`**：最大绝对误差 **`0.0`**。
- **`bench_bridge.py` (`v0.3`) 复测结果（[bench-v0.3-default.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/bench-v0.3-default.json) / [bench-v0.3.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/bench-v0.3.json)）**：

| 模式 | 冷加载 `vector.spv` | 小核发射 | `4 MiB` HtoD / DtoH | `32 MiB` HtoD / DtoH | `1M` 端到端中位（最小） |
|---|---|---|---|---|---|
| `v0.3` 默认（普通内存+单次同步） | `1.900 ms` | `6.90 μs`（同步） | `3.585 / 4.438 GB/s` | `2.887 / 2.447 GB/s` | `3.634 ms`（`3.169 ms`） |
| `v0.3` `--async-batch --pinned-host` | **`1.180 ms`** | **`5.22 μs`**（批发射） | **`11.808 / 9.160 GB/s`** | **`8.958 / 7.589 GB/s`** | **`2.256 ms`**（`1.275 ms`） |

---

## 2.6 Track 1 进阶：`Arc-B580-CUDA-Bridge v0.4`（`cudart` + `cublas` + Zig SPIR-V 独立 CUDA C Transformer 层）

- **构建产物（Zig `0.14.1` 零警告构建，[build_v4.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/build_v4.ps1)）**：
  - [kernels_v4.zig](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/kernels_v4.zig) -> [kernels_v4.spv](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/kernels_v4.spv)（`-target spirv64-opencl -mcpu=generic+v1_2+int64 -O ReleaseFast`，`41,728` 字节，SHA-256 `D3B6583EC08FEE86B31B77C617906C3F6DF4D53B20F07542DFFB32409A71A272`）：导出 4×4 寄存器分块 `sgemm_nn_f32` / `sgemm_nt_f32` / `sgemm_tn_f32` / `sgemm_tt_f32`、`rmsnorm_f32`、`softmax_f32`、`silu_mul_f32`、`vec_add_f32`、`saxpy_f32`、`relu_f32`；
  - [bridge_v4.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/bridge_v4.c) -> [arc_cuda_v4.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/arc_cuda_v4.dll)（`193,024` 字节，新增 `cuMemsetD8Async`/`cuMemsetD8_v2`/`cuMemsetD32_v2`/`cuCtxGetCurrent`）；
  - [cudart_v4.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/cudart_v4.c) -> [arc_cudart_v4.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/arc_cudart_v4.dll)（`180,224` 字节，标准 CUDA Runtime C ABI）；
  - [cublas_v4.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/cublas_v4.c) -> [arc_cublas_v4.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/arc_cublas_v4.dll)（`174,592` 字节，列主序 `cublasSgemm_v2` 全 4 种转置映射 + `cublasSaxpy_v2`）。
- **无 PyTorch / 无 NVIDIA 依赖的独立 CUDA C 验证（[test_v4_cuda_c.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/test_v4_cuda_c.c) -> [verify-v0.4.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/verify-v0.4.json)）**：
  - `cublasSgemm_v2` 全 4 种转置组合（`NN / TN / NT / TT`，`256×256`）最大绝对误差 **`5.72e-06`**；
  - 完整 **Transformer 层前向**（`seq=64, d=512, ff=1024`，`RMSNorm → QKV → Softmax Attention → Residual → RMSNorm → SwiGLU → Residual`）对比双精度 CPU 参考实现最大绝对误差 **`5.96e-08`**，GPU 实测仅耗时 **`0.8636 ms`**。
- **FP32 GEMM 实测算力对照（[bench_v4_gemm.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/bench_v4_gemm.py) -> [bench-v0.4.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/bench-v0.4.json)）**：

| 矩阵规模 | `arc_cublas_v4` (Zig SPIR-V) 耗时 | `arc_cublas_v4` 实测算力 | `torch.matmul` XPU (oneDNN) 耗时 | `torch.matmul` XPU 算力 |
|---|---|---|---|---|
| `512 × 512 × 512` | **`0.088 ms`** | **`3,040.18 GFLOPS`**（**2.41×**） | `0.213 ms` | `1,261.37 GFLOPS` |
| `1024 × 1024 × 1024` | `0.387 ms` | **`5,549.28 GFLOPS`** | **`0.219 ms`** | `9,798.39 GFLOPS` |
| `2048 × 2048 × 2048` | `2.502 ms` | **`6,866.08 GFLOPS`** | **`1.318 ms`** | `13,034.09 GFLOPS` |

### 2.6.1 v0.4 审计修复、零溢出优化与真机 A/B 复测（2026-12-16）

- **稳定性与 ABI 审计修复**：
  - [bridge_v4.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/bridge_v4.c)：新增设备内部指针偏移解析（`find_dev_range`，`memcpy`/`memset`/`DtoD` 支持 `ptr + offset`）、`cuPointerIsDevice` 自动判向支持 `cudaMemcpyDefault`、`OpEntryPoint` 名称严格匹配、日志前缀统一，以及将 `build_flags` 纳入 `.bmgbin` FNV-1a 缓存哈希并提供可选 `ARC_CUDA_BUILD_FLAGS` 环境变量开关（异常时回退 `NULL`）。
  - [cublas_v4.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/cublas_v4.c)：补齐显式 `lda / ldb / ldc` 跨步传递与 `cublasSgemmStridedBatched`。
- **零寄存器溢出优化与 A/B 淘汰对照（[kernels_v4.zig](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/kernels_v4.zig)）**：
  - 最终采用 **1-step 4×4 寄存器分块 FMA（移除 `sgemm_nn_f32` / `sgemm_nt_f32` 的 `k += 2` 手动展开）+ 默认 128-GRF**：彻底消除原本约 8 个寄存器的 IGC spill 警告，实现 **0 条 IGC 寄存器溢出警告**；
  - **淘汰方案 A（全局 256-GRF `-ze-opt-large-register-file`）**：虽然同样零溢出，但并发线程占满度减半，算力跌至 `2,607.18 / 3,207.59 / 4,128.54 GFLOPS`，Transformer 单层退化至 `0.8907 ms`；
  - **淘汰方案 B（`64×64` SLM 分块 + `wgBarrier` + 256-GRF）**：受限于 Zig SPIR-V 下屏障/SLM 串行化，实测暴跌至 `9.48 / 9.36 / 9.34 GFLOPS`，Transformer 单层耗时恶化到 `37.7814 ms`。
- **最终产物与回归验证（[verify-v0.4.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/verify-v0.4.json) / [bench-v0.4.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/bench-v0.4.json)）**：
  - `kernels_v4.spv`：`56,948` 字节（SHA-256 `3941A96F4E3CB8A290F8D04EBA849A0DF376A7A1BEF7528C356E8C5F0EB13C6F`）；`arc_cuda_v4.dll`：`194,048` 字节（SHA-256 `DD6C0F5867EE43B2E485C1D0594A5314E4DF30DCD38100EA9A86A4BB6403ED72`）；`arc_cudart_v4.dll`：`180,736` 字节；`arc_cublas_v4.dll`：`175,104` 字节。
  - `test_v4_cuda_c.exe`：`result = "pass"`，`interior_ptr_ok = true`、`strided_sentinel_ok = true`、`strided_sgemm_4modes_max_abs_err = 2.14576721e-06`、`batched_sgemm_max_abs_err = 7.15255737e-07`、`transformer_block_max_abs_err = 5.96046448e-08`、`transformer_block_gpu_ms = 0.8776 ms`。
  - `bench_v4_gemm.py` 终版实测：`arc_cublas_v4` 达到 **`512³` `0.095 ms`（`2,837.94 GFLOPS`，对比同批 `torch_xpu_onednn_fp32` `0.404 ms` / `664.34 GFLOPS` 快 `4.27×`）**、**`1024³` `0.379 ms`（`5,663.43 GFLOPS` vs `9,394.35 GFLOPS`）**、**`2048³` `2.64 ms`（`6,507.56 GFLOPS` vs `12,172.17 GFLOPS`）**。

---

## 2.7 Track 1 进阶：`Arc-B580-CUDA-Bridge v0.5`（CUDA Graphs 闭环重放 + 3D Batched GEMM + Fused RMSNorm）

- **构建产物（Zig `0.14.1` 零警告构建，[build_v5.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/build_v5.ps1)）**：
  - [kernels_v5.zig](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/kernels_v5.zig) -> [kernels_v5.spv](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/kernels_v5.spv)（`109,496` 字节，SHA-256 `B47C2F27EE6B6FDEE2DE5E4B2F045A6490AB490BD7299216E7A144BEEF010F70`）：新增 `@workGroupId(2)` 单次 3D 发射 `sgemm_batched_{nn,nt,tn,tt}_f32` 与残差融合核 `fused_add_rmsnorm_f32`，IGC 编译 **0 条寄存器溢出警告**；
  - [bridge_v5.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/bridge_v5.c) -> [arc_cuda_v5.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/arc_cuda_v5.dll)（`203,264` 字节，SHA-256 `2C5EDD6E86052954AF6FD7D9C4862DDE2111397A8873F17F63C300F9A49EB4DF`）：实现基于 Level Zero 闭合常规命令列表的 CUDA Graphs（`cuStreamBeginCapture_v2` / `cuStreamEndCapture` / `cuStreamIsCapturing` / `cuGraphInstantiate(WithFlags)` / `cuGraphLaunch` / `cuGraphDestroy` / `cuGraphExecDestroy`），支持 `zeCommandListImmediateAppendCommandListsExp` 与 `zeCommandQueueExecuteCommandLists` 双路径，内置引用计数与 `done_ev` 在途保护防止同图连发竞争，并补齐跨流 `cuStreamWaitEvent`；
  - [cudart_v5.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/cudart_v5.c) -> [arc_cudart_v5.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/arc_cudart_v5.dll)（`183,296` 字节，SHA-256 `44D284E0E8EB582C8BD560BE9BD1ACB9BC92A56C9CF3D789553F087D676692F3`）；
  - [cublas_v5.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/cublas_v5.c) -> [arc_cublas_v5.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/arc_cublas_v5.dll)（`177,152` 字节，SHA-256 `99FC09A31E052490E68CFE061193A2B4EEE05922B25AA8F6C9491B9CC978E6DA`）：升级 `cublasSgemmStridedBatched` 为单次 3D 发射，新增 `cublasGetStream_v2`、`cublasSgemmEx`、`cublasGemmEx`。
- **真机功能与微调度验证（[test_v5_cuda_c.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/test_v5_cuda_c.c) -> [verify-v0.5.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/verify-v0.5.json)）**：
  - 内部指针偏移、4 模式 Strided SGEMM（最大误差 `2.15e-06` + 哨兵完整）、3D Batched SGEMM + `strideB=0` 广播（最大误差 `7.15e-07`）、`fused_add_rmsnorm_f32`（误差 `4.77e-07`）、跨流 `cudaStreamWaitEvent`、`cudaGraphDestroy` 后重放及连续 50 次无同步 `cudaGraphLaunch` 全部通过（`result = "pass"`）；
  - 完整 Transformer 单层前向（`seq=64, d=512, ff=1024`）Eager Unfused / Eager Fused / CUDA Graph 最大误差均为 **`5.96e-08`**（GPU 耗时 `0.8674 / 0.9107 / 0.8815 ms`）；
  - **50 节点微核链重放（`vec_add_f32 × 50`）**：Eager `1.814 μs/node`（GPU `0.0851 ms`）优化至 CUDA Graph **`0.898 μs/node`**（GPU **`0.0393 ms`**，GPU 执行提速 **`2.17×`** / 端到端提速 **`2.02×`**）。
- **FP32 GEMM 与 3D Batched 实测算力对照（[bench_v5_gemm.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/bench_v5_gemm.py) -> [bench-v0.5.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/bench-v0.5.json)）**：

| 计算场景 | `arc_cublas_v5` 耗时 | `arc_cublas_v5` 算力 | `torch.xpu` (oneDNN) 耗时 | `torch.xpu` 算力 | 倍数对比 |
|---|---|---|---|---|---|
| `512 × 512 × 512` | **`0.092 ms`** | **`2,908.29 GFLOPS`** | `0.602 ms` | `446.15 GFLOPS` | **6.52×** |
| `1024 × 1024 × 1024` | `0.375 ms` | **`5,725.46 GFLOPS`** | **`0.312 ms`** | `6,888.02 GFLOPS` | `0.83×` |
| `2048 × 2048 × 2048` | `2.751 ms` | **`6,244.70 GFLOPS`** | **`1.453 ms`** | `11,821.44 GFLOPS` | `0.53×` |
| **`16 × 256 × 256 × 256` (3D Batched)** | **`0.101 ms`** | **`5,317.77 GFLOPS`** | `0.330 ms` (`bmm`) | `1,628.81 GFLOPS` | **3.27×** |

---

## 2.8 Track 1 进阶：`Arc-B580-CUDA-Bridge v0.6`（模块二：FP16/BF16 GEMM + `Q4_0` Decode GEMV + RoPE/SDPA + `cuBLASLt` + CUDA 12 内存池）

在保留 `v0.5` 完全不变的基础上，针对 `llama.cpp`、GGML 及通用 CUDA 12 C/C++ AI 推理引擎补全原生转译模块二（[cuda-bridge-v0.6](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/README_v0.6_bridge.md)）：

- **构建产物（Zig `0.14.1` `-O3 -Wall -Wextra -Werror` 零警告构建，[build_v6.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/build_v6.ps1)）**：
  - [kernels_v6.zig](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/kernels_v6.zig) -> [kernels_v6.spv](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/kernels_v6.spv)（`1,201,880` 字节，SHA-256 `F4C7604CFC3E725A1D458859702FEDB754CD194BDBD7462FF9B92B10902CF764`）：使用 `-target spirv64-opencl -mcpu=generic+v1_2+int64+int16+int8 -O ReleaseFast` 编译修复奇数下标 16-bit SPIR-V 存储问题，支持 FP32/FP16/BF16 全 4 模式 GEMM 与 3D Batched GEMM、`gemv_{f32,f16,bf16}`、GGML `gemv_q4_0_f32`（每块 18 字节原地反量化）、NeoX `rope_f32`、GQA 因果 `causal_sdpa_f32` 与 `fused_add_rmsnorm_f32`，IGC 编译 **0 条寄存器溢出警告**；
  - [bridge_v6.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/bridge_v6.c) -> [arc_cuda_v6.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/arc_cuda_v6.dll)（`204,800` 字节，SHA-256 `12E7E1B004074795A7E1D5DDAB30D5D78D912A031A0D5023FE0F85A0B6F6FF90`）：新增 CUDA 12 流有序异步内存池（`cuDeviceGetDefaultMemPool` / `cuMemPoolTrimTo` / `cuMemPoolSetAttribute` / `cuMemPoolGetAttribute` / `cuMemAllocAsync` / `cuMemFreeAsync`）；
  - [cudart_v6.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/cudart_v6.c) -> [arc_cudart_v6.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/arc_cudart_v6.dll)（`184,832` 字节，SHA-256 `4FBA09684D47D675AC74580A5362A67DE0D04C1D9FD5C669211BF337FA4524EC`）；
  - [cublas_v6.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/cublas_v6.c) -> [arc_cublas_v6.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/arc_cublas_v6.dll)（`180,736` 字节，SHA-256 `BEC8A13DBDD300186094E5C7A1A65B3DB7A4EB7C35BAAE97F8C679C8681A8A8A`）：表驱动 `cublasHgemm`、`cublasSgemmEx`、`cublasGemmEx`、`cublasGemmStridedBatchedEx`、`cublasSgemv_v2`；
  - [cublaslt_v6.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/cublaslt_v6.c) -> [arc_cublaslt_v6.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/arc_cublaslt_v6.dll)（`176,128` 字节，SHA-256 `C52FC224C05A909CABC78A7045EBD5A7537D8E9781515496A5EB93128F9459E3`）：实现 `cublasLtMatmulAlgoGetHeuristic` 与 `cublasLtMatmul`；
  - [make_dropin_aliases.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/make_dropin_aliases.ps1)：生成标准 CUDA 12 零改动替换 DLL（`nvcuda.dll`、`cudart64_12.dll`、`cublas64_12.dll`、`cublasLt64_12.dll`）。
- **真机功能与 LLM 原语验证（`ARC_CUDA_DISABLE_CACHE=1`，[test_v6_cuda_c.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/test_v6_cuda_c.c) -> [verify-v0.6-bridge.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/verify-v0.6-bridge.json)）**：
  - `result = "pass"`，显存容量报告 `11,875.6 MB`，连续 50 次无同步 `CUDA Graph` 重放通过；
  - **CUDA 12 `cudaMallocAsync` 内存池**：未池化 `10.03 μs` 优化至池化 **`0.08 μs`**（**`127.0×`** 提速）；
  - **FP16 / BF16 4 模式 GEMM + 3D Batched**：FP16 最大绝对误差 `2.44e-04`，BF16 `7.63e-06`，3D Batched FP16 `3.81e-06`；
  - **`cuBLASLt`**：FP32 `cublasLtMatmul` 误差 `5.36e-07`，FP16 误差 `2.44e-04`；
  - **Decode GEMV & LLM 原语**：FP32/FP16/BF16 GEMV（4096 维）误差 `3.58e-06 / 4.88e-04 / 7.63e-06`（FP16 带宽 `10.62 GB/s`）；GGML `Q4_0` Decode GEMV 误差 **`1.91e-06`**（`18.08 GB/s`）；NeoX `rope_f32` 与 GQA `causal_sdpa_f32` 最大误差均为 **`2.98e-08`**。
- **FP32 / FP16 / BF16 GEMM 与 Batched 实测（[bench_v6_gemm.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/bench_v6_gemm.py) -> [bench-v0.6-bridge.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/bench-v0.6-bridge.json)）**：
  - FP32：`512³` `2.175 ms` (`123.39 GFLOPS`)，`1024³` **`0.370 ms` (`5,804.32 GFLOPS`)**，`2048³` `9.150 ms` (`1,877.60 GFLOPS`)；
  - FP16：`1024³` `6.921 ms` (`310.30 GFLOPS`)，`2048³` `28.255 ms` (`608.03 GFLOPS`)；
  - BF16：`1024³` `4.657 ms` (`461.14 GFLOPS`)，`2048³` **`9.875 ms` (`1,739.80 GFLOPS`)**；
  - 3D Batched FP16 (`16×256³`)：`4.696 ms` (`114.32 GFLOPS`)。

---

## 3. Track 2 真机压测对照（`xpu_cuda_shim.py` & ComfyUI B580）

### 3.1 `xpu_cuda_shim.py` Python 热路径微基准（`bench_shim.py`）

| 调用场景 | 优化前耗时 | 优化后耗时 (`QUIET=1`) | 提升 |
|---|---|---|---|
| `torch.cuda.is_available()`（`custom_nodes` 命中） | `4.971 μs` | **`2.673 μs`** | **-46.2%**（1.86×） |
| `Tensor.to(cuda:0)`（设备重定向） | `3.344 μs` | **`1.928 μs`** | **-42.3%**（1.73×） |
| `Tensor.to(cpu)`（非 CUDA 透传） | `1.217 μs` | **`0.998 μs`** | **-18.0%** |
| `torch.empty((1,), device="cuda")`（重定向） | `3.895 μs` | **`3.290 μs`** | **-15.5%** |

`test_shim.py` 全量单元测试继续通过（FP32 最大误差 `7.15e-07`，BF16 最大误差 `6.66e-03`）。

### 3.2 ComfyUI `Z-Image-Turbo-INT8` 端到端 A/B 实测（端口 `8195`，8 步）

| 分辨率与阶段 | 优化前基线 (`torch`, 无持久缓存/L0v1) | 组 A：`torch` + `SYCL_CACHE` + `L0 V2` + 优化垫片 | 组 B：`cute` + `SYCL_CACHE` 命中 + `L0 V2` + 优化垫片 |
|---|---|---|---|
| `512×512` 冷首图（含模型与编译） | 客户端 `22.04 s` / 服务端 `21.35 s` | `29.399 s` / `29.20 s`（首轮建缓存，落盘 99 文件） | **`16.615 s` / `16.39 s`**（缓存命中，102 文件） |
| `512×512` 热单图（中位） | 客户端 `4.01 s` / 服务端 `2.17 s` | 客户端 `1.264 s` / 服务端 **`1.17 s`** | 客户端 `1.265 s` / 服务端 **`1.20 s`** |
| `1024×1024` 热单图（中位） | —（未测） | 客户端 `5.591 s` / 服务端 `5.50 s`（最优 `5.43 s`） | 客户端 **`5.542 s`** / 服务端 **`5.33 s`**（最优 `5.30 s`） |
| 图像与显存健康度 | 正常 | `mean 167–202`, `std 54–62`，无报错 | `[OmniXPU] attention[cute]` 激活，`mean 169–195`, `std 54–63`，零报错 |

- **关键提速来源**：
  1. 开启 `UR_LOADER_USE_LEVEL_ZERO_V2=1` + `SYCL_CACHE_PERSISTENT=1` 后，`512×512` 热单图服务端耗时从 **`2.17 s` 降至 `1.17–1.20 s`（约 1.85× 提速）**；缓存命中后，含重加载模型的冷首图从 `29.40 s` 降至 **`16.62 s`（-43.5%）**。
  2. `OMNI_ATTN_BACKEND=cute` 在 `1024×1024` 更高分辨率下比 `torch` 更快（服务端 `5.33 s` vs `5.50 s`）且稳定无异常，因此已设为 `start-comfyui-b580.ps1` 默认值（需回退时加 `-AttnBackend torch`）。

### 3.3 场景预设化（`-Preset`）与全模型库真机基线（[bench_extra_models.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/bench_extra_models.py)）

已在 [start-comfyui-b580.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/start-comfyui-b580.ps1) 新增 `-Preset` 一键参数：
- **`-Preset image`**：`cute` + `L0 V2` + `1.0 GB` 显存预留 + `F:\ComfyUI-Shared\input`（适用全部画图模型）。
- **`-Preset video-h3`**：`torch` + `-DisableL0V2`（切回 L0 V1 避免 MiniMax H3 首步 `DEVICE_LOST`）+ `2.0 GB` 显存预留 + `F:\MiniMax-H3-XPU\input`（适用 MiniMax H3 视频生成）。

| 模型与任务 | 预设与规格 | 冷启动耗时（服务端） | 热态耗时（服务端） | 采样速度 / 输出校验 |
|---|---|---|---|---|
| **Z-Image-Turbo INT8** | `-Preset image` · `512×512` / 8 步 | `16.39 s`（含建/命缓存） | **`1.20 s`** | `mean 169–195`、`cute` 激活 |
| **Z-Image-Turbo INT8** | `-Preset image` · `1024×1024` / 8 步 | — | **`5.33 s`** | 最优 `5.30 s` |
| **PixelDiT 1.3B BF16** | `-Preset image` · `1024×1024` / 20 步 | `26.99 s` | **`6.09 s`** | **`3.38 it/s`**，[pixeldit_b580_00002_.png](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/output/pixeldit_b580_00002_.png) (`mean 136.44`) |
| **Qwen-Image 2.1 INT8** | `-Preset image` · `1024×1024` / 20 步 / `cfg=1.0` | `43.71 s` | **`14.09 s`** | **`1.59 it/s`**（`CUTE_BHLD_D128` 生效），[qwen21_b580_00004_.png](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/output/qwen21_b580_00004_.png) |
| **MiniMax H3 Ref2VA INT8** | `-Preset video-h3` · `512×288` / 39 帧 / 4 步 | `141.31 s`（采样 `45 s`） | **`102.51 s`**（采样 `47 s`） | `H.264 24fps + AAC 32kHz`（原 README 基线 `117 s`），[b580_minimax_test_00002_.mp4](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/output/h3/b580_minimax_test_00002_.mp4) |
| **MiniMax H3 Ref2VA INT8** | `-Preset video-h3` · `832×480` / 39 帧 / 4 步 | **`152.17 s`**（采样 `63 s`） | — | `H.264 832×480 + AAC 32kHz`（原 README 基线 `157 s`），[b580_minimax_832_00001_.mp4](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/output/h3/b580_minimax_832_00001_.mp4) |

- **排坑记录**：
  1. `Qwen-Image 2.1 INT8` 必须搭配官方文本编码器 `qwen3vl_8b_int8_convrot.safetensors`（`type='qwen_image'`）与 `cfg=1.0`；若误挂提示词增强器 `qwen3.5_9b_qwen_image_2.1_pe_t2i` 且用 `cfg=4.0`，会生成绿色杂斑噪点。
  2. `MiniMax H3` 必须走经典卸载 + `-Preset video-h3`（禁用 `UR_LOADER_USE_LEVEL_ZERO_V2` 并留足 `2.0 GB` 预留），否则首步前向即触发 `UR_RESULT_ERROR_DEVICE_LOST`。

### 3.4 CUDA → XPU 本地训练垫片（`cuda-train-shim`）与 B580 端到端实测

为让未修改的标准 PyTorch CUDA 本地训练脚本直接运行在 Arc B580 上，在 `cuda-train-shim\` 构建零改动训练重定向层：

- **核心组件**：
  - [train_cuda_xpu_shim.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/train_cuda_xpu_shim.py)：完整重定向 `torch.cuda.*`、`torch.cuda.amp.autocast` / `torch.amp.autocast`、`torch.cuda.amp.GradScaler` / `torch.amp.GradScaler`、`Tensor.to/cuda`、`Module.to/cuda`、各类张量构造工厂、`class _GeneratorShim(_orig_generator)`（兼容 Python 3.13 `torch.Generator | None` 类型注解与 `AdamW(fused=True)`）、`DataLoader` `pin_memory_device`、Windows 分布式 `nccl` -> `gloo` 回退及 `torch.backends.cuda/cudnn`。
  - [sitecustomize.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/sitecustomize.py) & [run_cuda_train_on_b580.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/run_cuda_train_on_b580.ps1)：设置 `ARC_CUDA_TRAIN_SHIM=1`、自动预加载垫片并启用 `UR_LOADER_USE_LEVEL_ZERO_V2=1` 与 `SYCL_CACHE_PERSISTENT=1`。
- **零 `"xpu"` 字样 CUDA Transformer + LoRA 端到端实测（[test_cuda_train_e2e.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/test_cuda_train_e2e.py) -> [bench-cuda-train.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/bench-cuda-train.json)）**：
  - 测试模型：`TinyLoRALM`（4 层 Causal Transformer，`vocab=4096, d_model=512, nhead=8, nlayers=4, d_ff=1536`，LoRA `rank=16`，总参数 `15,213,568` / 可训练参数 `6,824,960`），`AdamW(fused=True)` + `DataLoader(pin_memory=True)`，`batch=16, seq=128`（`2,048` tok/step），`40` 步：

| 训练模式 | 起止 Loss（40 步） | 稳态步耗时 | 训练吞吐 | 峰值显存 (`peak_vram_mb`) | 验证结果 |
|---|---|---|---|---|---|
| **`FP32`** | `8.5448 -> 0.0002`（**-100.0%**） | `23.08 ms/step` | `88,728.7 tok/s` | `504.3 MiB` | 通过 |
| **`BF16 AMP`** | `8.4963 -> 0.0002`（**-100.0%**） | `22.63 ms/step` | **`90,519.2 tok/s`** | **`442.1 MiB`（-12.3%）** | 通过 |
| **`FP16 GradScaler`** | Smoke loss `0.28732` | — | — | — | `fp16_grad_scaler_ok = true` |

### 3.5 Python 全生态 CUDA→XPU 兼容层与体检工具（`v0.6` 模块一 + 模块三）

在不修改 `v0.5` 底层压缩包的前提下，将训练垫片升级为全生态 [cuda-ai-compat-v0.6](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/README_v0.6.md)，解决开源本地 AI 项目对 CUDA 独占第三方库的导入与调用报错：

- **模块一：Python 全生态零改动垫片（`arc_b580_compat/`）**：
  - [torch_cuda_shim.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/arc_b580_compat/torch_cuda_shim.py)：补全 `get_device_capability() -> (8, 6)`、设备属性代理（`.major=8/.minor=6/.multi_processor_count=20`）、`mem_get_info`、`ipc_collect`、`CUDAGraph` 兼容、以及 `torch.load(..., map_location="cuda")` 与 `safetensors.torch.load_file(..., device="cuda")` 重定向；
  - 尾插式 `sys.meta_path` 兼容库（不覆盖环境内已安装的原生包）：[flash_attn_shim.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/arc_b580_compat/flash_attn_shim.py)（Causal / GQA / Varlen / KVCache 转发 XPU SDPA）、[xformers_shim.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/arc_b580_compat/xformers_shim.py)（`memory_efficient_attention` / `LowerTriangularMask`）、[pynvml_shim.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/arc_b580_compat/pynvml_shim.py)（真实 XPU 显存遥测）、[bnb_shim.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/arc_b580_compat/bnb_shim.py)（纯 XPU 块级 NF4/FP4 `Linear4bit` QLoRA、`Linear8bitLt`、`PagedAdamW8bit`）与 [ort_shim.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/arc_b580_compat/ort_shim.py)（`CUDAExecutionProvider` 自动重写）。
- **模块三：环境体检与预设启动器**：
  - [b580_cuda_doctor.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/b580_cuda_doctor.ps1)（输出 [doctor-v0.6.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/doctor-v0.6.json)）与 [run_cuda_ai_on_b580.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/run_cuda_ai_on_b580.ps1)（`-Preset general | llm-train | image | video-h3`）。
- **全生态真机实测（[test_cuda_ai_compat_e2e.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/test_cuda_ai_compat_e2e.py) -> [verify-v0.6-compat.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/verify-v0.6-compat.json)）**：
  - `flash_attn` GQA Causal FP32 最大误差 **`3.6e-07`**（BF16 **`0.012421`**，varlen **`3.6e-07`**）；`xformers` 最大误差 **`3.6e-07`**；
  - `bitsandbytes` `Linear4bit` NF4 显存占用压缩至 FP32 的 **`13.28%`**（QLoRA + `PagedAdamW8bit` loss `0.41145 -> 0.0024`），`Linear8bitLt` 误差 **`0.00763`**；
  - HuggingFace `transformers 5.26.0` `LlamaForCausalLM`（`2,229,504` 参数，BF16 AMP + `PagedAdamW8bit`）20 步训练 loss `7.6761 -> 1.0763`，稳态 **`90.16 ms/step`（`5,679.0 tok/s`）**，峰值显存 **`61.1 MiB`**。

---

## 4. 交付物清单与环境清洁复核

- 底层转译库 v0.2：[bridge_v2.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.2/bridge_v2.c)、[build_v2.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.2/build_v2.ps1)、[arc_cuda_v2.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.2/arc_cuda_v2.dll)、[test_v2_features.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.2/test_v2_features.py)、[bench_bridge.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.2/bench_bridge.py)
- 底层转译库 v0.3：[bridge_v3.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/bridge_v3.c)、[translate_v3.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/translate_v3.py)、[build_v3.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/build_v3.ps1)、[arc_cuda_v3.dll](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/arc_cuda_v3.dll)、[test_v3_fp32.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/test_v3_fp32.py)
- 底层转译库 v0.4：[kernels_v4.zig](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/kernels_v4.zig)、[kernels_v4.spv](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/kernels_v4.spv)、[bridge_v4.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/bridge_v4.c)、[cudart_v4.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/cudart_v4.c)、[cublas_v4.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/cublas_v4.c)、[build_v4.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/build_v4.ps1)、[test_v4_cuda_c.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/test_v4_cuda_c.c)、[bench_v4_gemm.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/bench_v4_gemm.py)
- 底层转译库 v0.5（CUDA Graphs + 3D Batched）：[kernels_v5.zig](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/kernels_v5.zig)、[kernels_v5.spv](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/kernels_v5.spv)、[bridge_v5.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/bridge_v5.c)、[cudart_v5.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/cudart_v5.c)、[cublas_v5.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/cublas_v5.c)、[build_v5.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/build_v5.ps1)、[test_v5_cuda_c.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/test_v5_cuda_c.c)、[bench_v5_gemm.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/bench_v5_gemm.py)、[README_v0.5.md](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/README_v0.5.md)
- 打包分发归档：[Arc-B580-CUDA-Bridge-v0.5.zip](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/Arc-B580-CUDA-Bridge-v0.5.zip)、[Arc-B580-CUDA-AI-Compat-v0.6.zip](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/Arc-B580-CUDA-AI-Compat-v0.6.zip)、[Arc-B580-CUDA-Bridge-v0.6.zip](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/Arc-B580-CUDA-Bridge-v0.6.zip)（模块 1+2+3 完整合集）
- 底层转译库 v0.6（`cuda-bridge-v0.6`，模块二）：[kernels_v6.zig](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/kernels_v6.zig)、[kernels_v6.spv](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/kernels_v6.spv)、[bridge_v6.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/bridge_v6.c)、[cudart_v6.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/cudart_v6.c)、[cublas_v6.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/cublas_v6.c)、[cublaslt_v6.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/cublaslt_v6.c)、[build_v6.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/build_v6.ps1)、[make_dropin_aliases.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/make_dropin_aliases.ps1)、[test_v6_cuda_c.c](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/test_v6_cuda_c.c)、[bench_v6_gemm.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/bench_v6_gemm.py)、[README_v0.6_bridge.md](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/README_v0.6_bridge.md)、[verify-v0.6-bridge.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/verify-v0.6-bridge.json)、[bench-v0.6-bridge.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.6/bench-v0.6-bridge.json)
- Python 全生态兼容层 v0.6（`cuda-ai-compat-v0.6`）：[README_v0.6.md](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/README_v0.6.md)、[b580_cuda_doctor.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/b580_cuda_doctor.ps1)、[run_cuda_ai_on_b580.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/run_cuda_ai_on_b580.ps1)、[test_cuda_ai_compat_e2e.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/test_cuda_ai_compat_e2e.py)、[doctor-v0.6.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/doctor-v0.6.json)、[verify-v0.6-compat.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-ai-compat-v0.6/verify-v0.6-compat.json)
- 本地 AI 训练垫片（`cuda-train-shim`）：[train_cuda_xpu_shim.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/train_cuda_xpu_shim.py)、[sitecustomize.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/sitecustomize.py)、[run_cuda_train_on_b580.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/run_cuda_train_on_b580.ps1)、[test_cuda_train_e2e.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/test_cuda_train_e2e.py)
- 压测与验证数据：[bench-v0.1.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.2/bench-v0.1.json)、[bench-v0.2-default.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.2/bench-v0.2-default.json)、[bench-v0.2.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.2/bench-v0.2.json)、[fp32-verify.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/fp32-verify.json)、[bench-v0.3-default.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/bench-v0.3-default.json)、[bench-v0.3.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.3/bench-v0.3.json)、[verify-v0.4.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/verify-v0.4.json)、[bench-v0.4.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.4/bench-v0.4.json)、[verify-v0.5.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/verify-v0.5.json)、[bench-v0.5.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-bridge-v0.5/bench-v0.5.json)、[bench-cuda-train.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/cuda-train-shim/bench-cuda-train.json)
- ComfyUI 垫片与全模型测试：[xpu_cuda_shim.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/xpu_cuda_shim.py)、[start-comfyui-b580.ps1](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/start-comfyui-b580.ps1)、[bench-comfyui-ab.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/bench-comfyui-ab.json)、[bench_extra_models.py](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/bench_extra_models.py)、[bench-phase-a-models.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/bench-phase-a-models.json)、[bench-minimax-h3.json](file:///C:/Users/sky/.gemini/antigravity/scratch/arc-b580-lab/comfyui-cuda-compat/bench-minimax-h3.json)
- 复核结果：实验端口 `8195` 已彻底关闭释放，未修改 `D:\ComfyUI`、`F:\MiniMax-H3-XPU`、`E:\LLM`、`F:\ComfyUI-Shared` 或系统显卡驱动。
