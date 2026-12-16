# Arc-B580-CUDA-AI-Compat v0.6（Python 全生态零改动 CUDA→XPU 兼容层 + 体检工具）

本发行包针对 **Intel Arc B580（11.6 GiB / Level Zero + PyTorch XPU）** 实现开源本地 AI Python 生态的零改动透明适配（模块一 + 模块三；底层 `v0.5` C/DLL 转译包单独保留不动）。

---

## 一、覆盖的 CUDA 生态能力

1. **PyTorch CUDA 深度重定向（`arc_b580_compat/torch_cuda_shim.py`）**
   - `torch.cuda.is_available()`、`get_device_capability() -> (8, 6)`（让 HuggingFace / Diffusers / Accelerate 自动启用 BF16 与 SDPA 快路径）、`get_device_properties()`（代理 `.major=8`, `.minor=6`, `.multi_processor_count=20`）、`mem_get_info()`、`ipc_collect()`、`CUDAGraph` 兼容封装；
   - `torch.amp.autocast("cuda")` / `torch.cuda.amp.autocast` / `GradScaler`、`Tensor/Module.to/cuda`、`torch.Generator`（兼容 Python 3.13 `torch.Generator | None`）、`DataLoader(pin_memory_device=...)`、`nccl -> gloo`；
   - `torch.load(..., map_location="cuda")` 与 `safetensors.torch.load_file(..., device="cuda")` 自动映射。
2. **第三方 CUDA 独占库尾插兼容层（优先使用已安装的原生 XPU 包，缺失时透明接管）**
   - **`flash_attn`**：`flash_attn_func` / `flash_attn_qkvpacked_func` / `flash_attn_kvpacked_func` / `flash_attn_varlen_func` / `flash_attn_with_kvcache`（支持 Causal、GQA、softcap、ALiBi）转发至 B580 XPU `F.scaled_dot_product_attention`；
   - **`xformers.ops`**：`memory_efficient_attention`、`LowerTriangularMask`、`BlockDiagonalCausalMask`、`SwiGLU`；
   - **`bitsandbytes`**：纯 XPU 块级 NF4/FP4 4-bit 打包量化（`Linear4bit`，显存压缩至 FP32 的 **13.28%**，支持 QLoRA 冻基座 + LoRA 微调）、每通道 INT8（`Linear8bitLt`）以及 `AdamW8bit` / `PagedAdamW8bit` / `Adam8bit`；
   - **`pynvml` / `nvidia_smi`**：实时读取 `torch.xpu.mem_get_info` 与显卡名称；
   - **`onnxruntime`**：自动把 `CUDAExecutionProvider` 重写为 `DmlExecutionProvider` -> `OpenVINOExecutionProvider` -> `CPUExecutionProvider`。
3. **环境体检与场景预设启动器**
   - **`b580_cuda_doctor.ps1`**：一键检测显卡驱动、Level Zero、`SYCL_CACHE`、Python XPU 环境和各垫片加载状态（支持 `-JsonOut`）。
   - **`run_cuda_ai_on_b580.ps1`**：统一零改代码启动器，提供 `-Preset general | llm-train | image | video-h3` 四档预设（含自动切 `UR_LOADER_USE_LEVEL_ZERO_V2`）。

---

## 二、真机端到端实测数据（Intel Arc B580, `test_cuda_ai_compat_e2e.py`）

测试脚本全程**零 `"xpu"` 字符串**，在标准 PyTorch CUDA 写法下全部通过：

- **`torch.cuda` + IO**：`capability = [8, 6]`、`torch.load(..., map_location="cuda:0")`、`safetensors.torch.load_file(..., device="cuda:0")`、`CUDAGraph` 全通过；
- **`flash_attn`**：GQA (`8Q / 2KV`) Causal FP32 最大误差 **`3.6e-07`**、BF16 最大误差 **`0.012421`**、`flash_attn_varlen_func` 最大误差 **`3.6e-07`**；
- **`xformers.ops`**：`memory_efficient_attention + LowerTriangularMask` 最大误差 **`3.6e-07`**；
- **`bitsandbytes`**：`Linear4bit` NF4 显存占用压缩比 **`0.1328`（13.28%）**，QLoRA + `PagedAdamW8bit` 40 步收敛（loss `0.41145 -> 0.0024`），`Linear8bitLt` 最大误差 **`0.00763`**；
- **真实 HuggingFace `transformers 5.26.0` `LlamaForCausalLM`（`2,229,504` 参数，BF16 AMP + `PagedAdamW8bit`）**：20 步训练 loss `7.6761 -> 1.0763`，稳态 **`90.16 ms/step`**（**`5,679.0 tok/s`**），峰值显存 **`61.1 MiB`**。

---

## 三、快速使用命令

1. **环境体检**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File ".\cuda-ai-compat-v0.6\b580_cuda_doctor.ps1"
   ```
2. **用 B580 直接跑任意开源 CUDA AI Python 脚本（推荐）**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File ".\cuda-ai-compat-v0.6\run_cuda_ai_on_b580.ps1" -Preset llm-train "你的训练或推理脚本.py"
   ```
   （如虚拟环境路径不同，追加 `-PythonExe "你的python.exe路径"`；运行模块如 `torchrun`/模块命令时也可先设置 `$env:ARC_B580_COMPAT="1"; $env:PYTHONPATH="<解压目录>\cuda-ai-compat-v0.6;$env:PYTHONPATH"` 后直接用 Python 运行）
3. **运行本包真机全栈验收**：
   ```powershell
   powershell -ExecutionPolicy Bypass -File ".\cuda-ai-compat-v0.6\run_cuda_ai_on_b580.ps1" ".\cuda-ai-compat-v0.6\test_cuda_ai_compat_e2e.py"
   ```
