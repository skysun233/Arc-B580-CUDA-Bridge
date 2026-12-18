# Arc B580 CUDA Bridge v0.7.0-rc.1

Windows x64 的单设备实验版。**已实测原版 CUDA Strata 0.1.77 Q4-lite 通过桥接在 Intel Arc B580 完成连续中文对话。** 测试模型为 Qwen4-35B-A3B-Uncensored IQ4_XS，INT8 KV，上下文上限 131,072。计算由 B580 和 Strata 自带的 CPU 专家池共同完成。代码针对这一版内核的参数布局，其他 Strata 版本、模型、显卡与通用 CUDA 程序需要单独验证。

## 如何复现

1. 准备 64 位 Windows、Intel Arc B580、Intel Level Zero 与 OpenCL 驱动、Visual C++ x64 运行库、Python 3 和 NumPy。测试驱动版本为 32.0.101.8974。另备可用的 Strata Terminal、对应模型包和 CUDA 12 Q4-lite 引擎。包内不含引擎、权重或账号信息。
2. 下载 Release 的预编译压缩包，解压到独立目录。用 PowerShell 7 在解压目录执行 `./verify.ps1`。如从源码构建，先运行 `./build.ps1 -Tools '工具链目录'`，该目录应含 `zig-0.14.1/zig.exe` 和 `level-zero-1.22.5/include/ze_api.h`。工具只在项目内生成缓存。
3. 准备已有的 Q4-lite 配置。需要有效的绝对路径、分词器、模型标识以及 --pack、--native、--native-dense-gguf、--ple-gguf 和 --expert-profile。将模型服务停在空闲状态，避免多份模型同时占用显存。以下命令会新建文件夹并复制引擎与桥，不改原配置。用自己的实际文件替换示例路径。

```powershell
./New-StrataProfile.ps1 -Config 'X:\Qwen4\config.json' -CudaExe 'X:\CUDA-Q4-Lite\strata.exe' -Destination 'X:\Arc-Q4-test'
strata serve --config "X:\Arc-Q4-test\config.json" --host 127.0.0.1 --port 18196
```

4. 在本机打开 [聊天网页](http://127.0.0.1:18196/)，先用纯文本提问。测试结束在启动窗口按 Ctrl+C，重新启动原服务。不要替换系统驱动或添加到全局 PATH。配置生成器只接受 SHA-256 为 `BDC1A1794824AD647A1B9DD304E0F96F636903BB4D825B30020C4A6FE778BF0F` 的原版引擎。新配置只启用文本，需有可用的 Strata 命令。对话回归使用同版本 Terminal 的本机配置，额外保留 CPU 视觉编码器，未测图片输入。

## 实现范围

- [通用 PTX 子集](src/ptx_v7.h) 将部分 PTX 通过 OpenCL JIT 编译到 ZeBin，使用 Level Zero 提交。可运行部分直接 PTX、CUDA Runtime 和压缩 Fatbin 内核。不支持通用 SASS、任意 PTX 控制流或所有张量核指令。
- [内核分派](src/fatbin_v7.h) 对已核对过的 CUDA 符号选择针对 B580 编写的 OpenCL 实现。覆盖 Q8_0 × Q8_1 MMVQ、GR、GDN、BF16 路由、Q5_K 和 IQ4_XS / Q4_K 专家、PLE、QSA、INT8 KV、输出选择和状态写回。显卡报告的 CUDA 架构号是兼容值。显存数字按桥内已分配容量统计。
- [计算图](src/bridge_v7.c) 在 CPU 专家回传处拆分 Level Zero 命令列表。独立线程按顺序提交，等待主机标志后继续。仅验证单 GPU、单会话串行请求，等待超时会返回错误。请只加载可信本机引擎和有效输入。未实现的 Runtime 入口见 [列表](evidence/unsupported.txt)。
- 参考 [Strata 上游内核](https://github.com/Niko1221/Strata/tree/v0.2.29/engine/src/kernels/cuda)，同时核对实际 0.1.77 的内核符号、参数宽度和结构尺寸。相关许可见 [第三方声明](THIRD_PARTY_NOTICES.txt)。

## 速度与限制

- 默认采用 131072 上限、INT8 KV、spec 3、lookup-max-t 4 和固定专家缓存。参数 --short-read 131072 让 Strata 用解码窗口读入文本。批量预填充 MMQ 仍有未实现入口。较长输入的首字等待时间可能很长。不要省略此参数。--adapt-every 0 和 STRATA_ADAPT_ASYNC=0 避免异步换入与专家等待互相阻塞。
- 已验证连续对话、132 token 生成、897 token 文本读入和结构化工具调用。本机工具格式测试经过独立的本地代理，未执行网络搜索，代理不随包发布。没有进行 128K 满窗、图像、长时间并发、NVIDIA 逐位一致性或训练验证。模型配置上限不表示已经填满窗口。当前版本适合验证推理功能，长文和代码任务优先考虑原生 SYCL。
- 引擎探测 cudaHostRegister、cudaGraphUpload 和可选 Tensor Core 入口时可能报告 801。测试中引擎使用了自带替代路径。若出现内核 rejected、ERR、timeout 或图捕获失败，请停止使用该配置并检查引擎版本。自检包含故意构造的非法输入，需结合退出码判断。
- [验证日志](evidence/verify-rc.log) 包括 48 个 MMVQ 符号、多次图重放和边界检查，两个真实专家的 CPU 对照见 [moe-real.jsonl](evidence/moe-real.jsonl)。额外实测可执行 `python -B tests/moe.py <包含模型与pack-IQ4_XS的目录>`、`python -B tests/mmvq.py --model <trunk40-IQ4_XS.gguf>` 或 `python -B tests/mmvq_bench.py`。把 ARC07_MMVQ_REFERENCE 或 ARC07_GR_REFERENCE 设为 1 可分别回测优化前的实现，移除变量恢复默认。

## B580 实测记录

| 测试 | 结果 |
| --- | --- |
| Q8 MMVQ，65536 行 × 2048 列 | [原实现](evidence/mmvq-reference-perf.jsonl) 1.937 ms → [Xe2 分组实现](evidence/mmvq-xe-perf.jsonl) 1.340 ms，耗时减少约 31% |
| 代码生成，输入 45 token | 生成 132 token 用时 8.498 s，15.5 token/s |
| 中文问答，输入 30 token | 生成 44 token 用时 2.510 s，17.5 token/s |
| 文本检索，输入 897 token | 读入 39.496 s，正确找出指定数字 |

[同一轮六次请求的引擎计时](evidence/strata-excerpt.txt)将输入和输出分开统计。专家缓存参数 2120 经过分层分配得到 2520 个槽位，约 4.27 GiB，配置预留 3072 MiB。加载后引擎报告剩余 3444 MiB。已有 SYCL 0.1.78 在同一机器、同一道代码题上测得约 26.5 token/s。两版引擎和参数有差异，单次结果仅供参考。
