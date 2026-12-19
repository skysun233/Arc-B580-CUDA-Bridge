# Arc B580 CUDA Bridge v0.7.0-rc.2

这是一个用于 Windows x64 的源码候选版，承接 [rc.1](https://github.com/skysun233/Arc-B580-CUDA-Bridge/tree/7b71fa573d19d4d2ecb1738dd7d9a1579e281a7c/cuda-bridge-v0.7)。已在单张 Intel Arc B580 上用原版 CUDA Strata 0.1.77 Q4-lite 连续生成文本。适配范围限于已验证的 CUDA 符号、参数布局和模型组合。未覆盖的 CUDA 接口可能返回 801。

## 本次变化

- [批量预填充](src/pf.cl)覆盖量化、矩阵计算和专家分派。默认配置中，短输入阈值为 64，预填充分块为 1,024。
- [Q8 MMVQ](src/mmvq_q8.cl) 对符合形状和对齐要求的 1 至 4 列复用权重读取，保留原有累加顺序。其他形状走已有路径。分派见 [mmvq_native.h](src/mmvq_native.h)。
- [GDN](src/gdn_q4.cl) 将 128 个状态值分为四段，保留状态提交和试算隔离。[桥接线程](src/bridge_v7.c) 在等待 CPU 专家时分段提交 GPU 命令。现阶段的主要优化方向是多 token 专家计算和 CPU 等待的长尾延迟。
- [配置生成器](New-StrataProfile.ps1) 把桥文件放到独立实验目录。原有 v0.6、Python 兼容层、系统驱动和全局 PATH 均无需更改。

## 构建与检查

需要 PowerShell 7、Zig 0.14.1、Level Zero 1.22.5 头文件、Intel Level Zero 和 OpenCL 驱动、Visual C++ x64 运行库、Python 3 和 NumPy。工具链根目录应包含 `zig-0.14.1/zig.exe` 与 `level-zero-1.22.5/include`。在本目录运行，示例盘符和路径按本机替换。

```powershell
./build.ps1 -Tools 'X:\toolchains'
./verify.ps1
```

输出在 `out/`。复核构建通过 18 项 Python 测试和原生回归，包含 CUDA 图重放、边界保护、路由、批量预填充和矩阵运算。这套测试无需模型。源码清单见 [SHA256SUMS.txt](SHA256SUMS.txt)，按 Git 中的 LF 文本计算，未包含编译产物。第三方来源见 [许可声明](THIRD_PARTY_NOTICES.txt)。

## 创建隔离配置

自备可信的 Strata Terminal、匹配的模型包与分词器。原配置应为 `qwen4exp_q4_lite`，模型参数均使用绝对路径。只接受已验证的 CUDA 引擎，SHA-256 为 `BDC1A1794824AD647A1B9DD304E0F96F636903BB4D825B30020C4A6FE778BF0F`。此目录不含引擎、模型、私有配置或预编译 DLL。

```powershell
./New-StrataProfile.ps1 -Config 'X:\Qwen4\config.json' -CudaExe 'X:\CUDA-Q4-lite\strata.exe' -Destination 'X:\Arc-RC2'
strata serve --config "X:\Arc-RC2\config.json" --host 127.0.0.1 --port 18196
```

目标目录必须尚不存在。请先确保有足够可用显存。新建的配置仅提供本机文本服务，默认启用 MMQ、Q8 向量路径和分段 GDN。可在生成命令上添加 `-Compatibility` 以试用关闭批量预填充的保守参数，另选一个空路径。可选 `-PoolCores` 接收逗号分隔的逻辑处理器编号，省略时不指定固定核号。结束测试时在该服务终端按 Ctrl+C。

## 实测范围

测试使用 Qwen4-35B-A3B-Uncensored IQ4_XS、INT8 KV、131,072 位置、单卡加 CPU 专家池。名义专家预算 3,600，按实际层大小分得 3,640 个槽。运行日志显示该组合在显存中分配了完整 KV。没有用满 128K 输入做质量评估。原测试环境保留了 CPU 视觉编码器，本次只测文本。独立配置的文本参数已经与原实测配置比对。

| 实测项目 | 结果 |
|---|---|
| 两轮高思考吞吐 | 每轮两条各 768 token，总计 3,072 token，解码 92.243 秒，合并 33.30 t/s，含读题 31.73 t/s |
| 完整代码题 | 两次空闲区间、一次 CSV 解析，各 120/120 |
| 复述与格式 | 两次严格复述通过。平方和两次数值正确，未遵循仅输出整数的要求 |
| 数值回归 | 473 个 Q8 矩阵 × 4 种长度的 1,892 组摘要匹配参考路径。32 组 GDN 和 48 组专家数组逐字节一致 |

吞吐题在思考阶段达到长度上限，完整代码另行生成并剥离 Markdown 围栏后评分。数字来自本版对应的本机候选构建。重新构建后的四个 DLL 与原生测试程序的机器码段一致，构建标识有差异。外部模型的完整推理没有在重编译后重复计时。尚未验证其他引擎版本、并发、真实图片或与其他后端的全模型逐 token 一致性。

## 继续验证内核

以下附加测试依赖本地权重。使用绝对路径，先在新的 PowerShell 会话里生成参考结果，再比较候选内核。`X:\model` 内需有 `trunk40-IQ4_XS.gguf` 和 `pack-IQ4_XS/native_experts.txt`。输出写到本地 `results/`，不会进入 Git。

```powershell
$env:ARC07_Q8_VEC = '0'
python -B tests/q8_all.py standard 'X:\model\trunk40-IQ4_XS.gguf'
$env:ARC07_Q8_VEC = '16'
python -B tests/q8_all.py simd16 'X:\model\trunk40-IQ4_XS.gguf'
$env:ARC07_GDN_SLICE = '0'
python -B tests/gdn.py g-ref
$env:ARC07_GDN_SLICE = '1'
python -B tests/gdn.py g-sliced
python -B tests/decode_graph.py 'X:\model' ref1
python -B tests/decode_graph.py 'X:\model' wide1 ref1
```
