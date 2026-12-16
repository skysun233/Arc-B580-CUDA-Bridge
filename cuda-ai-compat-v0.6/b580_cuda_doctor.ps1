param(
    [string]$PythonExe = 'F:\MiniMax-H3-XPU\ComfyUI\.venv\Scripts\python.exe',
    [string]$JsonOut = ''
)

$ErrorActionPreference = 'Stop'
$CompatDir = $PSScriptRoot
$LabDir = Split-Path -Parent $CompatDir

$gpu = Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -like '*Arc*' -or $_.Name -like '*B580*' } |
    Select-Object -First 1

$zeDll = Get-Command 'ze_loader.dll' -ErrorAction SilentlyContinue
if (-not $zeDll) {
    $sysZe = Join-Path $env:SystemRoot 'System32\ze_loader.dll'
    if (Test-Path -LiteralPath $sysZe) { $zeDll = Get-Item -LiteralPath $sysZe }
}

$syclCache = Join-Path $LabDir 'comfyui-cuda-compat\sycl_cache'
if (!(Test-Path -LiteralPath $syclCache)) {
    $syclCache = Join-Path $CompatDir 'sycl_cache'
}

$pyOk = Test-Path -LiteralPath $PythonExe
$pyReport = $null
if ($pyOk) {
    $env:ARC_B580_COMPAT = '1'
    $env:ARC_B580_COMPAT_QUIET = '1'
    $env:PYTHONPATH = if ($env:PYTHONPATH) { "$CompatDir;$($env:PYTHONPATH)" } else { $CompatDir }
    $probeCode = @'
import importlib, json, sys
import torch
status = {
    "python_version": sys.version.split()[0],
    "torch_version": getattr(torch, "__version__", None),
    "xpu_available": bool(torch.xpu.is_available()),
    "xpu_device_name": torch.xpu.get_device_name(0) if torch.xpu.is_available() else None,
    "cuda_available_via_shim": bool(torch.cuda.is_available()),
    "cuda_capability_via_shim": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    "vram_total_gb": round(torch.xpu.mem_get_info(0)[1] / (1024**3), 2) if torch.xpu.is_available() else 0.0,
    "shims": {},
    "packages": {},
}
for pkg in ("flash_attn", "xformers", "pynvml", "bitsandbytes"):
    try:
        m = importlib.import_module(pkg)
        status["shims"][pkg] = getattr(m, "__version__", "active")
    except Exception as e:
        status["shims"][pkg] = f"error:{type(e).__name__}"
for pkg in ("transformers", "safetensors", "triton", "peft", "accelerate", "diffusers", "onnxruntime"):
    try:
        m = importlib.import_module(pkg)
        status["packages"][pkg] = getattr(m, "__version__", "installed")
    except Exception:
        status["packages"][pkg] = "missing"
print(json.dumps(status, ensure_ascii=False))
'@
    $rawJson = $probeCode | & $PythonExe -
    if ($LASTEXITCODE -eq 0 -and $rawJson) {
        $pyReport = $rawJson | ConvertFrom-Json
    }
}

$report = [ordered]@{
    timestamp = (Get-Date).ToString('o')
    os = [System.Environment]::OSVersion.VersionString
    gpu_name = if ($gpu) { $gpu.Name } else { 'Not Detected' }
    gpu_driver = if ($gpu) { $gpu.DriverVersion } else { $null }
    ze_loader_path = if ($zeDll) { if ($zeDll.Source) { $zeDll.Source } else { $zeDll.FullName } } else { $null }
    sycl_cache_dir = $syclCache
    sycl_cache_exists = (Test-Path -LiteralPath $syclCache)
    python_exe = $PythonExe
    python_report = $pyReport
    presets = [ordered]@{
        general = 'UR_LOADER_USE_LEVEL_ZERO_V2=1 + SYCL_CACHE_PERSISTENT=1 (推理/通用脚本)'
        'llm-train' = 'UR_LOADER_USE_LEVEL_ZERO_V2=1 + BF16 AMP + PagedAdamW8bit (LoRA/LLM 训练)'
        image = 'UR_LOADER_USE_LEVEL_ZERO_V2=1 (Diffusers/ComfyUI 画图)'
        'video-h3' = 'UR_LOADER_USE_LEVEL_ZERO_V2=0 (规避 MiniMax H3 视频 L0 V2 DEVICE_LOST)'
    }
}

Write-Host "================ Intel Arc B580 CUDA Compat Doctor (v0.6) ================"
Write-Host ("  GPU 硬件       : {0} (Driver {1})" -f $report.gpu_name, $report.gpu_driver)
Write-Host ("  Level Zero     : {0}" -f $(if ($report.ze_loader_path) { $report.ze_loader_path } else { '未找到' }))
Write-Host ("  SYCL Cache     : {0} (Exists={1})" -f $report.sycl_cache_dir, $report.sycl_cache_exists)
if ($pyReport) {
    Write-Host ("  Python / Torch : Python {0} / torch {1}" -f $pyReport.python_version, $pyReport.torch_version)
    Write-Host ("  XPU / VRAM     : {0} ({1} GiB) | torch.cuda.is_available()={2} cap={3}" -f $pyReport.xpu_device_name, $pyReport.vram_total_gb, $pyReport.cuda_available_via_shim, ($pyReport.cuda_capability_via_shim -join '.'))
    Write-Host ("  CUDA 生态垫片  : flash_attn={0} | xformers={1} | pynvml={2} | bitsandbytes={3}" -f $pyReport.shims.flash_attn, $pyReport.shims.xformers, $pyReport.shims.pynvml, $pyReport.shims.bitsandbytes)
    Write-Host ("  已装 AI 框架   : transformers={0} | safetensors={1} | triton={2}" -f $pyReport.packages.transformers, $pyReport.packages.safetensors, $pyReport.packages.triton)
}
Write-Host "=========================================================================="

if ($JsonOut) {
    $outParent = Split-Path -Parent $JsonOut
    if ($outParent -and !(Test-Path -LiteralPath $outParent)) {
        New-Item -ItemType Directory -Force -Path $outParent | Out-Null
    }
    $report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $JsonOut -Encoding UTF8
    Write-Host "[b580_cuda_doctor] Wrote JSON report -> $JsonOut"
}
