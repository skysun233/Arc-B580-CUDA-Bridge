param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$ScriptPath,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs
)

$ErrorActionPreference = 'Stop'
$ShimDir = $PSScriptRoot
$LabDir = Split-Path -Parent $ShimDir
$PythonExe = 'F:\MiniMax-H3-XPU\ComfyUI\.venv\Scripts\python.exe'

if (!(Test-Path -LiteralPath $PythonExe)) { throw "Missing XPU Python: $PythonExe" }
if (!(Test-Path -LiteralPath $ScriptPath)) { throw "Missing training script: $ScriptPath" }

$env:ARC_CUDA_TRAIN_SHIM = '1'
$env:PYTHONUTF8 = '1'
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$ShimDir;$($env:PYTHONPATH)" } else { $ShimDir }
$env:UR_L0_USE_IMMEDIATE_COMMANDLISTS = '1'
$env:UR_LOADER_USE_LEVEL_ZERO_V2 = '1'
$env:SYCL_CACHE_PERSISTENT = '1'
$env:SYCL_CACHE_DIR = Join-Path $LabDir 'comfyui-cuda-compat\sycl_cache'
New-Item -ItemType Directory -Force -Path $env:SYCL_CACHE_DIR | Out-Null

& $PythonExe $ScriptPath @ScriptArgs
exit $LASTEXITCODE
