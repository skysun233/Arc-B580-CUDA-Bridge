param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$ScriptPath,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ScriptArgs,

    [ValidateSet('general', 'llm-train', 'image', 'video-h3')]
    [string]$Preset = 'general',

    [string]$PythonExe = 'F:\MiniMax-H3-XPU\ComfyUI\.venv\Scripts\python.exe',

    [switch]$Quiet,
    [switch]$NoThirdPartyShims
)

$ErrorActionPreference = 'Stop'
$CompatDir = $PSScriptRoot
$LabDir = Split-Path -Parent $CompatDir

if (!(Test-Path -LiteralPath $PythonExe)) {
    throw "Python interpreter not found: $PythonExe"
}
if (!(Test-Path -LiteralPath $ScriptPath)) {
    throw "Target script not found: $ScriptPath"
}

$CacheDir = Join-Path $LabDir 'comfyui-cuda-compat\sycl_cache'
if (!(Test-Path -LiteralPath $CacheDir)) {
    $CacheDir = Join-Path $CompatDir 'sycl_cache'
    New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
}

$env:ARC_B580_COMPAT = '1'
$env:ARC_B580_COMPAT_QUIET = if ($Quiet) { '1' } else { '0' }
$env:ARC_B580_NO_THIRD_PARTY_SHIMS = if ($NoThirdPartyShims) { '1' } else { '0' }
$env:SYCL_CACHE_PERSISTENT = '1'
$env:SYCL_CACHE_DIR = $CacheDir

if ($Preset -eq 'video-h3') {
    $env:UR_LOADER_USE_LEVEL_ZERO_V2 = '0'
} else {
    $env:UR_LOADER_USE_LEVEL_ZERO_V2 = '1'
}

if ($Preset -eq 'llm-train') {
    $env:IPEX_XPU_ONEDNN_LAYOUT = '1'
}

$env:PYTHONPATH = if ($env:PYTHONPATH) {
    "$CompatDir;$($env:PYTHONPATH)"
} else {
    $CompatDir
}

Write-Host "[run_cuda_ai_on_b580] Preset=$Preset L0_V2=$($env:UR_LOADER_USE_LEVEL_ZERO_V2) Python=$PythonExe"
& $PythonExe $ScriptPath @ScriptArgs
exit $LASTEXITCODE
