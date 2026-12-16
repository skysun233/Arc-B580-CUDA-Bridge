param(
    [string]$OutDir = (Join-Path $PSScriptRoot 'dropin_cuda12')
)

$ErrorActionPreference = 'Stop'
$SrcDir = $PSScriptRoot
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$copies = @(
    @{ Src = 'kernels_v6.spv';      Dst = 'kernels_v6.spv' },
    @{ Src = 'arc_cuda_v6.dll';     Dst = 'arc_cuda_v6.dll' },
    @{ Src = 'arc_cuda_v6.dll';     Dst = 'nvcuda.dll' },
    @{ Src = 'arc_cudart_v6.dll';   Dst = 'cudart64_12.dll' },
    @{ Src = 'arc_cublas_v6.dll';   Dst = 'arc_cublas_v6.dll' },
    @{ Src = 'arc_cublas_v6.dll';   Dst = 'cublas64_12.dll' },
    @{ Src = 'arc_cublaslt_v6.dll'; Dst = 'cublasLt64_12.dll' }
)

foreach ($item in $copies) {
    $srcPath = Join-Path $SrcDir $item.Src
    $dstPath = Join-Path $OutDir $item.Dst
    if (!(Test-Path -LiteralPath $srcPath)) { throw "Missing built binary: $srcPath" }
    Copy-Item -LiteralPath $srcPath -Destination $dstPath -Force
}

Write-Host "[make_dropin_aliases] Created CUDA 12 drop-in folder: $OutDir"
Get-ChildItem -LiteralPath $OutDir | Select-Object Name, Length | Format-Table -AutoSize
