$ErrorActionPreference = 'Stop'
$BaseDir = $PSScriptRoot
$LabDir = Split-Path -Parent $BaseDir
$ZigExe = Join-Path $LabDir 'toolchains\zig-0.14.1\zig.exe'
$L0Inc = Join-Path $LabDir 'toolchains\level-zero-1.22.5\include'

if (!(Test-Path -LiteralPath $ZigExe)) { throw "Missing zig.exe: $ZigExe" }
if (!(Test-Path -LiteralPath (Join-Path $L0Inc 'ze_api.h'))) { throw "Missing ze_api.h in $L0Inc" }

$SpvOut = Join-Path $BaseDir 'kernels_v6.spv'
Write-Host "[build_v6] Compiling kernels_v6.zig -> $SpvOut..."
& $ZigExe build-obj -target spirv64-opencl -mcpu=generic+v1_2+int64+int16+int8 -O ReleaseFast "-femit-bin=$SpvOut" (Join-Path $BaseDir 'kernels_v6.zig')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$spvBytes = [System.IO.File]::ReadAllBytes($SpvOut)
$spvMagic = [BitConverter]::ToUInt32($spvBytes, 0)
if ($spvMagic -ne 0x07230203) { throw ("Invalid SPIR-V magic: 0x{0:X8}" -f $spvMagic) }

$ccFlags = @('-target', 'x86_64-windows-gnu', '-O3', '-Wall', '-Wextra', '-Werror')

$DllSpecs = @(
    @{ Src = 'bridge_v6.c';   Out = 'arc_cuda_v6.dll';     Inc = $L0Inc },
    @{ Src = 'cudart_v6.c';   Out = 'arc_cudart_v6.dll';   Inc = $null },
    @{ Src = 'cublas_v6.c';   Out = 'arc_cublas_v6.dll';   Inc = $null },
    @{ Src = 'cublaslt_v6.c'; Out = 'arc_cublaslt_v6.dll'; Inc = $null }
)

foreach ($spec in $DllSpecs) {
    $srcPath = Join-Path $BaseDir $spec.Src
    $outPath = Join-Path $BaseDir $spec.Out
    Write-Host "[build_v6] Building $outPath..."
    $args = $ccFlags + @('-shared')
    if ($spec.Inc) { $args += @('-I', $spec.Inc) }
    $args += @($srcPath, '-o', $outPath)
    & $ZigExe cc @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$TestExe = Join-Path $BaseDir 'test_v6_cuda_c.exe'
Write-Host "[build_v6] Building $TestExe..."
& $ZigExe cc @ccFlags (Join-Path $BaseDir 'test_v6_cuda_c.c') -o $TestExe -lm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[build_v6] Artifacts & SHA-256:"
foreach ($name in @('kernels_v6.spv', 'arc_cuda_v6.dll', 'arc_cudart_v6.dll', 'arc_cublas_v6.dll', 'arc_cublaslt_v6.dll', 'test_v6_cuda_c.exe')) {
    $p = Join-Path $BaseDir $name
    $it = Get-Item -LiteralPath $p
    $h = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash
    Write-Host ("  {0,-22} {1,9} bytes  SHA256={2}" -f $it.Name, $it.Length, $h)
}
