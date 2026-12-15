$ErrorActionPreference = 'Stop'
$BaseDir = $PSScriptRoot
$LabDir = Split-Path -Parent $BaseDir
$ZigExe = Join-Path $LabDir 'toolchains\zig-0.14.1\zig.exe'
$L0Inc = Join-Path $LabDir 'toolchains\level-zero-1.22.5\include'

if (!(Test-Path -LiteralPath $ZigExe)) { throw "Missing zig.exe: $ZigExe" }
if (!(Test-Path -LiteralPath (Join-Path $L0Inc 'ze_api.h'))) { throw "Missing ze_api.h in $L0Inc" }

$SpvOut = Join-Path $BaseDir 'kernels_v5.spv'
Write-Host "[build_v5] Compiling kernels_v5.zig -> $SpvOut..."
& $ZigExe build-obj -target spirv64-opencl -mcpu=generic+v1_2+int64 -O ReleaseFast "-femit-bin=$SpvOut" (Join-Path $BaseDir 'kernels_v5.zig')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$spvBytes = [System.IO.File]::ReadAllBytes($SpvOut)
$spvMagic = [BitConverter]::ToUInt32($spvBytes, 0)
if ($spvMagic -ne 0x07230203) { throw ("Invalid SPIR-V magic: 0x{0:X8}" -f $spvMagic) }

$ccFlags = @('-target', 'x86_64-windows-gnu', '-O3', '-Wall', '-Wextra', '-Werror')

$DllSpecs = @(
    @{ Src = 'bridge_v5.c'; Out = 'arc_cuda_v5.dll'; Inc = $L0Inc },
    @{ Src = 'cudart_v5.c'; Out = 'arc_cudart_v5.dll'; Inc = $null },
    @{ Src = 'cublas_v5.c'; Out = 'arc_cublas_v5.dll'; Inc = $null }
)

foreach ($spec in $DllSpecs) {
    $srcPath = Join-Path $BaseDir $spec.Src
    $outPath = Join-Path $BaseDir $spec.Out
    Write-Host "[build_v5] Building $outPath..."
    $args = $ccFlags + @('-shared')
    if ($spec.Inc) { $args += @('-I', $spec.Inc) }
    $args += @($srcPath, '-o', $outPath)
    & $ZigExe cc @args
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$TestExe = Join-Path $BaseDir 'test_v5_cuda_c.exe'
Write-Host "[build_v5] Building $TestExe..."
& $ZigExe cc @ccFlags (Join-Path $BaseDir 'test_v5_cuda_c.c') -o $TestExe -lm
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[build_v5] Artifacts & SHA-256:"
foreach ($name in @('kernels_v5.spv', 'arc_cuda_v5.dll', 'arc_cudart_v5.dll', 'arc_cublas_v5.dll', 'test_v5_cuda_c.exe')) {
    $p = Join-Path $BaseDir $name
    $it = Get-Item -LiteralPath $p
    $h = (Get-FileHash -LiteralPath $p -Algorithm SHA256).Hash
    Write-Host ("  {0,-20} {1,9} bytes  SHA256={2}" -f $it.Name, $it.Length, $h)
}
