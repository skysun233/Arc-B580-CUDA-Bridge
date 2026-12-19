param([string]$Tools = $env:ARC_V7_TOOLCHAINS, [string]$Only = 'all')
$ErrorActionPreference='Stop'
if (!$Tools) {throw 'Use -Tools <directory containing zig-0.14.1 and level-zero-1.22.5>'}
$zig=Join-Path $Tools 'zig-0.14.1\zig.exe'
$inc=Join-Path $Tools 'level-zero-1.22.5\include'
$env:ZIG_GLOBAL_CACHE_DIR="$PSScriptRoot\.zig-global"
$env:ZIG_LOCAL_CACHE_DIR="$PSScriptRoot\.zig-local"
$out=Join-Path $PSScriptRoot 'out'
$null=New-Item -ItemType Directory -Path $out -Force
$env:TEMP=$env:TMP=$out
Push-Location "$PSScriptRoot\src"
try{
 if($Only -in 'all','base'){
   & $zig build-obj -target spirv64-opencl -mcpu=generic+v1_2+int64+int16+int8 -O ReleaseFast "-femit-bin=$out\kernels_v7.spv" kernels_v7.zig
   if($LASTEXITCODE){throw "SPIR-V build failed"}
 }
 $names=[ordered]@{'test_v7_cuda_c'='test_v7.exe';'cublaslt_v7'='cublasLt64_12.dll';'cublas_v7'='cublas64_12.dll';'bridge_v7'='nvcuda.dll';'cudart_v7'='cudart64_12.dll'}
 foreach($key in $names.Keys){
   if($Only -ne 'all' -and $Only -ne $key -and !($Only -eq 'base' -and $key -in 'test_v7_cuda_c','cublaslt_v7')){continue}
   $name=$names[$key]
   Write-Host "Building $name"
   if($key -eq 'bridge_v7'){
     $clBytes=foreach($source in 'gr_q4.cl','mmvq_q8.cl','gdn_q4.cl','router_q4.cl','expert_q4.cl','moe_q4.cl','post_q4.cl','qsa_q4.cl','commit_q4.cl','pf.cl'){
       [IO.File]::ReadAllBytes("$PSScriptRoot\src\$source")
       10
     }
     Set-Content -LiteralPath "$out\gr_source.h" -Encoding ascii -Value ('static const char gr_source[] = {'+($clBytes -join ',')+',0};')
   }
   $flags=@('-target','x86_64-windows-gnu','-O3','-Wall','-Wextra','-Werror','-I',$inc,'-I',$out)
   if($name.EndsWith('.dll')){$flags+='-shared'}
   & $zig cc @flags "$key.c" -o "$out\$name"
   if($LASTEXITCODE){throw "Build failed for $name"}
 }
}finally{Pop-Location}
