# Build an isolated configuration for an existing, trusted Strata 0.1.77 Q4-lite installation.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Config,
    [Parameter(Mandatory)][string]$CudaExe,
    [Parameter(Mandatory)][string]$Destination,
    [ValidateRange(1024,65535)][int]$Port=18196
)
$ErrorActionPreference='Stop'
$cfg=Get-Content -LiteralPath $Config -Raw -Encoding utf8 |ConvertFrom-Json
$hash='BDC1A1794824AD647A1B9DD304E0F96F636903BB4D825B30020C4A6FE778BF0F'
if((Get-FileHash -LiteralPath $CudaExe).Hash -ne $hash){throw 'Unexpected engine binary. This profile supports the tested build only.'}
if($cfg.arch -ne 'qwen4exp_q4_lite' -or !$cfg.args -or !$cfg.tokenizer){throw 'Expected a Q4-lite config with an existing pack and tokenizer.'}
$argv=@()
foreach($key in '--pack','--native','--native-dense-gguf','--ple-gguf','--expert-profile'){
    $j=[array]::IndexOf($cfg.args,$key)
    if($j -lt 0 -or $j+1 -ge $cfg.args.Count){throw "Missing $key"}
    $file=$cfg.args[$j+1]
    if(![IO.Path]::IsPathFullyQualified($file) -or !(Test-Path -LiteralPath $file)){throw "Expected absolute path for $key"}
    $argv+=@($key,$file)
}
if(!(Test-Path -LiteralPath $cfg.tokenizer)){throw 'Missing tokenizer'}
$argv+=@('--expert-cache','2120','--kv-grow','--prefill','256','--vram-reserve-mib','3072',
         '--kv','int8','--spec','3','--max-context','131072','--expert-cache-per-layer',
         '--host-core','last','--aux-cpus','auto','--lookup-max-t','4','--adapt-every','0',
         '--short-read','131072','--pcie-frac','0.60')
$files=@('nvcuda.dll','cudart64_12.dll','cublas64_12.dll','cublasLt64_12.dll','kernels_v7.spv')
foreach($name in $files){
    if(!(Test-Path -LiteralPath "$PSScriptRoot\out\$name" -PathType Leaf)){throw "Build first. Missing $name"}
}
if(Test-Path -LiteralPath $Destination){throw 'Choose a new directory. Existing paths are never replaced.'}
$root=(New-Item -ItemType Directory -Path $Destination).FullName
$bin=(New-Item -ItemType Directory -Path "$root\bin").FullName
Copy-Item -LiteralPath $CudaExe -Destination "$bin\strata.exe"
foreach($name in $files){Copy-Item -LiteralPath "$PSScriptRoot\out\$name" -Destination $bin}
$result=[ordered]@{
    exe="$bin\strata.exe"; args=$argv; cwd=$cfg.cwd; tokenizer=$cfg.tokenizer; model_name=$cfg.model_name
    arch=$cfg.arch; backend='cuda'; log="$root\engine.log"; lib_dirs=@($bin)
    host='127.0.0.1'; port=$Port; drafting='off'
    env=@{STRATA_RAM_KEEP_GIB='8';ARC_CUDA_DISABLE_CACHE='1';STRATA_PREFILL_RING='16';STRATA_PREFILL_MMQ='0'
        STRATA_PF_FUSED='0';STRATA_STAGER_RING='8';STRATA_SH_STREAM='0';STRATA_SIDE_MIXER='0'
        STRATA_DF_BRANCH='0';STRATA_HC_Q8_TC='0';STRATA_HC_Q8_BF16TC='0';STRATA_TSUM='0'
        STRATA_GR_Q8_PFS='0';STRATA_ADAPT_ASYNC='0'}
}
$result|ConvertTo-Json -Depth 8|Set-Content -LiteralPath "$root\config.json" -Encoding utf8NoBOM
Write-Output "strata serve --config `"$root\config.json`" --host 127.0.0.1 --port $Port"
