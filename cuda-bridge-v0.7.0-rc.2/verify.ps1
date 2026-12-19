$ErrorActionPreference = 'Stop'
$env:ARC_CUDA_DISABLE_CACHE = '1'
$env:TMP=$env:TEMP="$PSScriptRoot\out"
Push-Location "$PSScriptRoot\out"
try {
    $env:OPENBLAS_NUM_THREADS='1'
    foreach($test in 'ptx.py','ptx.py --runtime','ptx.py --fatbin','mixed.py','events.py','input_graph.py','gr.py','mmvq.py','gdn.py','router.py','expert.py','moe.py','qsa.py','prefill.py','pf_records.py','pf_rec.py','pf_expert.py','xmx.py'){
        $pieces=$test.Split(' ')
        $argv=@($pieces | Select-Object -Skip 1)
        & python.exe -B "$PSScriptRoot\tests\$($pieces[0])" @argv
        if($LASTEXITCODE){throw "$test failed"}
    }
    & .\test_v7.exe
    if($LASTEXITCODE){throw "Native bridge regression failed"}
} finally {Pop-Location}
