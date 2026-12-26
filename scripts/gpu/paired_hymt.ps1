param([switch]$Extended, [switch]$RetryTruncated)
# Use the installed local CUDA server without publishing ports or attaching a bridge.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$model = Join-Path $root 'data/models/mt-hymt2-1.8b-gguf/6c541cd9ceb0/Hy-MT2-1.8B-Q4_K_M.gguf'
if ((Get-FileHash -LiteralPath $model).Hash -ne 'dc5f44fcf1fa496ee7ad725982c0c8c553a4de00259b53af84c4b89fb0c06699') {
    throw "Expected the benchmark's original Hy-MT2 Q4_K_M model."
}
$image = 'sha256:2a259d5e4682684d7ca91d40fe603a93c017633c55d8c77ece2e41c8a16cb331'
$ctx = if ($RetryTruncated) { 2048 } else { 1024 }
$server = docker run --pull never --rm -d --network none --gpus all -v "${model}:/model.gguf:ro" $image -m /model.gguf --ctx-size $ctx --parallel 1 --n-gpu-layers 99 --host 127.0.0.1 --port 9182
if ($LASTEXITCODE -ne 0) { throw "The local CUDA llama-server image or GPU is unavailable." }
try {
    $ready = $false
    for ($i=0; $i -lt 90; $i++) {
        $health = docker exec $server curl -sS http://127.0.0.1:9182/health
        if ($LASTEXITCODE -eq 0 -and ($health | ConvertFrom-Json).status -eq "ok") {
            $ready = $true
            break
        }
        Start-Sleep -Seconds 2
    }
    if (-not $ready) { throw "The isolated llama-server did not become ready." }
    $budget = [int]$Extended.IsPresent
    docker run --pull never --rm --network "container:$server" -e "EXTENDED=$budget" -e "RETRY_TRUNCATED=$([int]$RetryTruncated.IsPresent)" -e SHADOW_DB=/tmp/offline.db -e HF_HUB_OFFLINE=1 -v "${root}/shadow:/app/shadow:ro" -v "${root}/scripts:/app/scripts:ro" -v "${root}/reports/recovery:/app/reports/recovery" -v "${root}/data:/data:ro" shadow-ai-studio:training python -m scripts.gpu.paired_hymt
    if ($LASTEXITCODE -ne 0) { throw "Benchmark interrupted. Run again to resume completed batches." }
} finally {
    docker stop -t 5 $server | Out-Null
}
