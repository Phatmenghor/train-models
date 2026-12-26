param([string]$OnnxWheel)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$dockerArgs = @("run","--rm","--network","none","--gpus","all","-e","HF_HUB_OFFLINE=1",
    "-v","${root}/data/models:/data/models:ro","-v","${root}/scripts/gpu:/app/scripts/gpu:ro")
$command = "python -m scripts.gpu.verify_worker"
if ($OnnxWheel) {
    $file = Get-Item -LiteralPath $OnnxWheel
    if ((Get-FileHash -LiteralPath $file.FullName).Hash -ne "4f2d1f720685d729b5258ec1b36dee1de381b8898189908c98cbeecdb2f2b5c2") {
        throw "Expected PyPI onnxruntime-gpu 1.23.2 Linux x86_64 cp312 wheel."
    }
    $dockerArgs += @("-v","$($file.FullName):/wheels/$($file.Name):ro")
    $command = "pip install --no-index --no-deps --target /tmp/ort /wheels/*.whl && PYTHONPATH=/tmp/ort $command"
}
docker @dockerArgs shadow-ai-studio:gpu sh -c $command
exit $LASTEXITCODE
