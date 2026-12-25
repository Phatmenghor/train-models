<#  Shadow AI Studio control script (Windows). Usage: .\scripts\shadow.ps1 <command>
    Nothing here deletes models, datasets, checkpoints or outputs.  #>
param(
    [Parameter(Mandatory)]
    [ValidateSet('setup','start','stop','restart','rebuild','health','test','backup','restore','clean','logs','cli','ui')]
    [string]$Command,
    [Parameter(ValueFromRemainingArguments)][string[]]$Rest,
    [switch]$Gpu
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$profileName = if ($Gpu) { 'gpu' } else { 'cpu' }
$worker = if ($Gpu) { 'worker-gpu' } else { 'worker' }
$port = if ($env:SHADOW_PORT) { $env:SHADOW_PORT } else { '8600' }

function Invoke-Compose { docker compose --profile $profileName @args; if ($LASTEXITCODE) { exit $LASTEXITCODE } }

switch ($Command) {
    'setup'   { New-Item -ItemType Directory -Force data | Out-Null
                if (-not (Test-Path .env)) { Copy-Item .env.example .env }
                Invoke-Compose build }
    'start'   { Invoke-Compose up -d }
    'stop'    { Invoke-Compose down }
    'restart' { Invoke-Compose down; Invoke-Compose up -d }
    'rebuild' { Invoke-Compose build --no-cache }
    'health'  { Invoke-Compose ps; Invoke-RestMethod "http://127.0.0.1:$port/health" }
    'test'    { docker compose --profile test run --rm test; exit $LASTEXITCODE }
    'logs'    { Invoke-Compose logs --tail 200 @Rest }
    'cli'     { Invoke-Compose exec $worker python -m shadow.cli @Rest }
    'backup'  { $name = "shadow-backup-$(Get-Date -Format yyyyMMdd-HHmmss)"
                New-Item -ItemType Directory -Force backups | Out-Null
                Invoke-Compose exec -T $worker python -m shadow.cli backup "/data/backups/$name.zip"
                Write-Output "Saved data\backups\$name.zip (database, datasets, checkpoints, reports)" }
    'restore' { if (-not $Rest) { throw 'Give the backup file name inside data\backups' }
                Invoke-Compose stop $worker
                Invoke-Compose run --rm $worker python -m shadow.cli restore "/data/backups/$($Rest[0])"
                Invoke-Compose up -d }
    'clean'   { docker image prune -f --filter label=com.docker.compose.project=shadow-ai-studio }
    'ui'      { if (-not (Test-Path .venv)) { py -3 -m venv .venv
                    .\.venv\Scripts\python -m pip install -r requirements\desktop.txt }
                .\.venv\Scripts\python -m desktop }
}
