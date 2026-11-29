<#
.SYNOPSIS
  Starts the Guarded AI Agent backend (FastAPI) in the foreground.
.DESCRIPTION
  DocRAG should already be running (scripts\start_docrag.ps1) unless
  DOCRAG_REQUIRED=false or DOCRAG_ENABLED=false.
.EXAMPLE
  .\scripts\start_backend.ps1
  .\scripts\start_backend.ps1 -Reload
#>
param(
    [string]$BindHost,
    [int]$Port,
    [switch]$Reload
)

. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot
$envValues = Read-DotEnv

if (-not $BindHost) { $BindHost = Get-Setting $envValues 'BACKEND_HOST' '127.0.0.1' }
if (-not $Port) { $Port = [int](Get-Setting $envValues 'BACKEND_PORT' '8000') }

if (Test-PortInUse $Port) {
    Write-Host "ERROR: port $Port is already in use. Is the backend already running?" -ForegroundColor Red
    exit 1
}

$python = Get-Python 'backend'
$env:PYTHONIOENCODING = 'utf-8'

$arguments = @('-m', 'uvicorn', 'backend.app:app', '--host', $BindHost, '--port', "$Port")
if ($Reload) { $arguments += @('--reload', '--reload-dir', 'backend') }

Write-Host "Starting Guarded AI Agent backend on http://${BindHost}:$Port  (Ctrl+C to stop)" -ForegroundColor Cyan
Push-Location $root
try {
    & $python @arguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
