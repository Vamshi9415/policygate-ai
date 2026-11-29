<#
.SYNOPSIS
  Starts the DocRAG MCP service (Streamable HTTP) in the foreground.
.EXAMPLE
  .\scripts\start_docrag.ps1
  .\scripts\start_docrag.ps1 -Port 8001 -Reload
#>
param(
    [string]$BindHost,
    [int]$Port,
    [switch]$Reload
)

. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot
$envValues = Read-DotEnv

if (-not $BindHost) { $BindHost = Get-Setting $envValues 'DOCRAG_HOST' '127.0.0.1' }
if (-not $Port) { $Port = [int](Get-Setting $envValues 'DOCRAG_PORT' '8001') }

if (Test-PortInUse $Port) {
    Write-Host "ERROR: port $Port is already in use. Is DocRAG already running?" -ForegroundColor Red
    exit 1
}

$python = Get-Python 'docrag'
$env:PYTHONIOENCODING = 'utf-8'
$env:TF_ENABLE_ONEDNN_OPTS = '0'

$arguments = @('-m', 'mcp_server', '--transport', 'streamable-http', '--host', $BindHost, '--port', "$Port")
if ($Reload) { $arguments += '--reload' }

Write-Host "Starting DocRAG MCP on http://${BindHost}:$Port/mcp  (Ctrl+C to stop)" -ForegroundColor Cyan
Write-Host "The first start downloads the embedding and reranker models; this can take a few minutes."
Push-Location (Join-Path $root 'docrag')
try {
    & $python @arguments
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
