<#
.SYNOPSIS
  Validates configuration, then starts DocRAG, the backend, and (optionally)
  the frontend, waiting for each to become ready.
.DESCRIPTION
  Services run in the background with output in .run\*.log. The script stays
  attached: press Ctrl+C to stop everything it started. Use -Detach to leave
  the services running and return immediately (stop them with stop_all.ps1).
.EXAMPLE
  .\scripts\start_all.ps1
  .\scripts\start_all.ps1 -Frontend
  .\scripts\start_all.ps1 -Frontend -Detach
#>
param(
    [switch]$Frontend,
    [switch]$Detach,
    [int]$DocRagTimeoutSeconds = 900,
    [int]$BackendTimeoutSeconds = 180
)

. (Join-Path $PSScriptRoot '_common.ps1')
$root = Get-ProjectRoot
$runDir = Join-Path $root '.run'
New-Item -ItemType Directory -Force $runDir | Out-Null

function Fail([string]$Message) {
    Write-Host "ERROR: $Message" -ForegroundColor Red
    exit 1
}

# ── 1. Validate configuration ──────────────────────────────────────
Write-Host '[1/5] Validating configuration' -ForegroundColor Cyan
if (-not (Test-Path (Join-Path $root '.env'))) {
    Fail "No .env found in $root. Copy .env.example to .env and fill it in."
}
$cfg = Read-DotEnv
$problems = @()

if (-not ((Get-Setting $cfg 'GEMINI_API_KEY') -or (Get-Setting $cfg 'GEMINI_API_KEYS') -or (Get-Setting $cfg 'GEMINI_API_KEY_1'))) {
    $problems += 'No Gemini key: set GEMINI_API_KEY, GEMINI_API_KEYS or GEMINI_API_KEY_1.'
}
foreach ($name in 'MONGO_USER', 'MONGO_PASS', 'MONGO_HOST_URI', 'MONGO_DB_NAME', 'MONGO_APP_NAME') {
    if (-not (Get-Setting $cfg $name)) { $problems += "$name is not set." }
}
$authDisabled = (Get-Setting $cfg 'BACKEND_AUTH_DISABLED' 'false') -in 'true', '1', 'yes', 'on'
if (-not $authDisabled -and -not ((Get-Setting $cfg 'BACKEND_API_KEY') -or (Get-Setting $cfg 'BACKEND_API_KEYS'))) {
    $problems += 'BACKEND_API_KEY is not set (or set BACKEND_AUTH_DISABLED=true for local development).'
}

$docragEnabled = (Get-Setting $cfg 'DOCRAG_ENABLED' 'true') -in 'true', '1', 'yes', 'on'
$docragHost = Get-Setting $cfg 'DOCRAG_HOST' '127.0.0.1'
$docragPort = [int](Get-Setting $cfg 'DOCRAG_PORT' '8001')
$docragUrl = Get-Setting $cfg 'DOCRAG_MCP_URL' "http://${docragHost}:$docragPort/mcp"
$backendHost = Get-Setting $cfg 'BACKEND_HOST' '127.0.0.1'
$backendPort = [int](Get-Setting $cfg 'BACKEND_PORT' '8000')

if ($docragEnabled) {
    try {
        $uri = [Uri]$docragUrl
        if ($uri.Scheme -notin 'http', 'https' -or -not $uri.AbsolutePath.TrimEnd('/').EndsWith('/mcp')) {
            $problems += 'DOCRAG_MCP_URL must be an http(s) URL ending in /mcp.'
        } elseif ($uri.Port -ne $docragPort) {
            $problems += "DOCRAG_MCP_URL uses port $($uri.Port) but DOCRAG_PORT is $docragPort."
        }
    } catch { $problems += 'DOCRAG_MCP_URL is not a valid URL.' }
    if (-not (Get-Setting $cfg 'DOCRAG_MCP_TOKEN') -and $docragHost -notin '127.0.0.1', 'localhost', '::1') {
        $problems += 'DOCRAG_MCP_TOKEN is required when DocRAG binds to a non-loopback address.'
    }
}
if ($authDisabled) {
    Write-Host '  WARNING: BACKEND_AUTH_DISABLED=true - the API is unauthenticated.' -ForegroundColor Yellow
}
if ($docragEnabled -and -not (Get-Setting $cfg 'DOCRAG_MCP_TOKEN')) {
    Write-Host '  WARNING: DOCRAG_MCP_TOKEN is empty - DocRAG accepts unauthenticated local requests.' -ForegroundColor Yellow
}

try { $backendPython = Get-Python 'backend'; $docragPython = Get-Python 'docrag' } catch { $problems += $_.Exception.Message }
if ($Frontend) {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { $problems += 'npm was not found (needed for -Frontend).' }
    elseif (-not (Test-Path (Join-Path $root 'frontend\node_modules'))) {
        $problems += 'frontend\node_modules is missing. Run: cd frontend; npm ci'
    }
}
$ports = @(@{ Name = 'backend'; Port = $backendPort })
if ($docragEnabled) { $ports += @{ Name = 'DocRAG'; Port = $docragPort } }
if ($Frontend) { $ports += @{ Name = 'frontend'; Port = 5173 } }
foreach ($p in $ports) {
    if (Test-PortInUse $p.Port) { $problems += "Port $($p.Port) ($($p.Name)) is already in use. Run scripts\stop_all.ps1 or free the port." }
}

if ($problems.Count) {
    $problems | ForEach-Object { Write-Host "  - $_" -ForegroundColor Red }
    Fail 'Configuration is not valid; nothing was started.'
}
Write-Host '  Configuration OK.' -ForegroundColor Green

# ── Process management ─────────────────────────────────────────────
$started = @()
$env:PYTHONIOENCODING = 'utf-8'
$env:TF_ENABLE_ONEDNN_OPTS = '0'

function Start-Service2([string]$Name, [string]$File, [string[]]$Arguments, [string]$WorkDir) {
    $out = Join-Path $runDir "$Name.log"
    $err = Join-Path $runDir "$Name.err.log"
    $process = Start-Process -FilePath $File -ArgumentList $Arguments -WorkingDirectory $WorkDir `
        -RedirectStandardOutput $out -RedirectStandardError $err -WindowStyle Hidden -PassThru
    Set-Content -Path (Join-Path $runDir "$Name.pid") -Value $process.Id
    $script:started += @{ Name = $Name; Process = $process; Log = $err }
    return $process
}

function Stop-Started {
    foreach ($svc in $script:started) {
        if ($svc.Process -and -not $svc.Process.HasExited) {
            # /T also stops child processes (uvicorn workers, the stdio MCP server, node).
            & taskkill /PID $svc.Process.Id /T /F 2>$null | Out-Null
            Write-Host "  stopped $($svc.Name)"
        }
        Remove-Item (Join-Path $runDir "$($svc.Name).pid") -ErrorAction SilentlyContinue
    }
}

try {
    # ── 2-3. DocRAG ────────────────────────────────────────────────
    if ($docragEnabled) {
        Write-Host '[2/5] Starting DocRAG MCP' -ForegroundColor Cyan
        $p = Start-Service2 'docrag' $docragPython @('-m', 'mcp_server', '--transport', 'streamable-http', '--host', $docragHost, '--port', "$docragPort") (Join-Path $root 'docrag')
        Write-Host '[3/5] Waiting for DocRAG (first run downloads models - can take several minutes)' -ForegroundColor Cyan
        Wait-Service 'DocRAG' "http://${docragHost}:$docragPort/health" $p $DocRagTimeoutSeconds
        Write-Host '  DocRAG is ready.' -ForegroundColor Green
    } else {
        Write-Host '[2/5] DocRAG disabled (DOCRAG_ENABLED=false) - skipping' -ForegroundColor Yellow
        Write-Host '[3/5] (skipped)'
    }

    # ── 4. Backend ─────────────────────────────────────────────────
    Write-Host '[4/5] Starting Guarded AI Agent backend' -ForegroundColor Cyan
    $p = Start-Service2 'backend' $backendPython @('-m', 'uvicorn', 'backend.app:app', '--host', $backendHost, '--port', "$backendPort") $root
    Wait-Service 'Backend' "http://${backendHost}:$backendPort/api/health" $p $BackendTimeoutSeconds
    $health = Invoke-RestMethod -Uri "http://${backendHost}:$backendPort/api/health" -TimeoutSec 10
    $providers = ($health.mcp_providers.PSObject.Properties | ForEach-Object { "$($_.Name)=$(if ($_.Value) { 'up' } else { 'DOWN' })" }) -join ', '
    Write-Host "  Backend is ready: status=$($health.status), tools=$($health.tools), providers: $providers" -ForegroundColor Green
    if ($health.status -ne 'ok') { Write-Host '  WARNING: backend reports a degraded state (an MCP provider is down).' -ForegroundColor Yellow }

    # ── 5. Frontend ────────────────────────────────────────────────
    if ($Frontend) {
        Write-Host '[5/5] Starting frontend (Vite dev server)' -ForegroundColor Cyan
        $p = Start-Service2 'frontend' 'cmd.exe' @('/c', 'npm', 'run', 'dev', '--', '--host', '127.0.0.1', '--port', '5173', '--strictPort') (Join-Path $root 'frontend')
        Wait-Service 'Frontend' 'http://127.0.0.1:5173/' $p 120
        Write-Host '  Frontend is ready.' -ForegroundColor Green
    } else {
        Write-Host '[5/5] Frontend not requested (use -Frontend, or: cd frontend; npm run dev)'
    }
} catch {
    Write-Host "ERROR: $($_.Exception.Message)" -ForegroundColor Red
    if ($started.Count) { Show-LogTail $started[-1].Log }
    Write-Host 'Stopping services started by this script...' -ForegroundColor Yellow
    Stop-Started
    exit 1
}

Write-Host ''
Write-Host 'Service URLs' -ForegroundColor Cyan
if ($docragEnabled) {
    Write-Host "  DocRAG MCP : $docragUrl   (health: http://${docragHost}:$docragPort/health)"
}
Write-Host "  Backend API: http://${backendHost}:$backendPort   (docs: /docs, health: /api/health)"
if ($Frontend) { Write-Host '  Frontend   : http://127.0.0.1:5173' }
Write-Host "  Logs       : $runDir"
Write-Host ''

if ($Detach) {
    Write-Host 'Services left running. Stop them with: .\scripts\stop_all.ps1'
    exit 0
}

Write-Host 'Press Ctrl+C to stop all services.' -ForegroundColor Cyan
try {
    while ($true) {
        Start-Sleep -Seconds 3
        foreach ($svc in $started) {
            if ($svc.Process.HasExited) {
                Write-Host "ERROR: $($svc.Name) exited unexpectedly (exit code $($svc.Process.ExitCode))." -ForegroundColor Red
                Show-LogTail $svc.Log
                throw 'service exited'
            }
        }
    }
} catch {
    # fall through to cleanup
} finally {
    Write-Host 'Stopping services...' -ForegroundColor Yellow
    Stop-Started
}
