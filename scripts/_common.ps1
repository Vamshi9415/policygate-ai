# Shared helpers for the start scripts. Dot-sourced; not run directly.

$ErrorActionPreference = 'Stop'
$script:ProjectRoot = Split-Path -Parent $PSScriptRoot

function Get-ProjectRoot { $script:ProjectRoot }

# Reads KEY=VALUE pairs from the project .env. Values are returned to the
# caller but never printed by these scripts.
function Read-DotEnv {
    $path = Join-Path $script:ProjectRoot '.env'
    $values = @{}
    if (-not (Test-Path $path)) { return $values }
    foreach ($line in Get-Content $path -Encoding UTF8) {
        if ($line -match '^\s*#' -or $line -notmatch '^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$') { continue }
        $value = $Matches[2].Trim()
        if ($value.Length -ge 2 -and (($value[0] -eq '"' -and $value[-1] -eq '"') -or ($value[0] -eq "'" -and $value[-1] -eq "'"))) {
            $value = $value.Substring(1, $value.Length - 2)
        }
        $values[$Matches[1]] = $value
    }
    return $values
}

function Get-Setting([hashtable]$Env, [string]$Name, [string]$Default = '') {
    $fromProcess = [Environment]::GetEnvironmentVariable($Name)
    if ($fromProcess) { return $fromProcess }
    if ($Env.ContainsKey($Name) -and $Env[$Name]) { return $Env[$Name] }
    return $Default
}

# Prefers a service-specific virtualenv, then a project one, then PATH.
function Get-Python([string]$Service) {
    $candidates = @(
        (Join-Path $script:ProjectRoot "$Service\.venv\Scripts\python.exe"),
        (Join-Path $script:ProjectRoot '.venv\Scripts\python.exe')
    )
    foreach ($candidate in $candidates) { if (Test-Path $candidate) { return $candidate } }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if (-not $cmd) { throw 'Python was not found. Install Python 3.10+ or create a .venv (see README).' }
    return $cmd.Source
}

function Test-PortInUse([int]$Port) {
    [bool](Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
}

function Test-Http([string]$Url) {
    try {
        $r = Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 4
        return $r.StatusCode -eq 200
    } catch { return $false }
}

# Polls $Url until it answers 200, the process exits, or the timeout passes.
function Wait-Service([string]$Name, [string]$Url, [System.Diagnostics.Process]$Process, [int]$TimeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process -and $Process.HasExited) {
            throw "$Name exited during startup (exit code $($Process.ExitCode))."
        }
        if (Test-Http $Url) { return }
        Start-Sleep -Seconds 2
    }
    throw "$Name did not become ready within $TimeoutSeconds seconds ($Url)."
}

function Show-LogTail([string]$Path, [int]$Lines = 25) {
    if (Test-Path $Path) {
        Write-Host "---- last $Lines lines of $Path ----" -ForegroundColor DarkGray
        Get-Content $Path -Tail $Lines | ForEach-Object { Write-Host "  $_" -ForegroundColor DarkGray }
    }
}
