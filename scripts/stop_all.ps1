<#
.SYNOPSIS
  Stops services started with start_all.ps1 -Detach (uses the .run\*.pid files).
#>
. (Join-Path $PSScriptRoot '_common.ps1')
$runDir = Join-Path (Get-ProjectRoot) '.run'

$found = $false
foreach ($name in 'frontend', 'backend', 'docrag') {
    $pidFile = Join-Path $runDir "$name.pid"
    if (-not (Test-Path $pidFile)) { continue }
    $found = $true
    $processId = [int](Get-Content $pidFile | Select-Object -First 1)
    if (Get-Process -Id $processId -ErrorAction SilentlyContinue) {
        & taskkill /PID $processId /T /F 2>$null | Out-Null
        Write-Host "stopped $name (pid $processId)"
    } else {
        Write-Host "$name (pid $processId) was not running"
    }
    Remove-Item $pidFile -ErrorAction SilentlyContinue
}
if (-not $found) { Write-Host 'No services recorded in .run - nothing to stop.' }
