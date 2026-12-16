# MCC5-THU structure inspection. ASCII only, Windows PowerShell 5.1.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_inspect_mcc5.ps1 -Zip "D:\chilunxiang"
# -Zip may be the folder that holds the downloaded zip (the largest .zip in it is used) or the zip itself.
param([string]$Zip = "")
$ErrorActionPreference = "Stop"
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"
Set-Location $PSScriptRoot
if ($Zip -eq "") { Write-Host "Run again with -Zip ""<folder of the downloaded zip>""" -ForegroundColor Red; exit 1 }
if (-not (Test-Path -LiteralPath $Zip)) { Write-Host "Not found: $Zip" -ForegroundColor Red; exit 1 }
Write-Host "input: $Zip" -ForegroundColor Cyan
$py = "python"
try { & $py --version | Out-Null } catch { $py = "py" }
$t0 = Get-Date
& $py inspect_mcc5.py "$Zip"
if ($LASTEXITCODE -ne 0) { Write-Host "inspection failed (exit $LASTEXITCODE)" -ForegroundColor Red; exit 1 }
$m = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
$s = [math]::Round((Get-Item inspect_mcc5.json).Length / 1MB, 2)
Write-Host "finished in $m min; inspect_mcc5.json is $s MB in $PSScriptRoot" -ForegroundColor Green
Write-Host "Next: upload inspect_mcc5.json to the GitHub branch results-mcc5-inspect" -ForegroundColor Green
