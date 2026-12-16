# mcc5-confirm: build the 6 baseline split files from the local window files. CPU only, 4 threads. ASCII only, PS 5.1.
# Usage:  powershell -ExecutionPolicy Bypass -File .\make_splits_mc5.ps1 [-Win D:\chilunxiang\mcc5_features] [-Out D:\chilunxiang\mc5_splits]
param(
    [string]$Win = "D:\chilunxiang\mcc5_features",
    [string]$Out = "D:\chilunxiang\mc5_splits",
    [string]$PY  = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe"
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
if (-not (Test-Path $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path>)" -ForegroundColor Red; exit 1 }
if (-not (Test-Path (Join-Path $Win "win_mcc5_1000.npz"))) { Write-Host "STOP: win_mcc5_1000.npz not found in $Win (use -Win <folder>)" -ForegroundColor Red; exit 1 }
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"; $env:PYTHONUNBUFFERED = "1"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$t0 = Get-Date
& $PY make_splits_mc5.py "$Win" "$Out"
if ($LASTEXITCODE -ne 0) { Write-Host "make_splits failed (exit $LASTEXITCODE); send a screenshot" -ForegroundColor Red; exit 1 }
$m = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
Write-Host "split files written to $Out in $m min. Next: run_check_mc5.ps1" -ForegroundColor Green
