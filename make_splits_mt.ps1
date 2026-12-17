# cmp-mt: build the 24 split files locally. CPU only. ASCII only, PS 5.1.
# Usage: powershell -ExecutionPolicy Bypass -File .\make_splits_mt.ps1 -Parts <folder with pool_mt_f16.npz.part*> [-Out D:\DCWRU_Data\cmt\splits_f16]
param([string]$Parts = "", [string]$Out = "D:\DCWRU_Data\cmt\splits_f16",
      [string]$PY = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe")
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
if ($Parts -eq "" -or -not (Test-Path $Parts)) { Write-Host "STOP: use -Parts <folder of the downloaded data branch>" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path>)" -ForegroundColor Red; exit 1 }
$env:OMP_NUM_THREADS = "4"; $env:PYTHONUNBUFFERED = "1"
& $PY make_splits_mt.py "$Parts" "$Out"
if ($LASTEXITCODE -ne 0) { Write-Host "make_splits failed; send a screenshot" -ForegroundColor Red; exit 1 }
Write-Host "split files in $Out. Next: run_check_mt.ps1" -ForegroundColor Green
