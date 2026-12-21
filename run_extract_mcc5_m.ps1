# a2-gear M-level feature extraction. ASCII only, Windows PowerShell 5.1. CPU only, 4 threads, below-normal priority.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_extract_mcc5_m.ps1 -Zip "D:\chilunxiang"
param(
    [string]$Zip = "D:\chilunxiang",
    [string]$PY  = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe",
    [string]$Out = "D:\chilunxiang\mcc5_m_features"
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path -LiteralPath $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path to python.exe>)" -ForegroundColor Red; exit 1 }
if (-not (Test-Path -LiteralPath $Zip)) { Write-Host "STOP: not found: $Zip" -ForegroundColor Red; exit 1 }
& $PY -c "import sys, numpy, scipy; print('python', sys.version.split()[0], 'numpy', numpy.__version__, 'scipy', scipy.__version__); sys.exit(0 if sys.version_info >= (3, 8) else 3)"
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: this python is too old or lacks numpy / scipy" -ForegroundColor Red; exit 1 }
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"; $env:PYTHONUNBUFFERED = "1"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$code = $PSScriptRoot
New-Item -ItemType Directory -Force -Path $Out | Out-Null
Set-Location $Out
$t0 = Get-Date
$ErrorActionPreference = "Continue"
& $PY (Join-Path $code "extract_mcc5_m.py") "$Zip" 2>&1 | Tee-Object -FilePath (Join-Path $Out "log_extract_mcc5_m.txt")
if ($LASTEXITCODE -ne 0) { Write-Host "extraction failed (exit $LASTEXITCODE); send log_extract_mcc5_m.txt" -ForegroundColor Red; exit 1 }
$m = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
Write-Host "finished in $m min. Outputs in $Out" -ForegroundColor Green
Get-ChildItem $Out | ForEach-Object { Write-Host ("  {0}  {1:N1} MB" -f $_.Name, ($_.Length / 1MB)) }
Write-Host "UPLOAD ONLY: feat_m_open3000.npz, win_m_3000_part*.npz, manifest_mcc5_m.json, log_extract_mcc5_m.txt" -ForegroundColor Green
Write-Host "KEEP LOCALLY, DO NOT UPLOAD: feat_m_sealed.npz, win_m_1000_part*.npz, win_m_2000_part*.npz" -ForegroundColor Yellow
