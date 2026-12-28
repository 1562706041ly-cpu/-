# N1 local runner (RTX 2060). From any folder:
#   powershell -ExecutionPolicy Bypass -File <code>\run_n1.ps1 -Mode bench    # speed test, 200 steps x 5 units, nothing saved
#   powershell -ExecutionPolicy Bypass -File <code>\run_n1.ps1 -Mode timing   # 2 timing jobs (gearbox M G0 seed 0, B and C)
#   powershell -ExecutionPolicy Bypass -File <code>\run_n1.ps1 -Mode all      # all 288 jobs (finished jobs are skipped)
param([string]$Mode = "bench", [string]$Root = "D:\ab\ab1",
      [string]$PY = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe")
$ErrorActionPreference = "Continue"
if (-not (Test-Path -LiteralPath $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path>)" -ForegroundColor Red; exit 1 }
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:PYTHONDONTWRITEBYTECODE = "1"; $env:PYTHONUNBUFFERED = "1"
$code = Split-Path -Parent $MyInvocation.MyCommand.Path
$train = Join-Path $code "n1_train.py"
foreach ($d in "runs", "features", "logs", "results") { New-Item -ItemType Directory -Force -Path (Join-Path $Root $d) | Out-Null }
$log = Join-Path (Join-Path $Root "logs") ("n1_" + $Mode + "_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".txt")
$extra = @()
if ($Mode -eq "bench")  { $extra = @("--bench", "200") }
if ($Mode -eq "timing") { $extra = @("--only", "g3000to1000_G0:0:B,g3000to1000_G0:0:C") }
& $PY -W ignore $train --root $Root --device cuda --threads 4 @extra 2>&1 | Tee-Object -FilePath $log
Write-Host "log: $log"
