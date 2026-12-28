# N1 local runner (RTX 2060). Usage, from the unzipped code folder:
#   powershell -ExecutionPolicy Bypass -File run_n1.ps1 -Mode timing    # 2 timing jobs (gearbox M, G0, seed 0, B and C)
#   powershell -ExecutionPolicy Bypass -File run_n1.ps1 -Mode all       # all 288 jobs (finished jobs are skipped)
param([string]$Mode = "timing", [string]$Root = "D:\ab\n1")
$ErrorActionPreference = "Stop"
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:PYTHONDONTWRITEBYTECODE = "1"
$code = Split-Path -Parent $MyInvocation.MyCommand.Path
foreach ($d in "runs", "features", "logs", "results") { New-Item -ItemType Directory -Force -Path (Join-Path $Root $d) | Out-Null }
$log = Join-Path $Root ("logs\n1_" + $Mode + "_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".txt")
if ($Mode -eq "timing") { $extra = @("--only", "g3000to1000_G0:0:B,g3000to1000_G0:0:C") } else { $extra = @() }
python -W ignore (Join-Path $code "n1_train.py") --root $Root --device cuda --threads 4 @extra 2>&1 | Tee-Object -FilePath $log
Write-Host "log: $log"
