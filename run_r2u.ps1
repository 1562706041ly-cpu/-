# r2u: arm X + U, lam = 30 (144 jobs). Everything under D:\ab\r2u, data from D:\ab\data. ASCII only, PowerShell 5.1.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_r2u.ps1 [-Step run|collect]
param(
    [string]$Step = "run",
    [string]$Data = "D:\ab\data",
    [string]$Work = "D:\ab\r2u",
    [string]$PY   = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe"
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
if (-not (Test-Path -LiteralPath $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path>)" -ForegroundColor Red; exit 1 }
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"; $env:PYTHONUNBUFFERED = "1"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$out = Join-Path $Work "results"
New-Item -ItemType Directory -Force -Path $out | Out-Null
if ($Step -eq "run") {
    & $PY -c "import hashlib, json, os, sys; S = json.load(open('data_sha256_r1.json')); bad = [n for n, h in S.items() if not os.path.exists(os.path.join(sys.argv[1], n)) or hashlib.sha256(open(os.path.join(sys.argv[1], n), 'rb').read()).hexdigest() != h]; print('data sha256', 'OK' if not bad else bad); sys.exit(1 if bad else 0)" "$Data"
    if ($LASTEXITCODE -ne 0) { Write-Host "STOP: data sha256 check failed" -ForegroundColor Red; exit 1 }
    $t0 = Get-Date
    & $PY ab_r2u.py "$Data" "$out" --device cuda --lam 30 2>&1 | Tee-Object -Append -FilePath (Join-Path $Work "log_run_r2u.txt")
    $n = (Get-ChildItem $out -Filter *.json -ErrorAction SilentlyContinue).Count
    Write-Host ("this session: {0} min; finished jobs: {1} / 144" -f [math]::Round(((Get-Date) - $t0).TotalMinutes, 1), $n) -ForegroundColor Green
    exit 0
}
if ($Step -eq "collect") {
    $zip = Join-Path $Work "r2u_results.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    Copy-Item (Join-Path $Work "log_run_r2u.txt") $out -ErrorAction SilentlyContinue
    Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip
    Write-Host ("upload this ONE file: {0}  ({1:N1} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)) -ForegroundColor Green
    exit 0
}
Write-Host "unknown -Step $Step (run, collect)" -ForegroundColor Red
