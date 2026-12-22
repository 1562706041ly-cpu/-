# ab-gpu: merge data (first time), check, then run all jobs (resumable). ASCII only, Windows PowerShell 5.1.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_ab.ps1 -Parts "D:\ab\data_download" [-Step check|run|collect]
param(
    [string]$Parts = "D:\ab\data_download",
    [string]$Step  = "check",
    [string]$PY    = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe",
    [string]$Work  = "D:\ab"
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
if (-not (Test-Path -LiteralPath $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path>)" -ForegroundColor Red; exit 1 }
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"; $env:PYTHONUNBUFFERED = "1"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$data = Join-Path $Work "data"
$out  = Join-Path $Work "results_ab"
New-Item -ItemType Directory -Force -Path $Work | Out-Null
if (-not ((Test-Path (Join-Path $data "ab_pump.npz")) -and (Test-Path (Join-Path $data "ab_motor.npz")))) {
    Write-Host "== merging data parts ==" -ForegroundColor Cyan
    & $PY merge_data.py "$Parts" "$data"
    if ($LASTEXITCODE -ne 0) { Write-Host "STOP: merge failed" -ForegroundColor Red; exit 1 }
}
if ($Step -eq "check") {
    & $PY check_ab_gpu.py "$data" 2>&1 | Tee-Object -FilePath (Join-Path $Work "log_check_ab.txt")
    if ($LASTEXITCODE -ne 0) { Write-Host "CHECK FAILED - send log_check_ab.txt" -ForegroundColor Red; exit 1 }
    Write-Host "check passed. Next: -Step run" -ForegroundColor Green
    exit 0
}
if ($Step -eq "run") {
    if (-not (Test-Path "check_PASS_ab.txt")) { Write-Host "STOP: run -Step check first" -ForegroundColor Red; exit 1 }
    $t0 = Get-Date
    & $PY ab_run.py "$data" "$out" --device cuda 2>&1 | Tee-Object -Append -FilePath (Join-Path $Work "log_run_ab.txt")
    $m = [math]::Round(((Get-Date) - $t0).TotalMinutes, 1)
    $n = (Get-ChildItem $out -Filter *.json -ErrorAction SilentlyContinue).Count
    Write-Host "this session: $m min; finished jobs: $n / 288" -ForegroundColor Green
    if ($n -lt 288) { Write-Host "not finished: run -Step run again later (finished jobs are skipped)" -ForegroundColor Yellow }
    exit 0
}
if ($Step -eq "collect") {
    $zip = Join-Path $Work "ab_results.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    Copy-Item (Join-Path $Work "log_run_ab.txt") $out -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $Work "log_check_ab.txt") $out -ErrorAction SilentlyContinue
    Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip
    Write-Host ("upload this ONE file: {0}  ({1:N1} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)) -ForegroundColor Green
    exit 0
}
Write-Host "unknown -Step $Step (check, run, collect)" -ForegroundColor Red
