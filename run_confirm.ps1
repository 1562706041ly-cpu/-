# ab-confirm on HUST: 36 GPU jobs (6 splits x 2 targets x seeds 0-2), resumable, then zip. ASCII only, PowerShell 5.1.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_confirm.ps1 -Data "D:\abc\--data-ab-confirm" [-Step run|collect]
param(
    [string]$Data = "D:\abc\--data-ab-confirm",
    [string]$Step = "run",
    [string]$PY   = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe",
    [string]$Work = "D:\abc"
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
if (-not (Test-Path -LiteralPath $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path>)" -ForegroundColor Red; exit 1 }
$env:OMP_NUM_THREADS = "4"; $env:MKL_NUM_THREADS = "4"; $env:OPENBLAS_NUM_THREADS = "4"; $env:PYTHONUNBUFFERED = "1"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$out = Join-Path $Work "results_confirm"
New-Item -ItemType Directory -Force -Path $Work | Out-Null
$f = Get-ChildItem $Data -Recurse -Filter ab_hust.npz | Select-Object -First 1
if (-not $f) { Write-Host "STOP: ab_hust.npz not found under $Data" -ForegroundColor Red; exit 1 }
if ($Step -eq "run") {
    $t0 = Get-Date
    & $PY run_confirm.py "$($f.DirectoryName)" "$out" --device cuda 2>&1 | Tee-Object -Append -FilePath (Join-Path $Work "log_confirm.txt")
    $n = (Get-ChildItem $out -Filter *.json -ErrorAction SilentlyContinue).Count
    Write-Host ("this session: {0} min; finished jobs: {1} / 36" -f [math]::Round(((Get-Date) - $t0).TotalMinutes, 1), $n) -ForegroundColor Green
    exit 0
}
if ($Step -eq "collect") {
    $zip = Join-Path $Work "confirm_results.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    Copy-Item (Join-Path $Work "log_confirm.txt") $out -ErrorAction SilentlyContinue
    Compress-Archive -Path (Join-Path $out "*") -DestinationPath $zip
    Write-Host ("upload this ONE file: {0}  ({1:N1} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)) -ForegroundColor Green
    exit 0
}
Write-Host "unknown -Step $Step (run, collect)" -ForegroundColor Red
