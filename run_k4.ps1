# k4: OVANet + DCC, same condition, 4 known classes (36 runs). ASCII only, Windows PowerShell 5.1.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_k4.ps1 [-Step check|run|collect] [-Ab D:\ab\data] [-Work D:\k4]
param(
    [string]$Step = "check",
    [string]$Parts = "D:\k4",
    [string]$Work = "D:\k4",
    [string]$PY   = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe"
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
if (-not (Test-Path -LiteralPath $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path>)" -ForegroundColor Red; exit 1 }
$env:PUMP_DEVICE = "cuda"; $env:PYTHONUNBUFFERED = "1"
$env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "2"
(Get-Process -Id $PID).PriorityClass = "BelowNormal"
$splits = Join-Path $Work "splits"
$root = Join-Path $Work "runs_bl3"
New-Item -ItemType Directory -Force -Path $Work | Out-Null
if ((Get-ChildItem $splits -Filter "k4_*_f16.npz" -ErrorAction SilentlyContinue).Count -ne 6) {
    Write-Host "== building 36 split files (about 2-4 min, 2.2 GB) ==" -ForegroundColor Cyan
    & $PY make_splits_bl3.py "$Ab" "$splits"
    if ($LASTEXITCODE -ne 0) { Write-Host "STOP: split build failed" -ForegroundColor Red; exit 1 }
}
if ($Step -eq "check") {
    & $PY -c "import torch, sys; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 3)"
    if ($LASTEXITCODE -ne 0) { Write-Host "STOP: CUDA not available" -ForegroundColor Red; exit 1 }
    $sm = Join-Path $Work "smoke_k4"
    if (Test-Path $sm) { Remove-Item -Recurse -Force $sm }
    & $PY run_k4.py "$splits" --smoke 40 --root "$sm" 2>&1 | Tee-Object -FilePath (Join-Path $Work "log_check_k4.txt")
    $n = (Get-ChildItem $sm -Recurse -Filter pred_cmp.npz -ErrorAction SilentlyContinue).Count
    if ($n -ne 2) { Write-Host "CHECK FAILED ($n / 2) - send D:\k4\smoke_k4\log_*.txt" -ForegroundColor Red; exit 1 }
    "ok" | Out-File -Encoding ascii "check_PASS_k4.txt"
    Write-Host "check passed (smoke numbers are meaningless). Next: -Step run" -ForegroundColor Green
    exit 0
}
if ($Step -eq "run") {
    if (-not (Test-Path "check_PASS_k4.txt")) { Write-Host "STOP: run -Step check first" -ForegroundColor Red; exit 1 }
    $t0 = Get-Date
    & $PY run_k4.py "$splits" --root "$root" 2>&1 | Tee-Object -Append -FilePath (Join-Path $Work "log_run_k4.txt")
    $n = (Get-ChildItem $root -Recurse -Filter pred_cmp.npz -ErrorAction SilentlyContinue).Count
    Write-Host ("this session: {0} min; finished runs: {1} / 36" -f [math]::Round(((Get-Date) - $t0).TotalMinutes, 1), $n) -ForegroundColor Green
    exit 0
}
if ($Step -eq "collect") {
    $zip = Join-Path $Work "k4_results.zip"
    if (Test-Path $zip) { Remove-Item $zip }
    $tmp = Join-Path $Work "collect_tmp"
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
    New-Item -ItemType Directory -Path $tmp | Out-Null
    Get-ChildItem $root -Directory | ForEach-Object {
        $d = Join-Path $tmp $_.Name; New-Item -ItemType Directory -Path $d | Out-Null
        Copy-Item (Join-Path $_.FullName "pred_cmp.npz") $d -ErrorAction SilentlyContinue
        Copy-Item (Join-Path $_.FullName "run_info.json") $d -ErrorAction SilentlyContinue
    }
    Copy-Item (Join-Path $Work "log_run_k4.txt") $tmp -ErrorAction SilentlyContinue
    Compress-Archive -Path (Join-Path $tmp "*") -DestinationPath $zip
    Write-Host ("upload this ONE file: {0}  ({1:N1} MB)" -f $zip, ((Get-Item $zip).Length / 1MB)) -ForegroundColor Green
    exit 0
}
Write-Host "unknown -Step $Step (check, run, collect)" -ForegroundColor Red
