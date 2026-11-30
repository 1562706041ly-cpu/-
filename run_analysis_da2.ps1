# da-v2 final step: summary table and A2 / A2.1 analysis. ASCII only, Windows PowerShell 5.1.
#   1. sha256 of the code files against code_manifest_A2_1.json
#   2. summarize_da2.py   -> summary_da2.csv   (every finished DA2_* run in runs_paderborn, both rules)
#   3. analyze_da2.py     -> analysis_da2.txt, analysis_da2.json (E0 / E0' from results_da1\summary_da1.csv,
#                            invalid runs from invalid_runs_A2_1.csv, complete case and sensitivity with invalid = 0)
# Needs no GPU. Can be run at any time (also on a partial batch: the text then says how many runs each arm has).
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_analysis_da2.ps1
param(
    [string]$PY = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe"
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "da2_common.ps1")
$env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "2"; $env:NUMEXPR_NUM_THREADS = "2"

if (-not (Test-Path $PY)) { Write-Host "missing python: $PY" -ForegroundColor Red; exit 1 }
if (-not (Test-CodeManifest)) { exit 1 }
& $PY summarize_da2.py --root runs_paderborn --out summary_da2.csv
if ($LASTEXITCODE -ne 0) { Write-Host "summarize_da2.py FAILED" -ForegroundColor Red; exit 1 }
& $PY analyze_da2.py --summary summary_da2.csv --invalid invalid_runs_A2_1.csv --out analysis_da2.txt --json analysis_da2.json
if ($LASTEXITCODE -ne 0) { Write-Host "analyze_da2.py FAILED" -ForegroundColor Red; exit 1 }
Write-Host "done: send back summary_da2.csv, analysis_da2.txt, analysis_da2.json" -ForegroundColor Green
exit 0
