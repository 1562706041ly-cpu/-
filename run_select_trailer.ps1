# da-v2 stage (c1): TRAILER temperature selection on SOURCE-ONLY pseudo-target splits (A2 section 7, A2.1 section 7).
# ASCII only, Windows PowerShell 5.1. Needs check_PASS.txt (run_check_da2.ps1) unless -SkipGate (debugging only).
# tau in (0.3, 0.1, 0.5) x 8 pseudo splits (C1, C2 x fold1, fold3 x r0, r1), seed 0, 1500 steps. No VMD bank, no unknown-class
# window and no main-split T_eval row is read (only the train arrays of the four C1/C2 split files).
# Resumable: every (tau, pseudo split) result is cached in hparam_cache\trailer\ and skipped on restart.
# Writes hparams_TRAILER.json. The choice is frozen; never re-select after seeing main-split results. If the file exists the
# script does nothing (delete it only if the selection never finished).
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_select_trailer.ps1
param(
    [string]$DataRoot = "D:\DCWRU_Data\Paderborn_Experiment",
    [string]$Splits   = "",
    [string]$PY       = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe",
    [switch]$SkipGate
)
$ErrorActionPreference = "Continue"
if ($Splits -eq "") { $Splits = Join-Path $DataRoot "centrifugal\splits_da_v2" }
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "da2_common.ps1")
Set-DaEnv

if (-not (Test-Path $PY)) { Write-Host "missing python: $PY" -ForegroundColor Red; exit 1 }
foreach ($c in @("C1","C2")) {
    foreach ($f in @(1,3)) {
        if (-not (Test-Path (Join-Path $Splits "motor2_100_ch1245_${c}_fold$f.npz"))) { Write-Host "missing split file for ${c}_fold$f in $Splits (use -Splits <dir>)" -ForegroundColor Red; exit 1 }
    }
}
if (-not (Test-CodeManifest)) { exit 1 }
if (-not $SkipGate) {
    if (-not (Test-Gate)) { exit 1 }
} else {
    Write-Host "WARNING: -SkipGate given, debugging only" -ForegroundColor Yellow
}

$outName = "hparams_TRAILER.json"
if (Test-Path $outName) { Write-Host "$outName already exists: the selection is frozen. Delete it only if the selection never finished." -ForegroundColor Yellow; exit 0 }

$pa = @("select_hparams_etf.py","--which","trailer","--data-dir",$Splits,"--out-dir",".","--device","cuda")
$log = "log_select_trailer.txt"
Write-Host "===== TRAILER tau selection (resumable; log $log) =====" -ForegroundColor Cyan
$t0 = Get-Date
& $PY @pa *>> $log
if ($LASTEXITCODE -ne 0) {
    Write-Host "SELECTION FAILED (exit $LASTEXITCODE), see $log. Fix the technical cause and re-run: finished cache entries are kept." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $outName)) { Write-Host "SELECTION produced no $outName, see $log" -ForegroundColor Red; exit 1 }
$hp = Get-Content -Path $outName -Raw | ConvertFrom-Json
Write-Host "done in $([int]((Get-Date) - $t0).TotalMinutes) min: $outName written, selected tau=$($hp.selected.tau). Send it back with $log." -ForegroundColor Green
exit 0
