# da-v2 stage (b1): hyper-parameter selection on SOURCE-ONLY pseudo-target splits (A2.1 section 7).
# ASCII only, Windows PowerShell 5.1. Needs check_PASS.txt (run_check_da2.ps1) unless -SkipGate (debugging only).
# E4: 18 grid points x 8 pseudo splits (C1, C2 x fold1, fold3 x r0, r1), seed 0. TRAILER: 3 tau values x 8 pseudo splits.
# Resumable: every (grid point, pseudo split) result is cached in hparam_cache\<which>\ and skipped on restart.
# Writes hparams_E4.json / hparams_TRAILER.json. The choice is frozen; never re-select after seeing main-split results.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_select_etf.ps1 [-Which e4|trailer]
param(
    [string]$DataRoot = "D:\DCWRU_Data\Paderborn_Experiment",
    [string]$Splits   = "",
    [string]$VmdBank  = "",
    [string]$PY       = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe",
    [ValidateSet("e4","trailer")][string]$Which = "e4",
    [switch]$SkipGate
)
$ErrorActionPreference = "Continue"
if ($Splits -eq "")  { $Splits  = Join-Path $DataRoot "centrifugal\splits_da_v2" }
if ($VmdBank -eq "") { $VmdBank = Join-Path $DataRoot "centrifugal\pool\pool_motor2_100_ch1245_vmd.npy" }
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "da2_common.ps1")
Set-DaEnv

if (-not (Test-Path $PY)) { Write-Host "missing python: $PY" -ForegroundColor Red; exit 1 }
foreach ($c in @("C1","C2")) {
    foreach ($f in @(1,3)) {
        if (-not (Test-Path (Join-Path $Splits "motor2_100_ch1245_${c}_fold$f.npz"))) { Write-Host "missing split file for ${c}_fold$f in $Splits (use -Splits <dir>)" -ForegroundColor Red; exit 1 }
    }
}
if ($Which -eq "e4" -and -not (Test-Path $VmdBank)) { Write-Host "missing VMD bank: $VmdBank (use -VmdBank <file>)" -ForegroundColor Red; exit 1 }
if (-not (Test-CodeManifest)) { exit 1 }
if (-not $SkipGate) {
    if (-not (Test-Gate)) { exit 1 }
} else {
    Write-Host "WARNING: -SkipGate given, debugging only" -ForegroundColor Yellow
}

$outName = "hparams_E4.json"
if ($Which -eq "trailer") { $outName = "hparams_TRAILER.json" }
if (Test-Path $outName) { Write-Host "$outName already exists: the selection is frozen. Delete it only if the selection never finished." -ForegroundColor Yellow; exit 0 }

$pa = @("select_hparams_etf.py","--which",$Which,"--data-dir",$Splits,"--out-dir",".","--device","cuda")
if ($Which -eq "e4") { $pa += @("--vmd-bank",$VmdBank,"--vmd-sha-prefix",$script:BANK_PREFIX) }
$log = "log_select_$Which.txt"
Write-Host "===== selection $Which (resumable; log $log) =====" -ForegroundColor Cyan
$t0 = Get-Date
& $PY @pa *>> $log
if ($LASTEXITCODE -ne 0) {
    Write-Host "SELECTION FAILED (exit $LASTEXITCODE), see $log. Fix the technical cause and re-run: finished cache entries are kept." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path $outName)) { Write-Host "SELECTION produced no $outName, see $log" -ForegroundColor Red; exit 1 }
Write-Host "done in $([int]((Get-Date) - $t0).TotalMinutes) min: $outName written. Send it back with $log." -ForegroundColor Green
exit 0
