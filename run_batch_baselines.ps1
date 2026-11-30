# da-v2 stage (c2): baselines TRAILER, NCDLR, OVANet x 6 primary splits (C1,C2,C3 x fold1,fold3) x seeds 0,1,2 = 54 runs,
# evaluation on T_eval only. Tags DA2_TRAILER_<combo>_f<fold>_seed<s>, DA2_NCDLR_..., DA2_OVANET_...
# ASCII only, Windows PowerShell 5.1.
# Refuses to run without (1) the code hashes matching code_manifest_A2_1.json, (2) a valid check_PASS.txt whose hashes
# match the current files, (3) for TRAILER: hparams_TRAILER.json from run_select_trailer.ps1 (smoke must be false, tau in the grid).
# -SkipGate: debugging only. The baselines use no VMD bank and no Chapter 3 module.
# A technically failed run (exit code, non-finite values, missing or short result) is logged to invalid_runs_A2_1.csv and
# the batch continues. A run is NEVER repeated because its H is low. Finished runs are skipped; a failed tag is skipped on
# restart unless it is named in -RetryTags (one environment-related retry per tag, recorded as attempt 2).
# Order: seed by seed, so a partial batch still has complete seeds.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_batch_baselines.ps1 [-Seeds 0,1,2] [-Methods trailer,ncdlr,ovanet]
param(
    [string]$DataRoot = "D:\DCWRU_Data\Paderborn_Experiment",
    [string]$Splits   = "",
    [string]$PY       = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe",
    [int[]]$Seeds     = @(0,1,2),
    [string[]]$Methods = @("trailer","ncdlr","ovanet"),
    [string[]]$RetryTags = @(),
    [switch]$SkipGate
)
$ErrorActionPreference = "Continue"
if ($Splits -eq "") { $Splits = Join-Path $DataRoot "centrifugal\splits_da_v2" }
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "da2_common.ps1")
Set-DaEnv

if (-not (Test-Path $PY)) { Write-Host "missing python: $PY" -ForegroundColor Red; exit 1 }
if (-not (Test-Path (Join-Path $Splits "motor2_100_ch1245_C1_fold1.npz"))) { Write-Host "missing split files in $Splits (use -Splits <dir>)" -ForegroundColor Red; exit 1 }
if (-not (Test-CodeManifest)) { exit 1 }
if (-not $SkipGate) {
    if (-not (Test-Gate)) { exit 1 }
} else {
    Write-Host "WARNING: -SkipGate given, debugging only" -ForegroundColor Yellow
}
if ($Methods -contains "trailer") {
    if (-not (Test-Path "hparams_TRAILER.json")) { Write-Host "STOP: hparams_TRAILER.json not found. Run run_select_trailer.ps1 first." -ForegroundColor Red; exit 1 }
    $hp = Get-Content -Path "hparams_TRAILER.json" -Raw | ConvertFrom-Json
    if ($hp.smoke -ne $false) { Write-Host "STOP: hparams_TRAILER.json is a smoke file (smoke is not false)." -ForegroundColor Red; exit 1 }
    if (@(0.3, 0.1, 0.5) -notcontains [double]$hp.selected.tau) { Write-Host "STOP: hparams_TRAILER.json has no valid tau (expected 0.3, 0.1 or 0.5)." -ForegroundColor Red; exit 1 }
    Write-Host "TRAILER hyper-parameter (frozen): tau=$($hp.selected.tau)"
}

$ROOT = "runs_paderborn"
$COMBOS = @("C1","C2","C3"); $FOLDS = @(1,3)
function Run-One([string]$m, [string]$c, [int]$f, [int]$s) {
    $tag = "DA2_$($m.ToUpper())_${c}_f${f}_seed$s"
    if (Test-RunFinished $ROOT $tag) { Write-Host "skip (done): $tag"; return $true }
    $prev = Get-InvalidCount $tag
    if ($prev -ge 2) { Write-Host "skip (failed twice, see $($script:INVALID)): $tag" -ForegroundColor Yellow; return $false }
    if ($prev -eq 1 -and ($RetryTags -notcontains $tag)) { Write-Host "skip (failed, logged; use -RetryTags $tag for the one allowed retry): $tag" -ForegroundColor Yellow; return $false }
    $data = Join-Path $Splits "motor2_100_ch1245_${c}_fold$f.npz"
    $pa = @("m2_da_v2.py","--data",$data,"--method",$m,"--tag",$tag,"--seeds","$s","--steps","1500",
            "--device","cuda","--eval-part","T_eval","--out-root",$ROOT)
    if ($m -eq "trailer") { $pa += @("--hparams","hparams_TRAILER.json") }
    return (Invoke-Run -PY $PY -Tag $tag -Method $m -Split "${c}_f${f}" -Seed "$s" -PyArgs $pa -Root $ROOT -Steps 1500)
}
$t0 = Get-Date
$nok = 0; $nbad = 0
foreach ($s in $Seeds) {
    foreach ($c in $COMBOS) {
        foreach ($f in $FOLDS) {
            foreach ($m in $Methods) {
                if (Run-One $m $c $f $s) { $nok++ } else { $nbad++ }
            }
        }
    }
}
Write-Host "done in $([int]((Get-Date) - $t0).TotalMinutes) min: valid or skipped-done $nok, failed/skipped-failed $nbad" -ForegroundColor Green
Write-Host "upload: $($script:INVALID) (if present), hparams_TRAILER.json, log_DA2_*.txt and the results_exp2.json of every runs_paderborn\DA2_* folder"
exit 0
