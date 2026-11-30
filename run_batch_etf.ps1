# da-v2 stage (b2): E2, E3, E4 x 6 primary splits (C1,C2,C3 x fold1,fold3) x seeds 0,1,2 = 54 runs, evaluation on T_eval only.
# ASCII only, Windows PowerShell 5.1.
# Refuses to run without (1) the code hashes matching code_manifest_A2_1.json, (2) a valid check_PASS.txt whose hashes
# match the current files, (3) hparams_E4.json from run_select_etf.ps1 (not a smoke file), (4) hparams_TRAILER.json from
# run_select_trailer.ps1 (A2 section 7 item 3: baseline selection frozen before any E4 T_eval result). -SkipGate: debugging only.
# A technically failed run (exit code, non-finite values, missing or short result) is logged to invalid_runs_A2_1.csv and
# the batch continues. A run is NEVER repeated because its H is low. Finished runs are skipped; a failed tag is skipped on
# restart unless it is named in -RetryTags (one environment-related retry per tag, recorded as attempt 2).
# Order: seed by seed, so a partial batch still has complete seeds.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_batch_etf.ps1 [-Seeds 0,1,2] [-Methods e2,e3,e4]
param(
    [string]$DataRoot = "D:\DCWRU_Data\Paderborn_Experiment",
    [string]$Splits   = "",
    [string]$VmdBank  = "",
    [string]$PY       = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe",
    [int[]]$Seeds     = @(0,1,2),
    [string[]]$Methods = @("e2","e3","e4"),
    [string[]]$RetryTags = @(),
    [switch]$SkipGate
)
$ErrorActionPreference = "Continue"
if ($Splits -eq "")  { $Splits  = Join-Path $DataRoot "centrifugal\splits_da_v2" }
if ($VmdBank -eq "") { $VmdBank = Join-Path $DataRoot "centrifugal\pool\pool_motor2_100_ch1245_vmd.npy" }
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "da2_common.ps1")
Set-DaEnv

if (-not (Test-Path $PY)) { Write-Host "missing python: $PY" -ForegroundColor Red; exit 1 }
if (-not (Test-Path (Join-Path $Splits "motor2_100_ch1245_C1_fold1.npz"))) { Write-Host "missing split files in $Splits (use -Splits <dir>)" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $VmdBank)) { Write-Host "missing VMD bank: $VmdBank (use -VmdBank <file>)" -ForegroundColor Red; exit 1 }
if (-not (Test-CodeManifest)) { exit 1 }
if (-not $SkipGate) {
    if (-not (Test-Gate)) { exit 1 }
} else {
    Write-Host "WARNING: -SkipGate given, debugging only" -ForegroundColor Yellow
}
if (-not (Test-Path "hparams_E4.json")) { Write-Host "STOP: hparams_E4.json not found. Run run_select_etf.ps1 first." -ForegroundColor Red; exit 1 }
$hp = Get-Content -Path "hparams_E4.json" -Raw | ConvertFrom-Json
if ($hp.smoke -ne $false) { Write-Host "STOP: hparams_E4.json is a smoke file (smoke is not false)." -ForegroundColor Red; exit 1 }
Write-Host "hyper-parameters (frozen): tau=$($hp.selected.tau) gamma=$($hp.selected.gamma) q_hi=$($hp.selected.q_hi) q_lo=$($hp.selected.q_lo)"
# A2 section 7 item 3: the baseline (TRAILER) selection must be finished and frozen before any E4 T_eval result exists.
if (-not (Test-Path "hparams_TRAILER.json")) { Write-Host "STOP: hparams_TRAILER.json not found. A2 section 7 item 3: run run_select_trailer.ps1 BEFORE this batch." -ForegroundColor Red; exit 1 }
$hpt = Get-Content -Path "hparams_TRAILER.json" -Raw | ConvertFrom-Json
if ($hpt.smoke -ne $false) { Write-Host "STOP: hparams_TRAILER.json is a smoke file (smoke is not false)." -ForegroundColor Red; exit 1 }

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
            "--hparams","hparams_E4.json","--device","cuda","--eval-part","T_eval","--out-root",$ROOT)
    if ($m -ne "e2") { $pa += @("--vmd-bank",$VmdBank,"--vmd-sha-prefix",$script:BANK_PREFIX) }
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
Write-Host "upload: $($script:INVALID) (if present), hparams_E4.json, log_DA2_*.txt and the results_exp2.json of every runs_paderborn\DA2_* folder"
exit 0
