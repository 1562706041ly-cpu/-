# da-v2 stage (a) check. ASCII only, Windows PowerShell 5.1. Run from the folder that holds this script.
#   1. sha256 of the code files against code_manifest_A2_1.json (and the three unchanged da-v1 files)
#   2. python unit tests
#   3. E0 regression: C1_fold1, seed 0, --eval-part all, unchanged m2_paderborn_kr.py, H = 0.694737 +/- 0.005
#   4. 40-step GPU smoke runs of e2, e3, e4, trailer, ncdlr, ovanet on C1_fold1 (results meaningless)
#   5. writes check_PASS.txt (sha256 of every code file); run_select_etf.ps1, run_batch_etf.ps1, run_select_trailer.ps1 and
#      run_batch_baselines.ps1 refuse to run without it.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_check_da2.ps1
param(
    [string]$DataRoot = "D:\DCWRU_Data\Paderborn_Experiment",
    [string]$Splits   = "",
    [string]$VmdBank  = "",
    [string]$PY       = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe"
)
$ErrorActionPreference = "Continue"
if ($Splits -eq "")  { $Splits  = Join-Path $DataRoot "centrifugal\splits_da_v2" }
if ($VmdBank -eq "") { $VmdBank = Join-Path $DataRoot "centrifugal\pool\pool_motor2_100_ch1245_vmd.npy" }
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "da2_common.ps1")
Set-DaEnv

$DATA = Join-Path $Splits "motor2_100_ch1245_C1_fold1.npz"
if (-not (Test-Path $PY))     { Write-Host "missing python: $PY" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $DATA))   { Write-Host "missing split file: $DATA (use -Splits <dir>)" -ForegroundColor Red; exit 1 }
if (-not (Test-Path $VmdBank)) { Write-Host "missing VMD bank: $VmdBank (use -VmdBank <file>)" -ForegroundColor Red; exit 1 }
if (Test-Path $script:GATE) { Remove-Item $script:GATE -Force }

# 1. code hashes
if (-not (Test-CodeManifest)) { exit 1 }

# 2. unit tests
Write-Host "== unit tests ==" -ForegroundColor Cyan
$env:PUMP_DEVICE = "cpu"
$env:DA_TEST_DATA = $DATA
& $PY -m unittest discover -s tests *> log_unittest.txt
$ut = $LASTEXITCODE
$env:PUMP_DEVICE = "cuda"
Get-Content log_unittest.txt | Select-Object -Last 6
if ($ut -ne 0) { Write-Host "UNIT TESTS FAILED, see log_unittest.txt" -ForegroundColor Red; exit 1 }

# 3. E0 regression (A1 section 7 item 3), same arguments as run_batch_da1.ps1 but --eval-part all and no --use-adapt
$TAG = "DA2_REG_E0_C1_f1_seed0_all"
if (Test-Path "runs_paderborn\$TAG\results_exp2.json") {
    Write-Host "$TAG already exists: only re-checking it (delete runs_paderborn\$TAG to re-run)" -ForegroundColor Yellow
} else {
    $ARGS_E0 = @("--known","0,1","--unknown","2,3,4","--steps","1500","--warmup","300","--sup-steps","600","--device","cuda",
                 "--k-score","denergy","--energy-T","0.05","--unk-init","kr","--known-subcenters","2","--guard-expand","0.2",
                 "--label-balance-key","train_installation","--label-record-key","train_measurement",
                 "--record-key","train_installation","--refresh-every","300","--gate-gamma","2",
                 "--input","spec","--norm","window",
                 "--mode","generic","--contrast","plain","--vmd-bank","none","--known-guard","0.4","--guard-group-key","train_installation")
    Write-Host "===== $TAG =====" -ForegroundColor Cyan
    & $PY m2_paderborn_kr.py --data $DATA @ARGS_E0 --eval-part all --tag $TAG --seeds 0 *> "log_$TAG.txt"
    if ($LASTEXITCODE -ne 0) { Write-Host "E0 regression run FAILED (exit $LASTEXITCODE), see log_$TAG.txt" -ForegroundColor Red; exit 1 }
}
& $PY check_regression.py --root runs_paderborn --tag $TAG --data $DATA --out regression_result.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "REGRESSION FAIL: see regression_result.txt. Do not start any batch." -ForegroundColor Red
    exit 1
}

# 4. 40-step smoke of every new method on the GPU (smoke_runs is a scratch folder, never summarised)
$SMOKE = "smoke_runs"
$allok = $true
foreach ($m in @("e2","e3","e4","trailer","ncdlr","ovanet")) {
    $tag = "SMOKE_$m"
    if (Test-Path (Join-Path $SMOKE $tag)) { Remove-Item -Recurse -Force (Join-Path $SMOKE $tag) }
    $pa = @("m2_da_v2.py","--data",$DATA,"--method",$m,"--tag",$tag,"--seeds","0","--smoke-steps","40",
            "--vmd-bank",$VmdBank,"--vmd-sha-prefix",$script:BANK_PREFIX,"--device","cuda","--eval-part","T_eval","--out-root",$SMOKE)
    $ok = Invoke-Run -PY $PY -Tag $tag -Method $m -Split "C1_f1" -Seed "0" -PyArgs $pa -Root $SMOKE -Steps 40 -Smoke
    if (-not $ok) { $allok = $false }
}
if (-not $allok) {
    Write-Host "SMOKE FAIL: see log_SMOKE_*.txt." -ForegroundColor Red
    exit 1
}

# 5. gate file
$reg = Get-Content regression_result.txt | Select-Object -Last 1
$out = @("A2.1 check PASS", "time=$((Get-Date).ToString('s'))", "regression=$reg")
$m = Get-Content -Path $script:MANIFEST -Raw | ConvertFrom-Json
$out += "$($script:MANIFEST)=$(Get-Sha $script:MANIFEST)"
foreach ($p in $m.files.PSObject.Properties) { $out += "$($p.Name)=$(Get-Sha $p.Name)" }
$out | Out-File -Encoding ascii $script:GATE
Write-Host "CHECK PASS: $($script:GATE) written. Next: run_select_etf.ps1, run_select_trailer.ps1, run_batch_etf.ps1, run_batch_baselines.ps1, run_analysis_da2.ps1" -ForegroundColor Green
exit 0
