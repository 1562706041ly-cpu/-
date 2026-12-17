# cmp-mt batch: baselines OVANet, DCC, PLA-CLM x 6 cross-speed splits x seeds 0,1,2 = 144 runs (GPU).
# Resumable: a run with runs_mt\<tag>\pred_cmp.npz is skipped. A technical failure is logged to invalid_runs_mt.csv and
# the batch goes on; failed tags are not re-run automatically (only with -RetryTags after asking). Never re-run for a low score.
# Needs check_PASS_mt.txt (run_check_mt.ps1). ASCII only, Windows PowerShell 5.1.
# Usage:  powershell -ExecutionPolicy Bypass -File .\run_mt.ps1 [-Data <folder>] [-Methods ovanet,dcc,placlm] [-Splits C1_folda,...] [-Seeds 0,1,2]
param(
    [string]$Data      = "D:\DCWRU_Data\cmt\splits_f16",
    [string]$PY        = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe",
    [string]$Methods   = "ovanet,dcc",
    [string]$Splits    = "50to100_C1_folda,50to100_C1_foldb,50to100_C2_folda,50to100_C2_foldb,50to100_C3_folda,50to100_C3_foldb,75to100_C1_folda,75to100_C1_foldb,75to100_C2_folda,75to100_C2_foldb,75to100_C3_folda,75to100_C3_foldb,50to75_C1_folda,50to75_C1_foldb,50to75_C2_folda,50to75_C2_foldb,50to75_C3_folda,50to75_C3_foldb,75to50_C1_folda,75to50_C1_foldb,75to50_C2_folda,75to50_C2_foldb,75to50_C3_folda,75to50_C3_foldb",
    [string]$Seeds     = "0,1,2",
    [string]$RetryTags = ""
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "mt_common.ps1")
Set-CmpEnv
if (-not (Test-Path $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path>)" -ForegroundColor Red; exit 1 }
$mList = @($Methods.Split(",") | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ -ne "" })
$sList = @($Splits.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$dList = @($Seeds.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$retry = @($RetryTags.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
foreach ($m in $mList) { if (-not $script:MTAG.ContainsKey($m)) { Write-Host "STOP: unknown method $m (use ovanet, dcc, placlm)" -ForegroundColor Red; exit 1 } }
foreach ($s in $sList) { if ($script:ALL_SPLITS -notcontains $s) { Write-Host "STOP: unknown split $s" -ForegroundColor Red; exit 1 } }
foreach ($d in $dList) { if (@("0","1","2") -notcontains $d) { Write-Host "STOP: seeds must be 0, 1, 2" -ForegroundColor Red; exit 1 } }

Write-Host "== code sha256 ==" -ForegroundColor Cyan
if (-not (Test-CodeManifest)) { exit 1 }
if (-not (Test-Gate)) { exit 1 }
Write-Host "== data sha256 ==" -ForegroundColor Cyan
if (-not (Test-DataFiles $Data)) { exit 1 }

$root = "runs_mt"
if (-not (Test-Path $root)) { New-Item -ItemType Directory -Path $root | Out-Null }
$t0 = Get-Date
$nDone = 0; $nRun = 0; $nFail = 0; $nSkipFail = 0
$total = $mList.Count * $sList.Count * $dList.Count
$i = 0
foreach ($m in $mList) {
    foreach ($seed in $dList) {
        foreach ($sp in $sList) {
            $i++
            $tag = "MT_$($script:MTAG[$m])_${sp}_s$seed"
            if (Test-Path (Join-Path (Join-Path $root $tag) "pred_cmp.npz")) { Write-Host "[$i/$total] skip (done): $tag"; $nDone++; continue }
            if (((Get-InvalidCount $tag) -gt 0) -and ($retry -notcontains $tag)) {
                Write-Host "[$i/$total] skip (failed before, see $($script:INVALID)): $tag" -ForegroundColor Yellow; $nSkipFail++; continue
            }
            Write-Host "[$i/$total] start $tag at $((Get-Date).ToString('HH:mm:ss'))"
            $ok = Invoke-CmpRun -PY $PY -Tag $tag -Method $m -Split $sp -Seed $seed -DataFile (Get-DataFile $Data $sp) -Root $root
            if ($ok) { $nRun++ } else { $nFail++ }
        }
    }
}
$min = [int]((Get-Date) - $t0).TotalMinutes
Write-Host "batch finished in $min min: ran $nRun, already done $nDone, failed now $nFail, skipped earlier failures $nSkipFail (of $total)" -ForegroundColor Green
Write-Host "Next: powershell -ExecutionPolicy Bypass -File .\collect_mt.ps1" -ForegroundColor Green
