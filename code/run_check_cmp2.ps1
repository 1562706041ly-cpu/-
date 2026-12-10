# cmp-cs-v2 gate: code and data sha256, GPU check, then each new baseline 40 steps on C1_folda seed 0 (GPU), output check.
# Writes check_PASS_cmp2.txt; run_cmp2.ps1 refuses to start without it. The 40-step outputs are meaningless (not results).
# ASCII only, Windows PowerShell 5.1.  Usage:  powershell -ExecutionPolicy Bypass -File .\run_check_cmp2.ps1 [-Data <folder>]
param(
    [string]$Data  = "D:\DCWRU_Data\cmp_cs_v1\splits_f16",
    [string]$PY    = "D:\chuqishiyan1\zhubao\pump_reproduction\.venv_gpu\Scripts\python.exe",
    [int]$Steps    = 40
)
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "cmp2_common.ps1")
Set-CmpEnv
if (-not (Test-Path $PY)) { Write-Host "STOP: python not found: $PY (use -PY <path>)" -ForegroundColor Red; exit 1 }
Write-Host "== code sha256 ==" -ForegroundColor Cyan
if (-not (Test-CodeManifest)) { exit 1 }
Write-Host "== data sha256 (takes about 1 min) ==" -ForegroundColor Cyan
if (-not (Test-DataFiles $Data)) { exit 1 }
Write-Host "== python / GPU ==" -ForegroundColor Cyan
& $PY -c "import torch, numpy, scipy, sklearn; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print('numpy', numpy.__version__, 'scipy', scipy.__version__, 'sklearn', sklearn.__version__); print('gpu', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
& $PY -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)"
if ($LASTEXITCODE -ne 0) { Write-Host "STOP: CUDA is not available in this python." -ForegroundColor Red; exit 1 }

$root = "runs_check2"
if (Test-Path $root) {
    $prev = "runs_check2_prev_$((Get-Date).ToString('yyyyMMddHHmmss'))"
    Move-Item -Path $root -Destination $prev -Force
    Write-Host "previous $root moved to $prev"
}
New-Item -ItemType Directory -Path $root | Out-Null
$df = Get-DataFile $Data "C1_folda"
$all = $true
$secs = @{}
foreach ($m in @("osbp", "dann", "dcc", "placlm")) {
    $tag = "SMOKE_$($script:MTAG[$m])_C1_folda_s0"
    $t0 = Get-Date
    $ok = Invoke-CmpRun -PY $PY -Tag $tag -Method $m -Split "C1_folda" -Seed "0" -DataFile $df -Root $root -SmokeSteps $Steps -LogDir $root
    $secs[$m] = [int]((Get-Date) - $t0).TotalSeconds
    if (-not $ok) { Write-Host "SMOKE FAIL: $m (send $root\log_$tag.txt)" -ForegroundColor Red; $all = $false }
}
if (-not $all) { Write-Host "CHECK FAILED: send the whole $root folder (logs) and a screenshot of this window." -ForegroundColor Red; exit 1 }

$out = @("cmp-cs-v2 check PASS", "time=$((Get-Date).ToString('s'))", "smoke_steps=$Steps",
         "smoke_seconds osbp=$($secs['osbp']) dann=$($secs['dann']) dcc=$($secs['dcc']) placlm=$($secs['placlm'])",
         "$($script:MANIFEST)=$(Get-Sha $script:MANIFEST)")
$m = Get-Content -Path $script:MANIFEST -Raw | ConvertFrom-Json
foreach ($p in $m.files.PSObject.Properties) { $out += "$($p.Name)=$(Get-Sha $p.Name)" }
$out | Out-File -Encoding ascii $script:GATE
Write-Host "CHECK PASS: $($script:GATE) written. Smoke seconds: osbp=$($secs['osbp']) dann=$($secs['dann']) dcc=$($secs['dcc']) placlm=$($secs['placlm']). Next: run_cmp2.ps1" -ForegroundColor Green
