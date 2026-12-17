# cmp-mt: collect the small result files (predictions, run info, logs, gate, invalid list) into upload_mt\ and
# upload_mt.zip for GitHub. ASCII only, Windows PowerShell 5.1.
# Usage:  powershell -ExecutionPolicy Bypass -File .\collect_mt.ps1
$ErrorActionPreference = "Continue"
Set-Location -Path $PSScriptRoot
. (Join-Path $PSScriptRoot "mt_common.ps1")
$dst = "upload_mt"
if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
New-Item -ItemType Directory -Path $dst | Out-Null
New-Item -ItemType Directory -Path (Join-Path $dst "runs_mt") | Out-Null
New-Item -ItemType Directory -Path (Join-Path $dst "logs") | Out-Null
foreach ($f in @($script:GATE, $script:INVALID, $script:MANIFEST)) { if (Test-Path $f) { Copy-Item $f $dst } }
$n = 0; $missing = @()
foreach ($m in @("ovanet", "dcc")) {
    foreach ($seed in @("0", "1", "2")) {
        foreach ($sp in $script:ALL_SPLITS) {
            $tag = "MT_$($script:MTAG[$m])_${sp}_s$seed"
            $src = Join-Path "runs_mt" $tag
            if (Test-Path (Join-Path $src "pred_cmp.npz")) {
                $d = Join-Path (Join-Path $dst "runs_mt") $tag
                New-Item -ItemType Directory -Path $d | Out-Null
                Copy-Item (Join-Path $src "pred_cmp.npz") $d
                if (Test-Path (Join-Path $src "run_info.json")) { Copy-Item (Join-Path $src "run_info.json") $d }
                $n++
            } else { $missing += $tag }
        }
    }
}
Get-ChildItem -Path . -Filter "log_MT_*.txt" | ForEach-Object { Copy-Item $_.FullName (Join-Path $dst "logs") }
if (Test-Path "runs_check_mt") {
    New-Item -ItemType Directory -Path (Join-Path $dst "runs_check_logs") | Out-Null
    Get-ChildItem -Path "runs_check_mt" -Filter "log_*.txt" | ForEach-Object { Copy-Item $_.FullName (Join-Path $dst "runs_check_logs") }
}
$big = Get-ChildItem -Path $dst -Recurse -File | Where-Object { $_.Length -ge 25MB }
foreach ($b in $big) { Write-Host "WARNING: $($b.FullName) is larger than 25 MB" -ForegroundColor Yellow }
$zip = "upload_mt.zip"
if (Test-Path $zip) { Remove-Item -Force $zip }
Compress-Archive -Path (Join-Path $dst "*") -DestinationPath $zip
$zs = [math]::Round((Get-Item $zip).Length / 1MB, 2)
Write-Host "collected $n of 144 runs into $dst and $zip ($zs MB)" -ForegroundColor Green
if ($missing.Count -gt 0) { Write-Host "missing runs ($($missing.Count)): $($missing -join ', ')" -ForegroundColor Yellow }
if ($zs -ge 25) { Write-Host "WARNING: the zip is >= 25 MB; upload the folder $dst instead (every file is small)." -ForegroundColor Yellow }
