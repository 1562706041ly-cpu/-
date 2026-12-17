# cmp-mt shared helpers. Dot-source from the run scripts:  . (Join-Path $PSScriptRoot "mt_common.ps1")
# ASCII only, Windows PowerShell 5.1. No exit statements here: functions return values, the caller decides.
$ErrorActionPreference = "Continue"

$script:MANIFEST = "code_manifest_mt.json"
$script:DATAMAN  = "data_sha256_mt.json"
$script:GATE     = "check_PASS_mt.txt"
$script:INVALID  = "invalid_runs_mt.csv"
$script:ALL_SPLITS   = @("50to100_C1_folda","50to100_C1_foldb","50to100_C2_folda","50to100_C2_foldb","50to100_C3_folda","50to100_C3_foldb","75to100_C1_folda","75to100_C1_foldb","75to100_C2_folda","75to100_C2_foldb","75to100_C3_folda","75to100_C3_foldb","50to75_C1_folda","50to75_C1_foldb","50to75_C2_folda","50to75_C2_foldb","50to75_C3_folda","50to75_C3_foldb","75to50_C1_folda","75to50_C1_foldb","75to50_C2_folda","75to50_C2_foldb","75to50_C3_folda","75to50_C3_foldb")
$script:MTAG     = @{ "ovanet" = "OVANET"; "dcc" = "DCC"; "placlm" = "PLACLM" }

function Get-Sha([string]$Path) {
    return (Get-FileHash -Path $Path -Algorithm SHA256).Hash.ToLower()
}

function Set-CmpEnv {
    # GPU run, CPU threads limited to 2, unbuffered python output (logs are written line by line), low priority.
    $env:PUMP_DEVICE = "cuda"
    $env:PYTHONUNBUFFERED = "1"
    $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "2"; $env:NUMEXPR_NUM_THREADS = "2"
    (Get-Process -Id $PID).PriorityClass = "BelowNormal"
}

function Test-CodeManifest {
    # sha256 of every file listed in code_manifest_mt.json (all .py, .ps1, README of this folder).
    if (-not (Test-Path $script:MANIFEST)) { Write-Host "STOP: $($script:MANIFEST) not found (wrong folder?)." -ForegroundColor Red; return $false }
    $ok = $true
    $m = Get-Content -Path $script:MANIFEST -Raw | ConvertFrom-Json
    $n = 0
    foreach ($p in $m.files.PSObject.Properties) {
        $n++
        $f = $p.Name
        if (-not (Test-Path $f)) { Write-Host "STOP: manifest file missing: $f" -ForegroundColor Red; $ok = $false; continue }
        $h = Get-Sha $f
        if ($h -ne $p.Value) { Write-Host "STOP: $f differs from $($script:MANIFEST) (code changed after freezing)." -ForegroundColor Red; $ok = $false }
    }
    if ($ok) { Write-Host "code manifest OK ($n files)" -ForegroundColor Green }
    return $ok
}

function Get-DataFile([string]$Data, [string]$Split) {
    return (Join-Path $Data "mt_${Split}_f16.npz")
}

function Test-DataFiles([string]$Data) {
    # sha256 of the 6 merged float16 split files against data_sha256_mt.json.
    if (-not (Test-Path $Data)) { Write-Host "STOP: data folder not found: $Data (use -Data <folder with mt_*_f16.npz>)" -ForegroundColor Red; return $false }
    $dm = Join-Path $Data $script:DATAMAN
    if (-not (Test-Path $dm)) { Write-Host "STOP: $dm not found (run make_splits_mt.ps1 first)" -ForegroundColor Red; return $false }
    $m = Get-Content -Path $dm -Raw | ConvertFrom-Json
    $ok = $true
    foreach ($p in $m.files.PSObject.Properties) {
        $f = Join-Path $Data $p.Name
        if (-not (Test-Path $f)) { Write-Host "STOP: missing data file $f" -ForegroundColor Red; $ok = $false; continue }
        $h = Get-Sha $f
        if ($h -ne $p.Value) { Write-Host "STOP: $f sha256 $h differs from $($p.Value)" -ForegroundColor Red; $ok = $false }
        else { Write-Host "data OK $($p.Name)" }
    }
    return $ok
}

function Test-Gate {
    # check_PASS_mt.txt must exist, start with the PASS line and carry the current sha256 of every manifest file and of the
    # manifest itself. Any code change invalidates it.
    if (-not (Test-Path $script:GATE)) { Write-Host "STOP: $($script:GATE) not found. Run run_check_cmp.ps1 first." -ForegroundColor Red; return $false }
    $lines = Get-Content -Path $script:GATE
    if ($lines.Count -lt 2 -or $lines[0] -ne "cmp-mt check PASS") { Write-Host "STOP: $($script:GATE) is not a PASS file." -ForegroundColor Red; return $false }
    $rec = @{}
    foreach ($ln in $lines) { if ($ln -match '^(.+?)=([0-9a-f]{64})$') { $rec[$Matches[1]] = $Matches[2] } }
    $m = Get-Content -Path $script:MANIFEST -Raw | ConvertFrom-Json
    $names = @($script:MANIFEST)
    foreach ($p in $m.files.PSObject.Properties) { $names += $p.Name }
    foreach ($n in $names) {
        if (-not $rec.ContainsKey($n)) { Write-Host "STOP: $($script:GATE) has no hash for $n (stale gate)." -ForegroundColor Red; return $false }
        if ((Get-Sha $n) -ne $rec[$n]) { Write-Host "STOP: $n changed since the check passed. Re-run run_check_cmp.ps1." -ForegroundColor Red; return $false }
    }
    Write-Host "gate OK ($($script:GATE))" -ForegroundColor Green
    return $true
}

function Get-InvalidCount([string]$Tag) {
    if (-not (Test-Path $script:INVALID)) { return 0 }
    $n = 0
    foreach ($ln in (Get-Content -Path $script:INVALID)) { if ($ln.StartsWith("$Tag,")) { $n++ } }
    return $n
}

function Add-Invalid([string]$Tag, [string]$Method, [string]$Split, [string]$Seed, [string]$Reason, [string]$Log) {
    # Technical failures only (exit code, non-finite values, missing or malformed output). Never because H is low.
    if (-not (Test-Path $script:INVALID)) {
        "tag,method,split,seed,attempt,code_manifest_sha256,reason,log,time" | Out-File -Encoding ascii $script:INVALID
    }
    $att = (Get-InvalidCount $Tag) + 1
    $msha = ""
    if (Test-Path $script:MANIFEST) { $msha = Get-Sha $script:MANIFEST }
    $r = ($Reason -replace ',', ';') -replace '\s+', ' '
    "$Tag,$Method,$Split,$Seed,$att,$msha,$r,$Log,$((Get-Date).ToString('s'))" | Out-File -Append -Encoding ascii $script:INVALID
}

function Move-Failed([string]$Root, [string]$Tag) {
    # A failed run must not count as finished: its folder is kept under <Root>\_failed\<Tag>_<time>.
    $src = Join-Path $Root $Tag
    if (-not (Test-Path $src)) { return }
    $dstRoot = Join-Path $Root "_failed"
    if (-not (Test-Path $dstRoot)) { New-Item -ItemType Directory -Path $dstRoot | Out-Null }
    $dst = Join-Path $dstRoot "${Tag}_$((Get-Date).ToString('yyyyMMddHHmmss'))"
    Move-Item -Path $src -Destination $dst -Force
    Write-Host "folder of the failed run moved to $dst" -ForegroundColor Yellow
}

function Invoke-CmpRun {
    # One run: cmp_run2.py, then technical checks (exit code, non-finite text in the log, check_pred.py).
    # Returns $true when the run is valid. Failures of real runs go to invalid_runs_mt.csv.
    param([string]$PY, [string]$Tag, [string]$Method, [string]$Split, [string]$Seed, [string]$DataFile,
          [string]$Root, [int]$SmokeSteps = 0, [string]$LogDir = ".")
    $log = Join-Path $LogDir "log_$Tag.txt"
    if (Test-Path $log) { Move-Item -Path $log -Destination (Join-Path $LogDir "log_${Tag}_prev_$((Get-Date).ToString('yyyyMMddHHmmss')).txt") -Force }
    $smoke = ($SmokeSteps -gt 0)
    $pyArgs = @("cmp_run2.py", "--method", $Method, "--data", $DataFile, "--seed", $Seed, "--tag", $Tag, "--device", "cuda", "--out-root", $Root)
    if ($smoke) { $pyArgs += @("--smoke-steps", "$SmokeSteps") }
    Write-Host "===== $Tag =====" -ForegroundColor Cyan
    $t0 = Get-Date
    & $PY @pyArgs *> $log
    $code = $LASTEXITCODE
    $sec = [int]((Get-Date) - $t0).TotalSeconds
    if ($code -ne 0) {
        if (-not $smoke) { Add-Invalid $Tag $Method $Split $Seed "exit_code_$code" $log; Move-Failed $Root $Tag }
        Write-Host "FAILED: $Tag exit code $code after $sec s (see $log)" -ForegroundColor Red
        return $false
    }
    if (Select-String -Path $log -Pattern "loss=(nan|inf|-inf)|FloatingPointError|non-finite" -Quiet) {
        if (-not $smoke) { Add-Invalid $Tag $Method $Split $Seed "nonfinite_in_log" $log; Move-Failed $Root $Tag }
        Write-Host "NON-FINITE: $Tag (see $log)" -ForegroundColor Red
        return $false
    }
    $chk = @("check_pred.py", "--root", $Root, "--tag", $Tag, "--data", $DataFile, "--method", $Method)
    if ($smoke) { $chk += "--smoke" }
    & $PY @chk *>> $log
    if ($LASTEXITCODE -ne 0) {
        if (-not $smoke) { Add-Invalid $Tag $Method $Split $Seed "output_check_failed" $log; Move-Failed $Root $Tag }
        Write-Host "OUTPUT CHECK FAILED: $Tag (see $log)" -ForegroundColor Red
        return $false
    }
    Write-Host "done $Tag in $sec s" -ForegroundColor Green
    return $true
}
