# da-v2 shared helpers. Dot-source from the run scripts:  . (Join-Path $PSScriptRoot "da2_common.ps1")
# ASCII only, Windows PowerShell 5.1. No exit statements here: functions return values, the caller decides.
$ErrorActionPreference = "Continue"

$script:ORIG_HASH = @{ "m2_paderborn_kr.py" = "e86d3c0e737616eeb948e59e7941b67c1c8514c6995af7f170fd2bc991383005";
                       "kr_modules.py"      = "7dfe0e59aed59963b03386fd78a0d00ef4966d2d776d6846112385f1b88a303f";
                       "gpu_runtime.py"     = "ea887065b94e6c07692121bbd249012d36b808ebc914283050afc9d52d075046" }
$script:MANIFEST = "code_manifest_A2_1.json"
$script:GATE = "check_PASS.txt"
$script:INVALID = "invalid_runs_A2_1.csv"
$script:BANK_PREFIX = "0170fc64"

function Get-Sha([string]$Path) {
    return (Get-FileHash -Path $Path -Algorithm SHA256).Hash.ToLower()
}

function Set-DaEnv {
    # GPU run, CPU threads limited to 2 (python reads OMP_NUM_THREADS for torch.set_num_threads), low priority.
    $env:PUMP_DEVICE = "cuda"
    $env:PYTHONUNBUFFERED = "1"      # redirected logs (*> log) are written line by line, so Get-Content -Wait shows progress
    $env:OMP_NUM_THREADS = "2"; $env:MKL_NUM_THREADS = "2"; $env:OPENBLAS_NUM_THREADS = "2"; $env:NUMEXPR_NUM_THREADS = "2"
    (Get-Process -Id $PID).PriorityClass = "BelowNormal"
}

function Test-CodeManifest {
    # sha256 of the three unchanged da-v1 files and of every file listed in code_manifest_A2_1.json.
    $ok = $true
    foreach ($k in $script:ORIG_HASH.Keys) {
        if (-not (Test-Path $k)) { Write-Host "STOP: missing $k" -ForegroundColor Red; $ok = $false; continue }
        $h = Get-Sha $k
        Write-Host "$k sha256 $h"
        if ($h -ne $script:ORIG_HASH[$k]) { Write-Host "STOP: $k is not the da-v1 delivery version (expected $($script:ORIG_HASH[$k]))." -ForegroundColor Red; $ok = $false }
    }
    if (-not (Test-Path $script:MANIFEST)) {
        Write-Host "STOP: $($script:MANIFEST) not found (it is created by make_manifest.py when the code is frozen)." -ForegroundColor Red
        return $false
    }
    $m = Get-Content -Path $script:MANIFEST -Raw | ConvertFrom-Json
    foreach ($p in $m.files.PSObject.Properties) {
        $f = $p.Name
        if (-not (Test-Path $f)) { Write-Host "STOP: manifest file missing: $f" -ForegroundColor Red; $ok = $false; continue }
        $h = Get-Sha $f
        if ($h -ne $p.Value) { Write-Host "STOP: $f differs from $($script:MANIFEST) (code changed after freezing)." -ForegroundColor Red; $ok = $false }
    }
    if ($ok) { Write-Host "code manifest OK ($(@($m.files.PSObject.Properties).Count) files)" -ForegroundColor Green }
    return $ok
}

function Test-Gate {
    # check_PASS.txt must exist, start with the PASS line and carry the current sha256 of every manifest file
    # and of the manifest itself. Any code change invalidates it.
    if (-not (Test-Path $script:GATE)) { Write-Host "STOP: $($script:GATE) not found. Run run_check_da2.ps1 first." -ForegroundColor Red; return $false }
    $lines = Get-Content -Path $script:GATE
    if ($lines.Count -lt 2 -or $lines[0] -ne "A2.1 check PASS") { Write-Host "STOP: $($script:GATE) is not a PASS file." -ForegroundColor Red; return $false }
    $rec = @{}
    foreach ($ln in $lines) {
        if ($ln -match '^(.+?)=([0-9a-f]{64})$') { $rec[$Matches[1]] = $Matches[2] }
    }
    $m = Get-Content -Path $script:MANIFEST -Raw | ConvertFrom-Json
    $names = @($script:MANIFEST)
    foreach ($p in $m.files.PSObject.Properties) { $names += $p.Name }
    foreach ($n in $names) {
        if (-not $rec.ContainsKey($n)) { Write-Host "STOP: $($script:GATE) has no hash for $n (stale gate)." -ForegroundColor Red; return $false }
        if ((Get-Sha $n) -ne $rec[$n]) { Write-Host "STOP: $n changed since the check passed (stale gate). Re-run run_check_da2.ps1." -ForegroundColor Red; return $false }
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
    # Technical failures only (exit code, non-finite values, missing or short result). Never called because H is low.
    if (-not (Test-Path $script:INVALID)) {
        "tag,method,split,seed,attempt,code_manifest_sha256,reason,log,time" | Out-File -Encoding ascii $script:INVALID
    }
    $att = (Get-InvalidCount $Tag) + 1
    $msha = ""
    if (Test-Path $script:MANIFEST) { $msha = Get-Sha $script:MANIFEST }
    $r = ($Reason -replace ',', ';') -replace '\s+', ' '
    "$Tag,$Method,$Split,$Seed,$att,$msha,$r,$Log,$((Get-Date).ToString('s'))" | Out-File -Append -Encoding ascii $script:INVALID
}

function Test-RunFinished([string]$Root, [string]$Tag) {
    return (Test-Path (Join-Path (Join-Path $Root $Tag) "results_exp2.json"))
}

function Move-FailedResult([string]$Root, [string]$Tag, [int]$Attempt) {
    # A run that wrote results_exp2.json but then failed the technical checks must not count as finished (Test-RunFinished,
    # analysis, retry). Its folder is kept for audit under <Root>\_failed\<Tag>_attemptN (the analysis only reads <Root>\DA*_*).
    $src = Join-Path $Root $Tag
    if (-not (Test-Path (Join-Path $src "results_exp2.json"))) { return }
    $dstRoot = Join-Path $Root "_failed"
    if (-not (Test-Path $dstRoot)) { New-Item -ItemType Directory -Path $dstRoot | Out-Null }
    $dst = Join-Path $dstRoot "${Tag}_attempt$Attempt"
    if (Test-Path $dst) { $dst = "${dst}_$((Get-Date).ToString('yyyyMMddHHmmss'))" }
    Move-Item -Path $src -Destination $dst -Force
    Write-Host "result of the failed run moved to $dst" -ForegroundColor Yellow
}

function Invoke-Run {
    # Runs one python job, then validates it technically (exit code, non-finite text in the log, result file via
    # check_run.py). Returns $true when the run is valid. A failure is logged to invalid_runs_A2_1.csv and the batch goes on
    # (smoke runs are not logged there).
    param([string]$PY, [string]$Tag, [string]$Method, [string]$Split, [string]$Seed, [string[]]$PyArgs,
          [string]$Root, [int]$Steps, [switch]$Smoke)
    $log = "log_$Tag.txt"
    if (Test-Path $log) { Move-Item -Path $log -Destination "log_${Tag}_prev_$((Get-Date).ToString('yyyyMMddHHmmss')).txt" -Force }
    Write-Host "===== $Tag =====" -ForegroundColor Cyan
    & $PY @PyArgs *> $log
    if ($LASTEXITCODE -ne 0) {
        if (-not $Smoke) { Add-Invalid $Tag $Method $Split $Seed "exit_code_$LASTEXITCODE" $log; Move-FailedResult $Root $Tag (Get-InvalidCount $Tag) }
        Write-Host "FAILED: $Tag (logged to $($script:INVALID), continuing)" -ForegroundColor Red
        return $false
    }
    if (Select-String -Path $log -Pattern "loss=(nan|inf|-inf)|FloatingPointError|non-finite" -Quiet) {
        if (-not $Smoke) { Add-Invalid $Tag $Method $Split $Seed "nonfinite_in_log" $log; Move-FailedResult $Root $Tag (Get-InvalidCount $Tag) }
        Write-Host "NON-FINITE: $Tag (logged)" -ForegroundColor Red
        return $false
    }
    $chk = @("check_run.py", "--root", $Root, "--tag", $Tag, "--steps", "$Steps")
    if ($Smoke) { $chk += "--smoke" }
    & $PY @chk *>> $log
    if ($LASTEXITCODE -ne 0) {
        if (-not $Smoke) { Add-Invalid $Tag $Method $Split $Seed "result_check_failed" $log; Move-FailedResult $Root $Tag (Get-InvalidCount $Tag) }
        Write-Host "RESULT CHECK FAILED: $Tag (logged)" -ForegroundColor Red
        return $false
    }
    return $true
}
