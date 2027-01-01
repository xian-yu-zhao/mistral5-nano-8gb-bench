#Requires -Version 5.1
<#
.SYNOPSIS
  Convenience orchestrator for the Strata side of the Mistral 5 Nano 8GB+32GB benchmark.

.DESCRIPTION
  Modes:
    -CheckOnly : py_compile the scripts and run `summarize.py --check`; needs no model.
    -DryRun    : print the commands a full run would execute; touches nothing.
    default    : for each context 32K/64K/128K/256K (trials 3/3/3/2): stop any running Strata,
                 launch int8, run `short` (n=Trials) then `count` (target tokens 30k/60k/120k/240k);
                 optionally -IncludeRecall (only on the 256K int8 server) and -IncludeKVQ4
                 (256K with --kv q4_0). Results go to data\rerun\*.jsonl.

  llama.cpp is NOT automated here; follow REPORT.md §11.4 for llama.cpp commands.
  Status: validated with -CheckOnly and -DryRun only. The real-run path was NOT run end-to-end
  by the author (published data came from the manual commands in REPORT.md §11).

.EXAMPLE
  .\run_all.ps1 -CheckOnly -Python python

.EXAMPLE
  .\run_all.ps1 -DryRun

.EXAMPLE
  .\run_all.ps1 -Python python -StrataCmd "<strata-home>\terminal-0.1.99\bin\strata.cmd" -StrataModel "<models>\mistral5-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf" -IncludeKVQ4 -IncludeRecall
#>
[CmdletBinding()]
param(
    [string]$Python = "",
    [string]$StrataCmd = "",
    [string]$StrataModel = "",
    [string]$StrataModelId = "",
    [string]$OutDir = "",
    [int]$StrataPort = 8080,
    [int]$Trials = 3,
    [int]$MaxTokens = 256,
    [switch]$IncludeRecall,
    [switch]$IncludeKVQ4,
    [switch]$DryRun,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$Here = $PSScriptRoot
if (-not $OutDir) { $OutDir = Join-Path $Here "data\rerun" }
$Bench = Join-Path $Here "bench_mistral5.py"
$Recall = Join-Path $Here "bench_mistral5_recall.py"
$Summarize = Join-Path $Here "summarize.py"
$Figures = Join-Path $Here "make_figures.py"

function Test-PortBusy([int]$Port) {
    try { return [bool](Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) }
    catch { return $false }
}

function Wait-Health([string]$Url, [int]$TimeoutSeconds) {
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-WebRequest -Uri $Url -TimeoutSec 3 -UseBasicParsing
            if ($r.StatusCode -eq 200 -and $r.Content -match '"ok"') { return $true }
        } catch { }
        Start-Sleep -Seconds 2
    }
    return $false
}

# ---------------- CheckOnly ----------------
if ($CheckOnly) {
    if (-not $Python) { $Python = "python" }
    Write-Host "== py_compile =="
    & $Python -m py_compile $Bench $Recall $Summarize $Figures
    if ($LASTEXITCODE -ne 0) { throw "py_compile failed" }
    Write-Host "== summarize.py --check =="
    & $Python $Summarize --check
    if ($LASTEXITCODE -ne 0) { throw "summarize.py --check failed" }
    Write-Host "CHECK ONLY DONE"
    return
}

if (-not $Python) { $Python = "python" }
$strataCmdE = if ($StrataCmd) { $StrataCmd } else { "<strata.cmd>" }
$strataModelE = if ($StrataModel) { $StrataModel } else { "<models>\mistral5-nano\NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XS.gguf" }
$strataBase = "http://127.0.0.1:$StrataPort"

if (-not $DryRun) {
    if (-not $StrataCmd) { throw "-StrataCmd is required (or pass -DryRun)" }
    if (-not $StrataModel) { throw "-StrataModel is required (or pass -DryRun)" }
    if (Test-PortBusy $StrataPort) { throw "port $StrataPort is busy; stop the existing server first" }
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
}

function Start-Strata([int]$Ctx, [string]$Kv) {
    $full = @($strataCmdE, "launch", "--model-path", $strataModelE, "--context", "$Ctx", "--kv", $Kv,
              "--vision", "off", "--drafting", "off", "--effort", "off", "--port", "$StrataPort", "--no-tui")
    if ($DryRun) { Write-Host ("DRY-RUN: " + ($full -join " ")); return }
    Write-Host "== starting Strata ctx=$Ctx kv=$Kv =="
    $exe = $full[0]
    $rest = @($full[1..($full.Length - 1)])
    & $exe @rest
    if ($LASTEXITCODE -ne 0) { throw "strata launch failed (ctx=$Ctx kv=$Kv)" }
    if (-not (Wait-Health "$strataBase/health" 180)) { throw "Strata did not become healthy at $strataBase" }
}

function Stop-Strata {
    if ($DryRun) { Write-Host ("DRY-RUN: " + $strataCmdE + " launch --stop"); return }
    try { & $strataCmdE launch --stop | Out-Null } catch { }
    Start-Sleep -Seconds 3
}

function Invoke-Bench([string]$Task, [int]$Tokens, [int]$NTrials, [string]$Label, [string]$OutFile) {
    $pyArgs = @($Bench, "--engine", "strata", "--base-url", $strataBase,
                "--task", $Task, "--trials", "$NTrials", "--max-tokens", "$MaxTokens",
                "--label", $Label, "--out", $OutFile)
    if ($StrataModelId) { $pyArgs += @("--model", $StrataModelId) }
    if ($Task -eq "count") { $pyArgs += @("--target-tokens", "$Tokens") }
    if ($DryRun) { Write-Host ("DRY-RUN: " + $Python + " " + ($pyArgs -join " ")); return }
    & $Python @pyArgs
    if ($LASTEXITCODE -ne 0) { throw "bench failed: $Label" }
}

function Invoke-RecallArm([string]$Arm, [int]$Tokens, [int]$TimeoutSecs, [string]$OutFile) {
    $pyArgs = @($Recall, "--engine", "strata", "--base-url", $strataBase,
                "--arm", $Arm, "--seeds", "1-4", "--target-tokens", "$Tokens", "--max-tokens", "1024",
                "--timeout", "$TimeoutSecs", "--out", $OutFile)
    if ($StrataModelId) { $pyArgs += @("--model", $StrataModelId) }
    if ($DryRun) { Write-Host ("DRY-RUN: " + $Python + " " + ($pyArgs -join " ")); return }
    & $Python @pyArgs
    if ($LASTEXITCODE -ne 0) { throw "recall failed: $Arm" }
}

$ladder = @(
    @{ Ctx = 32768;  Tag = "32k";  Tokens = 30000;  Trials = $Trials },
    @{ Ctx = 65536;  Tag = "64k";  Tokens = 60000;  Trials = $Trials },
    @{ Ctx = 131072; Tag = "128k"; Tokens = 120000; Trials = $Trials },
    @{ Ctx = 262144; Tag = "256k"; Tokens = 240000; Trials = 2 }
)
$outStrata = Join-Path $OutDir "mistral5_ab_strata_rerun.jsonl"
$outRecall = Join-Path $OutDir "mistral5_recall_strata_rerun.jsonl"

Stop-Strata
foreach ($rung in $ladder) {
    $tag = $rung.Tag
    $ctx = $rung.Ctx
    $nt = $rung.Trials
    Start-Strata -Ctx $ctx -Kv "int8"
    Invoke-Bench -Task "short" -Tokens 0 -NTrials $nt -Label ("strata_" + $tag + "_short") -OutFile $outStrata
    Invoke-Bench -Task "count" -Tokens $rung.Tokens -NTrials $nt -Label ("strata_" + $tag + "_count") -OutFile $outStrata
    if ($ctx -eq 262144 -and $IncludeRecall) {
        Invoke-RecallArm -Arm "strata_256kctx_120k" -Tokens 120000 -TimeoutSecs 1800 -OutFile $outRecall
        Invoke-RecallArm -Arm "strata_256kctx_240k" -Tokens 240000 -TimeoutSecs 2400 -OutFile $outRecall
    }
    Stop-Strata
    if ($ctx -eq 262144 -and $IncludeKVQ4) {
        Start-Strata -Ctx 262144 -Kv "q4_0"
        Invoke-Bench -Task "short" -Tokens 0 -NTrials $nt -Label "strata_256k_kvq4_short" -OutFile $outStrata
        Invoke-Bench -Task "count" -Tokens 240000 -NTrials 2 -Label "strata_256k_kvq4_count" -OutFile $outStrata
        Stop-Strata
    }
}

Write-Host ""
Write-Host "Done. Results are under $OutDir . Inspect with: python summarize.py --data-dir `"$OutDir`""
Write-Host "Published tables come from data\ (not data\rerun\): run python summarize.py --check after confirming data\ is untouched."
