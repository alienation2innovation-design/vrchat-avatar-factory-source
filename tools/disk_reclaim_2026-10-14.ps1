<#
.SYNOPSIS
  Deletes EXACTLY the files listed in docs/r14/evidence/disk-reclaim-2026-10-14/manifest.json ("delete" list) and nothing else.

.DESCRIPTION
  Policy: docs/handoffs/2026-10-14-disk-reclaim.md.  No wildcards: every path is read from the manifest and deleted with -LiteralPath.
  Refuses (and reports) any path that is not an absolute path under one of
      <repo>\builds\                      (main checkout)
      <repo>\worktrees\<name>\builds\      (worktree builds)
      <repo-operator>\builds\              (operator clone)
      %LOCALAPPDATA%\Temp\                 (scratch)
  Also refuses: '..' segments, wildcard characters, directories, anything under a '_vault' folder, record-type files (.json .log .md .txt .csv .yml .yaml .out .jsonl) inside builds\, and, inside builds\_preview\,
  anything that is not a '.view.blend'.  A file whose size no longer matches the manifest is skipped (it changed since the survey).  Prints free space before and after.  -WhatIf lists without deleting.

  Run (PowerShell, from anywhere):
      powershell -NoProfile -ExecutionPolicy Bypass -File C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration\tools\disk_reclaim_2026-10-14.ps1
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$Manifest = "C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration\docs\r14\evidence\disk-reclaim-2026-10-14\manifest.json",
    [string]$Log = "C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration\docs\r14\evidence\disk-reclaim-2026-10-14\run-log.txt"
)
$ErrorActionPreference = 'Stop'
$repo = 'C:\Projects\vrchat-avatar-factory'
$allowed = @(
    ($repo + '\builds\'),
    ('C:\Projects\vrchat-avatar-factory-operator\builds\'),
    ((Join-Path $env:LOCALAPPDATA 'Temp') + '\')
)
$worktreeRoot = $repo + '\worktrees\'
$recordExt = @('.json', '.log', '.md', '.txt', '.csv', '.yml', '.yaml', '.out', '.jsonl')

function Get-FreeGB { [math]::Round((Get-PSDrive -Name C).Free / 1GB, 2) }
function Test-Allowed([string]$p) {
    if (-not [System.IO.Path]::IsPathRooted($p)) { return 'not an absolute path' }
    if ($p -match '[\*\?]') { return 'wildcard character' }
    if ($p -match '(^|[\\/])\.\.([\\/]|$)') { return "'..' segment" }
    $full = [System.IO.Path]::GetFullPath($p)
    if ($full -ne $p) { return 'path is not normalised' }
    $ok = $false
    foreach ($a in $allowed) { if ($full.StartsWith($a, [StringComparison]::OrdinalIgnoreCase)) { $ok = $true } }
    if (-not $ok -and $full.StartsWith($worktreeRoot, [StringComparison]::OrdinalIgnoreCase)) {
        $rest = $full.Substring($worktreeRoot.Length)
        $parts = $rest.Split('\')
        if ($parts.Count -ge 3 -and $parts[1] -eq 'builds') { $ok = $true }
    }
    if (-not $ok) { return 'outside the allowed roots (builds\, worktrees\*\builds\, operator builds\, Temp)' }
    $tempRoot = ((Join-Path $env:LOCALAPPDATA 'Temp') + '\')
    # the record/preview guards protect REAL builds folders, not test fixtures that happen to sit under Temp
    $inBuilds = ($full -match '\\builds\\') -and (-not $full.StartsWith($tempRoot, [StringComparison]::OrdinalIgnoreCase))
    if ($inBuilds) {
        if ($full -match '\\_vault\\') { return 'inside a _vault folder' }
        $ext = [System.IO.Path]::GetExtension($full).ToLowerInvariant()
        if ($recordExt -contains $ext) { return 'record-type file inside builds\' }
        if ($full -match '\\_preview\\' -and -not $full.EndsWith('.view.blend', [StringComparison]::OrdinalIgnoreCase)) { return 'inside _preview but not a .view.blend' }
    }
    return $null
}

# ---- freshness (2026-11-20): a manifest is a snapshot of one moment's keep set.  Before ANYTHING is deleted the recorded succession is asked whether this manifest
# still matches it (python -m factory.storage check-manifest).  A manifest made before the current candidate existed, or listing a file of a project that is kept
# now, stops the whole run here.  The check failing to RUN also stops it: an unanswered question is not permission.
function Assert-FreshManifest([string]$ManifestPath) {
    $repoRoot = Split-Path -Parent $PSScriptRoot
    $py = if ($env:AF_PYTHON) { $env:AF_PYTHON } else { 'python' }
    Push-Location $repoRoot
    try {
        $out = & $py -B -m factory.storage check-manifest --manifest $ManifestPath 2>&1 | Out-String
        $code = $LASTEXITCODE
    } catch {
        $out = "$_"; $code = 99
    } finally { Pop-Location }
    if ($code -ne 0) {
        Write-Host $out
        throw "STALE OR UNCHECKED MANIFEST (exit $code): nothing was deleted. Write a fresh manifest and have it approved before running this again."
    }
    Write-Host "manifest freshness: current (checked against the recorded succession)"
}
if (-not (Test-Path -LiteralPath $Manifest)) { throw "manifest not found: $Manifest" }
Assert-FreshManifest $Manifest
$m = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
$before = Get-FreeGB
Write-Host ("Free space on C: before = {0} GB; manifest lists {1} files / {2} GB" -f $before, $m.totals.delete_files, $m.totals.delete_gb)
$done = 0; $bytes = 0L; $skipped = New-Object System.Collections.Generic.List[string]; $missing = 0
$sw = [System.Diagnostics.Stopwatch]::StartNew()
foreach ($e in $m.delete) {
    $p = [string]$e.path
    $why = Test-Allowed $p
    if ($why) { $skipped.Add("REFUSED ($why): $p"); continue }
    if (-not (Test-Path -LiteralPath $p -PathType Leaf)) { $missing++; continue }
    $len = (Get-Item -LiteralPath $p -Force).Length
    if ($len -ne [int64]$e.bytes) { $skipped.Add("SIZE CHANGED ($len != $($e.bytes)): $p"); continue }
    if ($PSCmdlet.ShouldProcess($p, 'delete')) {
        Remove-Item -LiteralPath $p -Force
        $done++; $bytes += $len
        if ($done % 2000 -eq 0) { Write-Host ("  deleted {0} files, {1} GB, {2:N0}s" -f $done, [math]::Round($bytes / 1GB, 2), $sw.Elapsed.TotalSeconds) }
    }
}
$after = Get-FreeGB
$summary = "deleted $done files ($([math]::Round($bytes / 1GB, 2)) GB); already missing $missing; skipped/refused $($skipped.Count); free before $before GB, after $after GB"
Write-Host $summary
$lines = @("run at $(Get-Date -Format s)", $summary) + $skipped
$lines | Set-Content -LiteralPath $Log -Encoding utf8
# ---- receipt (2026-11-20): what is actually gone, measured from the files, written beside the manifest where `python -m factory.storage status` reads it
if (-not $WhatIfPreference) {
    $repoRoot = Split-Path -Parent $PSScriptRoot
    $py = if ($env:AF_PYTHON) { $env:AF_PYTHON } else { 'python' }
    Push-Location $repoRoot
    try { & $py -B -m factory.storage verify-reclaim --manifest $Manifest --out ($Manifest + '.receipt.json') | Out-Null; Write-Host "receipt: $Manifest.receipt.json" }
    catch { Write-Host "receipt NOT written: $_" }
    finally { Pop-Location }
}
if ($skipped.Count -gt 0) { Write-Host "First skipped entries:"; $skipped | Select-Object -First 10 | ForEach-Object { Write-Host "  $_" } }
