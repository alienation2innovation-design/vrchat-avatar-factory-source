# Superseded Unity ship-project reclaim (a PERSON runs this; see tools/unity_project_reclaim.py which writes the manifest).
# Usage:  pwsh tools/disk_reclaim_unity.ps1 -Manifest <manifest.json> [-Apply]
# Without -Apply it only prints what it would delete. It deletes EXACTLY the folders listed in the manifest and nothing else.
# It refuses the whole run (before deleting anything) when the manifest lists a kept project, a path outside builds\_unity, or a
# project a running Unity Editor has open; it prints the measured free space before and after, and it can be run again after an
# interruption (folders already gone are skipped). Afterwards: python -m tools.unity_project_reclaim --verify <manifest.json>
param(
    [Parameter(Mandatory = $true)][string]$Manifest,
    [switch]$Apply
)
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
Assert-FreshManifest ((Resolve-Path -LiteralPath $Manifest).Path)
$m = Get-Content -Raw $Manifest | ConvertFrom-Json
if ($m.schema -ne "af-unity-project-reclaim/1") { throw "not a unity-project reclaim manifest: $($m.schema)" }
$kept = @()
if ($m.current_candidate_kept) { $kept += $m.current_candidate_kept }
if ($m.kept) { $kept += ($m.kept.PSObject.Properties | ForEach-Object { $_.Name }) }
$kept = $kept | Sort-Object -Unique
Write-Host "kept (never deleted): $($kept -join ', ')"
$root = "C:\Projects\vrchat-avatar-factory\builds\_unity\"
$unity = (Get-CimInstance Win32_Process -Filter "Name LIKE 'Unity%'" | ForEach-Object { $_.CommandLine }) -join "`n"
foreach ($row in $m.delete) {
    $leaf = Split-Path $row.path -Leaf
    if ($kept -contains $leaf) { throw "manifest lists the kept project $leaf - refusing the whole run" }
    $full = [System.IO.Path]::GetFullPath($row.path)
    if (-not $full.StartsWith($root, [System.StringComparison]::OrdinalIgnoreCase)) { throw "manifest lists a path outside builds\_unity: $full - refusing the whole run" }
    if ($unity -and $unity.ToLower().Contains($full.ToLower())) { throw "a Unity Editor has $leaf open - close it first; nothing was deleted" }
}
$before = (Get-PSDrive C).Free
Write-Host ("free before: {0:N2} GB" -f ($before / 1GB))
$total = 0
foreach ($row in $m.delete) {
    if (-not (Test-Path -LiteralPath $row.path)) { Write-Host "already gone: $($row.path)"; continue }
    $gb = [math]::Round($row.bytes / 1GB, 2)
    $total += $row.bytes
    if ($Apply) {
        Write-Host "deleting $($row.path) ($gb GB)"
        Remove-Item -LiteralPath $row.path -Recurse -Force -Confirm:$false
    } else {
        Write-Host "would delete $($row.path) ($gb GB)"
    }
}
$gbTotal = $total / 1GB
$verb = if ($Apply) { "listed and removed" } else { "reclaimable" }
Write-Host ("{0}: {1:N2} GB" -f $verb, $gbTotal)
if ($Apply) { Write-Host ("free after: {0:N2} GB (measured change {1:N2} GB)" -f ((Get-PSDrive C).Free / 1GB), (((Get-PSDrive C).Free - $before) / 1GB)) }
