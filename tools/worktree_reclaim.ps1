<#
.SYNOPSIS
  PERSON-RUN removal of the DISPOSABLE worktrees named in a tools/worktree_reclaim_manifest.py manifest.  Nothing else.

.DESCRIPTION
  Reads the manifest, takes ONLY entries with class DISPOSABLE (clean tree, no commits outside the base branches, no
  builds/ of its own), re-checks each one at run time (directory exists, `git status --porcelain` empty, the branch
  still has no unique commits, builds/ is absent or a junction, no ignored files beyond build caches), and runs `git worktree remove <path>` (no --force: git itself refuses a tree with modified or untracked files).
  Any entry that fails a re-check is skipped and logged; the script never touches UNIQUE_COMMITS, DIRTY, HAS_BUILDS
  or ACTIVE entries, never deletes a branch, and (without -IncludeArchivedBuilds, below) never recurses into a builds/ tree.  -WhatIf lists without removing.

  -IncludeBranchPreserved (2026-11-06) also takes entries with class BRANCH_PRESERVED: finished worker checkouts whose every commit is
  the tip of a named local branch.  Each is re-checked at run time (still clean, no builds/, HEAD still attached to that branch and equal
  to its tip, not locked, no running process naming the path) and removed with the same `git worktree remove` (no --force).  The branch is
  never deleted, so `git worktree add <path> <branch>` restores the files; after each removal the script confirms the branch still
  resolves to the same commit.  LOCKED, IN_USE and FOREIGN_OWNER entries are never touched.

  -IncludeArchivedBuilds (2026-11-06) also takes the manifest's `archived_builds_candidates`: the builds\ DIRECTORY (only that directory,
  never the checkout) of a HAS_BUILDS worktree that has a passing FULL release receipt (tools\milestone_archive.py release-assemble).
  For EACH tree, immediately before removing it, the script runs
      python -m tools.milestone_archive release-revalidate --receipt <receipt>
  from the checkout this script lives in, and removes the tree only on exit code 0 (receipt is a full-verification receipt, archive
  present with the receipt's sha256, source tree re-hashed and equal to the receipt, no protected artifact, not locked, no running
  process naming it).  Any other exit code skips the tree and logs the reasons.  The removal is `Remove-Item -Recurse` WITHOUT -Force:
  a read-only or held file stops it and the tree is left as it is (reported, restorable from its archive).  Each removal is logged as
      builds-remove-start path="..." free_bytes=N      (free space measured before)
      builds-remove-end   path="..." free_bytes=N result=removed|partial-or-failed      (free space measured after)
  and `python -m tools.milestone_archive release-status --log <this log>` reports removed / partial / untouched trees and the measured
  free-space change.  -WhatIf runs the revalidation and lists what would be removed, removing nothing.

.EXAMPLE
  powershell -NoProfile -File tools\worktree_reclaim.ps1 -Manifest C:\Projects\vrchat-avatar-factory\builds\_preserve\reclaim\worktree-reclaim-2026-11-04.json -WhatIf
  powershell -NoProfile -File tools\worktree_reclaim.ps1 -Manifest ...\worktree-reclaim-2026-11-04.json -Log ...\worktree-reclaim-2026-11-04.run-log.txt
  powershell -NoProfile -File tools\worktree_reclaim.ps1 -Manifest ...\worktree-reclaim-2026-11-06.json -IncludeArchivedBuilds -WhatIf
#>
param(
    [Parameter(Mandatory = $true)][string]$Manifest,
    [string]$Log = "",
    [switch]$WhatIf,
    [switch]$IncludeBranchPreserved,
    [switch]$IncludeArchivedBuilds
)
$ErrorActionPreference = 'Stop'
$repo = 'C:\Projects\vrchat-avatar-factory'
if (-not (Test-Path -LiteralPath $Manifest)) { throw "manifest not found: $Manifest" }
if ($Log -eq "") { $Log = [System.IO.Path]::ChangeExtension($Manifest, ".run-log.txt") }
$m = Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json
if ($m.schema -ne 'af-worktree-reclaim-manifest/1') { throw "not a worktree reclaim manifest: $($m.schema)" }
$bases = @($m.bases)
$removed = 0; $skipped = 0; $bytes = 0
function Note([string]$s) { $line = ((Get-Date).ToUniversalTime().ToString("s") + "Z " + $s); Add-Content -LiteralPath $Log -Value $line; Write-Host $line }
Note ("start manifest=" + $Manifest + " whatif=" + $WhatIf + " includeBranchPreserved=" + $IncludeBranchPreserved + " includeArchivedBuilds=" + $IncludeArchivedBuilds + " free_gb_before=" + [math]::Round((Get-PSDrive C).Free / 1GB, 1))
foreach ($w in $m.worktrees) {
    $isBP = ($w.class -eq 'BRANCH_PRESERVED') -and $IncludeBranchPreserved
    if ($w.class -ne 'DISPOSABLE' -and -not $isBP) { continue }
    $p = $w.path
    if (-not (Test-Path -LiteralPath $p)) { Note ("skip (gone)         " + $p); $skipped++; continue }
    if ($p -eq $repo -or $p -eq (Get-Location).Path) { Note ("skip (active)       " + $p); $skipped++; continue }
    $b = Join-Path $p 'builds'
    if ((Test-Path -LiteralPath $b) -and -not ((Get-Item -LiteralPath $b).Attributes -band [IO.FileAttributes]::ReparsePoint)) { Note ("skip (has builds/)  " + $p); $skipped++; continue }
    $st = & git -C $p status --porcelain --untracked-files=all --ignored 2>$null
    if ($LASTEXITCODE -ne 0) { Note ("skip (git status failed) " + $p); $skipped++; continue }
    # ignored files are work too (a clean `git status` says nothing about them): only build caches are tolerated
    $real = @($st | Where-Object { -not ($_ -match '__pycache__|\.pytest_cache|\.ruff_cache|\.mypy_cache') })
    if ($real.Count -gt 0) { Note ("skip (dirty/untracked/ignored files now: " + $real.Count + ") " + $p); $skipped++; continue }
    $head = (& git -C $p rev-parse HEAD 2>$null).Trim()
    $branch = ''
    if ($isBP) {
        $branch = (& git -C $p symbolic-ref -q HEAD 2>$null)
        if ($LASTEXITCODE -ne 0 -or -not $branch) { Note ("skip (HEAD is detached now) " + $p); $skipped++; continue }
        $branch = $branch.Trim()
        $tip = (& git -C $repo rev-parse --verify -q $branch 2>$null)
        if ($LASTEXITCODE -ne 0 -or $tip.Trim() -ne $head) { Note ("skip (branch " + $branch + " no longer holds HEAD) " + $p); $skipped++; continue }
        $locked = $false; $cur = ''
        foreach ($line in (& git -C $repo worktree list --porcelain)) {
            if ($line -like 'worktree *') { $cur = $line.Substring(9) }
            elseif ($line -like 'locked*' -and ([System.IO.Path]::GetFullPath($cur) -ieq [System.IO.Path]::GetFullPath($p))) { $locked = $true }
        }
        if ($locked) { Note ("skip (locked now)   " + $p); $skipped++; continue }
        $inUse = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -and ($_.CommandLine.ToLower().Contains($p.ToLower()) -or $_.CommandLine.ToLower().Contains($p.ToLower().Replace([string][char]92, '/'))) })
        if ($inUse.Count -gt 0) { Note ("skip (a running process names it: pid " + $inUse[0].ProcessId + ") " + $p); $skipped++; continue }
    } else {
        $args = @('rev-list', '--count', $head)
        foreach ($base in $bases) { & git -C $repo rev-parse --verify -q $base *> $null; if ($LASTEXITCODE -eq 0) { $args += ('^' + $base) } }
        $unique = (& git -C $repo @args 2>$null).Trim()
        if ($unique -ne '0') { Note ("skip (unique commits now: " + $unique + ") " + $p); $skipped++; continue }
    }
    if ($WhatIf) { Note ("would remove        " + $p + " (" + [math]::Round($w.bytes / 1GB, 2) + " GB)"); $bytes += $w.bytes; continue }
    & git -C $repo worktree remove $p
    if ($LASTEXITCODE -eq 0 -and -not (Test-Path -LiteralPath $p)) {
        Note ("removed             " + $p + " (" + [math]::Round($w.bytes / 1GB, 2) + " GB)"); $removed++; $bytes += $w.bytes
        if ($isBP) {
            $after = (& git -C $repo rev-parse --verify -q $branch 2>$null)
            if ($LASTEXITCODE -ne 0 -or $after.Trim() -ne $head) { Note ("ERROR: " + $branch + " does not resolve to " + $head + " after removing " + $p + " - stopping"); throw "branch check failed after removal" }
            Note ("branch kept          " + $branch + " = " + $head + "  (restore: git worktree add `"" + $p + "`" " + $branch.Replace('refs/heads/', '') + ")")
        }
    }
    else { Note ("FAILED              " + $p); $skipped++ }
}
$buildsRemoved = 0; $buildsSkipped = 0; $buildsWould = 0
if ($IncludeArchivedBuilds) {
    # ONLY the builds\ directory of each listed worktree, and only after the Python revalidation says, at this moment, that the tree still equals its full receipt.
    $toolRoot = Split-Path -Parent $PSScriptRoot
    function FreeBytes([string]$path) { return (New-Object System.IO.DriveInfo ([System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($path)))).AvailableFreeSpace }
    foreach ($c in @($m.archived_builds_candidates)) {
        if ($null -eq $c) { continue }
        $p = [string]$c.path; $b = [string]$c.builds; $r = [string]$c.receipt
        if (-not $p -or -not $b -or -not $r) { Note ("builds-skip (incomplete manifest entry)"); $buildsSkipped++; continue }
        if ([System.IO.Path]::GetFullPath($b) -ine [System.IO.Path]::GetFullPath((Join-Path $p 'builds'))) { Note ("builds-skip (not <worktree>\builds) " + $b); $buildsSkipped++; continue }
        if ($p -ieq $repo -or $p -ieq (Get-Location).Path -or $p -ieq $toolRoot) { Note ("builds-skip (active checkout) " + $b); $buildsSkipped++; continue }
        if (-not (Test-Path -LiteralPath $b)) { Note ("builds-skip (already gone) " + $b); $buildsSkipped++; continue }
        if ((Get-Item -LiteralPath $b -Force).Attributes -band [IO.FileAttributes]::ReparsePoint) { Note ("builds-skip (a junction, not this worktree's own tree) " + $b); $buildsSkipped++; continue }
        $out = @(); $code = 99
        Push-Location -LiteralPath $toolRoot
        try { $out = @(& python -m tools.milestone_archive release-revalidate --receipt $r); $code = $LASTEXITCODE }
        catch { $out = @("the revalidation could not be run: " + $_.Exception.Message); $code = 99 }
        finally { Pop-Location }
        foreach ($l in $out) { Note ("  revalidate: " + $l) }
        if ($code -ne 0) { Note ("builds-skip (revalidation refused, exit " + $code + ") " + $b); $buildsSkipped++; continue }
        # the answer must be about THIS directory: a manifest entry that pairs one worktree with another tree's receipt is never acted on
        $answered = $false
        foreach ($l in $out) { if (([string]$l).StartsWith('ELIGIBLE ') -and ([System.IO.Path]::GetFullPath(([string]$l).Substring(9).Trim()) -ieq [System.IO.Path]::GetFullPath($b))) { $answered = $true } }
        if (-not $answered) { Note ("builds-skip (the revalidation did not answer ELIGIBLE for this directory) " + $b); $buildsSkipped++; continue }
        if ($WhatIf) { Note ("would remove builds  " + $b + " (" + $c.files + " files; restorable from " + $c.archive + ")"); $buildsWould++; continue }
        $before = FreeBytes $b
        Note ('builds-remove-start path="' + $b + '" free_bytes=' + $before)
        $err = ''
        # ONLY the disposable files of the receipt's inventory (binaries, renders, caches).  The run's records (.json / .jsonl / .log / .md / .sha256) and the folders
        # stay on disk: the retention rule keeps the manifests and evidence records of every run.  The list comes from the receipt that was just revalidated.
        $list = @(); $lcode = 99
        Push-Location -LiteralPath $toolRoot
        try { $list = @(& python -m tools.milestone_archive release-removal-list --receipt $r); $lcode = $LASTEXITCODE } catch { $err = $_.Exception.Message } finally { Pop-Location }
        $bFull = [System.IO.Path]::GetFullPath($b).TrimEnd([char]92) + [char]92
        $left = 0
        if ($lcode -ne 0) { $err = 'the removal list could not be read (exit ' + $lcode + ')'; $left = 1 }
        else {
            foreach ($f in $list) {
                $ff = [System.IO.Path]::GetFullPath([string]$f)
                if (-not $ff.StartsWith($bFull, [System.StringComparison]::OrdinalIgnoreCase)) { $err = 'a listed file is outside this builds directory: ' + $ff; $left++; break }
                # extended-length form: Windows PowerShell cannot remove a path deeper than MAX_PATH otherwise.  No -Force: a read-only or held file stops the removal.
                try { Remove-Item -LiteralPath ('\\?\' + $ff) -Confirm:$false -ErrorAction Stop } catch { $err = $_.Exception.Message; $left++; break }
            }
            if ($left -eq 0) { foreach ($f in $list) { if (Test-Path -LiteralPath ('\\?\' + [System.IO.Path]::GetFullPath([string]$f))) { $left++ } } }
        }
        $after = FreeBytes $p
        $result = 'removed'
        if ($left -gt 0) { $result = 'partial-or-failed' }
        Note ('builds-remove-end path="' + $b + '" free_bytes=' + $after + ' result=' + $result)
        if ($result -eq 'removed') { $buildsRemoved++; Note ("builds removed       " + $b + " measured_free_space_change_bytes=" + ($after - $before) + " restorable_from=" + $c.archive) }
        else { $buildsSkipped++; Note ("builds NOT fully removed " + $b + " (" + $err + "); restorable from " + $c.archive + "; see: python -m tools.milestone_archive release-status --log <this log>") }
    }
}
if (-not $WhatIf) { & git -C $repo worktree prune }
Note ("done removed=" + $removed + " skipped=" + $skipped + " gb=" + [math]::Round($bytes / 1GB, 2) + " builds_removed=" + $buildsRemoved + " builds_would_remove=" + $buildsWould + " builds_skipped=" + $buildsSkipped + " free_gb_now=" + [math]::Round((Get-PSDrive C).Free / 1GB, 1))
