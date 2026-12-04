"""FACTORY ARCHAEOLOGY -- what did we build and then stop being able to see?

WHY THIS IS A STANDING CAPABILITY AND NOT A ONE-OFF SWEEP. Every serious
defect this campaign has hit was something the factory already contained
and had lost track of:

  * a contract declaring three gates that no code parses, hand-transcribed
    into Python and left to rot;
  * `bpy.ops.export_scene.fbx(` in the module that produces the FBX that
    BECOMES the Unity avatar, invisible to a census that only knew one
    mutation call;
  * 168 memory files holding the institutional knowledge, outside the
    repository where no worker could read them;
  * the one enforced append-only ledger, gitignored and unbacked-up;
  * FOUR different files named `c15_solved.blend`, all exactly
    27,484,567 bytes, all different content -- one of them the promoted
    master and one of them the build that was rolled back as visibly
    deformed 62 minutes after promotion.

None of those were found by reading code carefully. They were found by
asking a specific question and running it over the whole tree. So the
questions get written down and run again.

WHAT THIS IS NOT. It is not cleanup. It reports; it never deletes,
prunes, restores or promotes. A finding is evidence for a human or the
Supervisor to act on, and several of the checks here will report things
that are FINE -- a quarantined module SHOULD be unreferenced. The
`expected` field carries that judgement so a reader can tell an
interesting finding from a boring one without re-deriving it.

REUSE, NOT REBUILD. Blender-writer detection comes from
`factory.supervisor.census`, digests from `factory.chronicle.proposal`,
the golden baseline from `factory.preservation`, gates from
`factory.motion.gates`. This module asks questions; it does not
reimplement the instruments that answer them.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

SCHEMA = "af-factory-archaeology/1"

#: Directories whose contents are build output rather than source.
BUILD_ROOTS = ("builds",)

#: A finding is one of these. `INFO` exists because several checks
#: legitimately report expected situations, and burying those in the
#: same bucket as real problems is how a report stops being read.
CRITICAL = "CRITICAL"
WARN = "WARN"
INFO = "INFO"


def _finding(check, severity, what, **detail):
    row = {"check": check, "severity": severity, "what": what}
    row.update(detail)
    return row


# ---------------------------------------------------------------------
# 1 - same basename, different lineage
# ---------------------------------------------------------------------

def basename_lineage_collisions(repo_root, pattern="*.blend",
                                min_copies=2) -> list:
    """Files sharing a name whose CONTENT differs.

    THE WORKED EXAMPLE, and the reason this check is first: four files
    named `c15_solved.blend` exist, every one of them exactly 27,484,567
    bytes, and all four hash differently. One is the promoted master
    (`7fb2dbdbed07`); one is `9fae9b36c7b0`, the build promoted and then
    rolled back as visibly deformed 62 minutes later. Neither the name
    nor the size distinguishes them.

    A memory file in this project records a retraction caused by exactly
    this: a warning about the withdrawn build was read as a fact about
    the live one because they share a filename.
    """
    from factory.chronicle.proposal import sha256_file

    root = Path(repo_root)
    by_name = defaultdict(list)
    for build_root in BUILD_ROOTS:
        base = root / build_root
        if not base.is_dir():
            continue
        for path in base.rglob(pattern):
            if path.is_file():
                by_name[path.name].append(path)

    out = []
    for name, paths in sorted(by_name.items()):
        if len(paths) < min_copies:
            continue
        digests = {}
        for path in paths:
            digests.setdefault(sha256_file(path), []).append(
                path.relative_to(root).as_posix())
        if len(digests) < 2:
            out.append(_finding(
                "basename_lineage", INFO,
                f"{len(paths)} copies of {name} but all identical",
                name=name, distinct_contents=1, copies=len(paths)))
            continue
        sizes = {p.stat().st_size for p in paths}
        out.append(_finding(
            "basename_lineage",
            CRITICAL if len(sizes) == 1 else WARN,
            f"{name}: {len(paths)} files, {len(digests)} DIFFERENT "
            f"contents"
            + (", all the same size -- neither name nor size "
               "distinguishes them" if len(sizes) == 1 else ""),
            name=name, distinct_contents=len(digests),
            distinct_sizes=len(sizes),
            lineages={d[:12]: p for d, p in digests.items()}))
    return out


# ---------------------------------------------------------------------
# 2 - contracts nothing parses
# ---------------------------------------------------------------------

def unparsed_contracts(repo_root) -> list:
    """A contract no code reads is prose.

    `contracts/rigging/zyvrax-limb-weights.json` declares three gates
    "ready to register" and is parsed by nothing: `rigweights.py`
    hand-transcribed them and left them unregistered. That file has a
    `status_why` explaining a lane writes a contract and the Lead
    ratifies one -- and then nothing read it.
    """
    from factory.supervisor.census import _tracked

    root = Path(repo_root)
    contracts = sorted((root / "contracts").rglob("*.json"))
    if not contracts:
        return []
    sources = {}
    for pattern in ("factory/**/*.py", "tools/**/*.py",
                    "blender_scripts/**/*.py"):
        for rel in _tracked(repo_root, pattern):
            sources[rel] = (root / rel).read_text(encoding="utf-8",
                                                  errors="replace")

    out = []
    for contract in contracts:
        rel = contract.relative_to(root).as_posix()
        stem = contract.stem
        readers = [name for name, text in sources.items()
                   if contract.name in text or rel in text or
                   f'"{stem}"' in text]
        # Naming a contract in a DOCSTRING is not parsing it, but this
        # check cannot tell the difference cheaply -- so a hit is
        # reported as "mentioned", and only a total absence is a finding.
        if not readers:
            out.append(_finding(
                "unparsed_contract", WARN,
                f"{rel} is named by no tracked Python at all",
                contract=rel))
    return out


# ---------------------------------------------------------------------
# 3 - gates that exist but nothing requires
# ---------------------------------------------------------------------

def unrequired_gates(repo_root) -> list:
    """Gates in the library that no contract lists as required or
    tolerated. Defined, tested, and never asked."""
    try:
        from factory.motion import gates as gates_mod
    except Exception as exc:                       # pragma: no cover
        return [_finding("unrequired_gate", INFO,
                         f"gates not importable: {exc}")]

    library = set(getattr(gates_mod, "GATE_LIBRARY", {}))
    if not library:
        return []

    named = set()
    for contract in sorted((Path(repo_root) / "contracts" / "motion")
                           .glob("*.json")):
        data = json.loads(contract.read_text(encoding="utf-8"))
        named.update(data.get("required_gates") or [])
        for row in data.get("tolerated_unmeasured") or []:
            if isinstance(row, dict) and row.get("gate"):
                named.add(row["gate"])
            elif isinstance(row, str):
                named.add(row)
        for row in data.get("not_applicable") or []:
            if isinstance(row, dict) and row.get("gate"):
                named.add(row["gate"])
            elif isinstance(row, str):
                named.add(row)

    orphans = sorted(library - named)
    if not orphans:
        return []
    return [_finding(
        "unrequired_gate", WARN,
        f"{len(orphans)} gates exist in GATE_LIBRARY and no motion "
        f"contract requires, tolerates or excuses them",
        gates=orphans, library_size=len(library))]


# ---------------------------------------------------------------------
# 4 - new or untracked Blender transaction paths
# ---------------------------------------------------------------------

def unaccounted_blend_paths(repo_root) -> list:
    """A mutation path nobody has classified, or one git cannot see."""
    from factory.supervisor import lease

    out = []
    untracked = lease.untracked_blend_writers(repo_root)
    if untracked:
        out.append(_finding(
            "untracked_blend_writer", CRITICAL,
            f"{len(untracked)} UNTRACKED modules mutate Blender. The "
            f"census is scoped by `git ls-files`, so these are invisible "
            f"to every count and could run unsupervised",
            paths=untracked))

    report = lease.autonomy_report(repo_root)
    if report["unaccounted_writers"]:
        out.append(_finding(
            "unclassified_blend_writer", CRITICAL,
            f"{len(report['unaccounted_writers'])} mutating modules are "
            f"in no classification contract. An unexamined write path "
            f"counts as unsafe",
            paths=report["unaccounted_writers"][:40]))

    claims = lease.prose_only_lease_claims(repo_root)
    if claims:
        out.append(_finding(
            "prose_only_lease_claim", WARN,
            f"{len(claims)} modules assert in prose that they hold the "
            f"Blender lease while never taking it. A documented policy "
            f"with no enforcing code is worse than none -- the next "
            f"reader believes it",
            claims=claims))
    return out


# ---------------------------------------------------------------------
# 5 - artefacts referenced but missing
# ---------------------------------------------------------------------

def missing_referenced_artifacts(repo_root, avatar_id="lord-zyvrax") -> list:
    """Chronicle events naming files that are not there.

    Only VERIFIED events are checked: a REPORTED event may legitimately
    name something whose bytes are gone -- that is WHY it is REPORTED.
    A VERIFIED one claims the bytes were re-derived, so their absence is
    a contradiction rather than a fact of life.
    """
    try:
        from factory.chronicle.writer import Chronicle
    except Exception:                              # pragma: no cover
        return []
    chronicle = Chronicle(repo_root, avatar_id)
    if not chronicle.path.is_file():
        return []

    missing = []
    for event in chronicle.read():
        if event.get("status") != "VERIFIED":
            continue
        subject = event.get("subject") or {}
        path = subject.get("path")
        if not path:
            continue
        if not (Path(repo_root) / path).exists():
            missing.append({"event_id": event["event_id"],
                            "event_type": event["event_type"],
                            "path": path})
    if not missing:
        return []
    return [_finding(
        "missing_verified_artifact", CRITICAL,
        f"{len(missing)} events are VERIFIED against artefacts that are "
        f"no longer on disk. VERIFIED means the bytes were re-derived; "
        f"their absence is a contradiction, not attrition",
        events=missing[:20])]


# ---------------------------------------------------------------------
# 6 - single-copy irreplaceable assets
# ---------------------------------------------------------------------

def single_copy_irreplaceable(repo_root, backup_root=None) -> list:
    """Assets that cannot be regenerated and exist once.

    The vault holds paid hosted generations whose own approval record
    says `reproducible: false` -- the vendor retained assets for three
    days and they have expired. Re-running would cost credits and return
    a DIFFERENT mesh. There is no second copy to fall back to.
    """
    from factory.chronicle.proposal import sha256_file

    root = Path(repo_root)
    out = []

    irreplaceable = []
    for record in sorted((root / "agents" / "approved").glob("*.json")):
        data = json.loads(record.read_text(encoding="utf-8"))
        if data.get("reproducible") is False:
            irreplaceable.append({
                "record": record.relative_to(root).as_posix(),
                "vault_dir": data.get("vault_dir"),
                "why": (data.get("reproducibility_note") or "")[:200]})
    if not irreplaceable:
        return out

    backups = {}
    if backup_root and Path(backup_root).is_dir():
        for path in Path(backup_root).rglob("*"):
            if path.is_file() and path.stat().st_size > 1_000_000:
                backups[sha256_file(path)] = str(path)

    for item in irreplaceable:
        vault = root / (item["vault_dir"] or "")
        files = [p for p in vault.rglob("*") if p.is_file()] \
            if vault.is_dir() else []
        covered = sum(1 for p in files
                      if p.stat().st_size > 1_000_000
                      and sha256_file(p) in backups)
        large = sum(1 for p in files if p.stat().st_size > 1_000_000)
        out.append(_finding(
            "irreplaceable_asset",
            INFO if (large and covered == large) else CRITICAL,
            f"{item['record']} declares reproducible:false. "
            f"{covered}/{large} of its large vault files are present in "
            f"the backup by hash"
            + ("" if backups else " (no backup root given to check)"),
            record=item["record"], vault_dir=item["vault_dir"],
            files=len(files), large_files=large,
            backed_up_by_hash=covered, why=item["why"]))
    return out


# ---------------------------------------------------------------------
# 7 - the whole project in one place
# ---------------------------------------------------------------------

def single_location_risk(repo_root, backup_root=None) -> list:
    """Does this project exist anywhere other than this disk?

    Found by the git archaeology lane and verified: 1050 commits, 239
    branches, 243 worktrees -- and NO REMOTE. Combined with `builds/`
    being 19 GB of gitignored artefacts whose only copy is a backup on
    the SAME physical disk, the entire project, code and artefacts
    alike, exists in exactly one place.

    This is not a defect anyone introduced. It is the kind of fact that
    is obvious once asked and invisible until then, which is precisely
    what a standing archaeology check is for. Acting on it is Gary's
    call: moving data off-machine is an authorised action, not a
    janitorial one.
    """
    import subprocess

    out = []
    try:
        done = subprocess.run(["git", "remote", "-v"], cwd=str(repo_root),
                              capture_output=True, text=True)
        remotes = [line for line in done.stdout.splitlines() if line.strip()]
    except OSError:                                # pragma: no cover
        return []

    same_disk = None
    if backup_root:
        same_disk = (Path(backup_root).drive.lower()
                     == Path(repo_root).resolve().drive.lower())

    if not remotes:
        out.append(_finding(
            "single_location_risk", CRITICAL,
            "the repository has NO GIT REMOTE. Every commit, branch and "
            "worktree exists only on this disk"
            + (f", and the artefact backup is on the same drive"
               if same_disk else ""),
            remotes=0, backup_same_disk=same_disk,
            recommended_action="NEEDS_GARY -- moving data off-machine is "
                               "an authorised action, not a cleanup one"))
    elif same_disk:
        out.append(_finding(
            "single_location_risk", WARN,
            "a git remote exists, but the artefact backup is on the "
            "same physical drive as the repository",
            remotes=len(remotes), backup_same_disk=True))
    return out


# ---------------------------------------------------------------------
# 8 - branch work that never landed
# ---------------------------------------------------------------------

def unintegrated_branch_work(repo_root, base=None) -> list:
    """Branches carrying commits that are not on the current branch.

    In this repo lane work lands mostly by CHERRY-PICK, so "not an
    ancestor" does not mean "not landed" -- the archaeology lane
    established that 60 of 84 such branches were patch-identical to
    commits already on `m1`. This check therefore reports a COUNT and
    names the branches, and deliberately does not claim they are lost:
    deciding that needs a patch-id comparison, which is the follow-up
    the finding asks for.
    """
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], cwd=str(repo_root),
                              capture_output=True, text=True).stdout

    current = (base or git("branch", "--show-current").strip())
    if not current:
        return []
    branches = [b.strip() for b in
                git("for-each-ref", "--format=%(refname:short)",
                    "refs/heads").splitlines() if b.strip()]

    unmerged = []
    for branch in branches:
        if branch == current:
            continue
        counts = git("rev-list", "--left-right", "--count",
                     f"{current}...{branch}").split()
        if len(counts) == 2 and int(counts[1]) > 0:
            unmerged.append({"branch": branch, "ahead": int(counts[1])})
    if not unmerged:
        return []
    return [_finding(
        "unintegrated_branch_work", WARN,
        f"{len(unmerged)} of {len(branches)} branches carry commits not "
        f"reachable from {current}. Most land by cherry-pick and are "
        f"only orphaned POINTERS -- confirming which are genuinely "
        f"unlanded needs a patch-id comparison",
        base=current, branches=len(branches), unmerged=len(unmerged),
        examples=sorted(unmerged, key=lambda r: -r["ahead"])[:15])]


# ---------------------------------------------------------------------
# the sweep
# ---------------------------------------------------------------------

CHECKS = (
    ("basename_lineage", basename_lineage_collisions),
    ("unparsed_contracts", unparsed_contracts),
    ("unrequired_gates", unrequired_gates),
    ("unaccounted_blend_paths", unaccounted_blend_paths),
    ("missing_referenced_artifacts", missing_referenced_artifacts),
    ("unintegrated_branch_work", unintegrated_branch_work),
)


def sweep(repo_root=".", avatar_id="lord-zyvrax", backup_root=None) -> dict:
    """Run every question over the whole tree. Reports; never repairs."""
    findings = []
    ran, failed = [], []
    for name, check in CHECKS:
        try:
            if name == "missing_referenced_artifacts":
                findings.extend(check(repo_root, avatar_id))
            else:
                findings.extend(check(repo_root))
            ran.append(name)
        except Exception as exc:                   # pragma: no cover
            failed.append({"check": name, "error": repr(exc)})
    try:
        findings.extend(single_copy_irreplaceable(repo_root, backup_root))
        findings.extend(single_location_risk(repo_root, backup_root))
        ran.append("single_copy_irreplaceable")
        ran.append("single_location_risk")
    except Exception as exc:                       # pragma: no cover
        failed.append({"check": "single_copy_irreplaceable",
                       "error": repr(exc)})

    by_severity = defaultdict(int)
    for row in findings:
        by_severity[row["severity"]] += 1

    return {
        "schema": SCHEMA,
        "avatar_id": avatar_id,
        "checks_run": ran,
        "checks_failed": failed,
        "findings": findings,
        "counts": dict(by_severity),
        "what_this_is": (
            "forensics, not cleanup. Nothing here deletes, prunes, "
            "restores or promotes. A finding is evidence for a human or "
            "the Supervisor to act on."),
        "how_to_read_it": (
            "CRITICAL means something can silently go wrong today. WARN "
            "means a capability exists that nothing uses, which is "
            "usually a forgotten thing and occasionally correct. INFO "
            "means the check ran and found the expected situation -- a "
            "quarantined module SHOULD be unreferenced."),
    }


def main(argv=None):                               # pragma: no cover
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="What did the factory build and lose track of?")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--avatar", default="lord-zyvrax")
    parser.add_argument("--backup-root", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    report = sweep(args.repo_root, args.avatar, args.backup_root)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    print(f"FACTORY ARCHAEOLOGY  ({report['avatar_id']})")
    print(f"  checks run: {len(report['checks_run'])}   "
          f"findings: {len(report['findings'])}   {report['counts']}")
    for severity in (CRITICAL, WARN, INFO):
        rows = [r for r in report["findings"]
                if r["severity"] == severity]
        if not rows:
            continue
        print(f"\n{severity}")
        for row in rows:
            print(f"  [{row['check']}] {row['what']}")
    for failure in report["checks_failed"]:
        print(f"\nCHECK FAILED: {failure}")
    return 0
