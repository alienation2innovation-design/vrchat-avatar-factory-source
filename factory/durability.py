"""PROJECT_DURABILITY -- does this project exist anywhere else?

THE FINDING THIS ANSWERS. A read-only archaeology lane inspected 1050
commits, 239 branches and 243 worktrees and found NO GIT REMOTE.
Combined with `builds/` being 19 GB of gitignored artefacts whose only
copy is a backup on the SAME physical drive, the entire project -- code
and artefacts alike -- exists in exactly one location.

TWO REQUIREMENTS, DELIBERATELY SEPARATE, because they fail differently
and are fixed differently:

  TRACKED CODE       is small, textual, and already versioned. It needs
                     one off-machine git remote. That is a five-minute
                     fix and a permanent one.

  IRREPLACEABLE      is large, binary, gitignored, and in some cases
  ARTEFACTS          CANNOT BE REGENERATED AT ANY PRICE. The vault holds
                     paid hosted generations whose own approval record
                     says `reproducible: false` -- the vendor retained
                     assets for three days and they have expired.
                     Re-running would cost credits and return a
                     DIFFERENT mesh. No remote helps; these need a
                     manifest and a deliberate off-machine copy.

A SAME-DISK COPY IS NOT DISASTER RECOVERY, and this module will not
score one as though it were. `C:\\AvatarFactory-CriticalBackup` is real,
useful, and protects against exactly one failure mode -- somebody
deleting the working tree. It protects against none of: drive failure,
controller failure, filesystem corruption, ransomware, theft.

WHAT THIS MODULE WILL NOT DO. It does not create a remote, push, upload,
copy anything anywhere, read a credential, or touch a session token.
Those are Gary-authorised actions and several of them transmit his data
outward, which is a boundary this factory does not cross on its own
judgement. It produces a MANIFEST and a verdict. A test greps this
module's own source to keep it that way.

WHAT IS DELIBERATELY EXCLUDED from the manifest, and why: credentials
and sessions (never copy a secret), caches and `__pycache__` (noise),
the Unity `Library/` folder (regenerated on import, gigabytes), and
anything reproducible from tracked code plus a source artefact. A backup
list that includes everything is a list nobody executes.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

SCHEMA = "af-project-durability/1"
MANIFEST_SCHEMA = "af-irreplaceable-manifest/1"

DURABLE = "DURABLE"
AT_RISK = "AT_RISK"
UNMEASURED = "UNMEASURED"

PASS = "PASS"
FAIL = "FAIL"

#: Never inventory these. Copying a secret is worse than losing one.
EXCLUDED_FRAGMENTS = (
    ".gary-dev-sessions", "__pycache__", ".pytest_cache", ".venv",
    "node_modules", "/Library/", "\\Library\\", ".git/", "\\.git\\",
    "credentials", "secret", "token", "cookie", ".env",
    "builds/_mcp", "builds/_gpu", "builds/_logs",
)

#: Restore priority. 1 is "cannot be recreated at any price".
PRIORITY_IRREPLACEABLE = 1      # paid, non-deterministic, source expired
PRIORITY_APPROVED_SOURCE = 2    # the bytes a human approved
PRIORITY_REFERENCE = 3          # approved reference imagery
PRIORITY_DERIVED = 4            # regenerable, listed for convenience only


def _excluded(path: str) -> bool:
    lowered = path.replace("\\", "/").lower()
    return any(fragment.replace("\\", "/").lower() in lowered
               for fragment in EXCLUDED_FRAGMENTS)


def _sha256(path) -> str:
    from factory.chronicle.proposal import sha256_file
    return sha256_file(path)


# ---------------------------------------------------------------------
# requirement 1 -- tracked code
# ---------------------------------------------------------------------

def _is_off_machine(url: str) -> bool:
    """A remote pointing at this filesystem is not off-machine.

    `file://`, a bare drive path and a UNC path to the same host all
    look like remotes to git and protect against nothing that matters.
    """
    lowered = url.strip().lower()
    if not lowered:
        return False
    if lowered.startswith(("http://", "https://", "ssh://", "git://")):
        return True
    if "@" in lowered and ":" in lowered.split("@", 1)[1]:
        return True                                # scp-style git@host:path
    return False


def tracked_code_durability(repo_root, *, check_reachable=False) -> dict:
    """Is the git history anywhere but here?

    RECORDS PRESENCE, NEVER CREDENTIALS. The remote NAME and whether its
    URL is off-machine are recorded; the URL itself is not, because a
    remote URL can carry a token and this report is written to a tracked
    file.
    """
    try:
        done = subprocess.run(["git", "remote", "-v"], cwd=str(repo_root),
                              capture_output=True, text=True)
    except OSError as exc:                         # pragma: no cover
        return {"requirement": "TRACKED_CODE", "status": UNMEASURED,
                "why": f"git is not runnable here: {exc}"}
    if done.returncode != 0:                       # pragma: no cover
        return {"requirement": "TRACKED_CODE", "status": UNMEASURED,
                "why": f"git remote failed: {done.stderr.strip()}"}

    remotes = {}
    for line in done.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            remotes[parts[0]] = _is_off_machine(parts[1])

    off_machine = sorted(name for name, remote in remotes.items() if remote)
    local_only = sorted(name for name, remote in remotes.items()
                        if not remote)

    reachable = None
    if check_reachable and off_machine:
        probe = subprocess.run(
            ["git", "ls-remote", "--exit-code", off_machine[0]],
            cwd=str(repo_root), capture_output=True, text=True)
        reachable = probe.returncode == 0

    if not remotes:
        return {
            "requirement": "TRACKED_CODE", "status": FAIL,
            "remote_count": 0, "off_machine_remotes": [],
            "local_only_remotes": [],
            "why": ("no git remote is configured, so every commit, "
                    "branch and worktree exists only on this disk"),
            "recommended_action": (
                "NEEDS_GARY: add one off-machine remote and push. This "
                "factory will not create a remote, push, or handle a "
                "credential on its own judgement."),
        }
    if not off_machine:
        return {
            "requirement": "TRACKED_CODE", "status": FAIL,
            "remote_count": len(remotes), "off_machine_remotes": [],
            "local_only_remotes": local_only,
            "why": ("every configured remote points at this filesystem. "
                    "A remote on the same machine protects against a "
                    "deleted working tree and against nothing else"),
            "recommended_action": "NEEDS_GARY: add an off-machine remote",
        }
    return {
        "requirement": "TRACKED_CODE",
        "status": PASS if reachable is not False else FAIL,
        "remote_count": len(remotes),
        "off_machine_remotes": off_machine,
        "local_only_remotes": local_only,
        "reachable": reachable,
        "why": (f"{len(off_machine)} off-machine remote(s) configured"
                + ("" if reachable is None else
                   f"; fetch reachability probe: "
                   f"{'ok' if reachable else 'FAILED'}")),
        "credentials_note": ("remote NAMES and off-machine-ness are "
                             "recorded; URLs are not, because a remote "
                             "URL can carry a token and this report is "
                             "tracked"),
    }


# ---------------------------------------------------------------------
# requirement 2 -- irreplaceable artefacts
# ---------------------------------------------------------------------

def irreplaceable_manifest(repo_root) -> dict:
    """Inventory ONLY what cannot be regenerated.

    Three sources, each with a reason recorded rather than assumed:
      * approval records declaring `reproducible: false` -> their vault
        directories, priority 1;
      * the promoted master pointer's current .blend -> priority 2, the
        bytes a human approved;
      * the reference sheet(s) an authority contract names CANONICAL ->
        priority 3.

    Everything else in the 19 GB tree is derived and is deliberately
    left out. A backup list that includes everything is a list nobody
    executes.
    """
    root = Path(repo_root)
    entries, skipped = [], []

    # 1 -- paid, non-deterministic, vendor assets expired.
    for record in sorted((root / "agents" / "approved").glob("*.json")):
        data = json.loads(record.read_text(encoding="utf-8"))
        if data.get("reproducible") is not False:
            continue
        vault = root / (data.get("vault_dir") or "")
        provenance = {
            "approval_record": record.relative_to(root).as_posix(),
            "provider": data.get("provider"),
            "why_irreplaceable": (data.get("reproducibility_note")
                                  or "")[:300],
            "rights_mode": (data.get("rights") or {}).get("rights_mode"),
        }
        if not vault.is_dir():
            skipped.append({"path": str(vault),
                            "why": "vault directory is not on disk"})
            continue
        for path in sorted(vault.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            if _excluded(rel):
                skipped.append({"path": rel, "why": "excluded by policy"})
                continue
            entries.append({
                "path": rel, "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "restore_priority": PRIORITY_IRREPLACEABLE,
                "provenance": provenance})

    # 2 -- the bytes a human approved.
    pointer = root / "builds" / "_work" / "lord-beeruz" / \
        "CURRENT-PC-MASTER.json"
    if pointer.is_file():
        data = json.loads(pointer.read_text(encoding="utf-8"))
        master = root / (data.get("current") or "")
        if master.is_file():
            entries.append({
                "path": master.relative_to(root).as_posix(),
                "bytes": master.stat().st_size,
                "sha256": _sha256(master),
                "restore_priority": PRIORITY_APPROVED_SOURCE,
                "provenance": {
                    "pointer": pointer.relative_to(root).as_posix(),
                    "recorded_sha256": data.get("current_sha256"),
                    "promoted_utc": data.get("promoted_utc"),
                    "why_irreplaceable": (
                        "the promoted master. A .blend is not "
                        "byte-reproducible -- two identical runs "
                        "differing only in one character of the output "
                        "path produced blends 315,758 bytes apart -- so "
                        "re-running the chain yields the same MODEL and "
                        "never these bytes")}})

    # 3 -- the reference imagery an authority contract calls canonical.
    authority = root / "contracts" / "reference" / \
        "zyvrax-limb-authority.json"
    if authority.is_file():
        data = json.loads(authority.read_text(encoding="utf-8"))
        sheet = data.get("sheet")
        name = sheet.get("path") if isinstance(sheet, dict) else sheet
        if name:
            candidate = root / name if (root / name).is_file() else None
            if candidate is None:
                for found in (root / "assets" / "reference").rglob("*"):
                    if found.is_file() and found.name == Path(name).name:
                        candidate = found
                        break
            if candidate is not None:
                entries.append({
                    "path": candidate.relative_to(root).as_posix(),
                    "bytes": candidate.stat().st_size,
                    "sha256": _sha256(candidate),
                    "restore_priority": PRIORITY_REFERENCE,
                    "provenance": {
                        "contract": authority.relative_to(root).as_posix(),
                        "why_irreplaceable": (
                            "the only CANONICAL_AUTHORITY reference in "
                            "the repository; a generated image cannot "
                            "be re-generated identically")}})

    total = sum(e["bytes"] for e in entries)
    return {
        "schema": MANIFEST_SCHEMA,
        "entries": entries,
        "count": len(entries),
        "total_bytes": total,
        "total_human": f"{total / (1024 ** 2):.1f} MiB",
        "by_priority": {
            str(p): sum(1 for e in entries if e["restore_priority"] == p)
            for p in (PRIORITY_IRREPLACEABLE, PRIORITY_APPROVED_SOURCE,
                      PRIORITY_REFERENCE, PRIORITY_DERIVED)},
        "skipped": skipped[:50],
        "excluded_by_policy": list(EXCLUDED_FRAGMENTS),
        "what_is_not_here": (
            "everything derived. Review boards, Unity projects, agent "
            "scratch and candidate variants are all regenerable from "
            "tracked code plus these source artefacts. A backup list "
            "that includes everything is a list nobody executes."),
        "this_manifest_uploads_nothing": True,
    }


def artifact_durability(repo_root, backup_root=None) -> dict:
    """Are the irreplaceable bytes anywhere else -- on ANOTHER DISK?"""
    manifest = irreplaceable_manifest(repo_root)
    if not manifest["entries"]:
        return {"requirement": "IRREPLACEABLE_ARTIFACTS",
                "status": UNMEASURED,
                "why": "no irreplaceable artefacts identified"}

    if not backup_root or not Path(backup_root).is_dir():
        return {
            "requirement": "IRREPLACEABLE_ARTIFACTS", "status": FAIL,
            "manifest_count": manifest["count"],
            "manifest_bytes": manifest["total_bytes"],
            "why": "no backup location was given or it does not exist",
            "recommended_action": "NEEDS_GARY: off-machine copy",
        }

    backup = Path(backup_root)
    same_disk = (backup.drive.lower()
                 == Path(repo_root).resolve().drive.lower())

    have = {}
    for path in backup.rglob("*"):
        if path.is_file() and not _excluded(str(path)):
            have[_sha256(path)] = str(path)

    missing = [e["path"] for e in manifest["entries"]
               if e["sha256"] not in have]
    covered = manifest["count"] - len(missing)

    return {
        "requirement": "IRREPLACEABLE_ARTIFACTS",
        # SAME DISK IS NEVER A PASS, however complete the copy.
        "status": FAIL,
        "backup_root": str(backup),
        "same_physical_disk": same_disk,
        "covered_by_hash": covered,
        "manifest_count": manifest["count"],
        "not_in_backup": missing[:20],
        "why": (
            f"{covered}/{manifest['count']} irreplaceable artefacts are "
            f"present in the backup by hash"
            + (", but the backup is on the SAME PHYSICAL DISK as the "
               "repository. That protects against a deleted working "
               "tree and against nothing else -- not drive failure, "
               "controller failure, filesystem corruption, ransomware "
               "or theft. It is not disaster recovery and is not scored "
               "as though it were." if same_disk else "")),
        "recommended_action": (
            "NEEDS_GARY: an off-machine copy. This factory will not "
            "upload, transmit or copy artefacts outward on its own "
            "judgement."),
    }


def certify(repo_root=".", backup_root=None, *,
            check_reachable=False) -> dict:
    code = tracked_code_durability(repo_root,
                                   check_reachable=check_reachable)
    artifacts = artifact_durability(repo_root, backup_root)
    failed = [r["requirement"] for r in (code, artifacts)
              if r["status"] != PASS]
    return {
        "schema": SCHEMA,
        "verdict": DURABLE if not failed else AT_RISK,
        "failed_requirements": failed,
        "tracked_code": code,
        "irreplaceable_artifacts": artifacts,
        "rule": ("a same-physical-disk copy is NEVER scored as disaster "
                 "recovery, however complete it is"),
        "authorisation": (
            "this check REPORTS. It does not create a remote, push, "
            "upload, transmit, copy outward, or read a credential. All "
            "of those are Gary-authorised actions and several send his "
            "data outward, which this factory does not do on its own "
            "judgement."),
    }


def main(argv=None):                               # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(
        description="Does this project exist anywhere else?")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--backup-root", default=None)
    parser.add_argument("--check-reachable", action="store_true")
    parser.add_argument("--manifest", action="store_true",
                        help="print the irreplaceable-artefact manifest")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.manifest:
        print(json.dumps(irreplaceable_manifest(args.repo_root),
                         indent=2, sort_keys=True))
        return 0

    report = certify(args.repo_root, args.backup_root,
                     check_reachable=args.check_reachable)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"PROJECT_DURABILITY: {report['verdict']}")
        for key in ("tracked_code", "irreplaceable_artifacts"):
            row = report[key]
            print(f"  {row['status']:<10} {row['requirement']}")
            print(f"             {row['why']}")
            if row.get("recommended_action"):
                print(f"             -> {row['recommended_action']}")
    return 0 if report["verdict"] == DURABLE else 1


if __name__ == "__main__":                         # pragma: no cover
    raise SystemExit(main())
