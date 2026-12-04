"""Write a LOCAL TEST LINEAGE's master pointer from a VERIFIED state (G5).

`CURRENT-TEST-MASTER.json` binds a local test lineage's build to the exact
candidate blend. It used to be hand-written, so nothing stopped a pointer
naming a blend that the arm-process evidence never approved. This writes
it, and only from a state that verifies:

    python -m factory.avatar.testmaster write manifests/<id>.json \\
        [--out <pointer path>] [--reason TEXT] [--scope TEXT] [--dry-run]

WHAT MUST HOLD BEFORE ANYTHING IS WRITTEN
  * the manifest declares `avatar.blend_source` and it is on disk;
  * `factory.limbs.armprocess.require_arm_process` verifies the whole
    chain (approved candidate -> prepared derivatives -> blend_source).
    A manifest with no arm-process evidence is REFUSED: this verb has no
    honest basis to bless a pointer for it, and pointers for such
    lineages stay a deliberate hand act;
  * the blend the process names (`export_source_sha256`) is the blend on
    disk, hashed here.

WHAT IT NEVER DOES. It does not overwrite a different pointer -- an
existing file that differs is refused (write to `--out` elsewhere and
compare), an identical one is left untouched. It does not promote a
master, records `promoted_utc: null`, and claims no visual approval.
The pointer it writes is read by `parity.check_source`, so it is the
same file the pre-human-test gate already trusts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from factory.avatar import manifest as manifest_mod
from factory.avatar import parity as parity_mod

SCHEMA = "af-pc-master-pointer/2"


class TestMasterRefused(Exception):
    """The pointer could not be written from a verified state."""

    __test__ = False


def build_pointer(repo_root, manifest: dict, *, reason=None, scope=None):
    """The pointer document for `manifest`, or TestMasterRefused."""
    from factory.limbs.armprocess import ArmProcessError, require_arm_process

    repo_root = Path(repo_root)
    avatar = manifest.get("avatar") or {}
    blend_rel = avatar.get("blend_source")
    if not blend_rel:
        raise TestMasterRefused("the manifest declares no "
                                "avatar.blend_source")
    blend = repo_root / blend_rel
    from factory.qa import packet_guard as _PG
    try:
        _PG.assert_mapping_inputs({"blend": str(blend)}, repo_root=repo_root, what="avatar.blend_source", product=avatar.get("id"))
    except _PG.RegionOnlyRefused as exc:
        raise TestMasterRefused(str(exc))
    sha = parity_mod.sha256_file(blend)
    if sha is None:
        raise TestMasterRefused(f"blend_source is not on disk: {blend_rel}")
    try:
        process = require_arm_process(repo_root, manifest, verb="assemble")
    except ArmProcessError as exc:
        raise TestMasterRefused(
            f"the arm-process / prepared-derivative gates do not verify: "
            f"{exc}") from exc
    if not process:
        raise TestMasterRefused(
            "no arm-process evidence applies to this manifest, so there "
            "is nothing to verify the candidate against; write this "
            "pointer by hand, deliberately")
    if process.get("export_source_sha256") != sha:
        raise TestMasterRefused(
            f"blend_source hashes to {sha[:12]} and the verified process "
            f"names {str(process.get('export_source_sha256'))[:12]}")
    lineage = avatar.get("id")
    return {
        "schema": SCHEMA,
        "current": str(blend_rel).replace("\\", "/"),
        "current_sha256": sha,
        "scope": scope or (
            f"LOCAL TEST LINEAGE {lineage} ONLY. Not a promotion of any "
            f"master: it lets the pre-human-test gate bind the build "
            f"under test to the exact verified candidate."),
        "promoted_utc": None,
        "supersedes": None,
        "reason": reason or (
            f"written by factory.avatar.testmaster from a verified "
            f"state: arm process {process.get('status')} "
            f"(candidate {str(process.get('candidate_sha256'))[:12]}, "
            f"export source {sha[:12]})"),
        "verified_by": {
            "tool": "factory.avatar.testmaster",
            "arm_process": process.get("status"),
            "arm_process_sha256": process.get("process_sha256"),
            "approved_candidate_sha256": process.get("candidate_sha256"),
        },
        "still_open": {},
    }


def write(repo_root, manifest: dict, out=None, *, reason=None, scope=None,
          dry_run=False) -> dict:
    """Write (or, dry-run, only return) the pointer; never overwrite a
    different one."""
    repo_root = Path(repo_root)
    pointer = build_pointer(repo_root, manifest, reason=reason, scope=scope)
    target_rel = out or (manifest.get("provenance") or {}).get(
        "master_pointer")
    if not target_rel:
        raise TestMasterRefused("no --out and the manifest declares no "
                                "provenance.master_pointer")
    target = Path(target_rel)
    if not target.is_absolute():
        target = repo_root / target
    text = json.dumps(pointer, indent=1, sort_keys=False) + "\n"
    result = {"path": str(target), "pointer": pointer, "written": False,
              "unchanged": False, "dry_run": bool(dry_run)}
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = None
        same = (isinstance(existing, dict)
                and existing.get("current") == pointer["current"]
                and existing.get("current_sha256")
                == pointer["current_sha256"])
        if same:
            result["unchanged"] = True
            return result
        raise TestMasterRefused(
            f"{target} already exists and names a different candidate; "
            f"this verb never overwrites a pointer. Write to --out "
            f"elsewhere, or supersede it deliberately.")
    if dry_run:
        return result
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    result["written"] = True
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m factory.avatar.testmaster")
    sub = parser.add_subparsers(dest="command", required=True)
    w = sub.add_parser("write", help="write the test-master pointer from "
                                     "a verified manifest")
    w.add_argument("manifest")
    w.add_argument("--out")
    w.add_argument("--reason")
    w.add_argument("--scope")
    w.add_argument("--dry-run", action="store_true")
    w.add_argument("--repo-root", default=".")
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    try:
        manifest = manifest_mod.load(Path(args.manifest), repo_root)
        result = write(repo_root, manifest, args.out, reason=args.reason,
                       scope=args.scope, dry_run=args.dry_run)
    except (TestMasterRefused, manifest_mod.ManifestError) as exc:
        print(json.dumps({"result": "REFUSED", "why": str(exc)}, indent=2))
        return 1
    print(json.dumps({"result": ("UNCHANGED" if result["unchanged"] else
                                 "WRITTEN" if result["written"] else
                                 "DRY_RUN"),
                      "path": result["path"],
                      "pointer": result["pointer"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
