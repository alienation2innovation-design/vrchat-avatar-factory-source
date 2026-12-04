"""Adopting the eight untracked handmap files, one explicit decision each.

The Task 0 intake recorded eight untracked handmap paths as prior-session
work, with the full hash of each. They enter the tree only through
`contracts/components/lord-z/handmap-adoption.json`: a receipt that
names every ACCEPTED path with the hash the intake bound, a review note,
and the outcome of running the adopted tests -- and lists every
allowlisted path that was NOT accepted with an explicit NOT_ACCEPTED
decision, because omission is never acceptance.

`verify_adoption` rehashes every accepted path against the receipt and
the intake, and proves the accepted set is dependency-closed by parsing
imports: a `factory.handmap` module, a bare helper import inside the
test directory, or a conftest that was untracked at intake must itself
be accepted. With `require_staged_closure` every accepted path must
also be in the git index (or already committed), so the commit that
follows carries the whole closure and not a subset that only works
beside the canonical copies.

THE RECEIPT RECORDS THE ADOPTION EVENT, NOT A FREEZE. A file that has
been adopted and committed may evolve under version control like any
other tracked file; verification reports it TRACKED_EVOLVED with its
current digest. What verification refuses is the thing the receipt
exists to prevent: an accepted path whose bytes are neither the
reviewed ones nor tracked by git -- an unreviewed file wearing an
adopted name.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath
from typing import Callable, Mapping

from factory.components import catalog
from factory.components import mission as M
from factory.motion.contracts import ContractError, validate_against

SCHEMA = "af-handmap-adoption/1"
SCHEMA_FILE = "af-handmap-adoption-1.schema.json"

#: The closed set. Nothing outside it is adoptable through this receipt,
#: whatever the intake says.
ALLOWLIST = (
    "factory/handmap/chirality.py",
    "factory/handmap/landmark_record.py",
    "factory/handmap/ringchain.py",
    "tests/unit/handmap/conftest.py",
    "tests/unit/handmap/synthetic_hand5.py",
    "tests/unit/handmap/test_chirality.py",
    "tests/unit/handmap/test_landmark_record.py",
    "tests/unit/handmap/test_ringchain.py",
)
HANDMAP_PACKAGE = "factory.handmap"
TEST_DIR = "tests/unit/handmap"


class HandmapAdoptionError(ContractError):
    """A receipt, path or closure that cannot be adopted."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_exclusive(path: Path, doc) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                     | getattr(os, "O_BINARY", 0), 0o644)
    except FileExistsError:
        raise HandmapAdoptionError(
            f"{path} already exists; an adoption receipt is published once "
            f"and never replaced") from None
    with os.fdopen(fd, "wb") as handle:
        handle.write((json.dumps(doc, indent=2, sort_keys=True) + "\n")
                     .encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    return path


# --- dependency closure by import parsing --------------------------------------------

def imports_of(path: Path) -> list[tuple[str, int]]:
    """(module dotted name, level) for every import statement."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError) as exc:
        raise HandmapAdoptionError(f"{path} cannot be parsed: {exc}") from exc
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.append((alias.name, 0))
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            out.append((module, node.level))
            for alias in node.names:
                out.append((f"{module}.{alias.name}" if module else alias.name,
                            node.level))
    return out


def resolve_dependencies(rel: str, repo_root: Path) -> list[str]:
    """Repo-relative files this module imports, restricted to the two
    places an adoptable file can depend on: `factory/handmap/*.py` and
    a bare-name helper beside it in the test directory."""
    path = repo_root / Path(*rel.split("/"))
    deps = set()
    in_test_dir = rel.startswith(TEST_DIR + "/")
    for name, level in imports_of(path):
        if level:
            continue                      # no relative imports are adoptable
        parts = name.split(".")
        if parts[:2] == HANDMAP_PACKAGE.split("."):
            if len(parts) >= 3:
                candidate = f"factory/handmap/{parts[2]}.py"
                if (repo_root / Path(*candidate.split("/"))).is_file():
                    deps.add(candidate)
                    continue
            deps.add("factory/handmap/__init__.py")
        elif in_test_dir and len(parts) == 1:
            candidate = f"{TEST_DIR}/{parts[0]}.py"
            if (repo_root / Path(*candidate.split("/"))).is_file() and candidate != rel:
                deps.add(candidate)
    return sorted(deps)


def _closure_report(rel: str, repo_root: Path, untracked: Mapping[str, str]
                    ) -> dict:
    deps = resolve_dependencies(rel, repo_root)
    return {"tracked": [d for d in deps if d not in untracked],
            "untracked_at_intake": [d for d in deps if d in untracked]}


def _require_closed(accepted: set[str], closures: Mapping[str, dict]) -> None:
    for rel in sorted(accepted):
        for dep in closures[rel]["untracked_at_intake"]:
            if dep not in accepted:
                raise HandmapAdoptionError(
                    f"{rel} imports {dep}, which was untracked at intake and "
                    f"is not accepted; the accepted set is not "
                    f"dependency-closed")


# --- recording ----------------------------------------------------------------------------

def default_test_runner(paths, repo_root) -> dict:
    """Run exactly the accepted test files, in this checkout."""
    command = [sys.executable, "-m", "pytest", *paths, "-q", "-p", "no:cacheprovider"]
    done = subprocess.run(command, cwd=str(repo_root), capture_output=True,
                          text=True, timeout=1800)
    tail = [line for line in done.stdout.strip().splitlines() if line.strip()]
    return {"command": command, "exit_code": done.returncode,
            "summary": tail[-1] if tail else ""}


def record_adoption(*, repo_root, checkpoint_path, accept_paths, out,
                    reviewed_by: str, review_notes: Mapping[str, str],
                    run_tests: Callable = default_test_runner) -> dict:
    repo_root = Path(repo_root)
    accept = [str(p).replace("\\", "/") for p in accept_paths]
    if not accept:
        raise HandmapAdoptionError(
            "no path was named for acceptance; an adoption accepts paths by "
            "name and an empty acceptance records nothing")
    if len(set(accept)) != len(accept):
        raise HandmapAdoptionError(f"a path is named twice: {accept}")
    if not reviewed_by or not str(reviewed_by).strip():
        raise HandmapAdoptionError("reviewed_by must name the reviewer")
    out = Path(out)
    if out.exists():
        raise HandmapAdoptionError(
            f"{out} already exists; an adoption receipt is published once "
            f"and never replaced")

    try:
        intake = M.resolve_intake(repo_root, checkpoint_path)
    except M.DirectMissionError as exc:
        raise HandmapAdoptionError(f"intake cannot be reopened: {exc}") from exc
    untracked = dict(intake.untracked)

    decisions = []
    closures = {}
    for rel in accept:
        if rel not in ALLOWLIST:
            raise HandmapAdoptionError(
                f"{rel} is not in the closed handmap allowlist and cannot be "
                f"adopted through this receipt")
        if rel not in untracked:
            raise HandmapAdoptionError(
                f"{rel} is not among the intake's untracked paths; only a "
                f"path the intake recorded can be adopted")
        live = repo_root / Path(*rel.split("/"))
        if not live.is_file():
            raise HandmapAdoptionError(f"{rel} is absent from the checkout")
        sha = _sha256_file(live)
        if sha != untracked[rel]:
            raise HandmapAdoptionError(
                f"{rel} hashes {sha} now; the intake bound {untracked[rel]}. "
                f"A changed file is not the one that was reviewed")
        note = review_notes.get(rel)
        if not note or not str(note).strip():
            raise HandmapAdoptionError(f"{rel} has no review note; every "
                                       f"accepted path is reviewed by name")
        closures[rel] = _closure_report(rel, repo_root, untracked)
        decisions.append({"path": rel, "sha256": sha, "decision": "ACCEPTED",
                          "review": str(note), "dependencies": closures[rel]})
    _require_closed(set(accept), closures)

    test_paths = [rel for rel in sorted(accept)
                  if PurePosixPath(rel).name.startswith("test_")]
    evidence = dict(run_tests(test_paths, repo_root)) if test_paths else {
        "command": [], "exit_code": 0, "summary": "no test file accepted"}
    evidence["paths"] = test_paths
    if int(evidence.get("exit_code", 1)) != 0:
        raise HandmapAdoptionError(
            f"the adopted tests exit {evidence.get('exit_code')}: "
            f"{evidence.get('summary')}; a red suite is not adopted")

    not_accepted = [{"path": rel, "sha256": untracked.get(rel),
                     "decision": "NOT_ACCEPTED",
                     "why": "not named by --accept-path; omission is not "
                            "acceptance and this path stays untracked"}
                    for rel in ALLOWLIST if rel not in accept]
    receipt = {
        "schema": SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "intake": {
            "selection_path": str(checkpoint_path).replace("\\", "/"),
            "selection_sha256": intake.selection_sha256,
            "intake_record_path": str(intake.intake_record_path),
            "intake_record_sha256": intake.intake_record_sha256,
            "git_sha": intake.git_sha,
        },
        "reviewed_by": str(reviewed_by),
        "allowlist": list(ALLOWLIST),
        "decisions": sorted(decisions, key=lambda r: r["path"]),
        "not_accepted": not_accepted,
        "test_evidence": evidence,
        "accepted_paths": sorted(accept),
        "accepted_count": len(accept),
    }
    _write_exclusive(out, receipt)
    return receipt


# --- verification -----------------------------------------------------------------------

def _is_tracked(repo_root: Path, rel: str) -> bool:
    done = subprocess.run(["git", "ls-files", "--error-unmatch", "--", rel],
                          cwd=str(repo_root), capture_output=True, text=True)
    return done.returncode == 0


def _staged_paths(repo_root: Path) -> set[str]:
    done = subprocess.run(["git", "diff", "--cached", "--name-only"],
                          cwd=str(repo_root), capture_output=True, text=True)
    if done.returncode != 0:
        raise HandmapAdoptionError(f"git diff --cached failed: {done.stderr.strip()}")
    return {line.strip() for line in done.stdout.splitlines() if line.strip()}


def verify_adoption(receipt_path, *, repo_root, require_staged_closure=False,
                    staged: Callable[[], set] | None = None,
                    tracked: Callable[[str], bool] | None = None) -> dict:
    repo_root = Path(repo_root)
    receipt_path = Path(receipt_path)
    if not receipt_path.is_file():
        raise HandmapAdoptionError(f"adoption receipt is absent: {receipt_path}")
    try:
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HandmapAdoptionError(f"adoption receipt unreadable: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        raise HandmapAdoptionError(f"{receipt_path} is not an {SCHEMA} receipt")
    try:
        validate_against(doc, SCHEMA_FILE, Path(__file__).resolve().parents[2],
                         path=str(receipt_path))
    except ContractError as exc:
        raise HandmapAdoptionError(
            f"{receipt_path} violates {SCHEMA_FILE}: "
            + "; ".join(exc.problems or [str(exc)])) from exc
    if tuple(doc.get("allowlist") or ()) != ALLOWLIST:
        raise HandmapAdoptionError("the receipt's allowlist is not the closed eight")

    try:
        intake = M.resolve_intake(repo_root, doc["intake"]["selection_path"])
    except (M.DirectMissionError, KeyError, TypeError) as exc:
        raise HandmapAdoptionError(f"intake cannot be reopened: {exc}") from exc
    if intake.intake_record_sha256 != doc["intake"].get("intake_record_sha256"):
        raise HandmapAdoptionError("the receipt binds a different intake record")
    untracked = dict(intake.untracked)

    is_tracked = tracked or (lambda rel: _is_tracked(repo_root, rel))
    decisions = {row.get("path"): row for row in doc["decisions"]}
    accepted = set()
    status = {}
    for rel, row in decisions.items():
        if row.get("decision") != "ACCEPTED":
            raise HandmapAdoptionError(f"{rel}: a decision row that is not "
                                       f"ACCEPTED does not belong in decisions")
        if rel not in ALLOWLIST:
            raise HandmapAdoptionError(f"{rel} is accepted but not in the "
                                       f"closed allowlist")
        if rel not in untracked:
            raise HandmapAdoptionError(f"{rel} is accepted but was not in the "
                                       f"intake's untracked set")
        live = repo_root / Path(*rel.split("/"))
        if not live.is_file():
            raise HandmapAdoptionError(f"{rel} is accepted but absent")
        if row.get("sha256") != untracked[rel]:
            raise HandmapAdoptionError(
                f"{rel}: the receipt says {row.get('sha256')} but the intake "
                f"bound {untracked[rel]}; the receipt does not describe the "
                f"reviewed bytes")
        sha = _sha256_file(live)
        if sha == row["sha256"]:
            status[rel] = {"status": "AT_ADOPTION_HASH", "sha256": sha}
        elif is_tracked(rel):
            status[rel] = {"status": "TRACKED_EVOLVED", "sha256": sha,
                           "adoption_sha256": row["sha256"]}
        else:
            raise HandmapAdoptionError(
                f"{rel} hashes {sha}, not the adopted {row['sha256']}, and is "
                f"not tracked by git: an unreviewed file under an adopted name")
        if not str(row.get("review") or "").strip():
            raise HandmapAdoptionError(f"{rel} carries no review note")
        accepted.add(rel)
    if sorted(accepted) != list(doc["accepted_paths"]) or \
            int(doc["accepted_count"]) != len(accepted):
        raise HandmapAdoptionError(
            "accepted_paths / accepted_count disagree with the decisions")
    if not accepted:
        raise HandmapAdoptionError("the receipt accepts nothing")
    closures = {rel: _closure_report(rel, repo_root, untracked) for rel in accepted}
    _require_closed(accepted, closures)
    recorded_omitted = {row.get("path") for row in doc["not_accepted"]}
    if recorded_omitted != set(ALLOWLIST) - accepted:
        raise HandmapAdoptionError(
            "not_accepted must list exactly the allowlisted paths that were "
            "not accepted; omission is recorded, never assumed")
    # a dependency still untracked at intake that is not in the receipt at
    # all, even when it is not imported directly, is caught above; the
    # reverse -- the receipt's own closure claim -- must match the parse
    for rel in accepted:
        if status[rel]["status"] != "AT_ADOPTION_HASH":
            continue                    # an evolved file's imports are its own
        if decisions[rel].get("dependencies") != closures[rel]:
            raise HandmapAdoptionError(
                f"{rel}: the receipt's recorded dependencies differ from "
                f"the imports parsed now")

    report = {"schema": SCHEMA, "result": "VERIFIED",
              "receipt_path": str(receipt_path),
              "receipt_sha256": _sha256_file(receipt_path),
              "accepted_paths": sorted(accepted),
              "accepted_count": len(accepted),
              "paths": {rel: status[rel] for rel in sorted(accepted)},
              "not_accepted": sorted(recorded_omitted),
              "intake_record_sha256": intake.intake_record_sha256,
              "staged_closure": "NOT_CHECKED"}
    if require_staged_closure:
        index = set((staged or (lambda: _staged_paths(repo_root)))())
        missing = sorted(rel for rel in accepted
                         if rel not in index and not is_tracked(rel))
        if missing:
            raise HandmapAdoptionError(
                f"accepted paths are not staged: {missing}; the commit "
                f"must carry the whole closure")
        report["staged_closure"] = "VERIFIED"
    return report
