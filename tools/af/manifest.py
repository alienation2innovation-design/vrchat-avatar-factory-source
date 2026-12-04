"""Avatar Factory agent-task manifests (AF-A0A) — pure logic, host only.

The smallest deterministic contract for future parallel factory workers:
one JSON manifest per task under agents/tasks/, validated fail-closed
(schema pass + semantic pass, all errors at once, factory/validate.py
style). No database, no broker — AF-A0B builds on these primitives.

Three protection layers, and which guarantee each one owns:

  1. PREVENTIVE (exists today, outside this module): the Gary OS
     Gatekeeper (mode/cwd/marker sanction, shell build scope, the
     protected-write destination list), plus the factory's own canonical
     guards — promotion.py's STOP gates byte-verify every stage against
     the frozen archives, and authoring/promote_base.py is the only
     canonical writer. A worker cannot silently forge canonical state.
  2. CONTRACT (this module): ownership is declared per task and
     validated fail-closed. Missing declarations are errors, canonical
     paths are never ownable, namespaces are exclusive, and
     canonical_write defaults to (and for workers must remain) false.
  3. DETECTIVE (this module, run by qa-auditor): diff-scope — every
     path a task's branch touched between base_sha and its completion
     commit must fall inside the task's owned_paths.

Layer 2 is a contract, not an OS wall: layers 1 and 3 are what make a
contract violation respectively hard and detected.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from factory.gitenv import git_env

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

# The version a manifest gets when nobody says otherwise. It stays 0.1.0
# because 239 manifests on disk declare it, and a bump that invalidated
# them would be a migration disguised as a constant.
SCHEMA_VERSION = "af-task-0.1.0"

# The version required to be SCHEDULED under E0. 0.1.0 manifests stay
# readable and valid; they are simply not schedulable, and the refusal
# names the migration. See `require_e0_schedulable` below.
E0_SCHEMA_VERSION = "af-task-0.2.0"

SUPPORTED_VERSIONS = (SCHEMA_VERSION, E0_SCHEMA_VERSION)

SCHEMA_PATH = REPO_ROOT / "agents" / "tasks" / f"{SCHEMA_VERSION}.schema.json"

ROLES = ("avatar-lead", "candidate-worker", "qa-auditor", "render-review")
STATUSES = ("created", "assigned", "in_progress", "blocked", "complete",
            "abandoned")
QA_STATUSES = ("pending", "pass", "fail")
INTEGRATION_STATUSES = ("pending", "integrated", "rejected")
RESOURCE_TYPES = ("worktree", "branch", "temp_dir", "log", "pid",
                  "output_namespace", "task_marker", "file")

TASK_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{1,62}$"
SHA_PATTERN = r"^[0-9a-f]{40}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"

# ---------------------------------------------------------------------------
# Canonical protection (layer 2 encoding of the layer-1 reality).
#
# NEVER_OWNABLE: modifying any of these IS promotion / provenance /
# licensing / pin control. No task manifest may own them, no role, no
# override. Built from the repo, not guessed:
#   - data/production_base/ holds the canonical body artifacts, the
#     byte-frozen stage archives (history/) and provenance.json — the
#     production revision pointer (geometry_revision: lb1-r9-body).
#   - promotion.py is the canonical derivation chain (STOP-gated);
#     authoring/promote_base.py is the only canonical writer.
#   - assets/ is the licensing/provenance registry + ingested reference
#     evidence (REGISTRY.json, lord-beeruz MANIFEST.json).
#   - config/factory.toml carries the hard Blender pin.
#   - vendor/ is pin-manifested third-party code.
#   - .git/ and .gary-dev-sessions/ are the substrate and the session
#     sanction boundary (layer 1 already hard-protects both).
# ---------------------------------------------------------------------------
NEVER_OWNABLE = (
    "blender_scripts/builder/v2/data/production_base/",
    "blender_scripts/builder/v2/promotion.py",
    "blender_scripts/authoring/promote_base.py",
    "assets/",
    "config/factory.toml",
    "vendor/",
    ".git/",
    ".gary-dev-sessions/",
)

# LEAD_ONLY: gate approval ledgers, canonical specs/schemas and the task
# manifests themselves. Ownable, but only by an avatar-lead task —
# "explicitly assigned" canonical-lane work. Everything else a task does
# not own is forbidden to it anyway (default deny).
LEAD_ONLY = (
    "briefs/",
    "specs/",
    "schema/",
    "agents/tasks/",
    "agents/waves/",
    ".claude/agents/",
)

WORKTREES_ROOT = "worktrees/"
AGENT_NAMESPACE_ROOT = "builds/_agents/"
REVIEW_NAMESPACE_ROOT = "builds/_review/"


class TaskManifestError(Exception):
    """A manifest that failed validation (fail closed)."""


def _error(path: str, message: str) -> dict[str, str]:
    return {"path": path, "message": message}


def schema_path(version: str = SCHEMA_VERSION) -> Path:
    if version not in SUPPORTED_VERSIONS:
        raise TaskManifestError(
            f"unknown task manifest schema_version {version!r}; supported: "
            + ", ".join(SUPPORTED_VERSIONS))
    return REPO_ROOT / "agents" / "tasks" / f"{version}.schema.json"


def load_schema(version: str = SCHEMA_VERSION) -> dict[str, Any]:
    """Load one version's schema. Nullary call keeps its old meaning."""
    schema = json.loads(schema_path(version).read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return schema


def manifest_version(manifest: Any) -> str:
    """Which schema this manifest claims. Never guessed.

    A manifest that declares nothing is validated as 0.1.0 -- which is
    what it will fail as, because 0.1.0 requires `schema_version` and
    pins it by const. That is the intended outcome: the version is read,
    not inferred from which fields happen to be present.
    """
    if not isinstance(manifest, dict):
        return SCHEMA_VERSION
    declared = manifest.get("schema_version")
    return declared if declared in SUPPORTED_VERSIONS else SCHEMA_VERSION


def load_manifest(path: Path) -> dict[str, Any]:
    """Read a manifest file and apply the one permitted default:
    canonical_write absent -> False. Nothing else is defaulted."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(manifest, dict) and "canonical_write" not in manifest:
        manifest["canonical_write"] = False
    return manifest


# ---------------------------------------------------------------------------
# Path helpers. All manifest paths are repo-relative, forward-slash,
# no drive, no '..', no leading '/'. Directory scopes end with '/'.
# ---------------------------------------------------------------------------

def _bad_path(p: Any) -> str | None:
    if not isinstance(p, str) or not p:
        return "must be a non-empty string"
    if "\\" in p:
        return "must use forward slashes"
    if p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        return "must be repo-relative (no leading '/' or drive)"
    if ".." in p.split("/"):
        return "must not contain '..'"
    return None


def _within(path: str, scope: str) -> bool:
    """Is *path* equal to or inside *scope*? A scope ending in '/' is a
    directory prefix; otherwise it names one exact file."""
    if scope.endswith("/"):
        return path == scope or path.startswith(scope)
    return path == scope


def _hits(path: str, scopes: tuple[str, ...] | list[str]) -> str | None:
    """The first scope *path* falls into (or that falls into *path*,
    for directory ownership that would swallow a protected file)."""
    for scope in scopes:
        if _within(path, scope):
            return scope
        if path.endswith("/") and scope.startswith(path):
            return scope
    return None


# ---------------------------------------------------------------------------
# Validation: schema pass + semantic pass, all errors at once.
# ---------------------------------------------------------------------------

def _schema_errors(manifest: Any) -> list[dict[str, str]]:
    validator = Draft202012Validator(load_schema(manifest_version(manifest)))
    return [
        _error(err.json_path, err.message)
        for err in sorted(validator.iter_errors(manifest),
                          key=lambda e: list(map(str, e.absolute_path)))
    ]


def _semantic_errors(manifest: Any) -> list[dict[str, str]]:
    if not isinstance(manifest, dict):
        return []
    errors: list[dict[str, str]] = []
    task_id = manifest.get("task_id")
    role = manifest.get("role")

    # Unknown role fails even when the schema pass already said so —
    # every downstream rule here is role-conditional, so this pass
    # refuses to reason about a role it does not know.
    if role is not None and role not in ROLES:
        errors.append(_error("$.role", f"unknown role {role!r}; known roles: "
                             + ", ".join(ROLES)))
        return errors

    # canonical_write: false is the only value a non-lead may carry.
    if manifest.get("canonical_write") is True and role != "avatar-lead":
        errors.append(_error(
            "$.canonical_write",
            f"canonical_write=true is refused for role {role!r}; only an "
            "avatar-lead task may carry canonical-lane authority"))

    # Deterministic worktree/branch naming: one task, one worktree, one
    # branch, all named for the task id.
    if isinstance(task_id, str) and re.match(TASK_ID_PATTERN, task_id):
        expected_worktree = f"{WORKTREES_ROOT}{task_id}"
        if manifest.get("worktree_path") != expected_worktree:
            errors.append(_error(
                "$.worktree_path",
                f"must be exactly {expected_worktree!r} (deterministic, and "
                "inside the sanctioned repo root — the Gatekeeper demotes "
                "any session whose cwd leaves it)"))
        if manifest.get("branch") != f"agents/{task_id}":
            errors.append(_error(
                "$.branch", f"must be exactly 'agents/{task_id}'"))

    # Ownership: declared, well-formed, never canonical.
    owned = manifest.get("owned_paths")
    if isinstance(owned, list):
        if not owned:
            errors.append(_error(
                "$.owned_paths",
                "ownership must be declared; an empty owned_paths would own "
                "nothing, including the task's own output namespace "
                "(fail closed)"))
        seen: set[str] = set()
        for i, p in enumerate(owned):
            loc = f"$.owned_paths[{i}]"
            why = _bad_path(p)
            if why:
                errors.append(_error(loc, why))
                continue
            if p in seen:
                errors.append(_error(loc, f"duplicate owned path {p!r}"))
            seen.add(p)
            hit = _hits(p, NEVER_OWNABLE)
            if hit:
                errors.append(_error(
                    loc, f"{p!r} intersects canonical production state "
                    f"({hit!r}); never ownable by any task"))
            hit = _hits(p, LEAD_ONLY)
            if hit and role != "avatar-lead":
                errors.append(_error(
                    loc, f"{p!r} intersects {hit!r}, which only an "
                    "avatar-lead task may own"))

    forbidden = manifest.get("forbidden_paths")
    if isinstance(forbidden, list) and isinstance(owned, list):
        for i, p in enumerate(forbidden):
            why = _bad_path(p)
            if why:
                errors.append(_error(f"$.forbidden_paths[{i}]", why))
            elif any(isinstance(o, str) and (_within(o, p) or _within(p, o))
                     for o in owned):
                errors.append(_error(
                    f"$.forbidden_paths[{i}]",
                    f"{p!r} contradicts owned_paths; a path cannot be both"))

    # Output namespace: exactly one, deterministic, owned.
    ns = manifest.get("output_namespace")
    if isinstance(ns, str):
        why = _bad_path(ns)
        if why:
            errors.append(_error("$.output_namespace", why))
        elif not ns.endswith("/"):
            errors.append(_error("$.output_namespace",
                                 "must be a directory scope ending in '/'"))
        elif ns.startswith(AGENT_NAMESPACE_ROOT):
            if isinstance(task_id, str) and ns != f"{AGENT_NAMESPACE_ROOT}{task_id}/":
                errors.append(_error(
                    "$.output_namespace",
                    f"a runtime namespace must be exactly "
                    f"'{AGENT_NAMESPACE_ROOT}{task_id}/'"))
        elif not ns.startswith(REVIEW_NAMESPACE_ROOT):
            errors.append(_error(
                "$.output_namespace",
                f"must live under {AGENT_NAMESPACE_ROOT!r} (runtime) or "
                f"{REVIEW_NAMESPACE_ROOT!r} (review packs)"))
        if isinstance(owned, list) and not any(
                isinstance(o, str) and _within(ns, o) for o in owned):
            errors.append(_error(
                "$.output_namespace",
                f"{ns!r} is not covered by owned_paths; a task must own "
                "its own output namespace"))

        outputs = manifest.get("required_outputs")
        if isinstance(outputs, list):
            for i, p in enumerate(outputs):
                if isinstance(p, str) and _bad_path(p) is None \
                        and not _within(p, ns):
                    errors.append(_error(
                        f"$.required_outputs[{i}]",
                        f"{p!r} is outside the output namespace {ns!r}"))

    # CASE COLLISION between an owned output and a declared input.
    # NTFS is case-insensitive, so `docs/r14/Z30-FOO.md` and
    # `docs/r14/z30-foo.md` are ONE file: a lane writing its report
    # OVERWRITES its own brief in place, and because the brief is not in
    # owned_paths the overwrite is also a diff-scope violation against a
    # ONE-SHOT `broker finish`. Three lanes hit this before it was
    # caught -- z26 and z27 destroyed their briefs and recovered by
    # hand, z31 noticed first and refused to write. The failure is
    # silent and destroys committed provenance, so it is refused here
    # rather than left to each lane to survive.
    inputs = manifest.get("input_artifact_hashes")
    if isinstance(owned, list) and isinstance(inputs, dict):
        lowered = {}
        for declared in inputs:
            if isinstance(declared, str):
                lowered.setdefault(declared.lower(), declared)
        for i, p in enumerate(owned):
            if not isinstance(p, str):
                continue
            clash = lowered.get(p.lower())
            if clash is not None and clash != p:
                errors.append(_error(
                    f"$.owned_paths[{i}]",
                    f"{p!r} differs from the declared input {clash!r} only "
                    "by case, and NTFS is case-insensitive — they are one "
                    "file, so writing this output would overwrite that "
                    "input in place. Name the report something that is not "
                    "a case variant of its brief."))

    # Created resources: every path-bearing resource must sit inside
    # something the task owns — a task can only ever have created what
    # it was allowed to write.
    resources = manifest.get("created_resources")
    if isinstance(resources, list) and isinstance(owned, list):
        ownable = [o for o in owned if isinstance(o, str)]
        if isinstance(manifest.get("worktree_path"), str):
            ownable.append(manifest["worktree_path"] + "/")
        for i, res in enumerate(resources):
            if not isinstance(res, dict):
                continue
            loc = f"$.created_resources[{i}]"
            rtype = res.get("type")
            if rtype == "pid":
                if not isinstance(res.get("pid"), int) or res["pid"] <= 0:
                    errors.append(_error(loc, "a pid resource needs a "
                                              "positive integer 'pid'"))
                continue
            if rtype == "branch":
                if res.get("name") != manifest.get("branch"):
                    errors.append(_error(
                        loc, "a branch resource must name the task's own "
                        "branch"))
                continue
            p = res.get("path")
            why = _bad_path(p)
            if why:
                errors.append(_error(loc, f"resource path {why}"))
                continue
            if rtype == "worktree" and p != manifest.get("worktree_path"):
                errors.append(_error(
                    loc, "a worktree resource must be the task's own "
                    "worktree_path"))
            elif rtype != "worktree" and not any(
                    _within(p, o) for o in ownable):
                errors.append(_error(
                    loc, f"created resource {p!r} is outside every owned "
                    "scope; a task cannot have legitimately created it"))

    return errors


def validate_manifest(manifest: Any) -> list[dict[str, str]]:
    """All violations at once; an empty list is the only PASS."""
    return _schema_errors(manifest) + _semantic_errors(manifest)


def require_valid(manifest: Any) -> dict[str, Any]:
    errors = validate_manifest(manifest)
    if errors:
        raise TaskManifestError(
            "task manifest is invalid: "
            + "; ".join(f"{e['path']}: {e['message']}" for e in errors[:8])
            + (f" (+{len(errors) - 8} more)" if len(errors) > 8 else ""))
    return manifest


# ---------------------------------------------------------------------------
# E0 schedulability. A NEW VERSION, NOT NEW REQUIRED FIELDS on 0.1.0.
#
# af-task-0.1.0 declares `additionalProperties: false`, so the two E0
# bindings cannot simply be added to an existing manifest -- a 0.1.0
# manifest carrying them is INVALID, not extended. Adding required fields
# to 0.1.0 instead would have invalidated all 239 manifests on disk at
# once. So 0.1.0 stays exactly as it is and stays READABLE; it is merely
# not schedulable under E0, and the refusal names the migration rather
# than leaving a reader to guess what a version number wants from them.
# ---------------------------------------------------------------------------

def e0_schedulable(manifest: Any) -> tuple[bool, str]:
    """(schedulable, why). Never raises; `require_e0_schedulable` does."""
    version = manifest_version(manifest)
    if version != E0_SCHEMA_VERSION:
        return False, (
            f"this manifest declares {version!r}, which carries no mission "
            f"authority binding at all, so scheduling it under E0 would mean "
            f"admitting an attempt against a mission nobody resolved. It "
            f"remains valid and readable as {version!r}. Migrate it with "
            f"af.migrate_manifest(manifest), which returns a NEW "
            f"{E0_SCHEMA_VERSION} manifest and never edits this one in place.")
    if not manifest.get("mission_authority_digest"):
        return False, ("mission_authority_digest is empty; an E0 manifest "
                       "that binds to nothing is a 0.1.0 manifest with a "
                       "newer version string on it")
    return True, "bound to mission authority %s" % (
        manifest["mission_authority_digest"][:12])


def _refuse_e0_as_manifest_error(act: str, detail: str = "") -> None:
    """Translate the shared E0 refusal into THIS module's exception type.

    Callers catch TaskManifestError. A FidelityRefused escaping from
    here would reach no existing handler and would surface as a crash
    rather than as a refusal -- which reads as a broken tool instead of
    a closed door, and gets 'fixed' by removing the guard.
    """
    from factory.fidelity import e0quarantine
    from factory.fidelity.identity import FidelityRefused
    try:
        e0quarantine.guard(act, detail)
    except FidelityRefused as exc:
        raise TaskManifestError(str(exc)) from exc


def require_e0_schedulable(manifest: Any) -> dict[str, Any]:
    _refuse_e0_as_manifest_error(
        "SPAWN", "task %r" % (manifest or {}).get("task_id"))
    ok, why = e0_schedulable(manifest)
    if not ok:
        raise TaskManifestError(
            f"task {manifest.get('task_id')!r} is not schedulable under E0: "
            + why)
    return manifest


def migrate_manifest(manifest: Any, *, mission_authority_digest: str,
                     dependency_claims: list | None = None
                     ) -> dict[str, Any]:
    """0.1.0 -> 0.2.0, EXPLICIT, and never in place.

    Returns a new dict. The input is not mutated, and nothing is written
    to disk: a migration that happened as a side effect of reading would
    be indistinguishable from a manifest that was always bound.
    """
    _refuse_e0_as_manifest_error(
        "SPAWN", "no manifest may be migrated to 0.2.0 while the E0 resolver it binds to is unapproved")
    if not isinstance(manifest, dict):
        raise TaskManifestError("cannot migrate a non-object manifest")
    version = manifest_version(manifest)
    if version == E0_SCHEMA_VERSION:
        raise TaskManifestError(
            f"{manifest.get('task_id')!r} already declares "
            f"{E0_SCHEMA_VERSION}; migrating it again would overwrite a "
            "binding that already exists")
    if not mission_authority_digest:
        raise TaskManifestError(
            "a migration needs the mission authority digest to bind to; "
            "migrating to a version whose whole purpose is the binding, "
            "without the binding, produces a manifest that lies about "
            "itself")
    migrated = dict(manifest)
    migrated["schema_version"] = E0_SCHEMA_VERSION
    migrated["mission_authority_digest"] = mission_authority_digest
    migrated["dependency_claims"] = list(dependency_claims or [])
    return migrated


# ---------------------------------------------------------------------------
# Cross-manifest exclusivity: one task, one mutable namespace; nobody
# overlaps anybody.
# ---------------------------------------------------------------------------

def namespace_conflicts(manifests: list[dict[str, Any]]) -> list[dict[str, str]]:
    errors: list[dict[str, str]] = []
    for i, a in enumerate(manifests):
        for b in manifests[i + 1:]:
            ida, idb = a.get("task_id"), b.get("task_id")
            if ida == idb:
                errors.append(_error("$", f"duplicate task_id {ida!r}"))
                continue
            nsa, nsb = a.get("output_namespace"), b.get("output_namespace")
            if isinstance(nsa, str) and isinstance(nsb, str) \
                    and (_within(nsa, nsb) or _within(nsb, nsa)):
                errors.append(_error(
                    "$.output_namespace",
                    f"tasks {ida!r} and {idb!r} claim overlapping namespaces "
                    f"({nsa!r} vs {nsb!r})"))
            for pa in a.get("owned_paths") or []:
                for pb in b.get("owned_paths") or []:
                    if isinstance(pa, str) and isinstance(pb, str) \
                            and (_within(pa, pb) or _within(pb, pa)):
                        errors.append(_error(
                            "$.owned_paths",
                            f"tasks {ida!r} and {idb!r} both own {pa!r}/"
                            f"{pb!r}"))
    return errors


def namespace_fresh(manifest: dict[str, Any],
                    repo_root: Path = REPO_ROOT) -> tuple[bool, str]:
    """A task being created must not point at an EXISTING namespace it
    did not create — that is how an approved historical review pack or
    a sibling's output would get overwritten."""
    ns = manifest.get("output_namespace")
    if not isinstance(ns, str):
        return False, "no output_namespace declared"
    recorded = any(
        isinstance(r, dict) and r.get("path") == ns.rstrip("/")
        or (isinstance(r, dict) and r.get("path") == ns)
        for r in manifest.get("created_resources") or [])
    if (Path(repo_root) / ns).exists() and not recorded:
        return False, (f"{ns!r} already exists and is not recorded as "
                       "created by this task; refusing to claim it")
    return True, "namespace is fresh or owned by this task"


# ---------------------------------------------------------------------------
# Write guard — layer 2, enforced at the moment of writing.
#
# `diff_scope_violations` below is DETECTIVE: it reports, at finish,
# that a lane wrote outside its scope. That is the right backstop and
# the wrong only line of defence, because by then the write has already
# happened and a sibling's evidence may already be gone. The qa-auditor
# has had a write guard since AF-A0C and nothing else did, so a
# candidate worker was held to its namespace by contract and post-hoc
# diff alone. This is that same guard, made role-neutral, so any task
# can be held to its own namespace BEFORE the bytes land.
#
# Deliberately NOT importable from inside Blender: this module imports
# jsonschema at load time and the pinned Blender interpreter does not
# have it. Blender-side harnesses keep their own local jails.
# ---------------------------------------------------------------------------

class WriteRefused(TaskManifestError):
    """A write outside the task's own namespace, refused before it
    happened. A subclass of TaskManifestError, so a caller that already
    fails closed on manifest faults fails closed on this one too."""


def guard_write(manifest: dict[str, Any], target: str | Path,
                repo_root: Path = REPO_ROOT) -> Path:
    """Resolve *target* and prove this task may write it.

    Three refusals, each naming a different mistake:

      * outside the repo root — a traversal, or an absolute path from
        somewhere else entirely;
      * intersecting NEVER_OWNABLE — canonical data, the promotion
        chain, the licensing registry, the Blender pin, vendored code.
        Refused for EVERY role, avatar-lead included, because those
        paths are not writable by anyone through this door; promotion
        goes through authoring/promote_base.py and nowhere else;
      * outside the task's own `output_namespace` — a sibling lane's
        evidence, an approved review pack, or repo source the task may
        read but must not write.

    Returns the RESOLVED absolute path, so the caller writes the thing
    that was checked instead of re-deriving it and drifting.
    """
    ns = manifest.get("output_namespace")
    if not isinstance(ns, str) or not ns:
        raise WriteRefused(
            "write refused: this manifest declares no output_namespace, "
            "so there is nothing it is allowed to write")
    root = Path(repo_root).resolve()
    resolved = Path(target)
    if not resolved.is_absolute():
        resolved = root / resolved
    resolved = resolved.resolve()
    try:
        rel = resolved.relative_to(root).as_posix()
    except ValueError:
        raise WriteRefused(
            f"write refused: {resolved} is outside the repo root") from None
    hit = _hits(rel, NEVER_OWNABLE) or _hits(rel + "/", NEVER_OWNABLE)
    if hit:
        raise WriteRefused(
            f"write refused: {rel!r} intersects canonical/protected state "
            f"({hit!r}); no task writes it, whatever its role")
    if not _within(rel, ns):
        raise WriteRefused(
            f"write refused: {rel!r} is outside this task's own namespace "
            f"{ns!r}; a task writes only its own evidence")
    return resolved


# ---------------------------------------------------------------------------
# Stale-base detection (layer 3 support).
# ---------------------------------------------------------------------------

def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo_root), *args],
                          capture_output=True, text=True, timeout=60,
                          env=git_env())


def base_sha_status(base_sha: str,
                    repo_root: Path = REPO_ROOT) -> tuple[str, str]:
    """('ok'|'stale'|'unknown', reason). 'ok' means the sha exists and
    is an ancestor of (or equal to) the current HEAD; anything else is
    detectable staleness, never silently accepted."""
    if not isinstance(base_sha, str) or not re.match(SHA_PATTERN, base_sha):
        return "unknown", f"not a full 40-hex commit sha: {base_sha!r}"
    if _git(repo_root, "cat-file", "-e", f"{base_sha}^{{commit}}").returncode:
        return "unknown", f"commit {base_sha} does not exist in this repo"
    if _git(repo_root, "merge-base", "--is-ancestor", base_sha,
            "HEAD").returncode:
        return "stale", (f"commit {base_sha} is not an ancestor of HEAD; "
                         "the task was cut from a superseded base")
    return "ok", "base sha exists and is an ancestor of HEAD"


def diff_scope_violations(manifest: dict[str, Any],
                          repo_root: Path = REPO_ROOT,
                          to_ref: str | None = None) -> list[str]:
    """Layer 3, the qa-auditor primitive: every path the task's branch
    touched must fall inside owned_paths. Returns the violating paths
    (empty list = in scope). Raises on git failure — an unanswerable
    diff must never read as a clean one."""
    base = manifest.get("base_sha")
    target = to_ref or manifest.get("completion_commit") \
        or manifest.get("branch")
    proc = _git(repo_root, "diff", "--name-only", f"{base}..{target}")
    if proc.returncode:
        raise TaskManifestError(
            f"cannot diff {base}..{target}: {proc.stderr.strip()}")
    owned = [o for o in manifest.get("owned_paths") or []
             if isinstance(o, str)]
    return [p for p in proc.stdout.splitlines()
            if p and not any(_within(p, o) for o in owned)]


# ---------------------------------------------------------------------------
# Resource ownership + own-resource-only cleanup (the Gary OS marker
# philosophy: each task cleans exactly what it recorded, never a
# sibling's, never by process/image name, never a shared directory).
# ---------------------------------------------------------------------------

def cleanup_allowed(manifest: dict[str, Any],
                    resource: dict[str, Any]) -> tuple[bool, str]:
    """May THIS task delete/stop *resource*? True only when the exact
    resource is recorded in the task's own created_resources and its
    path (when it has one) is inside the task's owned scope. Everything
    else — a sibling's resource, an unrecorded path, a protected path,
    a bare pid nobody recorded — is refused with the reason."""
    recorded = manifest.get("created_resources") or []
    if resource not in recorded:
        return False, ("resource is not recorded in this task's "
                       "created_resources; own-resource-only cleanup refuses "
                       "it (a sibling task's resources are none of ours)")
    p = resource.get("path")
    if p is not None:
        if _hits(p, NEVER_OWNABLE):
            return False, f"{p!r} intersects canonical production state"
        ownable = [o for o in manifest.get("owned_paths") or []
                   if isinstance(o, str)]
        if isinstance(manifest.get("worktree_path"), str):
            ownable.append(manifest["worktree_path"] + "/")
            ownable.append(manifest["worktree_path"])
        if not any(_within(p, o) for o in ownable):
            return False, f"{p!r} is outside every scope this task owns"
    return True, "recorded by this task and inside its owned scope"


# ---------------------------------------------------------------------------
# Task marker: per-task session identity (one task = one marker file in
# the task's own namespace; concurrent sessions never share a mutable
# file). The DEV-MODE sanction marker is the launcher's, lives under
# .gary-dev-sessions/ and is none of our business — this marker only
# binds session pid -> task -> worktree.
# ---------------------------------------------------------------------------

def task_marker_path(manifest: dict[str, Any],
                     repo_root: Path = REPO_ROOT) -> Path:
    return Path(repo_root) / manifest["output_namespace"] / "task.marker.json"


def write_task_marker(manifest: dict[str, Any],
                      repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    marker = {
        "marker_version": SCHEMA_VERSION,
        "task_id": manifest["task_id"],
        "role": manifest["role"],
        "pid": os.getpid(),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "worktree_path": manifest["worktree_path"],
        "branch": manifest["branch"],
        "base_sha": manifest["base_sha"],
    }
    path = task_marker_path(manifest, repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return marker


def read_task_marker(manifest: dict[str, Any],
                     repo_root: Path = REPO_ROOT) -> dict[str, Any] | None:
    path = task_marker_path(manifest, repo_root)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
