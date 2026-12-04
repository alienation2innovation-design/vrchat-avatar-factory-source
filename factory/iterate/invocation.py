"""Structured AUTHORIZED INVOCATIONS: what a plan lets one authoring CLI do, stated as data.

An open writer proves authority exists; it does not say WHAT may run under it. The Relay eye CLI's
default invocation is a full certification of both eyes, so an open writer for "one right-eye
diagnostic build" authorised an invocation far outside its plan (Codex, 2026-10-08). A plan therefore
binds `invocations`: each a structured, hash-bound statement of exactly what a tool may be asked to
do, and the CLI builds the REQUESTED invocation from its parsed arguments and the bytes on disk
(never from prose) before it creates any directory or file, launches Blender or mutates a candidate.

    authorized = {"schema": SCHEMA, "tool": "relay_eye_author", "source_sha256": <interface glb>,
                  "sides": ["right"], "mode": "FOCUSED_DIAGNOSTIC", "certifiable": false,
                  "full_certification": false, "frozen_sha256": <hash>, "output_namespace": "builds/_dev/relay/eye-author"}
    requested = request(tool=..., root=..., interface_glb=..., frozen=..., sides=..., full_certification=..., output_dir=...)
    require_authorized([authorized, ...], requested)     # raises InvocationRefused
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

SCHEMA = "af-authorized-invocation/1"
FOCUSED = "FOCUSED_DIAGNOSTIC"
FULL = "FULL_CERTIFICATION"
MODES = (FOCUSED, FULL)
SIDES = ("left", "right")
_SHA = frozenset("0123456789abcdef")


class InvocationRefused(Exception):
    """The requested invocation is not one the plan authorised."""


def _is_sha(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and set(v) <= _SHA


def validate_authorized(doc) -> list:
    """Problems with one authorised-invocation document, or []."""
    out = []
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA:
        return [f"schema must be {SCHEMA!r}"]
    if not str(doc.get("tool") or "").strip():
        out.append("tool is missing")
    if not _is_sha(doc.get("source_sha256")):
        out.append("source_sha256 must be a full sha256")
    sides = doc.get("sides")
    if not isinstance(sides, list) or not sides or not set(sides) <= set(SIDES):
        out.append(f"sides must be a non-empty subset of {list(SIDES)}")
    if doc.get("mode") not in MODES:
        out.append(f"mode must be one of {list(MODES)}")
    if doc.get("certifiable") not in (True, False) or doc.get("full_certification") not in (True, False):
        out.append("certifiable and full_certification must be explicit booleans")
    if doc.get("mode") == FOCUSED and (doc.get("certifiable") or doc.get("full_certification")):
        out.append("a FOCUSED_DIAGNOSTIC invocation can be neither certifiable nor a full certification")
    if not _is_sha(doc.get("frozen_sha256")):
        out.append("frozen_sha256 must be a full sha256 (the parameter file is hash-bound before the run)")
    ns = str(doc.get("output_namespace") or "")
    if not ns or Path(ns).is_absolute() or ".." in Path(ns).parts:
        out.append("output_namespace must be a repository-relative directory without '..'")
    return out


def _sha_file(p):
    try:
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    except OSError:
        return None


def _committed_unchanged(root, path) -> bool:
    """The file is tracked at HEAD and its bytes are exactly HEAD's (a frozen-parameter file is immutable)."""
    try:
        rel = Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
        head = subprocess.run(["git", "-C", str(root), "rev-parse", f"HEAD:{rel}"], capture_output=True, text=True, timeout=30)
        cur = subprocess.run(["git", "-C", str(root), "hash-object", str(path)], capture_output=True, text=True, timeout=30)
    except (ValueError, OSError, subprocess.SubprocessError):
        return False
    return head.returncode == 0 and cur.returncode == 0 and head.stdout.strip() == cur.stdout.strip()


def request(*, tool, root, interface_glb, frozen, sides, full_certification, output_dir) -> dict:
    """The REQUESTED invocation, built from parsed arguments and disk bytes. Reads only; writes nothing."""
    full = bool(full_certification)
    return {"schema": SCHEMA, "tool": tool, "source_sha256": _sha_file(interface_glb),
            "sides": sorted(sides), "mode": FULL if full else FOCUSED,
            "certifiable": full, "full_certification": full,
            "frozen_sha256": _sha_file(frozen), "frozen_committed_unchanged": _committed_unchanged(root, frozen),
            "output_dir": str(Path(output_dir).resolve()), "root": str(Path(root).resolve())}


def _under(root, namespace, path) -> bool:
    try:
        Path(path).resolve().relative_to((Path(root) / namespace).resolve())
        return True
    except ValueError:
        return False


def require_authorized(authorized_list, requested: dict) -> dict:
    """Return the authorised invocation that covers `requested`, or refuse naming every difference."""
    cands = [a for a in authorized_list or [] if isinstance(a, dict) and a.get("tool") == requested.get("tool")]
    if not cands:
        raise InvocationRefused(f"the plan authorises no invocation of {requested.get('tool')!r}; a writer's "
                                f"prose scope authorises nothing -- bind a structured invocation in the plan")
    why_all = []
    for a in cands:
        bad = validate_authorized(a)
        if bad:
            why_all.append("authorised invocation invalid: " + "; ".join(bad))
            continue
        why = []
        if requested.get("source_sha256") != a["source_sha256"]:
            why.append(f"interface/source {str(requested.get('source_sha256'))[:12]} is not the authorised {a['source_sha256'][:12]}")
        extra = sorted(set(requested.get("sides") or []) - set(a["sides"]))
        if extra or not requested.get("sides"):
            why.append(f"sides {requested.get('sides')} exceed the authorised {a['sides']} (left/both-side authoring is forbidden)")
        if requested.get("mode") != a["mode"]:
            why.append(f"mode {requested.get('mode')} is not the authorised {a['mode']}")
        if requested.get("full_certification") and not a["full_certification"]:
            why.append("full certification is forbidden by the plan (it is the CLI's default; pass --side right and the fast loop)")
        if requested.get("certifiable") and not a["certifiable"]:
            why.append("a certifiable or production output is forbidden by the plan")
        if requested.get("frozen_sha256") != a["frozen_sha256"]:
            why.append(f"frozen parameters {str(requested.get('frozen_sha256'))[:12]} are not the authorised {a['frozen_sha256'][:12]}")
        elif not requested.get("frozen_committed_unchanged"):
            why.append("the frozen-parameter file is not committed at HEAD byte-for-byte")
        if not _under(requested.get("root") or ".", a["output_namespace"], requested.get("output_dir") or ""):
            why.append(f"output {requested.get('output_dir')} is outside the authorised namespace {a['output_namespace']}")
        if not why:
            return a
        why_all.append("; ".join(why))
    raise InvocationRefused("invocation refused before any write: " + " | ".join(why_all))
