"""Per-candidate gate applicability, derived from evidence and auditable.

WHY THIS EXISTS. Gary's V1 ruling (commit 5ec9ee29): Eye Look is
DISABLED for shipped V1 candidates -- their manifests declare
`eye_look: {"enabled": false}` -- while the motion contract requires all
seven eye gates. Three of them are not properties of the mesh, they are
properties of the FEATURE:

    eye_worst_gaze   rest divergence + the descriptor's outer limit
    eye_convergence  rest divergence - the descriptor's inner limit
    lid_follow       shape travel against the descriptor's up/down limits

With no Eye Look there is no limit to add, so there is nothing to
measure and the honest verdict is NOT_APPLICABLE -- with the reason on
the certificate. The four GEOMETRY gates (`eye_rest_divergence`,
`eye_recession`, `eye_pivot_on_centre`, `eye_symmetry`) describe the
eyes as built and stay required whether or not the feature ships.

WHAT KEEPS THIS FROM BEING A WAIVER. Applicability is granted only when
two independent records AFFIRMATIVELY agree:

  1. the candidate's manifest says `eye_look.enabled` is exactly `false`
     (the file is re-read from disk and hashed; an absent block, an
     absent key, or a non-boolean value is NOT `false`); and
  2. the eye sweep's own recorded configuration says the same
     (`eyes.eye_look_enabled` is `false`, no descriptor limits, the
     descriptor it read is this manifest, and none of the limit-dependent
     facts are present).

Absence of either is REQUIRED. A disagreement is REQUIRED *and* a
refusal, because "the manifest says off and the measurement says on" is a
contradiction, not a missing datum. `verify` re-derives everything from
the evidence block, so a block edited after the fact is rejected by
`certificate.issue` and the gates go back to being required.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.motion import sweep as sweep_mod

SCHEMA = "af-gate-applicability/1"
RULE = "eye_look_disabled"
DECISION_REF = "Gary V1 ruling: eye look disabled for shipped V1 candidates (commit 5ec9ee29)"
EYE_SWEEP = "eye.rest_and_limits"

LIMIT_GATES = tuple(sweep_mod.EYE_GATES_DESCRIPTOR_LIMITS)
GEOMETRY_GATES = tuple(sweep_mod.EYE_GATES_DESCRIPTOR_INDEPENDENT)

APPLICABLE = "NOT_APPLICABLE"
REQUIRED = "REQUIRED"


def _canonical_sha(doc) -> str:
    text = json.dumps(doc, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(repo_root, path) -> str:
    try:
        return Path(path).resolve().relative_to(
            Path(repo_root).resolve()).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


def _abs(repo_root, recorded) -> Path:
    path = Path(recorded)
    return path if path.is_absolute() else Path(repo_root) / path


def _eye_look_of(manifest: dict, platform: str):
    descriptor = sweep_mod.descriptor_from_manifest(manifest, platform)
    return descriptor.get("eye_look")


def _explicitly_disabled(eye_look) -> bool:
    return (isinstance(eye_look, dict)
            and isinstance(eye_look.get("enabled"), bool)
            and eye_look["enabled"] is False)


def _eye_sweep(sweeps):
    for report in sweeps or ():
        if isinstance(report, dict) and report.get("sweep") == EYE_SWEEP:
            return report
    return None


def _same_path(a, b, repo_root) -> bool:
    try:
        return _abs(repo_root, a).resolve() == _abs(repo_root, b).resolve()
    except (OSError, ValueError):
        return False


def _sweep_problems(sweep, manifest_path, repo_root) -> tuple:
    """(kind, problems): kind is 'missing', 'mismatch' or 'agrees'."""
    if sweep is None:
        return "missing", ["no eye sweep records its eye_look configuration"]
    eyes = ((sweep.get("facts") or {}).get("eyes")) or {}
    if "eye_look_enabled" not in eyes:
        return "missing", ["the eye sweep does not record eye_look_enabled"]
    problems = []
    if eyes.get("eye_look_enabled") is not False:
        return "mismatch", [
            f"the manifest ships eye_look disabled but the eye sweep "
            f"recorded eye_look_enabled={eyes.get('eye_look_enabled')!r}"]
    if eyes.get("descriptor_limits") not in (None, {}):
        problems.append("the eye sweep recorded descriptor limits although "
                        "it says eye look is disabled")
    present = sorted(k for k in sweep_mod.EYE_LIMIT_FACTS if k in eyes)
    if present:
        problems.append(f"limit-dependent facts are present: {present}")
    recorded = eyes.get("descriptor_manifest")
    if not recorded:
        return "missing", ["the eye sweep does not name the descriptor "
                           "manifest it read"]
    if not _same_path(recorded, manifest_path, repo_root):
        problems.append(f"the eye sweep read {recorded}, not {manifest_path}")
    return ("mismatch" if problems else "agrees"), problems


def derive_eye_look(repo_root, manifest: dict, sweeps, platform="pc") -> dict:
    """Decide the eye applicability of one candidate.

    Returns `{"status": NOT_APPLICABLE | REQUIRED, "evidence": block |
    None, "refusals": [...], "notes": [...]}`. Only a full, agreeing pair
    of records yields NOT_APPLICABLE.
    """
    notes, refusals = [], []
    eye_look = _eye_look_of(manifest, platform)
    if eye_look is None or not isinstance(eye_look, dict) \
            or "enabled" not in eye_look:
        notes.append("the manifest declares no explicit eye_look.enabled; "
                     "absence is never applicability")
        return {"status": REQUIRED, "evidence": None,
                "refusals": refusals, "notes": notes}
    if not isinstance(eye_look["enabled"], bool):
        notes.append("eye_look.enabled is not a boolean; ambiguous, so required")
        return {"status": REQUIRED, "evidence": None,
                "refusals": refusals, "notes": notes}
    if eye_look["enabled"]:
        return {"status": REQUIRED, "evidence": None, "refusals": refusals,
                "notes": ["eye look is enabled: the descriptor limits apply"]}

    avatar_id = (manifest.get("avatar") or {}).get("id")
    recorded_path = manifest.get("_path")
    if not recorded_path and avatar_id:
        from factory.avatar import manifest as manifest_mod
        recorded_path = manifest_mod.manifest_path(repo_root, avatar_id)
    if not recorded_path or not Path(recorded_path).is_file():
        notes.append("the manifest file is not on disk, so its bytes cannot "
                     "be bound; required")
        return {"status": REQUIRED, "evidence": None,
                "refusals": refusals, "notes": notes}
    try:
        on_disk = json.loads(Path(recorded_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        notes.append("the manifest file is unreadable; required")
        return {"status": REQUIRED, "evidence": None,
                "refusals": refusals, "notes": notes}
    disk_eye = _eye_look_of(on_disk, platform)
    if not _explicitly_disabled(disk_eye) or disk_eye != eye_look:
        refusals.append(
            "the manifest in memory says eye_look disabled but the file at "
            f"{recorded_path} does not say the same; eye gates stay required")
        return {"status": REQUIRED, "evidence": None,
                "refusals": refusals, "notes": notes}

    sweep = _eye_sweep(sweeps)
    kind, problems = _sweep_problems(sweep, recorded_path, repo_root)
    if kind == "missing":
        notes.extend(problems)
        return {"status": REQUIRED, "evidence": None,
                "refusals": refusals, "notes": notes}
    if kind == "mismatch":
        refusals.append("eye_look applicability mismatch: "
                        + "; ".join(problems)
                        + ". The eye gates stay required.")
        return {"status": REQUIRED, "evidence": None,
                "refusals": refusals, "notes": notes}

    eyes = sweep["facts"]["eyes"]
    block = {
        "schema": SCHEMA,
        "rule": RULE,
        "decision": DECISION_REF,
        "platform": platform,
        "manifest": {"path": _rel(repo_root, recorded_path),
                     "sha256": _file_sha(recorded_path)},
        "eye_look": dict(eye_look),
        "gates": list(LIMIT_GATES),
        "why": ("eye_look is disabled in the candidate's manifest and the "
                "eye sweep recorded the same; these gates measure the "
                "descriptor's gaze/lid limits, which do not exist for this "
                "candidate"),
        "descriptor_limits_measured": False,
        "sweep": {
            "name": EYE_SWEEP,
            "report_sha256": sweep.get("report_sha256"),
            "eye_look_enabled": eyes.get("eye_look_enabled"),
            "descriptor_limits": eyes.get("descriptor_limits"),
            "descriptor_manifest": eyes.get("descriptor_manifest"),
        },
        "independent_gates_still_enforced": list(GEOMETRY_GATES),
    }
    block["evidence_sha256"] = _canonical_sha(
        {k: v for k, v in block.items() if k != "evidence_sha256"})
    return {"status": APPLICABLE, "evidence": block,
            "refusals": refusals, "notes": notes}


def verify(block, repo_root, sweeps) -> list:
    """Every reason an applicability evidence block cannot be trusted.
    Empty means the block re-derives from the files and sweeps at hand."""
    if not isinstance(block, dict):
        return ["applicability evidence is not an object"]
    problems = []
    if block.get("schema") != SCHEMA or block.get("rule") != RULE:
        problems.append("unknown applicability schema or rule")
    gates = block.get("gates")
    if not isinstance(gates, list) or not gates \
            or set(gates) - set(LIMIT_GATES):
        problems.append(f"gates {gates!r} are not a subset of the "
                        f"descriptor-limit gates {list(LIMIT_GATES)}")
    if block.get("descriptor_limits_measured") is not False:
        problems.append("descriptor_limits_measured must be recorded false")
    if set(block.get("independent_gates_still_enforced") or ()) \
            != set(GEOMETRY_GATES):
        problems.append("the geometry gates are not recorded as still enforced")
    claimed = block.get("evidence_sha256")
    if claimed != _canonical_sha(
            {k: v for k, v in block.items() if k != "evidence_sha256"}):
        problems.append("evidence_sha256 does not match the block")
    manifest = block.get("manifest") or {}
    path = _abs(repo_root, manifest.get("path") or "")
    on_disk = None
    if not manifest.get("path") or not path.is_file():
        problems.append("the recorded manifest file is not on disk")
    elif _file_sha(path) != manifest.get("sha256"):
        problems.append("the manifest on disk no longer matches the "
                        "recorded sha256")
    else:
        try:
            on_disk = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            problems.append("the recorded manifest is unreadable")
    if on_disk is not None:
        disk_eye = _eye_look_of(on_disk, block.get("platform") or "pc")
        if not _explicitly_disabled(disk_eye) or disk_eye != block.get("eye_look"):
            problems.append("the manifest on disk does not affirmatively "
                            "declare the recorded eye_look with enabled=false")
    if not _explicitly_disabled(block.get("eye_look")):
        problems.append("the recorded eye_look is not enabled=false")
    kind, sweep_problems = _sweep_problems(
        _eye_sweep(sweeps), _abs(repo_root, manifest.get("path") or ""),
        repo_root)
    if kind != "agrees":
        problems.extend(sweep_problems)
    return problems
