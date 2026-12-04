"""Recompute leg checks from independently declared profiles and bound Unity output."""
from __future__ import annotations

import json
from pathlib import Path

from factory.avatar import capture_chain as CC
from factory.motion import leg_direction as L
from tools.phase import evidence_binding as EB


def _file(repo, ref):
    if not isinstance(ref, dict) or not isinstance(ref.get("path"), str) or not EB.is_hex(ref.get("sha256")):
        raise ValueError("missing hash-bound file reference")
    p = Path(ref["path"])
    p = p if p.is_absolute() else Path(repo) / p
    if not p.is_file() or EB.sha256_file(p) != ref["sha256"]:
        raise ValueError("missing or changed file: " + str(p))
    return p


def _loader(repo):
    return lambda ref: json.loads(_file(repo, ref).read_text(encoding="utf-8"))


def profile_admission(repo, obligation):
    """(admitted_as, why) for evidence recorded against this obligation's declared profile: COMPLETION_CANDIDATE only under a QUALIFIED profile (factory.motion.leg_direction.qualification); otherwise
    DIAGNOSTIC, which is kept and readable and never counted as coverage.  The reader re-checks qualification on every read, so this stamp can only narrow what a row may do."""
    try:
        profile = _loader(repo)(obligation["needs"].get("profile"))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return "DIAGNOSTIC", "profile NOT_QUALIFIED: the declared profile is missing or changed (%s)" % exc
    q = L.qualification(profile, _loader(repo))
    return ("COMPLETION_CANDIDATE", "") if q["state"] == "QUALIFIED" else ("DIAGNOSTIC", "profile NOT_QUALIFIED: " + "; ".join(q["problems"]))


def diagnose(repo, doc, obligation, candidate_sha256):
    """The same measurement for diagnosis, under any profile state: {qualification, assessment}.  Never completion evidence; a NOT_QUALIFIED profile's readings stay available here."""
    profile = _loader(repo)(obligation["needs"].get("profile"))
    capture = _loader(repo)(doc["covers"][obligation["id"]]["measured"]["leg_motion"]["capture"])
    return {"qualification": L.qualification(profile, _loader(repo)), "assessment": L.assess(capture, profile, obligation["needs"]["chains"]), "use": "diagnostic only"}


def validate(repo, doc, obligation, candidate_sha256):
    """Problems are uncovered evidence, never a manufactured leg verdict.  A profile that is not QUALIFIED is always a problem: its measurements are diagnostics (see `diagnose`)."""
    try:
        needs = obligation["needs"]
        profile = json.loads(_file(repo, needs.get("profile")).read_text(encoding="utf-8"))
        qual = L.qualification(profile, _loader(repo))
        if qual["state"] != "QUALIFIED":
            return ["leg direction UNVERIFIED: profile NOT_QUALIFIED, so this measurement is diagnostic only (" + "; ".join(qual["problems"]) + ")"]
        basis_path = _file(repo, profile.get("basis"))
        evidence = doc["covers"][obligation["id"]]["measured"]["leg_motion"]
        capture_path = _file(repo, evidence["capture"])
        capture = json.loads(capture_path.read_text(encoding="utf-8"))
        chain_path = _file(repo, evidence["capture_run"])
        chain = json.loads(chain_path.read_text(encoding="utf-8"))
        run_path = _file(repo, evidence["run_manifest"])
        run = json.loads(run_path.read_text(encoding="utf-8"))
        ok, problems = CC.verify(repo, chain, candidate_sha256)
        if not ok:
            return problems
        declared_run = Path(chain["chain"]["unity_run"])
        declared_run = declared_run if declared_run.is_absolute() else Path(repo) / declared_run
        if run_path.resolve() != declared_run.resolve():
            raise ValueError("capture chain and output manifest name different runs")
        config = doc.get("configuration") or {}
        captured_config = chain["chain"].get("configuration") or {}
        if not config.get("classes") or config.get("classes") != captured_config.get("classes") or config.get("class_identity_version") != captured_config.get("class_identity_version"):
            raise ValueError("leg capture and measurement have different or absent Unity configuration bindings")
        fbx = doc["subject"].get("imported_fbx_sha256")
        imported = Path(chain["chain"]["import"]["project"]) / chain["chain"]["import"]["asset"]
        imported = imported if imported.is_absolute() else Path(repo) / imported
        if not EB.is_hex(fbx) or EB.sha256_file(imported) != fbx:
            raise ValueError("leg measurement names another imported FBX")
        # A hash establishes identity, not authentic independence. Refuse direct
        # self-reference; the Lead must still qualify the declared basis/profile.
        derived = [capture_path, chain_path, run_path, imported]
        for name in ("build_report", "candidate"):
            ref = chain["chain"][name]
            p = Path(ref["path"] if isinstance(ref, dict) else ref)
            derived.append(p if p.is_absolute() else Path(repo) / p)
        if any(basis_path.resolve() == p.resolve() or profile["basis"]["sha256"] == EB.sha256_file(p) for p in derived):
            raise ValueError("independent profile basis cannot be the candidate or its capture/export/run evidence")
        binding = run.get("binding") or {}
        if (run.get("schema") != "af-unity-run-manifest/1" or run.get("status") != "COMPLETED"
                or binding.get("status") != "BOUND" or binding.get("problems")
                or not run.get("run_id") or binding.get("run_id") != run["run_id"]
                or any(run.get(k) != fbx for k in ("candidate_sha256_before", "candidate_sha256_after"))
                or binding.get("candidate_sha256") != fbx):
            raise ValueError("leg output is not from a completed bound run on the unchanged FBX")
        if not any(r.get("sha256") == evidence["capture"]["sha256"] and _file(repo, r).resolve() == capture_path.resolve() for r in binding.get("files", [])):
            raise ValueError("bone capture is not a declared output of this Unity run")
        result = L.assess(capture, profile, needs["chains"])
        return result["problems"] + result["failures"]
    except (KeyError, TypeError, ValueError, AttributeError, OSError, OverflowError) as exc:
        return ["leg direction UNVERIFIED: " + str(exc)]
