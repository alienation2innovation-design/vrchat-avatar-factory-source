"""An owner's release decision for ONE candidate, carried through the existing publisher without falsifying its Motion Certificate.

WHAT IT IS. The Motion Certificate for the exact candidate refuses (required gates FAIL) and `publish` has no waiver path: it stops at MOTION_CERTIFICATE and says "waiving a red gate to obtain a
certificate is what it exists to prevent". The owner (Gary, 2026-10-01) decided to publish the exact headset-tested version PRIVATELY and keep the failed checks as documented exceptions. This module records
that decision as an immutable, self-hashed document bound to everything it is about, and verifies it at publish time.

WHAT IT ACCEPTS. ONLY a certificate whose sole reasons for refusing are DISCLOSED FAILED-GATE verdicts (the RED-gates refusal equal to its `required_failed` set, plus the IK-matrix cells that are the measured
detail of a failed `directional_reach`). Untested requirements, unmeasured gates, missing required sweeps, stale / unversioned / foreign evidence, an unverified or mismatched subject, failed control or
integrity checks and every other refusal reason are NOT waivable and make recording and verification refuse. The STORED certificate is reloaded and its digest recomputed from its full content (never taken from
a summary), `subject_verified` must be explicitly True, and the exact refusal list is bound into the decision.

WHAT IT DOES NOT DO. It never edits or re-issues a certificate, marks a gate PASS, lowers a threshold, touches a pointer, or relaxes any other publish condition. `publish.evaluate` keeps `motion_certificate`
False and adds a SEPARATE `motion_owner_decision` condition. Source parity, authentication, private visibility, thumbnail, licensing, rights and the per-run upload approval remain mandatory.

BOUND, so that nothing else can ride on it: avatar id; platform (Windows/pc only); the full blend and FBX sha256; the final manifest file digest; the certificate (id, sha256, result, the EXACT failed-gate set, the
subject status and the full refusal list); the scope `private-windows-publication`; and the owner's verbatim words and where they came from.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "af-owner-release-decision/1"
SCOPE = "private-windows-publication"
PLATFORM = "pc"
DIR = Path("builds") / "_avatar"
SUBDIR = "owner-decisions"
_CERT_KEYS = ("certificate_id", "certificate_sha256", "result", "required_failed", "required_unmeasured", "generation", "subject_verified", "subject_status", "refusals")
_SHA = 64
#: Keys `certify.certify_motion` adds AFTER `certificate.issue` computed `certificate_sha256`; the digest covers the issue body only, so they are excluded to recompute it.
POST_ISSUE_KEYS = ("gate_applicability_notes", "ratios", "viewpoint", "profiles_refused", "anatomy_resolution", "candidate", "evidence_sources", "lineage_id", "stored")
_RED_PREFIX = "required gates are RED: "
_IK_PREFIX = "the IK matrix has FAIL cell(s): "


class OwnerDecisionRefused(ValueError):
    """The decision could not be recorded."""


def decisions_dir(repo_root, avatar_id: str) -> Path:
    return Path(repo_root) / DIR / avatar_id / SUBDIR


def _canon(body: dict) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"))


def decision_sha256(record: dict) -> str:
    return hashlib.sha256(_canon({k: v for k, v in record.items() if k != "decision_sha256"}).encode("utf-8")).hexdigest()


def _is_sha(value) -> bool:
    return isinstance(value, str) and len(value) == _SHA and all(c in "0123456789abcdef" for c in value)


# ------------------------------------------------------------------ the stored certificate, validated
def certificate_digest_ok(cert) -> bool:
    """True only when the stored certificate hashes to the `certificate_sha256` it claims and its id carries that hash. Recomputed from the full stored content, never from a summary."""
    from factory.motion import certificate as cert_mod
    if not isinstance(cert, dict) or not _is_sha(cert.get("certificate_sha256")):
        return False
    body = {k: v for k, v in cert.items() if k not in ("certificate_sha256", "certificate_id", "certificate_content_sha256") + POST_ISSUE_KEYS}
    issue_ok = cert_mod.digest(body) == cert["certificate_sha256"] and str(cert.get("certificate_id") or "").endswith(":" + cert["certificate_sha256"][:12])
    return issue_ok and full_content_ok(cert)


def full_content_ok(cert) -> bool:
    """The FULL stored content hashes to `certificate_content_sha256` (written by `certify_motion` after every field was added, before storing). Certificates issued before it existed lack it: they cannot
    be shown to be unedited beyond their issue body, so an owner decision refuses them and a NEW certificate must be issued."""
    from factory.motion import certificate as cert_mod
    if not isinstance(cert, dict) or not _is_sha(cert.get("certificate_content_sha256")):
        return False
    body = {k: v for k, v in cert.items() if k not in ("certificate_content_sha256", "stored")}
    return cert_mod.digest(body) == cert["certificate_content_sha256"]


def stored_certificate(repo_root, manifest: dict, platform: str, parity: dict):
    """The STORED certificate current for this candidate (the same lookup `publish` uses), or None."""
    from factory.avatar import humantest as humantest_mod
    from factory.avatar import parity as parity_mod
    avatar_id = (manifest.get("avatar") or {}).get("id")
    source = ((parity or {}).get("links") or {}).get("source") or {}
    advertised = next((name for name, key in parity_mod.ADVERTISED_TO_BUILD.items() if key == platform), None)
    found, _rejected = humantest_mod.current_motion_certificate(repo_root, avatar_id, advertised or "master", source.get("generation"), source.get("source_sha256"))
    return found


def certificate_problems(cert) -> list:
    """Everything that makes this certificate NOT eligible for a decision. Only DISCLOSED FAILED-GATE verdicts are acceptable; every other reason is reported here and is not waivable."""
    if cert is None:
        return ["no stored certificate is current for this candidate"]
    out = []
    if not full_content_ok(cert):
        out.append("the stored certificate's FULL content does not hash to a valid certificate_content_sha256 (edited after it was issued, or issued before full-content hashing existed: issue a new certificate)")
    elif not certificate_digest_ok(cert):
        out.append("the stored certificate does not hash to its own certificate_sha256 (edited, or not the certificate it claims to be)")
    if cert.get("result") != "MOTION_REFUSED" or cert.get("satisfied") is not False:
        out.append(f"the certificate result is {cert.get('result')!r} (satisfied={cert.get('satisfied')!r}): only a MOTION_REFUSED certificate can be accepted")
    failed = sorted(cert.get("required_failed") or [])
    if not failed:
        out.append("the certificate lists no failed required gate")
    if cert.get("required_unmeasured"):
        out.append(f"required gates are UNMEASURED ({sorted(cert['required_unmeasured'])}): an untested requirement is not a disclosed failure")
    if cert.get("subject_verified") is not True:
        out.append(f"the certificate's subject is not verified (subject_verified={cert.get('subject_verified')!r}, status {cert.get('subject_status')!r}): it may not describe this candidate")
    if (cert.get("generation_check") or {}).get("all_current") is not True:
        out.append("the certificate's evidence is not all current for its generation")
    runs = cert.get("evidence_runs") or {}
    if runs.get("all_versioned") is not True or runs.get("legacy_unversioned"):
        out.append("the certificate's evidence includes an unversioned or legacy run")
    refusals = cert.get("refusals")
    if not isinstance(refusals, list):
        out.append("the certificate carries no refusals list to examine")
        refusals = []
    red = [r for r in refusals if isinstance(r, str) and r.startswith(_RED_PREFIX)]
    if len(red) != 1 or red[0] != f"{_RED_PREFIX}{failed}":
        out.append("the certificate's RED-gates refusal is missing or is not exactly its required_failed set")
    for reason in refusals:
        if not isinstance(reason, str):
            out.append(f"an unreadable refusal entry: {reason!r}")
        elif reason.startswith(_RED_PREFIX):
            continue
        elif reason.startswith(_IK_PREFIX) and "directional_reach" in failed:
            continue                    # the IK-matrix cells ARE the measured detail of the failed directional_reach gate
        else:
            out.append(f"the certificate carries a refusal this decision cannot cover: {reason[:160]}")
    return out


def current_facts(repo_root, manifest: dict, platform: str, certificate: dict, parity: dict) -> dict:
    """What the candidate and its certificate ARE now, measured. The certificate block comes from the STORED certificate, reloaded and validated; `certificate` (the publisher's summary) is only cross-checked."""
    from factory.avatar import parity as parity_mod
    from factory.avatar import publish as publish_mod
    avatar_id = (manifest.get("avatar") or {}).get("id")
    cur = parity_mod.current_bindings(repo_root, manifest, avatar_id, platform)
    source = ((parity or {}).get("links") or {}).get("source") or {}
    stored = stored_certificate(repo_root, manifest, platform, parity)
    problems = certificate_problems(stored)
    if stored is not None and isinstance(certificate, dict) and certificate.get("certificate_sha256") not in (None, stored.get("certificate_sha256")):
        problems.append("the certificate the publisher summarised is not the stored certificate")
    s = stored or {}
    cert = {"certificate_id": s.get("certificate_id"), "certificate_sha256": s.get("certificate_sha256"), "result": s.get("result"), "required_failed": sorted(s.get("required_failed") or []),
            "required_unmeasured": sorted(s.get("required_unmeasured") or []), "generation": s.get("generation"), "subject_verified": s.get("subject_verified"),
            "subject_status": s.get("subject_status"), "refusals": list(s.get("refusals") or [])}
    return {
        "avatar_id": avatar_id,
        "platform": platform,
        "scope": SCOPE,
        "blend_sha256": cur.get("blend_sha256"),
        "fbx_sha256": cur.get("fbx_sha256"),
        "source_link_sha256": source.get("source_sha256"),
        "manifest_digest": publish_mod.manifest_digest(manifest["_path"]) if manifest.get("_path") else None,
        "certificate": cert,
        "certificate_problems": problems,
    }


def record(repo_root, manifest: dict, platform: str, certificate: dict, parity: dict, *, quote: str, quote_source: str, recorded_by: str, now=None) -> dict:
    """Write the decision, or refuse. Append-only: a file is named by its own hash and an existing one is never overwritten."""
    if platform != PLATFORM:
        raise OwnerDecisionRefused(f"an owner decision covers the Windows (pc) publication only, not {platform!r}")
    for label, text in (("quote", quote), ("quote_source", quote_source), ("recorded_by", recorded_by)):
        if not isinstance(text, str) or not text.strip():
            raise OwnerDecisionRefused(f"{label} is required: the owner's actual words and where they came from are the only authorization")
    if len(quote.strip()) < 20:
        raise OwnerDecisionRefused("the quote is too short to be the owner's actual words")
    facts = current_facts(repo_root, manifest, platform, certificate, parity)
    cert = facts["certificate"]
    if facts["certificate_problems"]:
        raise OwnerDecisionRefused("the certificate is not eligible for an owner decision: " + "; ".join(facts["certificate_problems"]))
    if not (_is_sha(facts["blend_sha256"]) and _is_sha(facts["fbx_sha256"]) and _is_sha(facts["manifest_digest"]) and _is_sha(cert["certificate_sha256"])):
        raise OwnerDecisionRefused("the candidate, FBX, manifest or certificate cannot be hashed now, so there is nothing exact to bind")
    if facts["source_link_sha256"] != facts["blend_sha256"]:
        raise OwnerDecisionRefused("the provenance source link is not the manifest's blend: the certificate may describe a different candidate")
    body = {"schema": SCHEMA, "avatar_id": facts["avatar_id"], "platform": platform, "scope": SCOPE, "blend_sha256": facts["blend_sha256"],
            "fbx_sha256": facts["fbx_sha256"], "manifest_digest": facts["manifest_digest"], "certificate": cert,
            "accepts": {"failed_gates": list(cert["required_failed"]), "note": "disclosed failures accepted for ONE private Windows publication; the certificate remains MOTION_REFUSED"},
            "authorization": {"quote": quote.strip(), "source": quote_source.strip(), "recorded_by": recorded_by.strip()},
            "recorded_utc": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    body["decision_sha256"] = decision_sha256(body)
    directory = decisions_dir(repo_root, facts["avatar_id"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{body['decision_sha256'][:16]}.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != body and existing.get("decision_sha256") != body["decision_sha256"]:
            raise OwnerDecisionRefused(f"{path} exists with different content; decisions are never overwritten")
        return {"path": str(path), "decision": existing, "written": False}
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"path": str(path), "decision": body, "written": True}


def verify(repo_root, manifest: dict, platform: str, certificate: dict, parity: dict) -> dict:
    """The newest decision that is EXACTLY about the present candidate, or why none is. Never raises: absence and mismatch are results."""
    avatar_id = (manifest.get("avatar") or {}).get("id")
    out = {"valid": False, "decision_id": None, "path": None, "accepted_failed_gates": [], "problems": [], "considered": []}
    directory = decisions_dir(repo_root, avatar_id or "")
    files = sorted(directory.glob("*.json")) if directory.is_dir() else []
    if not files:
        out["problems"].append("no owner decision is recorded for this avatar")
        return out
    now = current_facts(repo_root, manifest, platform, certificate, parity)
    best = None
    for path in files:
        problems = []
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out["considered"].append({"path": str(path), "problems": ["unreadable"]})
            continue
        if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
            problems.append("not an af-owner-release-decision/1 document")
        else:
            if rec.get("decision_sha256") != decision_sha256(rec) or path.stem != str(rec.get("decision_sha256"))[:16]:
                problems.append("the decision does not hash to its own decision_sha256 (edited after it was recorded)")
            for key in ("avatar_id", "platform", "scope", "blend_sha256", "fbx_sha256", "manifest_digest"):
                if rec.get(key) != now.get(key):
                    problems.append(f"{key} differs from the present ({str(rec.get(key))[:12]} != {str(now.get(key))[:12]})")
            if platform != PLATFORM or rec.get("platform") != PLATFORM or rec.get("scope") != SCOPE:
                problems.append("the decision is for the Windows private publication only")
            c_then, c_now = rec.get("certificate") or {}, now["certificate"]
            for key in _CERT_KEYS:
                if c_then.get(key) != c_now.get(key):
                    problems.append(f"certificate {key} differs from the current stored certificate")
            if sorted(((rec.get("accepts") or {}).get("failed_gates")) or []) != c_now["required_failed"]:
                problems.append("the accepted failed-gate set is not exactly the current certificate's failed-gate set")
            problems += [f"current certificate: {p}" for p in now["certificate_problems"]]
            if now["source_link_sha256"] != now["blend_sha256"]:
                problems.append("the provenance source link is not the manifest's blend")
            auth = rec.get("authorization") or {}
            if not all(isinstance(auth.get(k), str) and auth[k].strip() for k in ("quote", "source", "recorded_by")):
                problems.append("the decision carries no owner quote, source and recorder")
        out["considered"].append({"path": str(path), "problems": problems})
        if not problems:
            best = (path, rec)
    if best is None:
        out["problems"].append("no recorded owner decision matches this exact candidate, manifest and certificate")
        for row in out["considered"]:
            out["problems"] += [f"{Path(row['path']).name}: {p}" for p in row["problems"]]
        return out
    path, rec = best
    out.update(valid=True, decision_id=rec["decision_sha256"], path=str(path), accepted_failed_gates=list(rec["accepts"]["failed_gates"]),
               quote=rec["authorization"]["quote"], quote_source=rec["authorization"]["source"], recorded_utc=rec.get("recorded_utc"))
    return out
