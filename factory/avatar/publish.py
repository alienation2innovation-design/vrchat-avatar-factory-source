"""Publishing: gates first, transmission last.

THE RULE THIS MODULE EXISTS FOR

No upload happens unless every one of these is true for THIS run:

  assembled          the AUTO2 scene and prefab exist
  build_tested       AUTO3 Build & Test passed
  authenticated      the SDK reports a signed-in user who may publish
  visibility_private the manifest declares `private`
  thumbnail          a rendered image exists
  rights_confirmed   the operator confirmed rights, this run
  upload_approved    the operator approved the upload, this run
  licensing_ok       the licensing ledger permits it

Any one missing means NO UPLOAD. The two approvals are command-line
flags rather than configuration on purpose: a setting that could be
left on is not a gate.

NOTHING SENSITIVE IS EVER RECORDED. The factory reads authentication
STATE from the SDK and never a credential. `redact()` is applied to
every report before it is written, and a test asserts the words it
looks for.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

#: Conditions that must all hold before anything is transmitted.
REQUIRED = (
    "assembled",
    "build_tested",
    "source_parity",
    "motion_certificate",
    "authenticated",
    "visibility_private",
    "thumbnail",
    "licensing_ok",
    "rights_confirmed",
    "upload_approved",
)

#: Gate names the operator can be stopped at.
GATE_AUTH = "AUTH_REQUIRED"
GATE_RIGHTS = "RIGHTS_CONFIRMATION"
GATE_APPROVAL = "FINAL_PRIVATE_PUBLISH_APPROVAL"
GATE_SOURCE_PARITY = "SOURCE_PARITY"
GATE_MOTION_CERTIFICATE = "MOTION_CERTIFICATE"

#: Anything matching these never reaches a report or a log. The
#: factory has no reason to hold any of it, so the safest handling is
#: to make it impossible to write by accident.
_SECRET_KEYS = re.compile(
    r"(password|passwd|secret|token|cookie|auth[-_]?key|apikey|"
    r"api[-_]?key|session|credential|mfa|totp|twofactor|2fa|otp|"
    r"bearer|authorization)",
    re.IGNORECASE)

_REDACTED = "[redacted]"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def redact(value):
    """Strip anything that looks like a credential, at any depth."""
    if isinstance(value, dict):
        out = {}
        for key, inner in value.items():
            if isinstance(key, str) and _SECRET_KEYS.search(key):
                out[key] = _REDACTED
            else:
                out[key] = redact(inner)
        return out
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value


def manifest_digest(path: Path) -> str:
    """What was approved, pinned. A manifest edited between the gate
    and the upload is a different decision."""
    return hashlib.sha256(
        Path(path).read_bytes()).hexdigest()


def file_digest(path) -> str | None:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


class Gate:
    """One human gate: what it needs, and what it says."""

    def __init__(self, name: str, why: str, action: str) -> None:
        self.name = name
        self.why = why
        self.action = action

    def as_dict(self) -> dict:
        return {"gate": self.name, "why": self.why,
                "one_action": self.action}


def evaluate(preflight: dict, approvals: dict,
             evidence: dict) -> dict:
    """Which conditions hold, and which gate stops the run.

    Returns the conditions, the first blocking gate (or None), and the
    reason. Nothing here transmits: it decides whether anything may.
    """
    from factory.qa import packet_guard as _PG
    _PG.assert_mapping_inputs({"preflight": preflight, "approvals": approvals, "evidence": evidence}, what="publish.evaluate")
    # The gate's instruction has to continue THIS run. Without the
    # platform, an Android run ended by telling the operator to type a
    # command that publishes PC -- obeyed exactly, and still wrong.
    platform = (evidence or {}).get("platform") or "pc"
    where = "" if platform == "pc" else f" --platform {platform}"
    auth = (preflight or {}).get("authentication") or {}
    visibility = (preflight or {}).get("visibility") or {}
    thumbnail = (preflight or {}).get("thumbnail") or {}

    # SOURCE PARITY. Links 1-4 for THIS platform: the master is the
    # file the pointer claims, the FBX came from that master, Unity
    # imported that FBX, and the build recorded the digests it used.
    #
    # DELIBERATELY LINKS 1-4 AND NOT 1-6. A stale server package is
    # the REASON to publish, and an attestation cannot precede the
    # build it attests -- gating either here would deadlock the staged
    # recovery this whole layer exists to permit.
    parity = (evidence or {}).get("source_parity") or {}
    # THE MOTION CERTIFICATE. A green Performance Rank and a clean SDK
    # panel have never once measured whether this avatar's arms reach
    # or whether its fingers curl without dragging their neighbours.
    # The published Quest tier had rank `Good`, no alerts, and 17% of
    # the master's vertices left on every digit.
    #
    # ABSENT IS NEVER A PASS. A publish with no certificate is a
    # publish of an artefact nobody measured.
    certificate = (evidence or {}).get("motion_certificate")
    conditions = {
        "assembled": bool(evidence.get("assembled")),
        "build_tested": bool(evidence.get("build_tested")),
        "source_parity": bool(parity.get("local_chain_current")),
        "motion_certificate": bool(
            certificate and certificate.get("satisfied")),
        "authenticated": (auth.get("state") == "authenticated"
                          and bool(auth.get("can_publish_avatars"))),
        "visibility_private": (visibility.get("allowed") is True
                               and visibility.get("release_status")
                               == "private"),
        "thumbnail": bool(thumbnail.get("rendered")),
        "licensing_ok": bool(evidence.get("licensing_ok")),
        "rights_confirmed": bool(approvals.get("rights_confirmed")),
        "upload_approved": bool(approvals.get("upload_approved")),
    }
    # THE OWNER'S DECISION CANNOT MAKE A CERTIFICATE SATISFIED, and never does: `conditions["motion_certificate"]` above stays what the certificate says.
    # `evidence["owner_decision"]` (factory.avatar.ownerdecision.verify) says whether a recorded decision is EXACTLY about this candidate, manifest and failed-gate
    # set; only then does it stand in for that one requirement, visibly, in `motion`. Every other condition stays mandatory.
    owner = (evidence or {}).get("owner_decision") or {}
    owner_valid = bool(owner.get("valid")) and certificate is not None and not certificate.get("satisfied")
    conditions["motion_owner_decision"] = owner_valid
    missing = [name for name in REQUIRED if not conditions[name]]
    if owner_valid and "motion_certificate" in missing:
        missing.remove("motion_certificate")

    gate = None
    if not conditions["source_parity"]:
        broken = parity.get("links_not_current") or []
        links = parity.get("links") or {}
        detail = "; ".join(
            f"{name}: {links.get(name, {}).get('status', '?')} -- "
            f"{links.get(name, {}).get('why', 'no evidence')}"
            for name in broken
            if name in ("source", "fbx", "unity_import", "build"))
        gate = Gate(
            GATE_SOURCE_PARITY,
            "This platform's provenance chain is not current, so the "
            "bundle about to be transmitted cannot be shown to come "
            "from the promoted master. Presence is not parity, and a "
            "Unity project holding a stale import builds a stale "
            "avatar that every budget check calls fine."
            + (f" Measured: {detail}" if detail else ""),
            "af-avatar.cmd assemble <id>" + where)
    elif not conditions["motion_certificate"] and not owner_valid:
        if not certificate:
            why = ("No Motion Certificate has been issued for this "
                   "artefact at this generation. A green Performance "
                   "Rank and a clean SDK panel have never measured "
                   "whether the arms reach or the fingers curl "
                   "without dragging their neighbours.")
        else:
            red = sorted(certificate.get("required_failed") or [])
            grey = sorted(certificate.get("required_unmeasured") or [])
            why = ("The Motion Certificate is not satisfied."
                   + (f" RED: {red}." if red else "")
                   + (f" NO EVIDENCE (never a pass): {grey}."
                      if grey else "")
                   + " Refusing here is the system working; waiving a "
                     "red gate to obtain a certificate is what it "
                     "exists to prevent.")
        gate = Gate(GATE_MOTION_CERTIFICATE, why,
                    "af-avatar.cmd certify-motion <id>" + where)
    elif not conditions["authenticated"]:
        gate = Gate(
            GATE_AUTH,
            "VRChat authentication is required before anything can be "
            "published, and only VRChat's own login may collect it.",
            # `--private` is included because the CLI requires it.
            # A gate that prints a command the CLI then refuses is
            # worse than no instruction at all.
            "af-avatar.cmd publish <id>" + where + " --private --login")
    elif not conditions["rights_confirmed"]:
        gate = Gate(
            GATE_RIGHTS,
            "Publishing requires confirming that the avatar "
            "information is accurate and that you have the rights to "
            "this content. VRChat presents its own agreement during "
            "the upload; this factory writes no legal text.",
            "af-avatar.cmd publish <id>" + where + " --private "
            "--confirm-rights")
    elif not conditions["upload_approved"]:
        gate = Gate(
            GATE_APPROVAL,
            "Final approval for one PRIVATE upload. Approval is per "
            "run and is never stored in configuration.",
            "af-avatar.cmd publish <id>" + where + " --private "
            "--confirm-rights --approve-upload")

    motion = {"certificate_satisfied": conditions["motion_certificate"],
              "certificate_result": (certificate or {}).get("result"),
              "certificate_id": (certificate or {}).get("certificate_id"),
              "required_failed": sorted((certificate or {}).get("required_failed") or []),
              "required_unmeasured": sorted((certificate or {}).get("required_unmeasured") or []),
              "owner_decision_valid": owner_valid,
              "owner_decision_id": owner.get("decision_id") if owner_valid else None,
              "owner_decision_problems": [] if owner_valid else list(owner.get("problems") or []),
              "note": ("the Motion Certificate is NOT satisfied; a recorded owner decision for exactly this candidate, manifest and failed-gate set stands in for "
                       "that one requirement" if owner_valid else "no valid owner decision: the certificate alone decides")}
    return {
        "conditions": conditions,
        "motion": motion,
        "missing": missing,
        "may_upload": not missing,
        "gate": gate.as_dict() if gate else None,
        "blocked_by": [name for name in missing
                       if name not in ("rights_confirmed",
                                       "upload_approved")],
    }


def summary(preflight: dict, manifest: dict, evidence: dict) -> list:
    """The publish summary an operator approves, in their own terms.

    Everything here is measured. Nothing is a placeholder, because an
    operator who learns that one line is decorative stops reading all
    of them.
    """
    avatar = manifest.get("avatar") or {}
    publish = manifest.get("publish") or {}
    performance = (preflight or {}).get("performance") or {}
    thumbnail = (preflight or {}).get("thumbnail") or {}
    identity = (preflight or {}).get("identity") or {}
    counts = performance.get("measured_here") or {}

    tags = publish.get("tags") or []
    warnings = publish.get("content_warnings") or []

    out = ["", "  PRIVATE PUBLISH SUMMARY", ""]
    out.append(f"    avatar name        {avatar.get('name')}")
    if avatar.get("title"):
        # Lore, shown for completeness. The SDK has no title field, so
        # this is never transmitted and says so.
        out.append(f"    title              {avatar['title']}"
                   f"   (not transmitted: no SDK field)")
    out.append(f"    avatar id          {avatar.get('id')}"
               f"   (internal slug, unchanged)")
    existing = identity.get("blueprint_id")
    out.append(f"    VRChat avatar      "
               f"{existing or 'NEW (first creation)'}")
    out.append(f"    operation          {identity.get('operation')}")
    out.append(f"    visibility         PRIVATE")
    description = (publish.get("description")
                   or avatar.get("description") or "-")
    out.append(f"    description        {description}")
    out.append(f"    tags               "
               f"{', '.join(tags) if tags else '-'}")
    meta = (preflight or {}).get("metadata") or {}
    styles = meta.get("styles") or {}
    present = meta.get("content_warning_tags_present") or []
    labels = meta.get("content_warning_labels") or []
    if present:
        shown = ", ".join(
            f"{label} ({tag})"
            for tag, label in zip(present, labels or present))
    else:
        shown = "none"
    out.append(f"    content warnings   {shown}")
    out.append(f"    primary style      "
               f"{styles.get('primary_name') or '-'}"
               f"  [{styles.get('primary_id') or 'unresolved'}]")
    out.append(f"    secondary style    "
               f"{styles.get('secondary_name') or '-'}"
               f"  [{styles.get('secondary_id') or 'unresolved'}]")
    out.append(f"    acknowledgement    "
               f"{publish.get('acknowledgement') or '-'}")
    # READ, never asserted. This line said "PC (StandaloneWindows64)"
    # unconditionally, so an Android run that had silently built for PC
    # printed a true-looking sentence that happened to be the bug.
    built_for = ((preflight.get("unity") or {}).get("platform")
                 or "unknown")
    out.append(f"    platform           {built_for}")
    out.append(f"    performance rank   "
               f"{performance.get('performance_rank') or 'unavailable'}")
    triangles = (counts.get("triangles")
                 or performance.get("polygons") or "-")
    out.append(f"    triangles          {triangles}")
    materials = (counts.get("materials")
                 or performance.get("material_slots") or "-")
    out.append(f"    materials          {materials}")
    out.append(f"    bundle             "
               f"{evidence.get('bundle_bytes') or 'not built yet'}")
    out.append(f"    thumbnail          "
               f"{thumbnail.get('path') or '-'}")
    out.append(f"    thumbnail sha256   "
               f"{(thumbnail.get('sha256') or '-')[:32]}")
    out.append(f"    licensing ledger   "
               f"{evidence.get('licensing_status') or 'unknown'}")
    cert = evidence.get("motion_certificate") or {}
    owner = evidence.get("owner_decision") or {}
    if cert and not cert.get("satisfied"):
        out.append(f"    MOTION CERTIFICATE {cert.get('result') or 'REFUSED'} ({cert.get('certificate_id')})")
        out.append(f"      failed gates     {', '.join(sorted(cert.get('required_failed') or [])) or '-'}")
        out.append(f"      unmeasured gates {', '.join(sorted(cert.get('required_unmeasured') or [])) or 'none'}")
        if owner.get("valid"):
            out.append(f"      OWNER DECISION   {owner.get('decision_id')}  accepts exactly these failures for this private Windows publication")
            out.append(f"      owner's words    {owner.get('quote')}  [{owner.get('quote_source')}]")
        else:
            out.append(f"      OWNER DECISION   none valid for this candidate: {'; '.join(owner.get('problems') or ['none recorded'])[:200]}")
    out.append("")
    return out


def write_record(path: Path, record: dict) -> dict:
    """Write the publish evidence, redacted."""
    safe = redact(record)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(safe, indent=2, sort_keys=True),
                    encoding="utf-8")
    return safe
