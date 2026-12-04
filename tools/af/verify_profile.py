"""Avatar-neutral verification profile and provenance guard for
`tools.af.arm_process_verify`.

PROFILE. Which launcher, poses, digit instrument and instrument labels a
verification run uses is derived from the manifest and its `arm_mechanics`
record -- never from a Lord Z default:

  * the record may carry `verification`:
        {"arm_board": {"poses": "a,b,c", "runner": ["-m", "tools.x", "stage"]},
         "digit_deform": {"stage_launcher": ["-m", "tools.x", "stage"],
                          "script": "blender_scripts/qa/x.py",
                          "instrument": "x_digit_deform"}}
  * absent that block, an avatar whose DECLARED identity (armprocess.Identity,
    exact membership) carries Lord Z's anatomy contract gets the recorded Lord
    Z profile (LORD_Z_PROFILE below: the only place a Lord Z script name
    appears);
  * `arm_board.garment_prefix` (comma list) names the avatar's garment objects
    for the deformation board (`--garment-prefix`);
  * any other avatar gets the neutral profile: the generic arm board, generic
    poses, and NO digit instrument (reported NOT_MEASURED, never borrowed).

A non-Lord-Z identity that names the recorded Lord Z digit instrument is refused.

IDENTITY. Who a record belongs to is a DECLARED relation, never a substring:
`identity: {lineage, product, anatomy_contract, relations: [{subject,
relation, object}]}` in the arm_mechanics record (factory.limbs.armprocess).
Acceptance is exact membership: 'lord-z-arm-v4-evil' and 'not-lord-z' are not
Lord Z. A legacy record with no block is given the manifest's own lineage only.

PROVENANCE. `check_provenance` refuses, before any launch, a record whose
files, approval or candidate belong to a different avatar or candidate:
foreign evidence (a document declaring an owner that is not a declared
identity), an inherited approval, or evidence not bound to the candidate
sha256 (evidence dirs are checked with certify._record_problems: each record
must name the candidate and lineage as its subject). It reuses `factory.limbs.armprocess` for hash-bound reads and
adds only the avatar/candidate bindings that guard does not carry.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from factory.limbs import armprocess

LORD_Z_ANATOMY = "contracts/anatomy/lord-z.json"

NEUTRAL_POSES = "neutral,horizontal,flex45,flex90,flex120"
GENERIC_BOARD_RUNNER = ["-m", "tools.lb_qa", "arm_deformation_board"]

LORD_Z_PROFILE = {
    "arm_board": {"poses": "neutral,horizontal,flex45,flex90,flex120,roll_in,roll_out,hand_roll_in,hand_roll_out",
                  "runner": GENERIC_BOARD_RUNNER,
                  "garment_prefix": "Beeruz_Arm"},
    "digit_deform": {"stage_launcher": ["-m", "tools.af.lord_z_replay", "stage"],
                     "script": "blender_scripts/qa/lord_z_digit_deform.py",
                     "instrument": "lord_z_digit_deform"},
}

#: keys a document may use to say WHOSE it is; each must be a declared identity
ID_KEYS = ("avatar", "avatar_id", "lineage", "product")


class ProvenanceError(ValueError):
    """The record, its approval or its evidence is not this avatar's / this candidate's."""


# --------------------------------------------------------------------------
# identity: DECLARED relationships, exact membership. Never substrings, never
# spelling similarity: 'lord-z-arm-v4-evil' and 'not-lord-z' are simply names
# nobody declared.
#
#   arm_mechanics record:  "identity": {"lineage": ..., "product": ...,
#       "anatomy_contract": ..., "relations": [{"subject", "relation",
#       "object"}]}   -- the block factory.limbs.armprocess.Identity reads and
#       `python -m factory.limbs.armprocess bind-hinge` writes.
#
# A legacy record with no `identity` block gets the only identity the manifest
# itself declares (lineage = product = avatar.id, the manifest's anatomy
# contract, NO relations) -- so nothing but that exact lineage is accepted.
# --------------------------------------------------------------------------

def resolve_identity(manifest, process):
    """(Identity, source) for this manifest + record, or ProvenanceError."""
    avatar = (manifest.get("avatar") or {}).get("id")
    contract = (manifest.get("rig") or {}).get("anatomy_contract")
    block = (process or {}).get("identity")
    try:
        if block is not None:
            ident, source = armprocess.Identity(block), "declared by the arm_mechanics record"
        else:
            if not (isinstance(avatar, str) and avatar):
                raise ProvenanceError("manifest avatar.id missing")
            ident = armprocess.Identity({"lineage": avatar, "product": avatar,
                                         "anatomy_contract": contract, "relations": []})
            source = "derived from the manifest (legacy record: no identity block, no declared relations)"
    except armprocess.ArmProcessError as exc:
        raise ProvenanceError("identity: %s" % exc) from exc
    if not ident.accepts("lineage", avatar):
        raise ProvenanceError("manifest lineage %r is not declared by this record's identity (declared: %s)"
                              % (avatar, sorted(ident.lineages)))
    if ident.contracts and not ident.accepts("anatomy_contract", contract):
        raise ProvenanceError("manifest anatomy contract %r is not the record's declared %s"
                              % (contract, sorted(ident.contracts)))
    return ident, source


def _declared_owner(doc, ident, label, avatar_id):
    """Every ownership key a document carries must be a declared identity."""
    for key in ID_KEYS:
        value = (doc or {}).get(key)
        if value is not None and not ident.accepts_any(value):
            raise ProvenanceError("%s belongs to %s %r, not %r (foreign evidence: not a declared identity)"
                                  % (label, key, value, avatar_id))


def _is_lord_z_profile_member(digit) -> bool:
    ref = LORD_Z_PROFILE["digit_deform"]
    return (digit.get("stage_launcher") == ref["stage_launcher"] or digit.get("script") == ref["script"]
            or digit.get("instrument") == ref["instrument"])


def resolve_profile(repo_root, manifest, process=None) -> dict:
    """The neutral verification profile for this manifest (see module doc)."""
    ident, id_source = resolve_identity(manifest, process)
    declared = (process or {}).get("verification")
    contract = (manifest.get("rig") or {}).get("anatomy_contract")
    is_lord_z = contract == LORD_Z_ANATOMY and ident.accepts("anatomy_contract", LORD_Z_ANATOMY)
    if isinstance(declared, dict):
        src, block = "arm_mechanics.verification", declared
    elif is_lord_z:
        src, block = "lord-z profile (identity declares the Lord Z anatomy contract %s)" % LORD_Z_ANATOMY, LORD_Z_PROFILE
    else:
        src, block = "neutral default", {}
    board = dict(block.get("arm_board") or {})
    digit = block.get("digit_deform")
    profile = {"source": src,
               "avatar": (manifest.get("avatar") or {}).get("id"),
               "anatomy_contract": contract,
               "identity": {"source": id_source, "lineage": ident.lineage, "product": ident.product,
                            "anatomy_contract": ident.contract, "lineages": sorted(ident.lineages)},
               "arm_board": {"poses": board.get("poses") or NEUTRAL_POSES,
                             "runner": list(board.get("runner") or GENERIC_BOARD_RUNNER),
                             "garment_prefix": board.get("garment_prefix")},
               "digit_deform": None}
    if digit:
        for key in ("stage_launcher", "script"):
            if not digit.get(key):
                raise ProvenanceError("verification.digit_deform.%s missing" % key)
        if not is_lord_z and _is_lord_z_profile_member(digit):
            raise ProvenanceError("verification profile names the recorded Lord Z digit instrument, which belongs "
                                  "to another avatar (this identity does not declare the Lord Z anatomy "
                                  "contract %s)" % LORD_Z_ANATOMY)
        profile["digit_deform"] = {"stage_launcher": list(digit["stage_launcher"]), "script": digit["script"],
                                   "instrument": digit.get("instrument") or "digit_deform"}
        script = (Path(repo_root) / digit["script"]).resolve()
        if not _inside(repo_root, script) or not script.is_file():
            raise ProvenanceError("digit instrument script %s does not exist in this repository" % digit["script"])
    if (board.get("garment_prefix") or "").strip() == "" and board.get("garment_prefix") is not None:
        raise ProvenanceError("verification.arm_board.garment_prefix is empty")
    return profile


def _inside(repo_root, path) -> bool:
    try:
        Path(path).resolve().relative_to(Path(repo_root).resolve())
        return True
    except ValueError:
        return False


def _refs(process) -> list:
    out = []
    for key in ("candidate", "authoring", "checkpoint", "visual_approval"):
        out.append((key, process.get(key)))
    for i, link in enumerate(process.get("prepared_exports") or []):
        out.append(("prepared_exports[%d]" % i, link))
    return out


_SCHEMAS = {"authoring": "af-explicit-arm-chain/1", "checkpoint": "af-arm-chain-checkpoint/1"}


def check_provenance(repo_root, manifest, process=None) -> dict:
    """Refuse foreign evidence, an inherited approval, or an unbound candidate.

    Runs on the record's JSON before any process is launched. Every problem
    raises ProvenanceError naming the file and the mismatch. Returns the
    process record, the read approval and the resolved identity on success.

    Foreignness is DECLARED, not guessed from spelling: every document that
    says whose it is (`avatar`, `avatar_id`, `lineage`, `product`) must name
    an identity the record declares (exact membership); every referenced file
    must be hash-bound (armprocess reader) and lie inside this repository."""
    repo_root = Path(repo_root)
    reader = armprocess._Reader(repo_root)
    avatar_id = (manifest.get("avatar") or {}).get("id")
    try:
        if process is None:
            process = reader.document(manifest.get("arm_mechanics"), "process evidence",
                                      "af-arm-mechanics-process/1")
        ident, id_source = resolve_identity(manifest, process)
        if (process.get("avatar") is not None and not ident.accepts_any(process["avatar"])):
            raise ProvenanceError("arm_mechanics record belongs to avatar %r, not %r" % (process["avatar"], avatar_id))
        _declared_owner(process, ident, "arm_mechanics record", avatar_id)
        for label, ref in _refs(process):
            path = (ref or {}).get("path", (ref or {}).get("blend")) if isinstance(ref, dict) else None
            if not path:
                raise ProvenanceError("%s: path missing" % label)
            if not _inside(repo_root, reader.path(path, label)):
                raise ProvenanceError("%s: %s lies outside this repository (foreign evidence)" % (label, path))
        _, cand_sha = reader.reference(process.get("candidate"), "neutral candidate")
        approval = reader.document(process.get("visual_approval"), "visual approval", "af-arm-visual-approval/1")
        _declared_owner(approval, ident, "visual approval", avatar_id)
        if approval.get("candidate_sha256") != cand_sha:
            raise ProvenanceError("visual approval names candidate %s, the record's candidate is %s "
                                  "(an inherited approval)" % (approval.get("candidate_sha256"), cand_sha))
        checkpoint = reader.document(process.get("checkpoint"), "checkpoint", _SCHEMAS["checkpoint"])
        _declared_owner(checkpoint, ident, "checkpoint", avatar_id)
        _, ck_sha = reader.reference(checkpoint.get("output"), "checkpoint output")
        if approval.get("checkpoint_sha256") != ck_sha:
            raise ProvenanceError("visual approval names checkpoint %s, the record's checkpoint is %s "
                                  "(an inherited approval)" % (approval.get("checkpoint_sha256"), ck_sha))
        _declared_owner(reader.document(process.get("authoring"), "authoring", _SCHEMAS["authoring"]),
                        ident, "authoring report", avatar_id)
        bound = {cand_sha}
        for i, link in enumerate(process.get("prepared_exports") or []):
            prep = reader.document(link, "prepared export", "af-prune-material-slots/1")
            _declared_owner(prep, ident, "prepared_exports[%d]" % i, avatar_id)
            bound.add(reader.reference(prep.get("output"), "prepared output")[1])
        blend = (manifest.get("avatar") or {}).get("blend_source")
        if not blend:
            raise ProvenanceError("manifest avatar.blend_source missing")
        if reader.sha(reader.path(blend, "manifest blend_source")) not in bound:
            raise ProvenanceError("manifest candidate %s is not the approved candidate or a prepared derivative "
                                  "of it (evidence not bound to this candidate)" % blend)
    except armprocess.ArmProcessError as exc:
        raise ProvenanceError(str(exc)) from exc
    return {"process": process, "approval": approval, "candidate_sha256": cand_sha,
            "identity": ident, "identity_source": id_source}


_SHA_KEYS = ("candidate_sha256", "candidate_sha", "blend_sha256")
_ID_KEYS = ("avatar_id", "avatar", "lineage")


def check_evidence_dir(directory, avatar_id, candidate_sha256, *, must_name_sha=False, identity=None) -> None:
    """Refuse an evidence directory not bound to this avatar and candidate.

    `must_name_sha`: the directory name itself has to carry the candidate sha
    prefix (run dirs and candidate evidence dirs do). But a directory NAME is
    not evidence (factory.avatar.certify): every record inside must name the
    candidate sha256 and the lineage as its SUBJECT, and this reuses
    certify._record_problems for the motion-evidence shapes (rigpose subject,
    sweep generation, filed-under sha) beside the generic checks below. A
    document that declares a candidate hash must match; one that declares an
    owner must name `avatar_id` (or, given `identity`, a declared identity)."""
    d = Path(directory)
    if must_name_sha and candidate_sha256[:8] not in d.name:
        raise ProvenanceError("evidence dir %s is not named for candidate %s" % (d, candidate_sha256[:8]))
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        for k in _SHA_KEYS:
            v = doc.get(k)
            if isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) and v != candidate_sha256:
                raise ProvenanceError("%s: %s=%s is another candidate (expected %s)"
                                      % (f, k, v[:12], candidate_sha256[:12]))
        for k in _ID_KEYS:
            v = doc.get(k)
            if isinstance(v, str) and not (identity.accepts_any(v) if identity is not None else v == avatar_id):
                raise ProvenanceError("%s: %s=%r is another avatar (expected %r)" % (f, k, v, avatar_id))
    if d.is_dir():
        from factory.avatar import certify, ledger
        problems = certify._record_problems(d, candidate_sha256, ledger.generation_id(candidate_sha256),
                                            avatar_id)
        if problems:
            raise ProvenanceError("evidence dir %s: %s" % (d, "; ".join(problems)))


def certificate_evidence(repo_root, manifest, candidate_sha256, identity=None) -> dict:
    """The directories `certify-motion` will read for THIS candidate, admitted
    only when every record names the candidate as subject (certify's own
    rule). The candidate-named directory being rejected is a refusal: it was
    produced for this candidate, so a contradicting record is foreign."""
    from factory.avatar import certify
    found = certify.evidence_sources(repo_root, manifest, candidate_sha256)
    named = certify.candidate_evidence_dir(repo_root, manifest["avatar"]["id"], candidate_sha256).as_posix()
    for row in found["rejected"]:
        if row.get("dir") == named:
            raise ProvenanceError("candidate evidence %s rejected: %s" % (named, row.get("why")))
    return {"admitted": [Path(x).as_posix() for x in found["dirs"]], "rejected": found["rejected"]}
