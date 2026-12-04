"""Read-only, scoped visual prescreen before soliciting Gary's approval.

This validates evidence and attributed visual judgements; it is not an image
recognition model and never manufactures a visual judgement or Gary verdict.
Diagnostic viewing and recording actual human feedback do not use this gate.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

VIEWS = ("front", "side", "back", "detail")
CHECKS = ("reference_fidelity", "form", "proportions", "interfaces", "preservation")
PURPOSES = ("shape_target", "appearance", "motion")


class NotReady(ValueError):
    pass


def required_checks(purpose):
    if purpose not in PURPOSES:
        raise NotReady("unknown review purpose")
    return CHECKS + (("motion",) if purpose == "motion" else ())


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def record_path(repo, product, sha, scope, *, purpose="appearance", subject_kind="candidate"):
    if not isinstance(product, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", product):
        raise NotReady("invalid avatar identity")
    if not _sha(sha) or not _text(scope) or subject_kind not in ("candidate", "target"):
        raise NotReady("exact subject, kind and scope are required")
    required_checks(purpose)
    key = hashlib.sha256(json.dumps([sha, scope, purpose, subject_kind]).encode()).hexdigest()
    return Path(repo) / "avatar-projects" / product / "approval-readiness" / (key + ".json")


def _json(path):
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise NotReady("expected a JSON object: %s" % path)
    return doc


def _file(repo, ref, label):
    if not isinstance(ref, dict) or not _text(ref.get("path")) or not _sha(ref.get("sha256")):
        raise NotReady(label + ": missing path and hash")
    path = Path(repo) / ref["path"]
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != ref["sha256"]:
        raise NotReady(label + ": stale bytes")
    return path.resolve()


def _same(doc, binding, label):
    if any(doc.get(k) != v for k, v in binding.items()):
        raise NotReady(label + ": wrong avatar, subject, scope or purpose")


def _list(doc, key):
    value = doc.get(key)
    if not isinstance(value, list) or not value:
        raise NotReady(key + ": missing non-empty evidence list")
    return value


def _target_rulings(repo, product, scope, identities):
    """Gary's rulings on PROPOSED TARGETS (af-target-proposal-rulings/1, avatar-projects/<product>/diagnostics/*/rulings.json).

    `identities` are the hashes that ARE the proposal: the requested subject and, for a target, its manifest and the geometry the manifest renders.  A proposal Gary rejected stays
    rejected for that geometry whatever manifest later wraps it.  A source cited only as a comparison is not an identity and is never passed here.  Unreadable rulings are not an absence."""
    for rf in sorted((Path(repo) / "avatar-projects" / product / "diagnostics").glob("*/rulings.json")):
        try:
            doc = _json(rf)
        except (OSError, ValueError) as exc:
            raise NotReady("target rulings cannot be read (%s): the Lead must repair the record before solicitation" % rf.parent.name) from exc
        if doc.get("schema") != "af-target-proposal-rulings/1":
            continue
        props = doc.get("proposals")
        if not isinstance(props, list) or any(not isinstance(q, dict) for q in props):
            raise NotReady("target rulings cannot be read (%s): the Lead must repair the record before solicitation" % rf.parent.name)
        for q in props:
            if q.get("ruling") == "REJECTED" and q.get("subject_sha256") in identities:
                scopes = q.get("scopes") or []
                if scope == "whole-avatar" or not scopes or scope in scopes:
                    if q.get("by") == "Gary":
                        raise NotReady("REWORK: Gary rejected this proposed target (%s)" % q.get("id"))
                    # an INTERNAL rejection (author and independent review) of these exact bytes stands too: a later pair of CLEAN reviews of the same bytes does not erase it
                    raise NotReady("REWORK: this proposed target was rejected (%s, recorded by %s): %s" % (q.get("id"), q.get("by") or "an unnamed reviewer", str(q.get("reason") or "no reason recorded")[:400]))


def _package_rejections(repo, product, scope, identities):
    """A subject the scope's own reference package records as a REJECTED example (by Gary or by internal review) is not offered again: the record of a failed review outlives
    any later review of the same bytes.  This is what a RECORD says; it is reported apart from what the software measures (form checks)."""
    path = Path(repo) / "avatar-projects" / product / "reference-package" / ("%s.json" % scope)
    if scope == "whole-avatar" or not path.is_file():
        return
    try:
        rows = _json(path).get("examples") or []
    except (OSError, ValueError) as exc:
        raise NotReady("the reference package of %s cannot be read: whether this subject is a rejected example is unknown" % scope) from exc
    for e in rows if isinstance(rows, list) else []:
        if isinstance(e, dict) and e.get("kind") == "rejected" and e.get("subject_sha256") in identities:
            raise NotReady("REWORK: this exact subject is a rejected example of %s (%s, recorded by %s): %s" % (scope, e.get("id"), e.get("by") or "an unnamed reviewer", str(e.get("reason") or "no reason recorded")[:600]))


def _known_rejections(repo, product, sha, scope):
    """Join existing rulings/observations; malformed records are not an absence."""
    from factory.qa import packet_guard
    ruled = Path(repo) / "avatar-projects" / product / "candidate-rulings.json"
    if ruled.exists():
        rows = _json(ruled).get("rulings")
        if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
            raise NotReady("unreadable candidate rulings")
        if packet_guard.rejection_ruling(repo, product, sha):
            raise NotReady("REWORK: standing rejection of these exact bytes")
    _target_rulings(repo, product, scope, {sha})
    _package_rejections(repo, product, scope, {sha})
    observations = Path(repo) / "contracts/pipeline/visual-observations.jsonl"
    if observations.exists():
        rows = [json.loads(l) for l in observations.read_text(encoding="utf-8").splitlines() if l.strip()]
        retracted = {r.get("retracts") for r in rows if r.get("kind") == "retraction"}
        if any(r.get("product") == product and r.get("candidate_sha256") == sha
               and (scope == "whole-avatar" or r.get("component") in (scope, "whole-avatar")) and r.get("kind") == "observation"
               and r.get("severity") == "SERIOUS" and r.get("id") not in retracted for r in rows):
            raise NotReady("REWORK: serious visual defect remains open in this scope")
    events = Path(repo) / "chronicle" / product / "events.jsonl"
    if events.exists():
        from factory.chronicle.writer import Chronicle
        from factory.chronicle.event import ChronicleError
        try:
            superseded = Chronicle(repo, product).superseded_ids()
        except ChronicleError as exc:
            raise NotReady("rejection history cannot be read: " + str(exc)) from exc
        rows = [json.loads(l) for l in events.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rows:
            decision = r.get("decision")
            if (r.get("actor_type") == "gary" and (r.get("subject") or {}).get("sha256") == sha
                    and r.get("event_id") not in superseded
                    and isinstance(decision, dict)
                    and decision.get("verdict") in ("REJECT_VISUAL", "CHANGE_AGAIN")):
                rejected_scope = r.get("component_id") or r.get("scope")
                if not rejected_scope:
                    # The actual console ceremony records a gate/request, not
                    # component_id. Recover scope from that exact request.
                    matches = {q.get("component_id") or q.get("scope") for q in rows
                               if q.get("event_type") == "visual_review_requested"
                               and q.get("request_id") == r.get("human_test_request_id")
                               and q.get("gate") == r.get("gate")
                               and (q.get("subject") or {}).get("sha256") == sha}
                    matches.discard(None)
                    if len(matches) == 1:
                        rejected_scope = matches.pop()
                    elif r.get("event_type") == "face_assembly_record":
                        from factory.qa import face_records as FR
                        if r.get("gate") in FR.GATE_REGION.values():
                            rejected_scope = "face-region"
                        elif r.get("gate") == FR.GATE_BASELINE:
                            rejected_scope = "face"
                        elif r.get("gate") == FR.GATE_CARRIER:
                            rejected_scope = "whole-avatar"
                if scope != "whole-avatar" and not rejected_scope:
                    raise NotReady("a current Gary rejection has unresolved scope; the Lead must reconcile its request before solicitation")
                if scope != "whole-avatar" and rejected_scope not in (scope, "whole-avatar"):
                    continue
                # A fresh CLEAN review cannot overrule Gary. Explicitly changed
                # bytes are the normal recovery; human verdicts stay recordable.
                raise NotReady("REWORK: Gary rejected this subject in this scope")


def _subject(repo, packet, sha):
    path = _file(repo, packet.get("subject"), "subject")
    scheme = packet.get("identity_kind", "file_sha256")
    if scheme == "file_sha256":
        if packet["subject"]["sha256"] != sha:
            raise NotReady("subject file does not identify the requested bytes")
        return packet["subject"]["sha256"]
    if scheme == "preserve_template_digest":
        from factory.preserve import template
        from factory.preserve.refusals import Refused
        try:
            receipt = template.load_template_receipt(path, Path(repo))
        except Refused as exc:
            raise NotReady("template evidence no longer holds: " + str(exc)) from exc
        if receipt.candidate_sha256 != sha:
            raise NotReady("template receipt does not identify the requested digest")
        package = (Path(repo) / receipt.document["package"]["path"]).with_suffix(".npz")
        return hashlib.sha256(package.read_bytes()).hexdigest()
    raise NotReady("unsupported subject identity scheme")


def _native_capture(repo, packet, capture, subject_sha):
    """Reopen a producer's receipt, never accept renamed image labels as views.

    af-render-identity/2 uses the existing Blender renderer body frame. Other
    producer formats stay unqualified until an explicit adapter is implemented.
    """
    native = _json(_file(repo, capture.get("render_identity"), "native render identity"))
    if native.get("schema") != "af-render-identity/2":
        raise NotReady("native capture format is not qualified for this prescreen")
    pins = []
    geometry_subjects = set()
    body = native.get("body") or {}
    for key in ("blend", "npz"):
        if body.get(key):
            pins.append({"path": body[key], "sha256": body.get(key + "_sha256")})
            geometry_subjects.add(body.get(key + "_sha256"))
    pins += body.get("textures", [])
    if capture.get("treatment") == "textured" and body.get("blend") and not body.get("textures"):
        raise NotReady("full-material body capture has no bound textures")
    for c in native.get("components", []):
        for key in ("npz", "albedo", "normal"):
            if capture.get("treatment") == "textured" and not c.get(key):
                raise NotReady("full-material component capture lacks " + key)
            if c.get(key):
                pins.append({"path": c[key], "sha256": c.get(key + "_sha256")})
                if key == "npz":
                    geometry_subjects.add(c.get(key + "_sha256"))
    if packet.get("subject_kind") == "target":
        target = _json(_file(repo, packet["subject"], "target manifest"))
        if target.get("schema") != "af-visual-target/1" or target.get("product") != packet["product"] or target.get("scope") != packet["scope"]:
            raise NotReady("a target needs its own scoped manifest, not another candidate's approval")
        _file(repo, target.get("rendered_subject"), "target geometry")
        if not target.get("alignment") or not target.get("protected_interfaces") or native.get("target_manifest") != packet["subject"]:
            raise NotReady("target alignment and protected interfaces must be bound by the render")
        _target_fit(repo, target)
        subject_sha = target["rendered_subject"]["sha256"]
        # the RESOLVED target: a manifest is only a wrapper, so Gary's rulings are applied to the geometry it actually renders (and to the manifest itself), in this product and scope
        _target_rulings(repo, packet["product"], packet["scope"], {packet["subject"]["sha256"], subject_sha})
    if subject_sha not in geometry_subjects:
        raise NotReady("native render did not use the requested subject")
    for pin in pins:
        _file(repo, pin, "native render input")
    if capture["treatment"] == "textured" and native.get("mode") != "PRODUCTION_FULL_MATERIAL":
        raise NotReady("clay or diagnostic native renders cannot establish appearance")
    native_views = native.get("views", [])
    for row in capture["images"]:
        view = row["view"]
        found = [v for v in native_views if v.get("name") == row.get("render_view", view)]
        if len(found) != 1:
            raise NotReady("native render view missing or ambiguous")
        actual = found[0]
        if actual.get("sha256") != row["image"]["sha256"] or _file(repo, {"path": actual.get("file"), "sha256": actual.get("sha256")}, "native image") != _file(repo, row["image"], "capture image"):
            raise NotReady("capture image differs from the native render")
        camera = actual.get("camera") or {}
        direction = camera.get("dir")
        if (not isinstance(direction, list) or len(direction) != 3
                or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in direction)
                or not camera.get("ortho_scale") or not camera.get("dist")):
            raise NotReady("native view has no complete camera")
        x, y, _ = direction
        valid = {"front": y < 0 and abs(x) < abs(y) * .5,
                 "back": y > 0 and abs(x) < abs(y) * .5,
                 "side": abs(x) > 0 and abs(y) < abs(x) * .5}
        if view in valid and not valid[view]:
            raise NotReady("native camera does not cover the claimed view")


TARGET_FIT_SCHEMA = "af-target-fit/1"


def _target_fit(repo, target):
    """A target is proposed FOR one candidate: the manifest names the recipient (existing file, exact bytes) and binds fit evidence measured on that recipient for this target
    geometry, with a finite measurement for every protected interface.  A truthy `alignment` label fits nothing.  Returns the recipient sha256."""
    recipient = target.get("recipient")
    if not isinstance(recipient, dict) or not _sha(recipient.get("sha256")) or not _text(recipient.get("path")):
        raise NotReady("a target must name the recipient candidate {path, sha256} that would receive it")
    _file(repo, recipient, "target recipient")
    al = target.get("alignment")
    if not isinstance(al, dict) or not isinstance(al.get("fit_evidence"), dict):
        raise NotReady("target alignment must bind measured fit evidence (alignment.fit_evidence {path, sha256}); a label is not a fit")
    fit = _json(_file(repo, al["fit_evidence"], "target fit evidence"))
    if fit.get("schema") != TARGET_FIT_SCHEMA:
        raise NotReady("target fit evidence does not declare schema " + TARGET_FIT_SCHEMA)
    if fit.get("recipient_sha256") != recipient["sha256"]:
        raise NotReady("target fit evidence was measured on another recipient than the manifest names")
    if fit.get("target_sha256") != (target.get("rendered_subject") or {}).get("sha256"):
        raise NotReady("target fit evidence was measured for other target geometry")
    names = target.get("protected_interfaces")
    measured = fit.get("interfaces") if isinstance(fit.get("interfaces"), dict) else {}
    if not isinstance(names, list) or not names or not all(_text(n) for n in names):
        raise NotReady("target protected_interfaces must name each protected interface")
    for n in names:
        row = measured.get(n) if isinstance(measured.get(n), dict) else {}
        v = row.get("max_deviation_mm")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise NotReady("target fit evidence has no measured deviation for protected interface %s" % n)
    return recipient["sha256"]


def _target_recipient(repo, product, sha, scope, purpose):
    """the recipient candidate sha256 of the target whose review record is on file, or None when it cannot be read (never guessed)"""
    try:
        entry = _json(record_path(repo, product, sha, scope, purpose=purpose, subject_kind="target"))
        packet = _json(_file(repo, entry.get("packet"), "packet"))
        target = _json(_file(repo, packet.get("subject"), "target manifest"))
        recipient = target.get("recipient")
        return recipient["sha256"] if isinstance(recipient, dict) and _sha(recipient.get("sha256")) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def status(repo, product, sha, scope, *, purpose="appearance", subject_kind="candidate"):
    out = {"state": "INTERNAL_REVIEW_REQUIRED", "approval_request_allowed": False,
           "diagnostic_viewable": True, "owner": "Lead", "product": product, "scope": scope,
           "candidate_sha256": sha, "purpose": purpose, "subject_kind": subject_kind,
           "problems": [], "action": "Complete internal visual review; no approval request or rebuild is authorized."}
    try:
        index = record_path(repo, product, sha, scope, purpose=purpose, subject_kind=subject_kind)
        _known_rejections(repo, product, sha, scope)
        if not index.is_file():
            raise NotReady("no internal visual review is recorded for this exact subject, scope and purpose")
        entry = _json(index)
        if entry.get("schema") != "af-approval-readiness/1":
            raise NotReady("missing internal visual review record")
        packet_ref = entry.get("packet")
        packet = _json(_file(repo, packet_ref, "packet"))
        binding = {"product": product, "scope": scope, "purpose": purpose,
                   "subject_kind": subject_kind, "candidate_sha256": sha}
        _same(packet, binding, "packet")
        if packet.get("schema") != "af-approval-packet/1" or not _text(packet.get("author_id")) or not _text(packet.get("requirements")):
            raise NotReady("packet requires author and explicit visual requirements")
        subject_sha = _subject(repo, packet, sha)
        references = _list(packet, "references")
        for r in references:
            _file(repo, r, "design/source reference")
        capture_ref = packet.get("capture_run")
        capture = _json(_file(repo, capture_ref, "capture run"))
        _same(capture, binding, "capture run")
        if capture.get("schema") != "af-approval-capture/1" or not _text(capture.get("application")):
            raise NotReady("capture run needs application and identity")
        if capture.get("subject") != packet["subject"]:
            raise NotReady("capture run names another subject")
        dependencies = _list(capture, "dependencies")
        for r in dependencies:
            _file(repo, r, "capture dependency")
        if any(r not in dependencies for r in references):
            raise NotReady("capture omits a declared reference dependency")
        if purpose != "shape_target" and capture.get("treatment") != "textured":
            raise NotReady("appearance and motion require real material views")
        images = {}
        from PIL import Image, ImageStat
        seen_images = set()
        for row in _list(capture, "images"):
            view = row.get("view")
            if not _text(view) or view in images:
                raise NotReady("capture view names must be distinct")
            path = _file(repo, row.get("image"), "capture image")
            with Image.open(path) as image:
                if max(ImageStat.Stat(image.convert("RGB")).var) == 0:
                    raise NotReady("blank image cannot establish visual quality")
            if row["image"]["sha256"] in seen_images:
                raise NotReady("duplicate image cannot count as another view")
            seen_images.add(row["image"]["sha256"])
            images[view] = row["image"]
        if not set(VIEWS) <= images.keys():
            raise NotReady("front, side, back and interface detail views are required")
        _native_capture(repo, packet, capture, subject_sha)
        if purpose == "motion":
            from factory.avatar import region_mechanics
            mechanical = region_mechanics.product_status(repo, product, sha)
            if scope == "whole-avatar" and (mechanical.get("coverage_gap")
                    or mechanical.get("required_regions") is None
                    or not set(mechanical["required_regions"]) <= mechanical["regions"].keys()):
                raise NotReady("whole-avatar motion requires known and complete anatomy coverage")
            needed = mechanical["regions"] if scope == "whole-avatar" else {scope: mechanical["regions"].get(scope)}
            if not needed or any(not r or r.get("overall") != region_mechanics.VERIFIED for r in needed.values()):
                raise NotReady("motion requires current region mechanics evidence; static images and review labels are insufficient")
        # All extra views/poses in the packet must be reviewed too; selecting
        # only the easy frames is not a successful prescreen.
        seen_roles = set()
        seen_workers = set()
        for review_ref in _list(entry, "reviews"):
            doc = _json(_file(repo, review_ref, "visual inspection"))
            _same(doc, binding, "visual inspection")
            if doc.get("schema") != "af-inspection/1" or doc.get("packet") != packet_ref or doc.get("capture_run") != capture_ref:
                raise NotReady("inspection does not bind this packet and capture")
            worker = doc.get("worker") or {}
            role, wid = worker.get("kind"), worker.get("id")
            if role not in ("author", "independent") or not _text(wid) or wid in seen_workers or role in seen_roles:
                raise NotReady("distinct author and independent inspection identities are required")
            if (role == "author") != (wid == packet["author_id"]):
                raise NotReady("independent reviewer cannot be the author")
            seen_roles.add(role)
            seen_workers.add(wid)
            views = {}
            for row in _list(doc, "views"):
                name = row.get("view")
                if name in views or images.get(name) != row.get("image") or not _text(row.get("notes")):
                    raise NotReady("inspection needs exact images and substantive per-view notes")
                if row.get("verdict") != "CLEAN":
                    raise NotReady("REWORK: a view failed or is unverified")
                views[name] = row
            if views.keys() != images.keys():
                raise NotReady("inspection does not cover every capture view")
            checks = doc.get("checks") or {}
            for key in required_checks(purpose):
                check = checks.get(key) or {}
                if check.get("verdict") != "PASS":
                    raise NotReady("REWORK: %s is failed or unverified" % key)
                checked_views = _list(check, "views")
                if not _text(check.get("notes")) or any(v not in views for v in checked_views):
                    raise NotReady("each quality judgement must cite reviewed views and explain its finding")
        if seen_roles != {"author", "independent"}:
            raise NotReady("both author and independent visual review are required")
        out.update(state="READY_FOR_GARY", approval_request_allowed=True,
                   action="The scoped proposal may be presented; this is not approval, integration or runtime verification.",
                   packet=packet_ref, reviews=entry["reviews"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        reason = str(exc)
        out["problems"].append(reason)
        if reason.startswith("REWORK:"):
            out.update(state="REWORK_REQUIRED", action="Lead must address the scoped finding within existing authority; do not ask Gary to approve it.")
    _source_scan(repo, product, sha, scope, out, subject_kind)
    _form_checks(repo, product, sha, scope, out, purpose, subject_kind)
    if subject_kind == "target":
        _reference_package(repo, product, scope, out, _target_recipient(repo, product, sha, scope, purpose))
    _candidate_dependencies(repo, product, sha, scope, out, purpose, subject_kind)
    return out


DEPENDENCY_DECLARATION = "af-candidate-dependency-declaration/1"
_DEPENDENCY_ACTION = "Restore or rebind the candidate's dependencies, then repeat the captures and reviews against the exact candidate; no approval request is authorized."


def dependency_declaration_path(repo, product, sha):
    """where an avatar declares, for one exact saved file, that it has candidate-owned external dependencies (see `_candidate_dependencies`)"""
    if not isinstance(product, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", product) or not _sha(sha):
        raise NotReady("invalid avatar or subject identity")
    return Path(repo) / "avatar-projects" / product / "candidate-dependencies" / (sha + ".json")


def _saved_references(doc):
    """the external files a read-back record says the SAVED file reads: `images` rows as a path, [name, path, packed] (the read-back step's own form) or {path|filepath, packed}.
    Packed data lives inside the file and is not a reference.  A row that cannot be read is refused, never skipped."""
    rows = doc.get("images")
    if not isinstance(rows, list):
        raise NotReady("the read-back record lists no `images` read from the saved file")
    found = []
    for r in rows:
        if isinstance(r, str):
            found.append(r)
        elif isinstance(r, (list, tuple)) and len(r) >= 2 and isinstance(r[1], str):
            if not (len(r) > 2 and r[2] is True):
                found.append(r[1])
        elif isinstance(r, dict) and isinstance(r.get("path") or r.get("filepath"), str):
            if r.get("packed") is not True:
                found.append(r.get("path") or r.get("filepath"))
        else:
            raise NotReady("the read-back record has an image reference that cannot be read")
    return found


def _saved_file(repo, packet, sha, subject_kind):
    """(path, sha256) of the SAVED FILE this subject is, read from the review packet on file and checked against the requested identity, or (None, None).

    candidate, identity `file_sha256`     the packet's subject file, whose bytes hash to the requested sha256;
    candidate, `preserve_template_digest` the array package (.npz) the template receipt names for the requested digest;
    target                                the geometry file the target manifest renders (`rendered_subject`): the manifest itself is only a wrapper.
    A packet for another subject, kind or identity names nothing here."""
    if not isinstance(packet, dict) or packet.get("candidate_sha256") != sha or packet.get("subject_kind") != subject_kind:
        return None, None
    try:
        path = _file(repo, packet.get("subject"), "subject")
        scheme = packet.get("identity_kind", "file_sha256")
        if subject_kind == "target":
            if packet["subject"]["sha256"] != sha:
                return None, None
            rendered = _json(path).get("rendered_subject")
            return _file(repo, rendered, "target geometry"), rendered["sha256"]
        if scheme == "file_sha256":
            return (path, sha) if packet["subject"]["sha256"] == sha else (None, None)
        if scheme == "preserve_template_digest":
            from factory.preserve import template
            receipt = template.load_template_receipt(path, Path(repo))
            if receipt.candidate_sha256 != sha:
                return None, None
            package = (Path(repo) / receipt.document["package"]["path"]).with_suffix(".npz")
            return package.resolve(), hashlib.sha256(package.read_bytes()).hexdigest()
    except Exception:  # noqa: BLE001  -- a subject file that cannot be read is not established; the caller blocks on that
        return None, None
    return None, None


def _candidate_dependencies(repo, product, sha, scope, out, purpose, subject_kind):
    """Require and join the subject's dependency INVENTORY (factory.avatar.candidate_dependencies, schema af-candidate-dependencies/1) against the LIVE files, on every read.

    A saved candidate's appearance depends on the external files it reads (textures).  The file hash alone does not identify what a reviewer saw.

    WHO OWES AN INVENTORY (since 2026-11-18 this is decided by what the subject IS; nobody opts in or out by declaring or not declaring).
    The saved file is established from the review packet on file (`_saved_file`): a candidate's own subject file, whose bytes hash to the requested sha256; the array
    package of a template digest; for a target, the geometry file its manifest renders.  `candidate_dependencies.external_reference_capability` then reads that file:
      * YES      its name or its first bytes are a scene / model / engine format (.blend, .fbx, .glb, .gltf, .vrm, .obj, .dae, .usd*, Unity assets).  It can read external
                 files, so an inventory bound to its exact bytes and to a read-back of the saved file is REQUIRED.  No inventory = unknown = never READY_FOR_GARY.
      * NO       its name AND its first bytes are plain data (.npz, .npy, .png, .jpg).  It owes nothing and, when nothing is declared either, is read exactly as before
                 this check existed (no key is added, no state changes).
      * UNKNOWN  no readable packet names the saved file, or its type is neither of the above.  Unknown is never read as self-contained: the request is held and the
                 `candidate_dependencies` block says the inventory is unknown.  (A subject with no readable review packet is already held by the review read for that;
                 there the unknown inventory is reported in the block and is a top-level problem only when nothing else already holds the request.)
    Whatever the file type, a subject that DECLARES dependencies is checked too: the avatar's declaration for these exact bytes
    (`avatar-projects/<product>/candidate-dependencies/<sha256>.json`, af-candidate-dependency-declaration/1: `candidate_sha256`, `manifest` {path, sha256},
    `saved_file_references` {path, sha256}; for a target also under the sha256 of the geometry it renders), a `candidate_dependencies` block {manifest,
    saved_file_references} in the review packet, or a `candidate_binding` on the capture run or a review.  Those two records are also WHERE the inventory is found.

    WHAT THE INVENTORY MUST SHOW, live, or the subject is never READY_FOR_GARY:
      * the manifest is the bound file and describes the exact bytes of the saved file; that file and every dependency (owned and shared) still match (`verify`);
      * a bound READ-BACK of the saved file's references, read from these same bytes; every reference is bound in the manifest (no UNBOUND dependency) and every owned
        entry sits in its own version folder (no INCORRECTLY VERSIONED dependency);
      * the capture run and BOTH reviews carry a `candidate_binding` to this manifest's candidate sha256 and dependency digest.
    A SELF-CONTAINED candidate is shown the same way and no other: a manifest with zero dependencies bound to its bytes AND a bound read-back of those bytes listing
    zero external references (`candidate_dependencies.self_contained` is then true).  A label, an empty manifest with no read-back, or no declaration at all is not that.
    Evidence without the binding, bound to another candidate or digest, or made against files that no longer match, is INVALID: it is listed under
    `candidate_dependencies.invalid_evidence`, it is not counted (the status no longer returns `packet` / `reviews`), and the request stays with the Lead.
    Reads only; launches nothing; writes nothing.  It cannot tell whether a bound texture LOOKS right, or that the read-back record is a true account of the saved file
    (it is the save step's own record: `candidate_dependencies.write_inventory`); the first stays with the two visual reviews."""
    from factory.avatar import candidate_dependencies as CD

    def quiet(fn):
        try:
            return fn()
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    try:
        declaration = dependency_declaration_path(repo, product, sha)
    except NotReady:
        return                                                                   # an invalid identity is already reported by the review read
    problems, invalid, blocks, by = [], [], [], []
    unestablished = False
    report = {"applicable": CD.UNESTABLISHED, "file_type": None, "subject_file": None, "inventory": "UNKNOWN", "self_contained": False,
              "declared": False, "declared_by": by, "manifest": None, "problems": problems, "invalid_evidence": invalid}
    try:
        # the review evidence on file, read leniently: whatever cannot be read here was already reported (and not counted) by the review read above
        entry = quiet(lambda: _json(record_path(repo, product, sha, scope, purpose=purpose, subject_kind=subject_kind)))
        packet = quiet(lambda: _json(_file(repo, entry.get("packet"), "packet")))
        saved, saved_sha = _saved_file(repo, packet, sha, subject_kind)
        capability, file_type = CD.external_reference_capability(saved) if saved is not None else (CD.UNESTABLISHED, None)
        report.update(applicable=capability, file_type=file_type, subject_file=str(saved) if saved is not None else None)
        evidence = []
        if isinstance(packet, dict):
            cap = quiet(lambda: _json(_file(repo, packet.get("capture_run"), "capture run")))
            if cap is not None:
                evidence.append(("capture run", packet["capture_run"]["path"], cap))
        for ref in (entry.get("reviews") if isinstance(entry, dict) and isinstance(entry.get("reviews"), list) else []):
            doc = quiet(lambda: _json(_file(repo, ref, "visual inspection")))
            if doc is not None:
                evidence.append(("%s review" % ((doc.get("worker") or {}).get("kind") if isinstance(doc.get("worker"), dict) else "a"), ref["path"], doc))
        declarations = [(declaration, sha)]
        if saved_sha and saved_sha != sha and _sha(saved_sha):                    # a target: the saved file is the geometry the manifest renders
            declarations.append((dependency_declaration_path(repo, product, saved_sha), saved_sha))
        for path, bound in declarations:
            if not path.is_file():
                continue
            by.append("avatar declaration")
            try:
                d = _json(path)
                if d.get("schema") != DEPENDENCY_DECLARATION or d.get("candidate_sha256") != bound:
                    raise NotReady("it does not declare schema %s for these exact bytes" % DEPENDENCY_DECLARATION)
                blocks.append(d)
            except (OSError, ValueError) as exc:
                problems.append("the avatar's dependency declaration cannot be read (%s); it is not an absence" % exc)
        if isinstance(packet, dict) and "candidate_dependencies" in packet:
            by.append("review packet")
            if isinstance(packet["candidate_dependencies"], dict):
                blocks.append(packet["candidate_dependencies"])
            else:
                problems.append("the review packet's candidate_dependencies block cannot be read")
        if any("candidate_binding" in doc for _, _, doc in evidence):
            by.append("evidence binding")
        if not by and capability == CD.SELF_CONTAINED_FORMAT:
            return                                                               # plain data and nothing declared: read exactly as before
        report["declared"] = bool(by)
        out["candidate_dependencies"] = report
        manifests = [b["manifest"] for b in blocks if b.get("manifest") is not None]
        readbacks = [b["saved_file_references"] for b in blocks if b.get("saved_file_references") is not None]
        manifest = None
        if not manifests:
            report["inventory"] = "MISSING"
            if by:
                problems.append("the subject declares candidate-owned external dependencies but binds no dependency manifest (%s)" % CD.SCHEMA)
            elif capability == CD.CARRIES:
                problems.append("no dependency inventory is bound to this saved candidate: a %s file can read external files (textures), and nothing on file records which "
                                "files these exact bytes read.  A missing inventory is unknown, not self-contained; the save step writes it from a read-back of the saved "
                                "file (factory.avatar.candidate_dependencies.write_inventory)" % file_type)
            elif saved is None:
                report["inventory"] = "UNKNOWN"
                unestablished = True
                problems.append("the dependency inventory is unknown: no readable review packet establishes the saved file of this subject, so whether it reads external "
                                "files cannot be determined (unknown is not self-contained)")
            else:
                report["inventory"] = "UNKNOWN"
                problems.append("the dependency inventory is unknown: the type of the saved file %s (%s) is neither a known scene / model format nor verified plain data, "
                                "so whether it reads external files cannot be determined (unknown is not self-contained)" % (saved.name, file_type))
        elif any(m != manifests[0] for m in manifests) or any(r != readbacks[0] for r in readbacks):
            problems.append("the avatar declaration and the review packet name different dependency manifests or read-backs")
        else:
            report["manifest"] = manifests[0]
            try:
                manifest = _json(_file(repo, manifests[0], "candidate dependency manifest"))
            except NotReady as exc:
                problems.append(str(exc))
            except (OSError, ValueError, TypeError) as exc:                      # an inventory that cannot be read is unknown, never an absence
                problems.append("the dependency inventory cannot be read (manifest %s): %s" % (manifests[0].get("path") if isinstance(manifests[0], dict) else manifests[0], str(exc)[:200]))
        references = None
        if manifest is not None:
            identities = {sha}
            if subject_kind == "target":                                         # a target manifest is a wrapper: the saved file is the geometry it renders
                rendered = quiet(lambda: _json(_file(repo, packet.get("subject"), "target manifest"))["rendered_subject"]["sha256"])
                identities |= {rendered} if rendered else set()
            if capability == CD.CARRIES and saved_sha:
                identities = {saved_sha}                                         # the inventory is of the saved file's own bytes, nothing else
            if manifest.get("candidate_sha256") not in identities:
                problems.append("the dependency manifest describes another candidate file than the subject")
            verified = CD.verify(manifest)
            problems += verified
            if saved is None and not verified and manifest.get("candidate_sha256") == sha:
                # no packet names the saved file, but the bound inventory does and its bytes hash to the subject: report what the file is (information only)
                named = Path(str(manifest.get("candidate_file")))
                capability, file_type = CD.external_reference_capability(named)
                report.update(applicable=capability, file_type=file_type, subject_file=str(named))
            deps =[e for e in manifest.get("dependencies", []) if isinstance(e, dict)] if isinstance(manifest.get("dependencies"), list) else []
            report.update(version=manifest.get("version"), dependency_digest=manifest.get("dependency_digest"),
                          owned=sum(1 for e in deps if CD.kind_of(e) == CD.OWNED), shared=sum(1 for e in deps if CD.kind_of(e) == CD.SHARED))
            if not readbacks:
                problems.append("unbound dependency cannot be ruled out: no read-back of the saved file's references is bound (saved_file_references)")
                problems += CD.versioning_problems(manifest)
            else:
                try:
                    rb = _json(_file(repo, readbacks[0], "saved file read-back"))
                    if (rb.get("candidate_sha256") or rb.get("sha256")) != manifest.get("candidate_sha256"):
                        raise NotReady("saved file read-back: it was read from another candidate file")
                    references = _saved_references(rb)
                    problems += CD.reference_problems(references, manifest)
                except NotReady as exc:
                    problems.append(str(exc))
                except (OSError, ValueError, TypeError) as exc:
                    problems.append("the dependency inventory cannot be read (saved file read-back): %s" % str(exc)[:200])
            report["inventory"] = "INVALID" if problems else "VERIFIED"
            report["self_contained"] = not problems and not deps and references == []
        elif manifests:
            report["inventory"] = "INVALID"
        live = list(problems)                                                    # everything so far is about the candidate itself: it invalidates every piece of evidence
        for label, path, doc in evidence:
            own = CD.binding_problems(doc, manifest) if manifest is not None else []
            if own or live:
                invalid.append({"evidence": label, "path": path, "problems": own or ["made for a candidate whose dependencies do not hold now"]})
            problems += ["%s (%s): %s" % (label, path, p) for p in own]
    except Exception as exc:  # noqa: BLE001  -- dependency evidence that cannot be read is never an absence
        problems.append("candidate dependencies cannot be read: %s" % str(exc)[:200])
        report["inventory"] = "UNKNOWN"
        out.setdefault("candidate_dependencies", report)
    if problems:
        # A subject whose saved file no readable packet establishes is ALREADY held by the review read for exactly that (no record, or a record that cannot be read): the
        # unknown inventory is then reported in the `candidate_dependencies` block and not repeated as a second top-level reason.  Were nothing else holding it, it is one.
        if not (unestablished and out["problems"] and out["state"] != "READY_FOR_GARY" and len(problems) == 1):
            out["problems"] += ["candidate dependencies: " + p for p in problems]
        out["approval_request_allowed"] = False
        out.pop("packet", None)                                                  # evidence made for other bytes is not counted
        out.pop("reviews", None)
        if out["state"] == "READY_FOR_GARY":
            out.update(state="INTERNAL_REVIEW_REQUIRED", action=_DEPENDENCY_ACTION)


def _source_scan(repo, product, sha, scope, out, subject_kind="candidate"):
    """Join the scope's bound source part scan (factory.generation.part_scan.evaluate; candidates and targets alike).  A scan OF THIS SUBJECT that finds a defect Gary rejected
    sends it back to the Lead (REWORK_REQUIRED) whatever the reviews say: being faithful to the source clears nothing.  A stale scan, a part that is not identified, an unresolved
    finding, or a source that carries a rejected defect while this subject has no scan of its own showing it gone, keeps the subject in internal review with that reason.  A scope
    that owes no scan and has none is unchanged.  A scan the avatar OWES (declared region + bound generated source) that is missing or not current keeps the request with the Lead.
    For a candidate, a proportion check that stands FAILED in the scope's reference package is REWORK, and skin the answering scan could not see is held for better evidence."""
    try:
        from factory.generation import part_scan
        ev = part_scan.evaluate(repo, product, scope, sha, subject_kind)
    except Exception as exc:  # noqa: BLE001  -- evidence that cannot be read is never an absence
        ev = {"scanned": True, "problems": ["source scan of %s cannot be read: %s" % (scope, str(exc)[:200])], "rework": [], "rows": []}
    if not ev["scanned"] and not ev["problems"] and not ev["rework"]:
        return
    out["source_scan"] = ev
    if ev["rework"]:
        out["problems"] += ["REWORK: " + (r if r.startswith("proportion check") else "source scan: " + r) for r in ev["rework"]]
        out.update(state="REWORK_REQUIRED", approval_request_allowed=False, action="Lead must address the scoped finding within existing authority; do not ask Gary to approve it.")
    if ev["problems"]:
        out["problems"] += ev["problems"]
        out["approval_request_allowed"] = False
        if out["state"] == "READY_FOR_GARY":
            out.update(state="INTERNAL_REVIEW_REQUIRED", action="Complete internal visual review; no approval request or rebuild is authorized.")


def _form_checks(repo, product, sha, scope, out, purpose, subject_kind):
    """Join the form checks the scope OWES (factory.qa.region_form, contract region-form-checks.json: step 4 of the region authoring standard, fidelity vs authority).  The
    checks are recomputed from hash-bound measured data each time this is read, and count only when that data is established as measurements of the geometry shown (the
    subject's own bytes; a target's rendered geometry; or a registered extraction's queue receipt for this asset and body part).  A defect the software measures there is REWORK
    whatever the reviews say; an owed check with no evidence, changed inputs, an unmeasured result or data not tied to the geometry shown keeps the request with the Lead.
    Which parts owe what is derived from the avatar's own anatomy contract and surface declarations: a body part with no check for the purpose (coverage missing) and a scope
    nothing declares (coverage unknown) are held too; only a declared non-body item, or a purpose judged elsewhere, owes nothing.
    What the software measured is reported under `form_checks`, apart from what reviewers and rulings recorded (those are the other problems of this status)."""
    try:
        from factory.qa import region_form
        ev = region_form.evaluate(repo, product, sha, scope, purpose=purpose, subject_kind=subject_kind)
    except Exception as exc:  # noqa: BLE001  -- a check that cannot be read is never an absence
        ev = {"required": ["unknown"], "checks": [], "problems": ["form checks of %s cannot be read: %s" % (scope, str(exc)[:200])], "rework": []}
    if not ev["required"] and not ev["problems"] and not ev.get("note"):
        return
    out["form_checks"] = ev
    if ev["rework"]:
        out["problems"] += ["REWORK: " + r for r in ev["rework"]]
        out.update(state="REWORK_REQUIRED", approval_request_allowed=False, action="Lead must address the scoped finding within existing authority; do not ask Gary to approve it.")
    if ev["problems"]:
        out["problems"] += ev["problems"]
        out["approval_request_allowed"] = False
        if out["state"] == "READY_FOR_GARY":
            out.update(state="INTERNAL_REVIEW_REQUIRED", action="Complete internal visual review; no approval request or rebuild is authorized.")


def _reference_package(repo, product, scope, out, recipient=None):
    """A proposed TARGET is read against its scope's reference package (factory.avatar.reference_package.approval_block, contract stage `target_approval`).  The proposal stays
    with the Lead while the scope has NO package (there is no reference to review the target against), while the package or its rules cannot be read, and while any requirement of
    the stage is unmet: integrity problems, a stale bound file, an unqualified region type, unreadable rulings, a needed view without a usable reference, missing landmarks,
    dimensions, interfaces or proportion checks, missing rest-appearance evidence, or a FAIL / UNRESOLVED proportion check.  Candidates (subject_kind candidate) are not read here."""
    try:
        from factory.avatar import reference_package as RP
        out["reference_package"], why = RP.approval_block(repo, product, scope, candidate_sha256=recipient)
        out["recipient_sha256"] = recipient
        if recipient is None and index_exists(repo, product, out):
            why = why + ["reference package: the target names no readable recipient candidate, so the package cannot be joined to the bytes that would receive the target"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        out["reference_package"], why = None, ["reference package cannot be read: %s" % exc]
    if why:
        out["problems"] += why
        out["approval_request_allowed"] = False
        if out["state"] == "READY_FOR_GARY":
            out.update(state="INTERNAL_REVIEW_REQUIRED", action="Complete internal visual review; no approval request or rebuild is authorized.")


def index_exists(repo, product, out):
    """whether a review record exists for the subject `out` describes (a missing record is already reported; it is not also a recipient problem)"""
    try:
        return record_path(repo, product, out["candidate_sha256"], out["scope"], purpose=out["purpose"], subject_kind=out["subject_kind"]).is_file()
    except NotReady:
        return False


def require(repo, product, sha, scope, **kwargs):
    result = status(repo, product, sha, scope, **kwargs)
    if not result["approval_request_allowed"]:
        raise NotReady("internal visual review required: " + "; ".join(result["problems"]))
    return result
