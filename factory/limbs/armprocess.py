"""Candidate-bound arm authoring and visual review before humanoid delivery.

This checks evidence integrity and measured mechanical invariants. It neither
recognises anatomy from coordinates nor grants a human verdict or certificate.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from factory.limbs.arm_chain import flexion_hinge

HINGE_SCHEMA = "af-arm-hinge/1"
#: the closed vocabulary of identity relations a record may declare. Each names
#: how two identifiers relate; NONE of them is decided by comparing spellings.
IDENTITY_RELATIONS = frozenset({"test_lineage_of", "experiment_lineage_of", "lineage_of",
                                "alias_of", "anatomy_contract_of"})

DELIVERY_VERBS = frozenset({"assemble", "build", "test", "publish-preflight", "publish-upload"})
SIDES = ("Left", "Right")
_SHA = re.compile(r"[0-9a-f]{64}")


class ArmProcessError(ValueError):
    """The actual candidate lacks complete, current arm-process evidence."""


def _need(condition, message):
    if not condition:
        raise ArmProcessError("arm mechanics: " + message)


def _object(value, label):
    _need(isinstance(value, dict) and bool(value), f"{label} missing or malformed")
    return value


def _number(value, label):
    _need(isinstance(value, (int, float)) and not isinstance(value, bool)
          and math.isfinite(value), f"{label} must be finite")
    return value


def _vector(value, label):
    _need(isinstance(value, list) and len(value) == 3, f"{label} missing vector")
    return [_number(v, label) for v in value]


def _near(a, b, label):
    a, b = _vector(a, label), _vector(b, label)
    _need(math.dist(a, b) <= 1e-6, f"{label} disagrees with measured/authored target")


def _unit_vec(value, label):
    v = _vector(value, label)
    n = math.sqrt(sum(x * x for x in v))
    _need(n > 1e-9, f"{label} has no direction")
    return [x / n for x in v]


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _clean(report, label):
    _need(report.get("refusals") == [], f"{label} refusals missing or nonempty")


class _Reader:
    def __init__(self, root):
        self.root = Path(root)
        self.hashes = {}

    def path(self, value, label):
        _need(isinstance(value, str) and bool(value.strip()), f"{label} path missing")
        return (self.root / value).resolve()

    def sha(self, path):
        if path not in self.hashes:
            h = hashlib.sha256()
            try:
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(4 << 20), b""):
                        h.update(chunk)
            except OSError as exc:
                raise ArmProcessError(f"arm mechanics: cannot read {path}: {exc}") from exc
            self.hashes[path] = h.hexdigest()
        return self.hashes[path]

    def reference(self, value, label):
        value = _object(value, label)
        path = self.path(value.get("path", value.get("blend")), label)
        digest = value.get("sha256")
        _need(isinstance(digest, str) and _SHA.fullmatch(digest), f"{label} sha256 missing or invalid")
        _need(self.sha(path) == digest, f"{label} sha256 mismatch: {path}")
        return path, digest

    def document(self, value, label, schema=None):
        path, _ = self.reference(value, label)
        try:
            doc = _object(json.loads(path.read_text(encoding="utf-8")), label)
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ArmProcessError(f"arm mechanics: unreadable {label}: {exc}") from exc
        if schema:
            _need(doc.get("schema") == schema, f"{label} unsupported schema")
        return doc


def _authoring(reader, process, candidate_sha):
    doc = reader.document(process.get("authoring"), "authoring", "af-explicit-arm-chain/1")
    _clean(doc, "authoring")
    _need(reader.reference(doc.get("output"), "authoring output")[1] == candidate_sha,
          "authoring output is another candidate")
    source_sha = reader.reference(doc.get("source"), "authoring source")[1]
    targets = reader.document(doc.get("targets"), "targets", "af-explicit-arm-targets/1")
    measurements = reader.document(doc.get("measurements"), "measurements")
    _need(targets.get("source_sha256") == measurements.get("source_sha256") == source_sha,
          "targets/measurements are from another source candidate")
    _need(measurements.get("targets_sha256") == doc["targets"]["sha256"], "measurements target sha256 mismatch")
    for key in ("shoulder_method", "flexion_direction_method"):
        _need(isinstance(targets.get(key), str) and targets[key].strip(), f"targets {key} missing")
    for side in SIDES:
        actual = _object(doc.get("sides", {}).get(side), f"authoring {side}")
        target = _object(targets.get("sides", {}).get(side), f"targets {side}")
        measured = _object(measurements.get("sides", {}).get(side), f"measurements {side}")
        shoulder = _object(measured.get("shoulder"), f"{side} shoulder")
        forearm = _object(measured.get("bones", {}).get(side + "LowerArm"), f"{side} wrist measurement")
        _near(actual.get("shoulder_m"), shoulder.get("centre_world_m"), f"{side} shoulder")
        _near(actual.get("elbow_m"), target.get("elbow_world_m"), f"{side} elbow")
        _near(actual.get("wrist_m"), forearm.get("tail"), f"{side} wrist")
        direction = _vector(target.get("flexion_direction_world"), f"{side} anterior flexion direction")
        upper = [e - s for e, s in zip(actual["elbow_m"], actual["shoulder_m"])]
        _need(math.dist(actual["elbow_m"], actual["wrist_m"]) > 1e-8, f"{side} degenerate forearm")
        try:
            hinge = flexion_hinge(upper, direction).tolist()
        except ValueError as exc:
            raise ArmProcessError(f"arm mechanics: {side} hinge: {exc}") from exc
        _near(actual.get("hinge_world"), hinge, f"{side} signed hinge")
    meshes = _object(doc.get("meshes"), "neutral mesh preservation")
    for name, facts in meshes.items():
        facts = _object(facts, f"neutral {name}")
        delta = _number(facts.get("neutral_max_delta_m"), f"neutral {name} displacement")
        _need(facts.get("surface_data_unchanged") is True and 0 <= delta <= 1e-6,
              f"neutral {name} was not preserved")
    return doc, targets


# --------------------------------------------------------------------------
# hinge provenance: the AUTHORED hinge, its frame and its source, bound
# --------------------------------------------------------------------------

def _hinge(reader, process, authoring, targets, candidate_sha, checkpoint_sha):
    """Validate the record's `hinge` block against the authoring report it
    claims to come from. Returns the block's canonical sha256.

    The block restates, per side, the authored hinge, the upper-arm direction
    and the anterior direction it was built from, in a DECLARED frame, and
    binds them to the authoring report by path and full sha256 and to the
    candidate/checkpoint. Every restated number is recomputed from that report;
    nothing is taken on the block's word."""
    hinge = _object(process.get("hinge"), "hinge provenance")
    _need(hinge.get("schema") == HINGE_SCHEMA, "hinge provenance unsupported schema")
    frame = _object(hinge.get("frame"), "hinge frame")
    _need(isinstance(frame.get("id"), str) and frame["id"].strip(), "hinge frame id missing")
    left, fwd, up = (_unit_vec(frame.get(k), f"hinge frame {k}") for k in ("left_axis", "forward", "up"))
    for a, b, name in ((left, fwd, "left_axis/forward"), (left, up, "left_axis/up"), (fwd, up, "forward/up")):
        _need(abs(sum(x * y for x, y in zip(a, b))) < 1e-6, f"hinge frame {name} are not orthogonal")
    handed = frame.get("handedness")
    _need(handed in ("right", "left"), "hinge frame handedness must be 'right' or 'left'")
    cross_lf = [left[1] * fwd[2] - left[2] * fwd[1], left[2] * fwd[0] - left[0] * fwd[2],
                left[0] * fwd[1] - left[1] * fwd[0]]
    triple = sum(x * y for x, y in zip(cross_lf, up))
    _need(abs(triple - (-1.0 if handed == "right" else 1.0)) < 1e-6,
          "hinge frame axes are not the declared handedness")
    from factory.motion import achieved
    try:
        matrix = achieved.hinge_frame_matrix(hinge)
    except achieved.AchievedError as exc:
        raise ArmProcessError(f"arm mechanics: hinge {exc}") from exc
    det = achieved._det3(matrix)
    _need(abs(det - (-1.0 if handed == "right" else 1.0)) < 1e-6,
          "hinge frame authored_to_unity handedness disagrees with the declared frame")
    src_path, src_sha = reader.reference(hinge.get("source"), "hinge source")
    auth_path, auth_sha = reader.reference(process.get("authoring"), "authoring")
    _need(src_path == auth_path and src_sha == auth_sha,
          "hinge source is not the authoring report of this record")
    _need(hinge.get("candidate_sha256") == candidate_sha, "hinge names another candidate")
    _need(hinge.get("checkpoint_sha256") == checkpoint_sha, "hinge names another checkpoint")
    sides = _object(hinge.get("sides"), "hinge sides")
    shoulders = {}
    for side in SIDES:
        rec = _object(sides.get(side), f"hinge {side}")
        actual = authoring["sides"][side]
        upper = _unit_vec([e - s for e, s in zip(actual["elbow_m"], actual["shoulder_m"])], f"{side} upper direction")
        forward = _unit_vec(targets["sides"][side]["flexion_direction_world"], f"{side} anterior direction")
        for key, expected in (("hinge", _unit_vec(actual["hinge_world"], f"{side} hinge")),
                              ("upper_direction", upper), ("forward", forward)):
            _need(math.dist(_unit_vec(rec.get(key), f"hinge {side} {key}"), expected) <= 1e-6,
                  f"hinge {side} {key} disagrees with the authoring report")
        recomputed = _unit_vec([upper[1] * forward[2] - upper[2] * forward[1],
                                upper[2] * forward[0] - upper[0] * forward[2],
                                upper[0] * forward[1] - upper[1] * forward[0]], f"{side} recomputed hinge")
        _need(math.dist(recomputed, _unit_vec(rec["hinge"], "hinge")) <= 1e-6,
              f"hinge {side} is not cross(upper direction, anterior direction)")
        _need(sum(x * y for x, y in zip(forward, fwd)) >= math.cos(math.radians(5.0)),
              f"hinge {side} anterior direction is not the declared frame's forward")
        shoulders[side] = actual["shoulder_m"]
    lateral = [a - b for a, b in zip(shoulders["Left"], shoulders["Right"])]
    _need(sum(x * y for x, y in zip(lateral, left)) > 0,
          "hinge frame left_axis does not point from the Right shoulder to the Left")
    return _canonical_sha(hinge)


# --------------------------------------------------------------------------
# identity: declared relationships, never substrings
# --------------------------------------------------------------------------

_LINEAGE_RELATIONS = ("test_lineage_of", "experiment_lineage_of", "lineage_of")


class Identity:
    """The lineage/product/anatomy names a record answers to, from its DECLARED
    `identity` block. Acceptance is exact-string membership in sets built from
    declared relations -- a name that merely CONTAINS, or is contained in, a
    declared name is a different name."""

    def __init__(self, block):
        block = _object(block, "identity")
        for key in ("lineage", "product"):
            _need(isinstance(block.get(key), str) and block[key].strip() and block[key] == block[key].strip(),
                  f"identity {key} missing")
        contract = block.get("anatomy_contract")
        _need(contract is None or (isinstance(contract, str) and contract.strip()), "identity anatomy_contract malformed")
        relations = block.get("relations")
        _need(isinstance(relations, list), "identity relations must be a list")
        self.lineage, self.product, self.contract = block["lineage"], block["product"], contract
        edges = []
        for i, rel in enumerate(relations):
            rel = _object(rel, f"identity relation {i}")
            _need(rel.get("relation") in IDENTITY_RELATIONS, f"identity relation {i} kind is not one of "
                  + ", ".join(sorted(IDENTITY_RELATIONS)))
            for key in ("subject", "object"):
                _need(isinstance(rel.get(key), str) and rel[key].strip(), f"identity relation {i} {key} missing")
            _need(rel["subject"] != rel["object"], f"identity relation {i} relates a name to itself")
            edges.append((rel["subject"], rel["relation"], rel["object"]))
        lineages = {self.lineage}
        grew = True
        while grew:
            grew = False
            for s, r, o in edges:
                if r in _LINEAGE_RELATIONS and o in lineages and s not in lineages:
                    lineages.add(s)
                    grew = True
                if r == "alias_of" and ((o in lineages) != (s in lineages)):
                    lineages.update((s, o))
                    grew = True
        self.lineages = frozenset(lineages)
        self.relations = tuple(edges)
        for s, r, o in edges:   # a lineage edge must land on a declared lineage or on the product
            if r in _LINEAGE_RELATIONS:
                _need(o in self.lineages or o == self.product,
                      f"identity relation {s} {r} {o}: {o!r} is neither a declared lineage nor the product")
        self.contracts = frozenset([contract] if contract else [])

    def accepts(self, kind, value):
        pool = {"lineage": self.lineages, "product": frozenset([self.product]),
                "anatomy_contract": self.contracts}[kind]
        return isinstance(value, str) and value in pool

    def accepts_any(self, value):
        return any(self.accepts(k, value) for k in ("lineage", "product", "anatomy_contract"))


def _check_identity(process, manifest, approval):
    ident = Identity(process.get("identity"))
    avatar = (manifest.get("avatar") or {}).get("id")
    _need(ident.accepts("lineage", avatar), f"manifest lineage {avatar!r} is not declared by this record's identity "
          f"relations (declared: {sorted(ident.lineages)})")
    contract = (manifest.get("rig") or {}).get("anatomy_contract")
    if ident.contracts:
        _need(ident.accepts("anatomy_contract", contract),
              f"manifest anatomy contract {contract!r} is not the record's declared {sorted(ident.contracts)}")
    for key in ("avatar", "avatar_id", "lineage", "product"):
        if approval.get(key) is not None:
            _need(ident.accepts_any(approval[key]), f"visual approval {key} {approval[key]!r} is not a declared identity")
    return ident


def _checkpoint(reader, process, candidate_sha):
    doc = reader.document(process.get("checkpoint"), "checkpoint", "af-arm-chain-checkpoint/1")
    _clean(doc, "checkpoint")
    _need(reader.reference(doc.get("candidate"), "checkpoint candidate")[1] == candidate_sha,
          "checkpoint is from another candidate")
    checkpoint_sha = reader.reference(doc.get("output"), "checkpoint output")[1]
    _need(checkpoint_sha != candidate_sha, "review checkpoint cannot be the neutral export candidate")
    if "source_checkpoint" in doc:
        reader.reference(doc["source_checkpoint"], "source checkpoint")
    frames = doc.get("frames")
    _need(isinstance(frames, list), "elbow frames missing")
    for angle in (None, 30, 60, 90, 120):
        rows = [f for f in frames if isinstance(f, dict) and "target_deg" in f and f["target_deg"] == angle]
        _need(len(rows) == 1, f"elbow pose {angle} missing or duplicated")
        for side in SIDES:
            facts = _object(rows[0].get("sides", {}).get(side), f"elbow {angle} {side}")
            flexion = _number(facts.get("absolute_flexion_deg"), f"{side} absolute flexion")
            _need(0 <= flexion <= 180 and (angle is None or abs(flexion - angle) <= 0.01),
                  f"{side} flexion failed at {angle}")
            for key in ("elbow_drift_mm", "wrist_arc_residual_mm"):
                residual = _number(facts.get(key), f"{side} {key}")
                _need(0 <= residual <= 0.01, f"{side} {key} failed")
            if "cuff_rigid_residual_mm" in facts:
                residual = _number(facts[key := "cuff_rigid_residual_mm"], f"{side} {key}")
                _need(0 <= residual <= 0.01, f"{side} cuff rigid motion failed")
    frames = doc.get("shoulder_frames")
    _need(isinstance(frames, list), "combined shoulder checkpoint missing")
    for label in ("SHOULDER ABDUCT 45", "SHOULDER FORWARD 45 ELBOW 90"):
        rows = [f for f in frames if isinstance(f, dict) and f.get("label") == label]
        _need(len(rows) == 1, f"combined shoulder pose {label} missing or duplicated")
        for side in SIDES:
            facts = _object(rows[0].get("sides", {}).get(side), f"shoulder {label} {side}")
            for key in ("elbow_arc_residual_mm", "wrist_arc_residual_mm"):
                residual = _number(facts.get(key), f"{side} {key}")
                _need(0 <= residual <= 0.01, f"{side} shoulder {key} failed")
            _need(_number(facts.get("shoulder_region_edges_over_3x"), f"{side} shoulder stretch") == 0,
                  f"{side} shoulder stretch exceeds 3x")
    return checkpoint_sha


def require_arm_process(repo_root, manifest, *, verb, diagnostic_receipt=None):
    """Refuse delivery before side effects; leave diagnostic probes available.

    Two additions, both inert for every existing caller:
      * every DELIVERY verb first refuses a manifest that is a diagnostic-review
        artifact (`factory.limbs.armdiagnostic`), before any other check;
      * the `diagnostic-review` verb is the sanctioned viewer-only route: it
        verifies a diagnostic receipt and GRANTS NOTHING. It is not a delivery
        verb, so none of the checks below apply to it and none of its result is
        accepted by them."""
    if verb == "diagnostic-review":
        from factory.limbs import armdiagnostic
        return armdiagnostic.review_receipt(repo_root, manifest, receipt_path=diagnostic_receipt)
    if verb in DELIVERY_VERBS:
        from factory.limbs import armdiagnostic
        try:
            armdiagnostic.refuse_diagnostic(repo_root, manifest, verb=verb)
        except armdiagnostic.DiagnosticLeak as exc:
            raise ArmProcessError(f"arm mechanics: {exc}") from exc
    rig = manifest.get("rig") or {}
    humanoid = rig.get("animation_type") == "Humanoid" or (rig.get("human_bones") and rig.get("animation_type") != "Generic")
    if verb not in DELIVERY_VERBS or not humanoid:
        return None
    if verb == "test":   # the ONE candidate-bound diagnostic exception (factory.avatar.local_test_exception): Build & Test of an exact, hash-bound candidate; never an approval, never any other verb
        from factory.avatar import local_test_exception as _lte
        try:
            exception_receipt = _lte.check(repo_root, manifest, verb=verb)
        except _lte.ExceptionError as exc:
            raise ArmProcessError(f"arm mechanics: {exc}") from exc
        if exception_receipt is not None:
            return exception_receipt
    reader = _Reader(repo_root)
    process = reader.document(manifest.get("arm_mechanics"), "process evidence", "af-arm-mechanics-process/1")
    _, candidate_sha = reader.reference(process.get("candidate"), "neutral candidate")
    authoring, targets = _authoring(reader, process, candidate_sha)
    checkpoint_sha = _checkpoint(reader, process, candidate_sha)
    approval = reader.document(process.get("visual_approval"), "visual approval", "af-arm-visual-approval/1")
    declared = "hinge" in process or "identity" in process
    hinge_sha = None
    if declared:   # partial adoption is refused: the hinge and who it is for travel together
        _need("hinge" in process and "identity" in process, "hinge provenance and identity must be declared together")
        hinge_sha = _hinge(reader, process, authoring, targets, candidate_sha, checkpoint_sha)
        _check_identity(process, manifest, approval)
    _need(approval.get("verdict") == "APPROVED" and approval.get("scope") == "arm_mechanics",
          "explicit arm visual approval missing")
    _need(approval.get("candidate_sha256") == candidate_sha, "visual approval names another candidate")
    _need(approval.get("checkpoint_sha256") == checkpoint_sha, "visual approval names another checkpoint")
    for field in ("reviewer", "user_words", "recorded_at"):
        _need(isinstance(approval.get(field), str) and approval[field].strip(), f"approval {field} missing")
    reader.reference(approval.get("evidence"), "approval evidence")
    chain = process.get("prepared_exports", [])
    _need(isinstance(chain, list), "prepared_exports must be an ordered report list")
    current_sha = candidate_sha
    derivatives = []
    for link in chain:
        head = reader.document(link, "prepared export")
        if head.get("schema") == "af-face-finish-stage/1":
            # TYPED facial derivative: a fixed admissible difference with a mechanical proof (factory/limbs/facial_derivative.py). It never relaxes the
            # prune validator below and grants no facial approval.
            from factory.limbs import facial_derivative
            current_sha, record = facial_derivative.admit(reader, head, current_sha, link=link)
            derivatives.append(record)
            continue
        prepared = reader.document(link, "prepared export", "af-prune-material-slots/1")
        _clean(prepared, "prepared export")
        _need(reader.reference(prepared.get("subject"), "prepared subject")[1] == current_sha,
              "prepared export source chain names another candidate")
        preserved = _object(prepared.get("arm_mechanics_preservation"), "prepared arm mechanics preservation")
        before = preserved.get("before")
        _need(isinstance(before, str) and _SHA.fullmatch(before)
              and before == preserved.get("after") == preserved.get("reloaded"),
              "prepared export changed arm mechanics")
        unchanged = _object(prepared.get("unchanged"), "prepared unchanged measurements")
        _need(all(unchanged.get(k) is True for k in ("coordinates", "uv_layers", "weights", "face_material_names")),
              "prepared export did not preserve mesh data")
        current_sha = reader.reference(prepared.get("output"), "prepared output")[1]
    export_path = reader.path((manifest.get("avatar") or {}).get("blend_source"), "manifest blend_source")
    _need(reader.sha(export_path) == current_sha, "manifest blend_source is not the approved candidate or verified derivative")
    _need(current_sha != checkpoint_sha, "manifest blend_source exports the review checkpoint")
    provenance = ({"status": "BOUND", "hinge_sha256": hinge_sha} if declared else
                  {"status": "UNBOUND_LEGACY_RECORD",
                   "why": "no `hinge`/`identity` block: the authored hinge is not bound to this record, so "
                          "hinge_acceptance() cannot pass it"})
    return {"status": "ARM_PROCESS_VERIFIED", "candidate_sha256": candidate_sha,
            "hinge_provenance": provenance, "derivatives": derivatives,
            "checkpoint_sha256": checkpoint_sha, "export_source_sha256": current_sha,
            "process_sha256": manifest["arm_mechanics"]["sha256"],
            "scope": "Arm authoring and visual approval only; runtime motion and human-test gates still required."}


def hinge_acceptance(repo_root, manifest, pose_transforms, *, verb="assemble"):
    """Score Unity's measured elbow against the record's AUTHORED hinge.

    Runs the full arm-process gate first (so the hinge block is the one the
    authoring report and candidate bind), then `achieved.hinge_report` /
    `hinge_verdict` on a pose-transforms dump. A legacy record with no hinge
    block returns UNBOUND: nothing was authored-and-bound to score against, and
    Unity's own axis is never substituted for it."""
    receipt = require_arm_process(repo_root, manifest, verb=verb)
    if receipt is None:
        raise ArmProcessError("arm mechanics: not a humanoid manifest with an arm-mechanics record")
    if receipt["hinge_provenance"]["status"] != "BOUND":
        return {"status": "UNBOUND", "receipt": receipt, "why": receipt["hinge_provenance"]["why"]}
    from factory.motion import achieved
    process = _Reader(repo_root).document(manifest.get("arm_mechanics"), "process evidence",
                                          "af-arm-mechanics-process/1")
    report = achieved.hinge_report(pose_transforms, process["hinge"])
    _need(report.get("hinge_candidate_sha256") == receipt["candidate_sha256"], "hinge report names another candidate")
    verdict = achieved.hinge_verdict(report)
    return {"status": verdict["status"], "verdict": verdict, "report": report,
            "hinge_sha256": receipt["hinge_provenance"]["hinge_sha256"], "receipt": receipt,
            "scope": "Unity elbow bend plane and wrist path against the authored hinge only; not deformation, "
                     "collision, appearance or the motion certificate."}


# --------------------------------------------------------------------------
# migrating a record: `python -m factory.limbs.armprocess bind-hinge ...`
# --------------------------------------------------------------------------

#: the frame every current authoring adapter writes in (Blender world)
FRAME_PRESETS = {
    "blender-world-left+x-forward-y-up+z": {
        "id": "blender-world-left+x-forward-y-up+z", "handedness": "right",
        "left_axis": [1, 0, 0], "forward": [0, -1, 0], "up": [0, 0, 1],
        "authored_to_unity": [[-1, 0, 0], [0, 0, 1], [0, -1, 0]],
        "note": "Blender (x, y, z) -> Unity avatar-root (-x, z, -y): a reflection, RH -> LH; Unity axes: +Y up, +Z forward"}}


def bind_hinge(repo_root, process_path, out_path, *, lineage, product, anatomy_contract=None,
               relations=(), frame="blender-world-left+x-forward-y-up+z"):
    """Write a NEW process record = the given one + a `hinge` block recomputed
    from its own authoring report and an explicit `identity` block. The input is
    never modified. Returns the new record's path and sha256."""
    repo_root, process_path, out_path = Path(repo_root), Path(process_path), Path(out_path)
    _need(out_path.resolve() != process_path.resolve(), "bind-hinge never overwrites its input")
    _need(not out_path.exists(), f"{out_path} exists: records are immutable")
    reader = _Reader(repo_root)
    process = json.loads(process_path.read_text(encoding="utf-8"))
    _, candidate_sha = reader.reference(process.get("candidate"), "neutral candidate")
    authoring = reader.document(process.get("authoring"), "authoring", "af-explicit-arm-chain/1")
    targets = reader.document(authoring.get("targets"), "targets", "af-explicit-arm-targets/1")
    checkpoint = reader.document(process.get("checkpoint"), "checkpoint", "af-arm-chain-checkpoint/1")
    _, checkpoint_sha = reader.reference(checkpoint.get("output"), "checkpoint output")
    _need(frame in FRAME_PRESETS, f"unknown frame preset {frame!r}")
    hinge = {"schema": HINGE_SCHEMA,
             "frame": dict(FRAME_PRESETS[frame]),
             "definition": "hinge = unit(cross(unit(elbow - shoulder), anterior flexion direction)); rigid with the "
                           "UpperArm at the bind; anterior direction from the targets file",
             "source": dict(process["authoring"]),
             "candidate_sha256": candidate_sha, "checkpoint_sha256": checkpoint_sha, "sides": {}}
    for side in SIDES:
        actual = authoring["sides"][side]
        upper = _unit_vec([e - s for e, s in zip(actual["elbow_m"], actual["shoulder_m"])], "upper")
        hinge["sides"][side] = {"hinge": [float(x) for x in actual["hinge_world"]],
                                "upper_direction": upper,
                                "forward": _unit_vec(targets["sides"][side]["flexion_direction_world"], "forward")}
    record = dict(process)
    record["hinge"] = hinge
    record["identity"] = {"lineage": lineage, "product": product, "anatomy_contract": anatomy_contract,
                          "relations": [{"subject": s, "relation": r, "object": o} for s, r, o in relations]}
    Identity(record["identity"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, indent=1) + "\n")
    return {"path": str(out_path), "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()}


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="arm-mechanics record tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bind-hinge", help="write a NEW record with hinge provenance + identity")
    b.add_argument("process")
    b.add_argument("--out", required=True)
    b.add_argument("--lineage", required=True)
    b.add_argument("--product", required=True)
    b.add_argument("--anatomy-contract")
    b.add_argument("--relation", action="append", default=[], help="SUBJECT:RELATION:OBJECT (repeatable)")
    b.add_argument("--frame", default="blender-world-left+x-forward-y-up+z")
    c = sub.add_parser("score-hinge", help="score a Unity pose-transforms dump against the record's authored hinge")
    c.add_argument("manifest")
    c.add_argument("pose_transforms")
    c.add_argument("--out", help="write the full report here (new file, LF)")
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if a.cmd == "score-hinge":
        manifest = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
        dump = json.loads(Path(a.pose_transforms).read_text(encoding="utf-8"))
        result = hinge_acceptance(root, manifest, dump)
        if a.out:
            out = Path(a.out)
            _need(not out.exists(), f"{out} exists: reports are immutable")
            out.parent.mkdir(parents=True, exist_ok=True)
            with open(out, "w", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(result, indent=1) + "\n")
        v = result.get("verdict") or {}
        print(json.dumps({"status": result["status"], "class": v.get("class"), "ladder_axis_roll_to_hinge_deg": v.get("ladder_axis_roll_to_hinge_deg"),
                          "worst_wrist_mm": v.get("worst_wrist_mm"), "failures": len(v.get("failures", [])),
                          "unmeasured": v.get("unmeasured")}, indent=1))
        return 0 if result["status"] == "PASS" else 1
    rels = [tuple(r.split(":", 2)) for r in a.relation]
    print(json.dumps(bind_hinge(root, a.process, a.out, lineage=a.lineage, product=a.product,
                                anatomy_contract=a.anatomy_contract, relations=rels, frame=a.frame), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
