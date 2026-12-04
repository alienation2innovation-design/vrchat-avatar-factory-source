"""Typed FACIAL derivative admission for the arm-mechanics process chain (`prepared_exports`).

WHAT THIS IS. The arm gate (`armprocess.require_arm_process`) admits only `af-prune-material-slots/1` links, and its mechanics digest includes every face material name and every
shape-key coordinate, so a mouth-material or eyelid correction can never pass as pruning (and relabelling it as pruning would falsify the pruning invariant). This module adds ONE
explicit second link type, `af-face-finish-stage/1`, with a FIXED admissible difference and a mechanical proof:

  * oral material: exactly one new material appended after the existing slots and assigned only to the exact hash-bound `lb_interior` mouth-bag faces;
  * mode `full` additionally: shape keys EyeClosedLeft, EyeClosedRight, Blink and the recipe-exact composites (exp_sleepy, exp_stoned, exp_wink_left, exp_wink_right), changed ONLY on
    the lid-support rows, every other row of those keys bit-identical in all three states, support rows tied to the probe's eye spheres.

HOW IT PROVES IT. The report must reference a durable `freeze_evidence` (`blender_scripts/authoring/face_finish/evidence.py`): the digest snapshots taken before the edit, after the edit
and after SAVING AND REOPENING the file. This validator re-diffs those snapshots itself against an allow-list it computes from constants and the mode - the report supplies no
allow-prefix - and requires: every object other than the body identical; the body's vertices, edges, faces, loops, UVs, weights, every readable attribute (custom normals, sharp flags,
lb_interior ...), rig/modifier/constraint identity, existing material node graphs, images and shape keys identical except the allowed paths; no critical measurement UNMEASURED;
orphaned datablocks only if provably unreferenced.

WHAT IT DOES NOT DO. It does not approve the face, does not call a face runtime working, grants no headset readiness and mints no approval. It returns a derivative record whose scope says
so. The original arm candidate/authoring/checkpoint/visual approval/hinge of the process record are untouched and remain checked by the existing code.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

import numpy as np

SCHEMA = "af-face-finish-stage/1"
EVIDENCE_SCHEMA = "af-face-finish-freeze/1"
MODES = ("material_only", "full")
LID_KEYS = ("EyeClosedLeft", "EyeClosedRight", "Blink")
COMPOSITE_KEYS = ("exp_sleepy", "exp_stoned", "exp_wink_left", "exp_wink_right")
#: which lid solves a baked key depends on (Blink = Left + Right; each wink contains one eye's closure; sleepy/stoned contain both)
#: the recipe coefficients (lb_face.shapelib EYE_LOOK / EXPRESSIONS); the new composite must equal old + sum(coef * (new term - old term)) on the SAVED file, measured
COMPOSITE_COEFFS = {"Blink": {"EyeClosedLeft": 1.0, "EyeClosedRight": 1.0}, "exp_sleepy": {"EyeClosedLeft": 0.62, "EyeClosedRight": 0.62},
                    "exp_stoned": {"EyeClosedLeft": 0.46, "EyeClosedRight": 0.46}, "exp_wink_left": {"EyeClosedLeft": 1.0}, "exp_wink_right": {"EyeClosedRight": 1.0}}
#: Blender stores shape-key coordinates as float32. A composite is written as fl32(basis + new delta), so the SAVED relation new = old + sum(coef x (new term - old term)) holds only to the float32
#: round-trip of the coordinates the stage just wrote: |residual| <= (1 + sum|coef|) x 2^-24 x max|coordinate| (half an ulp per newly written coordinate; the basis and old arrays are exact
#: stored values and cancel). The producer measures max|coordinate|; it may not exceed MAX_COORDINATE_M. Anything below float32 resolution (about 0.1 micron here) cannot be told from rounding.
FLOAT32_HALF_ULP_UNIT = 2.0 ** -24
MAX_COORDINATE_M = 4.0
COMPOSITE_TERMS = {"Blink": ("EyeClosedLeft", "EyeClosedRight"), "exp_sleepy": ("EyeClosedLeft", "EyeClosedRight"), "exp_stoned": ("EyeClosedLeft", "EyeClosedRight"),
                   "exp_wink_left": ("EyeClosedLeft",), "exp_wink_right": ("EyeClosedRight",)}
EXPECTED_ORAL_FACES = 344
MAX_SUPPORT_ROWS = 400
MAX_FALLOFF_MM = 12.0                  # the authored geodesic falloff may not exceed this
SEED_TOL_M = 1e-5                      # float32 storage of rest coordinates vs the probe's JSON doubles
RECIPE_TOL_M = 1e-6
CRITICAL_ATTRS = ("custom_normal", "sharp_edge", "lb_interior", "UVMap")
SCOPE = ("Technical derivative continuity only: the arm process (approved arm candidate, authoring, checkpoint, visual approval, hinge) is unchanged and independently checked. "
         "This is NOT facial approval, NOT a working-speech/eyes claim and NOT headset readiness.")


def _err(message):
    from factory.limbs.armprocess import ArmProcessError
    return ArmProcessError("arm mechanics: facial derivative: " + message)


def _need(condition, message):
    if not condition:
        raise _err(message)


def allowed_prefixes(body: str, oral_name: str, regenerated) -> list[str]:
    """The ONLY paths a face-finish may change. Computed here from constants; never read from a report."""
    base = ["objects/%s/material_slots" % body, "objects/%s/mesh/material_index" % body, "materials/%s" % oral_name]
    # ONLY the coordinates of a regenerated key: its relative key, value, mute and every other metadata field must stay identical
    return base + ["objects/%s/mesh/shape_keys/%s/co" % (body, k) for k in sorted(regenerated)]


_HEX = re.compile(r"[0-9a-f]{64}")
MESH_FIELDS = ("vertices", "faces", "loops", "edges", "material_index", "corner_normals")
BONE_FIELDS = ("parent", "deform", "head", "tail", "matrix")
#: which probe eye each lid key belongs to; composites inherit the sides of their terms
SIDE_OF = {"EyeClosedLeft": ("Left",), "EyeClosedRight": ("Right",), "exp_wink_left": ("Left",), "exp_wink_right": ("Right",),
           "Blink": ("Left", "Right"), "exp_sleepy": ("Left", "Right"), "exp_stoned": ("Left", "Right")}


def _hex(value):
    return isinstance(value, str) and bool(_HEX.fullmatch(value))


def _census(snap, label):
    """The measurement INVENTORY must be complete: every mesh object carries measured vertices/faces/loops/edges/UV/material-index/normal digests and every armature its bone rows.
    A field that is missing (or not a real digest) in a state cannot be 'unchanged' just because it is missing identically in all three."""
    for name, entry in (snap.get("objects") or {}).items():
        _need(isinstance(entry, dict) and entry.get("type") in ("MESH", "ARMATURE", "EMPTY", "CURVE", "LIGHT", "CAMERA", "OTHER") or entry.get("type"), "%s object %s has no type" % (label, name))
        if entry.get("type") == "MESH":
            mesh = entry.get("mesh")
            _need(isinstance(mesh, dict), "%s state: mesh object %s has no mesh measurement" % (label, name))
            for field in MESH_FIELDS:
                _need(_hex(mesh.get(field)), "%s state: mesh %s lacks a measured %s digest" % (label, name, field))
            uv = mesh.get("uv")
            _need(isinstance(uv, dict) and all(_hex(v) for v in uv.values()), "%s state: mesh %s UV layers are unmeasured" % (label, name))
            attrs = mesh.get("attributes")
            _need(isinstance(attrs, dict) and attrs, "%s state: mesh %s has no attribute inventory" % (label, name))
            groups = mesh.get("vertex_groups")
            _need(isinstance(groups, dict) and isinstance(groups.get("names"), list) and (_hex(groups.get("weights")) or (groups.get("weights") == "empty" and not groups["names"])),
                  "%s state: mesh %s vertex-group weights are unmeasured" % (label, name))
            keys = mesh.get("shape_keys")
            if keys:
                _need(all(isinstance(k, dict) and _hex(k.get("co")) and "relative" in k and "value" in k and "mute" in k for k in keys.values()), "%s state: shape-key inventory incomplete on %s" % (label, name))
            _need(isinstance(entry.get("rig"), dict), "%s state: object %s has no modifier/constraint inventory" % (label, name))
        if entry.get("type") == "ARMATURE":
            bones = (entry.get("rig") or {}).get("bones")
            _need(isinstance(bones, dict) and bones and all(isinstance(b, dict) and all(f in b for f in BONE_FIELDS) for b in bones.values()), "%s state: armature %s bone rows incomplete" % (label, name))


def _rows_sha(rows):
    return hashlib.sha256(np.asarray(sorted(int(r) for r in rows), dtype="<i8").tobytes()).hexdigest()


def _freeze():
    from blender_scripts.authoring.face_finish import freeze
    return freeze


def _finite(x):
    """A real finite number (never a bool, a string, NaN or an infinity)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _nonneg(x):
    return _finite(x) and x >= 0


def _is_id(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def _vec3(p):
    return isinstance(p, (list, tuple)) and len(p) == 3 and all(_finite(c) for c in p)


def _check_frame(probe):
    """The producer assumes object-local == world and 1 Blender unit == 1 m (probe ids/positions are used as local rest coordinates). Verify it from the measured frame; do not assume it."""
    frame = probe.get("frame")
    _need(isinstance(frame, dict), "the probe records no coordinate frame")
    m = frame.get("matrix_world")
    ident = isinstance(m, list) and len(m) == 4 and all(isinstance(r, list) and len(r) == 4 and all(_finite(v) for v in r) for r in m) \
        and all(abs(m[i][j] - (1.0 if i == j else 0.0)) <= 1e-9 for i in range(4) for j in range(4))
    _need(ident, "the probe's body matrix_world is not the identity: local != world, rest positions would be misread")
    _need(_finite(frame.get("scale_length")) and abs(frame["scale_length"] - 1.0) <= 1e-12, "the probe's scene scale_length is not 1.0 (1 BU != 1 m)")


def _seeds(probe, side):
    """Rest positions of the UPPER-ARC margin vertices of one eye: the sources of the authored geodesic falloff (probe rim_world, aligned with rim_loop_vertex_ids)."""
    eye = probe["eyes"][side]
    ids, pos = eye.get("rim_loop_vertex_ids"), eye.get("rim_world")
    _need(isinstance(ids, list) and isinstance(pos, list) and len(ids) == len(pos) and ids, "the probe has no measured rim positions for the %s eye" % side)
    _need(all(_is_id(i) for i in ids), "the probe's %s rim vertex ids must be exact non-negative integers" % side)
    _need(all(_vec3(p) for p in pos), "the probe's %s rim positions must each be a finite 3-vector" % side)
    where = dict(zip(ids, pos))
    up = eye.get("upper_arc_vertex_ids")
    _need(isinstance(up, list) and up and all(_is_id(i) for i in up), "the probe's %s upper-arc vertex ids must be exact non-negative integers" % side)
    _need(all(i in where for i in up), "the probe's %s upper arc is not among its measured rim vertices" % side)
    return np.array([where[i] for i in up], dtype=np.float64)


def admit(reader, report, current_sha, *, link=None):
    """Validate one `af-face-finish-stage/1` link. Returns (output_sha256, derivative_record). Raises ArmProcessError on any defect.

    `link` is the process record's own entry for this report; it may carry a `spec` reference ({path, sha256}) - the stage spec the run was launched with - which is how a report
    produced before that field existed can still be admitted without editing it. The authored falloff is read from that hash-bound spec, never from the evidence."""
    freeze = _freeze()
    _need(report.get("schema") == SCHEMA and report.get("stage") == "face_finish" and report.get("status") == "STAGE_OK", "report is not a face_finish STAGE_OK report")
    _need(report.get("refusals") == [], "report refusals missing or nonempty")
    mode = report.get("mode")
    _need(mode in MODES, "unknown mode %r" % (mode,))
    _need(str(report.get("approval", "")).startswith("NOT_APPROVED"), "report must carry its NOT_APPROVED status")
    src = report.get("source")
    _need(isinstance(src, dict) and src.get("sha256") == current_sha, "report source is not the immediately previous output of the chain")
    out_path, out_sha = reader.reference(report.get("output"), "face-finish output")
    _need(out_sha != current_sha, "face-finish output equals its source: nothing was produced")

    ev_path, ev_sha = reader.reference(report.get("freeze_evidence"), "freeze evidence")
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    _need(ev.get("schema") == EVIDENCE_SCHEMA, "freeze evidence unsupported schema")
    _need(ev.get("mode") == mode, "evidence mode differs from the report's")
    _need(ev.get("source_sha256") == current_sha and ev.get("output_sha256") == out_sha, "evidence is bound to another source/output")
    _need(ev.get("spec_sha256") == report.get("spec_sha256") and ev.get("probe_sha256") == report.get("probe_sha256"), "evidence is bound to another spec/probe")

    probe_path, probe_sha = reader.reference(report.get("probe"), "probe report")
    _need(probe_sha == report.get("probe_sha256"), "probe reference is not the report's probe hash")
    probe = json.loads(probe_path.read_text(encoding="utf-8"))
    _check_frame(probe)
    _need(probe.get("status") == "PROBE_OK" and (probe.get("source") or {}).get("sha256") == current_sha, "probe is not a PROBE_OK of this source")
    mouth = [c for c in probe.get("components", []) if c.get("role") == "mouth"]
    _need(len(mouth) == 1 and mouth[0].get("faces") == EXPECTED_ORAL_FACES and mouth[0].get("face_indices_sha256") == ev.get("mouth_face_indices_sha256"),
          "the oral faces are not the exact 344 mouth-bag faces the probe measured")

    body = ev.get("body_object")
    oral = ev.get("oral_material") or {}
    oral_name = oral.get("name")
    states = ev.get("states") or {}
    _need(all(isinstance(states.get(k), dict) and states[k] for k in ("before", "after", "reloaded")), "before/after/reloaded snapshots are all required")
    before, after, reloaded = states["before"], states["after"], states["reloaded"]
    _need(isinstance(body, str) and body in (before.get("objects") or {}) and ((before["objects"][body]).get("mesh") is not None), "body object is not a mesh in the before snapshot")
    _need(isinstance(oral_name, str) and oral_name, "oral material name missing")

    _need(isinstance(probe.get("frame"), dict) and body in str(probe["frame"].get("local", "")), "the probe was not measured on this body object")
    _need(set(before["objects"]) == set(after["objects"]) == set(reloaded["objects"]), "the object inventory differs between the measured states")
    for label, snap in (("before", before), ("after", after), ("reloaded", reloaded)):
        _census(snap, label)
        _need(snap["objects"][body]["mesh"]["uv"], "%s state: the body has no measured UV layer" % label)
        unmeasured = freeze.critical_unmeasured(snap)
        _need(not unmeasured, "critical measurements are UNMEASURED in the %s state: %s" % (label, unmeasured[:4]))
        mesh = snap["objects"][body]["mesh"]
        for attr in CRITICAL_ATTRS:
            _need(attr in mesh["attributes"] and not str(mesh["attributes"][attr]).startswith("UNMEASURED"), "%s state lacks a measured %s attribute" % (label, attr))
        _need(str(mesh.get("corner_normals", "")).startswith("UNMEASURED") is False and mesh.get("corner_normals"), "%s state lacks measured corner normals" % label)
        _need(mesh["vertex_groups"]["weights"] not in ("empty", None), "%s state has no measured vertex-group weights" % label)
        arms = [n for n, e in snap["objects"].items() if e.get("type") == "ARMATURE" and (e.get("rig") or {}).get("bones")]
        _need(arms, "%s state has no measured armature bones" % label)
        _need(mesh.get("shape_keys"), "%s state has no shape keys" % label)

    orphans = ev.get("orphans_dropped_by_save") or {}
    observed = ev.get("orphan_users") or {}
    for coll, names in orphans.items():
        for n in names:
            obs = (observed.get(coll) or {}).get(n)
            _need(isinstance(obs, list) and len(obs) == 2 and obs[0] == 0 and obs[1] is False, "orphan %s/%s was not observed with zero users and no fake user" % (coll, n))
    _need(not orphans.get("objects"), "an object would have been dropped on save")
    in_use_materials = {m for e in before["objects"].values() for m in (e.get("material_slots") or []) if m}
    _need(not (set(orphans.get("materials", [])) & in_use_materials), "a material in use would have been dropped on save")
    used_images = {n.get("image") for m in before["materials"].values() for n in (m.get("nodes") or {}).values() if n.get("image")}
    _need(not (set(orphans.get("images", [])) & used_images), "an image used by a material would have been dropped on save")

    _need(not freeze.diff(freeze.drop(after, orphans), reloaded), "the reopened saved file differs from the checked state: saved != checked")
    regenerated = ev.get("regenerated_keys")
    _need(isinstance(regenerated, list) and regenerated == sorted(set(regenerated)), "regenerated key list malformed")
    allowed = allowed_prefixes(body, oral_name, regenerated)
    changed = freeze.diff(freeze.drop(before, orphans), reloaded)
    stray = freeze.uncovered(changed, allowed)
    _need(not stray, "paths changed that a face-finish may not change: %s" % stray[:8])
    for name, entry in before["objects"].items():
        if name != body:
            _need(reloaded["objects"].get(name) == entry, "object %s (not the body) changed" % name)
    sk_changed = sorted({p.split("/shape_keys/")[1].split("/")[0] for p in changed if "/shape_keys/" in p})
    for p in changed:
        if "/shape_keys/" in p:
            _need(p.endswith("/co"), "shape-key metadata changed (%s): only coordinates may be regenerated" % p)
    _need(sk_changed == sorted(regenerated), "shape keys that changed %s are not exactly the regenerated keys %s" % (sk_changed, sorted(regenerated)))

    slots_before = before["objects"][body]["material_slots"]
    slots_after = reloaded["objects"][body]["material_slots"]
    _need(slots_after == slots_before + [oral_name] and oral.get("slot_index") == len(slots_before), "the oral material must be exactly one new slot appended after the existing ones")
    _need(oral_name not in before["materials"] and oral_name in reloaded["materials"], "the oral material must be new in the file")
    oral_nodes = (reloaded["materials"][oral_name].get("nodes") or {}).values()
    _need(not any(n.get("type") == "TEX_IMAGE" or n.get("image") for n in oral_nodes), "the oral material must be texture-free (no image node)")
    for name, fingerprint in before["materials"].items():
        if name not in (orphans.get("materials") or []):
            _need(reloaded["materials"].get(name) == fingerprint, "existing material %s changed" % name)
    mi = ev.get("material_index") or {}
    _need(mi.get("oral_face_count") == EXPECTED_ORAL_FACES == oral.get("faces_assigned") and mi.get("oral_faces_after_in_slot") == EXPECTED_ORAL_FACES
          and mi.get("oral_faces_reloaded_in_slot") == EXPECTED_ORAL_FACES, "the 344 oral faces are not all assigned to the new slot")
    outside = [mi.get("outside_oral_%s_sha256" % s) for s in ("before", "after", "reloaded")]
    _need(all(isinstance(x, str) and len(x) == 64 for x in outside) and len(set(outside)) == 1, "material assignments outside the oral faces changed")

    census = ev.get("composite_census") or {}
    if mode == "material_only":
        _need(regenerated == [] and not ev.get("keys"), "material_only must not regenerate any shape key")
    else:
        _need(set(LID_KEYS) <= set(regenerated) and set(regenerated) <= set(LID_KEYS) | set(COMPOSITE_KEYS), "full mode must regenerate the lid keys and only recipe-known keys")
        _need(set(COMPOSITE_KEYS) | {"Blink"} <= set(census), "the composite census must account for Blink and every recipe composite")
        _need((census.get("Blink") or {}).get("regenerated") is True and _nonneg((census["Blink"]).get("recipe_residual_m"))
              and census["Blink"]["recipe_residual_m"] <= RECIPE_TOL_M, "Blink was not regenerated from an exact recipe (census)")
        relations = ev.get("composite_relations") or {}
        for key in set(regenerated) & set(COMPOSITE_COEFFS):
            r = relations.get(key)
            _need(isinstance(r, dict) and r.get("coefficients") == COMPOSITE_COEFFS[key], "%s: the measured new-composite relation uses other coefficients than the recipe" % key)
            m = r.get("max_abs_coordinate_m")
            _need(_finite(m) and 0 < m <= MAX_COORDINATE_M, "%s: the measured coordinate magnitude is missing or implausible" % key)
            bound = (1.0 + sum(abs(c) for c in COMPOSITE_COEFFS[key].values())) * FLOAT32_HALF_ULP_UNIT * m * (1.0 + 1e-6)
            _need(_nonneg(r.get("max_residual_m")) and r["max_residual_m"] <= bound,
                  "%s: the saved composite is not old + recipe x (new term - old term) beyond the float32 round-trip bound (%.3g m)" % (key, bound))
        _need("Blink" in regenerated, "full mode must regenerate Blink")
        spec_ref = (link or {}).get("spec") or report.get("spec")
        spec_path, spec_sha = reader.reference(spec_ref, "stage spec")
        _need(spec_sha == report.get("spec_sha256"), "the referenced stage spec is not the one the stage ran with")
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        _need(spec.get("mode") == "full" and spec.get("source_sha256") == current_sha and spec.get("probe_sha256") == probe_sha, "the stage spec is not this full-mode run's (mode/source/probe)")
        falloff_mm = (spec.get("params") or {}).get("falloff_mm")
        _need(isinstance(falloff_mm, (int, float)) and 0 < falloff_mm <= MAX_FALLOFF_MM, "the authored falloff is missing or exceeds %.0f mm" % MAX_FALLOFF_MM)
        reach = falloff_mm / 1000.0 + SEED_TOL_M
        seeds = {side: _seeds(probe, side) for side in ("Left", "Right")}
        supports = {}
        for key in regenerated:
            k = (ev.get("keys") or {}).get(key)
            _need(isinstance(k, dict), "no support evidence for %s" % key)
            rows = k.get("support_rows")
            _need(isinstance(rows, list) and 0 < len(rows) <= MAX_SUPPORT_ROWS and all(_is_id(r) for r in rows) and rows == sorted(set(rows)), "%s support rows malformed or too wide" % key)
            _need(k.get("support_rows_sha256") == _rows_sha(rows), "%s support rows hash mismatch" % key)
            pos = k.get("support_rest_positions")
            _need(isinstance(pos, list) and len(pos) == len(rows), "%s support rest positions missing" % key)
            _need(all(_vec3(p) for p in pos), "%s support rest positions must each be an exact finite 3-vector" % key)
            sides = SIDE_OF[key]

            def reach_of(p, side):
                return float(np.linalg.norm(seeds[side] - np.array(p), axis=1).min())
            for p in pos:
                # a changed row must lie within the authored falloff (Euclid <= geodesic) of the UPPER MARGIN of ITS own eye: locality derived from the measured rim, not a proxy radius
                _need(any(reach_of(p, side) <= reach for side in sides), "%s has a changed row outside the authored %.1f mm falloff of its eye's upper margin (%s)" % (key, falloff_mm, "/".join(sides)))
            if len(sides) == 2:           # a two-eye key must have rows near BOTH eyes
                for side in sides:
                    _need(any(reach_of(p, side) <= reach for p in pos), "%s changed no row near the %s eye" % (key, side))
            digests = k.get("rows_outside_support_sha256") or {}
            vals = [digests.get(s) for s in ("before", "after", "reloaded")]
            _need(all(isinstance(v, str) and len(v) == 64 for v in vals) and len(set(vals)) == 1, "%s rows outside its support changed" % key)
            _need(k.get("support_rows_changed") and all(k["support_rows_changed"]), "%s support rows did not all change" % key)
            supports[key] = set(rows)
        for key in set(regenerated) & set(COMPOSITE_KEYS):
            c = census.get(key) or {}
            _need(c.get("regenerated") is True and _nonneg(c.get("recipe_residual_m")) and c["recipe_residual_m"] <= RECIPE_TOL_M,
                  "composite %s was regenerated without a recipe-exact census entry" % key)
        for key in set(COMPOSITE_KEYS) - set(regenerated):
            _need((census.get(key) or {}).get("regenerated") is False, "composite %s is neither regenerated nor recorded as left" % key)
        for key, terms in COMPOSITE_TERMS.items():
            if key in supports:
                union = set().union(*(supports[t] for t in terms))
                _need(supports[key] <= union, "%s support exceeds the union of its lid terms' supports" % key)
    record = {"kind": "face_finish_derivative", "mode": mode, "source_sha256": current_sha, "output_sha256": out_sha, "freeze_evidence_sha256": ev_sha, "probe_sha256": probe_sha,
              "spec_sha256": report.get("spec_sha256"), "regenerated_keys": regenerated, "oral_material": oral_name, "changed_path_count": len(changed), "scope": SCOPE}
    return out_sha, record


# --------------------------------------------------------------------------
# writing the successor's process record: `python -m factory.limbs.facial_derivative append ...`
# --------------------------------------------------------------------------

def append_link(process_path, report_path, out_path, *, successor_id, relation_object, spec_path=None):
    """Write a NEW process record = the given one + one `af-face-finish-stage/1` link appended to prepared_exports and one identity relation for the successor manifest id.

    The input record is never modified or overwritten (records are immutable), the arm candidate/authoring/checkpoint/visual_approval/hinge blocks are copied byte-for-byte in meaning, and
    NOTHING is validated here beyond shape: `require_arm_process` re-verifies the whole chain, including this link, when the successor is assembled.
    Returns {"path", "sha256"} of the new record.
    """
    from pathlib import Path
    process_path, report_path, out_path = Path(process_path), Path(report_path), Path(out_path)
    _need(out_path.resolve() != process_path.resolve() and not out_path.exists(), "the successor process record must be a fresh file")
    record = json.loads(process_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    _need(report.get("schema") == SCHEMA, "the report is not an %s report" % SCHEMA)
    link = {"path": str(report_path), "sha256": hashlib.sha256(report_path.read_bytes()).hexdigest()}
    if spec_path is not None:                                                  # the stage spec the run used (hash must equal the report's spec_sha256; checked at admission)
        spec_path = Path(spec_path)
        link["spec"] = {"path": str(spec_path), "sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest()}
    new = dict(record)
    new["prepared_exports"] = list(record.get("prepared_exports") or []) + [link]
    identity = json.loads(json.dumps(record.get("identity") or {}))
    _need(identity.get("lineage") and identity.get("product"), "the source record carries no identity block to extend")
    rel = {"subject": successor_id, "relation": "experiment_lineage_of", "object": relation_object}
    _need(rel["subject"] != rel["object"], "a lineage cannot relate to itself")
    if rel not in identity.setdefault("relations", []):
        identity["relations"].append(rel)
    new["identity"] = identity
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(new, indent=1) + chr(10), encoding="utf-8", newline="\n")
    return {"path": str(out_path), "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest()}


def _main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="face-finish derivative tools")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("append", help="write a NEW process record with the face_finish link appended")
    a.add_argument("process")
    a.add_argument("--report", required=True, help="candidate.json of the face_finish run")
    a.add_argument("--out", required=True)
    a.add_argument("--successor-id", required=True)
    a.add_argument("--relation-object", default="lord-z-arm-v4")
    a.add_argument("--spec", default=None, help="the stage spec json the face_finish run used (needed for full mode)")
    ns = ap.parse_args(argv)
    print(json.dumps(append_link(ns.process, ns.report, ns.out, successor_id=ns.successor_id, relation_object=ns.relation_object, spec_path=ns.spec), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
