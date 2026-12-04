"""Durable measured preservation evidence for a face-finish derivative (pure; host-testable; no bpy).

`build(...)` assembles `freeze_evidence.json` (schema af-face-finish-freeze/1) from the digest snapshots the stage ALREADY takes (`freeze.snapshot`: before the edit, after the edit
and after saving and REOPENING the file) plus the few arrays the admission check needs (material-index digests outside the oral faces, the exact lid support rows with their rest
positions, and per-key digests of every row OUTSIDE that support in all three states). The admission check (`factory/limbs/facial_derivative.py`) recomputes every comparison from
this evidence; nothing in it is a claim the validator takes on the producer's word.

It deliberately stores NO allow-list: what may differ is decided by the validator from (mode, body object, oral material name, regenerated key set) and fixed constants.
"""
from __future__ import annotations

import numpy as np

from blender_scripts.authoring.face_finish import freeze

EVIDENCE_SCHEMA = "af-face-finish-freeze/1"


def rows_sha256(rows) -> str:
    import hashlib
    return hashlib.sha256(np.asarray(sorted(int(r) for r in rows), dtype="<i8").tobytes()).hexdigest()


def outside_digest(array, support) -> str:
    """Digest of every row of an (N,k) array EXCEPT the support rows."""
    a = np.asarray(array)
    mask = np.ones(len(a), dtype=bool)
    mask[np.asarray(sorted(support), dtype=np.int64)] = False
    return freeze.digest(a[mask])


#: recipe coefficients for the regenerated composites (the validator holds the same constants and refuses any other)
COEFFS = {"Blink": {"EyeClosedLeft": 1.0, "EyeClosedRight": 1.0}, "exp_sleepy": {"EyeClosedLeft": 0.62, "EyeClosedRight": 0.62},
          "exp_stoned": {"EyeClosedLeft": 0.46, "EyeClosedRight": 0.46}, "exp_wink_left": {"EyeClosedLeft": 1.0}, "exp_wink_right": {"EyeClosedRight": 1.0}}


def composite_relations(regenerated, key_rows, rest=None):
    """Measured on the SAVED (reloaded) arrays: new composite == old composite + sum(coef * (new term - old term)), for every regenerated composite."""
    out = {}
    for key in regenerated:
        if key not in COEFFS:
            continue
        before, after = np.asarray(key_rows[key]["before"], dtype=np.float64), np.asarray(key_rows[key]["reloaded"], dtype=np.float64)
        expect = before.copy()
        for term, coef in COEFFS[key].items():
            expect = expect + coef * (np.asarray(key_rows[term]["reloaded"], dtype=np.float64) - np.asarray(key_rows[term]["before"], dtype=np.float64))
        mags = [np.abs(np.asarray(key_rows[t]["reloaded"], dtype=np.float64)) for t in [key] + list(COEFFS[key])]
        if rest is not None:
            r = np.abs(np.asarray(rest, dtype=np.float64))
            mags = [r + m for m in mags]
        out[key] = {"coefficients": dict(COEFFS[key]), "max_residual_m": float(np.abs(after - expect).max()), "max_abs_coordinate_m": float(max(m.max() for m in mags))}
    return out


def build(*, mode, spec_sha256, probe_sha256, source_sha256, output_sha256, body_object, mouth_face_indices_sha256, oral, states, orphans, orphan_users, material_index, regenerated, support,
          key_rows, rest_positions, census):
    """
    states          {"before": snap, "after": snap, "reloaded": snap}  (freeze.snapshot digests; JSON-able)
    oral            {"name", "slot_index", "faces_assigned"}
    material_index  {"before"/"after"/"reloaded": int array of the body's per-face material indices}, {"oral_faces": int array of the exact oral face ids}
    regenerated     list of regenerated shape-key names (empty in material_only)
    support         {key: iterable of vertex ids the lid solve changed}
    key_rows        {key: {"before"/"after"/"reloaded": (N,3) delta arrays}}
    rest_positions  (N,3) basis coordinates (to bind support rows to a place)
    census          {composite key: {"regenerated": bool, "recipe_residual_m": float|None, "reason": str}}
    """
    oral_faces = np.asarray(material_index["oral_faces"], dtype=np.int64)
    computed_mouth = rows_sha256(oral_faces)
    if mouth_face_indices_sha256 != computed_mouth:
        raise ValueError("the claimed mouth-face hash %s is not the hash of the oral face array (%s)" % (mouth_face_indices_sha256[:12], computed_mouth[:12]))
    for state in ("before", "after", "reloaded"):                       # the partial arrays must be the SAME measurement as the whole-snapshot digests
        have = states[state]["objects"][body_object]["mesh"].get("material_index")
        if have is not None and have != freeze.digest(np.asarray(material_index[state])):
            raise ValueError("the %s material-index array does not match the %s snapshot digest" % (state, state))
    for coll, names in (orphans or {}).items():
        for n in names:
            if n not in ((orphan_users or {}).get(coll) or {}):
                raise ValueError("orphan %s/%s has no recorded user observation" % (coll, n))
    out = np.ones(len(material_index["before"]), dtype=bool)
    out[oral_faces] = False
    mi = {}
    for state in ("before", "after", "reloaded"):
        arr = np.asarray(material_index[state])
        mi["outside_oral_%s_sha256" % state] = freeze.digest(arr[out])
    mi["oral_faces_after_in_slot"] = int((np.asarray(material_index["after"])[oral_faces] == oral["slot_index"]).sum())
    mi["oral_faces_reloaded_in_slot"] = int((np.asarray(material_index["reloaded"])[oral_faces] == oral["slot_index"]).sum())
    mi["oral_face_count"] = int(len(oral_faces))
    rest = np.asarray(rest_positions, dtype=np.float64)
    keys = {}
    for key in regenerated:
        rows = sorted(int(r) for r in support[key])
        keys[key] = {"support_rows": rows, "support_rows_sha256": rows_sha256(rows), "support_rest_positions": [[float(x) for x in rest[r]] for r in rows],
                     "rows_outside_support_sha256": {st: outside_digest(key_rows[key][st], rows) for st in ("before", "after", "reloaded")},
                     "support_rows_changed": [bool(np.abs(np.asarray(key_rows[key]["after"])[r] - np.asarray(key_rows[key]["before"])[r]).max() > 0) for r in rows]}
    return {"schema": EVIDENCE_SCHEMA, "mode": mode, "source_sha256": source_sha256, "output_sha256": output_sha256, "spec_sha256": spec_sha256, "probe_sha256": probe_sha256,
            "body_object": body_object, "mouth_face_indices_sha256": mouth_face_indices_sha256, "oral_material": dict(oral), "states": states, "orphans_dropped_by_save": orphans, "orphan_users": {c: {n: [int(u[0]), bool(u[1])] for n, u in rows.items()} for c, rows in (orphan_users or {}).items()},
            "material_index": mi, "regenerated_keys": sorted(regenerated), "keys": keys, "composite_census": census, "composite_relations": composite_relations(regenerated, key_rows, rest)}
