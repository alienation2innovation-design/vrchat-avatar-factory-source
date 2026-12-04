"""The probe's runtime-mesh dump -> the reader's `af-runtime-surface-dump/1`.

WHY. `factory.limbs.runtime` detects the ways a runtime reading can lie
(HELPER_UNDRIVEN, RUNTIME_CONTROL_DISAGREEMENT, ...) and `limbfacts` files
`limb_helper_driven` from it -- but nothing produced its input from a REAL run:
the probe writes `<report>-runtime-mesh.json` (`af-unity-runtime-mesh/1`,
MotionProbe.cs) in its own shape. This module is the join, and it refuses
rather than invents:

  * positions: Unity's bake carried through the frame
    `factory.motion.runtimemesh.fit_frame` FOUND at rest (world metres -> mm),
    beside the probe's linear-blend control. A renderer with no found frame
    is REFUSED -- a runtime surface through a guessed frame is not one;
  * helpers: every pose's helper rows. `rotation_deg_vs_rest` is the helper's
    world rotation from rest (`delta_deg`); `source_rotation_deg` is what
    DRIVES it (`driver_delta_deg`: the source for a rotation helper, the up
    object for an aim helper; older dumps: `source_delta_deg`). A declared
    helper the runtime did not find is REFUSED, never dropped;
  * the plan: when the caller says which helpers the plan EXPECTS, a dump
    that declares none of them -- or misses any -- is REFUSED with the reason.
    An empty declaration is not "no helper was undriven".

The hash chain (candidate -> export -> loaded) is the caller's to supply: the
probe dump does not carry it, and a missing link is left missing so
`runtime.verify` reports EXPORT_MISMATCH rather than a green that never
checked it.
"""
from __future__ import annotations

from factory.limbs import runtime
from factory.motion import runtimemesh as RM

PROBE_SCHEMA = RM.SCHEMA


class ConversionRefused(ValueError):
    """The probe dump cannot honestly become a runtime-surface dump."""

    def __init__(self, reasons):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


def _pose_name(pose: dict, index: int) -> str:
    if pose.get("source") == "rest":
        return "rest"
    if pose.get("source") == "sweep" and pose.get("sweep"):
        return str(pose["sweep"])
    if pose.get("source") == "rest_matrix" and pose.get("case"):
        return "rest_matrix." + str(pose["case"])
    if pose.get("side") is not None or pose.get("start") is not None:
        return "%s.%s.%s" % (pose.get("source") or "pose", pose.get("side"), pose.get("start"))
    return "%s.%d" % (pose.get("source") or "pose", index)


def _helper_rows(pose: dict, where: str, reasons: list) -> list:
    rows = []
    for h in pose.get("helpers") or []:
        name = h.get("name")
        if h.get("found") is False:
            reasons.append("%s: declared helper %r is not in the runtime hierarchy (%s)"
                           % (where, name, h.get("reason") or "not found"))
            continue
        rot = h.get("delta_deg")
        drv = h.get("driver_delta_deg", h.get("source_delta_deg"))
        if not isinstance(rot, (int, float)) or not isinstance(drv, (int, float)):
            reasons.append("%s: helper %r carries no rotation/driver figure" % (where, name))
            continue
        rows.append({"name": name, "rotation_deg_vs_rest": float(rot),
                     "source_rotation_deg": float(drv), "kind": h.get("kind") or "rotation"})
    return rows


def convert(probe_dump: dict, *, tolerance: float, candidate_sha256=None, export_sha256=None,
            export_candidate_sha256=None, loaded_export_sha256=None,
            expected_helpers=None, drivers=None, fit_mm: float = RM.FIT_MM) -> dict:
    """An `af-runtime-surface-dump/1` from the probe's runtime-mesh dump, or
    ConversionRefused with every reason at once. `tolerance` (mm) is the
    caller's declared runtime-vs-control noise floor: this module holds no
    millimetre constant of its own."""
    if not isinstance(probe_dump, dict) or probe_dump.get("schema") != PROBE_SCHEMA:
        raise ConversionRefused(["not a %s dump (schema %r)" % (
            PROBE_SCHEMA, probe_dump.get("schema") if isinstance(probe_dump, dict) else None)])
    reasons = []
    declared = [h.get("name") for h in probe_dump.get("helpers") or [] if h.get("name")]
    if expected_helpers is not None:
        expected = [str(n) for n in expected_helpers]
        if expected and not declared:
            reasons.append("the plan expects helpers %s and the probe dump declares NONE -- an empty "
                           "declaration is not a helper that drove" % expected)
        else:
            missing = [n for n in expected if n not in declared]
            if missing:
                reasons.append("the plan expects helpers the probe dump does not declare: %s" % missing)
    frames = RM.frames(probe_dump, fit_mm)
    if not frames:
        reasons.append("the probe dump has no rest renderer to fit a frame on")
    for path, f in sorted(frames.items()):
        if f["status"] != "FOUND":
            reasons.append("renderer %s: %s" % (path, f["why"]))
    offsets, base = {}, 0
    for r in probe_dump.get("renderers") or []:
        offsets[r.get("path")] = base
        base += int(r.get("mesh_vertex_count") or 0)
    ids_by_path = {r.get("path"): list(r.get("vertex_ids") or []) for r in probe_dump.get("renderers") or []}
    poses = []
    all_rows = [dict(probe_dump.get("rest") or {}, source="rest", sweep="rest")] + list(
        probe_dump.get("poses") or [])
    seen = {}
    for i, pose in enumerate(all_rows):
        name = _pose_name(pose, i)
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = "%s#%d" % (name, seen[name])
        vids, rt, ct, weights = [], [], [], {}
        for r in pose.get("renderers") or []:
            path = r.get("path")
            f = frames.get(path)
            if not f or f["status"] != "FOUND":
                continue
            m = f["frame"]["matrix"]
            bake = RM.points(r[f["frame"]["bake"]])
            ctl = RM.points(r["control_lbs"])
            ids = ids_by_path.get(path) or list(range(len(ctl)))
            if not (len(bake) == len(ctl) == len(ids)):
                reasons.append("%s renderer %s: %d bake, %d control and %d id points"
                               % (name, path, len(bake), len(ctl), len(ids)))
                continue
            vids += [offsets.get(path, 0) + int(v) for v in ids]
            rt += [[1000.0 * c for c in RM.apply(m, p)] for p in bake]
            ct += [[1000.0 * c for c in p] for p in ctl]
            for b in r.get("blendshapes") or []:
                weights[str(b.get("name"))] = float(b.get("weight") or 0.0)
        poses.append({"sweep": name, "vertex_ids": vids, "positions_runtime": rt,
                      "positions_control": ct, "blendshape_weights": weights,
                      "helpers": _helper_rows(pose, name, reasons), "active_mechanisms": []})
    if reasons:
        raise ConversionRefused(reasons)
    doc = {"schema": runtime.SCHEMA, "units": "mm", "tolerance": float(tolerance),
           "candidate": {"sha256": candidate_sha256},
           "export": {"sha256": export_sha256, "candidate_sha256": export_candidate_sha256},
           "runtime": {"loaded_export_sha256": loaded_export_sha256},
           "drivers": list(drivers or []),
           "poses": poses,
           "converted_from": {"schema": PROBE_SCHEMA, "probe_version": probe_dump.get("probe_version"),
                              "frames": {p: {k: v for k, v in (f.get("frame") or {}).items() if k != "matrix"}
                                         for p, f in frames.items()},
                              "helpers_declared": declared}}
    runtime.read_dump(doc)      # the reader's own validation, before anyone else reads it
    return doc
