"""Is the assembled avatar's bent skin the corrected skin? Measured in Unity, compared here.

`unity/bridge/Correctives.cs` builds the corrective driver the manifest
declares -- VRChat Contacts feeding an FX blend tree -- and then PROBES
the assembled avatar: it bends each elbow to the declared flexions in
place, reads the contact distance off the posed markers, turns it into
the parameter, lets the Animator evaluate the tree, reads the
blend-shape weights back and bakes every renderer. The assemble report
carries those baked vertices (`corrective_probe`).

`lord_z_arm_correctives.py` wrote, for the same poses, the corrected
frame it solved in Blender (`corrective-expectations.json`: the region's
rest and corrected posed positions, mm, Blender's Z-up frame).

This module puts the two together:

  * the Animator's weights against the blend-tree expression (must
    agree to `WEIGHT_TOLERANCE`; a disagreement is a controller that
    does not do what the driver says);
  * the contact distance Unity read against the one Blender read at the
    same pose (must agree to `DISTANCE_TOLERANCE_MM`; a disagreement is
    a marker that did not survive the FBX, or a pose that is not the
    board's);
  * the baked skin against the corrected frame: every Blender region
    vertex to its nearest baked vertex of the same renderer, and every
    baked vertex inside the region's bounding box to its nearest Blender
    point, in millimetres, after the Blender->Unity axis conversion the
    FBX import applies (x -> -x, y -> z, z -> -y; verified on this
    lineage by `factory.qa.armunity`'s detected signs). The percentiles
    and the maximum are the facts the gate reads.

No belief is fitted: the axis conversion is the one the bind check
already detected, and no translation or scale is solved for.

    python -m factory.qa.armcorrectives --assemble <assemble-report.json>
        --expectations <corrective-expectations.json> --out <arm-correctives-unity.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SCHEMA = "af-arm-correctives-unity/1"
WEIGHT_TOLERANCE = 0.01
DISTANCE_TOLERANCE_MM = 0.5
NEWLINE = chr(10)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def blender_to_unity_m(points_mm):
    """Blender (x, y, z, mm, Z up, -Y forward) -> Unity (m, Y up, +Z forward, left-handed)."""
    p = np.asarray(points_mm, dtype=np.float64) / 1000.0
    return np.stack([-p[:, 0], p[:, 2], -p[:, 1]], axis=1)


def nearest_distances(a, b):
    """For each row of a, the distance to the nearest row of b (mm in, mm out), in blocks."""
    out = np.empty(len(a))
    for i in range(0, len(a), 512):
        block = a[i:i + 512]
        d = np.linalg.norm(block[:, None, :] - b[None, :, :], axis=2)
        out[i:i + 512] = d.min(axis=1)
    return out


def compare(assemble: dict, expectations: dict) -> dict:
    probe = assemble.get("corrective_probe") or {}
    out = {"schema": SCHEMA, "declared": bool(probe.get("declared")), "sides": {}, "refusals": []}
    if not probe.get("declared"):
        out["refusals"].append("the assemble report carries no corrective probe")
        return out
    worst_weight = 0.0
    worst_distance = 0.0
    worst_skin_max = 0.0
    worst_skin_p99 = 0.0
    for side_row in probe.get("sides") or []:
        side = side_row["side"]
        exp_side = (expectations.get("sides") or {}).get(side) or {}
        out["sides"][side] = {}
        for pose_row in side_row.get("poses") or []:
            pose = pose_row["pose"]
            exp = exp_side.get(pose)
            rec = {"pose": pose, "flexion_deg": pose_row.get("flexion_deg"),
                   "unity_contact_distance_mm": pose_row.get("contact_distance_mm"),
                   "unity_proximity": pose_row.get("proximity"),
                   "animator_vs_expression_max": pose_row.get("animator_vs_expression_max")}
            worst_weight = max(worst_weight, float(pose_row.get("animator_vs_expression_max") or 0.0))
            if exp is None:
                rec["refusal"] = "Blender wrote no expectation for this pose"
                out["refusals"].append("%s %s: no Blender expectation" % (side, pose))
                out["sides"][side][pose] = rec
                continue
            rec["blender_contact_distance_mm"] = exp.get("contact_distance_mm")
            rec["blender_proximity"] = exp.get("proximity")
            dd = abs(float(pose_row.get("contact_distance_mm") or 0.0) - float(exp.get("contact_distance_mm") or 0.0))
            rec["contact_distance_difference_mm"] = round(dd, 4)
            worst_distance = max(worst_distance, dd)
            # the weights the Animator produced for THIS side's keys, against Blender's driver values
            expected_values = exp.get("expected_key_values") or {}
            weight_diff = 0.0
            for w in pose_row.get("weights") or []:
                if w["key"] in expected_values:
                    weight_diff = max(weight_diff, abs(float(w["animator"]) - float(expected_values[w["key"]])))
            rec["animator_vs_blender_driver_max"] = round(weight_diff, 5)
            worst_weight = max(worst_weight, weight_diff)
            # the skin
            body_name = expectations.get("body", "Beeruz_Body")
            baked = next((b for b in pose_row.get("baked") or [] if b["renderer"] == body_name), None)
            if baked is None:
                rec["refusal"] = "no baked body renderer in the probe"
                out["refusals"].append("%s %s: no baked body" % (side, pose))
                out["sides"][side][pose] = rec
                continue
            flat = np.asarray(baked["positions_m_flat"], dtype=np.float64).reshape(-1, 3)
            baked_mm = flat * 1000.0
            expected_mm = blender_to_unity_m(exp["posed_corrected_mm"]) * 1000.0
            fwd = nearest_distances(expected_mm, baked_mm)
            lo = expected_mm.min(axis=0) - 5.0
            hi = expected_mm.max(axis=0) + 5.0
            inside = np.all((baked_mm >= lo) & (baked_mm <= hi), axis=1)
            back = nearest_distances(baked_mm[inside], expected_mm) if inside.any() else np.zeros(0)
            rec["skin"] = {
                "blender_region_vertices": int(len(expected_mm)),
                "unity_vertices_in_region_box": int(inside.sum()),
                "expected_to_baked_mm": {"p50": round(float(np.percentile(fwd, 50)), 4),
                                         "p99": round(float(np.percentile(fwd, 99)), 4),
                                         "max": round(float(fwd.max()), 4)},
                "baked_to_expected_mm": ({"p50": round(float(np.percentile(back, 50)), 4),
                                          "p99": round(float(np.percentile(back, 99)), 4),
                                          "max": round(float(back.max()), 4)} if len(back) else None),
                "axis_conversion": "unity = (-x, z, -y) of blender, mm -> m"}
            worst_skin_max = max(worst_skin_max, float(fwd.max()))
            worst_skin_p99 = max(worst_skin_p99, float(np.percentile(fwd, 99)))
            out["sides"][side][pose] = rec
    out["worst"] = {"animator_weight_mismatch": round(worst_weight, 5),
                    "contact_distance_difference_mm": round(worst_distance, 4),
                    "corrected_skin_expected_to_baked_p99_mm": round(worst_skin_p99, 4),
                    "corrected_skin_expected_to_baked_max_mm": round(worst_skin_max, 4)}
    out["mechanism"] = (assemble.get("correctives") or {}).get("mechanism")
    out["what_this_proves"] = probe.get("what_this_proves")
    out["what_it_does_not"] = probe.get("what_it_does_not")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m factory.qa.armcorrectives")
    parser.add_argument("--assemble", required=True)
    parser.add_argument("--expectations", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    assemble = json.loads(Path(args.assemble).read_text(encoding="utf-8"))
    expectations = json.loads(Path(args.expectations).read_text(encoding="utf-8"))
    out = compare(assemble, expectations)
    out["inputs"] = {"assemble": {"path": args.assemble, "sha256": _sha256(args.assemble)},
                     "expectations": {"path": args.expectations, "sha256": _sha256(args.expectations)}}
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + NEWLINE, encoding="utf-8", newline=NEWLINE)
    print(json.dumps({"wrote": args.out, "worst": out["worst"], "refusals": out["refusals"]}, indent=1))
    return 0 if not out["refusals"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
