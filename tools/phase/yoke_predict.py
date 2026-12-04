"""Offline evaluation of a yoke spec (tools/phase/yoke_author.py) WITHOUT writing a candidate: the plate's waviness and its predicted signed clearance against the rest body, with the same proxy and measure the writer uses.

    blender -b --factory-startup --python tools/phase/yoke_predict.py -- dump <blend> <body object> <out.npz>     (read-only: saves the body's world-space rest triangles)
    python -m tools.phase.yoke_predict <body.npz> <spec.json> [<override.json> ...]                               (numpy only)

WHY (lord-z, 2026-11-05): three collar sub-candidates were spent on things a pure-numpy pass shows in seconds -- a spike on the inner rim (an azimuth-binning artefact of the support field at 48 segments, gone at support_mask_margin_mm 8),
a plate that follows every bump of the chest (outer-rim second difference 12.9 mm), and a rigid plate 2.7 mm inside the shoulder blades.  A sub-candidate is a saved .blend; this is a design computation, so a spec can be iterated here until the
prediction passes and only then dispatched.  The prediction is NOT the acceptance: the writer still proves clearance against the triangles in Blender and the matched views still decide."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO not in sys.path:
    sys.path.insert(0, REPO)


def _merge(base, over):
    out = json.loads(json.dumps(base))
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


def evaluate(BV, BF, neck_origin, params, min_clearance_mm=1.5, max_hole_mm=60.0):
    from tools.phase import surface_clearance as SC  # noqa: PLC0415
    from tools.phase import yoke_profile as YP  # noqa: PLC0415
    out = YP.build_yoke(BV, BF, neck_origin, params)
    V = out["shell"][0]
    segs = out["report"]["segments"]
    Vr = V.reshape(segs, -1, 3)
    c = np.asarray(out["report"]["neck_centre_refined"], float)
    rad = np.linalg.norm(Vr[0, :, :2] - c[:2], axis=1)

    def wave(ring):
        z = ring[:, 2]
        d2 = np.abs(np.roll(z, 1) - 2 * z + np.roll(z, -1)) * 1000.0
        return {"z_range_mm": round(float((z.max() - z.min()) * 1000), 1), "second_difference_max_mm": round(float(d2.max()), 2), "second_difference_mean_mm": round(float(d2.mean()), 2)}
    PV, PF, rep = SC.closed_proxy(BV, BF, max_hole_mm=max_hole_mm)
    S = np.vstack([out[k][0] for k in ("shell", "bezels", "gems")])
    res = {"triangles": int(sum(len(out[k][1]) for k in ("shell", "bezels", "gems"))), "outer_rim": wave(Vr[:, int(np.argmax(rad)), :]), "inner_rim": wave(Vr[:, int(np.argmin(rad)), :]), "proxy_valid": bool(rep["valid"])}
    if rep["valid"]:
        m = SC.signed_clearance(PV, PF, S)
        ok = np.asarray(m["valid"], bool)
        sd = np.asarray(m["distance"]) * np.asarray(m["sign"]) * 1000.0
        res["clearance"] = {"vertices": int(len(S)), "valid": int(ok.sum()), "min_mm": round(float(sd[ok].min()), 2), "under_floor": int((sd[ok] < min_clearance_mm).sum()), "floor_mm": min_clearance_mm,
                            "p1_mm": round(float(np.percentile(sd[ok], 1)), 1), "median_mm": round(float(np.median(sd[ok])), 1),
                            "worst_world": [round(float(x), 4) for x in S[ok][int(np.argmin(sd[ok]))]], "note": "vertices only (the writer also samples face centres); a prediction, not the acceptance"}
    return res


def _dump(argv):
    import bpy  # noqa: PLC0415
    blend, name, out = argv[:3]
    bpy.ops.wm.open_mainfile(filepath=blend)
    body = bpy.data.objects[name]
    mw = np.array(body.matrix_world)
    bv = np.array([v.co[:] for v in body.data.vertices], float)
    BV = (np.c_[bv, np.ones(len(bv))] @ mw.T)[:, :3]
    BF = np.array([(vs[0], vs[k], vs[k + 1]) for vs in (list(p.vertices) for p in body.data.polygons) for k in range(1, len(vs) - 1)], np.int64)
    np.savez(out, BV=BV, BF=BF)
    print("BODY DUMPED", out, len(BV), len(BF))


if __name__ == "__main__":
    if "--" in sys.argv and sys.argv[sys.argv.index("--") + 1] == "dump":
        _dump(sys.argv[sys.argv.index("--") + 2:])
    else:
        z = np.load(sys.argv[1])
        spec = json.load(open(sys.argv[2]))
        floor = float(spec.get("min_clearance_mm", 1.5))
        rows = {"spec": evaluate(z["BV"], z["BF"], spec["neck_origin"], spec["params"], floor)}
        for f in sys.argv[3:]:
            rows[os.path.basename(f)] = evaluate(z["BV"], z["BF"], spec["neck_origin"], _merge(spec["params"], json.load(open(f))), floor)
        print(json.dumps(rows, indent=1))
