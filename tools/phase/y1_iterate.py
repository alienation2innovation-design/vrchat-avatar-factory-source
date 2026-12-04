"""Y1 fast loop: arm_weights_v2 parameters -> weights -> host LBS (validated against Unity) -> metrics -> a render dump, in seconds.

    python -m tools.phase.y1_iterate <tag> '<json params>' [--poses overhead,overhead_clav,forward,cross_body,wave,elbow90] [--render]

Inputs (made once): C:/s/y1/lod-r4.npz (y1_dump of the lod body), C:/s/y1/gated.npz (s4_rig gated_npz baseline), C:/s/y1/joints.json, a PoseDump meta (bone transforms from Unity, any candidate with the same armature).
Outputs under C:/s/y1/it/<tag>/: W.npz, metrics.json, and with --render a PoseDump-format directory (`dump/`) that tools/phase/unity_pose_render.py renders.
Metrics (Unity space, simulated): belly profile (bicep/forearm stations), deltoid surface ratio, and per-triangle stretch statistics in the shoulder zone (p1/p99 area ratio, share of triangles
< 0.5 or > 2.0 of their rest area: the torn / stretched / flap detector).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import arm_weights_v2 as AW, belly_area as BA, lbs_sim as LS, y1_host  # noqa: E402

DUMP = "C:/s/y1/lod-r4.npz"
GATED = "C:/s/y1/gated.npz"
JOINTS = "C:/s/y1/joints.json"
META_DUMP = "C:/s/eval/y1a/dump"
DEFAULT_POSES = ["overhead", "overhead_clav", "forward", "forward_clav", "cross_body", "wave", "elbow90"]


def tri_areas(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def shoulder_zone(V, F, S, radius=0.20):
    return (np.linalg.norm(V - S, axis=1)[F] < radius).all(axis=1)


def metrics(U0, F, W, names, meta, poses, S_u):
    out = {}
    A0 = tri_areas(U0, F)
    for p in poses:
        U = LS.simulate(U0, W, names, meta, p)
        ratio = tri_areas(U, F) / np.maximum(A0, 1e-12)
        row = {}
        for side, S in (("Left", S_u["Left"]), ("Right", S_u["Right"])):
            z = shoulder_zone(U0, F, S) & (A0 > 1e-9)
            r = ratio[z]
            row[side] = {"tri_ratio_p1": round(float(np.percentile(r, 1)), 3), "tri_ratio_p99": round(float(np.percentile(r, 99)), 3),
                         "share_lt_0.5": round(float((r < 0.5).mean()), 4), "share_gt_2": round(float((r > 2.0).mean()), 4),
                         "zone_area_ratio": round(float(tri_areas(U, F)[z].sum() / A0[z].sum()), 3)}
        out[p] = row
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("params", nargs="?", default="{}")
    ap.add_argument("--poses", default=",".join(DEFAULT_POSES))
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--w-npz", default=None, help="use these weights instead (e.g. the shipped ones) for a baseline")
    a = ap.parse_args(argv)
    params = json.loads(a.params)
    V, F, pov, names, ends, gated = y1_host.load(DUMP, GATED, JOINTS)
    W, rep = AW.apply(V, F, pov, names, ends, gated, **params)
    if a.w_npz:
        wd = np.load(a.w_npz)
        W, names = wd["W"], [str(x) for x in wd["names"]]
    meta = LS.load_meta(META_DUMP)
    U0 = LS.to_unity(V)
    poses = a.poses.split(",")
    S_u = {s: LS.to_unity(np.array([ends[s + "UpperArm"][0]]))[0] for s in ("Left", "Right")}
    res = {"tag": a.tag, "params": params, "shoulder": metrics(U0, F, W, names, meta, poses, S_u)}
    out = Path("C:/s/y1/it") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "W.npz", W=W, names=np.array(names))
    # belly / deltoid via a synthetic PoseDump directory (body only, Unity space)
    dd = out / "dump"
    dd.mkdir(exist_ok=True)
    nb = len(U0)
    (dd / "tris_0_0.bin").write_bytes(F.astype(np.int32).tobytes())
    mj = {"renderers": [{"name": "Lord_Z_Base_Body", "vertices": nb, "materials": ["LordZ_Body"], "submeshes": [{"triangles": len(F)}]}], "bind": meta["bind"], "poses": []}
    for p in ["rest"] + poses + ["elbow60", "elbow120", "overhead_elbow90"]:
        if p in [x["name"] for x in mj["poses"]]:
            continue
        pm = next(x for x in meta["poses"] if x["name"] == p)
        (dd / ("pose_%s.bin" % p)).write_bytes((LS.simulate(U0, W, names, meta, p) if p != "rest" else U0).astype(np.float32).tobytes())
        mj["poses"].append({"name": p, "bones": pm["bones"], "rot": pm["rot"]})
    (dd / "meta.json").write_text(json.dumps(mj), encoding="utf-8")
    belly = BA.measure(dd, ["elbow60", "elbow90", "elbow120", "wave", "overhead", "overhead_elbow90", "forward", "cross_body"])
    res["belly"] = {"result": belly["result"], "worst_belly": belly["worst_belly"], "worst_deltoid": belly["worst_deltoid"]}
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"tag": a.tag, "belly": res["belly"], **{p: {s: (v["zone_area_ratio"], v["share_lt_0.5"], v["share_gt_2"]) for s, v in res["shoulder"][p].items()} for p in poses[:4]}}))
    return res


if __name__ == "__main__":
    main()
