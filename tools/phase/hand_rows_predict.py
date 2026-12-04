"""PREDICTION ONLY: what a set of declared weight rows would do to the hand in the gesture poses, computed on the imported renderer's own dump -- before any writer is dispatched.  numpy only; writes one JSON.

    python -m tools.phase.hand_rows_predict <unity gesture dump dir> <candidate sha256> <rows.json (af-hand-rows/1)> <out.json>

How: (1) the blend's rest vertices are matched to the Unity renderer's rest vertices by finding the one axis map under which they coincide (the FBX export's; found, not assumed) -- Unity splits a blend vertex
at UV seams, so one row can apply to several Unity vertices; (2) Unity's solved bone transform of each gesture pose is recovered from the vertices each bone carries alone (rigid fit); the replay of the
ORIGINAL weights must reproduce Unity's own positions, and that error is reported; (3) the declared rows replace the weights of the matched vertices and the stretch measure (tools/phase/gesture_stretch.py) is
taken again.  The result is a prediction: placement in Unity, the real captures and the measure on a real import are separate facts."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

from tools.phase import component_digest as CD
from tools.phase import gesture_stretch as GS

SCHEMA = "af-hand-rows-prediction/1"


def axis_map(blend_pts, unity_pts, tol=2e-5):
    """(perm, signs, matched fraction): the signed axis permutation under which the sampled blend points coincide with Unity rest points.  Raises when no map matches at least 95 % of the sample."""
    best = (None, None, 0.0)
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1.0, -1.0), repeat=3):
            q = blend_pts[:, perm] * np.array(signs)
            d = np.min(np.linalg.norm(q[:, None, :] - unity_pts[None, :, :], axis=2), axis=1)
            frac = float((d < tol).mean())
            if frac > best[2]:
                best = (perm, signs, frac)
    if best[2] < 0.95:
        raise ValueError("no axis map brings the blend's rest vertices onto the Unity renderer's (best match %.1f %%)" % (best[2] * 100))
    return best


def _rot(q):
    x, y, z, w = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def unskin(rest, WI, WW, bname, meta):
    """The renderer's vertices in the BIND pose, recovered from its default-pose positions: each bone's bind -> default transform comes from the dump's own `bind` and rest-pose records, and each vertex's
    blended transform is inverted.  A bone the dump does not record is taken as unmoved."""
    rp = next(p for p in meta["poses"] if p["name"] == "rest")
    G = []
    for nm in bname:
        b, rr, rt = (meta.get("bind") or {}).get(nm), (rp.get("rot") or {}).get(nm), (rp.get("bones") or {}).get(nm)
        M = np.eye(4)
        if b is not None and rr is not None and rt is not None:
            Rg = _rot(rr) @ _rot(b["rot"]).T
            M[:3, :3] = Rg
            M[:3, 3] = np.asarray(rt, float) - Rg @ np.asarray(b["pos"], float)
        G.append(M)
    G = np.array(G)
    out = np.empty_like(rest)
    for v in range(len(rest)):
        M = np.zeros((4, 4))
        for k in range(4):
            if WW[v, k] > 0:
                M += WW[v, k] * G[WI[v, k]]
        out[v] = (np.linalg.inv(M) @ np.append(rest[v], 1.0))[:3]
    return out


def predict(dump, snapshot, rows_doc, body="Lord_Z_Base_Body", tol=2e-5):
    D = Path(dump)
    meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
    R = meta["renderers"]
    bi = [r["name"] for r in R].index(body)
    offs = np.cumsum([0] + [r["vertices"] for r in R])
    n = R[bi]["vertices"]
    T = np.concatenate([np.fromfile(D / ("tris_%d_%d.bin" % (bi, sm)), dtype=np.int32).reshape(-1, 3) for sm in range(len(R[bi]["submeshes"]))])

    def load(nm):
        return np.fromfile(D / ("pose_%s.bin" % nm), dtype=np.float32).reshape(-1, 3).astype(np.float64)[offs[bi]:offs[bi + 1]]
    bones = json.loads((D / ("bones_%d.json" % bi)).read_text(encoding="utf-8"))
    bones = bones["bones"] if isinstance(bones, dict) else bones
    bname = [GS._bone_name(b) for b in bones]
    rec = np.frombuffer((D / ("weights_%d.bin" % bi)).read_bytes(), dtype=np.dtype([("i", "<i4", 4), ("w", "<f4", 4)]))
    WI, WW = rec["i"].astype(np.int64), rec["w"].astype(np.float64)
    rest = load("rest")
    bind_pts = unskin(rest, WI, WW, bname, meta)                  # the imported mesh in its BIND pose: the prefab's default pose is not the bind pose in the limbs (Humanoid default, recovered arm reference)
    o = snapshot["objects"][body]
    bv = np.asarray(o["verts"], np.float64)
    rng = np.random.default_rng(0)
    sample = rng.choice(len(bv), size=min(300, len(bv)), replace=False)
    perm, signs, frac = axis_map(bv[sample], bind_pts, tol)
    conv = bv[:, perm] * np.array(signs)
    targets = {}
    for vid in sorted(int(k) for k in rows_doc["rows"]):
        u = np.nonzero(np.linalg.norm(bind_pts - conv[vid], axis=1) < tol)[0]
        if not len(u):
            raise ValueError("blend vertex %d has no counterpart on the imported renderer" % vid)
        targets[vid] = u
    sides = GS.hand_sides(bones, WI[np.arange(n), WW.argmax(axis=1)])
    poses = {p["name"]: load(p["name"]) for p in meta["poses"] if p["name"] != "rest"}
    before = GS.measure_arrays(rest, poses, T, sides)
    hand_bones = sorted({int(b) for v in np.nonzero(sides != "")[0] for b in WI[v][WW[v] > 0]} | {bname.index(g) for r in rows_doc["rows"].values() for g in r if g in bname})
    pred, errors, unresolved = {}, {}, []
    for nm, P in poses.items():
        Tb = {}
        for b in hand_bones:
            pure = np.nonzero(((WI == b) & (WW > 0.99)).any(axis=1))[0]
            if len(pure) < 4:
                continue
            A, Bq = rest[pure], P[pure]
            ca, cb = A.mean(axis=0), Bq.mean(axis=0)
            U, _s, Vt = np.linalg.svd((A - ca).T @ (Bq - cb))
            dd = np.sign(np.linalg.det(Vt.T @ U.T))
            Rm = Vt.T @ np.diag([1, 1, dd]) @ U.T
            Tb[b] = (Rm, cb - Rm @ ca)

        def lbs(v, weights):
            q = np.zeros(3)
            for b, w in weights.items():
                if b not in Tb:
                    return None
                Rm, t = Tb[b]
                q += w * (Rm @ rest[v] + t)
            return q
        errs = []
        for u in np.nonzero(sides != "")[0][::3]:
            q = lbs(u, {int(WI[u, k]): WW[u, k] for k in range(4) if WW[u, k] > 0})
            if q is not None:
                errs.append(float(np.linalg.norm(q - P[u]) * 1000))
        errors[nm] = round(max(errs), 3) if errs else None
        P2 = P.copy()
        for vid, us in targets.items():
            new = {bname.index(g): w for g, w in rows_doc["rows"][str(vid)].items()}
            for u in us:
                q = lbs(u, new)
                if q is None:
                    unresolved.append([nm, vid])
                else:
                    P2[u] = q
        pred[nm] = P2
    after = GS.measure_arrays(rest, pred, T, sides)
    return {"schema": SCHEMA, "status": "PREDICTION: Unity's solved bone transforms replayed with the declared rows; nothing written to any candidate", "dump": str(D).replace("\\", "/"),
            "candidate_sha256": (snapshot.get("blend") or {}).get("sha256"), "axis_map": {"perm": list(perm), "signs": list(signs), "matched_fraction": frac},
            "rows": {str(v): {"unity_vertices": [int(x) for x in us]} for v, us in targets.items()}, "replay_error_mm_max": errors, "unresolved": unresolved,
            "before": {k: {"over_3x": v["hand_edges_over_3x"], "longest_mm": v["hand_longest_edge_mm"]} for k, v in before["poses"].items()},
            "predicted": {k: {"over_3x": v["hand_edges_over_3x"], "longest_mm": v["hand_longest_edge_mm"]} for k, v in after["poses"].items()},
            "metrics_before": before["metrics"], "metrics_predicted": after["metrics"]}


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    snap = CD.load(repo / "builds" / "_avatar" / "_component-snapshots" / sys.argv[2])
    res = predict(sys.argv[1], snap, json.loads(Path(sys.argv[3]).read_text(encoding="utf-8")))
    Path(sys.argv[4]).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({"axis_map": res["axis_map"], "replay_error_mm_max": res["replay_error_mm_max"], "unresolved": res["unresolved"]}))
    for k in sorted(res["before"]):
        print("%-10s before %s -> predicted %s" % (k, res["before"][k], res["predicted"][k]))
