"""Host-side: corrective rows for a piece that rides a host, FITTED across every pose the avatar can be in, not tailored to one (avatar-agnostic, numpy + scipy).

    python -m tools.phase.piece_drape_fit <spec.json>
spec = {garment_npz, poses_npz (Unity-solved: tools/phase/unity_pose_dump_to_npz.py), out_npz, report, piece_toggle, host_toggle, rigid_bone, swing (optional drape parameters), allow_offline_poses (optional, recorded),
        keys: [piece corrective names],
        poses: [{pose, host_weights: {host corrective key: w}, key_weights: {piece key: w}, importance}]}

WHY.  piece_drape_keys builds a key from ONE pose (sit) and the controller drives the left and right keys together, so the key is exact for the symmetric pose and arbitrary for a single raised leg (measured: the banner
was 26% behind the host with one leg raised).  The controller's weights at every pose are known (the same mapping the FX controller applies), and so is the drape target D_p at every pose (piece_drape.drape on the host as the
avatar shows it).  The keys are then the least-squares solution, per vertex, of

        minimise  sum_p importance_p * | sum_k key_weights_p[k] * K_k  -  D_p |^2

so the symmetric poses stay (nearly) exact while a single raised leg gets the displacement it needs rather than half of the symmetric one.  Each pose's residual is reported."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.phase import piece_drape as PD  # noqa: E402
from tools.phase import skin_opt as SO  # noqa: E402


def solve_keys(targets: dict, weights: dict, importance: dict, keys, ridge=1e-9) -> dict:
    """targets {pose: (N,3)}, weights {pose: {key: w}} -> {key: (N,3)} minimising the weighted squared mismatch over the poses"""
    poses = list(targets)
    A = np.array([[float(weights[p].get(k, 0.0)) for k in keys] for p in poses])
    g = np.array([float(importance.get(p, 1.0)) for p in poses])
    M = A.T @ (g[:, None] * A) + ridge * np.eye(len(keys))
    D = np.stack([targets[p] for p in poses])                       # (P, N, 3)
    rhs = np.einsum("pk,p,pni->kni", A, g, D)
    sol = np.linalg.solve(M, rhs.reshape(len(keys), -1)).reshape(len(keys), *D.shape[1:])
    return {k: sol[i] for i, k in enumerate(keys)}


def run(spec: dict) -> dict:
    from tools.phase import unity_pose_dump_to_npz as UP
    g = np.load(spec["garment_npz"])
    dd = np.load(spec["poses_npz"])
    source = UP.require_unity_poses(dd, bool(spec.get("allow_offline_poses")), "piece_drape_fit")
    names = [str(x) for x in g["bone_names"]]
    bn = [str(x) for x in dd["bone_names"]]
    mats = dd["mats"][:, [bn.index(n) for n in names]]
    pn = [str(x) for x in dd["pose_names"]]
    V0, F = g["V"].astype(float), g["F"]
    piece, host = g["own:" + spec["piece_toggle"]].astype(bool), g["own:" + spec["host_toggle"]].astype(bool)
    W = g["W"].astype(float).copy()
    W[piece] = 0.0
    W[piece, names.index(spec["rigid_bone"])] = 1.0
    corr = {k[5:]: g[k].astype(float) for k in g.files if k.startswith("corr:")}
    for k in corr:
        corr[k][piece] = 0.0
    targets, weights, imp, info = {}, {}, {}, {}
    for o in spec["poses"]:
        p = o["pose"]
        hd = sum(float(v) * corr[n if n in corr else "Corr_" + n] for n, v in o["host_weights"].items())
        i = pn.index(p)
        targets[p], info[p] = PD.drape(V0, F, W, mats[i], hd, piece, host, dd["BV"][i].astype(float), dd["BF"], **spec.get("swing", {}))
        weights[p], imp[p] = o["key_weights"], o.get("importance", 1.0)
    keys = list(spec["keys"])
    sol = solve_keys(targets, weights, imp, keys)
    resid = {}
    for p in targets:
        got = sum(float(weights[p].get(k, 0.0)) * sol[k] for k in keys)
        r = np.linalg.norm(got - targets[p], axis=1)
        resid[p] = {"max_mm": round(float(r.max()) * 1000, 1), "mean_mm": round(float(r[piece].mean()) * 1000, 1), "rho_m": info[p].get("rho_m"), "clears_at_target": info[p].get("clears"), "inside_fraction_at_target": round(float(info[p].get("inside_fraction_after", 0)), 4)}
    np.savez(spec["out_npz"], **{k: v.astype(np.float32) for k, v in sol.items()})
    rep = {"pose_source": source, "keys": {k: {"max_mm": round(float(np.linalg.norm(v, axis=1).max()) * 1000, 1)} for k, v in sol.items()}, "pose_residual": resid}
    Path(spec["report"]).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))), indent=1))
