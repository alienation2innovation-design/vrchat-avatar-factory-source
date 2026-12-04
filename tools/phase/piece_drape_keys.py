"""Host-side: corrective rows that swing a hanging piece clear of the host at the measured poses (see piece_drape.py).  Writes an npz of {key name: (N, 3) rest-space displacement}, non-zero only on the piece.

    python -m tools.phase.piece_drape_keys <spec.json>
spec = {garment_npz (tools/phase/garment_dump.py), poses_npz (per-pose bone matrices, posed body: 'mats', 'pose_names', 'bone_names', 'BV', 'BF'), out_npz, report, piece_toggle, host_toggle, rigid_bone,
        keys: [{key, pose, weights: {host corrective key: weight}, minus_pose (optional), scale}]}
Each key's rows are  scale * (D[pose] - D[minus_pose])  where D[pose] is the swing displacement computed with the host's correctives at that pose's weights.  The product declares which of its correctives carry the piece."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.phase import piece_drape as PD  # noqa: E402


def run(spec):
    g = np.load(spec["garment_npz"]); dd = np.load(spec["poses_npz"])
    from tools.phase import unity_pose_dump_to_npz as UP
    pose_source = UP.require_unity_poses(dd, bool(spec.get("allow_offline_poses")), "piece_drape_keys")
    names = [str(x) for x in g["bone_names"]]
    bn = [str(x) for x in dd["bone_names"]]
    mats = dd["mats"][:, [bn.index(n) for n in names]]
    pn = [str(x) for x in dd["pose_names"]]
    V0, F = g["V"].astype(float), g["F"]
    piece, host = g["own:" + spec["piece_toggle"]], g["own:" + spec["host_toggle"]]
    W = g["W"].astype(float).copy()
    W[piece] = 0.0
    W[piece, names.index(spec["rigid_bone"])] = 1.0                     # the piece hangs from this body part and is skinned rigidly to it
    corr = {k[5:]: g[k].astype(float) for k in g.files if k.startswith("corr:")}
    for k in corr:
        corr[k][piece] = 0.0                                            # baseline = skinning + the HOST's correctives only
    D, info = {}, {}
    need = {k["pose"] for k in spec["keys"]} | {k["minus_pose"] for k in spec["keys"] if k.get("minus_pose")}
    weights_of = {k["pose"]: k["weights"] for k in spec["keys"]}
    for pose in sorted(need):
        w = weights_of.get(pose) or next(k["weights"] for k in spec["keys"] if k.get("minus_pose") == pose)
        hd = sum(float(v) * corr[n if n in corr else "Corr_" + n] for n, v in w.items())
        i = pn.index(pose)
        D[pose], info[pose] = PD.drape(V0, F, W, mats[i], hd, piece, host, dd["BV"][i].astype(float), dd["BF"], **spec.get("swing", {}))
    out = {}
    for k in spec["keys"]:
        rows = D[k["pose"]] - (D[k["minus_pose"]] if k.get("minus_pose") else 0.0)
        out[k["key"]] = (float(k.get("scale", 1.0)) * rows).astype(np.float32)
    np.savez(spec["out_npz"], **out)
    rep = {"pose_source": pose_source, "poses": info, "keys": {n: {"moved": int((np.linalg.norm(v, axis=1) > 1e-7).sum()), "max_mm": round(float(np.linalg.norm(v, axis=1).max() * 1000), 1)} for n, v in out.items()}}
    Path(spec["report"]).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))["poses"]))
