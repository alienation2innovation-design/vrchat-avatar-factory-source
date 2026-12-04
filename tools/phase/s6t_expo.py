"""Render the six flat-ID exposure views of a fitted piece (Blender, read-only) next to its npz: python -m tools.phase.s6t_expo <piece_dir> [piece].  Writes <piece_dir>/exposure/<view>_id.png; s6t_checks --id-dir reads them."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tools.phase import s6t_run as T

RB = Path(__file__).resolve().parents[2] / "tools" / "phase" / "s6_exposure_render.py"
BODY = "C:/s/z1/lod-z2.npz"
BLENDER = r"C:\Tools\Blender\4.5.12\blender.exe"
VIEWS = (("front", [0, -1, 0]), ("back", [0, 1, 0]), ("left", [1, 0, 0]), ("right", [-1, 0, 0]), ("threeq_b", [0.7, 0.7, 0.25]), ("threeq_f", [-0.7, -0.7, 0.25]))


def render(piece_dir, piece="trousers"):
    from factory.avatar import blender_lock as BL
    d = Path(piece_dir)
    out = d / "exposure"
    out.mkdir(exist_ok=True)
    mask = out / "tail_mask.npy"
    np.save(mask, np.asarray(T.body_parts()["tail"], bool))
    spec = {"out": str(out), "res": [2000, 2000], "body": BODY, "tail_mask": str(mask), "pieces": [str(d / (piece + ".npz"))],
            "views": [{"name": n, "target": [0, 0.05, 0.6], "dir": v, "dist": 6, "ortho_scale": 1.5} for n, v in VIEWS]}
    (out / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    with open(out / "log.txt", "w") as f:
        r = BL.run_registered([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(RB), "--", str(out / "spec.json")], label="s6t_expo", wait=True, stdout=f, stderr=subprocess.STDOUT, text=True)
    if r.returncode == 0:                                         # candidate-bound render identity: what was rendered, from which bytes, in which mode
        sha = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()
        ident = {"schema": "af-render-identity/1", "renderer": "BLENDER_WORKBENCH flat-ID (read-only)", "mode": "DIAGNOSTIC_ID_EXPOSURE", "piece": piece, "piece_npz_sha256": sha(d / (piece + ".npz")), "body_npz_sha256": sha(BODY),
                 "tail_mask_sha256": sha(mask), "views": {n: {"sha256": sha(out / ("%s_id.png" % n)), "dir": v, "res": spec["res"]} for n, v in VIEWS}}
        (out / "identity.json").write_text(json.dumps(ident, indent=1), encoding="utf-8", newline="\n")
    return r.returncode, out


if __name__ == "__main__":
    rc, out = render(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "trousers")
    print("exit", rc, out)
