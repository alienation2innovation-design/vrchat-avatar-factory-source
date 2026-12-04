"""Y1 host harness: run arm_weights_v2.apply on a dumped body (tools/phase/y1_dump.py npz) + the region-gated heat baseline (s4_rig `gated_npz`) + the joints json, entirely outside Blender.

    python -m tools.phase.y1_host <dump.npz> <gated.npz> <joints.json> <out.npz> [json params]
Writes out.npz {W (n,nb), names}; prints the zone report.  Used for design iteration and by the tests' realistic fixture check.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from tools.phase import arm_weights_v2 as AW


def bone_ends_from_joints(J):
    jt = {k: np.array(v, float) for k, v in J["joints"].items()}
    ends = {}
    for side in ("Left", "Right"):
        ends[side + "Shoulder"] = (jt[side + "Shoulder"], jt[side + "UpperArm"])
        ends[side + "UpperArm"] = (jt[side + "UpperArm"], jt[side + "LowerArm"])
        ends[side + "LowerArm"] = (jt[side + "LowerArm"], jt[side + "Hand"])
        ends[side + "Hand"] = (jt[side + "Hand"], jt[side + "Hand"] + np.array([0, 0, -0.05]))
    return ends


def load(dump_npz, gated_npz, joints_json):
    d = np.load(dump_npz)
    g = np.load(gated_npz)
    parts = [str(x) for x in d["parts"]]
    pov = [set(parts[k] for k in np.flatnonzero(row)) for row in d["part_mask"]]
    J = json.load(open(joints_json))
    return d["V"], d["F"], pov, [str(x) for x in g["names"]], bone_ends_from_joints(J), g["gated"]


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    V, F, pov, names, ends, gated = load(*argv[:3])
    params = json.loads(argv[4]) if len(argv) > 4 else {}
    W, rep = AW.apply(V, F, pov, names, ends, gated, **params)
    np.savez(argv[3], W=W, names=np.array(names))
    print(json.dumps(rep["sides"], indent=1))
    return W, rep


if __name__ == "__main__":
    main()
