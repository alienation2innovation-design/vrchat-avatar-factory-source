"""Y1 host: weight colour maps for tools/phase/weight_view.py.

    python -m tools.phase.y1_views <W.npz> <out_colors.npz>
Keys: dominant (categorical dominant bone), w_<bone> heat maps (blue 0 -> red 1) for the arm and shoulder bones, torso (Spine+Chest+UpperChest).
"""
from __future__ import annotations

import sys

import numpy as np

PALETTE = {"Spine": (0.35, 0.35, 0.8), "Chest": (0.2, 0.55, 0.95), "UpperChest": (0.1, 0.8, 0.9), "Neck": (0.6, 0.9, 0.6),
           "LeftShoulder": (1.0, 0.85, 0.1), "RightShoulder": (1.0, 0.85, 0.1), "LeftUpperArm": (0.9, 0.2, 0.2), "RightUpperArm": (0.9, 0.2, 0.2),
           "LeftLowerArm": (0.2, 0.8, 0.2), "RightLowerArm": (0.2, 0.8, 0.2), "LeftHand": (0.8, 0.3, 0.9), "RightHand": (0.8, 0.3, 0.9), "Hips": (0.5, 0.5, 0.5)}


def heat(x):
    x = np.clip(x, 0, 1)
    return np.stack([x, 1 - np.abs(2 * x - 1), 1 - x], 1)


def colors(W, names):
    names = list(names)
    out = {}
    dom = np.argmax(W, axis=1)
    out["dominant"] = np.array([PALETTE.get(names[k], (0.25, 0.25, 0.25)) for k in dom])
    for b in ("LeftUpperArm", "LeftLowerArm", "LeftShoulder", "LeftHand"):
        if b in names:
            out["w_" + b] = heat(W[:, names.index(b)])
    t = sum(W[:, names.index(b)] for b in ("Spine", "Chest", "UpperChest") if b in names)
    out["torso"] = heat(t)
    return out


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    d = np.load(argv[0])
    np.savez(argv[1], **colors(d["W"], d["names"]))


if __name__ == "__main__":
    main()
