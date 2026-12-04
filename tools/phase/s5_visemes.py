"""S5: the 15 Oculus viseme shape keys as displacement fields on the real body (numpy only; the Blender writer is s5_visemes_blender.py).

THE MOUTH IS SEALED in this body (a groove at the mouth line, no oral cavity), so the keys move the JAW and the LIPS; they cannot open a mouth.  Each viseme is a mix of five primitives (jaw drop, lip pucker, lip spread,
upper-lip raise, corner raise), each a smooth displacement field around the mouth line, with maximum amplitudes chosen so no key can fold the surface (checked: 0 self-crossings at full weight in the tests / reports).

    primitives(V, mouth) -> {name: (N,3) displacement at weight 1}
    viseme_delta(V, mouth, name)
"""
from __future__ import annotations

import numpy as np

# mouth landmarks (master frame, m): the mouth line z, the corner half-width x, the centre y of the lips, the jaw hinge (below and behind the ear base)
MOUTH = {"z": 1.5115, "corner_x": 0.0292, "front_y": -0.126, "hinge": (0.0, 0.0, 1.55)}

#: viseme -> (jaw, pucker, spread, upper_raise, corner_raise)
VISEMES = {
    "sil": (0.00, 0.00, 0.00, 0.00, 0.00),
    "PP": (0.03, 0.00, 0.00, 0.00, 0.00),
    "FF": (0.10, 0.00, 0.10, 0.30, 0.00),
    "TH": (0.20, 0.00, 0.10, 0.10, 0.00),
    "DD": (0.25, 0.00, 0.15, 0.10, 0.00),
    "kk": (0.30, 0.00, 0.10, 0.00, 0.00),
    "CH": (0.20, 0.40, 0.00, 0.00, 0.00),
    "SS": (0.12, 0.00, 0.40, 0.00, 0.10),
    "nn": (0.15, 0.00, 0.10, 0.00, 0.00),
    "RR": (0.20, 0.30, 0.00, 0.00, 0.00),
    "aa": (1.00, 0.00, 0.10, 0.20, 0.00),
    "E": (0.50, 0.00, 0.70, 0.10, 0.20),
    "ih": (0.35, 0.00, 0.50, 0.00, 0.10),
    "oh": (0.70, 0.60, 0.00, 0.00, 0.00),
    "ou": (0.35, 1.00, 0.00, 0.00, 0.00),
}
ORDER = ("sil", "PP", "FF", "TH", "DD", "kk", "CH", "SS", "nn", "RR", "aa", "E", "ih", "oh", "ou")
AMP = {"jaw": 0.012, "pucker": 0.006, "spread": 0.005, "upper": 0.004, "corner": 0.004}      # metres at weight 1


def smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def face_mask(V, mouth=MOUTH):
    """G5: masked to the MOUTH region (half-width 36 mm: the cheeks and muzzle sides stay still; the first version used 60 mm and lifted lumps on the cheeks).  1 on the front of the head near the mouth, falling to 0 over 25 mm outward; nothing behind y = -0.07 (the back of the jaw / throat is not touched)."""
    d = np.sqrt(((V[:, 0]) / 0.036) ** 2 + ((V[:, 2] - mouth["z"]) / 0.050) ** 2)
    front = smooth((-0.07 - V[:, 1]) / 0.03)
    head = smooth((V[:, 2] - 1.46) / 0.02) * smooth((1.60 - V[:, 2]) / 0.02)          # only the head/chin band, never the chest
    return smooth(1.0 - d) * front * head


def primitives(V, mouth=MOUTH):
    V = np.asarray(V, float)
    m = face_mask(V, mouth)
    dz = V[:, 2] - mouth["z"]
    below = smooth(-dz / 0.008)                                      # lower lip and chin move with the jaw
    above = smooth(dz / 0.008)
    x = V[:, 0]
    out = {}
    jaw = np.zeros_like(V)
    jaw[:, 2] = -AMP["jaw"] * m * below * smooth((0.036 - np.abs(x)) / 0.022)
    jaw[:, 1] = +0.35 * AMP["jaw"] * m * below                       # the chin also rotates back a little
    out["jaw"] = jaw
    near_mouth = m * smooth(1.0 - np.abs(dz) / 0.012)                # the lips themselves
    pk = np.zeros_like(V)
    pk[:, 0] = -np.sign(x) * AMP["pucker"] * near_mouth * smooth(np.abs(x) / 0.012)
    pk[:, 1] = -0.5 * AMP["pucker"] * near_mouth
    out["pucker"] = pk
    sp_ = np.zeros_like(V)
    sp_[:, 0] = np.sign(x) * AMP["spread"] * near_mouth * smooth(np.abs(x) / 0.012)
    sp_[:, 1] = +0.3 * AMP["spread"] * near_mouth
    out["spread"] = sp_
    up = np.zeros_like(V)
    up[:, 2] = AMP["upper"] * m * above * smooth(1.0 - dz / 0.010) * smooth((0.030 - np.abs(x)) / 0.020)
    out["upper"] = up
    cr = np.zeros_like(V)
    cr[:, 2] = AMP["corner"] * m * smooth(1.0 - np.abs(np.abs(x) - mouth["corner_x"]) / 0.010) * smooth(1.0 - np.abs(dz) / 0.010)
    out["corner"] = cr
    return out


def viseme_delta(V, name, mouth=MOUTH, prim=None):
    prim = prim or primitives(V, mouth)
    jaw, pk, sp_, up, cr = VISEMES[name]
    return jaw * prim["jaw"] + pk * prim["pucker"] + sp_ * prim["spread"] + up * prim["upper"] + cr * prim["corner"]
