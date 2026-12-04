"""Z2 re-proportioning warp: a measured re-split of an existing arm (not a sculpt): the surface is carried along the forearm axis and scaled about the wrist.

    python -m tools.phase.z2_warp <body.npz> <reference mesh> <out.npz> [--up y]

Per side the forearm axis is the chord from the VISIBLE elbow to the VISIBLE wrist (the landmarks of tools/phase/arm_proportions.py, measured on the same mesh).  For a vertex p:  t = (p - E).u (distance along the axis),
q = p - E - t u (the perpendicular offset).  The warp is  p' = E + f(t) u + g(t) q  with

    f(t) = t                       t <= 0           (the upper arm and everything proximal is untouched)
         = rho t                   0 < t <= l       (the forearm is shortened/lengthened to the reference length l' = rho l)
         = l' + k_a (t - l)        t > l            (the hand is scaled along the axis by k_a)
    g(t) = 1 -> g_w (wrist girth gain, smoothstep over the forearm from its belly to the wrist) -> k_r (palm/finger girth gain, smoothstep over `flare` after the wrist), k_r beyond.

The slope of f changes through a smoothstep window of +-`blend` around the wrist and the elbow so the surface has no crease; the topology and UVs are untouched (positions only).  Targets (l', k_a, k_r, g_w) come from the
arm_proportions table of the same body against the reference, never from a plate.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import arm_proportions as AP  # noqa: E402


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


class SideWarp:
    def __init__(self, E, W, l_new, k_a, k_r, g_w, belly_frac=0.86, flare=0.045, blend=0.020):
        self.E = np.asarray(E, float)
        d = np.asarray(W, float) - self.E
        self.l = float(np.linalg.norm(d))
        self.u = d / self.l
        self.l_new, self.k_a, self.k_r, self.g_w = float(l_new), float(k_a), float(k_r), float(g_w)
        self.rho = self.l_new / self.l
        self.belly = self.l * (1.0 - belly_frac)               # g starts to rise at this distance from the elbow
        self.flare, self.blend = flare, blend
        # f from its slope: integrate the smoothed slope on a fine grid (so f is C1)
        t = np.linspace(-0.5, self.l + 0.9, 20001)
        b = self.blend
        w_e = smoothstep((t - (-b)) / (2 * b))                  # 0 -> 1 across the elbow window: slope 1 -> rho
        w_w = smoothstep((t - (self.l - b)) / (2 * b))          # 0 -> 1 across the wrist window: slope rho -> k_a
        slope = 1.0 + (self.rho - 1.0) * w_e + (self.k_a - self.rho) * w_w
        f = np.concatenate([[0.0], np.cumsum(0.5 * (slope[1:] + slope[:-1]) * np.diff(t))])
        i0 = int(np.searchsorted(t, 0.0))
        self._t, self._f = t, f - f[i0]                         # f(0) = 0 (the elbow stays)

    def f(self, t):
        return np.interp(t, self._t, self._f, left=None, right=None) + np.where(t > self._t[-1], self.k_a * (t - self._t[-1]), 0.0) + np.where(t < self._t[0], t - self._t[0], 0.0)

    def g(self, t):
        up = smoothstep((t - self.belly) / max(1e-9, self.l - self.belly))
        g = 1.0 + (self.g_w - 1.0) * up
        hand = smoothstep((t - self.l) / self.flare)
        return g + (self.k_r - g) * hand

    def apply(self, P):
        P = np.asarray(P, float)
        r = P - self.E
        t = r @ self.u
        q = r - np.outer(t, self.u)
        return self.E + np.outer(self.f(t), self.u) + q * self.g(t)[:, None]


def targets(ship, ref, l_target=None):
    """(per side) l', k_a, k_r, g_w from the two arm_proportions tables and the chord measurements."""
    out = {}
    for side in ("Left", "Right"):
        a, b = ship[side], ref[side]
        out[side] = {"l_new": b["forearm_chord_mm"] / 1000.0 if l_target is None else l_target,
                     "k_a": b["hand_chord_mm"] / a["hand_chord_mm"],
                     "k_r": b["r_palm_mm"] / a["r_palm_mm"],
                     "g_w": b["r_wrist_mm"] / a["r_wrist_mm"]}
    return out


def build_warps(V, F, tgt):
    warps = {}
    for side in ("Left", "Right"):
        E, W = AP.joint_points(V, F, side)
        warps[side] = SideWarp(E, W, tgt[side]["l_new"], tgt[side]["k_a"], tgt[side]["k_r"], tgt[side]["g_w"])
    return warps


def warp_body(V, warps):
    out = V.copy()
    for side, w in warps.items():
        sx = 1.0 if side == "Left" else -1.0
        t = (V - w.E) @ w.u
        q = np.linalg.norm((V - w.E) - np.outer(t, w.u), axis=1)
        m = (sx * V[:, 0] > 0.20) & (t > -0.12) & (q < 0.16)     # the arm and hand only (legs/torso lie farther than 160 mm from the forearm axis); proximal of the elbow the warp is the identity
        out[m] = w.apply(V[m])
    return out


def warp_points(P, warps):
    """The same warp for isolated points (joints): a point carried by the first side warp whose arm region it lies in."""
    P = np.asarray(P, float).reshape(-1, 3)
    return warp_body(P, warps)


def warp_joints(J, warps):
    out = json.loads(json.dumps(J))
    for k, v in J["joints"].items():
        out["joints"][k] = [float(x) for x in warp_points(np.array(v), warps)[0]]
    for side, ch in J["fingers"].items():
        for f, pts in ch.items():
            out["fingers"][side][f] = [[float(x) for x in r] for r in warp_points(np.array(pts), warps)]
    return out


def symmetrise_arm_joints(J):
    """Paired arm/hand joints become the exact mean of the left joint and the mirrored right joint (the certify arm_symmetry gate asks for a 0.01 mm mirror; the mesh wrists differ by millimetres)."""
    mir = np.array([-1.0, 1.0, 1.0])
    for part in ("UpperArm", "LowerArm", "Hand", "Shoulder"):
        L, R = np.array(J["joints"]["Left" + part]), np.array(J["joints"]["Right" + part])
        m = 0.5 * (L + R * mir)
        J["joints"]["Left" + part] = [float(x) for x in m]
        J["joints"]["Right" + part] = [float(x) for x in m * mir]
    for f in J["fingers"]["Left"]:
        L, R = np.array(J["fingers"]["Left"][f]), np.array(J["fingers"]["Right"][f])
        m = 0.5 * (L + R * mir)
        J["fingers"]["Left"][f] = [[float(x) for x in r] for r in m]
        J["fingers"]["Right"][f] = [[float(x) for x in r] for r in m * mir]
    return J


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("body")
    ap.add_argument("reference")
    ap.add_argument("out")
    ap.add_argument("--up", default="y")
    ap.add_argument("--joints", default=None, help="joints json (tools/phase/ship_chain/joints-g1.json) to carry through the same warp")
    ap.add_argument("--joints-out", default=None)
    a = ap.parse_args(argv)
    V, F = AP.load(a.body, "z")
    Vr, Fr = AP.load(a.reference, a.up)
    ship, ref = AP.measure(V, F), AP.measure(Vr, Fr)
    tgt = targets(ship, ref)
    # symmetrise the forearm length target on the reference mean (the reference arms are symmetric)
    l = float(np.mean([tgt[s]["l_new"] for s in tgt]))
    for s in tgt:
        tgt[s]["l_new"] = l
    W = build_warps(V, F, tgt)
    V2 = warp_body(V, W)
    np.savez(a.out, V=V2, F=F)
    if a.joints:
        J2 = symmetrise_arm_joints(warp_joints(json.load(open(a.joints)), W))
        Path(a.joints_out).write_text(json.dumps(J2, indent=1), encoding="utf-8", newline=chr(10))
    json.dump({s: {"E": list(map(float, w.E)), "u": list(map(float, w.u)), "l": w.l, "l_new": w.l_new, "k_a": w.k_a, "k_r": w.k_r, "g_w": w.g_w} for s, w in W.items()}, open(str(a.out) + ".warp.json", "w"), indent=1)
    print(json.dumps({"targets": tgt, "max_move_mm": float(1000 * np.linalg.norm(V2 - V, axis=1).max())}, indent=1))


if __name__ == "__main__":
    main()
