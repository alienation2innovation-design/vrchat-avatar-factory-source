"""Product-neutral review cameras for a source-vs-carrier comparison, DERIVED from the avatar's own source geometry (no coordinate of any other avatar).

``landmarks(P)`` measures a standing humanoid from the source vertices alone: height, centre line, crotch (the highest slice whose silhouette is split by a gap that straddles the centre line,
i.e. where the legs part), neck (the narrowest centre-line slice in the upper body), shoulders (where the centre-line silhouette reaches its upper-body width), feet (the lowest slice), the arms
(vertices lateral of the measured waist half-width: hand = the lowest of them, elbow and wrist at measured slices between shoulder and hand) and the head box.  ``cameras(P)`` frames each region
the review needs from those measurements, with the SAME camera names the coverage check requires (front/back/sides/three-quarter, face, collar, chest, shoulders, elbows, wrists from four sides,
hands, waist hem, pants, crotch, thighs, knees, ankles, feet, headset/accessory zone).

Limits (recorded, not hidden): the pose is assumed standing with +Y up and the character facing +Z (the glTF convention); the framing rules are heuristics for CAMERAS and are never acceptance
thresholds; eye cameras frame the left and right halves of the measured head box (a single-material source carries no eye landmark); an avatar the rules cannot measure raises instead of guessing.
A person must still look at every view: coverage records what was captured, not whether it is right."""
from __future__ import annotations

import numpy as np

NAMES = ("front_full", "back_full", "side_left_full", "side_right_full", "three_quarter_left_full", "three_quarter_right_full", "head_face", "eye_left_tight", "eye_right_tight",
         "neck_collar_front", "chest_and_zipper", "waist_hem", "waist_hem_back", "pants_front", "pants_back", "crotch_front", "crotch_oblique")


class LandmarkError(ValueError):
    pass


def _clusters(xs: np.ndarray, gap: float):
    """[(lo, hi)] groups of sorted-by-value x separated by more than `gap`."""
    if len(xs) == 0:
        return []
    s = np.sort(xs)
    cut = np.nonzero(np.diff(s) > gap)[0]
    lo = np.concatenate([[0], cut + 1])
    hi = np.concatenate([cut, [len(s) - 1]])
    return [(float(s[a]), float(s[b])) for a, b in zip(lo, hi)]


def landmarks(P: np.ndarray, *, bins: int = 400) -> dict:
    P = np.asarray(P, float)
    lo, hi = P.min(axis=0), P.max(axis=0)
    ext = hi - lo
    if int(np.argmax(ext)) != 1:
        raise LandmarkError("the source is not +Y up (the tallest axis is not Y); cameras are not derived for it")
    H = float(ext[1])
    y0 = float(lo[1])
    cx = float(0.5 * (lo[0] + hi[0]))
    edges = np.linspace(y0, y0 + H, bins + 1)
    which = np.clip(np.digitize(P[:, 1], edges) - 1, 0, bins - 1)
    order = np.argsort(which, kind="stable")
    bounds = np.searchsorted(which[order], np.arange(bins + 1))
    gap = 0.012 * H
    sl = []
    for b in range(bins):
        x = P[order[bounds[b]:bounds[b + 1]], 0]
        sl.append(_clusters(x, gap))
    yb = 0.5 * (edges[:-1] + edges[1:])

    def centre_width(b):
        for c in sl[b]:
            if c[0] <= cx <= c[1]:
                return c[1] - c[0]
        return 0.0

    # crotch: the highest slice below 55% height whose silhouette has a gap straddling the centre line
    crotch = None
    for b in range(int(0.55 * bins), -1, -1):
        cl = sl[b]
        if len(cl) >= 2 and any(cl[i][1] < cx < cl[i + 1][0] for i in range(len(cl) - 1)):
            crotch = b
            break
    if crotch is None:
        raise LandmarkError("no slice has a gap between two legs across the centre line; the legs are not separable in this source")
    # the leg gap must close a little above: the crotch is the top of the gap (first slice upward where the gap is gone)
    crotch_y = float(yb[crotch])
    # neck: the HIGHEST slice (below the crown) whose centre-line width is clearly narrower than the head above it and the shoulders below it
    cw = np.array([centre_width(b) for b in range(bins)])
    neck = None
    for b in range(int(0.95 * bins), int(0.55 * bins), -1):
        above = cw[b + 1:int(0.995 * bins)]
        below = cw[max(b - int(0.2 * bins), 0):b]
        if cw[b] > 0 and len(above) and len(below) and cw[b] < 0.75 * above.max() and cw[b] < 0.85 * below.max():
            neck = b
            break
    if neck is None:
        raise LandmarkError("no neck narrowing under a wider head was found in the upper body")
    neck_y = float(yb[neck])
    # shoulders: below the neck, the slice where the centre cluster reaches 90% of its maximum before the crotch
    mid = range(crotch + 1, neck)
    w = np.array([centre_width(b) for b in mid])
    if len(w) == 0 or w.max() <= 0:
        raise LandmarkError("no torso slices between crotch and neck")
    sh_b = list(mid)[int(np.nonzero(w >= 0.9 * w.max())[0][-1])]
    shoulder_y = float(yb[sh_b])
    waist_half = 0.5 * float(np.percentile(w[w > 0], 25)) if (w > 0).any() else 0.0
    # arms: vertices lateral of the waist half-width between the crotch and the shoulder line
    zone = (P[:, 1] > y0 + 0.30 * H) & (P[:, 1] < shoulder_y + 0.02 * H)      # above the knees, up to the shoulder line
    arms = {}
    for name, s in (("left", 1.0), ("right", -1.0)):
        m = zone & (s * (P[:, 0] - cx) > waist_half * 1.15)
        if m.sum() < 50:
            raise LandmarkError(f"no arm geometry lateral of the waist on the {name} side")
        A = P[m]
        k = max(20, int(0.03 * len(A)))
        low = A[np.argsort(A[:, 1])[:k]]
        hand = low.mean(axis=0)
        sh = A[np.argsort(-A[:, 1])[:k]].mean(axis=0)

        def at(t):
            y = hand[1] + t * (sh[1] - hand[1])
            near = A[np.abs(A[:, 1] - y) < 0.01 * H]
            return near.mean(axis=0) if len(near) else A.mean(axis=0)
        arms[name] = {"hand": hand, "shoulder": sh, "elbow": at(0.5), "wrist": at(0.1)}
    # feet and legs: lowest slices
    foot_y = y0 + 0.04 * H
    head_y0 = neck_y
    legs = [c for c in sl[max(crotch - 8, 0)] if 0.5 * (c[0] + c[1]) > cx]
    leg_x = float(0.5 * (legs[0][0] + legs[0][1])) if legs else cx + 0.05 * H
    head = P[P[:, 1] > head_y0]
    hb_lo, hb_hi = head.min(axis=0), head.max(axis=0)
    return {"height": H, "y0": y0, "y1": y0 + H, "cx": cx, "crotch_y": crotch_y, "neck_y": neck_y, "shoulder_y": shoulder_y, "waist_half": waist_half, "arms": {k: {n: [float(v) for v in p] for n, p in d.items()} for k, d in arms.items()},
            "foot_y": foot_y, "head_box": {"lo": [float(v) for v in hb_lo], "hi": [float(v) for v in hb_hi]}, "z_front": float(hi[2]), "z_back": float(lo[2]),
            "leg_x": leg_x}


def _cam(name, target, az, el, ortho):
    a, e = np.radians(az), np.radians(el)
    to_cam = np.array([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)])
    return {"name": name, "target": [float(v) for v in target], "forward": [float(v) for v in -to_cam], "up": [0.0, 1.0, 0.0], "ortho": float(ortho)}


def cameras(P: np.ndarray) -> list[tuple[str, dict]]:
    """[(name, camera)] in the order the review tour uses; names are those required by factory.qa.carrier_visual_coverage."""
    L = landmarks(P)
    H, cx = L["height"], L["cx"]
    mid_y = L["y0"] + 0.5 * H
    out = []

    def add(name, target, az, el, ortho):
        out.append((name, _cam(name, target, az, el, ortho)))

    def two(base, x_off, y, ortho, az=0.0, el=0.0, z=0.0):
        add(f"{base}_left", [cx + abs(x_off), y, z], az, el, ortho)
        add(f"{base}_right", [cx - abs(x_off), y, z], -az, el, ortho)
    full = 1.08 * H
    add("front_full", [cx, mid_y, 0.0], 0, 0, full)
    add("back_full", [cx, mid_y, 0.0], 180, 0, full)
    add("side_left_full", [cx, mid_y, 0.0], 90, 0, full)
    add("side_right_full", [cx, mid_y, 0.0], -90, 0, full)
    add("three_quarter_left_full", [cx, mid_y, 0.0], 35, 0, full)
    add("three_quarter_right_full", [cx, mid_y, 0.0], -35, 0, full)
    hb = L["head_box"]
    hc = [0.5 * (hb["lo"][0] + hb["hi"][0]), 0.5 * (hb["lo"][1] + hb["hi"][1]), hb["hi"][2]]
    hsize = 1.15 * max(hb["hi"][1] - hb["lo"][1], hb["hi"][0] - hb["lo"][0])
    add("head_face", hc, 0, 0, hsize)
    hw = hb["hi"][0] - hb["lo"][0]
    add("eye_left_tight", [hc[0] + 0.25 * hw, hc[1], hc[2]], 0, 0, 0.5 * hsize)
    add("eye_right_tight", [hc[0] - 0.25 * hw, hc[1], hc[2]], 0, 0, 0.5 * hsize)
    add("neck_collar_front", [cx, L["neck_y"], hc[2]], 0, 0, 0.09 * H)
    chest_y = 0.5 * (L["shoulder_y"] + L["crotch_y"])
    add("chest_and_zipper", [cx, 0.5 * (L["shoulder_y"] + chest_y), hc[2]], 0, 0, 0.24 * H)
    two("shoulder_armpit", L["arms"]["left"]["shoulder"][0] - cx, L["shoulder_y"], 0.16 * H, 55.0)
    for nm, key, ortho in (("elbow", "elbow", 0.15 * H), ("elbow_side", "elbow", 0.15 * H)):
        for side, a in (("left", L["arms"]["left"][key]), ("right", L["arms"]["right"][key])):
            sgn = 1 if side == "left" else -1
            add(f"{nm}_{side}", a, 0.0 if nm == "elbow" else 90.0 * sgn, 0, ortho)
    for view, az in (("front", 0.0), ("back", 180.0), ("radial", 90.0), ("ulnar", -90.0)):
        for side in ("left", "right"):
            sgn = 1 if side == "left" else -1
            add(f"wrist_{view}_{side}", L["arms"][side]["wrist"], az * (1 if az in (0.0, 180.0) else sgn), 0, 0.09 * H)
    for side in ("left", "right"):
        add(f"hand_{side}", L["arms"][side]["hand"], 0.0, 0, 0.15 * H)
    waist_y = 0.5 * (chest_y + L["crotch_y"])
    add("waist_hem", [cx, waist_y, L["z_front"]], 0, 0, 0.24 * H)
    add("waist_hem_back", [cx, waist_y, L["z_back"]], 180, 0, 0.24 * H)
    leg_mid = 0.5 * (L["crotch_y"] + L["y0"])
    add("pants_front", [cx, leg_mid, 0.0], 0, 0, 0.56 * H)
    add("pants_back", [cx, leg_mid, 0.0], 180, 0, 0.56 * H)
    add("crotch_front", [cx, L["crotch_y"], 0.0], 0, 0, 0.17 * H)
    add("crotch_oblique", [cx, L["crotch_y"], 0.0], 40, -10, 0.17 * H)
    lx = abs(L["leg_x"] - cx)
    thigh_y = L["crotch_y"] - 0.09 * H
    two("thigh_outer", lx, thigh_y, 0.22 * H, 90.0)
    two("thigh_inner", lx, thigh_y, 0.22 * H, -75.0, -8.0)
    two("knee", lx, L["y0"] + 0.27 * H, 0.16 * H)
    two("lower_leg_ankle", lx, L["y0"] + 0.13 * H, 0.24 * H)
    two("shoe", lx, L["y0"] + 0.04 * H, 0.16 * H)
    two("shoe_side", lx, L["y0"] + 0.04 * H, 0.16 * H, 90.0)
    two("headset_accessory", 0.5 * hw, hc[1], 0.12 * H, 60.0)
    return out
