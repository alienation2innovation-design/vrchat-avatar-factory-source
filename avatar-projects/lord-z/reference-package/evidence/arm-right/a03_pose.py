"""Offline posed preview (linear blend skinning in numpy; NOT Blender, NOT Unity): the unchanged z4m (its joints, its weights) beside the arm candidate design (moved joints,
re-centred weights, wrist profile) in the SAME anatomical poses and the same checked views.  A software preview for the author; it is not the motion proof.
Usage: python -B a03_pose.py <tag> [Left|Right]"""
import sys

import numpy as np
from PIL import Image, ImageDraw

import arm_common as C

TAG = sys.argv[1] if len(sys.argv) > 1 else "a1"
SIDES = [sys.argv[2]] if len(sys.argv) > 2 else ["Left", "Right"]
Z = np.load(C.OUT / ("design_%s.npz" % TAG), allow_pickle=True)
names = [str(n) for n in Z["names"]]
ix = {n: i for i, n in enumerate(names)}
_, T, _, _ = C.load()
VF = C.VF
unit = lambda v: v / np.linalg.norm(v)


def rot(axis, deg):
    a = unit(axis); t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def about(p, R):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p - R @ p
    return M


def pose(V, W, J, side, sh=None, el=0.0, twist=0.0, wr=0.0, ud=None, fd=None, wide=None):
    """sh = (axis, degrees) at the shoulder; el = elbow flexion; twist = forearm twist (half on the lower arm, half at the wrist, as the humanoid distributes it); wr = wrist flexion"""
    up, lo, ha = ix[side + "UpperArm"], ix[side + "LowerArm"], ix[side + "Hand"]
    dig = [i for n, i in ix.items() if n.startswith(side) and any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little"))]
    M_up = about(J["UpperArm"], rot(*sh)) if sh else np.eye(4)
    hinge = unit(np.cross(ud, fd))
    M_lo = M_up @ about(J["LowerArm"], rot(fd, twist / 2.0) @ rot(hinge, el))
    M_ha = M_lo @ about(J["Hand"], rot(fd, twist / 2.0) @ rot(wide, wr))
    Vh = np.concatenate([V, np.ones((len(V), 1))], 1)
    w_up, w_lo, w_ha = W[:, up], W[:, lo], W[:, ha] + W[:, dig].sum(1)
    rest = 1.0 - (w_up + w_lo + w_ha)
    out = (Vh @ M_up.T) * w_up[:, None] + (Vh @ M_lo.T) * w_lo[:, None] + (Vh @ M_ha.T) * w_ha[:, None] + Vh * rest[:, None]
    return out[:, :3]


POSES = [("neutral", {}, "front"), ("lateral raise 50", {"sh": ("abd", 50)}, "front"), ("lateral raise 90", {"sh": ("abd", 90)}, "front"), ("forward raise 70", {"sh": ("fwd", 70)}, "lateral"),
         ("elbow 60", {"el": 60}, "lateral"), ("elbow 110", {"el": 110}, "lateral"), ("wrist flex 50", {"wr": 50}, "lateral"), ("wrist extend 50", {"wr": -50}, "lateral"), ("forearm twist 80", {"twist": 80}, "front")]
for side in SIDES:
    ud, fd = Z["%s_ud" % side], Z["%s_fd" % side]
    sgn = 1.0 if side == "Left" else -1.0
    Jo = {k: Z["%s_old_%s" % (side, k)] for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")}
    Jn = {k: Z["%s_new_%s" % (side, k)] for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")}
    axes = {"abd": unit(np.cross(ud, VF.UP)), "fwd": unit(np.cross(ud, VF.FORWARD))}
    # wrist flexion axis: across the hand's width (index knuckle to little-finger knuckle), made perpendicular to the forearm
    cen = lambda n: (Z["V_old"] * Z["W_old"][:, ix[side + n]][:, None]).sum(0) / Z["W_old"][:, ix[side + n]].sum()
    wide = cen("IndexProximal") - cen("LittleProximal"); wide = unit(wide - fd * (wide @ fd))
    keep = (sgn * Z["V_old"][:, 0] > -0.02) & (Z["V_old"][:, 2] > 0.80)
    Tk = T[keep[T].all(1)]
    rows = []
    for label, kw, view in POSES:
        kw = dict(kw)
        if "sh" in kw:
            kw["sh"] = (axes[kw["sh"][0]], kw["sh"][1])
        ims = []
        for tag, V, W, J in (("CURRENT z4m (its joints and weights)", Z["V_old"], Z["W_old"], Jo), ("CANDIDATE %s (NOT APPLIED)" % TAG, Z["V_new"], Z["W_new"], Jn)):
            X = pose(V, W, J, side, ud=ud, fd=fd, wide=wide, **kw)
            centre = np.array([sgn * 0.33, 0.02, 1.22])
            im = C.render(X, Tk, view, side.lower(), centre, 620, 560, px_per_mm=1.1)
            d = ImageDraw.Draw(im); d.text((6, 6), "%s | %s arm | %s | %s view | OFFLINE skinning preview" % (tag, side.lower(), label, view), fill=(255, 255, 120))
            ims.append(im)
        row = Image.new("RGB", (ims[0].width * 2 + 6, ims[0].height), (0, 0, 0)); row.paste(ims[0], (0, 0)); row.paste(ims[1], (ims[0].width + 6, 0))
        rows.append(row)
        row.save(C.OUT / ("pose_%s_%s_%s.png" % (TAG, side.lower(), label.replace(" ", "_"))))
    for k in range(0, len(rows), 3):
        grp = rows[k:k + 3]
        sheet = Image.new("RGB", (grp[0].width, sum(r.height for r in grp) + 6 * (len(grp) - 1)), (0, 0, 0))
        y = 0
        for r in grp:
            sheet.paste(r, (0, y)); y += r.height + 6
        sheet.save(C.OUT / ("posesheet_%s_%s_%d.png" % (TAG, side.lower(), k // 3 + 1)))
print("done")
