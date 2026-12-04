"""Offline deformation comparison of wrist hinge placements (software skinning preview; author's working evidence): python -B a06_wristcmp.py <tagA> <tagB> [Left|Right]"""
import sys
import numpy as np
from PIL import Image, ImageDraw
import arm_common as C
import importlib
tA, tB = sys.argv[1], sys.argv[2]
side = sys.argv[3] if len(sys.argv) > 3 else "Left"
sys.argv = [sys.argv[0], tA, side]
VF = C.VF
unit = lambda v: v / np.linalg.norm(v)
def rot(axis, deg):
    a = unit(axis); t = np.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
PA = np.load(C.OUT.parent / "session" / "candidate" / "parent_arrays.npz", allow_pickle=True)
T = PA["body_tri"].astype(int)
rows = []
for wr in (50, -50):
    ims = []
    for tag in (tA, tB):
        Z = np.load(C.OUT / ("design_%s.npz" % tag), allow_pickle=True)
        names = [str(n) for n in Z["names"]]; ix = {n: i for i, n in enumerate(names)}
        V, W = Z["V_new"], Z["W_new"].astype(float)
        fd = Z["%s_fd" % side]; Jw = Z["%s_new_Hand" % side]; Je = Z["%s_new_LowerArm" % side]
        cen = lambda n: (Z["V_old"] * Z["W_old"][:, ix[side + n]][:, None]).sum(0) / Z["W_old"][:, ix[side + n]].sum()
        wide = cen("IndexProximal") - cen("LittleProximal"); wide = unit(wide - fd * (wide @ fd))
        dig = [i for n, i in ix.items() if n.startswith(side) and any(k in n for k in ("Thumb", "Index", "Middle", "Ring", "Little"))]
        w_ha = W[:, ix[side + "Hand"]] + W[:, dig].sum(1)
        R = rot(wide, wr)
        X = V + ((V - Jw) @ R.T + Jw - V) * w_ha[:, None]
        sg = 1.0 if side == "Left" else -1.0
        keep = sg * V[:, 0] > 0.25
        Tk = T[keep[T].all(1)]
        centre = Je + fd * 0.27
        for view in ("lateral", "front"):
            im = C.render(X, Tk, view, side.lower(), centre, 200, 300, axis=fd, up=-fd, px_per_mm=2.2)
            d = ImageDraw.Draw(im); d.text((6, 6), "design %s | %s | wrist %+d | %s | hinge at %.0f mm from the elbow" % (tag, side, wr, view, float(np.linalg.norm(Jw - Je)) * 1000), fill=(255, 255, 120))
            r_, u_, c_ = VF.screen_basis(VF.to_camera(view, side.lower(), fd), up=-fd)
            y = -((Jw - centre) @ u_) * 1000 * 2.2 + im.height / 2
            d.line([(0, y), (14, y)], fill=(255, 90, 90), width=2)
            ims.append(im)
    row = Image.new("RGB", (sum(i.width for i in ims) + 18, ims[0].height), (0, 0, 0)); x = 0
    for im in ims:
        row.paste(im, (x, 0)); x += im.width + 6
    rows.append(row)
sheet = Image.new("RGB", (rows[0].width, rows[0].height * 2 + 6), (0, 0, 0)); sheet.paste(rows[0], (0, 0)); sheet.paste(rows[1], (0, rows[0].height + 6))
sheet.save(C.OUT / ("wristcmp_%s_%s_%s.png" % (tA, tB, side.lower())))
print("ok")
