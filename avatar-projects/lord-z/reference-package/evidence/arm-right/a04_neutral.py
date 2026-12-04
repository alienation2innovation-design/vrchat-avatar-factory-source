import json, sys
import numpy as np
from PIL import Image, ImageDraw
import arm_common as C
TAG = sys.argv[1]
Z = np.load(C.OUT / ("design_%s.npz" % TAG), allow_pickle=True)
_, T, _, _ = C.load()
D = json.loads((C.OUT / ("design_%s.json" % TAG)).read_text())
VF = C.VF
for side in ("Left", "Right"):
    sg = 1.0 if side == "Left" else -1.0
    fd = Z["%s_fd" % side]; Je, Jw = Z["%s_new_LowerArm" % side], Z["%s_new_Hand" % side]
    keep = (sg * Z["V_old"][:, 0] > 0.15)
    Tk = T[keep[T].all(1)]
    centre = Je + fd * 0.21
    rows = []
    for view in VF.VIEWS:
        ims = []
        for tag, V in (("CURRENT z4m", Z["V_old"]), ("CANDIDATE %s (NOT APPLIED)" % TAG, Z["V_new"])):
            im = C.render(V, Tk, view, side.lower(), centre, 230, 430, axis=fd, up=-fd, px_per_mm=2.0)
            d = ImageDraw.Draw(im); d.text((6, 6), "%s | %s forearm, wrist and hand | %s view | neutral, clay, OFFLINE render" % (tag, side.lower(), view), fill=(255, 255, 120))
            r, u, c = VF.screen_basis(VF.to_camera(view, side.lower(), fd), up=-fd)
            z0, z1 = D["sides"][side]["surface"]["transition_zone_mm_from_elbow_centre"]
            for label, s_mm in (("elbow joint (new)", 0.0), ("zone starts", z0 - (10 if side == "Left" else 0)), ("zone ends", z1 - (10 if side == "Left" else 0)), ("wrist joint (new)", float(np.linalg.norm(Jw - Je)) * 1000)):
                p = Je + fd * s_mm / 1000
                y = -((p - centre) @ u) * 1000 * 2.0 + im.height / 2
                d.line([(im.width - 120, y), (im.width - 108, y)], fill=(255, 255, 90), width=2); d.text((im.width - 104, y - 6), label, fill=(255, 255, 90))
            ims.append(im)
        row = Image.new("RGB", (ims[0].width * 2 + 6, ims[0].height), (0, 0, 0)); row.paste(ims[0], (0, 0)); row.paste(ims[1], (ims[0].width + 6, 0)); rows.append(row)
    sheet = Image.new("RGB", (rows[0].width * 2 + 6, rows[0].height * 2 + 6), (0, 0, 0))
    for k, r_ in enumerate(rows):
        sheet.paste(r_, ((k % 2) * (rows[0].width + 6), (k // 2) * (rows[0].height + 6)))
    sheet.save(C.OUT / ("neutral_%s_%s.png" % (TAG, side.lower())))
print("done")
