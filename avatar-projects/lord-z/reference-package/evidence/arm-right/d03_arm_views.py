import json
import numpy as np
from PIL import Image, ImageDraw
import arm_common as C
V, T, W, names = C.load()
VF = C.VF
D = json.loads((C.OUT / "d02_connected_arm.json").read_text())
RIG = json.loads((C.DIAG / "setup.json").read_text())["rest_joints_m"]["z4m"]
PX = 2.0
for side in ("Left", "Right"):
    s = D["sides"][side]
    e = np.array(s["surface_elbow_centre_m"]); fd = np.array(s["forearm_shaft"]["dir"]); ud = np.array(s["upper_arm_shaft"]["dir"])
    sh = np.array(s["shoulder_region_midpoint_m (inferred 2026-11-12)"])
    wrist = e + fd * s["girth_minimum"]["s_from_elbow_mm"] / 1000
    axis = (wrist - sh)
    centre = (sh + e + fd * 0.40) / 2 + np.array([0, 0, -0.02])
    marks = [("surface shoulder centre (inferred)", sh, (90, 255, 120)), ("surface elbow centre", e, (90, 255, 120)), ("girth minimum (neck)", wrist, (90, 255, 120)),
             ("olecranon", np.array(s["olecranon_point_m"]), (120, 200, 255))]
    if side == "Left":
        marks += [("RIG upper-arm joint", np.array(RIG["LeftUpperArm"]), (255, 90, 90)), ("RIG elbow joint", np.array(RIG["LeftLowerArm"]), (255, 90, 90)), ("RIG wrist joint", np.array(RIG["LeftHand"]), (255, 90, 90))]
    ims = []
    for view in VF.VIEWS:
        c = VF.to_camera(view, side.lower(), axis)
        r, u, c = VF.screen_basis(c, up=-axis)
        assert VF.camera_position_problems(view, side.lower(), c, np.array([0, 0, 1.2]), e) == []
        im = C.render(V, T, view, side.lower(), centre, 420, 760, axis=axis, up=-axis, px_per_mm=PX)
        d = ImageDraw.Draw(im)
        for label, p, col in marks:
            x = (p - centre) @ r * 1000 * PX + im.width / 2; y = -((p - centre) @ u) * 1000 * PX + im.height / 2
            d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=col, width=2); d.text((x + 8, y - 6), label, fill=col)
        d.text((8, 8), "z4m %s arm | %s view (camera stands %s) | shoulder up" % (side.lower(), view, {"front": "in front", "back": "behind", "lateral": "outside the arm", "medial": "on the body side"}[view]), fill=(255, 255, 120))
        ims.append(im)
    sheet = Image.new("RGB", (sum(i.width for i in ims) + 24, ims[0].height), (0, 0, 0))
    x = 0
    for im in ims:
        sheet.paste(im, (x, 0)); x += im.width + 8
    sheet.save(C.OUT / ("d03_arm_%s.png" % side.lower()))
    # landmark check of the frame itself: where thumb and palm appear
    ix = {n: i for i, n in enumerate(names)}
    cen = lambda n: (V * W[:, ix[n]][:, None]).sum(0) / W[:, ix[n]].sum()
    thumb, little, hand = cen(side + "ThumbDistal"), cen(side + "LittleDistal"), cen(side + "Hand")
    print(side, "thumb minus little finger (m):", (thumb - little).round(3), "| thumb is toward", "FRONT" if (thumb - little) @ VF.FORWARD > 0 else "BACK", "of the avatar")
