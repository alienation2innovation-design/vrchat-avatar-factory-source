import json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from factory.motion import leg_direction as L
W = Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/leg-qualification")
a = {r["pose"]: r for r in json.load(open(W / "capture/garment.json"))["poses"]}; b = {r["pose"]: r for r in json.load(open(W / "sdk-base/garment.json"))["poses"]}
lat = [1.0, 0.0, 0.0]
def row(r, side):
    s = r["leg_motion"][side]; m = L.measure(s, lat, 1.0); kw, aw, hw = (np.array(s[k]) for k in ("knee_world_m", "ankle_world_m", "hip_world_m")); sgn = -1 if side == "Left" else 1
    f = np.array(s["foot_local"]) if s.get("foot_local") else None; yaw = math.degrees(math.atan2(sgn * f[0], f[2])) if f is not None else float("nan")
    return dict(flex=m["flexion_deg"], off=m["off_axis_deg"], out=(aw - kw)[0] * sgn * 1000, thigh_out=(kw - hw)[0] * sgn * 1000, ankle_out=(aw[0] * sgn) * 1000, toe_out=yaw)
print("pose side | as captured (rest muscles): flex off shin-out ankle-x toe-out | SDK standing muscles: same")
for p in ("rest", "w0", "w1", "w2", "w3", "w4", "w5", "lknee90", "lknee135", "lsit", "sit", "crouch", "lhip60", "lhip90"):
    for side in ("Left", "Right"):
        if side == "Right" and p.startswith("l"):
            continue
        x, y = row(a[p], side), row(b[p], side)
        fm = lambda r: f"{r['flex']:5.1f} {('%5.1f' % r['off']) if r['off'] is not None else '    -'} {r['out']:5.0f} {r['ankle_out']:5.0f} {r['toe_out']:5.0f}"
        print(f"{p:9s}{side[0]} | {fm(x)} | {fm(y)}")
print("\nSDK proxy poses")
for p in b:
    if p.startswith("proxy_"):
        for side in ("Left",):
            y = row(b[p], side); print(f"{p:26s} flex {y['flex']:5.1f} off {y['off'] if y['off'] is None else round(y['off'],1)} shin-out {y['out']:4.0f} ankle-x {y['ankle_out']:4.0f} toe-out {y['toe_out']:4.0f} | banner behind {b[p]['piece']['behind_host_fraction']*100:.2f} inside {b[p]['host']['inside_body_fraction']*100:.2f} >2x {b[p]['host'].get('edges_over_2x')} folds {b[p]['host'].get('fold_overs')} drive {b[p].get('driven_weights_over_0_5','')[:60]}")
print("\nclothing under the two bases: banner behind %, trousers inside %, >2x edges, fold-overs")
for p in ("rest", "w0", "w1", "w2", "w3", "w5", "lknee90", "lsit", "sit", "crouch", "lhip60", "lhip90"):
    x, y = a[p], b[p]
    print(f"{p:9s} {x['piece']['behind_host_fraction']*100:5.2f} {y['piece']['behind_host_fraction']*100:5.2f} | {x['host']['inside_body_fraction']*100:5.2f} {y['host']['inside_body_fraction']*100:5.2f} | {x['host'].get('edges_over_2x')} {y['host'].get('edges_over_2x')} | {x['host'].get('fold_overs')} {y['host'].get('fold_overs')}")
t = json.load(open(W / "sdk-base/garment.json"))["transition"]; print("transition frames", len(t))
out = Path(sys.argv[1]) / "z4lv"; c = 330; poses = ["proxy_stand_still", "w2", "w5", "lsit", "crouch"]; views = ["front", "side", "threeq"]
im = Image.new("RGB", (c * 2 * len(views), (int(c * 620 / 520) + 18) * len(poses)), "white"); d = ImageDraw.Draw(im)
for r_, p in enumerate(poses):
    for v_, v in enumerate(views):
        for m_, (lab, base) in enumerate((("as captured" if p != "proxy_stand_still" else "rest bind", W / "capture"), ("SDK base", W / "sdk-base"))):
            q = "rest" if (p == "proxy_stand_still" and m_ == 0) else p
            f = base / f"{q}_{v}.png"; x = (2 * v_ + m_) * c; y = r_ * (int(c * 620 / 520) + 18); d.text((x + 4, y + 2), f"{lab} {q} {v}", fill="black")
            if f.is_file():
                i = Image.open(f).convert("RGB").resize((c, int(c * 620 / 520)), Image.LANCZOS); im.paste(i, (x, y + 18))
im.save(out / "l_bases.jpg", quality=88)
