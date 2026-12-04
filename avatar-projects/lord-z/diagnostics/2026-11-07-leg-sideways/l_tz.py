import json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from factory.motion import leg_direction as L
A = Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar"); repo = Path(".").resolve()
W = A / "lord-z-ship-z4m/leg-qualification"; Wi = A / "lord-z-ship-z4i-fxdiag/leg-qualification"
cap = json.load(open(W / "capture/garment.json")); tz = json.load(open(W / "twist-zero-front/garment.json")); tzi = json.load(open(Wi / "twist-zero-front/garment.json"))
prof = json.load(open(repo / "avatar-projects/lord-z/motion/leg-direction-profile.json"))
print("assess: as captured", {k: v for k, v in L.assess({"poses": cap["poses"]}, prof, ["Left", "Right"]).items() if k in ("status",)}, "| twist zero z4m", L.assess({"poses": tz["poses"]}, prof, ["Left", "Right"])["status"], "| twist zero z4i", L.assess({"poses": tzi["poses"]}, prof, ["Left", "Right"])["status"])
for nm, c in (("as captured", cap), ("twist zero z4m", tz), ("twist zero z4i", tzi)):
    r = L.assess({"poses": c["poses"]}, prof, ["Left", "Right"]); print(nm, "failures", r["failures"][:12], "problems", r["problems"][:6])
    print("   ", {k.replace("pose:", ""): round(v["off_axis_deg"], 1) if v["off_axis_deg"] is not None else None for k, v in r["measured"].items()})
a = {r["pose"]: r for r in cap["poses"]}; b = {r["pose"]: r for r in tz["poses"]}; ci = {r["pose"]: r for r in tzi["poses"]}
def row(r, side):
    s = r["leg_motion"][side]; m = L.measure(s, [1.0, 0, 0], 1.0); kw, aw = np.array(s["knee_world_m"]), np.array(s["ankle_world_m"]); sgn = -1 if side == "Left" else 1; f = np.array(s["foot_local"])
    return m["flexion_deg"], m["off_axis_deg"], (aw - kw)[0] * sgn * 1000, math.degrees(math.atan2(sgn * f[0], f[2])), aw[0] * sgn * 1000
print("\npose side: flex | off-axis captured -> twist-zero | shin outward mm | toe-out deg | ankle-x")
for p in ("stand", "w0", "w1", "w2", "w3", "w5", "lknee90", "lsit", "sit", "crouch", "lhip60"):
    for side in ("Left", "Right"):
        if p.startswith("l") and side == "Right": continue
        y = row(b[p], side); x = row(a[p] if p in a else a["rest"], side)
        print(f"{p:8s}{side[0]} flex {y[0]:5.1f} | off {x[1] if x[1] is None else round(x[1],1)} -> {y[1] if y[1] is None else round(y[1],1)} | shin {x[2]:5.0f} -> {y[2]:5.0f} | toe {x[3]:4.0f} -> {y[3]:4.0f} | ankle {x[4]:4.0f} -> {y[4]:4.0f}")
print("\nclothing with valid legs z4i -> z4m: banner behind %, inside %, >2x, folds, driven")
for p in ("stand", "w0", "w1", "w2", "w3", "w4", "w5", "lknee90", "lhip30", "lhip45", "lhip60", "lhip90", "lsit", "sit", "crouch", "lcrouch"):
    x, y = ci[p], b[p]
    print(f"{p:8s} {x['piece']['behind_host_fraction']*100:5.2f} {y['piece']['behind_host_fraction']*100:5.2f} | {x['host']['inside_body_fraction']*100:5.2f} {y['host']['inside_body_fraction']*100:5.2f} | {x['host'].get('edges_over_2x')} {y['host'].get('edges_over_2x')} | {x['host'].get('fold_overs')} {y['host'].get('fold_overs')} | captured-base inside {a[p]['host']['inside_body_fraction']*100 if p in a else float('nan'):.2f}")
tm = tz["transition"]; ti = tzi["transition"]; ni = np.array([r["piece_behind_host_fraction"] for r in ti]) * 100; nm = np.array([r["piece_behind_host_fraction"] for r in tm]) * 100
print("walk transition mean behind z4i %.2f z4m %.2f max %.2f %.2f worse %s" % (ni[:56].mean(), nm[:56].mean(), ni[:56].max(), nm[:56].max(), int((nm > ni + 1e-6).sum())))
# sheet
out = Path(sys.argv[1]) / "z4lv"; c = 330; poses = [("rest", "rest bind", "stand", "stand"), ("w2", "w2", "w2", "w2"), ("w5", "w5", "w5", "w5"), ("lsit", "lsit", "lsit", "lsit"), ("sit", "sit", "sit", "sit"), ("crouch", "crouch", "crouch", "crouch")]; views = ["front", "side", "threeq"]
im = Image.new("RGB", (c * 2 * 3, (int(c * 620 / 520) + 18) * len(poses)), "white"); d = ImageDraw.Draw(im)
for r_, (pa, la, pb, lb) in enumerate(poses):
    for v_, v in enumerate(views):
        for m_, (lab, base, q) in enumerate(((f"z4m rest twist {la}", W / "capture", pa), (f"z4m twist zero {lb}", W / "twist-zero-front", pb))):
            f = base / f"{q}_{v}.png"; x = (2 * v_ + m_) * c; y = r_ * (int(c * 620 / 520) + 18); d.text((x + 4, y + 2), f"{lab} {v}", fill="black")
            if f.is_file():
                im.paste(Image.open(f).convert("RGB").resize((c, int(c * 620 / 520)), Image.LANCZOS), (x, y + 18))
im.save(out / "l_tz.jpg", quality=88)
