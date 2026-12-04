import json, math
from pathlib import Path
import numpy as np
from factory.motion import leg_direction as L
W = Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar/lord-z-ship-z4m/leg-qualification")
a = json.load(open(W / "axis/axis.json")); g = json.load(open(W / "capture/garment.json"))
print("rest muscles", {k: round(v, 3) for k, v in a["rest_muscles"].items() if "Left" in k})
print("description", a["human_description"]); print("limits", [(l["human"], l["useDefault"], [round(x, 1) for x in l["min"]], [round(x, 1) for x in l["max"]]) for l in a["limits"] if "Left" in l["human"]])
B = a["rest_bones"]
for n in ("Hips", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot", "LeftToes", "RightUpperLeg", "RightLowerLeg", "RightFoot"):
    b = B[n]; print(n, "world", np.round(b["world"], 4), "right", np.round(b["right"], 3), "up", np.round(b["up"], 3), "fwd", np.round(b["forward"], 3))


def qinv_rot(q, v):
    x, y, z, w = q; q_v = np.array([-x, -y, -z]); t = 2 * np.cross(q_v, v); return np.array(v) + w * t + np.cross(q_v, t)


def world_axis_local(rot, v):
    return qinv_rot(rot, np.array(v, float))


hipq = B["Hips"]["rotation_world_xyzw"]
lat = world_axis_local(hipq, [1, 0, 0]); fwd = world_axis_local(hipq, [0, 0, 1]); up = world_axis_local(hipq, [0, 1, 0])
print("world lateral in pelvis frame", np.round(lat, 3), "world forward", np.round(fwd, 3), "up", np.round(up, 3))
hl, kl, al = (np.array(B[n]["world"]) for n in ("LeftUpperLeg", "LeftLowerLeg", "LeftFoot"))
hr, kr, ar = (np.array(B[n]["world"]) for n in ("RightUpperLeg", "RightLowerLeg", "RightFoot"))
for nm, h, k, a_ in (("Left", hl, kl, al), ("Right", hr, kr, ar)):
    n = np.cross(k - h, a_ - k); n /= np.linalg.norm(n); print(nm, "rest hip-knee-ankle plane normal", np.round(n, 3), "angle from lateral %.1f deg" % math.degrees(math.acos(min(1, abs(n[0])))), "rest knee flex %.2f" % math.degrees(math.acos(np.dot(k - h, a_ - k) / np.linalg.norm(k - h) / np.linalg.norm(a_ - k))))


def row(lm, side):
    s = lm[side]; t, sh = np.array(s["thigh_local"]), np.array(s["shin_local"]); m = L.measure(s, lat.tolist(), 1.0)
    kw, aw = np.array(s["knee_world_m"]), np.array(s["ankle_world_m"]); hw = np.array(s["hip_world_m"])
    shin = aw - kw; o = "off %.1f" % m["off_axis_deg"] if m["off_axis_deg"] is not None else "off -"
    return f"flex {m['flexion_deg']:5.1f} signed {m['signed_flexion_deg'] if m['signed_flexion_deg'] is None else round(m['signed_flexion_deg'],1)} {o} | shin x {shin[0]*1000:6.0f} z {shin[2]*1000:6.0f} y {shin[1]*1000:6.0f} | thigh x {(kw-hw)[0]*1000:5.0f} z {(kw-hw)[2]*1000:5.0f}"


print("\nknee muscle alone, by starting muscles. Unity +x is the Right leg's side here; forward is z")
for base in ("rest", "rest_no_twist", "all_leg_muscles_zero"):
    for side in ("Left", "Right"):
        print(f"--- {base} {side}")
        for r in a["rows"]:
            if r["base"] == base and r["side"] == side and r["muscle"] == "Lower Leg Stretch" and r["value"] in (1.0, .5, 0.0, -.5, -1.0):
                print(f"  knee muscle {r['value']:5.2f}: " + row(r["leg_motion"], side))
print("\nthigh raised with the knee at -0.5 from all leg muscles zero")
for r in a["rows"]:
    if r["base"] == "all_leg_muscles_zero" and r["muscle"].startswith("Upper") and r["side"] == "Left":
        print(f"  front-back {r['value']:5.2f}: " + row(r["leg_motion"], "Left"))
print("\nrig alone: the knee bone rotated 45 degrees directly about each local axis (Left)")
for r in a["direct_knee_rotation"]:
    if r["side"] == "Left" and r["deg"] == 45:
        print(" ", r["axis_local"], row(r["leg_motion"], "Left"))
print("\ncapture poses as actually run")
for p in g["poses"]:
    lm = p.get("leg_motion")
    print(f"{p['pose']:9s} L {row(lm,'Left')}\n{'':9s} R {row(lm,'Right')}")
print("motion source:", g.get("motion_source")); print(g.get("muscle_rest_legs"))
