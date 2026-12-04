"""READ-ONLY: the elbow designs measured by the project's OWN Unity elbow-zone instrument (tools/phase/unity_elbow_zone.py), on geometry from the qualified predictor.

qualify_elbow.py shows that linear blend skinning with z4i's weights and the bone transforms Unity recorded reproduces Unity's baked arm vertices to 0.0005 mm.  Here a
design's predicted vertices are written into a scratch copy of the recorded PoseDump (same meta, same triangles, same bone transforms; only the arm vertices replaced)
and the existing instrument measures it exactly as it measures a real dump.  Check first: the scratch dump built from the CURRENT weights must give the instrument's
numbers for the real dump, number for number.

Usage: python qualify_elbow_instrument.py <scratch dir>     (the scratch dir is created and emptied by this script; nothing is written to the project)"""
import contextlib
import io
import json
import runpy
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(REPO))
from tools.phase import unity_elbow_zone as UEZ  # noqa: E402

scratch = Path(sys.argv[1])
argv, sys.argv = sys.argv, [str(HERE / "qualify_elbow.py")]
with contextlib.redirect_stdout(io.StringIO()):
    ns = runpy.run_path(str(HERE / "qualify_elbow.py"))
sys.argv = argv
D, meta, V, W, G, full, skin, actual, arm_frame, nbody = (ns[k] for k in ("D", "meta", "V", "W", "G", "full", "skin", "actual", "arm_frame", "nbody"))
POSES = ["rest", "elbow60", "elbow90", "elbow120"]
raw = {p: np.fromfile(D / ("pose_%s.bin" % p), dtype="<f4").reshape(-1, 3) for p in POSES}
# every Unity vertex -> the Blender vertex whose predicted rest position it is (exact for the arms)
dist, u2b = cKDTree(skin("rest")).query(raw["rest"][:nbody].astype(np.float64))
arms = np.zeros(len(V), bool)
for side in ("Left", "Right"):
    U, L, H, a, s, sE, wl, arm = arm_frame(side)
    arms |= arm & full
replace = (dist < 1e-5) & arms[u2b]                                        # only arm vertices the model reproduces exactly are replaced; everything else stays Unity's own
print("unity body vertices %d; replaced by the predictor in a scratch dump: %d (arm vertices matched within 0.01 mm)" % (nbody, int(replace.sum())))


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def design(post_w=0.040, ant_w=0.040, shift_post=0.0, h=0.0, off=0.0, sig=0.012, redistribute=True):
    Wn, Vn = W.copy(), V.copy()
    for side in ("Left", "Right"):
        U, L, H, a, s, sE, wl, arm = arm_frame(side)
        iu, il = G.index(side + "UpperArm"), G.index(side + "LowerArm")
        hinge0 = np.cross(L - U, H - L)
        hinge0 /= np.linalg.norm(hinge0)
        fold = np.cross(hinge0, a)
        if ((H - L) - ((H - L) @ a) * a) @ fold < 0:
            fold = -fold
        radial = (V - U) - np.outer(s, a)
        rr = np.linalg.norm(radial, axis=1)
        rhat = radial / np.maximum(rr, 1e-9)[:, None]
        cosphi = rhat @ (-fold)
        if redistribute:
            pair = W[:, iu] + W[:, il]
            t = smooth((cosphi + 1.0) / 2.0)
            full_w = (ant_w + (post_w - ant_w) * t) / 0.608
            c = sE + shift_post * t
            share = smooth((s - (c - full_w / 2)) / full_w)
            zone = arm & (np.abs(s - sE) < 0.09) & (pair > 0.5)
            Wn[zone, il] = pair[zone] * share[zone]
            Wn[zone, iu] = pair[zone] * (1 - share[zone])
        if h:
            ang = smooth(np.clip((cosphi - 0.2) / 0.8, 0.0, 1.0))
            amt = np.where(arm, h * ang * np.exp(-0.5 * ((s - (sE + off)) / sig) ** 2), 0.0)
            Vn = Vn + rhat * amt[:, None]
    return Wn, Vn


def run(name, Wn=None, Vn=None, real=False):
    if real:
        res = UEZ.measure(D)
    else:
        if scratch.exists():
            shutil.rmtree(scratch)                                           # this script's own scratch directory
        scratch.mkdir(parents=True)
        m2 = dict(meta)
        m2["poses"] = [p for p in meta["poses"] if p["name"] in POSES]
        (scratch / "meta.json").write_text(json.dumps(m2), encoding="utf-8")
        shutil.copy2(D / "tris_0_0.bin", scratch / "tris_0_0.bin")
        for p in POSES:
            out = raw[p].copy()
            pred = skin(p, Wn, Vn)
            out[:nbody][replace] = pred[u2b[replace]].astype(np.float32)
            out.astype("<f4").tofile(scratch / ("pose_%s.bin" % p))
        res = UEZ.measure(scratch)
    rows = []
    for side in ("Left", "Right"):
        for p in ("elbow90", "elbow120"):
            f = res["sides"][side]["flex"][p]
            bone = res["sides"][side]["bone_station_mm"]
            rows.append("%s %s: onset %+5.1f mm from the bone, zone@5mm %4.1f mm, p1 %.3f p99 %.3f, outer apex %+5.1f mm, inner crease %4.1f mm"
                        % (side[0], p[5:], f["onset_station_mm@1mm"] - bone, f.get("zone_length_mm@5mm") or float("nan"), f["edge_stretch_ratio_p1_p99"][0], f["edge_stretch_ratio_p1_p99"][1],
                           f["outer_apex_inward_projection_from_bone_mm"], f["inner_crease_distance_to_bone_mm"]))
    print("%-34s %s" % (name, rows[0]))
    for r in rows[1:]:
        print("%-34s %s" % ("", r))
    return res


print("columns: bend onset relative to the LowerArm head (criterion: within 15 mm); length of the bending zone; edge stretch p1 (criterion: not below 0.5) and p99 (criterion: not above 2.5);")
print("         outer apex = how far the outermost point of the bend sits from the bone along the fold direction (more negative = the corner stands further out); inner crease distance to the bone")
real = run("UNITY ACTUAL (recorded dump)", real=True)
same = run("predictor, current weights", W, V)
ok = json.dumps(real["sides"], sort_keys=True) == json.dumps(same["sides"], sort_keys=True)
print("=> the instrument reads the predictor's scratch dump of the current weights %s the real dump" % ("IDENTICALLY to" if ok else "DIFFERENTLY from"))
if ok:
    for name, kw in ([("post28 (outer ramp 28 mm)", dict(post_w=0.028)), ("post20", dict(post_w=0.020)), ("ant70 (inner ramp 70 mm)", dict(ant_w=0.070))] +
                     [("shift%+d w%d" % (sh, pw), dict(shift_post=sh / 1000, post_w=pw / 1000)) for sh in (-8, -12, -15, -20, -28) for pw in (40, 55)] +
                     [("volume %d mm at %+d, weights as now" % (hh * 1000, oo * 1000), dict(h=hh, off=oo, redistribute=False)) for hh in (0.006, 0.010) for oo in (0.0, 0.012)] +
                     [("shift-15 w40 + volume 8 mm at +10", dict(shift_post=-0.015, h=0.008, off=0.010)), ("shift-20 w55 + volume 8 mm at +10", dict(shift_post=-0.020, post_w=0.055, h=0.008, off=0.010))]):
        run(name, *design(**kw))
if scratch.exists():
    shutil.rmtree(scratch)
