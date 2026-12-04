"""K2 study driver: weight zones, posed bend distribution and counterfactuals
on the exact candidate's skin export + the Unity Play-Mode pose dump.

Reuses the validated host skinner (factory.limbs.lbs_attrib) and the pure
functions of factory.limbs.bendzone. Reads inputs only; writes to --out.
"""
from __future__ import annotations


import numpy as np

from factory.limbs import bendzone as bz
from factory.limbs import lbs_attrib as L

SIDES = ("Left", "Right")
LADDER = {15: "angle.elbow_ladder_15", 30: "angle.elbow_30", 45: "angle.elbow_ladder_45", 60: "angle.elbow_60",
          75: "angle.elbow_ladder_75", 90: "angle.elbow_90", 105: "angle.elbow_ladder_105",
          120: "angle.elbow_120", 135: "angle.elbow_ladder_135", 140: "angle.elbow_ladder_140"}
RADIUS_MM = 80.0          # rest radial cut of the arm's rings
ARM_W_MIN = 0.5           # exported arm-group weight needed to be an arm vertex


def bone_names(side):
    return {"U": side + "UpperArm", "Z": "Z%sLowerArmTwist" % side, "Z1": "Z%sLowerArmTwist1" % side,
            "L": side + "LowerArm", "H": side + "Hand"}


def subtree_bones(rest, side):
    """Bones that ride the LowerArm: LowerArm, its helpers and the hand chain."""
    words = ("LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
    out = []
    for n in rest:
        if n.endswith("TwistUp"):
            continue
        if n.startswith("Z" + side + "LowerArmTwist") or n.startswith(tuple(side + w for w in words)):
            out.append(n)
    return out


class SideStudy:
    """One side of the body mesh + cuff, in mm, with the arc coordinate."""

    def __init__(self, sk, side, tris_body, tris_cuff):
        self.side = side
        self.rest = sk["rest"]
        b = sk["meshes"]["Beeruz_Body"]
        self.body = L.Skin(b["co"], b["w"], b["groups"], self.rest)
        cm = sk["meshes"][side + "ForearmCuff"]
        self.cuff = L.Skin(cm["co"], cm["w"], cm["groups"], self.rest)
        self.tris_body, self.tris_cuff = tris_body, tris_cuff
        self.names = bone_names(side)
        n = self.names
        self.u, self.e, self.h = (self.rest[n[k]][:3, 3] * 1000.0 for k in ("U", "L", "H"))
        self.node = self.rest[n["Z1"]][:3, 3] * 1000.0
        self.Lu = float(np.linalg.norm(self.e - self.u))
        self.Lf = float(np.linalg.norm(self.h - self.e))
        self._build()

    def _build(self):
        co = self.body.co * 1000.0
        self.co_mm = co
        n = self.names
        armw = sum(self.body.col(n[k]) for k in ("U", "Z", "Z1", "L", "H"))
        self.armw = armw
        self.area = bz.vertex_areas(co, self.tris_body)
        s, r = bz.polyline_stations(co, [self.u, self.e, self.h])
        end0 = self.Lu + self.Lf
        cl = None
        for cut in (110.0, RADIUS_MM, RADIUS_MM):
            mask = (r < cut) & (armw >= ARM_W_MIN) & (s > 25.0) & (s < end0 + 15.0)
            cl, cent, centres, rms = bz.build_centreline(co, self.area, s, mask, (25.0, end0 + 12.0))
            self.cl_fit_rms_mm = rms
            s, r = cl.project(co)
            s = s + 25.0     # keep the polyline's origin (arc 0 = the fit's first sample) between passes
        # arc origin: the shoulder joint's own projection on the centreline
        s_u, _ = cl.project(self.u[None, :])
        cl.shift(float(s_u[0]))
        self.cl = cl
        s, r = cl.project(co)
        self.s, self.r = s, r
        st, _ = cl.project(np.array([self.u, self.e, self.node, self.h]))
        self.bone_s = {"UpperArm": float(st[0]), "LowerArm": float(st[1]), "node": float(st[2]), "Hand": float(st[3])}
        self.s_end = float(st[3])
        self.arm_mask = (r < RADIUS_MM) & (armw >= ARM_W_MIN) & (s > 0.0) & (s < self.s_end + 15.0)
        self.centres, self.rings = bz.bin_members(s, self.arm_mask, 0.0, self.s_end + 12.0, half=8.0)
        self.wcentres, self.wrings = bz.bin_members(s, self.arm_mask, 0.0, self.s_end + 12.0, half=4.0)
        self.cs, self.cr = cl.project(self.cuff.co * 1000.0)
        self.cuff_rim = {"min": float(self.cs.min()), "p1": float(np.percentile(self.cs, 1)),
                         "max": float(self.cs.max()), "p99": float(np.percentile(self.cs, 99))}
