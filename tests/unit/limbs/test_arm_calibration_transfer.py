"""TRANSFER: the same calibration code, fed the evidence shapes of a DIFFERENT
synthetic rig (its own bone names behind the humanoid slots, its own
geometry and facing, mirror-ASYMMETRIC slopes and offsets, its own bind
twist), solves THAT rig's rolls and windows. No number of any real rig
appears here; the rig's truth is a model the test owns, and the calibration
must recover it from dumps and reports it never saw in the open."""
from __future__ import annotations

import numpy as np
import pytest

from factory.limbs import calibration as C
from factory.limbs import mechoracle as O

CAND = "5" * 64
REF = "computed_tpose"
UNITY = "2022.3.22f1"
NAMES = {"LeftUpperArm": "upperarm_l", "LeftLowerArm": "forearm_l", "LeftHand": "hand_l",
         "RightUpperArm": "upperarm_r", "RightLowerArm": "forearm_r", "RightHand": "hand_r"}
MUSCLE = {"upper_arm": "{side} Arm Twist In-Out", "forearm": "{side} Forearm Twist In-Out"}


class SyntheticRig:
    """Facing +Z, 1.15 m, A-pose. Its round trip rolls each segment about its
    own bind axis by a residual that is its own affine function of the
    reference rolls (asymmetric per side, with a mild quadratic), and its
    bind twist muscles depend on the rolls too."""

    off = {"upper_arm": {"Left": -41.3, "Right": 27.9}, "forearm": {"Left": 11.6, "Right": -33.2}}
    k = {"upper_arm": {"Left": 1.21, "Right": -0.77}, "forearm": {"Left": -0.94, "Right": 1.08}}
    quad = {"upper_arm": 0.0008, "forearm": -0.0005}
    base = {"LeftUpperArm": 22.4, "LeftLowerArm": -48.7, "RightUpperArm": -31.1, "RightLowerArm": 57.3}
    gain = {"upper_arm": 0.11, "forearm": -0.07}

    def __init__(self):
        rng = np.random.default_rng(11)
        self.pos, self.rot = {}, {}
        for side, sx in (("Left", 1.0), ("Right", -1.0)):
            p = {"UpperArm": np.array([0.17 * sx, 0.98, 0.02]), "LowerArm": np.array([0.36 * sx, 0.80, 0.06]),
                 "Hand": np.array([0.50 * sx, 0.63, 0.09])}
            for r, v in p.items():
                self.pos[side + r] = v
                q = rng.normal(size=4)
                self.rot[side + r] = q / np.linalg.norm(q)

    def residual(self, seg, side, roll):
        r = roll[seg][side]
        return self.off[seg][side] + self.k[seg][side] * r + self.quad[seg] * r * r

    def true_root(self, seg, side):
        a, b, c = self.quad[seg], self.k[seg][side], self.off[seg][side]
        roots = np.roots([a, b, c])
        return float(min(roots, key=abs))

    def bind_angle(self, seg, side, roll):
        return self.base[C.window_bone(seg, side)] + self.gain[seg] * roll[seg][side]

    # ---- the evidence a verify run would leave, for one setting ----------
    def dump(self, roll, sweep_row):
        bones = [{"name": NAMES[slot], "path": "root/" + NAMES[slot]} for slot in NAMES]
        bind, rt = [], []
        for slot in NAMES:
            side, role = ("Left", slot[4:]) if slot.startswith("Left") else ("Right", slot[5:])
            p, q = self.pos[side + role], self.rot[side + role]
            bind.append(O.q_to_row(p, q))
            if role == "UpperArm":
                q = O.qmul(O.qaxis(self.pos[side + "LowerArm"] - p, self.residual("upper_arm", side, roll)), q)
            elif role == "LowerArm":
                q = O.qmul(O.qaxis(self.pos[side + "Hand"] - p, self.residual("forearm", side, roll)), q)
            rt.append(O.q_to_row(p, q))
        rows = [{"source": "rest", "case": "bind.imported", "transforms": bind},
                {"source": "sweep", "sweep": C.CROSSCHECK_SWEEP, "transforms": rt}]
        if sweep_row is False:
            rows.insert(1, {"source": "rest_matrix", "case": C.ROUND_TRIP_CASE, "transforms": rt})
        return {"schema": C.POSE_TRANSFORMS_SCHEMA, "humanoid_slots": dict(NAMES), "bones": bones, "poses": rows}

    def assemble_report(self, roll, shifts):
        limits = []
        for side in C.SIDES:
            for seg in C.SEGMENTS:
                b = C.window_bone(seg, side)
                s = shifts.get(b, 0.0)
                if s:
                    lo, hi = -90.0 + s, 90.0 + s
                    limits.append({"human": b, "unity_defaults": ["0:%s[-90,90]" % MUSCLE[seg].format(side=side)],
                                   "authored": ["0:%s[%.2f,%.2f] (default shifted %.2f)"
                                                % (MUSCLE[seg].format(side=side), lo, hi, s)],
                                   "center": "0,0,0", "center_authored": []})
        arms = {side: {"reference_roll_offset_deg": roll["upper_arm"][side],
                       "reference_forearm_roll_offset_deg": roll["forearm"][side]} for side in C.SIDES}
        return {"unity": {"version": UNITY},
                "humanoid": {"humanoid_twist": {"applied_upper_arm": 0.5, "applied_lower_arm": 1.0},
                             "authored_limits": limits},
                "humanoid_reference": {"mode": REF, "applied": True,
                                       "solver": {"solver_version": "synthetic-1", "arms": arms},
                                       "reference_muscle_readback": {"control_bind_muscles": self.muscles(roll, shifts)}}}

    def muscles(self, roll, shifts):
        out = {}
        for side in C.SIDES:
            for seg in C.SEGMENTS:
                b = C.window_bone(seg, side)
                angle = self.bind_angle(seg, side, roll)
                s = shifts.get(b, 0.0)
                lo, hi = -90.0 + s, 90.0 + s
                out[MUSCLE[seg].format(side=side)] = angle / hi if angle >= 0 else angle / (-lo)
        return out

    def probe_report(self, roll, shifts):
        return {"unity_version": UNITY, "rest_matrix": {"handler_reads_bind_as": {"arm_muscles": self.muscles(roll,
                                                                                                             shifts)}}}

    def evidence(self, run, roll, shifts):
        verify = {"certified_candidate": {"sha256": CAND}, "hands_run": "synthetic"}
        return C.probe_from_evidence(run=run, verify=verify, assemble_report=self.assemble_report(roll, shifts),
                                     probe_report=self.probe_report(roll, shifts), edit_dump=self.dump(roll, False),
                                     play_dump=self.dump(roll, True))


def test_the_synthetic_rig_is_solved_from_its_own_evidence():
    rig = SyntheticRig()
    s = C.new_session(candidate_sha256=CAND, reference_mode=REF, humanoid_twist={"upper_arm": 0.5, "lower_arm": 1.0})
    probes, planned = [], None
    for i in range(s["declared"]["max_probes"]):
        planned = C.plan(s, probes)
        if planned["status"] == "CONVERGED":
            break
        nxt = planned["next"]
        probes = C.add_probe(s, probes, rig.evidence("synthetic-%02d" % i, nxt["roll_deg"], nxt["window_shift_deg"]))
    assert planned["status"] == "CONVERGED", planned
    sol = planned["solution"]
    tol = s["declared"]["tolerance_deg"]
    for seg in C.SEGMENTS:
        for side in C.SIDES:
            root = rig.true_root(seg, side)
            assert abs(sol["roll_deg"][seg][side] - root) <= tol / abs(rig.k[seg][side]) + 1e-3, (seg, side)
            assert abs(rig.residual(seg, side, sol["roll_deg"])) < tol
    for seg in C.SEGMENTS:
        for side in C.SIDES:
            b = C.window_bone(seg, side)
            assert sol["window_shift_deg"][b] == pytest.approx(rig.bind_angle(seg, side, sol["roll_deg"]), abs=0.1)
    # mirror-asymmetric: the two sides did not get one mirrored value
    assert abs(sol["roll_deg"]["upper_arm"]["Left"] + sol["roll_deg"]["upper_arm"]["Right"]) > 5.0
    rec = C.calibration_record(s, probes, planned, candidate={"sha256": CAND, "path": "synthetic.blend"},
                               code={"commit": "test"})
    st = C.check_record(rec, candidate_sha256=CAND, reference_mode=REF)
    assert st["humanoid_twist"] == {"upper_arm": 0.5, "lower_arm": 1.0}
    assert st["reference_roll"]["LeftForearm"] == sol["roll_deg"]["forearm"]["Left"]


def test_nothing_of_the_synthetic_rig_needed_a_real_rigs_bone_names():
    rig = SyntheticRig()
    p = rig.evidence("x", {"upper_arm": {"Left": 0.0, "Right": 0.0}, "forearm": {"Left": 0.0, "Right": 0.0}}, {})
    assert p["residuals_deg"]["upper_arm"]["Left"] == pytest.approx(rig.off["upper_arm"]["Left"], abs=1e-4)
    assert p["residuals_deg"]["forearm"]["Right"] == pytest.approx(rig.off["forearm"]["Right"], abs=1e-4)
    assert p["bind_angle_deg"]["RightLowerArm"] == pytest.approx(rig.base["RightLowerArm"], abs=1e-4)
