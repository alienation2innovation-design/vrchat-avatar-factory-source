"""The deformation checks are EXPERIMENTAL, so these tests are mostly REFUSALS.

`factory/qa/deformcheck.py` is an instrument, not a gate. A test that only asserted
"a good arm passes" would pass just as happily against a check that could not fail, so the
weight here is on synthetic subjects that MUST fail each check (an armpit stretched several
times over, a crease squashed by a hinge with no ramp, a candy-wrapper twist), on the
control-derived caps refusing to exist when the control has nothing to measure (a rigid robot
has no armpit skin), and on the instrument declaring itself experimental in everything it writes.

The synthetic rig is avatar-neutral on purpose: two straight tube arms along +/-x with
smoothstep weight ramps between chest, upper arm, forearm and hand. Nothing here is a Lord Z index.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from factory.qa import deformcheck as D

BONES = ["Spine", "Chest", "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
         "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand"]
J = {"Shoulder": 0.10, "UpperArm": 0.15, "LowerArm": 0.45, "Hand": 0.72}   # |x| of each joint head
Y0 = 0.2


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def build_rig(shoulder_w=0.12, elbow_w=0.10, wrist_w=0.10, dx=0.005, around=12, radius=0.04, names=None):
    """Two tube arms; returns (verts, tris, weights (n, nbones), joints dict)."""
    names = names or BONES
    xs = np.arange(0.10, 0.75 + 1e-9, dx)
    ang = np.linspace(0, 2 * np.pi, around, endpoint=False)
    verts, weights = [], []
    for sign, side in ((1.0, "Left"), (-1.0, "Right")):
        base = len(verts)
        for a in xs:
            f1 = _smooth((a - 0.10) / shoulder_w)
            f2 = _smooth((a - (J["LowerArm"] - elbow_w)) / (2 * elbow_w))
            f3 = _smooth((a - (J["Hand"] - wrist_w)) / (2 * wrist_w))
            w = {"Chest": 1 - f1, side + "UpperArm": f1 * (1 - f2), side + "LowerArm": f1 * f2 * (1 - f3),
                 side + "Hand": f1 * f2 * f3}
            for t in ang:
                verts.append([sign * a, Y0 + radius * math.cos(t), radius * math.sin(t)])
                row = np.zeros(len(names))
                for k, v in w.items():
                    row[names.index(k)] = v
                weights.append(row)
    verts = np.array(verts)
    ring = around
    tris = []
    for b in (0, len(xs) * ring):
        for i in range(len(xs) - 1):
            for j in range(ring):
                a0 = b + i * ring + j
                a1 = b + i * ring + (j + 1) % ring
                b0 = b + (i + 1) * ring + j
                b1 = b + (i + 1) * ring + (j + 1) % ring
                tris += [[a0, a1, b1], [a0, b1, b0]]
    joints = {}
    for sign, side in ((1.0, "Left"), (-1.0, "Right")):
        joints[side + "Shoulder"] = np.array([sign * J["Shoulder"], Y0, 0.0])
        joints[side + "UpperArm"] = np.array([sign * J["UpperArm"], Y0, 0.0])
        joints[side + "LowerArm"] = np.array([sign * J["LowerArm"], Y0, 0.0])
        joints[side + "Hand"] = np.array([sign * J["Hand"], Y0, 0.0])
    joints["Spine"] = np.array([0.0, 0.0, 0.0])
    joints["Chest"] = np.array([0.0, 0.1, 0.0])
    return verts, np.array(tris), np.array(weights), joints


def _rot(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _about(R, p):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p - R @ p
    return M


def pose_rig(verts, weights, joints, names=None, abduct=0.0, elbow=0.0, twist=0.0, rigid=0.0, alias=None):
    """Linear blend skinning. abduct: arm swings down about z at the shoulder; elbow: forearm hinges about y;
    twist: hand rolls about the arm axis; rigid: every bone gets this z rotation about the origin (a rigid pose)."""
    names = names or BONES
    al = (lambda n: alias.get(n, n)) if alias else (lambda n: n)
    M = {n: np.eye(4) for n in names}
    posed = {}
    for sign, side in ((1.0, "Left"), (-1.0, "Right")):
        Mu = _about(_rot([0, 0, 1], -sign * abduct), joints[al(side + "UpperArm")])
        Ml = Mu @ _about(_rot([0, 1, 0], sign * elbow), joints[al(side + "LowerArm")])
        Mh = Ml @ _about(_rot([1, 0, 0], twist), joints[al(side + "Hand")])
        M[al(side + "UpperArm")], M[al(side + "LowerArm")], M[al(side + "Hand")] = Mu, Ml, Mh
        M[side + "Shoulder"] = np.eye(4)
    if rigid:
        R = _about(_rot([0, 0, 1], rigid), np.zeros(3))
        M = {n: R @ m for n, m in M.items()}
    h = np.c_[verts, np.ones(len(verts))]
    out = np.zeros_like(verts)
    for k, n in enumerate(names):
        out += weights[:, [k]] * (h @ M[n].T)[:, :3]
    for n in names:
        posed[n] = (M[n] @ np.append(joints[n], 1.0))[:3]
    return out, posed


def subject_from(verts, tris, weights, joints, poses, names=None, label="synthetic"):
    names = names or BONES
    return D.Subject(label, names, None, None, tris, verts, joints, poses, {"synthetic": True}, w=weights)


def make_poses(verts, weights, joints, names=None, twist=0.0, alias=None):
    names = names or BONES
    state = {"base_pose": "tpose", "twist": "zero"}
    poses = {}
    for pid, kind, kw in (("T", "straight_tpose", dict(abduct=55.0)),
                          ("E", "elbow90_tpose", dict(elbow=90.0)),
                          ("W", "straight_tpose", dict(twist=twist)) if twist else (None, None, None)):
        if pid is None:
            continue
        v, j = pose_rig(verts, weights, joints, names, alias=alias, **kw)
        poses[pid] = {"verts": v, "joints": j, "kind": kind, "state": dict(state)}
    return poses


def measured(**rig):
    rig.setdefault("around", 24)
    twist = rig.pop("twist", 0.0)
    v, t, w, j = build_rig(**rig)
    return D.measure_subject(subject_from(v, t, w, j, make_poses(v, w, j, twist=twist)))


# --------------------------------------------------------------------------- roles

def test_roles_resolve_unity_humanoid_names():
    roles = D.resolve_roles(["Hips", "Spine", "Chest", "UpperChest", "LeftShoulder", "LeftUpperArm", "LeftLowerArm",
                             "LeftHand", "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand", "ZLeftUpperArmTwist"])
    assert roles["Left"]["lower"] == "LeftLowerArm" and roles["Right"]["upper"] == "RightUpperArm"
    assert roles["torso"] == ["Spine", "Chest", "UpperChest"]


def test_roles_resolve_robot_style_names():
    roles = D.resolve_roles(["Spine", "Chest", "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                             "RightShoulder", "RightArm", "RightForeArm", "RightHand", "LeftHandIndex1"])
    assert roles["Left"]["upper"] == "LeftArm" and roles["Left"]["lower"] == "LeftForeArm"
    assert roles["Right"]["hand"] == "RightHand"


def test_roles_refuse_to_guess():
    with pytest.raises(D.DeformCheckError, match="cannot resolve"):
        D.resolve_roles(["Spine", "Chest", "LeftShoulder", "LeftUpperArm", "LeftHand"])      # no forearm
    with pytest.raises(D.DeformCheckError, match="ambiguous"):
        D.resolve_roles(["Spine", "LeftShoulder", "LeftUpperArm", "Left_upper_arm", "LeftLowerArm",
                         "RightShoulder", "RightUpperArm", "RightLowerArm"])
    with pytest.raises(D.DeformCheckError, match="torso"):
        D.resolve_roles(["LeftShoulder", "LeftUpperArm", "LeftLowerArm", "RightShoulder", "RightUpperArm", "RightLowerArm"])


# --------------------------------------------------------------------------- avatar neutrality

def test_regions_come_from_weights_not_vertex_order_or_names():
    v, t, w, j = build_rig()
    base = D.measure_subject(subject_from(v, t, w, j, make_poses(v, w, j)))
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(v))                     # shuffle every vertex index
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(v))
    vs, ws = v[perm], w[perm]
    ts = inv[t]
    other = D.measure_subject(subject_from(vs, ts, ws, j, make_poses(vs, ws, j)))
    for pid in base["poses"]:
        for side in D.SIDES:
            for rn in ("armpit", "upper_mid", "elbow_crease"):
                a, b = base["poses"][pid]["sides"][side][rn], other["poses"][pid]["sides"][side][rn]
                assert a["n_edges"] == b["n_edges"]
                assert a["edge"]["p99"] == pytest.approx(b["edge"]["p99"], rel=1e-9)
                assert a["edge"]["share_gt_1p5"] == pytest.approx(b["edge"]["share_gt_1p5"])


def test_renamed_bones_measure_identically_with_the_same_roles():
    v, t, w, j = build_rig()
    ren = {"LeftUpperArm": "LeftArm", "LeftLowerArm": "LeftForeArm", "RightUpperArm": "RightArm", "RightLowerArm": "RightForeArm"}
    names2 = [ren.get(n, n) for n in BONES]
    j2 = {ren.get(k, k): x for k, x in j.items()}
    poses2 = make_poses(v, w, j2, names=names2, alias=ren)
    a = D.measure_subject(subject_from(v, t, w, j, make_poses(v, w, j)))
    b = D.measure_subject(subject_from(v, t, w, j2, poses2, names=names2))
    assert b["roles"]["Left"]["upper"] == "LeftArm"
    assert (a["poses"]["T"]["sides"]["Left"]["armpit"]["edge"]["p99"]
            == pytest.approx(b["poses"]["T"]["sides"]["Left"]["armpit"]["edge"]["p99"], rel=1e-9))


def test_a_rigid_pose_reads_exactly_one():
    v, t, w, j = build_rig()
    vx, jx = pose_rig(v, w, j, rigid=40.0)
    sub = subject_from(v, t, w, j, {"R": {"verts": vx, "joints": jx, "kind": "straight_tpose", "state": {"base_pose": "tpose"}}})
    m = D.measure_subject(sub)["poses"]["R"]["sides"]
    for side in D.SIDES:
        for rn in ("armpit", "upper_mid", "elbow_crease"):
            e = m[side][rn]["edge"]
            assert e["min"] == pytest.approx(1.0, abs=1e-9) and e["max"] == pytest.approx(1.0, abs=1e-9)
        assert m[side]["ring_upper"]["min_median"] == pytest.approx(1.0, abs=1e-9)
        assert m[side]["ring_lower"]["min_median"] == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------------------- negative controls

def _caps_from_soft_control():
    """Caps from a soft, well-ramped rig posed by the same three poses (two variants = two control instances)."""
    ctl = [measured(shoulder_w=0.14, elbow_w=0.11, wrist_w=0.12, twist=30.0),
           measured(shoulder_w=0.12, elbow_w=0.10, wrist_w=0.10, twist=30.0)]
    return D.derive_caps(ctl)


def _verdict(res, check):
    return next(r for r in res["verdicts"] if r["check"] == check)


def test_the_soft_rig_passes_every_check_it_was_calibrated_on():
    caps = _caps_from_soft_control()
    res = D.evaluate(measured(shoulder_w=0.13, elbow_w=0.105, wrist_w=0.11, twist=30.0), caps)
    assert {r["status"] for r in res["verdicts"]} == {"PASS"}, res["verdicts"]


def test_armpit_stretched_several_times_over_fails():
    caps = _caps_from_soft_control()
    m = measured(shoulder_w=0.03, elbow_w=0.10, wrist_w=0.10, twist=30.0)          # a very short ramp at the armpit
    res = D.evaluate(m, caps)
    v = _verdict(res, "tpose_armpit_edge_p99")
    assert v["status"] == "FAIL" and v["worst"] > 3.0, v
    assert _verdict(res, "tpose_armpit_share_gt_1p5")["status"] == "FAIL"
    assert _verdict(res, "tpose_armpit_area_p99")["status"] == "FAIL"


def test_a_hard_weight_split_is_not_invisible_the_seam_edges_carry_it():
    """No vertex shares both bones, so the overlap armpit is empty and UNMEASURED -- and the seam guard fails."""
    caps = _caps_from_soft_control()
    m = measured(shoulder_w=0.004, elbow_w=0.10, wrist_w=0.10, twist=30.0)
    res = D.evaluate(m, caps)
    assert _verdict(res, "tpose_armpit_edge_p99")["status"] == "UNMEASURED"
    seam = _verdict(res, "tpose_armpit_seam_edge_p99")
    assert seam["status"] == "FAIL" and seam["worst"] > 3.0, seam


def test_upper_arm_mid_stretch_fails_on_noisy_weights_and_not_on_smooth_ones():
    caps = _caps_from_soft_control()
    v, t, w, j = build_rig(shoulder_w=0.12, elbow_w=0.10, wrist_w=0.10)
    w = w.copy()
    ring = 12
    xs = np.abs(v[:, 0])
    ua_l, ch = BONES.index("LeftUpperArm"), BONES.index("Chest")
    for i in range(len(v)):
        if 0.25 < xs[i] < 0.38 and (int(round((xs[i] - 0.10) / 0.005)) % 2 == 1) and v[i, 0] > 0:
            w[i, ch] += 0.4 * w[i, ua_l]
            w[i, ua_l] *= 0.6
    noisy = D.evaluate(D.measure_subject(subject_from(v, t, w, j, make_poses(v, w, j, twist=30.0))), caps)
    assert _verdict(noisy, "tpose_upper_mid_edge_p99")["status"] == "FAIL", _verdict(noisy, "tpose_upper_mid_edge_p99")
    smooth = D.evaluate(measured(shoulder_w=0.12, elbow_w=0.10, wrist_w=0.10, twist=30.0), caps)
    assert _verdict(smooth, "tpose_upper_mid_edge_p99")["status"] == "PASS"


def test_elbow_crease_compression_fails_when_the_blend_is_too_short_to_carry_the_bend():
    caps = _caps_from_soft_control()
    res = D.evaluate(measured(shoulder_w=0.12, elbow_w=0.05, wrist_w=0.10, twist=30.0), caps)
    v = _verdict(res, "elbow90_crease_edge_p1")
    assert v["status"] == "FAIL" and v["worst"] < v["cap"], v


def test_a_fully_hard_elbow_is_caught_by_the_seam_guard():
    caps = _caps_from_soft_control()
    res = D.evaluate(measured(shoulder_w=0.12, elbow_w=0.004, wrist_w=0.10, twist=30.0), caps)
    assert _verdict(res, "elbow90_crease_edge_p1")["status"] == "UNMEASURED"
    assert _verdict(res, "elbow90_seam_edge_p99")["status"] == "FAIL"


def test_candy_wrapper_twist_fails_and_a_gentle_twist_passes():
    caps = _caps_from_soft_control()
    bad = D.evaluate(measured(shoulder_w=0.12, elbow_w=0.10, wrist_w=0.10, twist=160.0), caps)
    v = _verdict(bad, "twist_ring_lower_min")
    assert v["status"] == "FAIL" and v["worst"] < 0.35, v          # a tube twisted 160 degrees pinches to a thread
    good = D.evaluate(measured(shoulder_w=0.12, elbow_w=0.10, wrist_w=0.10, twist=30.0), caps)
    assert _verdict(good, "twist_ring_lower_min")["status"] == "PASS"


# --------------------------------------------------------------------------- caps and refusals

def test_caps_follow_the_stated_margin_rule_exactly():
    ctl = [measured(shoulder_w=0.13, elbow_w=0.10, wrist_w=0.10, twist=30.0)]
    caps = D.derive_caps(ctl)
    for cid, c in caps.items():
        if c.get("cap") is None:
            continue
        worst, m, direction = c["control_worst"], c["margin"], c["direction"]
        rule = D.MARGIN_RULE
        share = "share" in cid
        floor = rule["share_floor"] if share else rule["log_floor"]
        assert m == pytest.approx(max(floor, rule["dispersion_multiple"] * c["control_dispersion"]), abs=2e-5)
        if share:
            assert c["cap"] == pytest.approx(min(1.0, worst + m), abs=2e-5)
        elif direction == "max":
            assert c["cap"] == pytest.approx(worst * math.exp(m), rel=1e-4)
        else:
            assert c["cap"] == pytest.approx(worst * math.exp(-m), rel=1e-4)


def test_derive_caps_is_a_function_of_the_control_only():
    a = measured(shoulder_w=0.14, elbow_w=0.11, wrist_w=0.12, twist=30.0)
    b = measured(shoulder_w=0.12, elbow_w=0.10, wrist_w=0.10, twist=30.0)
    x, y = D.derive_caps([a, b]), D.derive_caps([b, a])
    keep = ("cap", "margin", "control_worst", "control_dispersion")
    assert {k: {f: v.get(f) for f in keep} for k, v in x.items()} == {k: {f: v.get(f) for f in keep} for k, v in y.items()}
    import inspect
    assert list(inspect.signature(D.derive_caps).parameters) == ["control_measurements", "rule"]


def test_a_rigid_control_has_no_armpit_and_yields_no_cap_not_a_fake_one():
    v, t, w, j = build_rig()
    hard = np.zeros_like(w)                      # every vertex bound 100 percent to the bone that owns its segment
    for i, row in enumerate(w):
        hard[i, int(np.argmax(row))] = 1.0
    poses = make_poses(v, hard, j)
    ctl = D.measure_subject(subject_from(v, t, hard, j, poses, label="rigid"))
    assert ctl["region_sizes"]["Left"]["armpit"] == 0
    caps = D.derive_caps([ctl])
    assert caps["tpose_armpit_edge_p99"]["cap"] is None and caps["elbow90_crease_edge_p1"]["cap"] is None
    res = D.evaluate(measured(shoulder_w=0.008, twist=30.0), caps)
    assert _verdict(res, "tpose_armpit_edge_p99")["status"] == "UNMEASURED"       # never PASS for want of a control


def test_a_region_too_small_to_be_a_sample_is_unmeasured_not_pass():
    caps = _caps_from_soft_control()
    v, t, w, j = build_rig(dx=0.05, around=4, shoulder_w=0.06)                    # a handful of edges
    sub = subject_from(v, t, w, j, make_poses(v, w, j))
    res = D.evaluate(D.measure_subject(sub), caps)
    v_ = _verdict(res, "tpose_armpit_edge_p99")
    assert v_["status"] == "UNMEASURED" and "measurable edges" in v_["reason"]


def test_a_missing_pose_kind_is_unmeasured():
    caps = _caps_from_soft_control()
    v, t, w, j = build_rig()
    poses = {k: p for k, p in make_poses(v, w, j).items() if p["kind"] != "elbow90_tpose"}
    res = D.evaluate(D.measure_subject(subject_from(v, t, w, j, poses)), caps)
    assert _verdict(res, "elbow90_crease_edge_p1")["status"] == "UNMEASURED"
    assert _verdict(res, "tpose_armpit_edge_p99")["status"] in ("PASS", "FAIL")


def test_degenerate_neutral_edges_are_excluded_and_counted():
    v, t, w, j = build_rig()
    v2 = v.copy()
    v2[1] = v2[0]                                      # collapse one edge at rest
    st = D.strain_stats(v2, v2 * 1.0, t, D.unique_edges(t), np.ones(len(v), bool))
    assert st["degenerate_edges_excluded"] >= 1
    assert st["edge"]["min"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- instrument status

def test_reports_declare_themselves_experimental_and_are_not_registered_as_gates():
    v, t, w, j = build_rig()
    sub = subject_from(v, t, w, j, make_poses(v, w, j))
    caps = _caps_from_soft_control()
    doc, _ = D.report(sub, caps)
    assert doc["experimental"] is True and doc["acceptance_gate"] is False and doc["independent_review"] == "PENDING"
    assert "EXPERIMENTAL" in doc["status_note"]
    assert all(r["experimental"] is True for r in doc["evaluation"]["verdicts"])
    from factory.motion import gates
    from factory.qa import armgates
    lib = getattr(gates, "GATE_LIBRARY", {})
    assert not [k for k in lib if "deformcheck" in k or k.startswith("deform_cap")]
    assert not [g for g in armgates.GATES if "deformcheck" in getattr(g, "name", "")]


def test_json_is_written_with_lf_endings(tmp_path):
    p = tmp_path / "x" / "r.json"
    D.write_json(p, {"a": 1, "b": [1.5, 2]})
    raw = p.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")


# --------------------------------------------------------------------------- loaders and provenance

def _write_hingestate(tmp_path, verts, tris, weights, joints, poses, mesh="Body"):
    """Write what AuditProbe.HingeState writes, from a synthetic subject."""
    out = tmp_path / "run"
    (out / "verts").mkdir(parents=True)
    top = np.argsort(-weights, axis=1)[:, :4]
    bw = np.take_along_axis(weights, top, axis=1).astype(np.float32)
    top.astype(np.int32).tofile(out / ("mesh_%s_bidx.i32" % mesh))
    bw.tofile(out / ("mesh_%s_bw.f32" % mesh))
    tris.astype(np.int32).tofile(out / ("mesh_%s_tris.i32" % mesh))
    verts.astype(np.float32).tofile(out / "verts" / ("IMPORTED__%s.f32" % mesh))
    spec = {"bones": ["Armature/" + n for n in BONES], "meshes": [mesh], "poses": []}
    hs = {"mesh_info": {mesh: {"vertex_count": len(verts), "bones": BONES}},
          "bind_live": [list(joints[n]) + [0, 0, 0, 1] for n in BONES], "clips": {"tpose": {"path": "p.anim", "sha256": "ab"}}, "poses": []}
    for pid, p in poses.items():
        p["verts"].astype(np.float32).tofile(out / "verts" / ("%s__%s.f32" % (pid, mesh)))
        flexed = p["kind"].startswith("elbow90")
        hs["poses"].append({"id": pid, "base": "tpose", "overrides": [{"muscle": "Left Arm Twist In-Out", "value": 0.0, "at_bind": False}],
                            "solved": {"Left": {"target_abs_flexion_deg": 103.0}} if flexed else {},
                            "flex_deg": {"Left": 1.0}, "transforms": [list(p["joints"][n]) + [0, 0, 0, 1] for n in BONES]})
    (out / "hinge_state.json").write_text(json.dumps(hs), encoding="utf-8")
    (tmp_path / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    return out, tmp_path / "spec.json"


def test_hingestate_loader_round_trips_provenance_and_pose_state(tmp_path):
    v, t, w, j = build_rig()
    poses = make_poses(v, w, j)
    out, spec = _write_hingestate(tmp_path, v, t, w, j, poses)
    sub = D.load_hingestate(out, spec, "Body", "synthetic-unity", {})
    assert sub.provenance["neutral_pose"] == "IMPORTED"
    assert len(sub.provenance["hinge_state_json"]["sha256"]) == 64 and len(sub.provenance["spec"]["sha256"]) == 64
    assert sub.poses["E"]["kind"] == "elbow90_tpose" and sub.poses["T"]["kind"] == "straight_tpose"
    assert sub.poses["E"]["state"]["twist"] == "zero" and sub.poses["E"]["state"]["commanded_flex_deg"] == {"Left": 103.0}
    assert sub.poses["E"]["state"]["clip"]["sha256"] == "ab"
    a = D.measure_subject(sub)["poses"]["T"]["sides"]["Left"]["armpit"]["edge"]["p99"]
    b = D.measure_subject(subject_from(v, t, w, j, poses))["poses"]["T"]["sides"]["Left"]["armpit"]["edge"]["p99"]
    assert a == pytest.approx(b, rel=1e-3)          # float32 storage and top-4 weights only


def test_hingestate_loader_refuses_a_run_without_the_mesh(tmp_path):
    v, t, w, j = build_rig()
    out, spec = _write_hingestate(tmp_path, v, t, w, j, make_poses(v, w, j))
    with pytest.raises(D.DeformCheckError, match="not in the run"):
        D.load_hingestate(out, spec, "Nope", "x", {})


def test_blender_export_loader_reads_the_npz_and_takes_pose_labels_from_the_unity_run(tmp_path):
    v, t, w, j = build_rig()
    poses = make_poses(v, w, j)
    jn = list(j)
    rows, cols = np.nonzero(w > 1e-6)
    arrays = {"rest_pts": v, "tris": t.astype(np.int32), "w_rows": rows.astype(np.int32), "w_cols": cols.astype(np.int32),
              "w_vals": w[rows, cols].astype(np.float32), "groups": np.array(BONES), "joint_names": np.array(jn),
              "joint_rest": np.array([j[n] for n in jn]), "pose_ids": np.array(list(poses))}
    for pid, p in poses.items():
        arrays["pose__" + pid] = p["verts"]
        arrays["joints__" + pid] = np.array([p["joints"][n] for n in jn])
    npz = tmp_path / "e.npz"
    np.savez_compressed(npz, **arrays)
    meta = {pid: {"kind": p["kind"], "state": p["state"]} for pid, p in poses.items()}
    sub = D.load_blender_export(npz, "as_is", meta, "blender", {})
    assert sub.provenance["npz"]["sha256"] and sub.poses["T"]["kind"] == "straight_tpose"
    a = D.measure_subject(sub)["poses"]["E"]["sides"]["Right"]["elbow_crease"]["edge"]["p1"]
    b = D.measure_subject(subject_from(v, t, w, j, poses))["poses"]["E"]["sides"]["Right"]["elbow_crease"]["edge"]["p1"]
    assert a == pytest.approx(b, rel=1e-4)


def test_compare_measurements_reports_the_largest_difference():
    a = measured(shoulder_w=0.12, twist=30.0)
    b = measured(shoulder_w=0.10, twist=30.0)
    cmp = D.compare_measurements(a, b)
    assert cmp["tpose_armpit_edge_p99"]["max_abs_diff"] > 0
    assert D.compare_measurements(a, a)["tpose_armpit_edge_p99"]["max_abs_diff"] == 0


def test_run_refuses_a_non_fresh_output_directory(tmp_path):
    (tmp_path / "old.json").write_text("{}")
    with pytest.raises(D.DeformCheckError, match="fresh"):
        D.run({"out_dir": str(tmp_path), "control": [], "subjects": []})


# --------------------------------------------------------------------------- regression on real evidence

_LORD = Path(__file__).resolve().parents[3] / "builds/_work/arm-v4-lanes/deform-checks/run1"


@pytest.mark.skipif(not (_LORD / "out2_lordz/hinge_state.json").exists(), reason="the Unity pose dump is not on this machine")
def test_reproduces_the_hinge_state_lane_numbers_for_lord_z_28fc7569():
    """Earlier lane (hinge-state run3): T-pose armpit p99 2.14 L / 2.43 R, 17% / 26% of armpit edges > 1.5x;
    upper-arm mid 10% / 14%; elbow-90 crease p1 0.34 L / 0.38 R (bind twist)."""
    sub = D.load_hingestate(_LORD / "out2_lordz", _LORD / "spec_lordz.json", "Beeruz_Body", "lordz", {})
    m = D.measure_subject(sub)["poses"]
    t = m["E2.tpose_bt"]["sides"]
    assert t["Left"]["armpit"]["edge"]["p99"] == pytest.approx(2.14, abs=0.01)
    assert t["Right"]["armpit"]["edge"]["p99"] == pytest.approx(2.43, abs=0.01)
    assert t["Left"]["armpit"]["edge"]["share_gt_1p5"] == pytest.approx(0.170, abs=0.005)
    assert t["Right"]["armpit"]["edge"]["share_gt_1p5"] == pytest.approx(0.262, abs=0.005)
    assert t["Left"]["upper_mid"]["edge"]["share_gt_1p5"] == pytest.approx(0.095, abs=0.005)
    e = m["E7.tpose_bt_e90"]["sides"]
    assert e["Left"]["elbow_crease"]["edge"]["p1"] == pytest.approx(0.34, abs=0.01)
    assert e["Right"]["elbow_crease"]["edge"]["p1"] == pytest.approx(0.38, abs=0.01)


@pytest.mark.skipif(not (_LORD / "out2_robot/hinge_state.json").exists(), reason="the Unity pose dump is not on this machine")
def test_the_stock_robot_has_no_armpit_skin_to_calibrate_against():
    """The VRChat sample robot's arm is rigid pieces (weight 1.0 per piece): Unity's Humanoid solve adds no
    strain, and there is no armpit or crease region. That is a measured fact about the control, and it is why
    the robot alone cannot supply a soft-skin cap."""
    sub = D.load_hingestate(_LORD / "out2_robot", _LORD / "spec_robot.json", "Body", "robot", {})
    m = D.measure_subject(sub)
    assert m["region_sizes"]["Left"]["armpit"] == 0 and m["region_sizes"]["Left"]["elbow_crease"] == 0
    assert D.derive_caps([m])["tpose_armpit_edge_p99"]["cap"] is None
    r = m["poses"]["E4.tpose"]["sides"]["Left"]["ring_upper"]["min_median"]
    assert r == pytest.approx(1.0, abs=1e-4)
