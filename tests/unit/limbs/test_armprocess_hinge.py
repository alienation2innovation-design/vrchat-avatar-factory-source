"""The AUTHORED hinge, its frame, its source and the identity it is for are bound
into the process record; Unity's elbow is scored against THAT hinge, never
against Unity's own axis; identities are declared relations, never substrings.

Every negative fixture is a record or a dump that WOULD have passed a weaker
check (a substring match, a hinge taken on the record's word, a measurement in
the world frame with the shoulder twist left in)."""
import copy
import json
import math
from pathlib import Path

import pytest

from factory.limbs import armprocess
from factory.limbs.arm_chain import rotation_to_flexion
from factory.limbs.armprocess import ArmProcessError, Identity, bind_hinge, hinge_acceptance, require_arm_process
from factory.motion import achieved as A
from test_armprocess import evidence, ref, write  # noqa: F401  (the shared record fixture)

PRODUCT = "lord-z"
CONTRACT = "contracts/anatomy/lord-z.json"
RELATIONS = (("another-avatar", "test_lineage_of", PRODUCT),
             ("another-avatar-b", "experiment_lineage_of", "another-avatar"))


def bound(evidence, **kw):
    """The fixture's v1 record migrated to a hinge+identity record; the manifest now points at it."""
    root, manifest, process = evidence
    args = dict(lineage="another-avatar", product=PRODUCT, anatomy_contract=CONTRACT, relations=RELATIONS)
    args.update(kw)
    made = bind_hinge(root, root / "process.json", root / "process-bound.json", **args)
    manifest["arm_mechanics"] = {"path": made["path"], "sha256": made["sha256"]}
    manifest["rig"]["anatomy_contract"] = CONTRACT
    return root, manifest, json.loads(Path(made["path"]).read_text())


def rewrite(root, manifest, mutate):
    path = root / "process-bound.json"
    data = json.loads(path.read_text())
    mutate(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    manifest["arm_mechanics"] = ref(path)


# --------------------------------------------------------------------------
# provenance in the record
# --------------------------------------------------------------------------

def test_bound_record_verifies_and_receipt_names_the_hinge(evidence):
    root, manifest, _ = bound(evidence)
    receipt = require_arm_process(root, manifest, verb="assemble")
    assert receipt["hinge_provenance"]["status"] == "BOUND"
    assert len(receipt["hinge_provenance"]["hinge_sha256"]) == 64


def test_legacy_record_is_labelled_unbound_and_cannot_be_scored(evidence):
    root, manifest, _ = evidence
    receipt = require_arm_process(root, manifest, verb="assemble")
    assert receipt["hinge_provenance"]["status"] == "UNBOUND_LEGACY_RECORD"
    out = hinge_acceptance(root, manifest, {"schema": A.POSE_TRANSFORMS_SCHEMA})
    assert out["status"] == "UNBOUND"     # Unity's own axis is never substituted for a missing authored one


def test_bind_hinge_never_overwrites_its_input(evidence):
    root, _, _ = evidence
    with pytest.raises(ArmProcessError, match="never overwrites"):
        bind_hinge(root, root / "process.json", root / "process.json", lineage="another-avatar", product=PRODUCT)


@pytest.mark.parametrize("mutate,reason", [
    (lambda d: d["hinge"]["sides"]["Left"].update(hinge=[0, 0, 1]), "hinge Left hinge disagrees"),
    (lambda d: d["hinge"]["sides"]["Right"].update(upper_direction=[0, 0, 1]), "upper_direction disagrees"),
    (lambda d: d["hinge"]["sides"]["Right"].update(forward=[0, 1, 0]), "forward disagrees"),
    (lambda d: d["hinge"]["sides"].pop("Right"), "hinge Right"),
    (lambda d: d["hinge"].update(candidate_sha256="a" * 64), "another candidate"),
    (lambda d: d["hinge"].update(checkpoint_sha256="a" * 64), "another checkpoint"),
    (lambda d: d["hinge"].update(schema="af-arm-hinge/0"), "schema"),
    (lambda d: d["hinge"].pop("source"), "hinge source"),
    (lambda d: d["hinge"].update(source=d["candidate"]), "not the authoring report"),
    (lambda d: d["hinge"]["frame"].update(left_axis=[-1, 0, 0], up=[0, 0, -1]), "left_axis does not point"),
    (lambda d: d["hinge"]["frame"].update(left_axis=[-1, 0, 0], forward=[0, 1, 0]), "declared frame's forward"),
    (lambda d: d["hinge"]["frame"].update(left_axis=[-1, 0, 0]), "declared handedness"),
    (lambda d: d["hinge"]["frame"].update(forward=[0, 1, 0]), "declared handedness"),
    (lambda d: d["hinge"]["frame"].update(handedness="left"), "declared handedness"),
    (lambda d: d["hinge"]["frame"].update(authored_to_unity=[[1, 0, 0], [0, 1, 0], [0, 0, 1]]), "handedness"),
    (lambda d: d["hinge"]["frame"].update(authored_to_unity=[[2, 0, 0], [0, 0, 1], [0, -1, 0]]), "orthonormal"),
    (lambda d: d["hinge"]["frame"].update(authored_to_unity=[[1, 0, 0]]), "3x3"),
    (lambda d: d["hinge"]["frame"].update(id=""), "frame id"),
    (lambda d: d.pop("identity"), "together"),
    (lambda d: d.pop("hinge"), "together"),
])
def test_hinge_block_is_recomputed_not_believed(evidence, mutate, reason):
    root, manifest, _ = bound(evidence)
    rewrite(root, manifest, mutate)
    with pytest.raises(ArmProcessError, match=reason):
        require_arm_process(root, manifest, verb="test")


def test_hinge_source_is_rehashed(evidence):
    root, manifest, _ = bound(evidence)
    (root / "author.json").write_text((root / "author.json").read_text() + " ", encoding="utf-8")
    with pytest.raises(ArmProcessError, match="sha256"):
        require_arm_process(root, manifest, verb="test")


# --------------------------------------------------------------------------
# identity: declared relationships, never substrings
# --------------------------------------------------------------------------

def test_declared_experiment_lineage_is_accepted_only_through_its_declared_relation(evidence):
    root, manifest, _ = bound(evidence)
    manifest["avatar"]["id"] = "another-avatar-b"
    assert require_arm_process(root, manifest, verb="assemble")["hinge_provenance"]["status"] == "BOUND"


@pytest.mark.parametrize("name", [
    "another-avatar-b2",        # extends a declared name
    "another-avatar-evil",      # extends a declared name
    "another",                  # a substring of a declared name
    "Another-Avatar",           # spelling, not relationship
    "another_avatar",           # normalisation is not identity
    "lord-z",                   # the PRODUCT is not a lineage
    "lord-z-arm-v4",            # a sibling that no relation declares
    "",
])
def test_substring_or_lookalike_lineage_is_refused(evidence, name):
    root, manifest, _ = bound(evidence)
    manifest["avatar"]["id"] = name
    with pytest.raises(ArmProcessError, match="not declared"):
        require_arm_process(root, manifest, verb="assemble")


def test_anatomy_contract_must_be_the_declared_one(evidence):
    root, manifest, _ = bound(evidence)
    manifest["rig"]["anatomy_contract"] = "contracts/anatomy/lord-z-v2.json"
    with pytest.raises(ArmProcessError, match="anatomy contract"):
        require_arm_process(root, manifest, verb="assemble")
    manifest["rig"].pop("anatomy_contract")
    with pytest.raises(ArmProcessError, match="anatomy contract"):
        require_arm_process(root, manifest, verb="assemble")


def test_approval_naming_a_substring_of_an_identity_is_refused(evidence):
    root, manifest, _ = bound(evidence)
    approval_path = root / "approval.json"
    data = json.loads(approval_path.read_text())
    data["avatar_id"] = "avatar"
    approval_path.write_text(json.dumps(data), encoding="utf-8")
    process_path = root / "process-bound.json"
    process = json.loads(process_path.read_text())
    process["visual_approval"] = ref(approval_path)
    process_path.write_text(json.dumps(process), encoding="utf-8")
    manifest["arm_mechanics"] = ref(process_path)
    with pytest.raises(ArmProcessError, match="not a declared identity"):
        require_arm_process(root, manifest, verb="assemble")


@pytest.mark.parametrize("block,reason", [
    ({"lineage": "a", "product": "p", "relations": [{"subject": "b", "relation": "resembles", "object": "a"}]}, "kind"),
    ({"lineage": "a", "product": "p", "relations": [{"subject": "a", "relation": "alias_of", "object": "a"}]}, "itself"),
    ({"lineage": "a", "product": "p", "relations": [{"subject": "b", "relation": "test_lineage_of", "object": "zz"}]},
     "neither a declared lineage nor the product"),
    ({"lineage": "a", "product": "p", "relations": "b"}, "list"),
    ({"lineage": " a", "product": "p", "relations": []}, "lineage"),
    ({"lineage": "a", "product": "", "relations": []}, "product"),
])
def test_identity_block_shape_is_enforced(block, reason):
    with pytest.raises(ArmProcessError, match=reason):
        Identity(block)


def test_identity_relations_are_directional_for_lineage_edges():
    ident = Identity({"lineage": "a", "product": "p", "relations": [
        {"subject": "a", "relation": "test_lineage_of", "object": "p"},
        {"subject": "b", "relation": "experiment_lineage_of", "object": "a"}]})
    assert ident.accepts("lineage", "b") and ident.accepts("product", "p")
    # a is the parent of b, not the other way: declaring b under a does not make p a lineage
    assert not ident.accepts("lineage", "p")
    # a record for b that names a parent it does not itself declare is refused, not silently widened
    with pytest.raises(ArmProcessError, match="neither a declared lineage nor the product"):
        Identity({"lineage": "b", "product": "p", "relations": [
            {"subject": "b", "relation": "experiment_lineage_of", "object": "a"}]})


def test_alias_relation_is_symmetric_and_explicit():
    ident = Identity({"lineage": "a", "product": "p", "relations": [
        {"subject": "old-name", "relation": "alias_of", "object": "a"}]})
    assert ident.accepts("lineage", "old-name") and not ident.accepts("lineage", "old")


# --------------------------------------------------------------------------
# scoring Unity against the AUTHORED hinge
# --------------------------------------------------------------------------

M = [[-1, 0, 0], [0, 0, 1], [0, -1, 0]]     # Blender -> Unity avatar root (a reflection)


def mv(m, v):
    return [sum(m[i][j] * v[j] for j in range(3)) for i in range(3)]


def unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def rod(v, axis, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    k = cross(axis, v)
    d = dot(axis, v)
    return [v[i] * c + k[i] * s + axis[i] * d * (1 - c) for i in range(3)]


def qaxis(axis, deg):
    s = math.sin(math.radians(deg) / 2)
    a = unit(axis)
    return [a[0] * s, a[1] * s, a[2] * s, math.cos(math.radians(deg) / 2)]


def qmul(a, b):
    return A._qmul(a, b)


UP_LENGTH, FORE_LENGTH = 0.20, 0.30
SHOULDER = {"Left": [0.20, 1.40, 0.0], "Right": [-0.20, 1.40, 0.0]}     # Unity frame
AUTH = {"Left": {"u": unit([0.8, 0, -0.6])}, "Right": {"u": unit([-0.8, 0, -0.6])}}   # authored (Blender) frame
FWD = [0, -1, 0]


def authored_geometry(side):
    u = AUTH[side]["u"]
    h = unit(cross(u, FWD))
    f_b = unit([a + 0.15 * b for a, b in zip(rod(u, h, 14.0), h)])      # bind forearm: 14 deg bend + carrying
    return u, h, f_b


def hinge_record(**over):
    sides = {}
    for side in ("Left", "Right"):
        u, h, _ = authored_geometry(side)
        sides[side] = {"hinge": h, "upper_direction": u, "forward": FWD}
    rec = {"schema": A.HINGE_SCHEMA, "frame": {"authored_to_unity": M}, "sides": sides,
           "source": {"path": "x", "sha256": "0" * 64}, "candidate_sha256": "c" * 64}
    rec.update(over)
    return rec


def make_dump(*, roll_deg=0.0, shoulder_extra=None, hinge_error_deg=0.0, flex_targets=None, planar=False,
              neutral_roll_deg=0.0, neutral_wrist_shift=0.0):
    """A Unity pose-transforms dump. UpperArm world rotation = `shoulder_extra` * (bind), the forearm is
    rotated about the AUTHORED hinge rolled by `hinge_error_deg` about the upper arm (Unity's own axis)."""
    bones = []
    for side in ("Left", "Right"):
        bones += [{"name": side + "UpperArm", "path": "Root/Hips/" + side + "UpperArm"},
                  {"name": side + "LowerArm", "path": "Root/Hips/" + side + "UpperArm/" + side + "LowerArm"},
                  {"name": side + "Hand", "path": "Root/Hips/" + side + "UpperArm/" + side + "LowerArm/" + side + "Hand"}]

    def rows(qu_extra, deltas, is_rest=False):
        T = []
        for side in ("Left", "Right"):
            u, h, f_b = authored_geometry(side)
            uU = unit(mv(M, u))
            hU = unit(mv(M, h))
            fU = unit(mv(M, f_b))
            hU_err = rod(hU, uU, hinge_error_deg) if side == "Left" else rod(hU, uU, -hinge_error_deg)
            # Unity rotation by +theta about hU_err in COORDINATES; the sense that flexes forward is chosen by
            # the sign of the Blender-side rotation (a reflection reverses it)
            theta = deltas[side]
            if planar and not is_rest:   # a hinge-only Mecanim elbow: the carrying component is not representable
                fU = unit([a - dot(fU, hU) * b for a, b in zip(fU, hU)])
            f_now = rod(fU, hU_err, -theta)
            qtot = qu_extra
            uw = rod_q(qtot, uU)
            fw = rod_q(qtot, f_now)
            pS = SHOULDER[side]
            pE = [pS[i] + uw[i] * UP_LENGTH for i in range(3)]
            pW = [pE[i] + fw[i] * FORE_LENGTH for i in range(3)]
            T += [pS + qtot, pE + qtot, pW + qtot]
        return T
    rest = {"source": "rest", "transforms": rows([0, 0, 0, 1], {"Left": 0.0, "Right": 0.0}, True)}
    poses = [rest]
    ident = [0, 0, 0, 1]
    # the pose that reproduces the imported bind, with the upper arm optionally rolled off it about its own axis
    rt_rows = rows(qaxis(mv(M, AUTH["Left"]["u"]), neutral_roll_deg) if neutral_roll_deg else ident,
                   {"Left": neutral_wrist_shift, "Right": neutral_wrist_shift}, True)
    poses.append({"source": "rest_matrix", "case": A.HINGE_NEUTRAL_LABEL, "transforms": rt_rows})
    for tgt, label in A.HINGE_LADDER.items():
        d = {}
        for side in ("Left", "Right"):
            u, h, f_b = authored_geometry(side)
            bind_abs = math.degrees(math.acos(dot(u, f_b)))       # the labels name flexion FROM THE BIND
            d[side] = rotation_to_flexion(u, f_b, h, tgt + bind_abs)
        poses.append({"source": "sweep", "sweep": label, "transforms": rows(ident, d)})
    twisted = qmul(qaxis([0.3, 0.5, 0.2], 70.0), qaxis(mv(M, AUTH["Left"]["u"]), roll_deg))
    if shoulder_extra is not None:
        twisted = shoulder_extra
    d90 = {s: rotation_to_flexion(authored_geometry(s)[0], authored_geometry(s)[2], authored_geometry(s)[1], 90)
           for s in ("Left", "Right")}
    for label in A.HINGE_COMBINED:
        poses.append({"source": "sweep", "sweep": label, "transforms": rows(twisted, d90)})
    return {"schema": A.POSE_TRANSFORMS_SCHEMA, "bones": bones, "poses": poses}


def rod_q(q, v):
    return A._rot(q, v)


def test_perfect_unity_about_the_authored_hinge_passes_even_with_the_shoulder_swung_and_twisted():
    report = A.hinge_report(make_dump(), hinge_record())
    verdict = A.hinge_verdict(report)
    assert verdict["status"] == "PASS", verdict
    assert verdict["worst_wrist_mm"] < 0.05 and verdict["worst_plane_vs_prediction_deg"] < 0.05
    assert verdict["class"] == "PASS"
    for side in ("Left", "Right"):
        assert report["sides"][side]["frame_check_deg"] < 1e-6
        assert report["sides"][side]["ladder_path_plane"]["angle_to_hinge_deg"] < 0.05


@pytest.mark.parametrize("error_deg", [10.0, 26.24, -31.14, 37.3])
def test_unity_bending_about_its_own_axis_fails_and_is_not_redefined_as_the_hinge(error_deg):
    report = A.hinge_report(make_dump(hinge_error_deg=error_deg), hinge_record())
    verdict = A.hinge_verdict(report)
    assert verdict["status"] == "FAIL" and verdict["class"] == "FAIL_AXIS"
    assert verdict["worst_wrist_mm"] > A.HINGE_WRIST_TOL_MM
    # the ladder's own path plane reports how far Unity's axis is from the AUTHORED one
    gap = report["sides"]["Left"]["ladder_path_plane"]["angle_to_hinge_deg"]
    assert abs(gap - abs(error_deg)) < 0.5


def test_a_two_degree_axis_error_is_at_the_tolerance_edge_not_hidden():
    report = A.hinge_report(make_dump(hinge_error_deg=A.HINGE_PLANE_TOL_DEG * 3), hinge_record())
    assert A.hinge_verdict(report)["status"] == "FAIL"


def test_a_missing_ladder_rung_or_combined_pose_is_unmeasured_never_pass():
    dump = make_dump()
    dump["poses"] = [p for p in dump["poses"] if p.get("sweep") != "angle.elbow_120"]
    verdict = A.hinge_verdict(A.hinge_report(dump, hinge_record()))
    assert verdict["status"] == "UNMEASURED" and any("angle.elbow_120" in m for m in verdict["unmeasured"])
    dump = make_dump()
    dump["poses"] = [p for p in dump["poses"] if p.get("sweep") != "arm.overhead+elbow_90"]
    assert A.hinge_verdict(A.hinge_report(dump, hinge_record()))["status"] == "UNMEASURED"


def test_flexion_the_pose_did_not_reach_is_not_scored_as_the_rung():
    dump = make_dump()
    for p in dump["poses"]:
        if p.get("sweep") == "angle.elbow_90":
            p["sweep"] = "angle.elbow_90 "
    verdict = A.hinge_verdict(A.hinge_report(dump, hinge_record()))
    assert verdict["status"] == "UNMEASURED"


def test_a_declared_frame_that_is_not_the_data_frame_is_refused():
    with pytest.raises(A.HingeRecordError, match="not this data's frame"):
        A.hinge_report(make_dump(), hinge_record(frame={"authored_to_unity": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}))
    swapped = hinge_record()
    swapped["sides"]["Left"], swapped["sides"]["Right"] = swapped["sides"]["Right"], swapped["sides"]["Left"]
    with pytest.raises(A.HingeRecordError):
        A.hinge_report(make_dump(), swapped)


def test_hinge_not_perpendicular_to_the_upper_arm_is_refused():
    rec = hinge_record()
    rec["sides"]["Left"]["hinge"] = unit([1.0, 0.0, 0.0])
    with pytest.raises(A.HingeRecordError, match="perpendicular"):
        A.hinge_report(make_dump(), rec)


def test_wrong_way_bend_is_reported():
    dump = make_dump()
    rec = hinge_record()
    for side in rec["sides"].values():
        side["forward"] = [0, 1, 0]      # the record claims the opposite front: the bend now reads backward
    report = A.hinge_report(dump, rec)
    assert any(not p["forward_sense_ok"] for s in report["sides"].values() for p in s["poses"] if p["status"] == "SCORED")
    assert A.hinge_verdict(report)["status"] == "FAIL"


def test_missing_arm_chain_in_the_dump_is_refused():
    dump = make_dump()
    dump["bones"] = [b for b in dump["bones"] if not b["name"].startswith("Right")]
    with pytest.raises(A.HingeRecordError, match="Right"):
        A.hinge_report(dump, hinge_record())


def test_hinge_acceptance_runs_the_gate_then_binds_the_record_to_the_data(evidence):
    root, manifest, process = bound(evidence)
    # the fixture record's authored upper arm is not the synthetic dump's: the gate passes, the scoring refuses
    with pytest.raises(A.HingeRecordError, match="not this data's frame"):
        hinge_acceptance(root, manifest, make_dump())
    # and a record that fails the gate never reaches the data
    rewrite(root, manifest, lambda d: d["hinge"]["sides"]["Left"].update(hinge=[0, 0, 1]))
    with pytest.raises(ArmProcessError, match="hinge Left hinge disagrees"):
        hinge_acceptance(root, manifest, make_dump())


def test_roll_to_hinge_is_the_signed_roll_about_the_upper_arm_and_flips_with_the_error():
    left = {}
    for err in (26.24, -26.24, 0.0):
        rep = A.hinge_report(make_dump(hinge_error_deg=err), hinge_record())
        left[err] = rep["sides"]["Left"]["ladder_path_plane"]["roll_to_hinge_deg"]
    assert abs(abs(left[26.24]) - 26.24) < 0.3 and abs(abs(left[-26.24]) - 26.24) < 0.3
    assert left[26.24] * left[-26.24] < 0 and abs(left[0.0]) < 0.05


def test_secant_reference_roll_uses_only_the_two_observations():
    # a hinge that moves 1.06 deg per deg of reference roll, from a -26.2 deg gap
    assert A.secant_reference_roll((0.0, -26.2), (20.0, -5.0))[0] == pytest.approx(24.7169811, abs=1e-6)
    assert A.secant_reference_roll((0.0, 31.1), (-20.0, 9.9))[0] == pytest.approx(-29.3396226, abs=1e-6)


@pytest.mark.parametrize("a,b", [((0.0, 5.0), (0.0, 9.0)), ((0.0, 5.0), (10.0, 5.0)), ((1.0, 5.0), (1.0, 5.0))])
def test_secant_refuses_trials_that_did_not_move_the_hinge(a, b):
    with pytest.raises(A.AchievedError, match="did not move the hinge"):
        A.secant_reference_roll(a, b)


def test_a_hinge_only_elbow_on_the_exact_hinge_is_carrying_limited_not_pass_and_not_hidden():
    """What Mecanim can do at best: the authored hinge exactly, the forearm confined to the plane
    perpendicular to it. The axis is right and Unity sits on the best single-hinge path -- and the
    authored motion is STILL not reproduced, by exactly the bind's carrying offset. It stays a FAIL."""
    report = A.hinge_report(make_dump(planar=True), hinge_record())
    verdict = A.hinge_verdict(report)
    assert verdict["status"] == "FAIL" and verdict["class"] == "FAIL_CARRYING_LIMITED"
    assert verdict["worst_beyond_floor_mm"] < 0.5
    for side in ("Left", "Right"):
        sd = report["sides"][side]
        assert abs(sd["ladder_path_plane"]["roll_to_hinge_deg"]) < 0.05
        # the residual IS the carrying offset (a constant along the hinge), to the millimetre
        rows = [p for p in sd["poses"] if p["label"] in A.HINGE_LADDER.values()]
        assert rows and all(abs(abs(p["wrist_residual_along_hinge_mm"]) - sd["bind_carrying_offset_mm"]) < 2.0 for p in rows)


def test_a_misaligned_hinge_only_elbow_is_fail_axis_even_though_it_is_planar():
    verdict = A.hinge_verdict(A.hinge_report(make_dump(planar=True, hinge_error_deg=26.24), hinge_record()))
    assert verdict["class"] == "FAIL_AXIS"


def test_a_hinge_aligned_only_by_rolling_the_upper_arm_off_the_approved_neutral_is_fail_neutral():
    """The E8 shape: the ladder's plane matches the hinge in the UpperArm frame, but the pose that
    reproduces the bind has the UpperArm rolled 34 deg away. The bone-frame axis is 0 deg; the
    approved neutral is not preserved; the world plane is not the authored one."""
    report = A.hinge_report(make_dump(planar=True, neutral_roll_deg=34.0), hinge_record())
    left = report["sides"]["Left"]
    assert abs(left["ladder_path_plane"]["roll_to_hinge_deg"]) < 0.05
    assert abs(abs(left["neutral"]["upper_arm_roll_deg"]) - 34.0) < 0.5
    verdict = A.hinge_verdict(report)
    assert verdict["status"] == "FAIL" and verdict["class"] == "FAIL_NEUTRAL"
    assert any(f["kind"] == "neutral" and "rolled" in f["why"][0] for f in verdict["failures"])


def test_a_wrist_that_moves_at_the_bind_reproducing_rest_fails_the_neutral():
    verdict = A.hinge_verdict(A.hinge_report(make_dump(neutral_wrist_shift=25.0), hinge_record()))
    assert verdict["class"] == "FAIL_NEUTRAL"
    assert any("moves the wrist" in " ".join(f["why"]) for f in verdict["failures"])


def test_a_dump_without_the_bind_reproducing_pose_cannot_pass():
    dump = make_dump()
    dump["poses"] = [p for p in dump["poses"] if p.get("case") != A.HINGE_NEUTRAL_LABEL]
    verdict = A.hinge_verdict(A.hinge_report(dump, hinge_record()))
    assert verdict["status"] == "UNMEASURED" and any(A.HINGE_NEUTRAL_LABEL in m for m in verdict["unmeasured"])


@pytest.mark.parametrize("frame_over", [
    # agrees on the upper arm axis alone but rolls the frame about it: up no longer lands on +Y
    {"up": [0.0, 1.0, 0.0], "forward": [0, -1, 0]},
    # forward mapped to the wrong Unity axis
    {"up": [0, 0, 1], "forward": [1, 0, 0]},
])
def test_a_frame_that_only_agrees_on_the_upper_arm_is_refused(frame_over):
    """Reviewer defect (hinge-review): the old frame check compared only the upper-arm direction and the
    hinge's perpendicularity, so a mapping differing by a roll about the upper arm or a mirror passed."""
    rec = hinge_record()
    rec["frame"].update(frame_over)
    with pytest.raises(A.HingeRecordError, match="declared frame's"):
        A.hinge_report(make_dump(), rec)


def test_the_verdict_reports_the_structural_floor_beside_the_class():
    """The floor is how far the authored motion (with the bind's carrying component) sits from the best
    ONE planar hinge can do. It is reported apart from the class, which names only the first failure."""
    verdict = A.hinge_verdict(A.hinge_report(make_dump(), hinge_record()))
    floor = verdict["structural_floor"]
    assert floor["wrist_tolerance_mm"] == 6.0
    assert floor["worst_hinge_only_floor_mm"] == verdict["worst_hinge_only_floor_mm"]
    assert floor["authored_motion_reproducible_by_one_planar_hinge"] == (
        verdict["worst_hinge_only_floor_mm"] <= 6.0)
