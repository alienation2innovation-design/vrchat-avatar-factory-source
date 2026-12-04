"""The elbow is scored about the candidate's AUTHORED hinge, with an inverted-hinge control, and never about a searched or generic axis.

The old sweep scored `elbow_bend_direction` against the contract's declared local axis (Left -Z, Right +Z) and picked "the axis that brings the wrist
closest to the shoulder" among the three local axes. The approved v4 arms bend about the arm-process hinge, 37 / 46 degrees off those axes, so the gate
read a forward-bent elbow as bent backwards (15.72 degrees "the wrong way" at rest). Blender is not run here; the math, the binding validation, the
host binding and the sweep's structure are asserted, and the real candidate's binding is checked when the main checkout is present.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import math
from pathlib import Path

import pytest

from blender_scripts.authoring.motion import arm_sweep, common as motion_common
from factory.motion import elbowhinge as eh

REPO = Path(__file__).resolve().parents[3]
SHA = "59bfdd5f12a92fc6b8230f682a55b8e3e177fc96c5557f0bc938759d276e7b53"
H = "a" * 64

# the REAL authored hinges of the approved v4 arms (arm-process a1499d3a), Blender world, forward = -Y
LEFT = {"hinge": [-0.8182513286111021, -0.0, -0.5748606467885641], "upper_direction": [0.5744497375661685, 0.03780324060868829, -0.8176664442238301], "forward": [0.0, -1.0, 0.0]}
RIGHT = {"hinge": [-0.8483345513673956, 0.0, 0.5294605641181217], "upper_direction": [-0.5291096854827714, 0.036400276846204914, -0.8477723518574091], "forward": [0.0, -1.0, 0.0]}


def binding(**over):
    body = {"schema": eh.SCHEMA, "lineage": "lord-z-arm-v4-face-finish", "product": "lord-z", "anatomy_contract": "contracts/anatomy/lord-z.json", "process_sha256": H,
            "hinge_sha256": "b" * 64, "candidate_sha256": "c" * 64, "blend_sha256": SHA, "sides": {"Left": copy.deepcopy(LEFT), "Right": copy.deepcopy(RIGHT)}}
    body.update(over)
    return eh.seal(body)


def rotate(v, axis, degrees):
    """Rodrigues: rotate v about unit `axis` by `degrees` (right-handed)."""
    a = eh._unit(axis)
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    cr, d = eh._cross(a, v), eh._dot(a, v)
    return tuple(v[i] * c + cr[i] * s + a[i] * d * (1 - c) for i in range(3))


# ------------------------------------------------------------------ the math
def test_the_authored_hinges_are_perpendicular_to_their_upper_arms_and_equal_cross_upper_forward():
    for row in (LEFT, RIGHT):
        assert abs(eh._dot(row["hinge"], row["upper_direction"])) < 1e-6
        assert math.dist(eh._unit(eh._cross(row["upper_direction"], row["forward"])), row["hinge"]) < 1e-6


@pytest.mark.parametrize("row", [LEFT, RIGHT], ids=["Left", "Right"])
def test_a_forearm_turned_anteriorly_about_the_hinge_reads_positive_flexion_and_the_inverted_hinge_reads_it_backwards(row):
    upper, hinge = row["upper_direction"], row["hinge"]
    for degrees in (15.0, 45.0, 90.0, 135.0):
        fore = rotate(upper, hinge, degrees)
        assert eh.signed_flexion_deg(upper, fore, hinge) == pytest.approx(degrees, abs=1e-7)
        assert fore[1] < upper[1], "a positive turn about cross(upper, forward) swings the forearm toward FORWARD (-Y): anterior"
        assert eh.sign_from_signed(eh.signed_flexion_deg(upper, fore, hinge)) == 1
        assert eh.sign_from_signed(eh.signed_flexion_deg(upper, fore, [-x for x in hinge])) == -1, "the inverted-hinge control must fail"


def test_a_posterior_bend_is_wrong_way_and_a_straight_chain_is_not():
    upper, hinge = LEFT["upper_direction"], LEFT["hinge"]
    assert eh.sign_from_signed(eh.signed_flexion_deg(upper, rotate(upper, hinge, -30.0), hinge)) == -1
    assert eh.sign_from_signed(eh.signed_flexion_deg(upper, upper, hinge)) == 1


def test_a_bend_about_the_generic_local_axis_is_not_mistaken_for_the_hinge():
    """37-46 degrees off the hinge: turning about some other axis leaves a component the hinge score does not credit as flexion."""
    upper, hinge = LEFT["upper_direction"], LEFT["hinge"]
    z = (0.0, 0.0, 1.0)
    off_axis = math.degrees(math.acos(abs(eh._dot(eh._unit(z), hinge))))
    assert 30.0 < off_axis < 60.0, off_axis
    about_z = rotate(upper, z, 45.0)
    assert abs(eh.signed_flexion_deg(upper, about_z, hinge)) < 45.0 * math.sin(math.radians(off_axis)) + 5.0


def test_the_hinge_is_carried_by_the_upper_arm_and_the_local_axis_round_trips():
    rest = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    c, s = math.cos(math.radians(30)), math.sin(math.radians(30))
    pose = [[c, -s, 0], [s, c, 0], [0, 0, 1]]                # the upper arm turned 30 degrees about Z
    h = eh._unit(LEFT["hinge"])
    assert eh.carried_hinge(h, rest, rest) == pytest.approx(h)
    carried = eh.carried_hinge(h, rest, pose)
    assert carried == pytest.approx(eh._matvec(pose, h))
    bone_rest = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]            # a bone rolled 90 degrees about Z at rest
    local = eh.local_axis_for(h, bone_rest)
    assert eh._matvec(bone_rest, local) == pytest.approx(h), "posing about `local` turns the bone about the world hinge"


# ------------------------------------------------------------------ the binding
def test_a_sealed_binding_validates_and_carries_its_own_hash():
    b = binding()
    assert eh.validate_binding(b, expected_blend_sha256=SHA, expected_binding_sha256=b["binding_sha256"]) is b


@pytest.mark.parametrize("name,mutate,match", [
    ("edited_after_seal", lambda b: b["sides"]["Left"].update(hinge=[0.0, 0.0, -1.0]), "own binding_sha256"),
    ("wrong_schema", lambda b: b.update(schema="x"), "not an"),
    ("no_blend_sha", lambda b: b.update(blend_sha256=None), "own binding_sha256"),
])
def test_an_edited_or_malformed_binding_is_refused(name, mutate, match):
    b = binding()
    mutate(b)
    with pytest.raises(eh.HingeBindingError, match=match):
        eh.validate_binding(b, expected_blend_sha256=SHA)


def test_a_binding_for_another_blend_or_another_seal_is_refused():
    b = binding()
    with pytest.raises(eh.HingeBindingError, match="blend being measured"):
        eh.validate_binding(b, expected_blend_sha256="0" * 64)
    with pytest.raises(eh.HingeBindingError, match="not the one the launcher sealed"):
        eh.validate_binding(b, expected_blend_sha256=SHA, expected_binding_sha256="1" * 64)


def test_resealed_but_inconsistent_hinges_are_refused():
    """A hinge that is not cross(upper, forward) is refused even when the seal is recomputed after the edit."""
    bad = copy.deepcopy(LEFT)
    bad["hinge"] = [0.0, 0.0, -1.0]
    with pytest.raises(eh.HingeBindingError, match="perpendicular|cross"):
        eh.validate_binding(binding(sides={"Left": bad, "Right": copy.deepcopy(RIGHT)}), expected_blend_sha256=SHA)
    flipped = copy.deepcopy(RIGHT)
    flipped["hinge"] = [-x for x in flipped["hinge"]]
    with pytest.raises(eh.HingeBindingError, match="cross"):
        eh.validate_binding(binding(sides={"Left": copy.deepcopy(LEFT), "Right": flipped}), expected_blend_sha256=SHA)
    nonunit = copy.deepcopy(LEFT)
    nonunit["hinge"] = [x * 2 for x in nonunit["hinge"]]
    with pytest.raises(eh.HingeBindingError, match="unit"):
        eh.validate_binding(binding(sides={"Left": nonunit, "Right": copy.deepcopy(RIGHT)}), expected_blend_sha256=SHA)
    with pytest.raises(eh.HingeBindingError, match="every side"):
        eh.validate_binding(binding(sides={"Left": copy.deepcopy(LEFT)}), expected_blend_sha256=SHA)


def test_the_inverted_control_is_never_a_valid_binding():
    ctl = eh.inverted(binding())
    assert ctl["control"] == "INVERTED_HINGE" and ctl["sides"]["Left"]["hinge"] == [-x for x in LEFT["hinge"]]
    with pytest.raises(eh.HingeBindingError):
        eh.validate_binding(ctl, expected_blend_sha256=SHA)


# ------------------------------------------------------------------ the host binding
class _Reader:
    def __init__(self, root):
        pass

    def document(self, ref, label, schema):
        return {"hinge": {"definition": "d", "frame": {"id": "f"}, "sides": {"Left": copy.deepcopy(LEFT), "Right": copy.deepcopy(RIGHT)}},
                "identity": {"lineage": "lord-z-arm-v4", "product": "lord-z", "anatomy_contract": "contracts/anatomy/lord-z.json"}}


def _verified(**over):
    out = {"status": "ARM_PROCESS_VERIFIED", "candidate_sha256": "c" * 64, "export_source_sha256": SHA, "process_sha256": H, "checkpoint_sha256": "d" * 64,
           "hinge_provenance": {"status": "BOUND", "hinge_sha256": "b" * 64}}
    out.update(over)
    return out


MANIFEST = {"avatar": {"id": "lord-z-arm-v4-face-finish"}, "arm_mechanics": {"path": "p.json", "sha256": H}}


def _patch(monkeypatch, verified=None, raises=None):
    from factory.limbs import armprocess

    def require(repo, manifest, verb):
        if raises:
            raise armprocess.ArmProcessError(raises)
        return verified
    monkeypatch.setattr(armprocess, "require_arm_process", require)
    monkeypatch.setattr(armprocess, "_Reader", _Reader)


def test_the_host_binds_the_verified_candidates_hinge_for_exactly_that_blend(monkeypatch):
    _patch(monkeypatch, _verified())
    b = eh.bind_candidate_hinge(REPO, MANIFEST, SHA)
    assert b["blend_sha256"] == SHA and b["candidate_sha256"] == "c" * 64 and b["process_sha256"] == H and b["lineage"] == "lord-z-arm-v4-face-finish"
    assert b["sides"]["Left"]["hinge"] == LEFT["hinge"] and b["approved_lineage"] == "lord-z-arm-v4" and b["product"] == "lord-z"
    eh.validate_binding(b, expected_blend_sha256=SHA, expected_binding_sha256=b["binding_sha256"])


def test_the_host_refuses_another_blend_a_legacy_record_a_failed_chain_and_a_manifest_with_no_process(monkeypatch):
    _patch(monkeypatch, _verified())
    with pytest.raises(eh.HingeBindingError, match="not the blend being measured"):
        eh.bind_candidate_hinge(REPO, MANIFEST, "0" * 64)
    _patch(monkeypatch, _verified(hinge_provenance={"status": "UNBOUND_LEGACY_RECORD", "why": "no hinge block"}))
    with pytest.raises(eh.HingeBindingError, match="no bound hinge provenance"):
        eh.bind_candidate_hinge(REPO, MANIFEST, SHA)
    _patch(monkeypatch, raises="visual approval names another candidate")
    with pytest.raises(eh.HingeBindingError, match="does not verify"):
        eh.bind_candidate_hinge(REPO, MANIFEST, SHA)
    _patch(monkeypatch, _verified(status="SOMETHING_ELSE"))
    with pytest.raises(eh.HingeBindingError, match="not verified"):
        eh.bind_candidate_hinge(REPO, MANIFEST, SHA)
    with pytest.raises(eh.HingeBindingError, match="no arm_mechanics"):
        eh.bind_candidate_hinge(REPO, {"avatar": {"id": "x"}}, SHA)


MAIN = Path("C:/Projects/vrchat-avatar-factory")


@pytest.mark.skipif(not (MAIN / "manifests" / "lord-z-arm-v4-face-finish.json").is_file(), reason="the main checkout holding the candidate is not on this machine")
def test_the_real_candidates_binding_is_the_arm_process_hinge_read_only_from_main():
    from factory.avatar import manifest as manifest_mod
    manifest = manifest_mod.load(manifest_mod.manifest_path(MAIN, "lord-z-arm-v4-face-finish"), MAIN)
    b = eh.bind_candidate_hinge(MAIN, manifest, SHA)
    assert b["process_sha256"].startswith("a1499d3a") and b["blend_sha256"].startswith("59bfdd5f")
    assert b["sides"]["Left"]["hinge"] == pytest.approx(LEFT["hinge"]) and b["sides"]["Right"]["hinge"] == pytest.approx(RIGHT["hinge"])
    with pytest.raises(eh.HingeBindingError):
        eh.bind_candidate_hinge(MAIN, manifest, "0" * 64)


# ------------------------------------------------------------------ inside the Blender process
class _Contract:
    avatar_id = "lord-z"
    path = "contracts/anatomy/lord-z.json"


class _Anatomy:
    sides = ["Left", "Right"]
    contract = _Contract()


def test_the_sweep_revalidates_the_binding_against_the_blend_it_actually_opened(tmp_path):
    blend = tmp_path / "candidate.blend"
    blend.write_bytes(b"a blend")
    b = binding(blend_sha256=hashlib.sha256(b"a blend").hexdigest())
    assert motion_common.checked_hinge_binding(b, _Anatomy(), expected_binding_sha256=b["binding_sha256"], blend_path=blend) is b
    blend.write_bytes(b"a DIFFERENT blend")
    with pytest.raises(SystemExit, match="blend being measured"):
        motion_common.checked_hinge_binding(b, _Anatomy(), blend_path=blend)


def test_a_binding_for_another_product_or_contract_or_seal_is_refused_inside_blender(tmp_path):
    blend = tmp_path / "c.blend"
    blend.write_bytes(b"x")
    sha = hashlib.sha256(b"x").hexdigest()
    with pytest.raises(SystemExit, match="product"):
        motion_common.checked_hinge_binding(binding(blend_sha256=sha, product="lord-zyvrax"), _Anatomy(), blend_path=blend)
    with pytest.raises(SystemExit, match="anatomy contract"):
        motion_common.checked_hinge_binding(binding(blend_sha256=sha, anatomy_contract="contracts/anatomy/lord-zyvrax.json"), _Anatomy(), blend_path=blend)
    good = binding(blend_sha256=sha)
    with pytest.raises(SystemExit, match="launcher sealed"):
        motion_common.checked_hinge_binding(good, _Anatomy(), expected_binding_sha256="2" * 64, blend_path=blend)


def _samples(real_signs, control_signs):
    return [{"elbow_bend_deg": 20.0 + i, "elbow_bend_sign": r, "elbow_bend_sign_inverted_control": c, "elbow_signed_flexion_deg": 20.0 + i}
            for i, (r, c) in enumerate(zip(real_signs, control_signs))]


def test_the_inverted_control_must_fail_or_the_sweep_refuses_to_report():
    b = binding()
    ok = arm_sweep.hinge_facts(b, _samples([1, 1, 1], [-1, -1, -1]))
    assert ok["real_wrong_way_deg"] == 0.0 and ok["inverted_control_wrong_way_deg"] > 0 and ok["control_discriminates"] is True
    assert ok["axis_source"].startswith("candidate-bound arm-process hinge") and ok["binding_sha256"] == b["binding_sha256"]
    with pytest.raises(SystemExit, match="could not have failed"):
        arm_sweep.hinge_facts(b, _samples([1, 1, 1], [1, 1, 1]))
    wrong = arm_sweep.hinge_facts(b, _samples([1, -1, 1], [-1, 1, -1]))
    assert wrong["real_wrong_way_deg"] == 21.0, "a genuinely backward elbow is still reported by the real score"


# ------------------------------------------------------------------ structure: no search, no generic axis, no threshold change
def _src(fn):
    return inspect.getsource(fn)


def test_the_bound_functions_never_search_for_an_axis_or_consult_the_contracts_local_axis():
    for fn in (arm_sweep._bound_flexion_move, arm_sweep._bound_elbow_fields):
        text = _src(fn)
        assert "elbow_flexion_probe" not in text and "anatomy.elbow_flexion" not in text and "separation" not in text and "AXIS_INDEX" not in text, fn.__name__
        assert "min(" not in text.replace("signed", ""), "no closest-approach minimisation"


def test_run_uses_the_bound_hinge_instead_of_the_probe_and_changes_no_threshold():
    text = _src(arm_sweep.run)
    assert "if binding is None:\n        probe = elbow_flexion_probe(anatomy, armature)" in text, "the closest-approach probe runs only WITHOUT a binding"
    assert "_bound_flexion_move(armature, binding, anatomy, side, degrees)" in text and "hinge_binding=binding" in text
    assert "checked_hinge_binding(" in text and "elbow_hinge" in text
    gates = (REPO / "factory" / "motion" / "gates.py").read_text(encoding="utf-8")
    assert 'Gate("elbow_bend_direction"' in gates and 'kind="le", limit=0.0' in gates, "the gate and its limit are unchanged"


def test_the_launcher_refuses_without_a_verified_binding_and_seals_it_beside_the_run():
    lb = (REPO / "tools" / "lb_motion.py").read_text(encoding="utf-8")
    assert 'if manifest.get("arm_mechanics"):' in lb and "bind_candidate_hinge(repo_root, manifest, target_sha)" in lb
    assert "REFUSED: the candidate-bound elbow hinge cannot be established" in lb and '"_hinge"' in lb
    assert '"--hinge-binding", str(binding_path), "--hinge-binding-sha256", binding["binding_sha256"]' in lb
    rs = (REPO / "blender_scripts" / "authoring" / "motion" / "run_sweeps.py").read_text(encoding="utf-8")
    assert "--hinge-binding and --hinge-binding-sha256 travel together" in rs and "hinge_binding=hinge_binding" in rs
