"""The region contract, the strengthened freeze, and the causal test.

THREE THINGS THIS FILE EXISTS TO STOP.

**A contract that drifts.** Every number in `region_contract` is
asserted as a literal with its derivation, so relaxing one to make a
later stage pass has to delete a test that says what it was.

**A freeze that cannot fail.** `verify_freeze` has eight checks, and
each one gets its own negative control here: a record that differs only
in that dimension must FAIL, and must NAME THE VERTEX. A freeze whose
failure path has never run is a freeze nobody has tested, and this
repository's whole false-green history is exactly that shape.

**A hypothesis that cannot come back NO.** The shoulder-root verdict
rule is asserted as a truth table, including the case that matters:
T4 failing forces FALSE whatever the other three say.

Nothing here needs Blender. `region_freeze.py` cannot be imported at all
without it -- `import bpy` is at its top level -- so the one constant
this module must agree with is read out of its AST instead.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path

import pytest

from blender_scripts.authoring.motion import region_contract as rc

REPO_ROOT = Path(__file__).resolve().parents[3]
MOTION = REPO_ROOT / "blender_scripts" / "authoring" / "motion"


# ---------------------------------------------------------------------
# 1. The contract's numbers, and where each came from
# ---------------------------------------------------------------------

def test_contract_thresholds_are_exactly_what_was_derived():
    assert rc.MUTABLE_LIMB_WEIGHT == 0.98
    assert rc.BUFFER_LIMB_WEIGHT_FLOOR == 0.02
    assert rc.BUFFER_MAX_DISPLACEMENT_MM == 35.0
    assert rc.IMMUTABLE_MAX_DISPLACEMENT_MM == 0.01
    assert rc.SHAPEKEY_MAX_DELTA_MM == 0.01
    assert rc.CONTRACT_VERSION == "1.0.0"


def test_the_buffer_allowance_is_derived_from_the_campaigns_own_numbers():
    """(598.646 - 534.2) / 2 = 32.223, rounded up to the next 5 mm.

    `sil_current`'s bideltoid against Gary's PRIMARY target, per side.
    The bound has to accommodate the largest correction any live target
    implies, and be stated rather than picked.
    """
    largest_correction = (598.646 - 534.2) / 2.0
    assert largest_correction == pytest.approx(32.223, abs=0.001)
    assert rc.BUFFER_MAX_DISPLACEMENT_MM > largest_correction
    assert rc.BUFFER_MAX_DISPLACEMENT_MM % 5.0 == 0.0
    doc = rc.contract_document()
    assert "32.223" in doc["regions"][rc.BUFFER]["derivation"]


def _literal_from(path, name):
    """A module-level constant, read from source without importing it."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def test_the_immutable_tolerance_equals_region_freezes_own_epsilon():
    """The two instruments must agree about what "did not move" means.

    `region_freeze.py` does `import bpy` at module level and cannot be
    imported here, so its constant is read out of its AST. If it ever
    moves, this fails rather than the two silently disagreeing about
    which vertices are frozen.
    """
    eps = _literal_from(MOTION / "region_freeze.py", "MOVE_EPS_MM")
    assert eps == rc.IMMUTABLE_MAX_DISPLACEMENT_MM == 0.01


def test_the_limb_owns_thirty_two_bones_and_no_ring():
    bones = rc.limb_bones()
    assert len(bones) == 32                       # (4 + 4*3) * 2 sides
    assert len(set(bones)) == 32
    assert not [b for b in bones if "Ring" in b]
    assert rc.DIGITS == ("Thumb", "Index", "Middle", "Little")
    assert rc.contract_document()["digits"]["count_per_hand"] == 4
    for side in ("Left", "Right"):
        assert f"{side}Shoulder" in bones
        assert f"{side}ThumbDistal" in bones


def test_the_mutable_region_starts_proximal_of_the_joint():
    """s_lo is NEGATIVE, and that is load-bearing.

    The deltoid crest station is a height row 135 mm above the
    glenohumeral joint. A mutable region starting at the joint cannot
    contain the surface the campaign's own PASS number is taken from,
    and the first version of the sibling classifier did exactly that and
    reported REFUSED without having looked at it.
    """
    assert rc.MUTABLE_GEOMETRY["s_lo_m"] < 0.0


# ---------------------------------------------------------------------
# 2. Classification and the graded allowance
# ---------------------------------------------------------------------

@pytest.mark.parametrize("share,inside,expect", [
    (1.00, True, rc.MUTABLE),
    (0.98, True, rc.MUTABLE),
    (0.98, False, rc.BUFFER),                  # demoted by geometry
    (0.9799, True, rc.BUFFER),
    (0.50, True, rc.BUFFER),
    (0.02, True, rc.BUFFER),
    (0.0199, True, rc.IMMUTABLE),
    (0.0, True, rc.IMMUTABLE),
])
def test_classify_region_boundaries(share, inside, expect):
    assert rc.classify_region(share, inside) == expect


def test_the_geometric_guard_can_only_demote():
    """Being inside the box never promotes a torso vertex."""
    assert rc.classify_region(0.0, True) == rc.IMMUTABLE
    assert rc.classify_region(0.5, True) == rc.BUFFER


def test_the_buffer_allowance_is_graded_not_flat():
    """A flat buffer allowance is a 35 mm licence over the whole chest."""
    at_floor = rc.allowed_displacement_mm(rc.BUFFER,
                                          rc.BUFFER_LIMB_WEIGHT_FLOOR)
    at_top = rc.allowed_displacement_mm(rc.BUFFER, 0.9799)
    middle = rc.allowed_displacement_mm(rc.BUFFER, 0.50)
    assert at_floor == pytest.approx(0.0, abs=1e-9)
    assert at_top < rc.BUFFER_MAX_DISPLACEMENT_MM
    assert at_floor < middle < at_top
    assert rc.allowed_displacement_mm(rc.MUTABLE, 1.0) is None
    assert (rc.allowed_displacement_mm(rc.IMMUTABLE, 0.0)
            == rc.IMMUTABLE_MAX_DISPLACEMENT_MM)


def test_limb_weight_is_normalised_and_reports_the_total():
    share, total = rc.limb_weight({"LeftUpperArm": 0.5, "Chest": 0.5},
                                  {"LeftUpperArm"})
    assert share == pytest.approx(0.5)
    assert total == pytest.approx(1.0)
    # An unnormalised vertex must not read as pure torso.
    share, total = rc.limb_weight({"LeftUpperArm": 0.25}, {"LeftUpperArm"})
    assert share == pytest.approx(1.0)
    assert total == pytest.approx(0.25)
    assert rc.limb_weight({}, {"LeftUpperArm"}) == (0.0, 0.0)


# ---------------------------------------------------------------------
# 3. The digest
# ---------------------------------------------------------------------

def test_the_digest_ignores_which_build_it_was_bound_to():
    """A contract that changed per build would not be a contract."""
    a = rc.contract_document("build-a", "aa" * 32)
    b = rc.contract_document("build-b", "bb" * 32)
    assert a != b
    assert rc.contract_digest(a) == rc.contract_digest(b)


def test_the_digest_moves_when_a_rule_moves():
    doc = rc.contract_document()
    before = rc.contract_digest(doc)
    doc["regions"][rc.BUFFER]["max_displacement_mm"] = 999.0
    assert rc.contract_digest(doc) != before


def test_the_contract_names_all_eight_freeze_checks():
    checks = rc.contract_document()["freeze_checks"]
    joined = " ".join(checks).lower()
    for word in ("position", "topology", "uv", "normal", "material",
                 "vertex group", "shape key", "explainab"):
        assert word in joined
    assert len(checks) == 8


# ---------------------------------------------------------------------
# 4. The freeze. One negative control per check.
# ---------------------------------------------------------------------

def _record(n=4):
    return {
        "object": "Beeruz_Body",
        "vertices": n, "edges": n, "polygons": n,
        "materials": ["LB_Beeruz_Body"],
        "uv_layers": ["UVMap"],
        "positions": [(float(i), 0.0, 0.0) for i in range(n)],
        "normals": [(0.0, 0.0, 1.0) for _ in range(n)],
        "uvs": {"UVMap": [(0.1 * i, 0.2 * i) for i in range(n)]},
        "vertex_groups": {"Chest": [1.0] * n},
        "shape_keys": {"__BASIS__": [(float(i), 0.0, 0.0) for i in range(n)],
                       "blink": [(0.0, 0.0, 0.0) for _ in range(n)]},
        "shape_key_count": 2,
        "shape_key_deltas": 1,
    }


IMMUTABLE_4 = [rc.IMMUTABLE] * 4
SHARES_0 = [0.0] * 4


def test_positive_control_an_identical_pair_PASSES():
    before = _record()
    result = rc.verify_freeze(before, copy.deepcopy(before), IMMUTABLE_4,
                              SHARES_0)
    assert result["verdict"] == "PASS"
    assert result["checks"]["positions"]["violations"] == 0
    assert result["checks"]["positions"]["max_displacement_mm"][
        rc.IMMUTABLE] == 0.0
    assert result["checks"]["shape_keys"]["keys_checked"] == 2


def test_negative_control_a_moved_immutable_vertex_FAILS_and_is_NAMED():
    """A count says a freeze failed; an identity says where to look."""
    before = _record()
    after = copy.deepcopy(before)
    after["positions"][2] = (2.0, 0.0, 0.002)     # 2 mm
    result = rc.verify_freeze(before, after, IMMUTABLE_4, SHARES_0)
    assert result["verdict"] == "FAIL"
    positions = result["checks"]["positions"]
    assert positions["violations"] == 1
    named = positions["violating_vertices"][0]
    assert named["vertex"] == 2
    assert named["displacement_mm"] == pytest.approx(2.0, abs=1e-6)
    assert named["allowed_mm"] == rc.IMMUTABLE_MAX_DISPLACEMENT_MM
    assert named["region"] == rc.IMMUTABLE
    assert positions["max_displacement_vertex"][rc.IMMUTABLE] == 2


def test_a_mutable_vertex_may_move_as_far_as_it_likes():
    before = _record()
    after = copy.deepcopy(before)
    after["positions"][1] = (1.0, 0.0, 0.5)       # 500 mm
    regions = [rc.IMMUTABLE, rc.MUTABLE, rc.IMMUTABLE, rc.IMMUTABLE]
    result = rc.verify_freeze(before, after, regions, [0.0, 1.0, 0.0, 0.0])
    assert result["verdict"] == "PASS"
    assert result["checks"]["positions"]["max_displacement_mm"][
        rc.MUTABLE] == pytest.approx(500.0, abs=1e-6)


def test_a_buffer_vertex_is_bounded_by_its_graded_allowance():
    before = _record()
    after = copy.deepcopy(before)
    after["positions"][1] = (1.0, 0.0, 0.030)     # 30 mm
    regions = [rc.IMMUTABLE, rc.BUFFER, rc.IMMUTABLE, rc.IMMUTABLE]
    # Fully limb-driven end of the buffer: 30 mm is inside the allowance.
    ok = rc.verify_freeze(before, after, regions, [0.0, 0.9799, 0.0, 0.0])
    assert ok["verdict"] == "PASS"
    # Barely limb-driven: the same 30 mm is a violation.
    bad = rc.verify_freeze(before, after, regions, [0.0, 0.10, 0.0, 0.0])
    assert bad["verdict"] == "FAIL"
    assert bad["checks"]["positions"]["violating_vertices"][0]["vertex"] == 1


def test_negative_control_topology_change_stops_the_comparison():
    """An index correspondence that does not exist must not be invented."""
    before = _record()
    after = copy.deepcopy(before)
    after["vertices"] = 5
    result = rc.verify_freeze(before, after, IMMUTABLE_4, SHARES_0)
    assert result["verdict"] == "FAIL"
    assert result["checks"]["topology"]["pass"] is False
    assert "index for index" in result["why"]
    assert "positions" not in result["checks"]


def test_negative_control_a_rewritten_uv_FAILS():
    before = _record()
    after = copy.deepcopy(before)
    after["uvs"]["UVMap"][3] = (0.9, 0.9)
    result = rc.verify_freeze(before, after, IMMUTABLE_4, SHARES_0)
    assert result["verdict"] == "FAIL"
    assert result["checks"]["uvs"]["pass"] is False
    assert result["checks"]["uvs"]["violating_loops"][0]["loop"] == 3


def test_negative_control_a_flipped_normal_FAILS():
    before = _record()
    after = copy.deepcopy(before)
    after["normals"][0] = (0.0, 0.0, -1.0)
    result = rc.verify_freeze(before, after, IMMUTABLE_4, SHARES_0)
    assert result["verdict"] == "FAIL"
    assert result["checks"]["normals"]["pass"] is False
    assert result["checks"]["normals"]["violating_vertices"][0][
        "angle_deg"] == pytest.approx(180.0, abs=1e-3)


def test_negative_control_a_changed_material_FAILS():
    before = _record()
    after = copy.deepcopy(before)
    after["materials"] = ["Something_Else"]
    result = rc.verify_freeze(before, after, IMMUTABLE_4, SHARES_0)
    assert result["verdict"] == "FAIL"
    assert result["checks"]["materials"]["pass"] is False


def test_negative_control_a_reweighted_vertex_group_FAILS():
    before = _record()
    after = copy.deepcopy(before)
    after["vertex_groups"]["Chest"][1] = 0.4
    result = rc.verify_freeze(before, after, IMMUTABLE_4, SHARES_0)
    assert result["verdict"] == "FAIL"
    assert result["checks"]["vertex_groups"]["pass"] is False
    assert result["checks"]["vertex_groups"]["violating"][0]["vertex"] == 1


def test_negative_control_one_rewritten_shape_key_delta_FAILS():
    """A face that moves wrong only when an expression fires.

    No still render would ever show this, which is exactly why the
    freeze checks every key individually rather than a digest of all of
    them.
    """
    before = _record()
    after = copy.deepcopy(before)
    after["shape_keys"]["blink"][2] = (0.0, 0.0, 0.005)
    result = rc.verify_freeze(before, after, IMMUTABLE_4, SHARES_0)
    assert result["verdict"] == "FAIL"
    keys = result["checks"]["shape_keys"]
    assert keys["pass"] is False
    row = next(r for r in keys["per_key"] if r["key"] == "blink")
    assert row["max_delta_vertex"] == 2
    assert row["offending_vertices"][0]["vertex"] == 2


def test_the_basis_is_checked_as_a_key_in_its_own_right():
    """A rewritten Basis re-bases all 61 deltas and cancels out of them."""
    before = _record()
    after = copy.deepcopy(before)
    after["shape_keys"]["__BASIS__"][1] = (1.0, 0.0, 0.004)
    result = rc.verify_freeze(before, after, IMMUTABLE_4, SHARES_0)
    assert result["verdict"] == "FAIL"
    row = next(r for r in result["checks"]["shape_keys"]["per_key"]
               if r["key"] == "__BASIS__")
    assert row["offending_vertices"][0]["vertex"] == 1


def test_weight_explainability_is_a_signal_and_never_the_verdict():
    """The check the brief says is NOT sufficient stays out of the vote.

    Here every moved vertex carries limb weight, so explainability is
    perfectly happy -- and the freeze still FAILS, because the vertex is
    in the immutable region and moved 5 mm. That is the exact scenario
    `region_freeze.py` warns about: a torso vertex with a small
    accidental shoulder weight moving substantially.
    """
    before = _record()
    after = copy.deepcopy(before)
    after["positions"][3] = (3.0, 0.0, 0.005)
    shares = [0.001] * 4
    result = rc.verify_freeze(before, after, IMMUTABLE_4, shares)
    assert result["checks"]["weight_explainability"]["unexplained"] == 0
    assert result["checks"]["weight_explainability"]["signal_only"] is True
    assert "pass" not in result["checks"]["weight_explainability"]
    assert result["verdict"] == "FAIL"


# ---------------------------------------------------------------------
# 5. Q2. The hypothesis must be able to come back NO.
# ---------------------------------------------------------------------

def test_the_falsification_criteria_are_registered_as_literals():
    h = rc.SHOULDER_ROOT_HYPOTHESIS
    assert h["T2_girdle_is_low_for_the_torso"][
        "predicted_if_causal_deficit_mm"] == 50.0
    assert h["T4_intervention"][
        "predicted_if_causal_follow_fraction"] == 0.50
    assert h["T4_intervention"]["sweep_mm"] == [10.0, 25.0, 50.0, 100.0]
    assert "T3 and T4" in h["verdict_rule"]
    for key in ("T1_gap_is_anomalous", "T2_girdle_is_low_for_the_torso",
                "T3_rig_is_low_for_its_own_mesh", "T4_intervention"):
        assert "falsified_if" in h[key]


def test_the_canonical_shoulder_rule_is_the_repos_own():
    """Carried from `blender_scripts/builder/v2/rings.py:136`.

    Imported and compared rather than restated, so the control cannot
    quietly become a number this lane made up.
    """
    from blender_scripts.builder.v2 import rings

    body = {"height_m": 1.75, "leg_length": 1.0, "arm_length": 1.0,
            "head_scale": 1.0, "build": "average", "figure": "androgynous",
            "shoulder_width": 1.0, "chest": 1.0, "waist": 1.0,
            "hip_width": 1.0}
    landmarks = rings.landmarks(body)
    z = landmarks["z"]
    expected = rc.canonical_v2_shoulder_z(z["upperchest"], z["neckbase"],
                                          landmarks["s"])
    assert z["shoulder"] == pytest.approx(expected, abs=1e-12)
    assert z["shoulder"] > z["upperchest"]


def test_the_canonical_rig_gives_shoulder_and_upperarm_the_same_z():
    """T1's control, read out of `skeleton2.py` rather than asserted.

    Both bones take `z_sh`, so the canonical separation is 0.000 mm and
    Zyvrax's 1.43 mm cannot be anomalous by comparison with it.
    """
    source = (REPO_ROOT / "blender_scripts" / "builder" / "v2"
              / "skeleton2.py").read_text(encoding="utf-8")
    assert '"head": (side_sign * lm["shoulder_joint_x"] * 0.28, 0.0, z_sh)' \
        in source
    assert '"head": (sj, 0.0, z_sh)' in source


def test_t1_is_falsified_when_the_canonical_gap_is_no_bigger():
    t1 = rc.score_t1(1.4265, canonical_gap_mm=0.0)
    assert t1["falsified"] is True
    assert t1["pass"] is False
    assert rc.score_t1(1.0, canonical_gap_mm=40.0)["pass"] is True


def test_t3_passes_only_when_the_rig_hangs_below_its_own_cap():
    close = rc.score_t3(cap_top_z_mm=1309.0, joint_z_mm=1196.0,
                        cap_radius_mm=128.0)
    assert close["gap_mm"] == pytest.approx(113.0)
    assert close["limit_mm"] == pytest.approx(192.0)
    assert close["pass"] is False
    far = rc.score_t3(cap_top_z_mm=1500.0, joint_z_mm=1196.0,
                      cap_radius_mm=128.0)
    assert far["pass"] is True


def test_t4_needs_every_step_of_the_sweep_to_follow():
    good = rc.score_t4([{"dz_mm": d, "follow_fraction": 0.97}
                        for d in (10, 25, 50, 100)])
    assert good["pass"] is True
    mixed = rc.score_t4([{"dz_mm": 10, "follow_fraction": 0.97},
                         {"dz_mm": 100, "follow_fraction": 0.10}])
    assert mixed["pass"] is False
    assert mixed["min_follow_fraction"] == 0.10
    assert rc.score_t4([])["pass"] is False


@pytest.mark.parametrize("t3_pass,t4_pass,expect", [
    (True, True, "SUPPORTED"),
    (True, False, "FALSE"),
    (False, True, "FALSE"),
    (False, False, "FALSE"),
])
def test_the_verdict_rule_is_exactly_as_registered(t3_pass, t4_pass, expect):
    verdict = rc.shoulder_root_verdict(
        {"pass": False}, {"pass": True},
        {"pass": t3_pass}, {"pass": t4_pass})
    assert verdict["verdict"] == expect


def test_a_dead_lever_is_decisive_whatever_else_passed():
    """T4 failing means FALSE even with T1, T2 and T3 all in favour.

    A root that does not move the cap is not the cause of a low cap, and
    the rule says so before any evidence was taken rather than after.
    """
    verdict = rc.shoulder_root_verdict(
        {"pass": True}, {"pass": True}, {"pass": True}, {"pass": False})
    assert verdict["verdict"] == "FALSE"
    assert verdict["decided_by"] == "T4_intervention"


def test_a_working_lever_on_a_correct_root_is_still_FALSE():
    """The measured outcome on all three builds, as a unit test.

    T4 passed at a follow fraction of 0.97 and T3 failed: the lever
    works and there is nothing wrong for it to correct.
    """
    verdict = rc.shoulder_root_verdict(
        {"pass": False}, {"pass": True}, {"pass": False}, {"pass": True})
    assert verdict["verdict"] == "FALSE"
    assert verdict["decided_by"] == "T3_rig_is_low_for_its_own_mesh"
    assert "not MISPLACED" in verdict["why"]


# ---------------------------------------------------------------------
# 6. Read-only, and no second definition
# ---------------------------------------------------------------------

SOURCE = (MOTION / "region_contract.py").read_text(encoding="utf-8")


def _called_attributes(source):
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func,
                                                     ast.Attribute):
            out.add(node.func.attr)
    return out


@pytest.mark.parametrize("call", ["save_mainfile", "save_as_mainfile",
                                  "save_homefile"])
def test_the_contract_module_never_writes_to_the_subject(call):
    assert call not in _called_attributes(SOURCE)


def test_the_intervention_restores_the_pose_it_applied():
    """A pose is never saved into the file, and never left behind."""
    assert "pb.location = saved" in SOURCE
    assert '"pose_restored": True' in SOURCE
