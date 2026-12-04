"""`computed_tpose_swing_planar` (hinge-lane EXPERIMENT) and the authored hinge handed to the
bridge: the manifest rules, the frame conversion, and the geometry check.

The experiment itself was REFUTED on Lord Z (docs in the hinge lane's matrix: the humanoid
hinge did not follow the reference plane), so these tests pin what the code must keep doing
while it exists: refuse a missing hinge, never accept a hinge the mode did not ask for, convert
through the record's DECLARED frame and never an assumed one."""
import json
from pathlib import Path

import pytest

from factory.avatar import humanoid_reference as hr

REPO = Path(__file__).resolve().parents[3]
FIX = REPO / "tests" / "fixtures" / "humanoid_reference"
M = [[-1, 0, 0], [0, 0, 1], [0, -1, 0]]


def rig(mode, hinge=None):
    human = [{"human": s + slot, "bone": s + slot} for s in ("Left", "Right")
             for slot in hr.ARM_SLOTS + hr.LEG_SLOTS + tuple(d + "Proximal" for d in hr.ROW_DIGITS)]
    r = {"animation_type": "Humanoid", "human_bones": human, "humanoid_reference": mode}
    if hinge is not None:
        r["humanoid_reference_hinge"] = hinge
    return {"rig": r}


def test_planar_is_a_computed_mode_and_the_default_is_unchanged():
    assert hr.COMPUTED_TPOSE_SWING_PLANAR in hr.COMPUTED and hr.COMPUTED_TPOSE_SWING_PLANAR in hr.MODES
    assert hr.DEFAULT == hr.MODELLED


def test_planar_needs_a_finite_nonzero_hinge_on_both_sides():
    good = {"Left": [0.8, -0.6, 0.0], "Right": [0.8, 0.5, 0.0]}
    assert hr.manifest_problems(rig(hr.COMPUTED_TPOSE_SWING_PLANAR, good)) == []
    for bad in (None, {}, {"Left": [1, 0, 0]}, {"Left": [0, 0, 0], "Right": [1, 0, 0]},
                {"Left": [float("nan"), 0, 0], "Right": [1, 0, 0]}, {"Left": "x", "Right": [1, 0, 0]}):
        problems = hr.manifest_problems(rig(hr.COMPUTED_TPOSE_SWING_PLANAR, bad))
        assert problems and all("humanoid_reference_hinge" in p for p in problems if "needs" in p and "hinge" in p)


@pytest.mark.parametrize("mode", [hr.COMPUTED_TPOSE, hr.COMPUTED_TPOSE_SWING, hr.COMPUTED_TPOSE_SWING_BENT, hr.MODELLED])
def test_a_hinge_declared_for_a_mode_that_ignores_it_is_refused_not_silently_dropped(mode):
    problems = hr.manifest_problems(rig(mode, {"Left": [1, 0, 0], "Right": [1, 0, 0]}))
    assert any("only meaningful with humanoid_reference computed_tpose_swing_planar" in p for p in problems)


def hinge_record(matrix=M):
    return {"schema": "af-arm-hinge/1", "frame": {"authored_to_unity": matrix},
            "sides": {"Left": {"hinge": [-0.8182513286111021, 0.0, -0.5748606467885641]},
                      "Right": {"hinge": [-0.8483345513673956, 0.0, 0.5294605641181217]}}}


def test_reference_hinge_block_converts_through_the_declared_frame():
    block = hr.reference_hinge_block(hinge_record())
    assert block["Left"] == pytest.approx([0.818251329, -0.574860647, 0.0], abs=1e-8)
    assert block["Right"] == pytest.approx([0.848334551, 0.529460564, 0.0], abs=1e-8)
    # another declared frame gives another answer: the map is the record's, not an assumption here
    ident = hr.reference_hinge_block(hinge_record([[1, 0, 0], [0, 1, 0], [0, 0, 1]]))
    assert ident["Left"] == pytest.approx([-0.818251329, 0.0, -0.574860647], abs=1e-8)


@pytest.mark.parametrize("mutate,exc", [
    (lambda h: h["frame"].update(authored_to_unity=[[2, 0, 0], [0, 0, 1], [0, -1, 0]]), Exception),
    (lambda h: h["frame"].pop("authored_to_unity"), Exception),
    (lambda h: h["sides"]["Left"].update(hinge=[0, 0, 0]), hr.HumanoidReferenceError),
    (lambda h: h["sides"]["Right"].pop("hinge"), hr.HumanoidReferenceError),
])
def test_reference_hinge_block_refuses_a_malformed_record(mutate, exc):
    record = hinge_record()
    mutate(record)
    with pytest.raises(exc):
        hr.reference_hinge_block(record)


def test_the_planar_mode_is_checked_against_the_modelled_flexion_like_the_bent_mode():
    """Same geometry ideal as computed_tpose_swing_bent (upper arm lateral, palm down, elbow at the
    MODELLED flexion): the bent solve verifies as planar, a straight T-pose declared planar does not."""
    bent = json.loads((FIX / "a-pose-swing-bent.solver.json").read_text(encoding="utf-8"))
    assert hr.verify_tpose_geometry({"solver": bent, "mode": hr.COMPUTED_TPOSE_SWING_PLANAR})["ok"]
    straight = json.loads((FIX / "a-pose.solver.json").read_text(encoding="utf-8"))
    result = hr.verify_tpose_geometry({"solver": straight, "mode": hr.COMPUTED_TPOSE_SWING_PLANAR})
    assert not result["ok"]
    assert {k for f in result["failures"] for k in hr.BENT_ELBOW_KEYS if k in f} == set(hr.BENT_ELBOW_KEYS)
