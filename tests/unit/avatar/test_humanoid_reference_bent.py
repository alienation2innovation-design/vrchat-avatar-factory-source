"""computed_tpose_swing_bent (package B EXPERIMENT): the checker holds the
reference to ITS OWN ideal -- the elbow at the MODELLED flexion, everything
else on the T-pose -- recomputed from the recorded positions.

The negative: a straight-elbow T-pose declared as the bent experiment is a
mismatch (the experiment did not apply its one variable), and the bent
figures never leak into the other computed modes."""
from __future__ import annotations

import json
from pathlib import Path

from factory.avatar import humanoid_reference as hr

REPO = Path(__file__).resolve().parents[3]
FIX = REPO / "tests" / "fixtures" / "humanoid_reference"


def test_the_mode_is_a_computed_mode():
    assert hr.COMPUTED_TPOSE_SWING_BENT in hr.COMPUTED and hr.COMPUTED_TPOSE_SWING_BENT in hr.MODES
    assert hr.DEFAULT == hr.MODELLED


def test_a_straight_tpose_declared_bent_fails_on_exactly_the_elbow_figures():
    facts = json.loads((FIX / "a-pose.solver.json").read_text(encoding="utf-8"))
    straight = hr.verify_tpose_geometry({"solver": facts, "mode": hr.COMPUTED_TPOSE_SWING})
    assert straight["ok"], straight["failures"]
    bent = hr.verify_tpose_geometry({"solver": facts, "mode": hr.COMPUTED_TPOSE_SWING_BENT})
    assert not bent["ok"]
    keys = {k for f in bent["failures"] for k in hr.BENT_ELBOW_KEYS if k in f}
    assert keys == set(hr.BENT_ELBOW_KEYS)
    assert not any("upper_arm_from_lateral" in f or "palm_normal" in f for f in bent["failures"])


def test_the_unity_emitted_bent_solve_verifies_against_its_own_ideal():
    """Positive: the live Unity solve of the synthetic A-pose in the bent mode
    (run 20260929T061420Z) -- upper arm lateral, palm down, elbow at the
    modelled flexion -- and the same positions read as a T-pose fail."""
    facts = json.loads((FIX / "a-pose-swing-bent.solver.json").read_text(encoding="utf-8"))
    assert facts["ok"] is True
    for side in ("Left", "Right"):
        assert facts["arms"][side]["reference_elbow"].startswith("bent")
    ok = hr.verify_tpose_geometry({"solver": facts, "mode": hr.COMPUTED_TPOSE_SWING_BENT})
    assert ok["ok"], ok["failures"]
    for side in ("Left", "Right"):
        assert ok["per_side"][side]["elbow_flexion_deg"] > 10
    as_tpose = hr.verify_tpose_geometry({"solver": facts, "mode": hr.COMPUTED_TPOSE_SWING})
    assert not as_tpose["ok"]


def test_the_unity_emitted_hand_carried_solve_is_a_rigid_carry_not_palm_down():
    """B4: the live Unity solve (run 20260929T065132Z) keeps the hand's bind
    rotation against the forearm; checked rotation-invariantly. The same
    positions fail as a palm-down reference, and a palm-down solve declared
    hand-carried fails the rigid-carry check."""
    facts = json.loads((FIX / "a-pose-swing-handcarried.solver.json").read_text(encoding="utf-8"))
    assert facts["ok"] is True and facts["arms"]["Left"]["reference_hand"].startswith("carried")
    ok = hr.verify_tpose_geometry({"solver": facts, "mode": hr.COMPUTED_TPOSE_SWING_HANDCARRIED})
    assert ok["ok"], ok["failures"]
    assert not hr.verify_tpose_geometry({"solver": facts, "mode": hr.COMPUTED_TPOSE_SWING})["ok"]
    palm_down = json.loads((FIX / "a-pose.solver.json").read_text(encoding="utf-8"))
    wrong = hr.verify_tpose_geometry({"solver": palm_down, "mode": hr.COMPUTED_TPOSE_SWING_HANDCARRIED})
    assert not wrong["ok"] and any("carried hand" in f for f in wrong["failures"])
