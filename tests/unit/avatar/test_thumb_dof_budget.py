"""What Unity will actually let the thumb do, measured from HumanTrait.

`z20-humanoid-dof-feasibility` established from source that a thumb has
four muscles and none of them is a roll, and named four things it could
not settle without an editor. The Lead ran them. This file pins the
answers.

**The finding is not the grouping — it is the RANGES.**
`z20-cmc-multiaxis` proved a configuration exists that satisfies every
geometric requirement, and it needs **51.637° at the MCP and 68.846° at
the IP**. Unity's *default* limits allow **40°** on the side those
rotations actually spend. Both are over, the IP by **1.721×**.

**Corrected 2026-09-05 and the correction matters.** This file first
compared against the `+35` side at the MCP and IP. The ranges are
asymmetric — `[−40, +35]` — and `z21-humanlimit-authoring` measured that
flexion is the **negative** muscle value, so the ceiling is 40. The
overages fall from 16.532 → **11.637** and 33.695 → **28.846**.

**The CMC row is withdrawn, not re-bounded.** `Thumb Spread`'s axis is at
least **48.88°** from the palm normal, measured — so neither CMC muscle
has been *shown* to carry the fixture's palm-normal rotation, and one is
refuted. A row whose premise is gone does not get a better number.

That is not a refutation of the fixture. `HumanLimit` supports authored
per-bone limits and `useDefaultValues = true` is a choice this project
has never revisited — it is exactly blind spot 1 from
`z15-unity-gaps`, *"no muscle-range model exists at all"*, becoming
load-bearing. **Whether authored limits are acceptable to VRChat is
UNMEASURED**, and this file does not pretend otherwise.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = (REPO_ROOT / "docs" / "r14" / "evidence" / "z20-thumb-dof"
            / "thumb-dof-census.json")


@pytest.fixture(scope="module")
def census():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


def test_the_grouping_is_measured_and_there_is_no_roll_muscle(census):
    """(2,1,1) was INFERRED from ordering. It is now read from Unity.

    `dof0` is −1 on all three thumb bones: Unity offers no roll muscle
    at the thumb, which is why a rig whose opposition lives in a roll
    cannot be driven to it.
    """
    item = census["item_1_grouping"]
    assert "CONFIRMED" in item["verdict"]
    assert item["inverse_agrees_on_every_muscle"] is True

    budget = census["THE_FINDING"]["budget_vs_want"]
    assert budget["CMC"]["driven_dof_count"] == 2
    assert budget["MCP"]["driven_dof_count"] == 1
    assert budget["IP"]["driven_dof_count"] == 1


def test_the_cmc_carries_exactly_two_muscles_and_one_is_the_spread(census):
    """The fixture recommends CMC×2, MCP×1, IP×1 = 4 DOF.

    Unity carries exactly that shape. The *shape* is not the problem.
    """
    ranges = census["item_2_ranges_the_fixture_could_not_get"]
    assert ranges["Left Thumb Spread"] == [-25.0, 25.0]
    assert ranges["Left Thumb 1 Stretched"] == [-20.0, 20.0]
    assert ranges["Left Thumb 2 Stretched"] == [-40.0, 35.0]
    assert ranges["Left Thumb 3 Stretched"] == [-40.0, 35.0]


def test_the_mcp_and_ip_overages_use_the_measured_sign(census):
    """CORRECTED 2026-09-05, and the correction is the lesson.

    This file first took `unity_default_max_deg` — the PLUS side — at
    every joint. The ranges are asymmetric ([−40, +35] at the MCP and
    IP), and `z21-humanlimit-authoring` **measured** the sign: flexion is
    the NEGATIVE muscle value, so those joints spend the MIN side and the
    ceiling is 40.

        MCP  16.532 -> 11.637
        IP   33.695 -> 28.846

    Gary had already refused the simplified table as exact authority. It
    is corrected here by measurement, not by preference.
    """
    budget = census["THE_FINDING"]["budget_vs_want"]
    assert budget["MCP"]["over_by_deg"] == pytest.approx(11.637, abs=1e-3)
    assert budget["IP"]["over_by_deg"] == pytest.approx(28.846, abs=1e-3)
    for joint in ("MCP", "IP"):
        row = budget[joint]
        assert row["unity_bound_used_deg"] == 40.0, joint
        assert "NEGATIVE muscle value" in row["bound_side"], joint
        assert row["fixture_wants_deg"] > row["unity_bound_used_deg"], joint
    assert budget["IP"]["ratio"] == pytest.approx(1.721, abs=1e-3)
    assert "CORRECTION_2026_09_05" in census["THE_FINDING"]


def test_the_cmc_row_is_withdrawn_rather_than_re_bounded(census):
    """A row whose premise is refuted must not get a better number.

    `Thumb Spread`'s axis is at least 48.88° from the palm normal,
    measured. So neither CMC muscle has been *shown* to carry the
    fixture's palm-normal rotation and one is refuted — and until plan
    item 1b settles whether the palm normal lies in the CMC 2-plane at
    all, there is no CMC overage: not a wide one and not a narrow one.
    """
    cmc = census["THE_FINDING"]["budget_vs_want"]["CMC"]
    assert "MEANINGLESS AS COMPUTED" in cmc["REFUTED"]
    assert "48.88" in cmc["REFUTED"]
    assert "withdrawn" in census["THE_FINDING"]["verdict"]


def test_the_finding_states_what_it_does_not_say(census):
    """A measurement that overreaches is worse than none.

    Default limits are not the only limits Unity supports, and this
    record must carry that or it will be read as "impossible".
    """
    note = census["THE_FINDING"]["what_it_does_not_say"]
    assert "does not say the rotations are impossible" in note
    assert "UNMEASURED" in note


def test_the_projection_residual_is_measured_and_not_attributed(census):
    """A 3-axis rotation does not survive the round trip.

    Commanded 32.3776° from rest, recovered 28.2510°, residual 20.3021°.
    Whether that residual is the dropped roll, the range clamp, or both
    is NOT separated by one measurement — and the record says so instead
    of picking the flattering reading.
    """
    proj = census["item_4_projection_measured_not_reasoned"]
    assert proj["measured"] is True
    assert proj["residual_deg"] == pytest.approx(20.302120, abs=1e-4)
    assert proj["commanded_from_rest_deg"] == pytest.approx(32.3776, abs=1e-3)
    assert proj["moved_from_rest_deg"] == pytest.approx(28.2510, abs=1e-3)
    assert "is NOT claimed" in census["item_4_reading"]
