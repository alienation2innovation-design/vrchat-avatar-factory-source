"""Pinch acceptance reads the WHOLE CHAINS and refuses a visibly worse selection.

Codex/Gary 2026-09-27, e98e90a6: the probe chose its pinch by smallest gap and
cross-checked only that winner; acceptance read only the pads. The Left winner
touched at gap 0 with 0.224 mm penetration and 23 chain edges crossing the
partner chain, while refined start 0 touched at 0.003 mm with no penetration
-- and the run was ACCEPTED. From hand-plan-4 every refined start carries its
own chain_cross_check and `evaluate` rejects:

  * a best with no chain check (UNMEASURED is not a pass);
  * a contact-achieving, in-frame refined start with no chain check;
  * a contact-achieving, in-frame start with strictly fewer crossings than the
    best, or equal crossings and less penetration.

There is deliberately no absolute crossing threshold; the numbers are surfaced
in the acceptance facts instead. Every case here is synthetic and NEGATIVE
unless named otherwise.
"""
from __future__ import annotations

import copy
from pathlib import Path

import pytest

from factory.motion import handprobe as H

REPO = Path(__file__).resolve().parents[3]
FBX = "f" * 64
SHA = "a" * 64
FRAME = {"thumb_pad_to_distal_head_mm": 17.8, "partner_pad_to_distal_head_mm": 13.5}

# e98e90a6 Left, refined_starts in report order (gap, penetration). Start 5 was
# the reported winner, with 23 crossings; the other starts' crossings were never
# measured, so a plausible clean start 0 stands in for what the probe now records.
E98_LEFT = [(0.003, 0.0), (0.001, 0.325), (0.01, 0.01), (0.009, 0.523), (0.002, 1.668), (0.0, 0.224)]


def _start(i, gap, pen, crossings, **extra):
    row = dict(FRAME, start=i, gap_mm=gap, penetration_mm=pen, **extra)
    if crossings is not None:
        row["chain_cross_check"] = {"edge_triangle_crossings": crossings,
                                    "thumb_chain_to_partner_chain_mm": 0.0}
    return row


def _side(starts, best_index):
    best = copy.deepcopy(starts[best_index])
    return {"validated": True, "rest": dict(FRAME, gap_mm=96.4, penetration_mm=0.0),
            "refined_starts": starts, "best": best,
            "selection_rule": "CONTACT_THEN_CROSSINGS", "ranked_starts": []}


def _clean_side():
    return _side([_start(0, 0.4, 0.0, 0), _start(1, 0.0, 0.5, 6), _start(2, 7.0, 0.0, 0)], 0)


def _report(plan, sides):
    """A report that passes every non-pinch clause (the same shape the plan
    tests use), with the given pinch sides."""
    keys = ["%s.%s" % (h["side"], d["name"]) for h in plan["hands"] for d in h["digits"]]
    names = sorted({d["name"] for h in plan["hands"] for d in h["digits"]})
    fist = {k: {"curl_deg": 90.0, "complete": True, "joint_deg": "30,30,30", "distal_head": "0.10,0.20,0.30"}
            for k in keys}
    opened = {k: {"curl_deg": 20.0, "complete": True, "joint_deg": "7,7,6", "distal_head": "0.10,0.24,0.33"}
              for k in keys}
    poses = [{"sweep": "hand.fist", "digits_driven": list(names), "digits": fist},
             {"sweep": "hand.open", "digits_driven": list(names), "digits": opened}]
    for n in names:
        poses.append({"sweep": "hand.curl." + n, "digits_driven": [n],
                      "digits": {k: {"curl_deg": (90.0 if k.endswith("." + n) else 0.0), "complete": True}
                                 for k in keys}})
    # limb-runtime-1: every planned limb step swept (DigitFacts runs on every step), and
    # the runtime surface recorded
    for st in plan.get("limb_steps") or []:
        poses.append({"sweep": st["sweep"], "muscles_driven": len(st["muscles"]), "digits_driven": [],
                      "digits": copy.deepcopy(fist)})
    return {"schema": "af-unity-motion/1", "result": "PASS", "errors": [],
            "probe_version": H.PROBE_VERSION,
            "binding": {"hand_plan": {"sha256": SHA}, "model_assets": [{"sha256": FBX}]},
            "digit_mapping": {"required_unmapped": [], "unexpected_mapped": []},
            "sweep": {"poses": poses},
            "runtime_mesh": {"recorded": True, "pose_count": len(poses), "renderer_count": 1},
            "pinch": {"sides": sides}}


@pytest.fixture
def plan():
    import json
    m = json.loads((REPO / "manifests" / "lord-z-replay-r1.json").read_text(encoding="utf-8"))
    m["rig"]["anatomy_contract"] = "contracts/anatomy/lord-z.json"
    return H.hand_plan(REPO, m)


def _evaluate(plan, left, right=None):
    return H.evaluate(_report(plan, {"Left": left, "Right": right or _clean_side()}), plan, SHA,
                      {"fbx_sha256": FBX})


# --- positive: a correct selection passes this clause ------------------------

def test_a_correct_selection_passes_and_surfaces_its_crossings(plan):
    v = _evaluate(plan, _clean_side())
    assert v["acceptance"] == "ACCEPTED", v["failures"]
    assert "pinch whole-chain cross-check and selection" in v["checked"]
    left = v["pinch"]["Left"]
    assert (left["edge_triangle_crossings"], left["penetration_mm"], left["gap_mm"]) == (0, 0.0, 0.4)


def test_an_alternative_that_never_achieved_contact_does_not_count(plan):
    """Start 2 has no crossings and no penetration, but is 7 mm away: not a pinch."""
    side = _side([_start(0, 0.2, 0.1, 3), _start(1, 7.0, 0.0, 0)], 0)
    v = _evaluate(plan, side)
    assert v["acceptance"] == "ACCEPTED", v["failures"]


def test_an_alternative_outside_the_frame_does_not_count(plan):
    out_of_frame = _start(1, 0.1, 0.0, 0)
    out_of_frame["thumb_pad_to_distal_head_mm"] = 55.0
    v = _evaluate(plan, _side([_start(0, 0.2, 0.1, 3), out_of_frame], 0))
    assert v["acceptance"] == "ACCEPTED", v["failures"]


def test_there_is_no_absolute_crossing_threshold(plan):
    """Many crossings, but no in-contact start does better: reported, not judged."""
    v = _evaluate(plan, _side([_start(0, 0.2, 0.1, 40), _start(1, 0.1, 0.3, 41)], 0))
    assert v["acceptance"] == "ACCEPTED", v["failures"]
    assert v["pinch"]["Left"]["edge_triangle_crossings"] == 40


# --- negative: the e98e90a6 shape --------------------------------------------

def test_the_e98e90a6_winner_is_rejected_when_a_cleaner_contact_exists(plan):
    crossings = [0, 4, 3, 6, 9, 23]
    starts = [_start(i, g, p, c) for i, ((g, p), c) in enumerate(zip(E98_LEFT, crossings))]
    v = _evaluate(plan, _side(starts, 5))
    assert v["acceptance"] == "REJECTED"
    worse = [f for f in v["failures"] if f.startswith("Left ") and "visibly worse" in f]
    assert worse and "start 0" in worse[0] and "23 chain crossings" in worse[0]
    # every start with fewer crossings is named, not only the first
    assert len(worse) == 5
    assert v["pinch"]["Left"]["edge_triangle_crossings"] == 23
    assert v["pinch"]["Left"]["penetration_mm"] == 0.224


def test_equal_crossings_and_less_penetration_is_a_worse_selection(plan):
    v = _evaluate(plan, _side([_start(0, 0.0, 0.224, 2), _start(1, 0.003, 0.0, 2)], 0))
    assert v["acceptance"] == "REJECTED"
    assert any("visibly worse than refined start 1" in f for f in v["failures"])


def test_equal_crossings_and_equal_penetration_is_not_worse(plan):
    """Gap is the probe's last tiebreak, not an acceptance clause."""
    v = _evaluate(plan, _side([_start(0, 0.5, 0.1, 2), _start(1, 0.1, 0.1, 2)], 0))
    assert v["acceptance"] == "ACCEPTED", v["failures"]


# --- negative: UNMEASURED is not a pass ---------------------------------------

def test_a_best_with_no_chain_check_is_rejected(plan):
    side = _clean_side()
    side["best"].pop("chain_cross_check")
    v = _evaluate(plan, side)
    assert v["acceptance"] == "REJECTED"
    assert any(f.startswith("Left ") and "UNMEASURED" in f for f in v["failures"])
    assert v["pinch"]["Left"]["edge_triangle_crossings"] is None


@pytest.mark.parametrize("bad", [None, "0", -1, True, 1.5])
def test_a_chain_check_without_a_usable_crossing_count_is_rejected(plan, bad):
    side = _clean_side()
    side["best"]["chain_cross_check"]["edge_triangle_crossings"] = bad
    v = _evaluate(plan, side)
    assert v["acceptance"] == "REJECTED"
    assert any("UNMEASURED" in f for f in v["failures"])


def test_a_hand_plan_3_report_with_the_check_only_at_the_row_is_rejected(plan):
    """The old probe put chain_cross_check beside `best`, not in it, and cross-
    checked nothing else: exactly the blind spot."""
    side = _clean_side()
    row_check = side["best"].pop("chain_cross_check")
    side["chain_cross_check"] = row_check
    for st in side["refined_starts"]:
        st.pop("chain_cross_check", None)
    v = _evaluate(plan, side)
    assert v["acceptance"] == "REJECTED"


def test_an_in_contact_start_with_no_chain_check_leaves_the_selection_unverified(plan):
    side = _side([_start(0, 0.4, 0.0, 0), _start(1, 0.1, 0.0, None)], 0)
    v = _evaluate(plan, side)
    assert v["acceptance"] == "REJECTED"
    assert any("refined start 1" in f and "UNVERIFIED" in f for f in v["failures"])


def test_no_refined_starts_leaves_the_selection_unverified(plan):
    side = _clean_side()
    side["refined_starts"] = []
    v = _evaluate(plan, side)
    assert v["acceptance"] == "REJECTED"
    assert any("cannot be verified" in f for f in v["failures"])


def test_both_sides_are_judged_independently(plan):
    starts = [_start(0, 0.003, 0.0, 0), _start(1, 0.0, 0.224, 23)]
    v = _evaluate(plan, _clean_side(), _side(starts, 1))
    assert v["acceptance"] == "REJECTED"
    assert all(f.startswith("Right ") for f in v["failures"]), v["failures"]
    assert v["pinch"]["Left"]["edge_triangle_crossings"] == 0
    assert v["pinch"]["Right"]["edge_triangle_crossings"] == 23


# --- the probe side of the same rule ------------------------------------------

def test_the_probe_selects_by_the_same_rule_and_reports_it():
    code = (REPO / "unity" / "bridge" / "MotionProbe.cs").read_text(encoding="utf-8")
    assert "private static List<int> RankPinchStarts(" in code
    assert ".Set(\"chain_cross_check\", checks[bestIdx])" in code
    assert ".Set(\"selection_rule\", rule)" in code
    assert "public float pinch_contact_mm;" in code and "public float pad_to_bone_max_mm;" in code
    # the plan the probe reads carries both thresholds
    assert {"pinch_contact_mm", "pad_to_bone_max_mm"} <= set(H.ACCEPTANCE)


def test_the_probe_writes_pose_transforms_beside_the_report():
    code = (REPO / "unity" / "bridge" / "MotionProbe.cs").read_text(encoding="utf-8")
    assert '"-pose-transforms.json"' in code
    assert code.count("RecordPoseTransforms(new JsonObj()") >= 3      # rest, sweep, pinch starts
    bridge = (REPO / "factory" / "avatar" / "bridge.py").read_text(encoding="utf-8")
    assert "-report-pose-transforms.json" in bridge


def test_a_start_past_the_penetration_limit_does_not_make_a_passing_selection_worse():
    from factory.motion.handprobe import ACCEPTANCE, pinch_selection
    th = dict(ACCEPTANCE)
    def start(i, gap, pen, n):
        return {"start": i, "gap_mm": gap, "penetration_mm": pen, "thumb_pad_to_distal_head_mm": 17.8,
                "partner_pad_to_distal_head_mm": 13.5, "chain_cross_check": {"edge_triangle_crossings": n}}
    best = start(1, 1.0, 0.4, 6)
    side = {"best": best, "refined_starts": [start(0, 0.5, 2.3, 0), best]}
    assert pinch_selection(side, th)["failures"] == []
