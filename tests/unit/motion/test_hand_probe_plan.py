"""The Unity hand probe drives the digits the ANATOMY declares, and its
acceptance is separate from its execution.

Codex, 2026-09-26: `MotionProbe.cs` hard-coded `FourDigits` and never drove
or read either Ring chain of the five-digit Lord Z while Unity mapped them
both, and the run said PASS. These are the negative cases that would have
caught it, plus the four-digit case that must keep working.
"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import pytest

from factory.motion import handprobe as H

REPO = Path(__file__).resolve().parents[3]
PROBE_CS = REPO / "unity" / "bridge" / "MotionProbe.cs"
FBX = "f" * 64
FRAME = {"thumb_pad_to_distal_head_mm": 9.0, "partner_pad_to_distal_head_mm": 11.0}
# hand-plan-4: the selected pinch carries its own whole-chain check, and it is
# the cleanest contact among the refined starts
CHAIN = {"chain_cross_check": {"edge_triangle_crossings": 0, "thumb_chain_to_partner_chain_mm": 1.2}}


def _replay_manifest():
    m = json.loads((REPO / "manifests" / "lord-z-replay-r1.json").read_text(encoding="utf-8"))
    m["rig"]["anatomy_contract"] = "contracts/anatomy/lord-z.json"
    return m


def _zyvrax_manifest():
    return json.loads((REPO / "manifests" / "lord-zyvrax.json").read_text(encoding="utf-8"))


def _report(plan, sha, curl=90.0):
    keys = ["%s.%s" % (h["side"], d["name"]) for h in plan["hands"] for d in h["digits"]]
    names = sorted({d["name"] for h in plan["hands"] for d in h["digits"]})
    digits = {k: {"curl_deg": curl, "complete": True, "joint_deg": "30,30,30", "distal_head": "0.10,0.20,0.30"}
              for k in keys}
    opened = {k: {"curl_deg": 20.0, "complete": True, "joint_deg": "7,7,6", "distal_head": "0.10,0.24,0.33"}
              for k in keys}
    poses = [{"sweep": "hand.fist", "digits_driven": list(names), "digits": copy.deepcopy(digits)},
             {"sweep": "hand.open", "digits_driven": list(names), "digits": opened}]
    for n in names:
        iso = {k: {"curl_deg": (curl if k.endswith("." + n) else 0.0), "complete": True} for k in keys}
        poses.append({"sweep": "hand.curl." + n, "digits_driven": [n], "digits": iso})
    # limb-runtime-1: every planned limb step swept (DigitFacts runs on every step), and
    # the runtime surface recorded
    for st in plan.get("limb_steps") or []:
        poses.append({"sweep": st["sweep"], "muscles_driven": len(st["muscles"]), "digits_driven": [],
                      "digits": copy.deepcopy(digits)})
    return {"schema": "af-unity-motion/1", "result": "PASS", "errors": [],
            "probe_version": H.PROBE_VERSION,
            "binding": {"hand_plan": {"sha256": sha}, "model_assets": [{"sha256": FBX}]},
            "digit_mapping": {"required_unmapped": [], "unexpected_mapped": []},
            "sweep": {"poses": poses},
            "runtime_mesh": {"recorded": True, "pose_count": len(poses), "renderer_count": 1},
            "pinch": {"sides": {h["side"]: {"validated": True,
                                            "best": dict(FRAME, **CHAIN, gap_mm=1.2, penetration_mm=0.4, start=0),
                                            "refined_starts": [dict(FRAME, **CHAIN, gap_mm=1.2,
                                                                    penetration_mm=0.4, start=0)],
                                            "rest": dict(FRAME, gap_mm=60.0, penetration_mm=0.0)}
                                for h in plan["hands"]}}}


@pytest.fixture
def five():
    plan = H.hand_plan(REPO, _replay_manifest())
    return plan, "a" * 64


def _pose(report, name):
    return next(p for p in report["sweep"]["poses"] if p["sweep"] == name)


# --- the plan comes from anatomy -------------------------------------------

def test_the_five_digit_plan_requires_ring_on_both_sides(five):
    plan, _ = five
    for hand in plan["hands"]:
        assert [d["name"] for d in hand["digits"]] == ["Thumb", "Index", "Middle", "Ring", "Little"]
    assert plan["pinch"] == {"enabled": True, "thumb": "Thumb", "partner": "Index"}
    assert plan["anatomy"]["path"] == "contracts/anatomy/lord-z.json"


def test_a_four_digit_anatomy_is_a_legitimate_four_digit_plan():
    plan = H.hand_plan(REPO, _zyvrax_manifest())
    for hand in plan["hands"]:
        assert "Ring" not in [d["name"] for d in hand["digits"]]
    report = _report(plan, "b" * 64)
    verdict = H.evaluate(report, plan, "b" * 64, {"fbx_sha256": FBX})
    assert verdict["acceptance"] == "ACCEPTED", verdict["failures"]


def test_no_anatomy_contract_refuses_rather_than_assuming_a_hand():
    m = _replay_manifest()
    m["rig"].pop("anatomy_contract")          # lord-z-replay-r1 has no contract of its own
    with pytest.raises(H.HandPlanError, match="will not assume a hand"):
        H.hand_plan(REPO, m)


def test_a_required_digit_the_manifest_does_not_map_refuses():
    m = _replay_manifest()
    m["rig"]["human_bones"] = [b for b in m["rig"]["human_bones"] if "Ring" not in b["human"]]
    with pytest.raises(H.HandPlanError, match="LeftRingProximal is required"):
        H.hand_plan(REPO, m)


def test_a_mapped_digit_the_anatomy_does_not_declare_refuses():
    m = _zyvrax_manifest()
    m["rig"]["human_bones"] = list(m["rig"]["human_bones"]) + [
        {"human": "LeftRingProximal", "bone": "LeftRingProximal"}]
    with pytest.raises(H.HandPlanError, match="declares no Ring digit"):
        H.hand_plan(REPO, m)


# --- acceptance ------------------------------------------------------------

def test_a_complete_five_digit_report_is_accepted(five):
    plan, sha = five
    v = H.evaluate(_report(plan, sha), plan, sha, {"fbx_sha256": FBX})
    assert (v["execution"], v["acceptance"]) == ("COMPLETED", "ACCEPTED"), v["failures"]


def test_ring_omitted_from_every_hand_pose_is_rejected(five):
    """The attempt-8 defect: Ring mapped, never driven, never read."""
    plan, sha = five
    r = _report(plan, sha)
    for p in r["sweep"]["poses"]:
        p["digits_driven"] = [d for d in p["digits_driven"] if d != "Ring"]
        p["digits"] = {k: v for k, v in p["digits"].items() if not k.endswith(".Ring")}
    r["sweep"]["poses"] = [p for p in r["sweep"]["poses"] if p["sweep"] != "hand.curl.Ring"]
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert v["execution"] == "COMPLETED" and v["acceptance"] == "REJECTED"
    joined = " ".join(v["failures"])
    assert "does not drive Ring" in joined
    assert "Left.Ring" in joined and "Right.Ring" in joined
    assert "no isolated curl step for Ring" in joined


def test_a_ring_that_is_driven_but_does_not_move_is_rejected(five):
    plan, sha = five
    r = _report(plan, sha)
    for p in r["sweep"]["poses"]:
        for k in ("Left.Ring", "Right.Ring"):
            p["digits"][k]["curl_deg"] = 0.0
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert v["acceptance"] == "REJECTED"
    assert any("Left.Ring curls 0.0 deg in a fist" in f for f in v["failures"])
    assert any("Right.Ring curls 0.0 deg when driven alone" in f for f in v["failures"])


def test_a_ring_that_only_moves_with_its_neighbour_is_rejected(five):
    plan, sha = five
    r = _report(plan, sha)
    _pose(r, "hand.curl.Little")["digits"]["Left.Ring"]["curl_deg"] = 80.0
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert any("driving Little alone also curls another Left digit" in f for f in v["failures"])


def test_unity_mapping_a_digit_the_anatomy_lacks_is_rejected():
    plan = H.hand_plan(REPO, _zyvrax_manifest())
    r = _report(plan, "b" * 64)
    r["digit_mapping"]["unexpected_mapped"] = ["LeftRingProximal"]
    v = H.evaluate(r, plan, "b" * 64, {"fbx_sha256": FBX})
    assert v["acceptance"] == "REJECTED"


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r.update(probe_version="old"), "probe version"),
    (lambda r: r["binding"]["hand_plan"].update(sha256="c" * 64), "not produced from this hand plan"),
    (lambda r: r["binding"].update(model_assets=[{"sha256": "d" * 64}]), "not the exported FBX"),
])
def test_a_report_not_bound_to_this_plan_probe_and_candidate_is_rejected(five, mutate, needle):
    plan, sha = five
    r = _report(plan, sha)
    mutate(r)
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert v["acceptance"] == "REJECTED" and any(needle in f for f in v["failures"])


def test_execution_and_acceptance_are_reported_separately(five):
    plan, sha = five
    r = _report(plan, sha)
    r["result"], r["errors"] = "FAILED", ["while sweeping: boom"]
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert (v["execution"], v["acceptance"]) == ("FAILED", "REJECTED")
    missing = H.evaluate(None, plan, sha)
    assert (missing["execution"], missing["acceptance"]) == ("NOT_RUN", "UNMEASURED")


@pytest.mark.parametrize("best,needle", [
    (dict(FRAME, gap_mm=20.0, penetration_mm=0.0), "pads come within 20.00 mm"),
    (dict(FRAME, gap_mm=0.1, penetration_mm=5.0), "5.00 mm penetration"),
    # the first surface run: vertices baked ~100x small, near the origin,
    # 'contact' everywhere -- the frame check is what refuses it
    ({"gap_mm": 0.088, "penetration_mm": 0.525, "thumb_pad_to_distal_head_mm": 1070.6,
      "partner_pad_to_distal_head_mm": 1068.1}, "not in the bones' frame"),
    ({}, "not measured on the surface"),
])
def test_a_pinch_that_does_not_close_on_the_surface_is_rejected(five, best, needle):
    plan, sha = five
    r = _report(plan, sha)
    r["pinch"]["sides"]["Right"]["best"] = best
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert v["acceptance"] == "REJECTED" and any(needle in f for f in v["failures"])


# --- the probe source ------------------------------------------------------

def test_the_probe_carries_no_digit_list_of_its_own():
    code = PROBE_CS.read_text(encoding="utf-8")
    assert not re.search(r"string\[\]\s+FourDigits\s*=", code)
    assert "-afHandPlan" in code


def test_the_probe_version_matches_the_plan_writer():
    code = PROBE_CS.read_text(encoding="utf-8")
    m = re.search(r'const string ProbeVersion = "([^"]+)"', code)
    assert m and m.group(1) == H.PROBE_VERSION


def test_the_pinch_rows_are_attached_after_they_are_complete():
    """`JsonObj.Set` serialises a child when it is attached. The first run of
    the surface pinch attached each side's row first and reported `{}` for
    both sides, so acceptance read "not measured" (verify-16e0b1eb-20260926T223924Z)."""
    code = PROBE_CS.read_text(encoding="utf-8")
    assert "sides.Set(side, row);" not in code
    assert "foreach (var kv in rows) sides.Set(kv.Key, kv.Value);" in code


# --- an authored Humanoid range must stay where it was put --------------------

def _probe(rows, census):
    return {"sweep": {"poses": rows}, "muscles": {"steps": [{"sweep": k, "matched": v} for k, v in census.items()]}}


def test_a_contained_limit_change_leaves_every_other_row_and_the_rest_identical():
    census = {"unity.rest": [], "arm.forward": ["Left Arm Front-Back"], "hand.curl.Thumb": ["Left Thumb 1 Stretched"]}
    before = _probe([{"sweep": "unity.rest", "wrist_left": "0,1,2"}, {"sweep": "arm.forward", "wrist_left": "1,1,2"},
                     {"sweep": "hand.curl.Thumb", "thumb_index_tip_left_m": 0.10}], census)
    after = _probe([{"sweep": "unity.rest", "wrist_left": "0,1,2"}, {"sweep": "arm.forward", "wrist_left": "1,1,2"},
                    {"sweep": "hand.curl.Thumb", "thumb_index_tip_left_m": 0.07}], census)
    s = H.limit_change_scope(before, after, ["Left Thumb 1 Stretched"])
    assert s["contained"] and s["rest_unchanged"]
    assert s["rows_driving_authored"]["hand.curl.Thumb"]["thumb_index_tip_left_m"] == {"before": 0.10, "after": 0.07}


def test_a_limit_change_that_moves_the_rest_pose_is_not_contained():
    census = {"unity.rest": []}
    before = _probe([{"sweep": "unity.rest", "wrist_left": "0,1,2"}], census)
    after = _probe([{"sweep": "unity.rest", "wrist_left": "0,1,2.01"}], census)
    s = H.limit_change_scope(before, after, ["Left Thumb 1 Stretched"])
    assert not s["contained"] and not s["rest_unchanged"]


# --- Codex 2026-09-27: stationary open digits, incomplete chains, unvalidated contact

def test_a_digit_that_stays_still_in_the_open_hand_is_rejected(five):
    plan, sha = five
    r = _report(plan, sha)
    _pose(r, "hand.open")["digits"]["Left.Ring"]["curl_deg"] = 0.4
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert v["acceptance"] == "REJECTED"
    assert any("Left.Ring stays at rest in an open hand" in f for f in v["failures"])


def test_an_open_hand_that_barely_differs_from_the_fist_is_rejected(five):
    plan, sha = five
    r = _report(plan, sha)
    _pose(r, "hand.open")["digits"]["Right.Index"]["distal_head"] = "0.10,0.203,0.30"   # 3 mm from the fist
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert any("Right.Index opens only 3.0 mm away from its fist" in f for f in v["failures"])


def test_a_thumb_that_rotates_the_other_way_from_rest_is_not_mistaken_for_still(five):
    """Fist and open sit on OPPOSITE sides of rest; equal rotation magnitudes
    (109 vs 81 deg on the real Left thumb) are 28 deg apart as numbers and ~50 mm
    apart as positions. The position is what is judged."""
    plan, sha = five
    r = _report(plan, sha)
    _pose(r, "hand.fist")["digits"]["Left.Thumb"]["curl_deg"] = 109.2
    _pose(r, "hand.open")["digits"]["Left.Thumb"]["curl_deg"] = 80.7
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert not any("Left.Thumb" in f for f in v["failures"]), v["failures"]


@pytest.mark.parametrize("record", [
    {"complete": False, "joint_deg": "30,null,30", "curl_deg": None},
    {"complete": True, "joint_deg": "30,null,30", "curl_deg": 60.0},
])
def test_an_incomplete_chain_is_rejected(five, record):
    plan, sha = five
    r = _report(plan, sha)
    _pose(r, "hand.fist")["digits"]["Left.Little"] = record
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert v["acceptance"] == "REJECTED"
    assert any("INCOMPLETE chain for Left.Little" in f for f in v["failures"])


def test_a_pinch_whose_contact_controls_failed_is_rejected(five):
    plan, sha = five
    r = _report(plan, sha)
    r["pinch"]["sides"]["Left"]["validated"] = False
    r["pinch"]["sides"]["Left"]["controls"] = {"passed": False, "outside_controls_read_as_separation": 3}
    v = H.evaluate(r, plan, sha, {"fbx_sha256": FBX})
    assert any("UNVALIDATED" in f for f in v["failures"])
