"""The candidate and the anatomy travel separately, and the eyes read the
CANDIDATE's descriptor.

Found 2026-09-29: `tools/lb_motion measure lord-z-arm-v4` resolved the
anatomy contract's avatar id (`lord-z`) and handed THAT to the sweeps as
`--avatar`. `eye_sweep` then read `manifests/lord-z.json` -- the product
manifest, eye look ENABLED with 15/12/15/16 limits -- while the candidate
under test (`manifests/lord-z-arm-v4.json`) ships `eye_look.enabled =
false`. Every fixture below is a configuration that WOULD have been read
wrong, asserted to be read right or refused.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from factory.motion import gates as gates_mod  # noqa: E402
from factory.motion import sweep  # noqa: E402

DISABLED = ("lord-z-arm-v4", "lord-z-v1", "lord-z-replay-r1")


def manifest(name):
    return json.loads(
        (REPO / "manifests" / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- data

@pytest.mark.parametrize("name", DISABLED)
def test_the_candidate_manifests_ship_eye_look_disabled(name):
    descriptor = sweep.descriptor_from_manifest(manifest(name))
    assert descriptor["eye_look"]["enabled"] is False


def test_the_product_manifest_is_the_enabled_one_that_used_to_be_read():
    plan = sweep.eye_plan(sweep.descriptor_from_manifest(manifest("lord-z")))
    assert plan["enabled"] is True
    assert plan["limits"] == {"up": 15.0, "down": 12.0,
                              "inner": 15.0, "outer": 16.0}


# ------------------------------------------------------------ identity

def test_matching_lineage_and_declared_anatomy_pass():
    m = manifest("lord-z-arm-v4")
    anatomy = json.loads((REPO / "contracts/anatomy/lord-z.json")
                         .read_text(encoding="utf-8"))
    out = sweep.check_sweep_identity(
        m, "lord-z-arm-v4", "lord-z",
        anatomy_path=REPO / "contracts" / "anatomy" / "lord-z.json",
        anatomy_contract=anatomy)
    assert out["lineage"] == "lord-z-arm-v4"
    assert out["anatomy_avatar"] == "lord-z"


def test_a_manifest_for_another_lineage_is_refused():
    # The exact old mistake: the anatomy avatar's manifest read as if
    # it were the candidate's.
    with pytest.raises(sweep.SweepConfigError, match="lord-z-arm-v4"):
        sweep.check_sweep_identity(manifest("lord-z"), "lord-z-arm-v4",
                                   "lord-z")


def test_an_anatomy_that_is_not_the_declared_one_is_refused():
    m = manifest("lord-z-arm-v4")
    with pytest.raises(sweep.SweepConfigError, match="declares anatomy"):
        sweep.check_sweep_identity(
            m, "lord-z-arm-v4", "lord-zyvrax",
            anatomy_path=REPO / "contracts" / "anatomy"
            / "lord-zyvrax.json")


def test_a_contract_that_belongs_to_another_avatar_is_refused():
    m = copy.deepcopy(manifest("lord-z-arm-v4"))
    m["rig"].pop("anatomy_contract", None)
    with pytest.raises(sweep.SweepConfigError, match="belongs to"):
        sweep.check_sweep_identity(
            m, "lord-z-arm-v4", "lord-z",
            anatomy_contract={"avatar_id": "lord-zyvrax"})


def test_launcher_identity_for_the_real_candidate():
    import lb_motion
    identity = lb_motion.sweep_identity(
        REPO, manifest("lord-z-arm-v4"), "lord-z-arm-v4")
    assert identity["lineage"] == "lord-z-arm-v4"
    assert identity["anatomy_avatar"] == "lord-z"
    assert Path(identity["manifest_path"]).name == "lord-z-arm-v4.json"


def test_launcher_refuses_a_manifest_that_is_not_the_lineages():
    import lb_motion
    with pytest.raises(SystemExit, match="REFUSED"):
        lb_motion.sweep_identity(REPO, manifest("lord-z"), "lord-z-arm-v4")


def test_launcher_passes_candidate_and_anatomy_separately():
    text = (REPO / "tools" / "lb_motion.py").read_text(encoding="utf-8")
    assert '"--anatomy-avatar"' in text
    assert '"--lineage"' in text and '"--manifest"' in text
    assert '"--avatar", sweep_avatar' not in text


# ------------------------------------------------------------ eye plan

def test_disabled_descriptor_withholds_exactly_the_limit_gates():
    plan = sweep.eye_plan(
        sweep.descriptor_from_manifest(manifest("lord-z-arm-v4")),
        fallback_shell="Beeruz_Body")
    assert plan["enabled"] is False and plan["limits"] is None
    assert plan["shell"] == "Beeruz_Body"
    assert "body mesh" in plan["shell_source"]
    assert set(plan["withheld_gates"]) == {
        "eye_worst_gaze", "eye_convergence", "lid_follow"}


def test_enabled_without_limits_is_refused_not_borrowed():
    with pytest.raises(sweep.SweepConfigError, match="limits"):
        sweep.eye_plan({"eye_look": {"enabled": True}})
    with pytest.raises(sweep.SweepConfigError, match="limits"):
        sweep.eye_plan({"eye_look": {"enabled": True,
                                     "limits": {"up": 1.0}}})


def test_descriptor_named_shell_beats_the_fallback():
    plan = sweep.eye_plan(
        sweep.descriptor_from_manifest(manifest("lord-z")),
        fallback_shell="Other")
    assert plan["shell"] == "Beeruz_Body"


SURVEY = {
    "sides": {
        "Left": {"rest_gaze": {"outward_deg": 19.7797},
                 "recession_mm": -0.4992,
                 "eyeball": {"centre_off_pivot_mm": 0.5262,
                             "triangles": 624},
                 "lid_follow": {"LookUp": {
                     "present": True, "driven_by_descriptor": True,
                     "fraction_of_required": 0.3939}}},
        "Right": {"rest_gaze": {"outward_deg": 19.7797},
                  "recession_mm": -0.4992,
                  "eyeball": {"centre_off_pivot_mm": 0.5262,
                              "triangles": 624}},
    },
    "gaze_envelope": {
        "Left": {"outward_at_outer_limit_deg": 35.7797,
                 "outward_at_inner_limit_deg": 4.7797},
        "Right": {"outward_at_outer_limit_deg": 35.7797,
                  "outward_at_inner_limit_deg": 4.7797}},
    "symmetry": {"bone_head_mirror_mm": 0.0},
}


def test_enabled_keeps_every_fact():
    facts = sweep.analyse_eye_survey(SURVEY)
    plan = {"enabled": True}
    assert sweep.withhold_limit_facts(facts, plan) is facts
    assert facts["worst_outward_deg"] == 35.7797
    assert facts["min_lid_follow_fraction"] == 0.3939


def test_disabled_drops_only_the_limit_facts_and_says_why():
    facts = sweep.analyse_eye_survey(SURVEY)
    kept = sweep.withhold_limit_facts(facts, {"enabled": False})
    for gone in sweep.EYE_LIMIT_FACTS:
        assert gone not in kept
    for stays in ("max_rest_outward_deg", "worst_recession_mm",
                  "max_pivot_off_centre_mm", "bone_head_mirror_mm",
                  "rest_outward_delta_deg"):
        assert kept[stays] == facts[stays]
    assert "NOT_APPLICABLE" in kept["withheld_why"]


def _evaluate(name, facts):
    return gates_mod.GATE_LIBRARY[name].evaluate(
        {"eyes": facts})["status"]


def test_disabled_gate_outcomes_enabled_versus_disabled_versus_mismatch():
    enabled = sweep.analyse_eye_survey(SURVEY)
    disabled = sweep.withhold_limit_facts(dict(enabled), {"enabled": False})
    # limit-dependent: measured when enabled, UNMEASURED when disabled
    for gate in sweep.EYE_GATES_DESCRIPTOR_LIMITS:
        assert _evaluate(gate, enabled) != gates_mod.UNMEASURED
        assert _evaluate(gate, disabled) == gates_mod.UNMEASURED
    # geometry: identical verdict either way
    for gate in sweep.EYE_GATES_DESCRIPTOR_INDEPENDENT:
        assert _evaluate(gate, enabled) == _evaluate(gate, disabled)
        assert _evaluate(gate, disabled) != gates_mod.UNMEASURED


def test_the_dependency_split_matches_the_gates_own_inputs():
    """Traced, not asserted by hand: a gate is limit-dependent exactly
    when one of the facts it NEEDS is a limit fact."""
    limit_needs = {f"eyes.{k}" for k in sweep.EYE_LIMIT_FACTS}
    for name in sweep.EYE_GATES_DESCRIPTOR_LIMITS:
        assert set(gates_mod.GATE_LIBRARY[name].needs) & limit_needs
    for name in sweep.EYE_GATES_DESCRIPTOR_INDEPENDENT:
        assert not set(gates_mod.GATE_LIBRARY[name].needs) & limit_needs
    eye_gates = {n for n in gates_mod.GATE_LIBRARY
                 if n.startswith("eye_") or n == "lid_follow"}
    assert eye_gates == (set(sweep.EYE_GATES_DESCRIPTOR_LIMITS)
                         | set(sweep.EYE_GATES_DESCRIPTOR_INDEPENDENT))


def test_the_contract_declares_no_not_applicable_eye_gate():
    """The mechanism exists in `GateSet`; no motion contract uses it for
    the eye gates, so the harness must not invent applicability."""
    for name in ("vrchat-humanoid-hand-5", "vrchat-humanoid-hand-4"):
        data = json.loads((REPO / "contracts" / "motion"
                           / f"{name}.json").read_text(encoding="utf-8"))
        assert not data["not_applicable"]
        for gate in sweep.EYE_GATES_DESCRIPTOR_LIMITS:
            assert gate in data["required_gates"]
