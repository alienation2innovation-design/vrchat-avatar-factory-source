"""Quest budgets arrive WITH their citation, never as bare folklore.

WHY. `factory/motion/gates.py` still carries a bare `10000` for Quest
Good. The rules snapshot already names that number
(`policy.quest.commercial_target.triangles`, ENGINEERING_POLICY) and
the published Good ladder (`mobile.triangles.good`, OFFICIAL). This
suite pins the consumer that makes a caller reach through a citation
rather than inventing another constant.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from factory.motion import gates as motion_gates
from factory.vrchat import quest_budget as QB
from factory.vrchat import rules as R

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="module")
def snapshot():
    return R.latest(REPO_ROOT)


# ---------------------------------------------------------------------
# A budget is never a bare number
# ---------------------------------------------------------------------

def test_a_cited_limit_is_not_a_number(snapshot):
    pack = QB.commercial_target(snapshot)
    triangles = pack["triangles"]
    with pytest.raises(TypeError):
        int(triangles)
    with pytest.raises(TypeError):
        triangles + 1                              # noqa: B018
    assert triangles.maximum == 10000
    assert triangles.confidence == "ENGINEERING_POLICY"
    assert triangles.rule_id == "policy.quest.commercial_target.triangles"


def test_commercial_target_carries_snapshot_binding(snapshot):
    pack = QB.commercial_target(snapshot)
    block = pack["rules_binding"]
    assert block["id"] == snapshot.snapshot_id
    assert block["sha256"] == snapshot.digest
    assert len(block["sha256"]) == 64


def test_commercial_target_does_not_claim_to_be_a_vrchat_limit(snapshot):
    """ENGINEERING_POLICY must never be reported as published."""
    pack = QB.commercial_target(snapshot)
    claim = QB.compliance_claim(pack)
    assert claim["citable_as_vrchat_limit"] is False
    assert "ENGINEERING_POLICY" in claim["why_not"]
    assert pack["triangles"].citable is False


def test_official_good_rank_is_citable(snapshot):
    pack = QB.rank_budget(snapshot, "good")
    assert pack["triangles"].maximum == 10000
    assert pack["triangles"].confidence == "OFFICIAL"
    assert pack["triangles"].citable is True
    assert pack["bones"].maximum == 90
    assert pack["skinned_meshes"].maximum == 1
    claim = QB.compliance_claim(pack)
    assert claim["citable_as_vrchat_limit"] is True


def test_materials_are_absent_not_invented(snapshot):
    """The authored snapshot has no mobile.materials.* row. Inventing
    `1` here would be the same folklore the citation exists to end."""
    pack = QB.commercial_target(snapshot)
    assert "materials" not in pack
    assert "materials" in pack["absent_metrics"]
    assert pack["absent_metrics"]["materials"].startswith(
        "no rule mobile.materials")


# ---------------------------------------------------------------------
# Visibility vs commercial -- the contradiction that must survive
# ---------------------------------------------------------------------

def test_visibility_ceiling_is_medium_not_poor(snapshot):
    """A Poor (20k) avatar is invisible to a default mobile viewer."""
    vis = QB.visibility_ceiling(snapshot)
    assert vis["triangles"].maximum == 15000
    assert vis["triangles"].confidence == "DERIVED"
    assert vis["triangles"].rule_id == "mobile.design_target.triangles"
    claim = QB.compliance_claim(vis)
    assert claim["citable_as_vrchat_limit"] is False
    assert "DERIVED" in claim["why_not"]


def test_commercial_is_stricter_than_visibility(snapshot):
    commercial = QB.commercial_target(snapshot)
    visibility = QB.visibility_ceiling(snapshot)
    assert commercial["triangles"].maximum < visibility["triangles"].maximum
    assert commercial["triangles"].maximum == 10000
    assert visibility["triangles"].maximum == 15000


def test_poor_is_not_a_build_target(snapshot):
    poor = QB.rank_budget(snapshot, "poor")
    assert poor["triangles"].maximum == 20000
    with pytest.raises(QB.QuestBudgetError) as exc:
        QB.assert_usable_build_target(poor)
    assert "invisible" in str(exc.value).lower() or \
        "not a usable build target" in str(exc.value).lower()


# ---------------------------------------------------------------------
# Evaluate measured counts against a cited pack
# ---------------------------------------------------------------------

def test_evaluate_passes_inside_commercial(snapshot):
    pack = QB.commercial_target(snapshot)
    result = QB.evaluate(pack, {
        "triangles": 9999,
        "bones": 59,
        "skinned_meshes": 1,
    })
    assert result["status"] == "PASS"
    assert result["rules_binding"]["sha256"] == snapshot.digest
    assert result["checks"]["triangles"]["status"] == "PASS"
    assert result["checks"]["triangles"]["limit"] == 10000
    assert result["checks"]["triangles"]["rule_id"] == (
        "policy.quest.commercial_target.triangles")
    assert result["checks"]["triangles"]["confidence"] == (
        "ENGINEERING_POLICY")


def test_evaluate_fails_over_commercial_triangles(snapshot):
    pack = QB.commercial_target(snapshot)
    result = QB.evaluate(pack, {
        "triangles": 10001,
        "bones": 59,
        "skinned_meshes": 1,
    })
    assert result["status"] == "FAIL"
    assert result["checks"]["triangles"]["status"] == "FAIL"
    assert result["failed"] == ["triangles"]


def test_evaluate_refuses_a_metric_the_pack_does_not_cite(snapshot):
    pack = QB.commercial_target(snapshot)
    with pytest.raises(QB.QuestBudgetError) as exc:
        QB.evaluate(pack, {
            "triangles": 5000,
            "bones": 59,
            "skinned_meshes": 1,
            "materials": 1,
        })
    assert "materials" in str(exc.value)
    assert "absent" in str(exc.value).lower() or \
        "no cited" in str(exc.value).lower()


def test_evaluate_refuses_missing_required_metric(snapshot):
    pack = QB.commercial_target(snapshot)
    with pytest.raises(QB.QuestBudgetError) as exc:
        QB.evaluate(pack, {"triangles": 5000})
    msg = str(exc.value).lower()
    assert "bones" in msg or "skinned_meshes" in msg


# ---------------------------------------------------------------------
# Drift: the folklore in gates.py must still equal the citation
# ---------------------------------------------------------------------

def test_gates_quest_good_budget_limit_matches_cited_commercial(snapshot):
    """Until a later lane rewires the gate, the bare numbers and the
    cited pack must agree. Disagreement means someone edited one and
    not the other -- the exact failure mode this citation exists to
    make visible."""
    pack = QB.commercial_target(snapshot)
    gate = motion_gates.GATE_LIBRARY["quest_good_budget"]
    # Gate.needs are dotted paths; facts are nested, not flat keys.
    measured = {
        "derivative": {
            "triangles": 0,
            "skinned_meshes": 0,
            "materials": 0,
            "bones": 0,
        },
    }
    row = gate.evaluate(measured)
    assert row["status"] == "PASS"
    bare = row["limit"]
    assert bare["triangles"] == pack["triangles"].maximum
    assert bare["bones"] == pack["bones"].maximum
    assert bare["skinned_meshes"] == pack["skinned_meshes"].maximum
    # materials is folklore in the gate and ABSENT from the snapshot.
    assert bare["materials"] == 1
    assert "materials" in pack["absent_metrics"]


def test_limits_dict_never_strips_provenance(snapshot):
    """A helper that returns {metric: max} must still name the rules
    it came from -- otherwise it is a bare-number factory."""
    pack = QB.commercial_target(snapshot)
    limits = QB.limits_dict(pack)
    assert limits["values"] == {
        "triangles": 10000,
        "bones": 90,
        "skinned_meshes": 1,
    }
    assert set(limits["citations"]) == {
        "triangles", "bones", "skinned_meshes"}
    assert limits["citations"]["triangles"]["rule_id"] == (
        "policy.quest.commercial_target.triangles")
    assert limits["rules_binding"]["sha256"] == snapshot.digest


def test_unknown_rank_refuses(snapshot):
    with pytest.raises(QB.QuestBudgetError) as exc:
        QB.rank_budget(snapshot, "perfect")
    assert "perfect" in str(exc.value)


def test_load_from_repo_root_uses_latest_snapshot():
    pack = QB.commercial_target_at(REPO_ROOT)
    assert pack["triangles"].maximum == 10000
    assert pack["rules_binding"]["id"].startswith("rules-")
