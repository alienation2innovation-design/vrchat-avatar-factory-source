"""Production recipes (Gary 2026-09-26): durable hand-production knowledge,
resolved and recorded automatically by every relevant plan and inherited by
its writers. Method transfers; verdicts never do. Negative fixtures first."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory import recipes as R

REPO = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.recipes_only_world
CAND = "c" * 64


def _write(root: Path, rel: str, text: str = "x") -> str:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return rel


def _recipe(root: Path) -> dict:
    ex = _write(root, "blender_scripts/stage.py")
    ev = _write(root, "docs/evidence.md")
    return {
        "schema": R.SCHEMA, "recipe_id": "hand-production", "version": "1.0.0",
        "applies_to": {"regions": ["hands-digits"], "keywords": ["hand", "wrist"]},
        "transfer_rule": "method only",
        "steps": [{"id": "retopo", "purpose": "p",
                   "executable": {"kind": "blender_stage", "path": ex},
                   "measure_per_candidate": ["wrist_t"],
                   "parameters": [{"name": "wrist_t", "value": 0.15, "transferable": False,
                                   "evidence": ev},
                                  {"name": "alpha", "value": 0.35, "transferable": True,
                                   "evidence": ev}]}],
        "verdicts": [{"what": "passed", "scope": "candidate", "candidate_sha256": CAND,
                      "transferable": False, "evidence": ev}],
        "known_failures": [{"what": "R2050", "why": "self-intersections", "evidence": ev}],
    }


def _install(root: Path, doc: dict) -> Path:
    path = root / "contracts" / "recipes" / f"{doc['recipe_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_a_valid_recipe_loads_and_resolves_by_region_and_by_word(tmp_path):
    _install(tmp_path, _recipe(tmp_path))
    assert [r["recipe_id"] for r in R.applicable(tmp_path, regions=["hands-digits"])] == \
        ["hand-production"]
    assert R.applicable(tmp_path, text="rebuild the Hands of kairo")[0]["applies_because"] \
        == "keyword hand"
    assert R.applicable(tmp_path, regions=["torso"], text="replay the torso") == []


@pytest.mark.parametrize("mutate,needle", [
    (lambda d: d["verdicts"][0].update(scope="product"), "never transfers"),
    (lambda d: d["verdicts"][0].update(transferable=True), "transferable: false"),
    (lambda d: d["verdicts"][0].update(candidate_sha256="abc"), "candidate_sha256"),
    (lambda d: d["steps"][0]["parameters"][0].update(transferable=None), "whether it transfers"),
    (lambda d: d["steps"][0].update(measure_per_candidate=[]), "not listed under measure"),
    (lambda d: d["steps"][0].pop("measure_per_candidate"), "must be explicit"),
    (lambda d: d["steps"][0]["executable"].update(path="blender_scripts/gone.py"), "does not exist"),
    (lambda d: d["steps"][0]["parameters"][1].update(evidence="docs/missing.md"), "does not exist"),
    (lambda d: d["steps"][0]["parameters"][1].update(evidence="builds/_work/x/report.json"),
     "cite it as {path, sha256}"),
    (lambda d: d["known_failures"][0].pop("why"), "needs what and why"),
    (lambda d: d.update(applies_to={}), "no plan"),
    (lambda d: d.pop("transfer_rule"), "transfer_rule"),
])
def test_each_untrustworthy_recipe_refuses_to_load(tmp_path, mutate, needle):
    doc = _recipe(tmp_path)
    mutate(doc)
    _install(tmp_path, doc)
    with pytest.raises(R.RecipeError, match=needle.replace("{", r"\{").replace("}", r"\}")):
        R.load_all(tmp_path)


def test_local_evidence_is_cited_by_hash_and_rehashed_when_present(tmp_path):
    doc = _recipe(tmp_path)
    report = tmp_path / "builds" / "_work" / "r.json"
    report.parent.mkdir(parents=True)
    report.write_text("{}", encoding="utf-8")
    import hashlib
    good = hashlib.sha256(b"{}").hexdigest()
    doc["steps"][0]["parameters"][1]["evidence"] = {"path": "builds/_work/r.json", "sha256": good}
    _install(tmp_path, doc)
    assert R.load_all(tmp_path)
    report.write_text('{"edited": 1}', encoding="utf-8")
    with pytest.raises(R.RecipeError, match="the recipe cites"):
        R.load_all(tmp_path)
    report.unlink()            # absent in a fresh clone: still a checkable claim
    assert R.load_all(tmp_path)


def test_one_broken_recipe_refuses_them_all(tmp_path):
    _install(tmp_path, _recipe(tmp_path))
    bad = _recipe(tmp_path)
    bad["recipe_id"] = "other"
    bad["steps"] = []
    _install(tmp_path, bad)
    with pytest.raises(R.RecipeError, match="no steps"):
        R.applicable(tmp_path, regions=["hands-digits"])


def test_the_binding_digest_moves_when_the_recipe_is_edited(tmp_path):
    _install(tmp_path, _recipe(tmp_path))
    first = R.recipe_set(tmp_path, regions=["hands-digits"])
    doc = _recipe(tmp_path)
    doc["steps"][0]["parameters"][1]["value"] = 0.4
    _install(tmp_path, doc)
    assert R.recipe_set(tmp_path, regions=["hands-digits"])["digest"] != first["digest"]


def test_the_live_hand_recipe_is_valid_and_carries_no_transferable_verdict():
    docs = {d["recipe_id"]: d for d in R.load_all(REPO)}
    hand = docs["hand-production"]
    ids = [s["id"] for s in hand["steps"]]
    for needed in ("source-generation", "source-retopology", "bilateral-construction",
                   "wrist-integration", "materials-and-bake", "digit-rig",
                   "weight-corrections", "exact-candidate-motion-verification"):
        assert needed in ids, needed
    assert hand["verdicts"] and all(v["transferable"] is False and v["scope"] == "candidate"
                                    for v in hand["verdicts"])
    assert hand["known_failures"]
    assert R.applicable(REPO, text="plan the kairo hands")[0]["recipe_id"] == "hand-production"


# --- the iteration hook: plans record, writers inherit, edits make stale ------

@pytest.fixture
def authority(tmp_path):
    from tests.unit.chronicle.conftest import make_authority_repo, git
    root = make_authority_repo(tmp_path / "repo")
    _install(root, _recipe(root))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "recipes")
    return root


def _open_plan(root, avatar, scope):
    from factory.chronicle import iteration as IT
    return IT.open_iteration(root, avatar, kind="plan", subject="work for " + avatar,
                             scope=scope, source_sha256=IT.NONE_SOURCE)


def test_a_plan_for_another_avatar_records_the_recipe_and_its_writer_inherits(authority):
    from factory.chronicle import iteration as IT
    plan = _open_plan(authority, "kairo", "build the five-digit hands")
    got = plan["recipe_set"]["recipes"]
    assert [r["recipe_id"] for r in got] == ["hand-production"]
    assert "RECIPE hand-production v1.0.0" in plan["recipe_brief"]
    assert "every verdict they cite is bound to its own candidate" in plan["recipe_brief"]
    writer = IT.open_iteration(authority, "kairo", kind="writer", subject="w",
                               parent=plan["iteration_id"])
    assert writer["recipe_set"] == plan["recipe_set"]
    assert IT.require_open(authority, "kairo")["iteration_id"] == writer["iteration_id"]


def test_a_plan_whose_work_is_not_hands_records_that_none_apply(authority):
    plan = _open_plan(authority, "kairo", "retexture the torso")
    assert plan["recipe_set"]["recipes"] == []
    assert "none apply" in plan["recipe_brief"]


@pytest.mark.parametrize("regions,text", [
    (["full-character"], "create Kairo"),
    ([], "create a new humanoid avatar named Kairo"),
    (["shoulders"], "correct the raised joint centres"),
])
def test_new_avatar_and_shoulder_plans_cannot_omit_arm_mechanics(regions, text):
    """A whole-avatar plan formerly skipped the arm process unless it said arm."""
    found = R.applicable(REPO, regions=regions, text=text)
    assert "arm-mechanics" in [r["recipe_id"] for r in found]


def test_a_recipe_edited_after_the_plan_opened_makes_it_stale(authority):
    """record_not_live: a plan's recorded recipe is a statement about what the
    recipe WAS; a writer opened after an edit must not inherit the old one."""
    from factory.chronicle import iteration as IT
    plan = _open_plan(authority, "kairo", "build the hands")
    doc = _recipe(authority)
    doc["version"] = "1.1.0"
    _install(authority, doc)
    with pytest.raises(IT.IterationError, match="was edited, added or removed"):
        IT.open_iteration(authority, "kairo", kind="writer", subject="w",
                          parent=plan["iteration_id"])


def test_a_plan_that_predates_recipes_cannot_parent_a_writer(authority):
    from factory.chronicle import iteration as IT
    plan = _open_plan(authority, "kairo", "build the hands")
    path = next((authority / "builds").rglob(f"{plan['iteration_id']}/open.json"))
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.pop("recipe_set")
    doc["receipt_digest"] = IT.receipt_digest(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(IT.IterationError, match="recorded no production recipe coverage"):
        IT.open_iteration(authority, "kairo", kind="writer", subject="w",
                          parent=plan["iteration_id"])
