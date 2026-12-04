"""Recipe memory enforcement: recorded evidence -> admitted lesson -> production recipe -> plan recipe_set
-> writer enforcement. Each test is a NEGATIVE fixture for a way the Relay eye failure (rejected candidate
9b97fde0) slipped through. They run on the REAL recipes and recipe-coverage contract (marker real_coverage).
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from factory.chronicle import iteration as IT
from factory.chronicle import lessons as L
from factory.chronicle import proposal as P
from factory.chronicle import review_queue as Q
from factory.recipes import coverage as CV

REPO = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.real_coverage
FIX = REPO / "tests/fixtures/relay/eye_must_fail_9b97fde0.json"
NONE = IT.NONE_SOURCE


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _carry_recipes(root: Path) -> None:
    """The real recipes + coverage contract, with every executable/evidence file they cite."""
    for rel in ("contracts/recipes", "contracts/coverage"):
        shutil.copytree(REPO / rel, root / rel, dirs_exist_ok=True)
    for rp in (REPO / "contracts/recipes").glob("*.json"):
        doc = json.loads(rp.read_text("utf-8"))
        paths = [(s.get("executable") or {}).get("path") for s in doc.get("steps", [])]
        paths += [f.get("evidence") for f in doc.get("known_failures", [])]
        paths += [v.get("evidence") for v in doc.get("verdicts", [])]
        for s in doc.get("steps", []):
            paths += [p.get("evidence") for p in s.get("parameters", [])]
        for ev in paths:
            rel = ev if isinstance(ev, str) else (ev or {}).get("path")
            if rel and not rel.startswith("builds/") and (REPO / rel).is_file():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(REPO / rel, root / rel)


@pytest.fixture
def repo(authority_repo):
    root = authority_repo
    _carry_recipes(root)
    for name, body in (("regression_fixture.py", "# holds the lesson\n"), ("evidence.md", "measured\n")):
        (root / name).write_text(body, encoding="utf-8")
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test_fixture.py").write_text("def test_holds():\n    pass\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "recipes")
    return root


def _plan(repo, avatar="relay", **kw):
    kw.setdefault("scope", "author the functional eye")
    kw.setdefault("subject", "eyes")
    return IT.open_iteration(repo, avatar, kind="plan", source_sha256=NONE, **kw)


def _lesson(key):
    return {"logical_key": key, "lesson_kind": "METHOD", "headline": "functional eye method",
            "the_general_rule": "classify the source, author clean eyeballs", "scope": "eyes",
            "evidence_path": "evidence.md",
            "enforcement": [{"check": "regression_fixture.py", "negative_regression": "tests/test_fixture.py::test_holds"}],
            "applies_to": {"kind": "general", "regions": [], "stages": []}}


# 1
def test_recorded_result_without_admission_is_not_retrievable(repo):
    lane = repo / "lane-out"
    ev = P.propose(lane, avatar_id="relay", event_type="note", actor_type="worker", status="REPORTED",
                   headline="the functional eye method that worked", logical_key="note:eye-method")
    queued = Q.pending(repo, "relay")
    assert [e["event"]["event_id"] for e in queued] == [ev["event_id"]]          # entered the Lead queue automatically
    assert queued[0]["trust"] == "UNTRUSTED_EVIDENCE"
    got = L.retrieve(repo, "relay")
    assert "eye-method" not in json.dumps(got["lessons"])                        # not memory until admitted
    assert "UNREVIEWED" in Q.brief(repo, "relay") or "REVIEW QUEUE" in Q.brief(repo, "relay")
    with pytest.raises(Q.QueueError):                                            # an uncited disposition resolves nothing
        Q.resolve(repo, "relay", queued[0]["entry_id"], "ADMITTED:not-a-real-event")
    Q.resolve(repo, "relay", queued[0]["entry_id"], "NON_TRANSFERABLE:one candidate's measurement only")
    assert Q.pending(repo, "relay") == []


# 2
def test_successful_region_close_requires_retention_disposition(repo):
    plan = _plan(repo)
    writer = IT.open_iteration(repo, "relay", kind="writer", subject="eye", parent=plan["iteration_id"])
    base = {"schema": IT.CLOSE_SCHEMA, "none_declared": True, "reason": "nothing corrected in this run"}
    for decl, msg in (({**base}, "outcome"),
                      ({**base, "outcome": "SUCCESS"}, "retention"),
                      ({**base, "outcome": "SUCCESS", "retention": [{"method": "m", "disposition": "NOPE"}]}, "disposition"),
                      ({**base, "outcome": "SUCCESS",
                        "retention": [{"method": "m", "disposition": "ADMIT_LESSON", "ref": "no-such-event"}]}, "ADMIT_LESSON"),
                      ({**base, "outcome": "SUCCESS",
                        "retention": [{"method": "m", "disposition": "UPDATE_RECIPE", "ref": "functional-eyes@deadbeef"}]}, "UPDATE_RECIPE"),
                      ({**base, "outcome": "SUCCESS",
                        "retention": [{"method": "m", "disposition": "NON_TRANSFERABLE_WITH_REASON", "reason": "short"}]}, "reason")):
        with pytest.raises(IT.IterationError, match=msg):
            IT.close_iteration(repo, "relay", writer["iteration_id"], decl)
    recipe_ref = "functional-eyes@" + CV.R.load(repo, "contracts/recipes/functional-eyes.json")["_sha256"][:12]
    IT.close_iteration(repo, "relay", writer["iteration_id"],
                       {**base, "outcome": "SUCCESS",
                        "retention": [{"method": "clean eyeball authoring", "disposition": "UPDATE_RECIPE", "ref": recipe_ref}]})


# 3
def test_missing_required_recipe_refuses_eye_plan(repo):
    (repo / "contracts/recipes/functional-eyes.json").unlink()
    with pytest.raises(IT.IterationError, match="functional-eyes"):
        _plan(repo, regions=["eyelids"])
    with pytest.raises(IT.IterationError, match="functional-eyes"):
        _plan(repo, regions=["face"], scope="prepare the face")


# 4
def test_empty_recipe_resolution_cannot_authorize_required_region(repo):
    # a coverage contract that declares nothing required would authorise anything: it must itself be invalid
    doc = json.loads((repo / "contracts/coverage/recipe-coverage.json").read_text("utf-8"))
    for c in doc["categories"]:
        if c["id"] == "eyes":
            c["required_recipes"] = []
    (repo / "contracts/coverage/recipe-coverage.json").write_text(json.dumps(doc), "utf-8")
    with pytest.raises(IT.IterationError, match="COVERED but requires no recipe"):
        _plan(repo, regions=["eyes"])
    # undeclared region and an unclassifiable plan both refuse rather than resolve to nothing
    _carry_recipes(repo)
    with pytest.raises(IT.IterationError, match="declared in no recipe-coverage category"):
        _plan(repo, regions=["bowtie"])
    with pytest.raises(IT.IterationError, match="no declared region"):
        _plan(repo, scope="general tidy", subject="tidy")
    with pytest.raises(IT.IterationError, match="GAP"):
        _plan(repo, regions=["tail"], scope="tail pivot", subject="tail")                         # a gap must be acknowledged by name
    plan = _plan(repo, regions=["tail"], scope="tail pivot", subject="tail", acknowledge_gaps=["appendages"])
    assert plan["recipe_set"]["coverage"]["recipe_gaps"][0]["category"] == "appendages"


# 5
def test_new_required_recipe_stales_open_plan(repo):
    plan = _plan(repo, regions=["eyelids"])
    IT.open_iteration(repo, "relay", kind="writer", subject="eye", parent=plan["iteration_id"])
    assert IT.require_production_writer(repo, "relay", "relay_eye_author")["parent"] == plan["iteration_id"]
    p = repo / "contracts/recipes/functional-eyes.json"
    doc = json.loads(p.read_text("utf-8"))
    doc["version"] = "1.0.1"
    p.write_text(json.dumps(doc, indent=1), "utf-8")
    with pytest.raises(IT.IterationError, match="recipe or the coverage contract was edited"):
        IT.require_production_writer(repo, "relay", "relay_eye_author")
    # the coverage contract itself is also bound
    _carry_recipes(repo)
    cov = repo / "contracts/coverage/recipe-coverage.json"
    d = json.loads(cov.read_text("utf-8"))
    d["version"] = "1.0.1"
    cov.write_text(json.dumps(d), "utf-8")
    with pytest.raises(IT.IterationError, match="coverage contract was edited"):
        IT.require_production_writer(repo, "relay", "relay_eye_author")


# 6
def test_cross_product_method_transfers_through_recipe(repo):
    a = _plan(repo, "relay", regions=["eyelids"])
    assert [r["recipe_id"] for r in a["recipe_set"]["recipes"]] == ["functional-eyes"]
    IT.close_iteration(repo, "relay", a["iteration_id"], {"schema": IT.CLOSE_SCHEMA, "none_declared": True, "reason": "plan only"})
    b = _plan(repo, "lord-z", regions=["eyelids"], scope="lord z eyelids", subject="eyelids")     # another product inherits the METHOD
    assert [r["recipe_id"] for r in b["recipe_set"]["recipes"]] == ["functional-eyes"]
    assert b["recipe_set"]["recipes"][0]["sha256"] == a["recipe_set"]["recipes"][0]["sha256"]


# 7
def test_lineage_verdict_does_not_transfer(repo):
    doc = CV.R.load(repo, "contracts/recipes/functional-eyes.json")
    assert doc["verdicts"] == []                                                # no verdict rides on the method
    for rid in ("hand-production", "arm-mechanics"):
        for v in CV.R.load(repo, f"contracts/recipes/{rid}.json")["verdicts"]:
            assert v["transferable"] is False and v["scope"] == "candidate"
    bad = json.loads((repo / "contracts/recipes/functional-eyes.json").read_text("utf-8"))
    bad["verdicts"] = [{"what": "relay eyes PASS", "scope": "lineage", "candidate_sha256": "9" * 64,
                        "transferable": True, "evidence": "evidence.md"}]
    problems = CV.R.problems(repo, bad)
    assert any("never transfers" in p for p in problems) and any("transferable: false" in p for p in problems)


# 8
def test_production_writer_requires_current_open_plan(repo):
    with pytest.raises(IT.IterationError, match="no OPEN writer"):
        IT.require_production_writer(repo, "relay", "relay_eye_author")
    with pytest.raises(SystemExit, match="REFUSED"):
        IT.cli_gate(repo, "relay", "relay_eye_author", invocation={"tool": "relay_eye_author"})   # the authoring CLI gate
    plan = _plan(repo, regions=["eyelids"])
    with pytest.raises(IT.IterationError, match="no OPEN writer"):              # a plan alone authorises no writer
        IT.require_production_writer(repo, "relay", "relay_eye_author")
    writer = IT.open_iteration(repo, "relay", kind="writer", subject="eye", parent=plan["iteration_id"])
    assert IT.require_production_writer(repo, "relay", "relay_eye_author")["iteration_id"] == writer["iteration_id"]
    # an undeclared stage refuses; a plan that did not bind the eye recipe cannot run an eye stage
    with pytest.raises(SystemExit, match="REFUSED"):
        IT.cli_gate(repo, "relay", "relay_mystery_stage", invocation={"tool": "x"})
    IT.close_iteration(repo, "relay", writer["iteration_id"],
                       {"schema": IT.CLOSE_SCHEMA, "none_declared": True, "reason": "nothing", "outcome": "ABANDONED"})
    IT.close_iteration(repo, "relay", plan["iteration_id"], {"schema": IT.CLOSE_SCHEMA, "none_declared": True, "reason": "nothing"})
    plan2 = _plan(repo, regions=["tail"], scope="tail", subject="tail", acknowledge_gaps=["appendages"])
    IT.open_iteration(repo, "relay", kind="writer", subject="tail", parent=plan2["iteration_id"])
    with pytest.raises(SystemExit, match="functional-eyes"):
        IT.cli_gate(repo, "relay", "relay_eye_author", invocation={"tool": "relay_eye_author"})


# 9
def test_rejected_eye_9b97fde0_remains_must_fail():
    from factory.qa import eye_routing as ER
    fx = json.loads(FIX.read_text("utf-8"))
    assert fx["candidate_sha256"] == ER.REJECTED_CANDIDATE_SHA256 and fx["candidate_sha256"].startswith("9b97fde0")
    assert {m["class"] for m in fx["must_fail"]} == set(ER.MUST_FAIL_CLASSES)
    assert set(fx["forbidden_reuse"]) == {"eyeball texture transfer", "projected-eye atlas"}
    with pytest.raises(ER.RoutingRefused):
        ER.require_clean_texture_method(ER.PAINTED, "rejected_projected_eye_atlas")
    rec = json.loads((REPO / "contracts/recipes/functional-eyes.json").read_text("utf-8"))
    assert any("9b97fde0" in f["what"] for f in rec["known_failures"])


def test_every_registered_writer_region_is_covered():
    """Audit regression: no PROJECT.json writer may name a region/stage the coverage contract does not declare."""
    assert CV.audit(REPO)["unmapped_writers"] == []
