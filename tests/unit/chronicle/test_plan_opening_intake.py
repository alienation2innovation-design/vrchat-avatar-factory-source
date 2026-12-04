"""Plan opening is the production caller of the research-inbox intake (factory/recipes/learning.ingest): ADVISORY.  Every new observation gets its one entry before the plan binds its recipes, the plan
records what the intake found, an unchanged inbox adds nothing, and an unreadable inbox or source is recorded as unknown and never stops a plan (Gary, 2026-11-05)."""
import json

from factory.chronicle import iteration as IT
from factory.recipes import learning as L


def _inbox(repo, sources, observations):
    inbox = repo / "WATCH-STATE.json"
    inbox.write_text(json.dumps({"sources": sources, "seen_observations": [{"id": o} for o in observations]}), "utf-8")
    table = L.load(repo)
    table["inbox"] = {"path": str(inbox)}
    table.setdefault("relevance", {})["vrchat-sdk"] = ["config/vrchat-environment.toml"]
    (repo / L.TABLE).parent.mkdir(parents=True, exist_ok=True)
    (repo / L.TABLE).write_text(json.dumps(table), "utf-8")
    return inbox


def _plan(repo):
    return IT.open_iteration(repo, "lord-z", kind="plan", subject="wrist", scope="wrist recovery", source_sha256=IT.NONE_SOURCE)


def test_plan_opening_gives_each_new_observation_its_entry_once_and_records_it_in_the_plan(authority_repo):
    repo = authority_repo
    _inbox(repo, [{"id": "vrchat-sdk", "status": "READ", "action_id": "sdk-9.9.9", "last_observed_entry": "9.9.9"}, {"id": "blender-releases", "status": "UNAVAILABLE"}], ["sdk-9.9.9"])
    plan = _plan(repo)
    got = plan["software_intake"]
    assert got["readable"] is True and got["new"] == ["sdk-9.9.9"] and got["unknown_sources"] == ["blender-releases"] and got["table_sha256"]
    entry = next(e for e in L.load(repo)["entries"] if e["id"] == "sdk-9.9.9")
    assert entry["disposition"] == "qualification_needed" and entry["bounded"]["trials"] == 1                  # one bounded qualification entry; nothing was installed or run
    assert "research inbox at this plan opening: read; 1 new observation(s) recorded (sdk-9.9.9)" in plan["recipe_brief"] and "blender-releases" in plan["recipe_brief"]
    assert "advisory" in plan["recipe_brief"]
    writer = IT.open_iteration(repo, "lord-z", kind="writer", subject="wrist weights", parent=plan["iteration_id"])      # the plan is still a valid parent: its own intake did not make it stale
    assert writer["software_intake"] is None
    again = IT._software_intake(repo)                                                                           # the same snapshot at the next opening: nothing new, no duplicate
    assert again["new"] == [] and again["known"] == 1 and len([e for e in L.load(repo)["entries"] if e["id"] == "sdk-9.9.9"]) == 1


def test_an_unreadable_inbox_is_recorded_as_unknown_and_the_plan_still_opens(authority_repo):
    repo = authority_repo
    _inbox(repo, [], []).unlink()                                                                               # the research source is not there
    plan = _plan(repo)
    assert plan["software_intake"]["readable"] is False and plan["software_intake"]["new"] == [] and plan["software_intake"]["unknown_sources"]
    assert "NOT READABLE" in plan["recipe_brief"] and plan["iteration_id"]


def test_a_repo_with_no_capability_table_opens_plans_as_before(authority_repo):
    plan = _plan(authority_repo)
    assert plan["software_intake"]["readable"] is False and not (authority_repo / L.TABLE).exists()            # intake wrote nothing
