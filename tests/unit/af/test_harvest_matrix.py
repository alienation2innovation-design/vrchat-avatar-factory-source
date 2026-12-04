"""The third-party skill harvest matrix: the committed matrix validates, and every completeness rule refuses a broken row (negative controls)."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.af import harvest_matrix as HM

REPO = Path(__file__).resolve().parents[3]
DOC = json.loads((REPO / "docs/afgen/third-party-skill-harvest.json").read_text("utf-8"))


def test_the_committed_matrix_is_valid_and_complete():
    assert HM.problems(DOC) == []
    assert {r["repo_url"] for r in DOC["repos"]} == {
        "https://github.com/Unity-Technologies/skills", "https://github.com/felixchaos/vrchat-avatar-modding-skill",
        "https://github.com/ccd775/VRChatAvatarFBXOptimizer", "https://github.com/oh-ashen-one/blender-agent-skills",
        "https://github.com/lovecatisgood-sudo/3d-asset-generation-blender-unity-game-development-skills",
        "https://github.com/vladmdgolam/agent-skills", "https://github.com/AlexeyPerov/Unity-Open-MCP"}


def test_no_row_is_adapted_from_a_repo_that_does_not_permit_copying():
    no_copy = {r["repo_url"] for r in DOC["repos"] if not r["copy_permitted"]}
    assert no_copy, "the Unity companion-licence repo is expected to be NO-COPY"
    assert all(r["disposition"] != "ADAPT" for r in DOC["rows"] if r["repo_url"] in no_copy)


def test_every_hard_conflict_adapt_row_states_what_it_drops():
    hard = HM.HARD_CONFLICTS
    for r in DOC["rows"]:
        if r["disposition"] == "ADAPT" and hard & {c["conflicts_with"] for c in r["conflicting_assumptions"]}:
            assert r.get("removed_in_adaptation"), r["upstream_skill"]


def _first_adapt():
    return next(i for i, r in enumerate(DOC["rows"]) if r["disposition"] == "ADAPT")


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["rows"][_first_adapt()].update(receiving_skill=None), "receiving skill|schema"),
    (lambda d: d["rows"][_first_adapt()].update(tests_required_before_canonical=[]), "tests required|schema"),
    (lambda d: d["rows"][_first_adapt()].update(commit_sha="0" * 40), "commit_sha differs"),
    (lambda d: d["rows"][_first_adapt()].update(repo_url="https://github.com/nobody/unpinned"), "not a pinned repo"),
    (lambda d: d["repos"][0].update(commit_sha="deadbeef"), "schema"),
    (lambda d: d["rows"][_first_adapt()].update(disposition="MAYBE"), "schema"),
])
def test_a_broken_row_is_refused(mutate, match):
    d = copy.deepcopy(DOC)
    mutate(d)
    assert any(__import__("re").search(match, p) for p in HM.problems(d)), HM.problems(d)


def test_a_reject_or_research_only_row_needs_a_reason():
    d = copy.deepcopy(DOC)
    i = next(i for i, r in enumerate(d["rows"]) if r["disposition"] == "REJECT")
    d["rows"][i]["disposition_reason"] = "x"
    assert HM.problems(d)


def test_adapting_from_an_unlicensed_repo_is_refused():
    d = copy.deepcopy(DOC)
    i = _first_adapt()
    url = d["rows"][i]["repo_url"]
    next(r for r in d["repos"] if r["repo_url"] == url).update(license_spdx="NOASSERTION")
    assert any("licence does not permit" in p for p in HM.problems(d))


def test_an_override_that_matches_no_row_is_refused():
    d = copy.deepcopy(DOC)
    assert HM.apply_overrides(d, {"overrides": [{"repo_url": "https://github.com/x/y", "upstream_skill": "nope", "removed_in_adaptation": "x"}]})
