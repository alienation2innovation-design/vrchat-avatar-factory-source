"""The ACTIVE-MISSION record is DERIVED from live authority, never from recency, a branch name, a worktree name or an old plan (record_not_live).

On 2026-10-11 the factory identified Lord Z correctly but resumed a stale appearance target.  Every test below is a record that WOULD have fooled a recency/name-based resume, asserted to refuse, beside a positive control."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from factory.avatar import active_mission as AM
from factory.chronicle import iteration as IT
from tests.unit.chronicle.conftest import make_authority_repo

pytestmark = pytest.mark.record_not_live

REPO = Path(__file__).resolve().parents[3]
DIAMOND = "0d7bce3a5c632679e776efb0de4094bca6660dc7ed1782e78333279beca47048"
LEAF = "df1d92626aad7b7632c6ae08aee363d217cc171bc97a0ff1a83e5c5b8e34f3c1"
CAND_BYTES = b"lord z candidate bytes"
CAND = hashlib.sha256(CAND_BYTES).hexdigest()
MAIN = {"toplevel": "C:/Projects/vrchat-avatar-factory", "branch": "m1", "linked_worktree": False}


def load(p):
    return json.loads((REPO / p).read_text("utf-8"))


def world(tmp_path):
    root = make_authority_repo(tmp_path / "repo")
    (root / "avatar-projects/lord-z").mkdir(parents=True)
    shutil.copy(REPO / "avatar-projects/lord-z/PROJECT.json", root / "avatar-projects/lord-z/PROJECT.json")
    shutil.copytree(REPO / "assets/reference/lord-z", root / "assets/reference/lord-z")
    cand = root / "builds/_work/lord-z/candidate.blend"
    cand.parent.mkdir(parents=True)
    cand.write_bytes(CAND_BYTES)
    return root, cand


def plan(root, source=CAND):
    return IT.open_iteration(root, "lord-z", kind="plan", subject="sale completion", scope="wrist/hand repair", source_sha256=source)


def contract(root, **over):
    doc = load("contracts/reference/lord-z-final-target.json")
    doc.update(over)
    (root / "contracts/reference/lord-z-final-target.json").write_text(json.dumps(doc), "utf-8")


def derive(root, cand, git=MAIN, **kw):
    return AM.derive(root, git=git, candidate_hint=str(cand), **kw)


# ------------------------------------------------------------------------------------------------ positive control
def test_the_active_mission_names_every_field_and_why_it_is_current(tmp_path):
    root, cand = world(tmp_path)
    p = plan(root)
    rec = derive(root, cand)
    assert rec["status"] == "CURRENT", rec["problems"]
    assert rec["product"] == "lord-z" and rec["lineage"] == "lord-z-full-rebuild-v1" and rec["mission"] == "AF-R15"
    assert rec["candidate"]["sha256"] == CAND and rec["candidate"]["path"] == str(cand)
    assert rec["appearance_target"]["sha256"] == DIAMOND and rec["appearance_target"]["path"].endswith("astral-diamond-tile.png")
    assert rec["reference_contract"]["path"] == "contracts/reference/lord-z-final-target.json" and len(rec["reference_contract"]["sha256"]) == 64
    assert rec["plan"]["id"] == p["iteration_id"] and rec["writer"] is None and rec["checkout"]["branch"] == "m1"
    assert rec["last_completed_stage"] is None and "NONE" in rec["next_authorized_stage"] and rec["timestamp"]
    assert {"product", "candidate", "appearance_target", "reference_contract", "plan", "writer", "checkout", "last_completed_stage", "next_authorized_stage"} <= set(rec["why"])
    deps = {d.get("what") for d in rec["supersession_dependencies"]}
    assert "final-target" in deps and "meshy-master-blend" in deps
    text = AM.render(rec)
    assert "ACTIVE MISSION: CURRENT" in text and DIAMOND in text and "marijuana leaf" in text and "ALLOWED" in text
    assert AM.require_current(root, "lord-z", git=MAIN, candidate_hint=str(cand))["status"] == "CURRENT"


def test_the_candidate_path_is_found_by_hash_and_rehashed_never_by_recency(tmp_path):
    root, cand = world(tmp_path)
    plan(root)
    assert AM.derive(root, git=MAIN)["status"] == "MISMATCH"                          # no recorded path re-hashes to the candidate
    newer = root / "builds/_work/lord-z/newer-candidate.blend"
    newer.write_bytes(b"a newer file that is not the bound candidate")
    os.utime(newer, (time.time() + 100, time.time() + 100))
    rec = derive(root, newer)                                                          # a newer file offered as the candidate does not re-hash to the plan's sha
    assert any("no recorded path re-hashes" in p for p in rec["problems"])


def test_ship_pointer_resolves_exact_source_without_legacy_build_scan(tmp_path, monkeypatch):
    root, cand = world(tmp_path)
    plan(root)
    ship = root / "avatar-projects/lord-z/ship"
    ship.mkdir()
    pointer = ship / "SHIP-CANDIDATE-z4p.json"
    pointer.write_text(json.dumps({"current": str(cand), "current_sha256": CAND}), "utf-8")
    original = Path.glob

    def no_build_scan(path, pattern):
        assert pattern != "**/CURRENT-*MASTER*.json", "known source must not recursively scan builds"
        return original(path, pattern)

    monkeypatch.setattr(Path, "glob", no_build_scan)
    rec = AM.derive(root, git=MAIN)
    assert rec["status"] == "CURRENT", rec["problems"]
    assert {str(pointer), str(cand)} <= {r["path"] for r in rec["checked_files"]}


@pytest.mark.parametrize("failure", ["bytes", "hash", "product"])
def test_ship_pointer_does_not_certify_wrong_candidate(tmp_path, failure):
    root, cand = world(tmp_path)
    plan(root)
    ship = root / "avatar-projects" / ("relay" if failure == "product" else "lord-z") / "ship"
    ship.mkdir(parents=True)
    (ship / "SHIP-CANDIDATE-z4p.json").write_text(json.dumps({
        "current": str(cand), "current_sha256": "e" * 64 if failure == "hash" else CAND}), "utf-8")
    if failure == "bytes":
        cand.write_bytes(b"changed")
    assert AM.derive(root, git=MAIN)["status"] == "MISMATCH"


def test_declared_coordinator_name_does_not_override_bound_product(tmp_path, monkeypatch):
    from factory.chronicle import writer as CW
    root, cand = world(tmp_path)
    (root / "avatar-projects/relay").mkdir()
    shutil.copy(REPO / "avatar-projects/relay/PROJECT.json", root / "avatar-projects/relay/PROJECT.json")
    plan(root)
    marker = root / CW.COORDINATING_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({"checkout": str(root), "reason": "Lead moved here"}), "utf-8")
    git = {"toplevel": str(root), "branch": "baseline/relay-producer", "linked_worktree": True}
    monkeypatch.setattr(CW, "coordinating_refusal", lambda *a: None)
    rec = derive(root, cand, git=git)
    assert rec["status"] == "CURRENT", rec["problems"]
    assert not any("canonical writer refuses" in w for w in rec["warnings"])
    assert str(marker) in {r["path"] for r in rec["checked_files"]}
    monkeypatch.setattr(CW, "coordinating_refusal", lambda *a: "copied marker / wrong checkout")
    assert derive(root, cand, git=git)["status"] == "MISMATCH"
    marker.write_text("[]", "utf-8")
    monkeypatch.undo()
    rec = derive(root, cand, git=git)
    assert rec["status"] == "MISMATCH"
    assert any("coordinating checkout" in p for p in rec["problems"])


# ------------------------------------------------------------------------------------------------ must-fail regressions
def test_must_fail__the_correct_avatar_with_a_stale_appearance_target(tmp_path):
    root, cand = world(tmp_path)
    old = load("contracts/reference/lord-z-final-target-legacy-leaf-2026-09-24.json")
    (root / "contracts/reference/lord-z-final-target.json").write_text(json.dumps({k: v for k, v in old.items() if k not in ("status", "governs", "superseded_by", "superseded_utc", "superseded_why")}), "utf-8")
    proj = json.loads((root / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    proj.pop("appearance_policy")
    (root / "avatar-projects/lord-z/PROJECT.json").write_text(json.dumps(proj), "utf-8")
    plan(root)                                                                         # the right product, lineage and candidate - under the stale leaf target
    assert derive(root, cand)["appearance_target"]["sha256"] == LEAF
    shutil.copy(REPO / "contracts/reference/lord-z-final-target.json", root / "contracts/reference/lord-z-final-target.json")   # the ruling lands in the contract
    shutil.copy(REPO / "avatar-projects/lord-z/PROJECT.json", root / "avatar-projects/lord-z/PROJECT.json")
    rec = derive(root, cand)
    assert rec["status"] == "MISMATCH" and any("STALE PLAN" in p for p in rec["problems"])
    with pytest.raises(AM.ActiveMissionRefused, match="STALE PLAN"):
        AM.require_current(root, "lord-z", git=MAIN, candidate_hint=str(cand))


def test_must_fail__an_old_plan_does_not_survive_a_target_supersession(tmp_path):
    root, cand = world(tmp_path)
    p = plan(root)
    contract(root, hierarchy=[{"rank": 1, "status": "CURRENT", "sha256": "e" * 64, "path": "assets/reference/lord-z/astral-diamond-2026-10-11/astral-diamond-tile.png"}])
    rec = derive(root, cand)
    assert rec["status"] == "MISMATCH"
    assert any("STALE PLAN" in x for x in rec["problems"])
    assert {"what": "plan " + p["iteration_id"], "bound_to": DIAMOND, "superseded_by": "e" * 64, "effect": "INVALIDATED"} in rec["supersession_dependencies"]


def test_must_fail__the_most_recently_modified_avatar_is_never_selected(tmp_path):
    root, cand = world(tmp_path)
    plan(root)                                                                         # lord-z has the open plan
    (root / "avatar-projects/relay").mkdir(parents=True)
    shutil.copy(REPO / "avatar-projects/relay/PROJECT.json", root / "avatar-projects/relay/PROJECT.json")
    later = time.time() + 500
    for f in (root / "avatar-projects/relay").rglob("*"):
        os.utime(f, (later, later))
    rec = AM.derive(root, git=MAIN, candidate_hint=str(cand))
    assert rec["status"] == "CURRENT" and rec["product"] == "lord-z"                    # relay is newer but has no authorized plan
    for relay_plan in (IT.open_iteration(root, "relay", kind="plan", subject="relay work", scope="face", source_sha256="NONE"),):
        os.utime(Path(relay_plan["dir"]) / "open.json" if relay_plan.get("dir") else root, (later + 10, later + 10)) if relay_plan.get("dir") else None
    amb = AM.derive(root, git=MAIN, candidate_hint=str(cand))
    assert amb["status"] == "AMBIGUOUS" and "never chosen by most-recent modification" in amb["reason"] and {c["product"] for c in amb["candidates"]} == {"lord-z", "relay"}
    named = AM.derive(root, product="lord-z", git=MAIN, candidate_hint=str(cand))
    assert named["status"] == "CURRENT" and named["product"] == "lord-z"


def test_must_fail__a_worktree_or_branch_named_for_another_product_is_reported_and_refuses(tmp_path):
    root, cand = world(tmp_path)
    (root / "avatar-projects/relay").mkdir(parents=True)
    shutil.copy(REPO / "avatar-projects/relay/PROJECT.json", root / "avatar-projects/relay/PROJECT.json")
    plan(root)
    misleading = {"toplevel": "C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration", "branch": "baseline/relay-producer", "linked_worktree": True}
    rec = derive(root, cand, git=misleading)
    assert rec["status"] == "MISMATCH" and any("MISLEADING CHECKOUT NAME" in p and "relay" in p and "lord-z" in p for p in rec["problems"])
    assert rec["banner"].startswith("*** THIS CHECKOUT IS NAMED FOR RELAY BUT THE ACTIVE MISSION IS LORD-Z")
    assert AM.render(rec).startswith("*** THIS CHECKOUT IS NAMED FOR RELAY")
    with pytest.raises(AM.ActiveMissionRefused, match="MISLEADING CHECKOUT NAME"):
        AM.require_current(root, "lord-z", git=misleading, candidate_hint=str(cand))
    branch_only = {"toplevel": "C:/Projects/vrchat-avatar-factory", "branch": "feature/relay-eyes", "linked_worktree": False}
    assert derive(root, cand, git=branch_only)["status"] == "MISMATCH"
    assert derive(root, cand, git=MAIN)["status"] == "CURRENT"
    assert not any("MISLEADING" in p for p in derive(root, cand, git={"toplevel": "C:/Projects/vrchat-avatar-factory/worktrees/lord-z-hands", "branch": "lord-z/hands", "linked_worktree": True})["problems"])


def test_must_fail__a_historical_construction_candidate_silently_becoming_appearance_authority(tmp_path):
    root, cand = world(tmp_path)
    plan(root)
    legacy_base = "59bfdd5f12a92fc6b8230f682a55b8e3e177fc96c5557f0bc938759d276e7b53"
    contract(root, hierarchy=[{"rank": 1, "status": "CURRENT", "sha256": legacy_base, "path": "builds/_work/lord-z/candidate.blend"}])
    rec = derive(root, cand)
    assert rec["status"] == "MISMATCH" and any("historical CONSTRUCTION candidate is the appearance authority" in p or "not the project's current motif authority" in p for p in rec["problems"])
    contract(root, hierarchy=[{"rank": 1, "status": "CURRENT", "sha256": LEAF, "path": "assets/reference/lord-beeruz/lord-z-final-target-2026-09-24.png"}])
    rec = derive(root, cand)
    assert rec["status"] == "MISMATCH" and any("forbidden appearance source" in p or "not a valid CURRENT" in p for p in rec["problems"])


def test_must_fail__a_candidate_or_lineage_that_is_not_the_plans_refuses(tmp_path):
    root, cand = world(tmp_path)
    plan(root, source="b" * 64)
    rec = derive(root, cand)
    assert rec["status"] == "MISMATCH" and any("no recorded path re-hashes" in p for p in rec["problems"])


def test_no_active_mission_is_reported_not_guessed(tmp_path):
    root, cand = world(tmp_path)
    rec = AM.derive(root, git=MAIN)
    assert rec["status"] == "NO_ACTIVE_MISSION" and "recency" in rec["reason"]
    with pytest.raises(AM.ActiveMissionRefused):
        AM.require_current(root, "lord-z", git=MAIN)


def test_the_cli_exit_codes_and_the_read_only_command(tmp_path, capsys):
    root, cand = world(tmp_path)
    assert AM.main(["--repo-root", str(root)]) == 2
    plan(root)
    assert AM.main(["--repo-root", str(root), "--product", "lord-z", "--json"]) in (0, 1)
    out = capsys.readouterr().out
    assert '"schema": "af-active-mission/1"' in out
