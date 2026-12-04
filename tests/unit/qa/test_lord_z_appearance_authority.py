"""Gary's ruling (2026-10-11, relayed by Codex): marijuana/cannabis-leaf imagery is not allowed anywhere on the sellable Lord Z; the Astral Diamond artwork replaces it; leaf-bearing candidates are legacy CONSTRUCTION bases only.

The authority source is corrected (canonical rank-1 target contract, PROJECT.json appearance policy, brief) and enforced:
  * the old leaf final target cannot resolve as the current rank-1 appearance authority;
  * a plan bound to the old target becomes stale;
  * a repair may consume 59bfdd5f as a legacy construction base but may not preserve leaf pixels/materials as required appearance;
  * leaf-bearing cuff / medallion / garment sources cannot become current appearance authority;
  * the Astral Diamond source hash is bound into every new Lord Z appearance plan (and every component authority, repair plan, coverage manifest and verdict)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from factory.avatar import carrier_baseline as CBL
from factory.avatar import component_baseline as CB
from factory.chronicle import iteration as IT
from tests.unit.chronicle.conftest import make_authority_repo
from tests.unit.qa import test_component_baseline_migration as M
from tests.unit.qa.test_component_baseline_migration import (BASE, REPAIR, TARGET_BYTES, rjob, sh, st, w, write)  # noqa: F401  (fixtures)

REPO = Path(__file__).resolve().parents[3]
DIAMOND = "0d7bce3a5c632679e776efb0de4094bca6660dc7ed1782e78333279beca47048"
LEAF_TARGET = "df1d92626aad7b7632c6ae08aee363d217cc171bc97a0ff1a83e5c5b8e34f3c1"
CAND = "59bfdd5f12a92fc6b8230f682a55b8e3e177fc96c5557f0bc938759d276e7b53"


def load(p):
    return json.loads((REPO / p).read_text("utf-8"))


# ------------------------------------------------------------------------------------------------ the corrected authority source (real files)
def test_the_canonical_rank_one_target_is_the_astral_diamond_and_the_leaf_target_is_historical():
    rt = IT.reference_target(REPO, "lord-z")
    assert rt["sha256"] == DIAMOND and rt["lineage_id"] == "lord-z-full-rebuild-v1"
    contract = load("contracts/reference/lord-z-final-target.json")
    rank1 = [h for h in contract["hierarchy"] if h["rank"] == 1]
    assert len(rank1) == 1 and rank1[0]["status"] == "CURRENT" and rank1[0]["sha256"] == DIAMOND
    leaf = [h for h in contract["hierarchy"] if h.get("sha256") == LEAF_TARGET]
    assert len(leaf) == 1 and leaf[0]["rank"] > 1 and "NEGATIVE_APPEARANCE_CONTROL" in leaf[0]["status"] and leaf[0]["governs"].startswith("NOTHING")
    legacy = load(contract["legacy_negative_control"]["contract"])
    assert "HISTORICAL_ONLY" in legacy["status"] and legacy["hierarchy"][0]["sha256"] == LEAF_TARGET and legacy["governs"] == "NO CURRENT APPEARANCE"
    assert hashlib.sha256((REPO / contract["legacy_negative_control"]["contract"]).read_bytes()).hexdigest() == contract["legacy_negative_control"]["contract_sha256"]
    assert (REPO / leaf[0]["path"]).is_file(), "the historical leaf image is preserved, never deleted"


def test_the_astral_diamond_source_is_ingested_rehashed_and_bound():
    p = REPO / "assets/reference/lord-z/astral-diamond-2026-10-11/astral-diamond-tile.png"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == DIAMOND
    ingest = load("assets/reference/lord-z/astral-diamond-2026-10-11/INGEST.json")
    assert ingest["original_sha256"] == ingest["project_sha256"] == DIAMOND and ingest["rehashed_before_copy"] and ingest["rehashed_after_copy"]
    proj = load("avatar-projects/lord-z/PROJECT.json")
    src = next(s for s in proj["sources"] if s["id"] == "astral-diamond-2026-10-11")
    assert src["sha256"] == DIAMOND and src["path"] == "assets/reference/lord-z/astral-diamond-2026-10-11/astral-diamond-tile.png" and proj["targets"] == ["astral-diamond-2026-10-11"]


def test_the_project_policy_forbids_leaves_and_supersedes_every_leaf_bearing_source():
    proj = load("avatar-projects/lord-z/PROJECT.json")
    pol = proj["appearance_policy"]
    assert pol["current_motif_authority"]["sha256"] == DIAMOND and pol["status"] == "COMPOSITE"
    assert any("leaf" in m for m in pol["forbidden_motifs"]) and LEAF_TARGET in {x["sha256"] for x in pol["forbidden_appearance_sources"]}
    by = {s["id"]: s for s in proj["sources"]}
    for sid in pol["superseded_appearance_sources"]:
        assert by[sid]["appearance_status"] == "APPEARANCE_SUPERSEDED_LEAF" and "appearance target" in by[sid]["not_usable_for"] and "construction geometry" in by[sid]["usable_for"]
    for sid in ("meshy-master-blend", "cuff-pilot-1d6a9e34", "replay-r1-accepted-e98e90a6", "replay-r1-accepted-b328e382"):
        assert sid in pol["superseded_appearance_sources"]
    assert by["final-target"]["status"].startswith("HISTORICAL_ONLY")
    assert {"leaf-medallion", "leaf-back-motif"} <= set(pol["superseded_component_names"])
    assert CAND in {x["sha256"] for x in pol["legacy_construction_bases"]}


def test_the_brief_holds_no_active_instruction_to_preserve_leaf_imagery():
    text = (REPO / "briefs/lord-z.md").read_text("utf-8")
    assert "AUTHORITY CORRECTION 2026-10-11" in text
    marks = ("SUPERSEDED", "FORBIDDEN", "forbidden", "not allowed", "NOT allowed", "no leaf", "No leaf", "HISTORICAL", "NEGATIVE", "may not", "never", "history")
    for para in text.split("\n\n"):
        if re.search(r"leaf|cannabis|marijuana", para, re.I):
            assert any(m in para for m in marks), para[:200]
    assert not re.search(r"leaf-pattern harem trousers|large leaf back motif|collar-necklace with leaf medallion|leaf/cosmic\s+motif language is the identity", text)


# ------------------------------------------------------------------------------------------------ must-fail: the stale leaf target cannot be current
def scratch_repo(tmp_path):
    root = make_authority_repo(tmp_path / "repo")
    (root / "avatar-projects/lord-z").mkdir(parents=True)
    shutil.copy(REPO / "avatar-projects/lord-z/PROJECT.json", root / "avatar-projects/lord-z/PROJECT.json")
    return root


def put_contract(root, **over):
    doc = load("contracts/reference/lord-z-final-target.json")
    doc.update(over)
    (root / "contracts/reference/lord-z-final-target.json").write_text(json.dumps(doc), "utf-8")


def test_must_fail__the_old_leaf_final_target_cannot_resolve_as_current_rank_one(tmp_path):
    root = scratch_repo(tmp_path)
    legacy = load("contracts/reference/lord-z-final-target-legacy-leaf-2026-09-24.json")
    put_contract(root, hierarchy=[{"rank": 1, "sha256": LEAF_TARGET, "role": "PRIMARY final whole-character appearance target"}])
    with pytest.raises(IT.IterationError, match="forbidden appearance source"):
        IT.reference_target(root, "lord-z")
    put_contract(root, hierarchy=[{"rank": 1, "sha256": LEAF_TARGET, "status": "HISTORICAL_ONLY / NEGATIVE_APPEARANCE_CONTROL"}])
    with pytest.raises(IT.IterationError, match="not a CURRENT appearance authority"):
        IT.reference_target(root, "lord-z")
    put_contract(root, status="HISTORICAL_ONLY", hierarchy=[{"rank": 1, "sha256": DIAMOND}])
    with pytest.raises(IT.IterationError, match="not a CURRENT"):
        IT.reference_target(root, "lord-z")
    assert legacy["hierarchy"][0]["sha256"] == LEAF_TARGET          # the preserved legacy contract still records it, as history
    (root / "contracts/reference/lord-z-final-target.json").unlink()
    assert IT.reference_target(root, "lord-z") is None               # the legacy file under another name is never read as the current contract
    shutil.copy(REPO / "contracts/reference/lord-z-final-target-legacy-leaf-2026-09-24.json", root / "contracts/reference/lord-z-final-target-legacy-leaf-2026-09-24.json")
    assert IT.reference_target(root, "lord-z") is None


def test_must_fail__a_plan_bound_to_the_old_leaf_target_becomes_stale(tmp_path):
    root = scratch_repo(tmp_path)
    old = load("contracts/reference/lord-z-final-target-legacy-leaf-2026-09-24.json")
    # the state the stale plan was opened under: the canonical contract still named the leaf image as rank 1 (and the project carried no appearance policy)
    proj = json.loads((root / "avatar-projects/lord-z/PROJECT.json").read_text("utf-8"))
    proj.pop("appearance_policy")
    (root / "avatar-projects/lord-z/PROJECT.json").write_text(json.dumps(proj), "utf-8")
    (root / "contracts/reference/lord-z-final-target.json").write_text(json.dumps({k: v for k, v in old.items() if k not in ("status", "governs", "superseded_by", "superseded_utc", "superseded_why")}), "utf-8")
    plan = IT.open_iteration(root, "lord-z", kind="plan", subject="stale", scope="wrist", source_sha256="c" * 64)
    IT.open_iteration(root, "lord-z", kind="writer", subject="run", parent=plan["iteration_id"])
    assert plan["target_sha256"] == LEAF_TARGET
    shutil.copy(REPO / "contracts/reference/lord-z-final-target.json", root / "contracts/reference/lord-z-final-target.json")      # the authority is corrected
    shutil.copy(REPO / "avatar-projects/lord-z/PROJECT.json", root / "avatar-projects/lord-z/PROJECT.json")
    with pytest.raises(IT.IterationError, match="target"):
        IT.require_open(root, "lord-z")
    fresh = IT.live_authority(root, "lord-z")
    assert fresh["target_sha256"] == DIAMOND != plan["target_sha256"]


def test_a_new_lord_z_plan_binds_the_astral_diamond_source_hash(tmp_path):
    root = scratch_repo(tmp_path)
    plan = IT.open_iteration(root, "lord-z", kind="plan", subject="diamond", scope="clothing", source_sha256="c" * 64)
    assert plan["target_sha256"] == DIAMOND
    writer = IT.open_iteration(root, "lord-z", kind="writer", subject="run", parent=plan["iteration_id"])
    assert writer["target_sha256"] == DIAMOND


# ------------------------------------------------------------------------------------------------ must-fail: component authority and repair plans (scratch component world with the same policy shape)
LEAF_SRC = "meshy_hand_budget_v1"


def policy(w, **over):
    pol = {"schema": "af-appearance-policy/1", "status": "COMPOSITE", "current_motif_authority": {"source_id": "final_target", "sha256": sh(TARGET_BYTES)},
           "forbidden_motifs": ["leaf"], "forbidden_appearance_sources": [{"sha256": sh(b"decoy target"), "source_id": "decoy_target"}],
           "superseded_appearance_sources": [LEAF_SRC], "legacy_construction_bases": []}
    pol.update(over)
    w.project(lambda d: d.update({"appearance_policy": pol}))


def test_the_motif_authority_hash_is_bound_into_the_authority_the_repair_plan_the_verdict_and_the_coverage(w):
    policy(w)
    op = w.operation(kind=REPAIR)
    assert op["info"]["motif_authority_sha256"] == sh(TARGET_BYTES)
    assert st(w)["state"] == "REPAIR_BASE_READY", st(w).get("reason")
    final = w.operation(name="final")
    cov = w.ccoverage(final)
    assert final["info"]["motif_authority_sha256"] == sh(TARGET_BYTES)
    w.gary(final["csha"], w.cbindings(final, cov))
    assert any(c["kind"] == "assembly_baseline" and c["state"] == "BASELINE_READY" for c in st(w)["candidates"]) or st(w)["state"] in ("AMBIGUOUS", "BASELINE_READY")
    bad = w.cbindings(final, cov, motif_authority_sha256="f" * 64)
    assert bad["motif_authority_sha256"] != final["info"]["motif_authority_sha256"]


@pytest.mark.parametrize("auth_over,why", [({"appearance_target": LEAF_SRC}, "appearance-superseded"), ({"appearance_sources": [LEAF_SRC]}, "appearance-superseded"),
                                            ({"appearance_sources": "x"}, "appearance_sources must be a list")])
def test_must_fail__a_leaf_bearing_source_cannot_become_current_appearance_authority(w, auth_over, why):
    policy(w)
    w.operation(auth_over=auth_over)
    s = st(w)
    assert s["state"] != "BASELINE_READY" and s["state"] != "VERIFIED_PENDING_VISUAL" and why in s["reason"], s


def test_must_fail__a_rank_one_target_that_is_not_the_projects_motif_authority_refuses(w):
    policy(w, current_motif_authority={"source_id": "decoy_target", "sha256": sh(b"decoy target")}, forbidden_appearance_sources=[])
    w.operation()
    assert "current motif authority" in st(w)["reason"]


def test_must_fail__a_forbidden_appearance_source_is_never_the_target(w):
    policy(w, forbidden_appearance_sources=[{"sha256": sh(TARGET_BYTES), "source_id": "final_target"}])
    w.operation()
    s = st(w)
    assert s["state"] != "VERIFIED_PENDING_VISUAL" and ("forbidden appearance" in s["reason"] or "forbidden" in s["reason"]), s


@pytest.mark.parametrize("appearance,why", [
    (None, "does not bind the current motif authority"),
    ({"motif_authority_sha256": "f" * 64, "leaf_preservation": "FORBIDDEN", "frozen_digest_scope": "GEOMETRY_AND_WEIGHTS"}, "does not bind the current motif authority"),
    ({"motif_authority_sha256": "MOTIF", "leaf_preservation": "ALLOWED", "frozen_digest_scope": "GEOMETRY_AND_WEIGHTS"}, "leaf_preservation FORBIDDEN"),
    ({"motif_authority_sha256": "MOTIF", "leaf_preservation": "FORBIDDEN", "frozen_digest_scope": "APPEARANCE"}, "frozen_digest_scope"),
    ({"motif_authority_sha256": "MOTIF", "leaf_preservation": "FORBIDDEN", "frozen_digest_scope": "GEOMETRY_AND_WEIGHTS", "preserved_appearance": [{"what": "garment pixels", "leaf_bearing": True}]}, "preserving leaf-bearing"),
    ({"motif_authority_sha256": "MOTIF", "leaf_preservation": "FORBIDDEN", "frozen_digest_scope": "GEOMETRY_AND_WEIGHTS", "preserved_appearance": [{"what": "cuff motif", "source_id": LEAF_SRC}]}, "preserving leaf-bearing"),
    ({"motif_authority_sha256": "MOTIF", "leaf_preservation": "FORBIDDEN", "frozen_digest_scope": "GEOMETRY_AND_WEIGHTS", "preserved_appearance": [{"what": "keep the cannabis leaf medallion material"}]}, "preserving leaf-bearing"),
    ({"motif_authority_sha256": "MOTIF", "leaf_preservation": "FORBIDDEN", "frozen_digest_scope": "GEOMETRY_AND_WEIGHTS", "preserved_appearance": "everything"}, "must be a list of objects"),
])
def test_must_fail__a_repair_may_not_preserve_leaf_pixels_or_materials_as_required_appearance(w, appearance, why):
    policy(w)
    if appearance is not None:
        appearance = {k: (sh(TARGET_BYTES) if v == "MOTIF" else v) for k, v in appearance.items()}
    plan = {"appearance": appearance} if appearance is not None else {"appearance": None}
    w.operation(kind=REPAIR, plan_over=plan)
    s = st(w)
    assert s["state"] != "REPAIR_BASE_READY" and why in s["reason"], s


def test_a_repair_may_consume_the_legacy_leaf_candidate_as_a_construction_base_with_a_leaf_free_appearance_block(w):
    policy(w, legacy_construction_bases=[{"sha256": sh(b"component-built candidate"), "usable_for": ["geometry outside the repair scope", "rigging", "measurements"],
                                         "forbidden_use": "preserving leaf pixels, materials, cuffs, medallion or back motif as required appearance"}])
    op = w.operation(kind=REPAIR, plan_over={"appearance": {"motif_authority_sha256": sh(TARGET_BYTES), "leaf_preservation": "FORBIDDEN", "frozen_digest_scope": "GEOMETRY_AND_WEIGHTS",
                                                           "preserved_appearance": [{"what": "neutral skin tone of the hands outside the repair scope", "leaf_bearing": False}]}})
    assert st(w)["state"] == "REPAIR_BASE_READY"
    assert CBL.authorize_stage(w.root, "relay", "lord_z_wrist_correction", job=rjob(w, op))["authority"] == "REPAIR_BASE_READY"
