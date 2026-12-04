"""Every name of the one character resolves to ONE product.

Measured 2026-09-24 by an external audit: `lord-z-v1`, `lord-zythrax`
and `lord-beerus` each resolved to a separate, EMPTY product, so a
session that asked by any of them read "no lessons" -- the exact
`lineage_split_hides_lessons` failure, one spelling over.

The line these tests hold from the other side: a spelling variant or a
release variant joins LESSON RETRIEVAL only. It is not a chronicle
member, not a lineage, and `find_contract` -- which answers "which
contract governs this id" -- is not widened by it.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from factory.avatar import identity as I
from factory.chronicle import lessons as L

REPO = Path(__file__).resolve().parents[3]

SIX = ("lord-z", "lord-z-v1", "lord-zyvrax", "lord-zythrax", "lord-beeruz",
       "lord-beerus")
DISPLAY = ("Lord Z", "Lord Zyvrax", "Lord Zythrax", "Lord Beeruz",
           "Lord Beerus", "LORD_Z_V1")


# --- the live matrix ---------------------------------------------------

@pytest.mark.parametrize("token", SIX + DISPLAY)
def test_every_name_resolves_to_the_one_product(token):
    scope = L.product_scope(REPO, token)
    assert scope["product"] == "lord-z"
    assert scope["product_id"] == "lord-z"
    assert scope["requested_as"] == token
    assert [m["avatar_id"] for m in scope["chronicles"]] == [
        "lord-z", "lord-zyvrax", "lord-beeruz"]


def test_the_six_ids_share_one_lesson_digest_live():
    digests = {t: L.retrieve(REPO, t)["lesson_set_digest"] for t in SIX}
    assert len(set(digests.values())) == 1, digests
    assert all(L.retrieve(REPO, t)["lessons"] for t in ("lord-z-v1",
                                                         "lord-zythrax",
                                                         "lord-beerus"))


def test_the_six_id_cli_matrix_reports_one_product_and_one_digest():
    """The REAL entrypoint, as a session runs it."""
    seen = {}
    for token in SIX:
        out = subprocess.run(
            [sys.executable, "-m", "tools.af.lessons", "brief", "--avatar",
             token, "--json"], cwd=REPO, capture_output=True, text=True,
            encoding="utf-8")
        assert out.returncode == 0, out.stderr
        doc = json.loads(out.stdout)
        seen[token] = (doc["product"], doc["lesson_set_digest"])
    assert {p for p, _ in seen.values()} == {"lord-z"}, seen
    assert len({d for _, d in seen.values()}) == 1, seen


# --- what each name is -------------------------------------------------

def test_lord_z_v1_is_a_release_variant_not_a_lineage():
    scope = L.product_scope(REPO, "lord-z-v1")
    assert scope["release_variant"] == "lord-z-v1"
    assert scope["matched_as"] == "release_variant"
    assert scope["lineage_id"] != "lord-z-v1"
    assert "lord-z-v1" not in [m["avatar_id"] for m in scope["chronicles"]]


def test_the_current_slug_names_the_current_lineage():
    scope = L.product_scope(REPO, "lord-z")
    assert scope["lineage_id"] == "lord-z-full-rebuild-v1"
    assert scope["current_lineage_id"] == "lord-z-full-rebuild-v1"
    assert scope["release_variant"] is None


@pytest.mark.parametrize("token", ["lord-zyvrax", "lord-beeruz",
                                   "Lord Zyvrax"])
def test_a_predecessor_name_never_claims_the_five_digit_lineage(token):
    scope = L.product_scope(REPO, token)
    assert scope["lineage_id"] != "lord-z-full-rebuild-v1"
    assert scope["historical_contract_path"] == \
        "contracts/identity/lord-zyvrax.json"


@pytest.mark.parametrize("token", ["lord-zythrax", "lord-beerus"])
def test_a_misspelling_is_not_a_chronicle_or_a_lineage(token):
    scope = L.product_scope(REPO, token)
    assert scope["matched_as"] == "spelling_variant"
    assert scope["lineage_id"] is None
    assert token not in [m["avatar_id"] for m in scope["chronicles"]]


def test_resolve_product_carries_the_named_fields():
    got = I.resolve_product(REPO, "Lord Beerus")
    for key in ("product_id", "requested_as", "lineage_id",
                "release_variant", "matched_as", "contract_path"):
        assert key in got, key
    assert got["product_id"] == "lord-z"
    assert got["requested_as"] == "Lord Beerus"


# --- what must NOT widen -----------------------------------------------

def test_find_contract_ambiguity_is_unchanged():
    with pytest.raises(I.IdentityError, match="ambiguous"):
        I.find_contract(REPO, "lord-beeruz")


@pytest.mark.parametrize("token", ["lord-zythrax", "lord-beerus",
                                   "lord-z-v1"])
def test_find_contract_is_not_widened_by_a_retrieval_variant(token):
    """A variant selects LESSONS, never a governing contract."""
    with pytest.raises(I.IdentityError):
        I.find_contract(REPO, token)


@pytest.mark.parametrize("token", ["lord-z-full-rebuild-v1",
                                   "lord-beeruz-references", "zythrax",
                                   "beerus", "lord-z-v2"])
def test_a_near_miss_still_does_not_resolve_to_lord_z(token):
    try:
        scope = L.product_scope(REPO, token)
    except L.LessonError:
        return
    assert scope["product"] != "lord-z"


def test_the_extended_contract_is_still_valid():
    contract = I.load_contract(None, REPO,
                               path=REPO / "contracts/identity/lord-z.json")
    block = contract["product_resolution"]
    assert "lord-z-v1" in [v["id"] for v in block["release_variants"]]


def test_a_variant_colliding_with_a_blocked_token_is_refused(tmp_path):
    import shutil
    for rel in ("contracts/identity", "schema"):
        shutil.copytree(REPO / rel, tmp_path / rel)
    path = tmp_path / "contracts/identity/lord-z.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["product_resolution"]["spelling_variants"]["tokens"].append(
        "lord-z-full-rebuild-v1")
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(I.IdentityError, match="not_an_avatar_id"):
        I.load_contract(None, tmp_path, path=path)
