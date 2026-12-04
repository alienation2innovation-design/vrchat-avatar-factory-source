"""The five reference thumb axes, and why they are citable but not canonical.

Gary, 2026-09-05: *"The missing external reference axes must remain
NEVER_CANONICAL until their exact source revisions and licenses are
retrieved. They may not be reconstructed from prose or silently
guessed."*

They were retrieved. Byte-exact, at a pinned revision, and **verified
against git's own content-addressed hash** — the git blob SHA-1 of each
downloaded file was recomputed locally and matched what GitHub's contents
API reports for that path. That is the difference between having the
artefact and having a description of it.

**They are still not canonical.** The MODEL licence is MIT and was read
from the primary source; the DATASET licence — subject population,
consent basis, redistribution — remains UNKNOWN and was not retrieved.
Gary's condition was *"exact source revisions AND licenses"*, and one of
two licences is not both. `factory/techreg.py` caps `adoption_status` at
`RESEARCH` regardless of what any record claims, which is the point of
having it.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = (REPO_ROOT / "docs" / "r14" / "evidence" / "aah-retrieval"
            / "axes.json")
REGISTRY = REPO_ROOT / "assets" / "TECHNOLOGY.json"
DOFS = (REPO_ROOT / "docs" / "r14" / "evidence" / "aah-retrieval" / "dofs.csv")

PINNED_REVISION = "99ac3d066685b4beb77fc381682a700d379d51cc"


@pytest.fixture(scope="module")
def axes():
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def record():
    return json.loads(REGISTRY.read_text(
        encoding="utf-8"))["technologies"]["biomechanical-hand-model"]


def test_the_revision_is_pinned_and_the_registry_agrees(axes, record):
    """A licence verified without a pinned artefact governs nothing."""
    assert axes["source"]["pinned_revision"] == PINNED_REVISION
    assert PINNED_REVISION in record["pinned_version"]
    assert "UNPINNED" not in record["pinned_version"]


def test_the_artefacts_were_verified_by_gits_own_hash(axes):
    """Not "we downloaded something and hashed it".

    The git blob SHA-1 is `sha1("blob <len>\\0" + content)`, which is what
    GitHub reports for a path. Matching it proves the bytes are the
    repository's bytes at that revision.
    """
    art = axes["artefacts"]
    osim = art["AAH Model/LeftArmAndHand_NoMuscles.osim"]
    assert osim["bytes"] == 439862
    assert osim["git_blob_sha1"] == "64f56e99328aa5d69b9ceec80c78a89ac36070bc"
    assert len(osim["sha256"]) == 64
    assert "GIT BLOB SHA-1" in axes["verification"].upper()

    # And the committed dofs.csv is still the file that was verified.
    if DOFS.exists():
        b = DOFS.read_bytes()
        blob = hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()
        assert blob == art["AAH Model/dofs.csv"]["git_blob_sha1"]


def test_the_axes_came_from_the_artefact_and_not_from_a_summariser(axes):
    """WebFetch answers through a small model. That is not provenance.

    Recorded explicitly, because the tempting shortcut here is to read a
    number off a rendered page and call it retrieved.
    """
    method = axes["source"]["method"]
    assert "byte-exact" in method
    assert "NOT WebFetch" in method
    assert "summarising model" in method


def test_all_five_axes_are_present_and_one_is_deliberately_not_unit(axes):
    """The non-unit MCP axis was a claim with no provenance. Now it has one.

    `la_mcp1_e_f` is (0, −0.2, −1), norm 1.019804 — a hand-typed
    approximate direction, not a fitted one. The campaign had recorded
    that from a research summary; it is now read from the artefact.
    """
    a = axes["axes_left_side"]
    assert set(a) == {"la_cmc1_f_e", "la_cmc1_opp", "la_cmc1_ad_ab",
                      "la_mcp1_e_f", "la_ip1_e_f"}
    non_unit = [k for k, v in a.items() if not v["is_unit"]]
    assert non_unit == ["la_mcp1_e_f"], non_unit
    assert a["la_mcp1_e_f"]["axis"] == [0.0, -0.2, -1.0]
    assert a["la_mcp1_e_f"]["norm"] == pytest.approx(1.019804, abs=1e-6)
    for k, v in a.items():
        if k != "la_mcp1_e_f":
            assert v["is_unit"], k


def test_the_cmc_carries_a_separate_opposition_dof_per_the_source(axes):
    """The structural claim the whole campaign rests on, now first-hand.

    `dofs.csv` names cmc1_f_e, cmc1_opp (marked NEW) and cmc1_ad_ab —
    three CMC degrees of freedom, opposition among them — with one each
    at MCP and IP.
    """
    assert "cmc1_opp" in axes["what_the_dof_table_confirms"]
    assert "THREE degrees of freedom" in axes["what_the_dof_table_confirms"]
    if DOFS.exists():
        text = DOFS.read_text(encoding="utf-8")
        for dof in ("cmc1_f_e", "cmc1_opp", "cmc1_ad_ab",
                    "mcp1_e_f", "ip1_e_f"):
            assert dof in text, dof


def test_retrieval_did_not_make_it_canonical(axes, record):
    """THE POINT. Provenance is not permission.

    One of two licences is read. The dataset licence is still UNKNOWN, so
    the axes are citable and cross-checkable and may not decide anything.
    """
    assert record["adoption_status"] == "RESEARCH"
    assert record["canonical_output_dependency"] is False
    assert record["classification"] == "RESEARCH_REFERENCE"
    assert record["dataset_license"]["license"] == "UNKNOWN"
    assert "NEVER_CANONICAL" in axes["STANDING_IS_UNCHANGED"]
    assert "still NOT CANONICAL" in record["still_never_canonical_because"]


def test_what_it_unblocks_is_citation_and_not_authority(axes):
    """`z22-o4-calibration` may now cite it. It may still not be gated on."""
    note = axes["what_this_unblocks"]
    assert "does not permit the reference to DECIDE" in note
    assert "Origin.ANATOMY_PRIOR" in note
