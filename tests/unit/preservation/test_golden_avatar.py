"""The approved avatar must survive the plumbing.

Gary's rule: a CONTROL-PLANE change -- the Chronicle, the Supervisor,
the writer lease -- must PROVE it left avatar content alone. It touches
thirty-nine authoring modules, and the approved head and body are the
most expensive artefacts in the project: hand-authored, visually
approved, and living in a 19 GB gitignored tree with one copy.

If an infrastructure change alters avatar content unexpectedly, that is
not a surprise to reconcile later. FAIL CLOSED. Do not integrate.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from factory import preservation as P

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------
# 1 - the live tree: the avatar is where we left it
# ---------------------------------------------------------------------

def test_a_golden_baseline_exists():
    """Captured while the avatar was known-good, before any writer was
    converted. Without it there is nothing to compare against and the
    certification refuses."""
    baseline = P.load_baseline(REPO_ROOT)
    assert baseline is not None, (
        "no golden baseline. Capture one with "
        "`python -m factory.preservation --capture` while the avatar is "
        "known-good.")
    assert baseline["schema"] == P.GOLDEN_SCHEMA


def test_the_live_tree_still_certifies_no_avatar_change():
    """THE test. Every control-plane commit must keep this green."""
    baseline = P.load_baseline(REPO_ROOT)
    if baseline is None:
        pytest.skip("no baseline captured yet")
    report = P.certify(REPO_ROOT, baseline)
    assert report["verdict"] == P.CERTIFIED, {
        "failed": report["failed"],
        "unmeasured": report["unmeasured"],
        "detail": [c for c in report["conditions"]
                   if c["status"] != P.PASS],
    }


def test_the_baseline_covers_the_things_that_define_the_avatar():
    baseline = P.load_baseline(REPO_ROOT)
    if baseline is None:
        pytest.skip("no baseline captured yet")
    assert baseline["master_pointer_sha256"]
    assert baseline["master"]["recorded_sha256"]
    assert baseline["master"]["on_disk_sha256"]
    assert baseline["approved_artifacts"], "no approval artefact captured"
    assert baseline["product_contract_count"] >= 10


# ---------------------------------------------------------------------
# 2 - every condition can actually fail
# ---------------------------------------------------------------------

def base():
    return {
        "schema": P.GOLDEN_SCHEMA, "avatar_id": "lord-zyvrax",
        "master_pointer_sha256": "a" * 64,
        "master": {"path": "m.blend", "recorded_sha256": "b" * 64,
                   "on_disk_sha256": "b" * 64, "chain_length": 5},
        "approved_artifacts": {"agents/approved/x.json": "c" * 64},
        "product_contracts": {"contracts/motion/m.json": "d" * 64},
        "product_contract_count": 1,
    }


def certify_against(before, after, monkeypatch):
    monkeypatch.setattr(P, "capture_baseline",
                        lambda *a, **k: after)
    return P.certify(REPO_ROOT, before)


def test_a_moved_master_pointer_fails(monkeypatch):
    after = base()
    after["master_pointer_sha256"] = "f" * 64
    report = certify_against(base(), after, monkeypatch)
    assert report["verdict"] == P.REFUSED
    assert "MASTER_POINTER_UNCHANGED" in report["failed"]


def test_rewritten_master_bytes_fail_even_when_the_pointer_agrees(
        monkeypatch):
    """A pointer that still says the right thing about a file somebody
    rewrote is worse than useless."""
    after = base()
    after["master"]["on_disk_sha256"] = "9" * 64
    report = certify_against(base(), after, monkeypatch)
    assert report["verdict"] == P.REFUSED
    assert "PROMOTED_MASTER_BYTES_UNCHANGED" in report["failed"]
    assert "PROMOTED_MASTER_DIGEST_UNCHANGED" not in report["failed"], \
        "the recorded digest is unchanged; only the bytes moved"


def test_a_promotion_during_a_control_plane_change_fails(monkeypatch):
    after = base()
    after["master"]["chain_length"] = 6
    report = certify_against(base(), after, monkeypatch)
    assert "NO_PROMOTION_OCCURRED" in report["failed"]


def test_an_edited_approval_artefact_fails(monkeypatch):
    """Editing one is forging a human decision."""
    after = base()
    after["approved_artifacts"]["agents/approved/x.json"] = "e" * 64
    report = certify_against(base(), after, monkeypatch)
    assert "APPROVAL_ARTEFACTS_UNCHANGED" in report["failed"]


def test_a_weakened_product_contract_fails(monkeypatch):
    """Loosening one lets a worse avatar pass without anyone editing an
    avatar."""
    after = base()
    after["product_contracts"]["contracts/motion/m.json"] = "0" * 64
    report = certify_against(base(), after, monkeypatch)
    assert "PRODUCT_CONTRACTS_NOT_WEAKENED" in report["failed"]


def test_a_new_contract_appearing_is_also_a_change(monkeypatch):
    after = base()
    after["product_contracts"]["contracts/motion/new.json"] = "1" * 64
    report = certify_against(base(), after, monkeypatch)
    assert "PRODUCT_CONTRACTS_NOT_WEAKENED" in report["failed"]


# ---------------------------------------------------------------------
# 3 - fail closed
# ---------------------------------------------------------------------

def test_unmeasured_is_a_refusal(monkeypatch):
    after = base()
    after["master_pointer_sha256"] = None
    report = certify_against(base(), after, monkeypatch)
    assert report["verdict"] == P.REFUSED
    assert "MASTER_POINTER_UNCHANGED" in report["unmeasured"]
    assert "UNMEASURED is a refusal" in report["fail_closed"]


def test_it_refuses_to_certify_things_it_cannot_see():
    report = P.certify(REPO_ROOT, P.load_baseline(REPO_ROOT) or base())
    joined = " ".join(report["does_not_certify"]).lower()
    assert "byte-reproducible" in joined
    assert "avatar-authoring change" in joined
    assert "good, or approved, or finished" in joined
