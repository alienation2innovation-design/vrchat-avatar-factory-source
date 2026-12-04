"""The writer gate's AUTHORED_FROM_APPROVED_PACK derivation kind is verified against the product's own records, never taken on trust from the receipt (Gary's 2026-10-12 garment construction scope)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.phase import writer_gate as W  # noqa: E402

HASH = "6f352f09484ae01acdd712a0f8a1d29012d6d6e44ffa4ff5b5e9b77252eeb6ec"
SRC = "a" * 64


def _repo(tmp_path, product="avatar-x", scope=True, set_by="Gary", covers=("reconstruct_garment",), approved=True, approver="Gary", comp="collar"):
    proj = tmp_path / "avatar-projects" / product
    (proj / "designs").mkdir(parents=True)
    scopes = [{"id": W.PACK_SCOPE, "covers": list(covers), "set_by": set_by}] if scope else []
    (proj / "PROJECT.json").write_text(json.dumps({"route": {"custom_construction_scopes": scopes}}))
    packs = {comp: {"status": "APPROVED" if approved else "PENDING", "pack_sha256": HASH, "approved_by": approver}} if comp else {}
    (proj / "designs" / "design-pack-approvals.json").write_text(json.dumps({"packs": packs}))
    return tmp_path


def _decl(tmp_path, **rec):
    base = {"product": "avatar-x", "component": "collar", "pack_sha256": HASH}
    base.update(rec)
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({k: v for k, v in base.items() if v is not None}))
    return {"kind": W.PACK_KIND, "source_sha256": SRC, "receipt": str(receipt)}


def test_a_verified_pack_declaration_passes(tmp_path):
    root = _repo(tmp_path)
    assert W.verify_derivation(_decl(tmp_path), repo_root=root) == []


@pytest.mark.parametrize("kw,why", [
    ({"pack_sha256": "b" * 64}, "pack_sha256 does not equal"),
    ({"component": "vest"}, "no APPROVED-by-Gary design pack"),
    ({"product": None}, "must name `product`"),
    ({"component": None}, "must name `product` and `component`"),
])
def test_a_pack_declaration_that_disagrees_with_the_records_is_refused(tmp_path, kw, why):
    root = _repo(tmp_path)
    probs = W.verify_derivation(_decl(tmp_path, **kw), repo_root=root)
    assert probs and any(why in p for p in probs), probs


def test_a_product_without_the_construction_scope_is_refused(tmp_path):
    root = _repo(tmp_path, scope=False)
    assert any("construction scope" in p for p in W.verify_derivation(_decl(tmp_path), repo_root=root))


def test_a_scope_not_set_by_gary_or_not_covering_garments_is_refused(tmp_path):
    for kw in ({"set_by": "Claude"}, {"covers": ("reconstruct_body",)}):
        root = _repo(tmp_path / ("r" + str(len(kw["covers"]) if "covers" in kw else 0)), **kw)
        assert any("construction scope" in p for p in W.verify_derivation(_decl(root), repo_root=root))


def test_an_unapproved_or_foreign_approver_pack_is_refused(tmp_path):
    for kw in ({"approved": False}, {"approver": "Codex"}):
        root = _repo(tmp_path / ("a" + str(sorted(kw)[0])), **kw)
        assert any("no APPROVED-by-Gary" in p for p in W.verify_derivation(_decl(root), repo_root=root))


def test_the_receipt_cannot_certify_itself_by_claiming_a_scope(tmp_path):
    root = _repo(tmp_path, scope=False)
    decl = _decl(tmp_path, scope_id=W.PACK_SCOPE, authority="Gary said so")
    assert W.verify_derivation(decl, repo_root=root)


def test_a_generic_procedural_kind_is_still_refused(tmp_path):
    root = _repo(tmp_path)
    decl = _decl(tmp_path)
    decl["kind"] = "AUTHORED_FROM_PARAMETERS"
    assert any("not one of" in p for p in W.verify_derivation(decl, repo_root=root))


def test_the_source_hash_and_receipt_file_are_still_required(tmp_path):
    root = _repo(tmp_path)
    d = _decl(tmp_path)
    d["source_sha256"] = ""
    assert any("source_sha256" in p for p in W.verify_derivation(d, repo_root=root))
    d = _decl(tmp_path)
    d["receipt"] = str(tmp_path / "missing.json")
    assert W.verify_derivation(d, repo_root=root)
