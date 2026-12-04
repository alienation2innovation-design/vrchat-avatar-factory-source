"""Exact approved inputs, never a silently repaired or substituted image."""
import hashlib
import json

import numpy as np
import pytest

from factory.rc1.pngio import write_png


def fixture_root(tmp_path):
    root = tmp_path / "repo"
    refs = root / "assets/reference/relay/20261003"
    refs.mkdir(parents=True)
    entries = []
    for i, name in enumerate(("figure_front", "right_palm_front", "right_dorsal_back")):
        p = refs / (name + ".png")
        write_png(p, np.full((12, 8, 3), 100 + i, dtype=np.uint8))
        entries.append({"view_id": name, "file": p.name,
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
    manifest = {"schema": "af-relay-approved-references/1", "product_id": "relay",
                "approval": {"status": "GARY_APPROVED_REFERENCE_DESIGN", "date": "2026-10-03"},
                "views": entries, "excluded_generation_inputs": [],
                "generation_sets": {"figure": ["figure_front"],
                                    "hand": ["right_palm_front", "right_dorsal_back"]}}
    (refs / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root, refs, manifest


def test_hand_pack_copies_only_two_declared_views_in_order(tmp_path):
    from factory.generation.relay_reference import build_hand_pack
    root, refs, manifest = fixture_root(tmp_path)
    out = tmp_path / "out"
    pack = build_hand_pack(out, repo_root=root)
    assert [v["view"] for v in pack["views"]] == manifest["generation_sets"]["hand"]
    for v in pack["views"]:
        assert (out / v["path"]).read_bytes() == (refs / (v["view"] + ".png")).read_bytes()
        assert v["alpha_cut"] is False
    assert pack["geometric_multiview_registration"] == "NOT_MEASURED"
    assert pack["content_digest"]


def test_modified_image_refuses_before_creating_outputs(tmp_path):
    from factory.generation.relay_reference import build_hand_pack
    root, refs, _ = fixture_root(tmp_path)
    (refs / "right_dorsal_back.png").write_bytes(b"changed")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="sha256 mismatch"):
        build_hand_pack(out, repo_root=root)
    assert not out.exists()


def test_missing_approved_input_never_substitutes_another(tmp_path):
    from factory.generation.relay_reference import build_figure_pack
    root, refs, _ = fixture_root(tmp_path)
    (refs / "figure_front.png").unlink()
    with pytest.raises(FileNotFoundError):
        build_figure_pack(tmp_path / "out", repo_root=root)


def test_pack_passes_existing_resolver_without_borrowed_approval(tmp_path):
    from factory.generation.relay_reference import build_hand_pack
    from factory.generation.campaign_refs import resolve_references
    root, _, manifest = fixture_root(tmp_path)
    out = tmp_path / "out"
    pack = build_hand_pack(out, repo_root=root)
    pins = {v["view_id"]: v["sha256"] for v in manifest["views"] if v["view_id"].startswith("right_")}
    campaign = {"campaign_id": "relay-test", "reference": {
        "ordered_view_ids": list(pins), "expected_view_digests": pins,
        "require_alpha_cut": False}, "rights": {"excluded_view_digests": []}}
    resolved = resolve_references(campaign, out, pack=pack)
    assert len(resolved.views) == 2
    assert resolved.views[0].is_front
    assert not resolved.excluded_proof["excluded_intersects_payload"]


def test_unapproved_manifest_and_path_escape_refuse(tmp_path):
    from factory.generation.relay_reference import build_figure_pack
    root, refs, manifest = fixture_root(tmp_path)
    manifest["approval"]["status"] = "PROPOSED"
    (refs / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="approved"):
        build_figure_pack(tmp_path / "out", repo_root=root)
    manifest["approval"]["status"] = "GARY_APPROVED_REFERENCE_DESIGN"
    manifest["views"][0]["file"] = "../escape.png"
    (refs / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes"):
        build_figure_pack(tmp_path / "out", repo_root=root)


def _figure_pack_for_resolution(tmp_path):
    from factory.generation.relay_reference import build_figure_pack
    root, refs, _ = fixture_root(tmp_path)
    out = tmp_path / "out"
    pack = build_figure_pack(out, repo_root=root)
    campaign = {"campaign_id": "source-test", "reference": {
        "ordered_view_ids": ["figure_front"], "require_alpha_cut": False}}
    return refs, out, pack, campaign


@pytest.mark.parametrize("defect", ["missing", "directory", "wrong_digest", "digest_without_path"])
def test_resolver_refuses_unverifiable_declared_source(tmp_path, defect):
    from factory.generation.campaign_refs import CampaignRefused, resolve_references
    refs, out, pack, campaign = _figure_pack_for_resolution(tmp_path)
    entry = pack["views"][0]
    if defect == "missing":
        entry["source_path"] = str(refs / "missing.png")
    elif defect == "directory":
        entry["source_path"] = str(refs)
    elif defect == "wrong_digest":
        entry["source_sha256"] = "0" * 64
    else:
        entry.pop("source_path")
        entry["source_sha256"] = "0" * 64
    with pytest.raises(CampaignRefused, match="source"):
        resolve_references(campaign, out, pack=pack)


def test_original_source_digest_is_measured_separately_from_transformed_payload(tmp_path):
    from factory.generation.campaign_refs import resolve_references
    refs, out, pack, campaign = _figure_pack_for_resolution(tmp_path)
    entry = pack["views"][0]
    # A generic builder may transform an original into a different payload.
    source = refs / "figure_front.png"
    write_png(source, np.full((12, 8, 3), 220, dtype=np.uint8))
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    entry["source_sha256"] = source_sha
    result = resolve_references(campaign, out, pack=pack)
    view = result.views[0]
    assert view.source_sha256 == source_sha
    assert view.source_sha256 != view.sha256
    assert view.source_path == str(source.resolve())
    assert view.path == out / "figure_front.png"
