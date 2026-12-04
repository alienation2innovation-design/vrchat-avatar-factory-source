"""Relay's approved source images, copied exactly through the campaign seam.

The artwork is not measured multi-view geometry. Byte identity and declared
view order are checked; anatomy and generated geometry require direct review.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.generation.reference import EXCLUDED_SHA256
from factory.rc1.contracts import digest
from factory.rc1.pngio import read_png

REFERENCE_DIR = Path("assets/reference/relay/20261003")
SETS = {"figure": ("figure_front",),
        "hand": ("right_palm_front", "right_dorsal_back")}


def _build(out_dir, *, family, repo_root=None):
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    refs = (root / REFERENCE_DIR).resolve()
    manifest_path = refs / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("product_id") != "relay" or (manifest.get("approval") or {}).get("status") != "GARY_APPROVED_REFERENCE_DESIGN":
        raise ValueError("Relay's approved reference design record is required")
    ordered = SETS[family]
    if tuple(manifest["generation_sets"][family]) != ordered:
        raise ValueError("Relay generation set changed; review the new inputs first")
    entries = {v["view_id"]: v for v in manifest["views"]}
    excluded = {EXCLUDED_SHA256} | {
        v["sha256"] for v in manifest.get("excluded_generation_inputs", [])}
    loaded = []
    # Validate every input before creating a partially usable output directory.
    for name in ordered:
        item = entries[name]
        source = (refs / item["file"]).resolve()
        if not source.is_relative_to(refs):
            raise ValueError(f"{name}: source escapes the approved reference directory")
        data = source.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != item["sha256"]:
            raise ValueError(f"{name}: sha256 mismatch; no substitution permitted")
        if sha in excluded:
            raise ValueError(f"{name}: excluded image cannot be a generation input")
        pixels = read_png(source)
        if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
            raise ValueError(f"{name}: expected approved RGB/RGBA PNG")
        loaded.append((name, source, data, sha, pixels.shape))

    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    views = []
    for name, source, data, sha, shape in loaded:
        target = output / f"{name}.png"
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"{name}: output exists with different bytes; choose a new pack directory")
        target.write_bytes(data)
        height, width, channels = map(int, shape)
        views.append({
            "view": name, "family": name,
            "path": target.name, "source_path": str(source), "sha256": sha,
            "bytes": len(data), "size": [width, height],
            "crop": {"x0": 0, "y0": 0, "x1": width, "y1": height},
            "outputs": {"rgba": {"path": target.name, "sha256": sha,
                "bytes": len(data), "size": [width, height], "channels": channels}},
            "alpha_cut": False,
            "alpha_cut_reason": "Original approved neutral background; no cut or image editing performed.",
        })

    actual_sources = {v["sha256"] for v in views}
    document = {
        "schema": "af-relay-generation-pack/1", "product_id": "relay",
        "what": "Approved reference files copied byte-for-byte; no enhancement, crop, recolor or mirror.",
        "ordered_view_ids": list(ordered), "views": views,
        "views_by_id": {v["view"]: v for v in views},
        "geometric_multiview_registration": "NOT_MEASURED",
        "reference_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "legacy_design_targets_field_means": "Generation conditioning inputs only; not all supporting design references.",
        "supporting_design_references_not_sent": manifest.get("excluded_generation_inputs", []),
        "excluded_views_proven_absent": [
            {"path": "hash exclusion check against every actual source in this pack",
             "sha256": h, "classification": "EXCLUDED_FROM_GENERATION",
             "appears_in_design_targets": h in actual_sources,
             "appears_as_any_view_source": h in actual_sources}
            for h in sorted(excluded)],
    }
    document["content_digest"] = digest({
        "schema": document["schema"], "family": family,
        "views": [{"view": v["view"], "sha256": v["sha256"]} for v in views]})
    (output / "relay_reference_pack.json").write_text(
        json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return document


def build_figure_pack(out_dir, *, repo_root=None):
    return _build(out_dir, family="figure", repo_root=repo_root)


def build_hand_pack(out_dir, *, repo_root=None):
    return _build(out_dir, family="hand", repo_root=repo_root)
