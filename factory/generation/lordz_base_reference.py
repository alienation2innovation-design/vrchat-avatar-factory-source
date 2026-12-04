"""Lord Z's approved body-blueprint plates, copied exactly through the campaign seam (BASE-v1 multi-view generation).

The four plates are Gary-approved VISUAL DIRECTION (assets/reference/lord-z/base-body-blueprint/v1/APPROVAL.json). Their interior pixels were generated, so they are not measured multi-view geometry: byte identity,
the approved hashes and the declared send order are checked here; anatomy and the generated geometry require direct review.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.generation.reference import EXCLUDED_SHA256
from factory.rc1.contracts import digest
from factory.rc1.pngio import read_png

REFERENCE_DIR = Path("assets/reference/lord-z/base-body-blueprint/v1")
#: send order: the front plate is the authoritative first image for meshy-7, then Left, Back, Right
ORDER = (("base_front", "front"), ("base_left", "left"), ("base_back", "back"), ("base_right", "right"))


def build_pack(out_dir, *, repo_root=None):
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    refs = (root / REFERENCE_DIR).resolve()
    approval = json.loads((refs / "APPROVAL.json").read_text(encoding="utf-8"))
    if approval.get("status") != "APPROVED" or approval.get("product") != "lord-z" or approval.get("subject") != "base-body-blueprint-v1":
        raise ValueError("Gary's approved Lord Z body blueprint record is required")
    loaded = []
    for view_id, key in ORDER:
        source = (refs / f"variant-A-{key}.png").resolve()
        if not source.is_relative_to(refs):
            raise ValueError(f"{view_id}: source escapes the approved reference directory")
        data = source.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != approval["views"][key]:
            raise ValueError(f"{view_id}: sha256 differs from the approval record; no substitution permitted")
        if sha == EXCLUDED_SHA256:
            raise ValueError(f"{view_id}: excluded image cannot be a generation input")
        pixels = read_png(source)
        if pixels.ndim != 3 or pixels.shape[2] not in (3, 4):
            raise ValueError(f"{view_id}: expected an approved RGB/RGBA PNG")
        loaded.append((view_id, source, data, sha, pixels.shape))
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    views = []
    for view_id, source, data, sha, shape in loaded:
        target = output / f"{view_id}.png"
        if target.exists() and target.read_bytes() != data:
            raise ValueError(f"{view_id}: output exists with different bytes; choose a new pack directory")
        target.write_bytes(data)
        height, width, channels = map(int, shape)
        views.append({"view": view_id, "family": view_id, "path": target.name, "source_path": str(source), "sha256": sha, "bytes": len(data), "size": [width, height],
                      "crop": {"x0": 0, "y0": 0, "x1": width, "y1": height},
                      "outputs": {"rgba": {"path": target.name, "sha256": sha, "bytes": len(data), "size": [width, height], "channels": channels}},
                      "alpha_cut": False, "alpha_cut_reason": "Approved white-background plate sent as approved; no cut or image editing performed."})
    document = {"schema": "af-lordz-base-generation-pack/1", "product_id": "lord-z", "what": "Gary-approved body blueprint plates copied byte-for-byte; no enhancement, crop, recolor or mirror. Visual direction, not measured geometry.",
                "ordered_view_ids": [v for v, _ in ORDER], "views": views, "views_by_id": {v["view"]: v for v in views}, "geometric_multiview_registration": "NOT_MEASURED",
                "calibrated_cameras": "cameras.json records the real source-render cameras. It does not make the AI-edited anatomy millimetre-accurate and is not dimensional authority for the generated result.",
                "plate_annotations_are_not_geometry_authority": True,
                "approval_record_sha256": hashlib.sha256((refs / "APPROVAL.json").read_bytes()).hexdigest(),
                "excluded_views_proven_absent": [{"path": "hash exclusion check against every actual source in this pack", "sha256": EXCLUDED_SHA256, "classification": "EXCLUDED_FROM_GENERATION",
                                                 "appears_in_design_targets": EXCLUDED_SHA256 in {v["sha256"] for v in views}, "appears_as_any_view_source": EXCLUDED_SHA256 in {v["sha256"] for v in views}}]}
    document["content_digest"] = digest({"schema": document["schema"], "views": [{"view": v["view"], "sha256": v["sha256"]} for v in views]})
    (output / "lordz_base_reference_pack.json").write_bytes((json.dumps(document, indent=2) + "\n").encode())
    return document
