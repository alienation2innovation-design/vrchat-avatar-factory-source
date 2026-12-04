"""Body component iteration zero, run for real on the pinned source scene.

Launches the registered author through the guarded launcher with the
same job `tools.af.lord_z_components run` builds (schema, plan digest,
foundation digest, the source-import pin), into a temporary staging.
Proves on the real master: the source scene was rehashed against the
package manifest before it opened; the region was cut at the
foundation's stations with every UNMEASURED station a recorded
DECISION; the candidate holds its triangle share with its interface
rings pinned; its own bones and baseline weights exist and the sampled
motion passed; the boards are close-ups plus whole-body context, clay
and textured, none flat; the technical report names every stage; and
the candidate blend carries its stage report.

Skipped, never faked, when the pinned Blender, the vault or the source
pin is absent.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if p not in sys.path:
        sys.path.insert(0, p)

from blender_scripts.authoring.lord_z import body_boards as BB  # noqa: E402
from blender_scripts.authoring.lord_z import body_core as BC  # noqa: E402
from factory.components import catalog  # noqa: E402
from factory.components.contracts import load_foundation  # noqa: E402

pytestmark = pytest.mark.blender

SOURCE_PIN = REPO_ROOT / "contracts" / "components" / "lord-z" / "source-import.json"
COMPONENTS = ("torso-back-pelvis", "tail")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _job(component_id: str, staging: Path, receipt: Path) -> dict:
    foundation = load_foundation(REPO_ROOT)
    plan_path = REPO_ROOT / "contracts" / "components" / "lord-z" / "plans" / f"{component_id}.json"
    pin = json.loads(SOURCE_PIN.read_text("utf-8"))
    return {
        "schema": "af-lord-z-blender-job/1",
        "avatar_id": catalog.AVATAR_ID, "lineage_id": catalog.LINEAGE_ID,
        "action": "author-component", "component": component_id,
        "iteration": "i000", "sequence": 0,
        "repo_root": str(REPO_ROOT),
        "plan_path": f"contracts/components/lord-z/plans/{component_id}.json",
        "plan_sha256": _sha(plan_path),
        "foundation_sha256": foundation.sha256,
        "source_import_path": "contracts/components/lord-z/source-import.json",
        "source_import_sha256": _sha(SOURCE_PIN),
        "source_import": pin,
        "input_sha256": pin["package_digest"],
        "parent_receipt_path": None, "parent_staging_root": None,
        "defect_path": None, "defect_id": None, "predecessors": {},
        "staging": str(staging), "receipt": str(receipt), "snapshots": [],
        "timeout": 3600,
    }


@pytest.fixture(scope="module", params=COMPONENTS)
def authored(request, tmp_path_factory):
    if not (REPO_ROOT / "builds" / "_vault").is_dir() or not SOURCE_PIN.is_file():
        pytest.skip("the vault or the source pin is absent here")
    package = REPO_ROOT / Path(*json.loads(SOURCE_PIN.read_text("utf-8"))["package_path"].split("/"))
    if not (package / "source-scene.blend").is_file():
        pytest.skip("the pinned source package is absent in this checkout")
    from tools import lb_qa
    component_id = request.param
    root = tmp_path_factory.mktemp(f"lz-{component_id[:5]}")
    staging = root / "stage"
    receipt = root / "iteration-receipt.json"
    staging.mkdir()
    job = _job(component_id, staging, receipt)
    job_path = root / "job.json"
    job_path.write_text(json.dumps(job), encoding="utf-8")
    result = lb_qa.run_stage("lord_z_component_stage", ["--job", str(job_path)],
                             timeout=3600, quiet=False)
    author_receipt = staging / "author-receipt.json"
    doc = json.loads(author_receipt.read_text("utf-8")) if author_receipt.is_file() else None
    return component_id, staging, doc, result


def test_the_author_ran_attested_and_wrote_the_candidate(authored):
    component_id, staging, doc, result = authored
    assert doc is not None, result.get("returncode")
    assert result["ok"] and result["transaction_attestation"] == "PASS"
    assert doc["component"] == component_id and doc["wrote_blend"] is True
    blend = staging / "candidate.blend"
    assert blend.is_file() and _sha(blend) == doc["candidate"]["sha256"]
    report = json.loads((staging / "candidate.json").read_text("utf-8"))
    assert report["output"]["sha256"] == doc["candidate"]["sha256"]
    assert doc["source_scene_sha256"] == json.loads(
        (REPO_ROOT / Path(*json.loads(SOURCE_PIN.read_text("utf-8"))["package_path"].split("/"))
         / "package.json").read_text("utf-8"))["members"]["source-scene.blend"]["sha256"]


def test_the_region_was_cut_at_the_stations_with_recorded_decisions(authored):
    component_id, staging, doc, _ = authored
    region = doc["region"]
    assert region["vertices"] > 1000
    assert region["rule"]
    for name, row in region["decisions"].items():
        assert row["kind"] == "DECISION" and row["why"], name
    if component_id == "torso-back-pelvis":
        assert "hip" in region["decisions"] and "deltoid_plane" in region["decisions"]
        for iid in ("neck-torso", "hip-left", "hip-right", "tail-root"):
            assert region["rings"][iid]["vertices_on_master"] > 0, iid
    if component_id == "tail":
        assert region["rings"]["tail-root"]["vertices_on_master"] > 0


def test_the_candidate_holds_its_share_with_the_rings_pinned(authored):
    component_id, staging, doc, _ = authored
    built = doc["built"]
    assert built["budget"] == BC.TRIANGLE_SHARES[component_id]
    assert built["triangles"] <= built["budget"] * 1.05
    assert built["triangles_before"] > built["triangles"]
    assert built["welded_vertices"] > 0
    technical = json.loads((staging / "technical.json").read_text("utf-8"))
    assert technical["topology_interface"]["boundary_loops"] >= 1
    rings = doc["region"]["rings"]
    carried = [r for r in rings.values() if r.get("candidate_ring")]
    assert carried, "the candidate carries at least one interface ring"
    for row in carried:
        assert row["candidate_ring"]["vertices"] >= 3
        # the hip rings share one fused-trouser loop at iteration zero, so
        # a sided ring's centroid sits half a pelvis from the loop's
        assert row["candidate_ring"]["centroid_offset_m"] < 0.2


def test_bones_weights_and_sampled_motion(authored):
    component_id, staging, doc, _ = authored
    names = [b["name"] for b in doc["bones"]]
    if component_id == "torso-back-pelvis":
        assert names == ["Hips", "Spine", "Chest", "UpperChest"]
    if component_id == "tail":
        assert names == ["Tail1", "Tail2", "Tail3", "Tail4"]
    assert doc["motion"]["status"] == "PASS", doc["motion"]
    technical = json.loads((staging / "technical.json").read_text("utf-8"))
    assert set(technical) == set(catalog.TECHNICAL_STAGES)
    assert all(row["status"] == "PASS" for row in technical.values()), {
        k: v["status"] for k, v in technical.items()}


def test_boards_are_close_ups_plus_context_none_flat(authored):
    component_id, staging, doc, _ = authored
    from PIL import Image
    seen = {}
    flat = []
    for row in doc["boards"]:
        path = staging / Path(*row["path"].split("/"))
        assert path.is_file(), row["path"]
        pixels = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        if pixels.std() < 3.0:
            flat.append(row["path"])
        seen.setdefault(row["camera_id"], set()).add(row["treatment"])
    assert flat == [], flat
    for cam in BB.REQUIRED_CAMERAS:
        assert seen[cam] == {"clay", "textured"}, cam
