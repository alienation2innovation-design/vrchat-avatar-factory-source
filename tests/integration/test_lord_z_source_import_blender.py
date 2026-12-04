"""The source importer, run for real through the guarded launcher.

Launches the pinned Blender through `tools.lb_qa.run_stage` on the
closed dispatcher with the four census-resolved snapshots, exactly as
`tools.af.lord_z_components import-sources` does, into a temporary
repository root so the published package and pin land beside this
test and not in the production namespace. Proves the run was attested,
the receipt binds the four census digests, the scene was saved and
vouched for, every subject was imported with its materials packed, the
body has geometry at every measured seam station, every component is
visible on a board, and the pin re-verifies from the bytes.

Skipped, never faked, when the pinned Blender or the gitignored vault
is absent.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if p not in sys.path:
        sys.path.insert(0, p)

from factory.components import sourcecensus as SC  # noqa: E402
from factory.components import catalog, sourceimport as SI, store  # noqa: E402
import lord_z_components as CLI  # noqa: E402

pytestmark = pytest.mark.blender

CENSUS = REPO_ROOT / "contracts" / "source" / "lord-z-full-rebuild-v1.json"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@pytest.fixture(scope="module")
def imported(tmp_path_factory):
    if not (REPO_ROOT / "builds" / "_vault").is_dir() or not CENSUS.is_file():
        pytest.skip("the vault is gitignored and absent here")
    root = tmp_path_factory.mktemp("lz-src")
    shutil.copytree(REPO_ROOT / "contracts" / "components",
                    root / "contracts" / "components")
    (root / "agents" / "dag").mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "agents" / "dag" / "af-r14.json",
                 root / "agents" / "dag" / "af-r14.json")
    receipt = root / "evidence" / "source-receipt.json"
    pin = root / "contracts" / "components" / "lord-z" / "source-import.json"
    if pin.exists():                # the production pin, once it is committed
        pin.unlink()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(CLI, "REPO_ROOT", root)
        rc = CLI.main(["import-sources", "--census", str(CENSUS),
                       "--evidence-root", str(REPO_ROOT),
                       "--staging", str(root / "stage"),
                       "--receipt", str(receipt), "--pin-out", str(pin)])
    launch = json.loads(
        receipt.with_name(receipt.name + ".launch.json").read_text(encoding="utf-8"))
    return rc, root, receipt, pin, launch


def test_the_import_ran_inside_an_attested_transaction(imported):
    rc, root, receipt, pin, launch = imported
    assert rc == 0, launch.get("why")
    assert launch["result"] == "IMPORTED"
    assert launch["run_stage"]["transaction_attestation"] == "PASS"
    assert launch["run_stage"]["lease_held_across_subprocess"] is True
    assert launch["run_stage"]["stage"] == "lord_z_component_stage"
    assert len(launch["leases"]) == 4 and all(l["enforced"] for l in launch["leases"])
    assert launch["receipt_sha256"] == _sha(receipt)


def test_the_receipt_binds_the_census_digests_and_the_foundation(imported):
    _, root, receipt, _, _ = imported
    doc = json.loads(receipt.read_text(encoding="utf-8"))
    assert doc["schema"] == SI.RECEIPT_SCHEMA
    assert doc["mutated_sources"] is False and doc["wrote_blend"] is True
    assert doc["scale_applied"] is False and doc["scale_factor"] > 1.0
    census = SC.load_census(CENSUS)
    for row in doc["snapshots"]:
        pkg, member = row["source_id"].split("/", 1)
        assert census.packages[pkg].members[member].sha256 == row["sha256"]
    assert {r["source_id"]: r["sha256"] for r in doc["snapshots"]} == SI.REQUIRED_SOURCES
    foundation = json.loads((root / "contracts/components/lord-z/foundation.json")
                            .read_text(encoding="utf-8"))
    assert doc["foundation_sha256"] == catalog.foundation_digest_of(foundation)


def test_the_pin_reverifies_from_the_bytes(imported):
    _, root, receipt, pin, launch = imported
    report = SI.verify_pin(pin, repo_root=root)
    package = Path(report["package_path"])
    assert package.name == report["package_digest"]
    assert package.is_relative_to(root / "builds/_components/lord-z/lord-z-full-rebuild-v1/source")
    assert (package / "source-receipt.json").read_bytes() == receipt.read_bytes()
    manifest = store.rehash_package(package)
    stage_report = json.loads((package / "source-scene.json").read_text(encoding="utf-8"))
    assert stage_report["output"]["sha256"] == manifest["members"]["source-scene.blend"]["sha256"]
    assert len(stage_report["output"]["sha256"]) == 64
    assert not (root / "stage" / "package").exists()


def test_every_subject_was_imported_with_its_materials_packed(imported):
    _, root, _, pin, _ = imported
    package = root / Path(*json.loads(pin.read_text(encoding="utf-8"))["package_path"].split("/"))
    inventory = json.loads((package / "inventory.json").read_text(encoding="utf-8"))
    subjects = inventory["subjects"]
    assert set(subjects) == {"full_body", "hand4a_right", "p8k_left", "p8k_right"}
    assert subjects["full_body"]["triangles"] > 1_000_000
    assert subjects["hand4a_right"]["triangles"] > 1_000_000
    for side in ("p8k_left", "p8k_right"):
        rows = subjects[side]["objects"]
        assert any(r["type"] == "ARMATURE" and r["bones"] > 50 for r in rows), side
        assert any(r["type"] == "MESH" and r["vertex_groups"] > 50 for r in rows), side
    assert inventory["images"], "the GLB materials carry images"
    # the appearance sources' images travel inside the scene; the P-8k
    # donors reference the predecessor's texture set by a path the job
    # never bound, and the importer opens no path it was not handed:
    # recorded, not packed, not repathed
    packed = [i for i in inventory["images"] if i["status"] == "PACKED"]
    unbound = [i for i in inventory["images"] if i["status"] == "EXTERNAL_NOT_BOUND"]
    assert len(packed) + len(unbound) == len(inventory["images"])
    assert len(packed) >= 6 and all(i["packed"] and not i["filepath"] for i in packed)
    assert all(i["name"].startswith("LB_") and not i["packed"] and i["filepath"]
               for i in unbound)
    body_mats = [m for o in subjects["full_body"]["objects"] if o["type"] == "MESH"
                 for m in o["materials"]]
    assert body_mats and any(m.get("images") for m in body_mats)
    # subjects sit apart on X, as recorded, so the boards can show them
    offsets = {s: subjects[s]["scene_offset_m"][0] for s in subjects}
    assert len(set(offsets.values())) == 4
    assert inventory["scene_units"] == {"system": "METRIC", "scale_length": 1.0}


def test_the_body_has_geometry_at_every_measured_seam_station(imported):
    _, root, _, pin, _ = imported
    package = root / Path(*json.loads(pin.read_text(encoding="utf-8"))["package_path"].split("/"))
    coverage = json.loads((package / "coverage.json").read_text(encoding="utf-8"))
    assert coverage["assembly_scale_applied"] is False
    assert 1.8 < coverage["raw_stature_m"] < 2.0
    measured = {k: v for k, v in coverage["seam_stations"].items()
                if v["z_m"] != "UNMEASURED"}
    assert measured, "the foundation measured at least one seam"
    assert all(v["vertices_within_band"] > 0 for v in measured.values()), measured
    assert set(coverage["components"]) == set(catalog.COMPONENT_IDS)
    assert all(row["status"] == "VISIBLE" for row in coverage["components"].values())
    assert coverage["components"]["hands-digits"]["subjects"] == [
        "hand4a_right", "p8k_left", "p8k_right"]


def test_matched_clay_and_textured_boards_exist_for_every_subject(imported):
    _, root, _, pin, _ = imported
    package = root / Path(*json.loads(pin.read_text(encoding="utf-8"))["package_path"].split("/"))
    boards = json.loads((package / "boards.json").read_text(encoding="utf-8"))["boards"]
    assert len(boards) >= 40
    from PIL import Image
    import numpy as np
    by_camera = {}
    blank = []
    for row in boards:
        path = package / Path(*row["path"].split("/"))
        assert path.is_file() and path.stat().st_size > 1000, row["path"]
        # a flat image is a board of nothing; the first run produced 24
        # of them with every file present and every digest distinct
        pixels = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        if pixels.std() < 3.0:
            blank.append(row["path"])
        by_camera.setdefault((row["subject"], row["camera_id"]), set()).add(row["treatment"])
    assert blank == [], blank
    assert all(v == {"clay", "textured"} for v in by_camera.values())
    subjects = {s for s, _ in by_camera}
    assert {"body", "head", "hand4a-right", "p8k-left", "p8k-right",
            "p8k-left-hand", "p8k-right-hand", "all"} <= subjects
    assert ("body", "face") in by_camera and ("head", "front") in by_camera


def test_the_snapshots_were_immutable_digest_addressed_copies(imported):
    _, _, _, _, launch = imported
    job = json.loads(Path(launch["job_path"]).read_text(encoding="utf-8"))
    for row in job["snapshots"]:
        path = Path(row["path"])
        assert path.parent.name == row["sha256"]
        assert _sha(path) == row["sha256"]
