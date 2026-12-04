"""The head measurement, run for real on the bound full-body master.

`measure-head` imports the exact master through the guarded launcher,
takes the head region above the foundation's measured head-neck seam,
and re-measures on the new source: the head frame, the two ear roots
(where each lobe's component joins the crown's), the eye centres from
iris-green texels of the master's own base-colour image, and the eight
review cameras clay and textured, none flat. The mouth is reported
UNMEASURED with the rule that will measure it, never guessed.

Skipped, never faked, when the pinned Blender or the vault is absent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (str(REPO_ROOT), str(REPO_ROOT / "tools" / "af")):
    if p not in sys.path:
        sys.path.insert(0, p)

from blender_scripts.authoring.lord_z import head_boards as HB  # noqa: E402
from blender_scripts.authoring.lord_z import head_face_ears as HF  # noqa: E402
import lord_z_components as CLI  # noqa: E402

pytestmark = pytest.mark.blender

CENSUS = REPO_ROOT / "contracts" / "source" / "lord-z-full-rebuild-v1.json"


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    if not (REPO_ROOT / "builds" / "_vault").is_dir() or not CENSUS.is_file():
        pytest.skip("the vault is gitignored and absent here")
    root = tmp_path_factory.mktemp("lz-head")
    receipt = root / "head-measurement-receipt.json"
    rc = CLI.main(["measure-head", "--census", str(CENSUS),
                   "--evidence-root", str(REPO_ROOT),
                   "--staging", str(root / "stage"),
                   "--receipt", str(receipt)])
    launch = json.loads(
        receipt.with_name(receipt.name + ".launch.json").read_text(encoding="utf-8"))
    doc = json.loads(receipt.read_text(encoding="utf-8")) if receipt.is_file() else None
    return rc, root, doc, launch


def test_the_measurement_ran_attested_on_the_bound_master(measured):
    rc, root, doc, launch = measured
    assert doc is not None, launch.get("why")
    assert rc == 0, launch.get("why")
    assert launch["run_stage"]["transaction_attestation"] == "PASS"
    assert doc["mutated_sources"] is False and doc["wrote_blend"] is False
    assert {s["source_id"]: s["sha256"] for s in doc["snapshots"]} == {
        HF.SOURCES["full_body"].source_id: HF.SOURCES["full_body"].sha256}
    assert doc["donor_lineage"] == list(HF.DONOR_LINEAGE)
    assert doc["excluded_lineage"] == ["LB-2", "LB-2R1"]


def test_the_head_frame_sits_above_the_measured_neck_seam(measured):
    _, _, doc, _ = measured
    frame = doc["head_frame"]
    foundation = json.loads((REPO_ROOT / "contracts/components/lord-z/foundation.json")
                            .read_text(encoding="utf-8"))
    neck = foundation["interfaces"]["head-neck"]["station"]["z_m"]
    assert frame["neck_z_m"] == neck
    assert frame["crown_z_m"] > neck + 0.25          # ears and crown above the seam
    assert 0.3 < frame["height_m"] < 0.6
    assert frame["vertices"] > 50_000
    assert doc["foundation_sha256"] == __import__("factory.components.catalog",
                                                  fromlist=["x"]).foundation_digest_of(foundation)


def test_both_ear_roots_are_measured_where_the_lobes_join_the_crown(measured):
    _, _, doc, _ = measured
    ears = doc["ears"]
    assert set(ears) == {"left", "right"}
    for side in ("left", "right"):
        row = ears[side]
        assert row["tip_z_m"] > row["root_z_m"] + 0.05     # a tall feline ear
        assert row["root_z_m"] > doc["head_frame"]["neck_z_m"] + 0.2
        assert row["lobe_vertices"] > 500
    assert ears["left"]["centroid"][0] > 0 > ears["right"]["centroid"][0]
    assert abs(ears["left"]["root_z_m"] - ears["right"]["root_z_m"]) < 0.02


def test_the_eyes_are_found_by_iris_colour_and_are_symmetric(measured):
    _, _, doc, _ = measured
    eyes = doc["eyes"]
    for side in ("left", "right"):
        assert eyes[side]["status"] == "MEASURED", eyes[side]
        assert 0.005 < eyes[side]["radius_m"] < 0.05
    left, right = np.asarray(eyes["left"]["centre_m"]), np.asarray(eyes["right"]["centre_m"])
    assert left[0] > 0 > right[0]
    assert abs(left[2] - right[2]) < 0.01 and abs(left[1] - right[1]) < 0.01
    assert 0.04 < left[0] - right[0] < 0.20
    assert doc["mouth"]["status"] == "UNMEASURED" and doc["mouth"]["why"]


def test_the_eight_cameras_rendered_clay_and_textured(measured):
    _, root, doc, _ = measured
    from PIL import Image
    seen = {}
    flat = []
    for row in doc["boards"]:
        path = root / "stage" / Path(*row["path"].split("/"))
        assert path.is_file(), row["path"]
        pixels = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        if pixels.std() < 3.0:
            flat.append(row["path"])
        seen.setdefault(row["camera_id"], set()).add(row["treatment"])
    assert flat == [], flat
    for cam in HB.REQUIRED_CAMERAS:
        assert seen[cam] == {"clay", "textured"}, cam
