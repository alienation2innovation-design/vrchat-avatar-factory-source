import json
import hashlib
from pathlib import Path

import numpy as np
import pytest

from factory.avatar import c5_derive
from factory.avatar import derivation_contract as DC


AUTHORITY = {
    "glb_sha256": "353afadc323becfbd671e53d70c58a1fee49f2ca9733c610413e10ae08513973",
    "meshy_task_id": "01a133db-31ef-776d-b04b-4ed603efae84",
    "binding_record_id": "c80633d8-b9ea-5c7d-ae74-7546d7ad9002",
    "prescreen_verdict": "PRESCREEN_PASS",
    "prescreen_evidence_sha256": "e7c60eede7484bf05b1008fdc4862919a587c1d22e291994ea5a739fee2d0fa4",
    "scope": "the LOOK and the body anatomy as source surface; not topology, rig, budget or commercial use",
}


def test_real_contract_binds_approved_source_and_shorts_only():
    root = Path(__file__).resolve().parents[3]
    contract = DC.load(repo_root=root, authority=AUTHORITY)
    assert [row["id"] for row in contract["garment_inventory"]] == ["shorts"]
    assert contract["authored_under_garment_regions"] == []
    assert contract["derived_under_garment_regions"] == ["under_shorts_offset"]
    assert contract["authored_socket_regions"] == []
    assert contract["open_interface_regions"] == ["tail-root"]
    assert len(contract["sha256"]) == 64


def test_contract_refuses_a_different_source(tmp_path):
    path = tmp_path / DC.CONTRACT_PATH
    path.parent.mkdir(parents=True)
    source = Path(__file__).resolve().parents[3] / DC.CONTRACT_PATH
    path.write_text(source.read_text("utf-8"), "utf-8")
    wrong = dict(AUTHORITY, glb_sha256="0" * 64)
    with pytest.raises(DC.DerivationContractRefused, match="glb_sha256"):
        DC.load(repo_root=tmp_path, authority=wrong)


def test_skin_classifier_keeps_bright_beerus_purple_and_rejects_shorts():
    root = Path(__file__).resolve().parents[3]
    contract = DC.load(repo_root=root, authority=AUTHORITY)
    colours = np.array([[179, 129, 189], [168, 120, 176], [10, 10, 9], [210, 180, 35]])
    assert DC.skin_mask(colours, contract).tolist() == [True, True, False, False]


def test_zone_report_names_only_shorts_as_under_garment():
    # Two disjoint triangles: one beneath the waistband and one narrow interface
    # transition above it.  Both are authored, but only the former is garment-hidden.
    points = np.array([[-.1, 0, .9], [.1, 0, .9], [0, .1, .9],
                       [-.1, 0, 1.22], [.1, 0, 1.22], [0, .1, 1.22]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    report = c5_derive.zone_report(
        points, faces, np.array([True, True]), waistband_z=1.066)
    rows = {row["zone"]: row for row in report["zones"]}
    assert rows["under_shorts"]["status"] == "AUTHORED_UNDER_GARMENT"
    assert rows["component_interface_transition"]["status"] == "AUTHORED_INTERFACE_TRANSITION"
    DC.assert_zone_report(report)


def test_registered_master_uses_prescreen_transform_and_welds_export_splits(tmp_path):
    evidence = {
        "schema": "af-generation-plate-match-prescreen/1",
        "task_id": AUTHORITY["meshy_task_id"],
        "glb_sha256": AUTHORITY["glb_sha256"],
        "verdict": "PRESCREEN_PASS",
        "registration": {
            "uniform_scale": 2.0,
            "flip_yaw_180": False,
            "feet_to_z0": True,
            "translate_after_scale_m": [0.0, 0.25, 0.0],
        },
    }
    evidence_path = tmp_path / "prescreen.json"
    evidence_path.write_text(json.dumps(evidence), "utf-8")
    authority = dict(
        AUTHORITY,
        prescreen_evidence_path=str(evidence_path),
        prescreen_evidence_sha256=hashlib.sha256(evidence_path.read_bytes()).hexdigest(),
    )
    contract = {"source_skin_classifier": {
        "r_minus_g_min": 12, "b_minus_g_min": 18, "r_min": 55, "b_min": 70,
    }}
    # Vertices 0 and 3 are the same GLB point split at a material/UV seam.
    raw = np.array([[0., 0., 3.], [1., 0., 3.], [0., 1., 3.], [0., 0., 3.]])
    loader_offset = np.array([10., 20., 30.])
    loaded = raw + loader_offset
    faces = np.array([[0, 1, 2], [3, 2, 1]])
    colours = np.array([[1, 1, 1], [170, 120, 180], [170, 120, 180], [170, 120, 180]])

    vertices, welded_faces, welded_colours, report = DC.register_and_weld_master(
        loaded, faces, colours,
        repo_root=tmp_path,
        authority=authority,
        contract=contract,
        legacy_loader_offset=loader_offset,
    )

    assert len(vertices) == 3
    assert len(welded_faces) == 1  # the coincident duplicate face is removed
    assert vertices[:, 2].min() == pytest.approx(0.0)
    assert vertices[:, 1].min() == pytest.approx(0.25)
    assert vertices[:, 1].max() == pytest.approx(2.25)
    # The skin-side colour wins at the welded export seam.
    assert DC.skin_mask(welded_colours, contract).all()
    assert report["welded_vertices"] == 3
    assert report["removed_duplicate_faces"] == 1


def test_registered_master_refuses_failed_prescreen(tmp_path):
    evidence = {
        "task_id": AUTHORITY["meshy_task_id"],
        "glb_sha256": AUTHORITY["glb_sha256"],
        "verdict": "PRESCREEN_FAIL",
        "registration": {},
    }
    path = tmp_path / "failed.json"
    path.write_text(json.dumps(evidence), "utf-8")
    authority = dict(
        AUTHORITY,
        prescreen_evidence_path=str(path),
        prescreen_evidence_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    with pytest.raises(DC.DerivationContractRefused, match="PRESCREEN_PASS"):
        DC.register_and_weld_master(
            np.zeros((3, 3)), np.array([[0, 1, 2]]), np.zeros((3, 3), dtype=np.uint8),
            repo_root=tmp_path,
            authority=authority,
            contract={"source_skin_classifier": {
                "r_minus_g_min": 12, "b_minus_g_min": 18, "r_min": 55, "b_min": 70,
            }},
            legacy_loader_offset=np.zeros(3),
        )
