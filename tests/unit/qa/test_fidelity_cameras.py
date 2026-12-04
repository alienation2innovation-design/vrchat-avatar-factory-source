"""Camera derivation controls.  SYNTHETIC world only; nothing here is Relay evidence."""
from __future__ import annotations

import json

import pytest

from factory.qa import face_fidelity as FF
from factory.qa import face_masks as FM
from tests.unit.qa import relay_world_fixtures as W
from tools import relay_fidelity_cameras as RC


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    w = W.write_world(tmp_path_factory.mktemp("camworld"))
    w["reg"] = W.reg_file(w["root"])
    return w


@pytest.fixture(scope="module")
def doc(world):
    return RC.build_proposal(world["source"], world["interface"], world["topology"], world["reg"], expected_source_sha=world["src_sha"], resolution=256)


def test_names_hashes_and_every_definition_is_a_valid_frozen_camera(doc):
    c = doc["cameras"]
    assert tuple(c["names"]) == RC.NAMES == tuple(d["name"] for d in c["definitions"])
    assert c["definitions_sha256"] == FF._canon_sha(c["definitions"])
    for d in c["definitions"]:
        FF.normalize_camera(d)
        assert d["length_scale"] == doc["head"]["height"] > 0
    assert doc["status"] == "PROPOSAL_NOT_AUTHORITATIVE" and doc["inputs"]["rejected_candidate_frames_used"] is False


def test_head_is_measured_from_the_source_geometry(doc, world):
    P = world["source_positions"]
    h = doc["head"]
    assert abs(h["top_y"] - P[:, 1].max()) < 1e-6
    assert 0.66 <= h["neck_waist_y"] <= 0.73, h             # the synthetic head sphere starts at y = 0.67, above the uniform neck
    assert abs(h["height"] - (h["top_y"] - h["neck_waist_y"])) < 1e-6


def test_left_right_cameras_are_mirror_pairs_about_the_face_midline(doc):
    by = {d["name"]: d for d in doc["cameras"]["definitions"]}
    xm = by["face_front"]["target"][0]
    for l, r in (("face_three_quarter_left", "face_three_quarter_right"), ("face_oblique_left", "face_oblique_right")):
        a, b = by[l], by[r]
        assert a["ortho_scale"] == b["ortho_scale"] and a["length_scale"] == b["length_scale"] and a["resolution"] == b["resolution"]
        assert a["target"] == b["target"] and a["up"] == b["up"]
        assert abs((a["position"][0] - xm) + (b["position"][0] - xm)) < 1e-8
        assert abs(a["position"][1] - b["position"][1]) < 1e-8 and abs(a["position"][2] - b["position"][2]) < 1e-8
        assert a["position"][0] > xm > b["position"][0]            # avatar-left is +X
    el, er = by["eye_left_tight"], by["eye_right_tight"]
    assert el["target"][0] > xm > er["target"][0]
    assert abs((el["target"][0] - xm) + (er["target"][0] - xm)) < 1e-6          # the synthetic eyes are exact mirrors
    assert abs(el["ortho_scale"] - er["ortho_scale"]) < 1e-9


def test_tight_eye_views_frame_the_whole_opening_with_context(doc, world):
    by = {d["name"]: d for d in doc["cameras"]["definitions"]}
    geoms = FM.eye_geometry(world["interface"], world["topology"], W.REG)
    for side in ("left", "right"):
        cam = FF.normalize_camera(by[f"eye_{side}_tight"])
        sx, sy, _ = FF._project(cam, geoms[side]["points"])
        assert sx.min() > 0.2 * cam["W"] and sx.max() < 0.8 * cam["W"] and sy.min() > 0.2 * cam["H"] and sy.max() < 0.8 * cam["H"]
    cam = FF.normalize_camera(by["face_front"])
    for side in ("left", "right"):
        sx, sy, _ = FF._project(cam, geoms[side]["points"])
        assert sx.min() > 0 and sx.max() < cam["W"] and sy.min() > 0 and sy.max() < cam["H"]


def test_derivation_is_deterministic(world, doc):
    again = RC.build_proposal(world["source"], world["interface"], world["topology"], world["reg"], expected_source_sha=world["src_sha"], resolution=256)
    assert again["cameras"] == doc["cameras"]
    assert json.dumps(again, sort_keys=True) == json.dumps(doc, sort_keys=True)


def test_the_derived_cameras_drive_the_mask_builder(world, doc):
    r = FM.build_masks(world["interface"], world["topology"], doc["cameras"]["definitions"], to_source=W.REG)
    d = r["definition"]
    assert d["camera_set_sha256"] == doc["cameras"]["definitions_sha256"]
    assert all(c["area_px"] > 0 for c in d["cameras"].values())          # every camera shows its declared eye(s)


def test_wrong_source_hash_is_refused(world):
    with pytest.raises(RC.CameraRefused, match="not the approved"):
        RC.build_proposal(world["source"], world["interface"], world["topology"], world["reg"], expected_source_sha="0" * 64)


def test_a_candidates_frames_are_never_an_input(world, tmp_path):
    bad = tmp_path / "run-9f03d8ed" / "eye-author-views.json"
    bad.parent.mkdir()
    bad.write_text("{}")
    with pytest.raises(RC.CameraRefused, match="rejected candidate"):
        RC.build_proposal(world["source"], world["interface"], bad, world["reg"], expected_source_sha=world["src_sha"])


def test_cli_writes_the_proposal(world, tmp_path):
    out = tmp_path / "derived.json"
    rc = RC.main(["--source", str(world["source"]), "--source-sha256", world["src_sha"], "--interface", str(world["interface"]), "--topology", str(world["topology"]),
                  "--registration", str(world["reg"]), "--resolution", "128", "--out", str(out)])
    assert rc == 0
    saved = json.loads(out.read_text())
    assert saved["cameras"]["definitions_sha256"] == FF._canon_sha(saved["cameras"]["definitions"])
    assert RC.main(["--source", str(world["source"]), "--source-sha256", "1" * 64, "--interface", str(world["interface"]), "--topology", str(world["topology"]),
                    "--registration", str(world["reg"])]) == 2
