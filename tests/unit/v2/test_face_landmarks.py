"""landmarks-2.0.0 battery: the additive facial-landmark vocabulary.

Proves: the frozen v1 contract is byte-identical and skelfit cannot
see the new vocabulary; every new set exists, validates, mirrors
exactly, and anchors to the audited S0/S1 structures; the virtual
mandible frame is non-degenerate and exactly mirrored; the committed
artifact regenerates byte-identically (double-run + committed bytes).
"""

from __future__ import annotations

import json

import pytest

from builder.v2 import (
    base_data,
    face_landmarks,
    skeleton_fit,
)


@pytest.fixture(scope="module")
def base():
    return base_data.load_base_body()


@pytest.fixture(scope="module")
def landmarks_v1():
    return base_data.load_landmarks()


@pytest.fixture(scope="module")
def sym():
    return base_data.load_symmetry_map()


@pytest.fixture(scope="module")
def doc(base, landmarks_v1, sym):
    return face_landmarks.generate(base, landmarks_v1, sym)


@pytest.fixture(scope="module")
def committed():
    return face_landmarks.load_face_landmarks()


def test_battery_all_pass(doc, base, landmarks_v1, sym):
    checks = face_landmarks.validate_face_landmarks(
        doc, base, landmarks_v1, sym)
    assert [c["name"] for c in checks if not c["ok"]] == []


def test_committed_artifact_matches_generator(doc, committed):
    assert (base_data.canonical_json_bytes(doc)
            == base_data.canonical_json_bytes(committed))


def test_double_run_byte_identity(doc, base, landmarks_v1, sym):
    again = face_landmarks.generate(base, landmarks_v1, sym)
    assert (base_data.canonical_json_bytes(doc)
            == base_data.canonical_json_bytes(again))


def test_version_and_counts(committed):
    # 2.0.1 = the lb1-r9 promotion re-issue: sets byte-identical to
    # the archived 2.0.0 artifact, input pins re-issued (test below)
    assert committed["version"] == "landmarks-2.0.1"
    assert len(committed["sets"]) == 55
    assert sorted(committed["sets"]) == sorted(
        face_landmarks.EXPECTED_SETS)
    assert committed["inputs"]["landmarks_v1_set_count"] == 67


def test_frozen_v1_contract_untouched(landmarks_v1, committed):
    """The 67-set landmarks.json is byte-identical to the hash pinned
    everywhere (provenance, calibration inputs, stage archives) and
    the v2 artifact pins that same hash as its input."""
    v1_hash = base_data.landmark_hash(landmarks_v1)
    prov = base_data.load_provenance()
    assert prov["canonical"]["landmark_hash"] == v1_hash
    cal = json.loads((base_data.PRODUCTION_BASE_DIR
                      / "calibration.json").read_text())
    assert cal["inputs"]["landmark_hash"] == v1_hash
    assert committed["inputs"]["landmarks_v1_hash"] == v1_hash
    assert len(landmarks_v1["sets"]) == 67


def test_skelfit_cannot_see_the_new_vocabulary(base, landmarks_v1,
                                               committed):
    """skeleton_fit consumes only the frozen v1 file; its output hash
    equals the provenance pin, and feeding it a landmarks dict PLUS
    the new sets changes nothing (it reads its 67 sets by name)."""
    prov = base_data.load_provenance()
    fit = skeleton_fit.fit_skeleton(base, landmarks_v1)
    assert skeleton_fit.fit_hash(fit) == prov["skeleton_fit"]["fit_hash"]
    merged = {"asset": landmarks_v1["asset"],
              "sets": dict(landmarks_v1["sets"], **committed["sets"])}
    fit2 = skeleton_fit.fit_skeleton(base, merged)
    assert skeleton_fit.fit_hash(fit2) == skeleton_fit.fit_hash(fit)


def test_canonical_geometry_untouched(base):
    prov = base_data.load_provenance()
    assert prov["geometry_revision"] == "lb1-r9-body"
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])
    assert (base_data.uv_hash(base) == prov["canonical"]["uv_hash"])


def test_reissue_sets_identical_to_the_archived_2_0_0(committed):
    """The historical 2.0.0 artifact is archived byte-exact; the
    2.0.1 re-issue changes ONLY the version string and input pins."""
    import json
    old = json.loads((base_data.R8_STAGE_DIR / "face_landmarks.json")
                     .read_text(encoding="utf-8"))
    assert old["version"] == "landmarks-2.0.0"
    assert committed["sets"] == old["sets"]
    assert committed["classification"] == old["classification"]
    assert committed["virtual"] == old["virtual"]
    assert committed["omitted"] == old["omitted"]


def test_mandible_frame_pins(committed):
    fr = committed["mandible_frame"]
    assert fr["hinge_l"][0] > 0.06
    assert fr["hinge_l"][0] == -fr["hinge_r"][0]
    assert fr["hinge_l"][1:] == fr["hinge_r"][1:]
    assert fr["axis"] == [1.0, 0.0, 0.0]
    assert fr["mandible_center"][0] == 0.0
    assert fr["lower_jaw_set"] == "lower_jaw"
    assert "NO Jaw bone" in fr["usage"]


def test_classifications_recorded(committed):
    cls = committed["classification"]
    assert cls["eyelid_upper.L"] == "ring"
    assert cls["ear_base.L"] == "ring"
    assert cls["lip_upper"] == "path"
    assert cls["nose_bridge"] == "path"
    assert cls["facial_midline"] == "path"
    assert cls["lower_jaw"] == "region"
    assert cls["nostril.L"] == "region"
    assert cls["mouth_corner.L"] == "fixed"
    assert cls["jaw_hinge.L"] == "centroid"
    assert set(cls.values()) <= {"fixed", "centroid", "ring", "path",
                                 "region"}


def test_omissions_are_recorded_decisions(committed):
    om = committed["omitted"]
    assert "cupid_bow.L/R" in om
    assert "oral_aperture" in om
    assert "chin_left/right" in om
    assert "cranium_front/back" in om


def test_generation_refuses_a_tampered_body(base, landmarks_v1, sym):
    """STOP behavior: the battery pins the canonical mesh hash, so a
    tampered body cannot silently produce a 'valid' artifact."""
    tampered = dict(base)
    tampered["verts"] = [list(v) for v in base["verts"]]
    tampered["verts"][0][0] += 0.001
    doc = face_landmarks.generate(tampered, landmarks_v1, sym)
    checks = face_landmarks.validate_face_landmarks(
        doc, base, landmarks_v1, sym)  # validated against the REAL body
    failing = [c["name"] for c in checks if not c["ok"]]
    assert "geometry_pinned" in failing
