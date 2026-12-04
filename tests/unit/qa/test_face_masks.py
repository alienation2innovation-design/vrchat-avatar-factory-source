"""Transition-mask generator controls.  SYNTHETIC world only (tests/unit/qa/relay_world_fixtures.py); nothing here is Relay evidence."""
from __future__ import annotations

import numpy as np
import pytest

from factory.qa import face_fidelity as FF
from factory.qa import face_masks as FM
from tests.unit.qa import relay_world_fixtures as W


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return W.write_world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def built(world):
    return FM.build_masks(world["interface"], world["topology"], W.hand_cameras(), to_source=W.REG)


def test_masks_are_narrow_nonempty_and_pass_their_own_check(built):
    d = built["definition"]
    assert FM.mask_problems(built["masks"], d, built["protected"]) == []
    front = d["cameras"]["front"]
    assert sorted(front["visible_eyes"]) == ["left", "right"]
    assert 0 < front["area_fraction"] < 0.05, front          # narrow: aperture + 1 mm rim, a few percent of the field at most
    assert front["max_area_fraction"] >= front["area_fraction"]
    assert d["definition_sha256"] == FM._canon({k: v for k, v in d.items() if k != "definition_sha256"})


def test_far_eye_is_occluded_in_the_side_camera(built):
    side = built["definition"]["cameras"]["side_left"]
    assert side["visible_eyes"] == ["left"], side           # the right eye is on the far side of the head at 80 degrees
    assert side["area_px"] > 0


def test_deterministic(world, built):
    again = FM.build_masks(world["interface"], world["topology"], W.hand_cameras(), to_source=W.REG)
    assert again["sha256"] == built["sha256"]
    assert all(np.array_equal(again["masks"][k], built["masks"][k]) for k in built["masks"])


def test_registration_is_honoured(tmp_path):
    a = W.write_world(tmp_path / "scaled")
    b = W.write_world(tmp_path / "plain", interface_in_source_space=True)
    ma = FM.build_masks(a["interface"], a["topology"], W.hand_cameras(), to_source=W.REG)
    mb = FM.build_masks(b["interface"], b["topology"], W.hand_cameras())
    for k in ma["masks"]:
        inter = (ma["masks"][k] & mb["masks"][k]).sum()
        union = (ma["masks"][k] | mb["masks"][k]).sum()
        assert union and inter / union > 0.98


def test_oversized_mask_is_refused_by_the_builder_and_by_the_check(world, built):
    with pytest.raises(FM.MaskRefused, match="protected zone|exceeds"):
        FM.build_masks(world["interface"], world["topology"], W.hand_cameras(), to_source=W.REG, rim_out_mm=4.0)
    fat = FM.build_masks(world["interface"], world["topology"], W.hand_cameras(), to_source=W.REG, rim_out_mm=4.0, check=False)   # unsafe on purpose
    probs = FM.mask_problems(fat["masks"], fat["definition"], fat["protected"])
    assert any("outside_socket" in p for p in probs), probs
    # judged against the GOOD definition's frozen area, the same fat mask is also over the area limit and hash-mismatched
    probs = FM.mask_problems(fat["masks"], built["definition"], built["protected"])
    assert any("exceeds the frozen max_area_fraction" in p for p in probs) and any("mask_sha256" in p for p in probs), probs


@pytest.mark.parametrize("zone,dy_mm", [("eyeliner_band", 10.5), ("eyebrow_hair", 17.0), ("cheek", -10.5)])
def test_mask_over_a_protected_region_is_refused(world, built, zone, dy_mm):
    """A mask that is the correct aperture PLUS a patch over the eyeliner band / eyebrow / cheek is refused with that zone named."""
    cams = W.hand_cameras()
    cam = FF.normalize_camera(cams[0])
    geoms = FM.eye_geometry(world["interface"], world["topology"], W.REG)
    g = geoms["left"]
    lx, ly, _ = FM.plane_pixels(cam, g)
    patch = (np.abs(lx) < 4.0) & (np.abs(ly - dy_mm) < 1.0)
    masks = {k: v.copy() for k, v in built["masks"].items()}
    masks["front"] = masks["front"] | patch
    d = dict(built["definition"])
    d["cameras"] = {k: dict(v) for k, v in d["cameras"].items()}
    d["cameras"]["front"]["mask_sha256"] = FM.mask_sha256(masks["front"])
    d["cameras"]["front"]["max_area_fraction"] = 1.0
    d.pop("definition_sha256")
    d["definition_sha256"] = FM._canon(d)
    probs = FM.mask_problems(masks, d, built["protected"])
    assert any(f"zone {zone!r}" in p for p in probs), probs
    assert any("outside_socket" in p for p in probs)


def test_tampered_mask_and_tampered_definition_are_refused(built):
    masks = {k: v.copy() for k, v in built["masks"].items()}
    y, x = np.argwhere(masks["front"])[0]
    masks["front"][y, x] = False
    assert any("mask_sha256" in p for p in FM.mask_problems(masks, built["definition"], built["protected"]))
    d = {**built["definition"], "cameras": {k: dict(v) for k, v in built["definition"]["cameras"].items()}}
    d["cameras"]["front"]["max_area_fraction"] = 0.9
    assert any("definition_sha256" in p for p in FM.mask_problems(built["masks"], d, built["protected"]))


def test_missing_protected_zones_expected_eye_and_camera_set_mismatch_are_refused(built):
    assert any("no protected zones" in p for p in FM.mask_problems(built["masks"], built["definition"], None))
    empty = {k: np.zeros_like(v) for k, v in built["masks"].items()}
    d = {**built["definition"], "cameras": {k: dict(v) for k, v in built["definition"]["cameras"].items()}}
    for k in d["cameras"]:
        d["cameras"][k]["mask_sha256"] = FM.mask_sha256(empty[k])
    d.pop("definition_sha256")
    d["definition_sha256"] = FM._canon(d)
    assert any("declared to show" in p for p in FM.mask_problems(empty, d, built["protected"]))
    assert any("differ from the definition" in p for p in FM.mask_problems({"front": built["masks"]["front"]}, built["definition"], built["protected"]))


def test_unreadable_or_incomplete_opening_data_is_refused(world, tmp_path):
    import json
    topo = json.loads(world["topology"].read_text())
    del topo["eyes"]["right"]
    bad = tmp_path / "eye-topology.json"
    bad.write_text(json.dumps(topo))
    for side in ("left", "right"):
        (tmp_path / f"opening-{side}.json").write_text((world["root"] / f"opening-{side}.json").read_text())
    with pytest.raises(FM.MaskRefused, match="no 'right' eye"):
        FM.build_masks(world["interface"], bad, W.hand_cameras(), to_source=W.REG)
    topo = json.loads(world["topology"].read_text())
    del topo["eyes"]["left"]["views"]["source"]["front"]
    bad.write_text(json.dumps(topo))
    with pytest.raises(FM.MaskRefused, match="eye frame"):
        FM.build_masks(world["interface"], bad, W.hand_cameras(), to_source=W.REG)
