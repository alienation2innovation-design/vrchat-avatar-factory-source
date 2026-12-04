import numpy as np
import trimesh

from factory.avatar import reference_images as RI, reference_panel as RP, source_defect as SD


def test_plate_projection_reproduces_every_calibrated_landmark():
    cams = RI.binding()["cameras"]
    for view in RI.VIEWS:
        for name, lm in cams["views"][view]["landmarks"].items():
            px = RI.project(lm["world_m"], view, cams)[0]
            assert np.linalg.norm(px - np.asarray(lm["pixel"])) < 0.01, (view, name)


def test_binding_is_the_source_authority_generation_and_plates_match_the_binding():
    b = RI.binding()
    assert b["meshy_task_id"] and not b["missing_previews"] and all(p["matches_binding"] for p in b["plates"].values())


def test_view_for_normal_picks_the_plate_that_faces_the_surface():
    assert RI.view_for_normal([0, -1, 0]) == "front" and RI.view_for_normal([0, 1, 0.1]) == "back" and RI.view_for_normal([1, 0, 0]) == "left" and RI.view_for_normal([-1, 0.1, 0]) == "right"


def _plate_with_bump(bump_mm):
    ico = trimesh.creation.icosphere(subdivisions=4, radius=0.08)
    V = np.asarray(ico.vertices).copy()
    top = np.argmax(V[:, 2])
    near = np.linalg.norm(V - V[top], axis=1) < 0.008
    V[near] += (bump_mm / 1000.0) * (V[near] / np.linalg.norm(V[near], axis=1)[:, None]) * np.cos(np.linalg.norm(V[near] - V[top], axis=1) / 0.008 * np.pi / 2)[:, None]
    return V, np.asarray(ico.faces), V[top]


def test_source_defect_detector_nominates_a_local_bump_and_not_a_clean_surface():
    V, F, _top = _plate_with_bump(4.0)
    flags = SD.detect(V, F)
    assert flags and flags[0]["height_mm"] > 2.0 and flags[0]["extent_mm"] < 14.0
    clean = trimesh.creation.icosphere(subdivisions=4, radius=0.08)
    assert SD.detect(np.asarray(clean.vertices), np.asarray(clean.faces)) == []        # negative control: the same sphere without the bump has no flag


def test_fair_patch_removes_the_bump_and_leaves_the_surroundings():
    V, F, top = _plate_with_bump(4.0)
    out, rep = SD.fair_patch(V, F, top, 0.012, boundary_rings=2)
    r_before = np.linalg.norm(V[np.argmax(V[:, 2])])
    assert np.linalg.norm(out, axis=1).max() < r_before - 0.002
    far = np.linalg.norm(V - top, axis=1) > 0.05
    assert np.array_equal(out[far], V[far])


def test_group_flags_merges_the_tip_and_base_of_one_artefact():
    rows = [{"region": "head", "centre_m": [0, 0, 0]}, {"region": "head", "centre_m": [0, 0, 0.02]}, {"region": "head", "centre_m": [0.3, 0, 0]}, {"region": "tail", "centre_m": [0, 0, 0.01]}]
    groups = SD.group_flags(rows)
    assert sorted(len(g["rows"]) for g in groups) == [1, 1, 2]


def test_reference_pair_image_keeps_both_sides_and_a_label():
    from PIL import Image
    a, b = Image.new("RGB", (100, 100), (200, 0, 0)), Image.new("RGB", (100, 100), (0, 200, 0))
    p = RP.pair_image(a, b, "x", height=100)
    assert p.width > 200 and p.getpixel((10, 60))[0] > 150 and p.getpixel((p.width - 10, 60))[1] > 150
