"""A work file is not a subject, and a board must measure its own light.

Negative fixtures: a scene that WOULD have rendered as the candidate
(2026-09-20, `lord-z-brightdiag-20260920T232649Z`: nine meshes, the
picture was Blender's default cube) is asserted to be refused now.
"""
from __future__ import annotations

import numpy as np
import pytest

from factory.qa import allowlist
from factory.qa import luminance

WORK_FILE = ["Beeruz_Body", "Beeruz_TeethLower", "Beeruz_TeethUpper",
             "Beeruz_Tongue", "Cube", "LeftEye", "RightEye",
             "af_candidate", "af_master"]


def test_candidate_plus_master_plus_cube_is_refused_not_rendered():
    with pytest.raises(allowlist.AllowListError) as err:
        allowlist.logical_subject("candidate", WORK_FILE)
    text = str(err.value)
    assert "'Cube'" in text and "factory-default" in text
    assert "'af_master'" in text and "meshy-target" in text


def test_the_bare_trio_is_refused():
    with pytest.raises(allowlist.AllowListError):
        allowlist.logical_subject("candidate", ["af_candidate", "af_master", "Cube"])


def test_a_declared_allow_list_isolates_the_candidate_and_names_the_rest():
    got = allowlist.logical_subject("candidate", WORK_FILE, ["af_candidate"])
    assert got["allow_list"] == ["af_candidate"]
    assert got["subject_of"] == {"af_candidate": "candidate"}
    assert got["mode"] == "declared"
    assert set(got["excluded"]) == set(WORK_FILE) - {"af_candidate"}
    assert "factory-default" in got["excluded"]["Cube"]
    assert "meshy-target" in got["excluded"]["af_master"]
    assert "not declared" in got["excluded"]["Beeruz_Body"]


@pytest.mark.parametrize("declared", [["af_candidate", "Cube"],
                                      ["af_candidate", "af_master"],
                                      ["af_candidate", "af_candidate_rollback_LOCKED"],
                                      ["ghost"], []])
def test_a_declaration_cannot_smuggle_a_foreign_object(declared):
    names = WORK_FILE + ["af_candidate_rollback_LOCKED"]
    with pytest.raises(allowlist.AllowListError):
        allowlist.logical_subject("candidate", names, declared)


def test_a_single_subject_file_still_declares_every_mesh():
    body = ["Beeruz_Body", "LeftEye", "RightEye", "Beeruz_Tongue"]
    got = allowlist.logical_subject("candidate", body)
    assert got["allow_list"] == sorted(body)
    assert got["mode"] == "single-subject-file"
    assert got["excluded"] == {}


def test_the_target_refuses_a_candidate_marker():
    with pytest.raises(allowlist.AllowListError):
        allowlist.logical_subject("meshy-target", ["af_master", "af_candidate"])


def test_an_unknown_subject_is_refused():
    with pytest.raises(allowlist.AllowListError):
        allowlist.logical_subject("hero", ["af_candidate"])


def _synthetic(bg, fg_value, fg_frac=0.25, vignette=0.02):
    """A flat background with a mild vignette and a square of foreground."""
    h = w = 100
    img = np.full((h, w, 3), bg, dtype=np.float64)
    img[:5, :, :] -= vignette
    img[-5:, :, :] -= vignette
    side = int(round((fg_frac * h * w) ** 0.5))
    img[20:20 + side, 20:20 + side, :] = fg_value
    return np.clip(img, 0.0, 1.0)


def test_luminance_finds_the_foreground_through_a_vignette():
    img = _synthetic(bg=0.6, fg_value=0.1)
    got = luminance.measure(img)
    assert got["mask_usable"] is True
    assert got["corners_within_tol"] is True
    assert abs(got["foreground_fraction"] - 0.25) < 0.01
    assert got["encoded_luma"]["median"] == pytest.approx(0.1, abs=1e-3)
    assert got["encoded_luma"]["fraction_below_threshold"] == 1.0
    assert got["linear_Y"]["median"] < got["encoded_luma"]["median"]


def test_luminance_marks_a_mask_unusable_when_the_mode_is_not_the_background():
    img = _synthetic(bg=0.6, fg_value=0.0, fg_frac=0.7)
    got = luminance.measure(img)
    assert got["background_rgb_8bit"] == [0, 0, 0]
    assert got["mask_usable"] is False


def test_luminance_refuses_a_non_image():
    with pytest.raises(ValueError):
        luminance.measure(np.zeros((10, 10)))
