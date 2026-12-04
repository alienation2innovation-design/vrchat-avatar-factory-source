"""Must-pass / must-fail fixtures for the Relay eye rim gates (factory/qa/eye_rim.py).

Control: the synthetic painted pair (continuous upper/lower paths) and the real Relay mapping (skipped
when the builds are absent).  Failures use the REAL old sawtooth patch outlines and edited copies of
the control.
"""
from __future__ import annotations

import copy
import functools
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import relay_eye_map as R
from factory.qa import eye_rim

REPO = Path(__file__).resolve().parents[3]
GLB = REPO / "builds/_work/relay-v1/meshy-budget-import-20261003T2150-recovery/generation/meshy/01a10473-d546-76bf-a45b-88199cd192a2/model.glb"
SHA = "700b5dcf91d3ad5ac91f1aa12e19433f084b8be0e8baff51db302e596c668562"
PARAMS = REPO / ".local/relay-face-v6-root-20261004/parameters.json"

# real old Relay eye-patch outlines, eye-local mm (axis, up) -- the sawtooth the new rim replaces
OLD_LEFT_MM = [[-25.34, -0.93], [-15.5, -4.09], [-7.07, -1.49], [-2.89, -9.34], [3.89, -3.57], [10.57, -9.42], [28.72, -0.43], [16.22, 1.88],
               [19.95, 5.56], [12.52, 1.7], [1.2, 8.81], [-8.09, 4.43], [-7.7, 4.56], [-13.79, 2.38], [-12.68, -0.03]]
OLD_RIGHT_MM = [[-15.2, 0.43], [-12.42, -5.0], [7.95, -8.79], [14.17, -3.63], [16.9, 0.46], [13.14, 4.32], [4.0, 4.4], [-9.99, 2.9], [-18.56, 4.9]]


@functools.lru_cache(maxsize=1)
def _control():
    target, image, eyes = R.synthetic_scene()
    return {s: R.build_eye_mapping(s, target, image, eyes[s], "synthetic", half=0.03, res=0.0001)[0] for s in ("left", "right")}


def control():
    return {"schema": eye_rim.SCHEMA, "eyes": copy.deepcopy(_control())}


def set_contour(eye, xy):
    """Re-derive paths from a replacement closed contour (eye-local xy, metres)."""
    xy = R.resample_closed(np.asarray(xy, float), R.CONTOUR_SAMPLES)
    i_in, i_out, up, lo = R._split_paths(xy, eye["frame"]["lateral_sign"])
    eye["contour"]["xy"] = xy.tolist()
    eye["upper"]["xy"] = R.resample_open(xy[up], 33).tolist()
    eye["lower"]["xy"] = R.resample_open(xy[lo], 33).tolist()
    eye["upper"]["xy"][0] = eye["lower"]["xy"][0] = xy[i_in].tolist()
    eye["upper"]["xy"][-1] = eye["lower"]["xy"][-1] = xy[i_out].tolist()
    eye["contour"]["xyz"] = [[xy_[0] + eye["frame"]["center"][0], xy_[1] + eye["frame"]["center"][1], 0.0] for xy_ in xy]


def test_synthetic_control_passes():
    m = control()
    assert eye_rim.check_mapping(m) == []
    for side in ("left", "right"):
        meas = eye_rim.measure_eye(m["eyes"][side])
        assert meas["paint_outside_fraction"] < 0.02 and 0.9 < meas["area_ratio_vs_aperture"] < 1.06


@pytest.mark.parametrize("side,mm", [("left", OLD_LEFT_MM), ("right", OLD_RIGHT_MM)])
def test_real_old_sawtooth_patch_outline_is_refused(side, mm):
    m = control()
    set_contour(m["eyes"][side], np.array(mm) / 1000.0)
    problems = eye_rim.check_eye(m["eyes"][side], side)
    if side == "left":  # the left outline zig-zags: the path-shape gates themselves fire
        assert any("reverses direction" in p or "turning" in p or "curvature jump" in p or "self-crosses" in p for p in problems), problems
    assert any("crosses painted" in p or "exposes non-aperture" in p or "rim area" in p for p in problems), problems
    assert eye_rim.check_mapping(m)


def test_rim_smaller_than_painted_eye_is_refused():
    m = control()
    e = m["eyes"]["left"]
    xy = np.array(e["contour"]["xy"])
    c = xy.mean(0)
    set_contour(e, c + 0.8 * (xy - c))
    problems = eye_rim.check_eye(e, "left")
    assert any("crosses painted sclera/iris" in p for p in problems), problems


def test_rim_that_takes_in_the_lash_band_is_refused():
    m = control()
    e = m["eyes"]["right"]
    xy = np.array(e["contour"]["xy"])
    c = xy.mean(0)
    grown = c + 1.0 * (xy - c)
    grown[:, 1] += np.where(xy[:, 1] > c[1], 0.0045, 0.0)  # lift the upper margin into the lash band
    set_contour(e, grown)
    problems = eye_rim.check_eye(e, "right")
    assert any("eyelash/brow" in p for p in problems), problems
    assert any("exposes non-aperture" in p or "rim area" in p for p in problems), problems


def test_disconnected_contour_is_refused():
    m = control()
    e = m["eyes"]["left"]
    xy = np.array(e["contour"]["xy"])
    e["contour"]["xy"] = np.vstack([xy[:90], xy[170:]]).tolist()
    e["contour"]["xyz"] = np.vstack([np.array(e["contour"]["xyz"])[:90], np.array(e["contour"]["xyz"])[170:]]).tolist()
    assert any("open/disconnected" in p for p in eye_rim.check_eye(e, "left"))


def test_direction_reversing_path_is_refused():
    m = control()
    e = m["eyes"]["left"]
    up = np.array(e["upper"]["xy"])
    up[10:20] = up[10:20][::-1]
    e["upper"]["xy"] = up.tolist()
    assert any("reverses direction" in p for p in eye_rim.check_eye(e, "left"))


def test_self_crossing_contour_is_refused():
    m = control()
    e = m["eyes"]["right"]
    xy = np.array(e["contour"]["xy"])
    xy[[60, 190]] = xy[[190, 60]]  # bow-tie
    e["contour"]["xy"] = xy.tolist()
    assert any("self-crosses" in p for p in eye_rim.check_eye(e, "right"))


def test_mirrored_or_borrowed_side_is_refused():
    m = control()
    left = m["eyes"]["left"]
    right = copy.deepcopy(left)
    right["side"] = "right"
    right["frame"]["lateral_sign"] = -1.0
    right["frame"]["center"][0] = -left["frame"]["center"][0]
    for part in ("contour", "upper", "lower"):
        right[part]["xy"] = (np.array(left[part]["xy"]) * np.array([-1, 1])).tolist()
        right[part]["xyz"] = (np.array(left[part]["xyz"]) * np.array([-1, 1, 1])).tolist()
        right[part]["face"] = [f + 1 for f in left[part]["face"]]
    m["eyes"]["right"] = right
    assert any("mirrored or borrowed" in p or "mirror of the left" in p for p in eye_rim.check_bilateral(left, right))
    assert any("borrowed" in p for p in eye_rim.check_mapping(m))


def test_shared_faces_between_sides_are_refused():
    m = control()
    m["eyes"]["right"]["contour"]["face"] = list(m["eyes"]["left"]["contour"]["face"])
    assert any("share" in p for p in eye_rim.check_bilateral(m["eyes"]["left"], m["eyes"]["right"]))


def test_non_bilateral_and_ambiguous_are_refused():
    m = control()
    del m["eyes"]["right"]
    assert any("non-bilateral" in p for p in eye_rim.check_mapping(m))
    m = control()
    m["eyes"]["left"]["classification"]["class"] = "AMBIGUOUS"
    assert any("AMBIGUOUS" in p for p in eye_rim.check_mapping(m))
    m = control()
    m["eyes"]["right"]["classification"]["class"] = "TEXTURE_ONLY"
    assert any("TEXTURE_ONLY" in p for p in eye_rim.check_mapping(m))


def test_missing_evidence_masks_cannot_pass():
    m = control()
    del m["eyes"]["left"]["evidence"]
    assert eye_rim.check_eye(m["eyes"]["left"], "left")  # missing key refused outright


# --------------------------------------------------------------- closed seam (Blink 100%)

def _arc(n=33, jitter=0.0, zig=0.0, seed=0):
    t = np.linspace(0, 1, n)
    base = np.c_[0.030 * t, 0.004 * np.sin(np.pi * t), 0.0004 * np.sin(np.pi * t)]
    rng = np.random.default_rng(seed)
    out = base + rng.normal(0, jitter, base.shape)
    out[:, 2] += zig * ((-1.0) ** np.arange(n))
    return out


def test_closed_seam_smooth_shared_passes():
    u = _arc()
    l = u + np.array([0, 0, 0.00002])
    assert eye_rim.check_closed_seam(u, l) == []


def test_closed_seam_gap_is_refused():
    u = _arc()
    l = u.copy()
    l[:, 1] -= 0.0008
    assert any("rims differ" in p for p in eye_rim.check_closed_seam(u, l))


def test_closed_seam_corrugation_is_refused():
    u = _arc(zig=0.00005)
    assert any("corrugated" in p for p in eye_rim.check_closed_seam(u, u.copy()))


def test_closed_seam_shape_mismatch_is_refused():
    assert eye_rim.check_closed_seam(_arc(33), _arc(32))


# --------------------------------------------------------------- real data

real_data = pytest.mark.skipif(not (GLB.exists() and PARAMS.exists()), reason="Relay build artifacts absent")


@real_data
def test_real_relay_mapping_passes_and_old_outline_fails_on_same_eye():
    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    mapping, _, _, _ = R.build_mapping(GLB, SHA, params)
    assert eye_rim.check_mapping(mapping) == []
    bad = copy.deepcopy(mapping)
    set_contour(bad["eyes"]["left"], np.array(OLD_LEFT_MM) / 1000.0)
    assert eye_rim.check_eye(bad["eyes"]["left"], "left")
