import numpy as np
import pytest

from factory.avatar import plate_silhouette as PS, reference_images as RI

SRC = r"C:/Users/developer/AppData/Local/Temp/b328/b328_body.npz"


def test_ground_verdicts_discard_what_cites_nothing_measurable():
    res = {"front": {"head": {"boundary_p95_mm": 3.1}, "torso": {"boundary_p95_mm": 0.8}}}
    kept, noise = PS.ground_verdicts([{"view": "front", "window": "head"}, {"view": "front", "window": "torso"}, {"view": "front", "window": None}], res)
    assert len(kept) == 1 and len(noise) == 2


def test_compare_identical_masks_scores_zero_boundary_distance():
    cams = RI.binding()["cameras"]
    m = np.zeros((cams["resolution"][1], cams["resolution"][0]), bool)
    m[1000:2000, 800:1200] = True
    r = PS.compare(m, m, "front", cams, {"all": (0.0, 1.8)})
    assert r["all"]["boundary_p95_mm"] == 0.0 and r["all"]["iou"] == 1.0
