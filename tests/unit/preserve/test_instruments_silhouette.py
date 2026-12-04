# tests/unit/preserve/test_instruments_silhouette.py
import numpy as np

from tests.fixtures.preserve.synthetic import gen
from tests.unit.preserve.test_instruments_distance import _region_all


def _cams():
    from factory.preserve import cameras
    return cameras.camera_set([{"name": "front", "right": [1, 0, 0], "up": [0, 0, 1], "size_px": 256},
                               {"name": "top", "right": [1, 0, 0], "up": [0, 1, 0], "size_px": 256}])


def test_camera_digest_is_order_and_value_sensitive():
    from factory.preserve import cameras
    a = cameras.camera_digest(_cams())
    b = cameras.camera_digest(cameras.camera_set([{"name": "front", "right": [1, 0, 0], "up": [0, 0, 1], "size_px": 255}]))
    assert len(a) == 64 and a != b


def test_identity_iou_is_one_and_local_loss_lowers_the_side_view():
    from factory.preserve import instruments as I
    V, F, fc, feats = gen.featured_sheet()
    ctx = I.MeasureContext(1000, 0, {}, _cams())
    reg = _region_all(V, F)
    same = I.measure_silhouette(I.Surface(V, F, None), I.Surface(V, F, np.arange(len(F))), reg, ctx)
    assert same.values["front"]["iou"] == 1.0 and same.values["min_iou"] == 1.0
    Vl = gen.local_loss(V, F, feats["landmarks"]["bump_a"], 0.12, 0.025)
    lost = I.measure_silhouette(I.Surface(V, F, None), I.Surface(Vl, F, np.arange(len(F))), reg, ctx)
    assert lost.values["front"]["iou"] < 0.999
    assert lost.values["top"]["iou"] > 0.999          # top view cannot see height
