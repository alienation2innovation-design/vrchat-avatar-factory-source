# tests/unit/preserve/test_visualgate.py
import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen
from tests.unit.preserve.test_buffers import _host_buffers


def _report_inputs(V, F, Vc):
    from factory.rc1 import silhouette as S
    a = _host_buffers(V, F)
    b = _host_buffers(Vc, F, bounds=S.frame_bounds(a["frame"]))
    return ({"depth_front": a["depth"], "mask_front": a["mask"]},
            {"depth_front": b["depth"], "mask_front": b["mask"]})


def test_clear_when_within_thresholds_and_refused_when_not():
    from factory.preserve import visualgate, refusals
    V, F, fc, feats = gen.featured_sheet()
    same_a, same_b = _report_inputs(V, F, V)
    noise = {"depth": 1e-6, "normal_deg": 0.01, "iou": 1e-6, "repeats": 5}
    thr = {"front": {"all": {"depth_p95_m": 1e-6, "normal_p95_deg": 0.01, "iou": 1.0 - 1e-6}}}
    rep = visualgate.evaluate_visual_regression(
        source_buffers=same_a, candidate_buffers=same_b, source_sha256=gen.SOURCE_SHA,
        candidate_sha256="b" * 64, camera_digest="c" * 64, render_digest="r" * 64, noise=noise,
        fidelity=None, subregions=None, candidate_origin_face=np.arange(len(F)),
        rgb_paths=("front-clay.png",), thresholds=thr)
    assert rep.verdict == "VISUAL_REGRESSION_CLEAR" and rep.rgb_evidence == ("front-clay.png",)
    Vl = gen.local_loss(V, F, feats["landmarks"]["bump_a"], 0.12, 0.025)
    lost_a, lost_b = _report_inputs(V, F, Vl)
    with pytest.raises(refusals.Refused) as info:
        visualgate.evaluate_visual_regression(
            source_buffers=lost_a, candidate_buffers=lost_b, source_sha256=gen.SOURCE_SHA,
            candidate_sha256="b" * 64, camera_digest="c" * 64, render_digest="r" * 64, noise=noise,
            fidelity=None, subregions=None, candidate_origin_face=np.arange(len(F)),
            rgb_paths=(), thresholds=thr)
    assert info.value.code == "VISUAL_REGRESSION_REFUSED"
    assert info.value.evidence["exceedances"][0]["camera"] == "front"


def test_missing_noise_or_threshold_is_uncalibrated():
    from factory.preserve import visualgate, refusals
    V, F, fc, feats = gen.featured_sheet()
    a, b = _report_inputs(V, F, V)
    with pytest.raises(refusals.Refused) as info:
        visualgate.evaluate_visual_regression(
            source_buffers=a, candidate_buffers=b, source_sha256=gen.SOURCE_SHA,
            candidate_sha256="b" * 64, camera_digest="c" * 64, render_digest="r" * 64,
            noise={"depth": 1e-6}, fidelity=None, subregions=None,
            candidate_origin_face=np.arange(len(F)), rgb_paths=(), thresholds={})
    assert info.value.code == "GATE_UNCALIBRATED"
