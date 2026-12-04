# tests/unit/preserve/test_calibration.py
import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen

POLICY = {"schema": "af-preserve-gate-policy/1",
          "rules": {"distance.src_to_cand_p95_mm": {"bound": "le", "repeatability_multiple": 4.0},
                    "distance.cand_to_src_p95_mm": {"bound": "le", "repeatability_multiple": 4.0},
                    "normals.p95_deg": {"bound": "le", "repeatability_multiple": 4.0},
                    "curvature.survival_ratio": {"bound": "ge", "exact": 1.0, "repeatability_multiple": 4.0},
                    "ridges.survival_fraction": {"bound": "ge", "exact": 1.0},
                    "silhouette.min_iou": {"bound": "ge", "exact": 1.0, "repeatability_multiple": 4.0},
                    "landmarks.max_mm": {"bound": "le", "repeatability_multiple": 4.0},
                    "boundary.max_mm": {"bound": "le", "repeatability_multiple": 4.0},
                    "boundary.straddling_faces": {"bound": "le", "exact": 0},
                    "hits.hit_fraction": {"bound": "ge", "exact": 1.0},
                    "ownership.shells": {"bound": "le", "exact": 1},
                    "ownership.non_manifold_edges": {"bound": "le", "exact": 0},
                    "protected.max_mm": {"bound": "le", "exact": 0.01}}}


def _setup():
    from factory.preserve import instruments, subregions, cameras
    V, F, fc, feats = gen.featured_sheet()
    src = instruments.Surface(V, F, None)
    decl = {"schema": subregions.SUBREGIONS_SCHEMA, "source_sha256": gen.SOURCE_SHA,
            "regions": [{"id": "bump_a", "side": "left", "rule": {"kind": "box", "min": [0.16, 0.18, -1], "max": [0.40, 0.42, 1]}},
                        {"id": "bump_b", "side": "right", "rule": {"kind": "box", "min": [0.60, 0.18, -1], "max": [0.84, 0.42, 1]}}]}
    srs = subregions.resolve(decl, V, F)
    feature = {"ridge_edges": feats["ridge_edges"], "ridge_dihedral_deg": 20.0, "feature_tolerance_m": 0.02,
               "landmarks": feats["landmarks"], "class_boundary": feats["class_boundary"],
               "candidate_owner_face": fc, "source_owner": fc}
    cams = cameras.camera_set([{"name": "front", "right": [1, 0, 0], "up": [0, 0, 1], "size_px": 128}])
    return src, srs, feature, cams


def test_calibration_measures_repeatability_and_feature_maps():
    from factory.preserve import calibration
    src, srs, feature, cams = _setup()
    cal = calibration.calibrate_source(src, srs, feature, cams, samples=1500,
                                       certificate_digest="c" * 64, source_normals=None)
    assert cal.repeatability["distance"]["bump_a"]["src_to_cand_p95_mm"] < 0.05
    assert cal.repeatability["ridges"]["bump_a"]["survival_fraction"] == 0.0
    assert cal.import_control["positional_error_m"] == 0.0
    assert cal.feature_maps["bump_a"]["landmarks"] == ["bump_a"]
    assert cal.ladder_record is None and cal.render_noise is None
    assert len(cal.digest) == 64


def test_thresholds_are_bounded_by_repeatability_and_lookup_refuses_unknown():
    from factory.preserve import calibration, refusals
    src, srs, feature, cams = _setup()
    cal = calibration.calibrate_source(src, srs, feature, cams, samples=1500,
                                       certificate_digest="c" * 64, source_normals=None)
    gc = calibration.derive_gate_contracts(cal, POLICY)
    t = calibration.lookup(gc, "distance", "src_to_cand_p95_mm", "bump_a")
    assert t.bound == "le" and t.value >= t.floor and t.value == max(4.0 * t.floor, t.floor)
    r = calibration.lookup(gc, "ridges", "survival_fraction", "bump_a")
    assert r.bound == "ge" and r.value == 1.0
    with pytest.raises(refusals.Refused) as info:
        calibration.lookup(gc, "distance", "src_to_cand_p95_mm", "nowhere")
    assert info.value.code == "GATE_UNCALIBRATED"


def test_package_round_trip(tmp_path):
    from factory.preserve import calibration
    src, srs, feature, cams = _setup()
    cal = calibration.calibrate_source(src, srs, feature, cams, samples=1500,
                                       certificate_digest="c" * 64, source_normals=None)
    gc = calibration.derive_gate_contracts(cal, POLICY)
    calibration.write_package(cal, gc, tmp_path)
    cal2, gc2 = calibration.read_package(tmp_path)
    assert cal2.digest == cal.digest and gc2.digest == gc.digest
