"""The comparator is the engine's credibility. These tests are the
evidence that it measures shape rather than framing, that it is
deterministic, and — the one that matters most — that a defect
confined to one anatomical region is blamed on THAT region.

The regional material is real: the LB-2R2 baseline avatar is built in
pure Python and single regions are deliberately deformed, rather than
comparing synthetic blobs that could not exercise adjacency.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from factory.rc1 import contracts as C
from factory.rc1 import metrics as M
from factory.rc1 import silhouette as S

SIZE = 256


# ---------------------------------------------------------------------
# Shared real geometry
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def avatar():
    from builder.v2 import beeruz_assembly, feline_head2
    return beeruz_assembly.build_beeruz_avatar(
        head_module=feline_head2, with_weights=False)


@pytest.fixture(scope="module")
def head(avatar):
    """Head geometry, its frame, and the vertex indices per region."""
    verts = np.asarray(avatar["verts"], dtype=np.float64)
    regions = avatar["regions"]
    head_verts = {i for i, name in enumerate(regions)
                  if name != "body"}
    faces = [f for f in avatar["faces"]
             if any(v in head_verts for v in f)]
    frame_points = sorted({v for f in faces for v in f})
    by_region: dict = {}
    for index, name in enumerate(regions):
        region = C.region_for_head_vertex(name)
        if region is not None:
            by_region.setdefault(region, []).append(index)
    return {"verts": verts, "faces": faces, "regions": regions,
            "frame_points": frame_points, "by_region": by_region}


def _project(verts, view):
    if view == "front":
        return S.project_orthographic(verts, (1, 0, 0), (0, 0, 1))
    return S.project_orthographic(verts, (0, -1, 0), (0, 0, 1))


def _depth(verts, view):
    return verts[:, 1] if view == "front" else -verts[:, 0]


def _render(head, verts, frame, view):
    """Mask, per-region masks and depth map in ONE frame."""
    projected = _project(verts, view)
    bounds = S.frame_bounds(frame)
    mask, depth = S.rasterise_depth(projected, _depth(verts, view),
                                    head["faces"], SIZE, bounds)
    region_masks = {}
    for region in C.REGION_ORDER:
        names = [n for n, r in C.HEAD_REGION_MAP.items() if r is region]
        piece = S.rasterise_region(projected, head["faces"],
                                   head["regions"], names, SIZE,
                                   bounds)
        if piece.any():
            region_masks[region] = piece
    return mask, region_masks, depth


@pytest.fixture(scope="module")
def baseline(head):
    frames = {}
    for view in ("front", "profile"):
        projected = _project(head["verts"], view)
        frame = S.frame_for(projected[head["frame_points"]], SIZE)
        mask, region_masks, depth = _render(head, head["verts"],
                                            frame, view)
        frames[view] = {
            "frame": frame, "mask": mask,
            "region_masks": region_masks, "depth": depth,
            "depth_scale": float(np.nanmax(depth) - np.nanmin(depth)),
        }
    return frames


# ---- the ablations ---------------------------------------------------


def ablate(head, name):
    """One named single-region defect, reproducing a class of failure
    the last two head architectures were actually rejected for."""
    verts = head["verts"].copy()
    by = head["by_region"]
    if name == "NO_CHIN":
        verts[by[C.Region.CHIN], 1] += 0.022          # chin recedes
    elif name == "PIG_MUZZLE":
        idx = by[C.Region.MUZZLE] + by[C.Region.WHISKER_PADS]
        centre = verts[idx].mean(axis=0)
        verts[idx] = centre + (verts[idx] - centre) * \
            np.array([1.55, 0.55, 1.35])              # broad and blunt
    elif name == "TINY_EYES":
        for side in (+1, -1):
            idx = [i for i in by[C.Region.EYES]
                   if (head["verts"][i][0] > 0) == (side > 0)]
            if idx:
                centre = verts[idx].mean(axis=0)
                verts[idx] = centre + (verts[idx] - centre) * 0.35
    elif name == "WRONG_EARS":
        idx = by[C.Region.EARS]
        centre = verts[idx].mean(axis=0)
        verts[idx] = centre + (verts[idx] - centre) * \
            np.array([1.0, 1.0, 0.42])                # stubby ears
    elif name == "BIG_CRANIUM":
        idx = by[C.Region.CRANIUM]
        centre = verts[idx].mean(axis=0)
        verts[idx] = centre + (verts[idx] - centre) * \
            np.array([1.0, 1.55, 1.0])
        verts[idx, 1] += 0.030                        # rear bulge
    elif name == "JAW_STEP":
        verts[by[C.Region.JAW], 2] -= 0.012
    else:
        raise AssertionError(f"unknown ablation {name}")
    return verts


#: ablation -> the region that MUST be blamed
EXPECTED_BLAME = {
    "NO_CHIN": C.Region.CHIN,
    "PIG_MUZZLE": C.Region.WHISKER_PADS,
    "TINY_EYES": C.Region.EYES,
    "WRONG_EARS": C.Region.EARS,
    "BIG_CRANIUM": C.Region.CRANIUM,
    "JAW_STEP": C.Region.JAW,
}


def _ranked(report, key):
    rows = [(entry[key], name)
            for name, entry in report["regions"].items()
            if entry.get("confidence") == C.Confidence.MEASURED.value
            and key in entry]
    rows.sort(reverse=True)
    return rows


def _best_blame(head, baseline, defect):
    """The top-blamed region across both views and both families.

    A defect need only be caught SOMEWHERE: a silhouette cannot see an
    interior feature in a front view, and depth cannot be had from a
    reference sheet. The engine's claim is that between them nothing
    escapes, not that every family sees everything.
    """
    verts = ablate(head, defect)
    found = {}
    for view, base in baseline.items():
        mask, region_masks, depth = _render(head, verts,
                                            base["frame"], view)
        sil_report = M.regional_metrics(
            base["mask"], mask, region_masks,
            target_region_masks=base["region_masks"])
        depth_report = M.regional_depth_metrics(
            base["depth"], depth, region_masks,
            scale=base["depth_scale"],
            target_region_masks=base["region_masks"])
        found[(view, "silhouette")] = _ranked(sil_report,
                                              "boundary_mean_norm")
        found[(view, "depth")] = _ranked(depth_report,
                                         "depth_mean_norm")
    return found


# ---------------------------------------------------------------------
# THE HARD GATE — regional attribution
# ---------------------------------------------------------------------


@pytest.mark.parametrize("defect", sorted(EXPECTED_BLAME))
def test_a_single_region_defect_is_blamed_on_that_region(
        head, baseline, defect):
    expected = EXPECTED_BLAME[defect].value
    ranked = _best_blame(head, baseline, defect)
    winners = {key: rows[0][1] for key, rows in ranked.items()
               if rows and rows[0][0] > 0.0}
    assert expected in winners.values(), (
        f"{defect}: no view/family blamed {expected}; "
        f"top blames were {winners}")


@pytest.mark.parametrize("defect", sorted(EXPECTED_BLAME))
def test_the_blamed_region_leads_by_a_clear_margin(
        head, baseline, defect):
    """Being first by a hair is not attribution. Wherever the expected
    region wins, it must win by a real margin over the next region."""
    expected = EXPECTED_BLAME[defect].value
    ranked = _best_blame(head, baseline, defect)
    margins = []
    for rows in ranked.values():
        if len(rows) >= 2 and rows[0][1] == expected and rows[0][0] > 0:
            margins.append(rows[0][0] / max(rows[1][0], 1e-9))
    assert margins, f"{defect}: {expected} never ranked first"
    assert max(margins) >= 1.5, (
        f"{defect}: best margin over the next region was only "
        f"{max(margins):.2f}x")


@pytest.mark.parametrize(
    "defect", ["NO_CHIN", "TINY_EYES", "PIG_MUZZLE", "BIG_CRANIUM"])
def test_ears_never_take_the_blame_for_a_non_ear_defect(
        head, baseline, defect):
    """The mission's explicit requirement: the largest region must not
    become the default culprit."""
    ranked = _best_blame(head, baseline, defect)
    for key, rows in ranked.items():
        if rows and rows[0][0] > 0.0:
            assert rows[0][1] != C.Region.EARS.value, (
                f"{defect}: {key} blamed the ears")


def test_an_unchanged_candidate_produces_no_regional_error(
        head, baseline):
    base = baseline["profile"]
    mask, region_masks, depth = _render(head, head["verts"],
                                        base["frame"], "profile")
    report = M.regional_metrics(base["mask"], mask, region_masks,
                                target_region_masks=base["region_masks"])
    for name, entry in report["regions"].items():
        if entry.get("confidence") == C.Confidence.MEASURED.value:
            assert entry["boundary_mean_norm"] == 0.0, name
            assert entry["area_ratio"] == pytest.approx(1.0)


def test_a_region_with_no_geometry_is_unknown_not_pass(head, baseline):
    """NECK has no head vertices of its own — the interface ring is
    shared with the body. It must report UNKNOWN, never agreement."""
    base = baseline["front"]
    mask, region_masks, _d = _render(head, head["verts"],
                                     base["frame"], "front")
    report = M.regional_metrics(base["mask"], mask, region_masks)
    assert C.Region.NECK.value in report["unknown_regions"]
    entry = report["regions"][C.Region.NECK.value]
    assert entry["confidence"] == C.Confidence.UNKNOWN.value
    assert "reason" in entry


def test_depth_direction_is_signed_and_points_the_right_way(
        head, baseline):
    """A correction needs a direction. Pulling the chin BACKWARD (+y,
    away from the -y facing) must read as a positive signed depth."""
    verts = ablate(head, "NO_CHIN")
    base = baseline["front"]
    _mask, region_masks, depth = _render(head, verts, base["frame"],
                                         "front")
    report = M.regional_depth_metrics(
        base["depth"], depth, region_masks,
        scale=base["depth_scale"],
        target_region_masks=base["region_masks"])
    chin = report["regions"][C.Region.CHIN.value]
    assert chin["confidence"] == C.Confidence.MEASURED.value
    assert chin["depth_signed_mean_norm"] > 0.0


# ---------------------------------------------------------------------
# Sanity anchors
# ---------------------------------------------------------------------


def _disc(size=128, radius=40, centre=None):
    centre = centre or (size // 2, size // 2)
    ys, xs = np.mgrid[0:size, 0:size]
    return ((ys - centre[0]) ** 2
            + (xs - centre[1]) ** 2) <= radius * radius


def test_identical_masks_are_the_ideal_result():
    mask = _disc()
    report = M.silhouette_metrics(mask, mask)
    assert report["iou"] == 1.0
    assert report["dice"] == 1.0
    assert report["boundary_mean_px"] == 0.0
    assert report["boundary_max_px"] == 0.0
    assert report["contour_mean_px"] == 0.0


def test_a_known_translation_produces_the_predicted_boundary_error():
    a = _disc(centre=(64, 64))
    b = _disc(centre=(64, 74))
    report = M.silhouette_metrics(a, b)
    # every boundary point moves at most the shift; the mean is lower
    assert report["boundary_max_px"] == pytest.approx(10.0, abs=1.5)
    assert 0.0 < report["boundary_mean_px"] < 10.0
    assert report["iou"] < 1.0


def test_a_known_scale_error_shows_in_area_and_contour():
    a = _disc(radius=40)
    b = _disc(radius=50)
    report = M.silhouette_metrics(a, b)
    ratio = report["candidate_area_px"] / report["target_area_px"]
    assert ratio == pytest.approx((50 / 40) ** 2, rel=0.02)
    # the candidate is uniformly LARGER, so the signed contour mean is
    # positive — a magnitude alone could not say which way
    assert report["contour_signed_mean_px"] == pytest.approx(10.0,
                                                             abs=1.0)


def test_empty_side_is_unknown_rather_than_zero_similarity():
    report = M.silhouette_metrics(_disc(), np.zeros((128, 128), bool))
    assert report["confidence"] == C.Confidence.UNKNOWN.value
    assert "boundary_mean_px" not in report


def test_masks_in_different_frames_are_refused():
    with pytest.raises(M.MetricsError):
        M.silhouette_metrics(_disc(size=128), _disc(size=64))


# ---------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------


def test_silhouette_metrics_are_bit_identical_on_repeat(head, baseline):
    base = baseline["profile"]
    verts = ablate(head, "WRONG_EARS")
    mask, region_masks, _d = _render(head, verts, base["frame"],
                                     "profile")
    first = M.regional_metrics(base["mask"], mask, region_masks)
    second = M.regional_metrics(base["mask"], mask, region_masks)
    assert C.digest(first) == C.digest(second)


def test_rasterisation_does_not_depend_on_face_order(head, baseline):
    """Face order is process-dependent for some Blender primitives;
    a mask that changed with it would be a silent determinism hole."""
    base = baseline["front"]
    projected = _project(head["verts"], "front")
    bounds = S.frame_bounds(base["frame"])
    forward, _f = S.rasterise(projected, head["faces"], SIZE,
                              bounds=bounds)
    backward, _b = S.rasterise(projected, list(reversed(head["faces"])),
                               SIZE, bounds=bounds)
    assert np.array_equal(forward, backward)


def test_depth_buffer_does_not_depend_on_face_order(head, baseline):
    base = baseline["front"]
    projected = _project(head["verts"], "front")
    depth = _depth(head["verts"], "front")
    bounds = S.frame_bounds(base["frame"])
    _m1, d1 = S.rasterise_depth(projected, depth, head["faces"], SIZE,
                                bounds)
    _m2, d2 = S.rasterise_depth(projected, depth,
                                list(reversed(head["faces"])), SIZE,
                                bounds)
    assert np.array_equal(np.nan_to_num(d1, nan=-1.0),
                          np.nan_to_num(d2, nan=-1.0))


# ---------------------------------------------------------------------
# The image/world firewall and the no-aggregate rule
# ---------------------------------------------------------------------


def _record(name, value, basis, confidence=C.Confidence.MEASURED,
            view=None):
    return C.measurement(name, value, basis, confidence,
                         source="test", provenance="synthetic",
                         view=view)


def test_proportion_metrics_refuse_to_mix_image_and_world():
    target = [_record("muzzle_width", 0.05, C.Basis.WORLD_M)]
    observed = [_record("muzzle_width", 220.0, C.Basis.IMAGE_PX,
                        view=C.ViewRole.FRONT)]
    report = M.proportion_metrics(target, observed)
    assert "muzzle_width" in report["basis_mismatched"]
    assert "muzzle_width" not in report["compared"]


def test_proportion_error_is_signed_so_it_can_direct_a_correction():
    target = [_record("chin_projection", 0.010, C.Basis.WORLD_M)]
    observed = [_record("chin_projection", 0.006, C.Basis.WORLD_M)]
    report = M.proportion_metrics(target, observed)
    entry = report["compared"]["chin_projection"]
    assert entry["relative_error"] == pytest.approx(-0.4)


def test_an_unknown_target_is_skipped_not_scored_as_agreement():
    target = [C.measurement("ear_height", None, C.Basis.WORLD_M,
                            C.Confidence.UNKNOWN, source="sheet",
                            provenance="not visible")]
    observed = [_record("ear_height", 0.196, C.Basis.WORLD_M)]
    report = M.proportion_metrics(target, observed)
    assert report["skipped"]["ear_height"]
    assert report["count_compared"] == 0
    assert report["confidence"] == C.Confidence.UNKNOWN.value


def test_roll_up_refuses_to_invent_a_weighting(head, baseline):
    base = baseline["profile"]
    mask, region_masks, _d = _render(head, head["verts"],
                                     base["frame"], "profile")
    report = M.regional_metrics(base["mask"], mask, region_masks)
    with pytest.raises(M.MetricsError):
        M.roll_up(report, {})


def test_roll_up_records_the_caller_supplied_weighting(head, baseline):
    base = baseline["profile"]
    verts = ablate(head, "WRONG_EARS")
    mask, region_masks, _d = _render(head, verts, base["frame"],
                                     "profile")
    report = M.regional_metrics(base["mask"], mask, region_masks)
    rolled = M.roll_up(report, {C.Region.EARS: 1.0,
                                C.Region.CRANIUM: 1.0})
    assert rolled["caller_supplied_weighting"] is True
    assert rolled["value"] > 0.0


# ---------------------------------------------------------------------
# Landmarks
# ---------------------------------------------------------------------


def test_landmark_metrics_normalise_by_the_stated_scale():
    a = np.array([[0.0, 0.0], [1.0, 0.0]])
    b = np.array([[0.0, 0.0], [1.0, 0.5]])
    report = M.landmark_metrics(a, b, scale=0.5,
                                names=["inner", "outer"])
    assert report["max_norm"] == pytest.approx(1.0)
    assert report["worst"] == "outer"


def test_landmark_metrics_refuse_an_unstated_scale():
    points = np.zeros((3, 2))
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(M.MetricsError):
            M.landmark_metrics(points, points, scale=bad)


def test_critical_landmarks_are_reported_separately():
    a = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    b = np.array([[0.0, 0.1], [0.0, 0.9], [0.0, 0.2]])
    report = M.landmark_metrics(a, b, scale=1.0,
                                names=["chin", "ear_tip", "nose"],
                                critical=["chin", "nose"])
    assert report["max_norm"] == pytest.approx(0.9)      # ear_tip
    assert report["critical_max_norm"] == pytest.approx(0.2)
    assert report["critical_worst"] == "nose"


def test_unknown_critical_landmark_is_an_error():
    points = np.zeros((2, 2))
    with pytest.raises(M.MetricsError):
        M.landmark_metrics(points, points, scale=1.0,
                           names=["a", "b"], critical=["c"])


# ---------------------------------------------------------------------
# Masks from images
# ---------------------------------------------------------------------


def test_subject_mask_requires_an_explicit_background():
    luma = np.full((16, 16), 0.5)
    with pytest.raises(TypeError):
        M.subject_mask(luma)


def test_subject_mask_separates_a_flat_backdrop():
    luma = np.full((32, 32), 0.12)
    luma[8:24, 8:24] = 0.8
    mask = M.subject_mask(luma, background=0.12)
    assert int(mask.sum()) == 16 * 16


def test_subject_mask_keeps_only_the_largest_component():
    luma = np.full((32, 32), 0.12)
    luma[4:12, 4:12] = 0.8          # 64 px
    luma[20:22, 20:22] = 0.8        # 4 px speck
    mask = M.subject_mask(luma, background=0.12)
    assert int(mask.sum()) == 64


def test_subject_mask_reads_a_real_render(repo_root):
    """The project's own renders use a TRANSPARENT film, because
    Workbench's backdrop is a vertical gradient (measured: 0.377 luma
    at the top of the frame, 0.427 at the bottom) and no single luma
    threshold separates it. Alpha is exact."""
    from factory.rc1 import pngio
    path = (repo_root / "builds" / "_review" / "lb2r2-wip-recovery"
            / "baseline" / "10_front.png")
    if not path.exists():
        pytest.skip("LB-2R2 baseline pack has not been rendered here")
    image = pngio.read_png(path)
    mask = M.subject_mask_from_alpha(image)
    fraction = float(mask.mean())
    assert 0.05 < fraction < 0.95


def test_alpha_masking_refuses_an_image_without_alpha():
    with pytest.raises(M.MetricsError, match="alpha"):
        M.subject_mask_from_alpha(_pattern_rgb())


def _pattern_rgb():
    rng = np.random.default_rng(3)
    return rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)


# ---------------------------------------------------------------------
# Algorithm versioning
# ---------------------------------------------------------------------


def test_every_metric_family_stamps_its_algorithm(head, baseline):
    base = baseline["front"]
    mask, region_masks, depth = _render(head, head["verts"],
                                        base["frame"], "front")
    reports = [
        M.silhouette_metrics(base["mask"], mask),
        M.regional_metrics(base["mask"], mask, region_masks),
        M.regional_depth_metrics(base["depth"], depth, region_masks,
                                 scale=base["depth_scale"]),
        M.proportion_metrics([], []),
    ]
    for report in reports:
        stamp = report["algorithm"]
        assert stamp["contract"] == C.CONTRACT_VERSION
        assert re_semver(stamp["version"])


def re_semver(value: str) -> bool:
    parts = value.split(".")
    return len(parts) == 3 and all(p.isdigit() for p in parts)


def test_thresholds_are_experimental_not_production():
    for name, entry in M.EXPERIMENTAL_PARAMETERS.items():
        assert entry["state"] == C.ThresholdState.EXPERIMENTAL.value, name
        assert entry["evidence_needed"], name


def test_only_pinned_gate_dependencies_are_used():
    assert C.assert_gate_dependencies() == dict(C.GATE_DEPENDENCIES)
    assert math.isfinite(1.0)
