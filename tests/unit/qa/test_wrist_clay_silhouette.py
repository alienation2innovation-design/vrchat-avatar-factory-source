"""Host-side regressions for the wrist clay writer's own instruments.

Each test pins a defect the writer's first five runs actually hit
(lord-z-wrist-clay-20260925T0104..T0114), so none can come back quietly:
an empty preservation region read as "unchanged"; vertex-mean sections
biased flare by mesh density; a forearm blend straddling the cuff edge
hid the rim; a one-station spike became the cuff maximum; and a world-x
"side" camera looked down the 45-degree arm.
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

# Stub the Blender modules ONLY for this import, then remove them again,
# so no other test in the session sees a fake `bpy` and stops skipping.
_STUBBED = [n for n in ("bpy", "bmesh", "mathutils") if n not in sys.modules]
for _name in _STUBBED:
    sys.modules[_name] = types.ModuleType(_name)
try:
    from blender_scripts.authoring.lord_z import wrist_clay_silhouette as W  # noqa: E402
finally:
    for _name in _STUBBED:
        sys.modules.pop(_name, None)


# -- an empty region proves nothing -----------------------------------

def test_an_empty_preservation_region_fails():
    """Run T010645Z passed medallion AND pendant with 0 vertices each."""
    assert not W.region_unchanged({"vertices": 0, "unchanged": True,
                                   "moved_inside": 0})


def test_a_populated_untouched_region_passes_and_a_touched_one_fails():
    assert W.region_unchanged({"vertices": 343, "unchanged": True,
                               "moved_inside": 0})
    assert not W.region_unchanged({"vertices": 343, "unchanged": True,
                                   "moved_inside": 1})
    assert not W.region_unchanged({"vertices": 343, "unchanged": False,
                                   "moved_inside": 0})


# -- a section radius must not be weighted by vertex density -----------

def _ellipse(n_dense, n_sparse, a=0.045, b=0.030):
    """An ellipse sampled densely on its LONG side, sparsely elsewhere."""
    t = np.concatenate([np.random.default_rng(0).uniform(-0.4, 0.4, n_dense),
                        np.linspace(0.4, 2 * np.pi - 0.4, n_sparse)])
    return np.stack([np.zeros_like(t), a * np.cos(t), b * np.sin(t)], axis=1)


def test_binned_radius_is_not_pulled_by_where_the_vertices_are():
    fr = {"station": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]),
          "u": np.array([0.0, 1.0, 0.0]), "v": np.array([0.0, 0.0, 1.0])}
    dense = _ellipse(400, 60)
    even = _ellipse(0, 460)
    sel_d = np.ones(len(dense), dtype=bool)
    sel_e = np.ones(len(even), dtype=bool)
    rb_dense, sec_dense = W.binned_radius(dense, sel_d, fr, 0.0, 3.0)
    rb_even, _ = W.binned_radius(even, sel_e, fr, 0.0, 3.0)
    vertex_mean_dense = sec_dense["r_mean"]
    # the vertex mean is dragged toward the densely sampled long side...
    assert abs(vertex_mean_dense - rb_even) > 0.002
    # ...the angle-binned radius is not
    assert abs(rb_dense - rb_even) < 0.0015


# -- the rim is a lip, and the design honours the flare ----------------

def _layout():
    L = dict(hand_root_s_mm=68.2, hand_root_mm=32.9, reference_s_mm=-156.2,
             reference_mm=47.8, cuff_distal_mm=-1.6, cuff_proximal_mm=-98.4,
             wrap_distal_mm=33.7, wrist_min_s_mm=56.2, cuff_mm=37.7,
             wrap_mm=31.8, wrist_min_mm=29.6, rim_mm=W.RIM_HEIGHT_MM)
    L["forearm_at_cuff_mm"] = (L["cuff_mm"] + L["rim_mm"]) / W.FLARE_TARGET
    return L


def test_the_skin_tucks_before_the_rim_so_the_rim_reads():
    """Run T011220Z: the forearm blend straddled the edge and the cuff's
    'maximum' was the forearm still descending -- no rim at all."""
    L = _layout()
    sP = L["cuff_proximal_mm"]
    valley = min(W.profile_mm(s, L) for s in np.arange(sP - 2, sP + 0.5, 0.1))
    peak = max(W.profile_mm(s, L) for s in np.arange(sP, sP + 3, 0.1))
    assert peak - valley > 1.0


def test_the_designed_flare_is_within_the_limit_and_near_the_target():
    L = _layout()
    sP, sD = L["cuff_proximal_mm"], L["cuff_distal_mm"]
    cuff = max(W.profile_mm(s, L) for s in np.arange(sP, sD, 0.25))
    fore = np.mean([W.profile_mm(s, L) for s in np.arange(sP - 12, sP - 5, 0.25)])
    assert cuff / fore <= W.FLARE_MAX
    assert abs(cuff / fore - W.FLARE_TARGET) < 0.01


def test_the_profile_is_continuous():
    L = _layout()
    s = np.arange(L["reference_s_mm"], L["hand_root_s_mm"], 0.1)
    r = np.array([W.profile_mm(x, L) for x in s])
    # the v2 steps are DESIGNED (2 mm cuff->wrap, 3 mm crease); nothing
    # may jump -- the steepest designed slope is ~0.64 mm per 0.1 mm
    assert np.max(np.abs(np.diff(r))) < 0.8     # mm per 0.1 mm of arm


def test_the_wrist_narrows_below_both_the_wrap_and_the_hand_root():
    L = _layout()
    wrist = min(W.profile_mm(s, L) for s in
                np.arange(L["wrap_distal_mm"], L["hand_root_s_mm"], 0.25))
    assert wrist < L["wrap_mm"] and wrist < L["hand_root_mm"]


# -- a one-station spike is not the cuff maximum -----------------------

def test_a_single_station_spike_cannot_become_the_maximum():
    """Run T011441Z: Right station s=-30.35 read 43.6 mm among 39-40."""
    raw = [39.3, 40.2, 39.3, 43.6, 39.4, 39.3, 41.6, 39.3, 38.3]
    assert max(W.running_median(raw, 5)) < 41.0
    assert max(raw) == 43.6      # the raw figure is still reported, not hidden


# -- a side view must look ACROSS the arm, not down it -----------------

@pytest.mark.parametrize("side,axis", [
    ("Left", (0.707, 0.0, -0.707)), ("Right", (-0.707, 0.0, -0.707)),
    ("Left", (0.8, 0.1, -0.59))])
def test_wrist_views_are_perpendicular_to_the_arm(side, axis):
    a = np.asarray(axis) / np.linalg.norm(axis)
    dirs = W._arm_view_dirs({"axis": a}, side)
    for tag in ("dorsal", "palm", "side"):
        assert abs(float(np.dot(dirs[tag], a))) < 1e-6, tag
    assert dirs["side"][1] < -0.9       # from the front
    assert dirs["dorsal"][2] > 0 > dirs["palm"][2]


# -- v2: the cuff reads as a garment, not as the forearm narrowing ------

def test_the_cuff_has_piping_proud_of_its_band_at_both_edges():
    """Candidate 5dc62cba (v1) let the cuff dissolve into the forearm."""
    L = _layout()
    sP, sD, Rc = L["cuff_proximal_mm"], L["cuff_distal_mm"], L["cuff_mm"]
    mid = W.profile_mm(0.5 * (sP + sD), L)
    near_p = max(W.profile_mm(s, L) for s in np.arange(sP, sP + 3, 0.1))
    near_d = max(W.profile_mm(s, L) for s in np.arange(sD - 3, sD, 0.1))
    assert abs(mid - Rc) < 0.05
    assert near_p - mid > 2.0 and near_d - mid > 2.0


def test_the_cuff_steps_down_onto_a_narrower_wrap_within_a_few_mm():
    L = _layout()
    sD = L["cuff_distal_mm"]
    assert W.profile_mm(sD - 3.0, L) - W.profile_mm(sD + 1.5, L) > 4.0


def test_the_purple_wrist_starts_clearly_below_the_wrap():
    L = _layout()
    sW = L["wrap_distal_mm"]
    assert W.profile_mm(sW - 3.0, L) - W.profile_mm(sW + 2.0, L) >= 2.0


# -- a feature narrower than a triangle aliases away -------------------

def test_every_designed_feature_is_wider_than_the_mesh_can_miss():
    """v2 (candidate e4f1c239): 1 mm-sigma piping and 2 mm steps on a mesh
    with ~7-10 mm edges -- invisible in its own clay and wireframe."""
    fwhm = 2.3548 * W.RIM_SIGMA_MM
    assert fwhm >= W.MIN_FEATURE_MM
    assert 2 * W.STEP_HALF_MM >= W.MIN_FEATURE_MM
    assert W.CREASE_MM >= W.MIN_FEATURE_MM - 1.0
