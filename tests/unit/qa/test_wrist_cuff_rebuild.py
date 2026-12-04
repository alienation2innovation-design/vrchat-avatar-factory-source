"""Host-side regressions for the ring-topology cuff rebuild's pure layout."""
from __future__ import annotations

import sys
import types

import numpy as np

_STUBBED = [n for n in ("bpy", "bmesh", "mathutils") if n not in sys.modules]
for _name in _STUBBED:
    sys.modules[_name] = types.ModuleType(_name)
try:
    from blender_scripts.authoring.lord_z import wrist_cuff_rebuild as R  # noqa: E402
finally:
    for _name in _STUBBED:
        sys.modules.pop(_name, None)


def _layout():
    return dict(ring_start_s_mm=-142.0, ring_end_s_mm=58.0, cut_mm=46.0,
                forearm_at_cuff_mm=42.0, cuff_mm=37.6, wrap_mm=31.8,
                wrist_min_mm=28.6, hand_root_mm=32.9, cuff_proximal_mm=-89.0,
                cuff_distal_mm=7.8, wrap_distal_mm=38.3, wrist_min_s_mm=52.0)


def test_rims_are_rings_not_aliases():
    """Stations must be dense enough at each rim that its peak is sampled."""
    L = _layout()
    st = np.array(R.ring_stations(L))
    for c in (L["cuff_proximal_mm"], L["cuff_distal_mm"]):
        near = st[np.abs(st - c) <= 3.5]
        assert len(near) >= 8
        assert np.max(np.diff(np.sort(near))) <= 1.0


def test_the_rim_rises_above_the_band_and_the_band_above_the_wrap():
    L = _layout()
    sP, sD = L["cuff_proximal_mm"], L["cuff_distal_mm"]
    band = R.ring_profile_mm(0.5 * (sP + sD), L)
    rim_p = max(R.ring_profile_mm(s, L) for s in np.arange(sP, sP + 3, 0.1))
    rim_d = max(R.ring_profile_mm(s, L) for s in np.arange(sD - 3, sD, 0.1))
    wrap = R.ring_profile_mm(0.5 * (sD + L["wrap_distal_mm"]), L)
    assert rim_p - band > 2.5 and rim_d - band > 2.5
    assert band - wrap > 5.0


def test_the_wrist_is_the_narrowest_skin_before_the_hand():
    L = _layout()
    s = np.arange(L["wrap_distal_mm"] + 2, L["ring_end_s_mm"], 0.25)
    r = [R.ring_profile_mm(x, L) for x in s]
    assert min(r) < L["wrap_mm"] and min(r) < L["hand_root_mm"]


def test_the_profile_ends_meet_their_stitch_loops():
    L = _layout()
    assert abs(R.ring_profile_mm(L["ring_start_s_mm"], L) - L["cut_mm"]) < 0.01
    assert abs(R.ring_profile_mm(L["ring_end_s_mm"], L) - L["hand_root_mm"]) < 0.01


def test_planned_triangles_counts_bands_and_both_stitches():
    # 10 regular stations + an end ring at each side + morph rings;
    # one zipped strip (n + m) per end
    assert R.planned_triangles(10, 32, 50, 70) == 2 * 32 * 11 + (50 + 32) + (70 + 32)
    assert R.planned_triangles(10, 32, 50, 70, 3, 4) == 2 * 32 * 18 + (50 + 32) + (70 + 32)


def test_zip_by_angle_pairs_facing_vertices_and_closes_both_rings():
    a = [0.0, 0.2, 0.3, 1.9, 2.5, 3.9, 5.0]          # uneven, like a conforming ring
    b = [-np.pi + 2 * np.pi * j / 12 for j in range(12)]
    tris, worst = R.zip_by_angle(a, b)
    assert len(tris) == len(a) + len(b)
    used_a = {k for t in tris for w, k in t if w == "a"}
    used_b = {k for t in tris for w, k in t if w == "b"}
    assert used_a == set(range(len(a))) and used_b == set(range(len(b)))
    assert worst <= 360.0 / 12 / 2 + 1e-6       # half the regular spacing
