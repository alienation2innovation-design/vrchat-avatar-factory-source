"""factory.motion.pinchlocate: the probe's pinch crossings and penetration,
re-derived from its own dumps and placed on the digits.

Synthetic cases prove the geometry against `MotionProbe.cs` (SegmentHitsTriangle,
ChainCheck's shared-index skip, PadGap's behind-the-face rule); the fixture
proves the reader reproduces the probe's reported 4 / 18 crossings and
0.684 mm on candidate b49d6ae0 EXACTLY before it localises them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from factory.motion import pinchlocate as PL

FIX = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "motion" / "b12-reconcile"


def _load(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


def test_fixture_provenance_hashes_match():
    prov = _load("provenance.json")
    for key in ("pinch-poses", "pose-transforms"):
        rel = prov["excerpts"][key]["path"]
        p = FIX.parents[3] / rel
        assert hashlib.sha256(p.read_bytes()).hexdigest() == prov["excerpts"][key]["sha256"], key
    assert prov["sources"]["motion-probe-report-pinch-poses.json"]["sha256"]


# ---------------------------------------------------------------- geometry

def test_segment_hits_triangle_open_segment_and_bounds():
    a, b, c = np.array([[0, 0, 0.0]]), np.array([[1, 0, 0.0]]), np.array([[0, 1, 0.0]])
    inside = PL.segment_triangle_hits([[0.2, 0.2, -1]], [[0.2, 0.2, 1]], a, b, c)[0]
    outside = PL.segment_triangle_hits([[0.8, 0.8, -1]], [[0.8, 0.8, 1]], a, b, c)[0]
    short = PL.segment_triangle_hits([[0.2, 0.2, -2]], [[0.2, 0.2, -1]], a, b, c)[0]
    ends_on = PL.segment_triangle_hits([[0.2, 0.2, 0]], [[0.2, 0.2, 1]], a, b, c)[0]
    parallel = PL.segment_triangle_hits([[0.2, 0.2, 0.5]], [[0.4, 0.4, 0.5]], a, b, c)[0]
    assert inside[0, 0] and not outside[0, 0] and not short[0, 0]
    assert not ends_on[0, 0]          # t > 0 strictly, as the probe tests it
    assert not parallel[0, 0]


def test_closest_on_triangle_regions():
    a, b, c = np.array([0, 0, 0.0]), np.array([1, 0, 0.0]), np.array([0, 1, 0.0])
    assert np.allclose(PL.closest_on_triangle(np.array([-1, -1, 0.0]), a, b, c), a)
    assert np.allclose(PL.closest_on_triangle(np.array([0.5, -1, 0.0]), a, b, c), [0.5, 0, 0])
    assert np.allclose(PL.closest_on_triangle(np.array([0.2, 0.2, 3.0]), a, b, c), [0.2, 0.2, 0])


def _two_chains(cross: bool):
    """A thumb-pad triangle in z=0 and a partner-pad triangle standing
    through it (or entirely above it)."""
    # partner triangle in the plane y = 0.2: vertex 3 below the thumb
    # triangle, 4 above it (edge 3-4 crosses z=0 at (0.2, 0.2), inside the
    # thumb footprint), 5 below and far out; the thumb edge 1-2 in turn
    # passes through the partner triangle at (0.8, 0.2, 0) -- two
    # interpenetrating triangles meet along a segment whose two ends are
    # one crossing from each side, which is why the probe's counts pair up
    pos = [[0, 0, 0], [1, 0, 0], [0, 1, 0],            # thumb pad triangle (region 2)
           [0.2, 0.2, -1 if cross else 0.5], [0.2, 0.2, 1], [3.0, 0.2, -1 if cross else 0.5]]
    return {"side": "Left", "space": "test", "regions": "", "positions": pos,
            "region": [2, 2, 2, 3, 3, 3], "triangles": [[0, 1, 2], [3, 4, 5]]}


def test_crossings_count_both_ends_of_an_interpenetration():
    hit = PL.crossings(PL.SideDump(_two_chains(True)))
    assert len(hit) == 2
    assert {h["direction"] for h in hit} == {"partner_edge_through_thumb_triangle",
                                             "thumb_edge_through_partner_triangle"}
    pts = sorted(tuple(np.round(h["point_m"], 6)) for h in hit)
    assert np.allclose(pts, [(0.2, 0.2, 0.0), (0.8, 0.2, 0.0)])
    assert PL.crossings(PL.SideDump(_two_chains(False))) == []


def test_a_mixed_region_triangle_belongs_to_neither_chain():
    # `trisOf` keeps a triangle only when all three vertices are in the set,
    # so a triangle bridging the two chains is counted for neither
    dump = {"side": "Left", "space": "t", "regions": "",
            "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [9, 9, 9], [0.2, 0.2, 1], [0.2, 0.2, -1]],
            "region": [2, 2, 2, 3, 3, 3], "triangles": [[0, 1, 2], [0, 4, 5], [3, 4, 5]]}
    sd = PL.SideDump(dump)
    assert list(sd.thumb_chain_tris) == [0]
    assert list(sd.partner_chain_tris) == [2]
    assert sd.counts()["partner_pad_triangles"] == 1


def test_penetration_reads_behind_the_partner_face_only():
    # partner pad = unit triangle in z=0 whose outward normal is +z; a thumb
    # pad vertex at z=-0.0005 is 0.5 mm BEHIND it, one at +0.0005 is outside
    dump = {"side": "Right", "space": "t", "regions": "",
            "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.0005], [0.3, 0.3, 0.0005]],
            "region": [3, 3, 3, 2, 2], "triangles": [[0, 1, 2]]}
    pen = PL.penetration(PL.SideDump(dump))
    assert [p["vertex"] for p in pen] == [3]
    assert pen[0]["depth_mm"] == pytest.approx(0.5, abs=1e-6)


def test_penetration_window_excludes_far_vertices():
    dump = {"side": "Right", "space": "t", "regions": "",
            "positions": [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, -0.02]],
            "region": [3, 3, 3, 2], "triangles": [[0, 1, 2]]}
    assert PL.penetration(PL.SideDump(dump)) == []


def test_locate_names_segment_fraction_and_offset():
    poly = [("Proximal", np.array([0, 0, 0.0])), ("Intermediate", np.array([0.02, 0, 0])),
            ("Distal", np.array([0.04, 0, 0])), ("tip", np.array([0.06, 0, 0]))]
    where = PL.locate([0.05, 0.003, 0], poly)
    assert where["segment"] == "Distal"
    assert where["fraction"] == pytest.approx(0.5, abs=1e-3)
    assert where["along_mm"] == pytest.approx(10.0, abs=0.01)
    assert where["offset_mm"] == pytest.approx(3.0, abs=0.01)


def test_side_dump_refuses_label_count_mismatch():
    with pytest.raises(PL.PinchLocateError):
        PL.SideDump({"side": "Left", "positions": [[0, 0, 0]], "region": [2, 2], "triangles": []})


# ---------------------------------------------------------------- fixture

@pytest.fixture(scope="module")
def located():
    poses = _load("pinch-poses.excerpt.json")
    pt = _load("pose-transforms.excerpt.json")
    out = {}
    for dump in poses["sides"]:
        rep = dump["reported"]
        joints = PL.joints_for_start(pt, dump["side"], rep["start"])
        out[dump["side"]] = PL.localize_side(
            dump, joints, reported={"chain_cross_check": {"edge_triangle_crossings": rep["edge_triangle_crossings"]},
                                    "best": {"penetration_mm": rep["penetration_mm"]}})
    return out


def test_fixture_reproduces_the_probe_counts_exactly(located):
    assert located["Left"]["edge_triangle_crossings"] == 4
    assert located["Right"]["edge_triangle_crossings"] == 18
    assert located["Left"]["reproduces"] and located["Right"]["reproduces"]
    assert located["Left"]["penetration_mm"] == 0.0
    assert located["Right"]["penetration_mm"] == pytest.approx(0.684, abs=1e-3)


def test_fixture_crossings_are_pad_on_pad_at_the_distal_ends(located):
    for side, n in (("Left", 4), ("Right", 18)):
        s = located[side]
        assert s["by_region_pair"] == {"partner_pad edge x thumb_pad triangle": n // 2,
                                       "thumb_pad edge x partner_pad triangle": n // 2}
        assert s["by_segment"] == {"thumb Distal / index Distal": n}
        for c in s["crossings"]:
            assert c["on_thumb"]["fraction"] >= 0.9
            assert c["on_partner"]["fraction"] >= 0.8
    assert max(located["Right"]["cluster_extent_mm"]) < 3.0
    assert max(located["Left"]["cluster_extent_mm"]) < 0.5


def test_fixture_penetrating_vertex_is_a_thumb_pad_vertex_near_the_tip(located):
    pen = located["Right"]["penetrating_vertices"]
    assert pen and pen[0]["depth_mm"] == pytest.approx(0.684, abs=1e-3)
    assert pen[0]["on_thumb"]["segment"] == "Distal" and pen[0]["on_thumb"]["fraction"] > 0.9
    assert pen[0]["on_partner"]["segment"] == "Distal"


def test_joints_for_start_refuses_an_absent_row():
    pt = _load("pose-transforms.excerpt.json")
    with pytest.raises(PL.PinchLocateError):
        PL.joints_for_start(pt, "Left", 5)
