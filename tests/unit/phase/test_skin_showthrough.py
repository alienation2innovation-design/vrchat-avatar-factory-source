"""tools/phase/skin_showthrough.py on synthetic dumps: a limb (cylinder) inside a sleeve (wider, shorter cylinder).

Known-bad and controls through the SAME measure() / verdict() the ship chain calls.  What each case shows the check detects:
  * the limb bulging through the sleeve wall is FAIL, and the report says where and how far outside;
  * the sleeve following the limb (both moved together) is clean;
  * the sleeve riding up so covered skin is seen past the hem is reported as an opening and NOT judged a failure;
  * a dump with no rest pose raises, and a dump whose skin is never covered is NOT_MEASURED: neither is ever a pass.
Synthetic geometry only: it proves the measurement, not any avatar."""
import json

import numpy as np
import pytest

from tools.phase import skin_showthrough as SS


def _tube(radius, y0, y1, seg=48, rings=40):
    ang = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    ys = np.linspace(y0, y1, rings)
    V = np.array([[radius * np.sin(a), y, radius * np.cos(a)] for y in ys for a in ang])
    T = []
    for r in range(rings - 1):
        for s in range(seg):
            a, b = r * seg + s, r * seg + (s + 1) % seg
            c, d = a + seg, b + seg
            T += [[a, b, c], [b, d, c]]                       # outward-facing
    return V, np.array(T)


def _dump(tmp, poses):
    """poses: {name: (cloth vertices, body vertices)}; 'rest' is required by the tool."""
    gv, gt = _tube(0.060, 0.20, 0.80)
    bv, bt = _tube(0.050, 0.00, 1.00)
    d = tmp / "dump"; d.mkdir()
    (d / "geometry.json").write_text(json.dumps({"vertices": len(gv), "triangles": gt.ravel().tolist(), "body_triangles": bt.ravel().tolist()}))
    for name, (g, b) in poses(gv, bv).items():
        g.astype("<f4").tofile(d / (name + "_driven_V.f32")); b.astype("<f4").tofile(d / (name + "_driven_body.f32"))
    return d


def _bulge(bv, out_to=0.075):
    b = bv.copy()
    m = (b[:, 0] > 0.03) & (b[:, 1] > 0.44) & (b[:, 1] < 0.56)
    b[m, 0] *= out_to / 0.05; b[m, 2] *= out_to / 0.05
    return b


def test_a_limb_through_the_sleeve_wall_fails_and_names_the_place(tmp_path):
    d = _dump(tmp_path, lambda g, b: {"rest": (g, b), "bent": (g, _bulge(b))})
    res = SS.measure(d)
    status, bad = SS.verdict(res)
    r = res["poses"]["bent"]["through_cloth"]
    assert status == "FAIL" and len(bad) == 1 and bad[0].startswith("bent:")
    assert r["worst_view_projected_cm2"] > 20 and 10 < r["max_outside_mm"] < 20          # 75 mm limb against a 60 mm sleeve
    assert all(k.startswith("right") for k in r["where"]) and r["worst_view"].startswith("az090")
    assert res["covered_at_rest"]["triangles"] > 0


def test_cloth_that_follows_the_limb_is_clean_and_a_small_graze_under_the_limit_is_not_a_failure(tmp_path):
    shift = np.array([0.3, -0.1, 0.2])
    d = _dump(tmp_path, lambda g, b: {"rest": (g, b), "moved": (g + shift, b + shift), "same": (g, b)})
    res = SS.measure(d)
    assert SS.verdict(res) == ("NO_SHOWTHROUGH_IN_MEASURED_POSES", [])
    assert res["poses"]["moved"]["through_cloth"]["triangles"] == 0 and res["poses"]["same"]["through_cloth"]["triangles"] == 0
    assert "a zero is not a runtime PASS" in res["limits"]


def test_skin_seen_past_a_hem_that_rode_up_is_reported_as_an_opening_and_not_judged(tmp_path):
    d = _dump(tmp_path, lambda g, b: {"rest": (g, b), "rode_up": (g + np.array([0, 0.25, 0]), b)})
    res = SS.measure(d)
    r = res["poses"]["rode_up"]
    assert r["through_an_opening_not_judged"]["triangles"] > 100 and r["through_cloth"]["worst_view_projected_cm2"] < 1.0
    assert SS.verdict(res)[0] == "NO_SHOWTHROUGH_IN_MEASURED_POSES"


def test_no_rest_pose_raises_and_uncovered_skin_is_not_measured_never_a_pass(tmp_path):
    d = _dump(tmp_path, lambda g, b: {"bent": (g, _bulge(b))})
    with pytest.raises(FileNotFoundError, match="no rest pose"):
        SS.measure(d)
    (tmp_path / "b").mkdir()
    far = np.array([5.0, 0, 0])
    d2 = _dump(tmp_path / "b", lambda g, b: {"rest": (g + far, b), "bent": (g + far, _bulge(b))})       # the sleeve is nowhere near the limb: nothing is covered
    res = SS.measure(d2)
    assert res["status"] == "NOT_MEASURED" and SS.verdict(res)[0] == "NOT_MEASURED"


def test_a_requested_pose_the_dump_lacks_is_listed_as_missing(tmp_path):
    d = _dump(tmp_path, lambda g, b: {"rest": (g, b), "bent": (g, b)})
    res = SS.measure(d, poses=["bent", "crouch_out"])
    assert res["poses_not_in_dump"] == ["crouch_out"] and list(res["poses"]) == ["bent"]


def test_the_worst_view_figure_is_itemised_by_triangle_with_rest_and_posed_positions(tmp_path):
    """2026-11-22: the height bands (fifths of ALL covered skin, summed over every view) were read as leg anatomy and z4x was aimed at the wrong place."""
    d = _dump(tmp_path, lambda g, b: {"rest": (g, b), "bent": (g, _bulge(b))})
    r = SS.measure(d)["poses"]["bent"]["through_cloth"]
    c = r["worst_view_contributors"]
    assert c and "NOT anatomical" in r["where_is"] and "UNION" in r["where_is"]
    cov = r["worst_view_contributors_coverage"]
    assert cov["listed_pixels"] == sum(x["pixels"] for x in c) and cov["omitted_triangles"] == cov["contributing_triangles"] - len(c)
    assert cov["truncated_by_cap"] is (len(c) >= SS.CONTRIBUTORS_MAX and cov["omitted_triangles"] > 0) and (cov["truncated_by_cap"] or cov["listed_fraction"] >= 0.95)
    assert [x["pixels"] for x in c] == sorted((x["pixels"] for x in c), reverse=True)
    assert cov["truncated_by_cap"] or abs(sum(x["cm2"] for x in c) - r["worst_view_projected_cm2"]) <= 0.06 * r["worst_view_projected_cm2"] + 0.06      # the list accounts for the judged figure
    one = c[0]
    assert len(one["body_vertices"]) == 3 and len(one["rest_centroid_m"]) == 3 and len(one["posed_centroid_m"]) == 3 and one["outside_cloth_mm"] > 0
    assert one["rest_centroid_m"] != one["posed_centroid_m"]                    # the bulge moved it: both positions are kept
    (tmp_path / "c").mkdir()
    clean = SS.measure(_dump(tmp_path / "c", lambda g, b: {"rest": (g, b), "same": (g, b)}))["poses"]["same"]["through_cloth"]
    assert clean["worst_view_contributors"] == []                               # control: nothing through the cloth, nothing listed
