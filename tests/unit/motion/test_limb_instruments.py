"""The limb instruments, tested where they can actually be tested.

Blender is not available to this lane -- the capacity-1 lease is
reserved for Z2 -- and `blender`-marked tests skip while the pinned exe
is absent. So none of this fakes, forces or mocks its way to a green
Blender test. It tests the PURE-MATH LAYER of the three probes, against
fixtures built from the committed evidence at
`docs/r14/evidence/z-blender-1/` and against synthetic meshes small
enough to reason about by hand.

EVERY GATE-SHAPED TEST CARRIES A KNOWN-BAD. A suite that cannot fail
proves nothing: the previous lane's flat-dict false green printed PASS
for every build until the known-bad also read PASS and exposed it. So
each test that asserts "the instrument says yes" also asserts "and it
says no to this", on the same code path.

THE ONE THING THAT IS NOT PROVED HERE. The palm fix is proved as a
REGRESSION -- the old selector returns nothing where the new one
returns a population -- not as a measurement on the current master.
Reporting a non-null palm width on the real blend needs Blender, which
this lane does not hold. `docs/r14/ZYVRAX-LIMB-INSTRUMENTS.md` says so
plainly and marks that number UNMEASURED.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from blender_scripts.authoring.motion import limb_identity_probe as ident
from blender_scripts.authoring.motion import limb_material_probe as mat
from blender_scripts.authoring.motion import limb_shell_probe as shell

REPO_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = REPO_ROOT / "docs" / "r14" / "evidence" / "z-blender-1"

#: The two station tables whose own `ratios` block this lane must
#: reproduce, and which are the only measured limb shells that exist.
SHELL_EVIDENCE = ("p1_shell_current.json", "p1_shell_candidate.json")


def _evidence(name):
    return json.loads((EVIDENCE / name).read_text(encoding="utf-8"))


# =====================================================================
# The palm defect: the regression that proves the fix
# =====================================================================

#: A synthetic left hand, in metres, with the skinning that broke the
#: rescued probe: at the knuckle line the digit Proximal bones DOMINATE
#: and `LeftHand` is the minority weight. Everything is placed by hand
#: so the expected width and depth are arithmetic, not a fit.
#:
#:   finger direction F = +X, knuckle plane at x = 0.05
#:   spread direction S = +Y (index at -0.03, little at +0.03)
#:   normal      N = F x S = +Z
_KNUCKLE_X = 0.05
_PALM_ROWS = [
    # (position, weights)
    ((_KNUCKLE_X, -0.035, 0.012), {"LeftHand": 0.45,
                                   "LeftIndexProximal": 0.55}),
    ((_KNUCKLE_X, -0.035, -0.012), {"LeftHand": 0.45,
                                    "LeftIndexProximal": 0.55}),
    ((_KNUCKLE_X + 0.004, 0.0, 0.012), {"LeftHand": 0.40,
                                        "LeftMiddleProximal": 0.60}),
    ((_KNUCKLE_X - 0.004, 0.0, -0.012), {"LeftHand": 0.40,
                                         "LeftMiddleProximal": 0.60}),
    ((_KNUCKLE_X, 0.035, 0.012), {"LeftHand": 0.48,
                                  "LeftLittleProximal": 0.52}),
    ((_KNUCKLE_X, 0.035, -0.012), {"LeftHand": 0.48,
                                   "LeftLittleProximal": 0.52}),
    # FEATHERING. Inside the knuckle slab, far outside the palm, and
    # carrying a 2% LeftHand weight from smoothing. A floor of 0.0
    # admits it and inflates the width by 40 mm; the chosen floor of
    # 0.10 does not. This vertex is why the floor is not zero.
    ((_KNUCKLE_X, 0.075, 0.0), {"LeftHand": 0.02,
                                "LeftLittleIntermediate": 0.98}),
]


def _palm_fixture():
    points = [row[0] for row in _PALM_ROWS]
    weights = [row[1] for row in _PALM_ROWS]
    prox_heads = [(_KNUCKLE_X, -0.03, 0.0),
                  (_KNUCKLE_X, 0.0, 0.0),
                  (_KNUCKLE_X, 0.03, 0.0)]
    prox_tails = [(h[0] + 0.04, h[1], h[2]) for h in prox_heads]
    wrist = (0.0, 0.0, 0.0)
    frame = shell.palm_frame(prox_heads, prox_tails, wrist,
                             prox_heads[0], prox_heads[2])
    return points, weights, frame


def test_palm_frame_is_the_frame_the_fixture_was_built_in():
    """Guards the fixture itself: if F/S/N drift, every number below
    moves and the regression stops meaning what it says."""
    _, _, (f, s, n, centroid) = _palm_fixture()
    assert f == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
    assert s == pytest.approx((0.0, 1.0, 0.0), abs=1e-12)
    assert n == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
    assert centroid == pytest.approx((_KNUCKLE_X, 0.0, 0.0), abs=1e-12)


def test_the_rescued_dominance_selector_returns_nothing():
    """KNOWN-BAD CONTROL, and the defect itself.

    `rescued/p1_shell.py:157` selects `LeftHand`-dominant vertices. On
    this hand -- and on the real one -- no knuckle vertex is
    Hand-dominant, so the selection is empty and the palm measurement
    is `None` by construction, not by measurement.
    """
    points, weights, (f, s, n, centroid) = _palm_fixture()
    picked = shell.dominance_palm_indices(weights, "LeftHand")
    assert picked == []
    extent = shell.palm_extent(points, picked, centroid, f, s, n)
    assert extent["width_mm"] is None
    assert extent["depth_mm"] is None


def test_the_weight_floor_selector_measures_the_palm():
    """THE FIX. The same hand, selected by weight floor, measures.

    Width is the -0.035 .. +0.035 spread = 70 mm; depth is the
    -0.012 .. +0.012 spread = 24 mm. Both are arithmetic from the
    fixture, so a wrong answer here is a wrong instrument.
    """
    points, weights, (f, s, n, centroid) = _palm_fixture()
    picked = shell.palm_indices(weights, "LeftHand")
    assert len(picked) == 6                      # the feathered vertex is out
    extent = shell.palm_extent(points, picked, centroid, f, s, n)
    assert extent["width_mm"] == pytest.approx(70.0, abs=1e-6)
    assert extent["depth_mm"] == pytest.approx(24.0, abs=1e-6)
    assert extent["depth_over_width"] == pytest.approx(24.0 / 70.0, abs=1e-4)


def test_a_zero_floor_admits_feathering_and_inflates_the_palm():
    """KNOWN-BAD CONTROL for the floor constant.

    "Any nonzero weight" is not the fix either. At floor 0.0 the 2%
    feathered vertex at y = +0.075 is admitted and the width reads
    110 mm instead of 70 mm. The floor has to be explicit and it has to
    be above the feathering, which is what `PALM_WEIGHT_FLOOR` is.
    """
    points, weights, (f, s, n, centroid) = _palm_fixture()
    loose = shell.palm_extent(points,
                              shell.palm_indices(weights, "LeftHand", 0.0),
                              centroid, f, s, n)
    assert loose["width_mm"] == pytest.approx(110.0, abs=1e-6)
    assert loose["width_mm"] != pytest.approx(70.0, abs=1e-6)


def test_a_dominance_height_floor_loses_the_palm_again():
    """KNOWN-BAD CONTROL from the other side.

    A floor of 0.5 is dominance wearing a different hat: it drops every
    knuckle vertex skinned 0.45/0.55 and the measurement disappears
    again. That is the whole reason 0.10 sits where it does.
    """
    points, weights, (f, s, n, centroid) = _palm_fixture()
    strict = shell.palm_extent(points,
                               shell.palm_indices(weights, "LeftHand", 0.5),
                               centroid, f, s, n)
    assert strict["n"] == 0
    assert strict["width_mm"] is None


def test_the_floor_sweep_reports_the_sensitivity_it_claims_to():
    """The sweep must actually move, or it is decoration."""
    points, weights, (f, s, n, centroid) = _palm_fixture()
    sweep = shell.palm_extent_sweep(points, weights, "LeftHand",
                                    centroid, f, s, n)
    assert set(sweep) == {"0.00", "0.05", "0.10", "0.20", "0.50"}
    assert sweep["0.00"]["width_mm"] == pytest.approx(110.0, abs=1e-6)
    assert sweep["0.10"]["width_mm"] == pytest.approx(70.0, abs=1e-6)
    assert sweep["0.50"]["width_mm"] is None
    # Selection is monotone non-increasing in the floor, by definition.
    counts = [sweep[k]["selected"] for k in
              ("0.00", "0.05", "0.10", "0.20", "0.50")]
    assert counts == sorted(counts, reverse=True)


def test_the_knuckle_band_still_excludes_what_it_should():
    """The +/-8 mm slab is retained; only the SELECTOR was wrong.

    A vertex 30 mm past the knuckle plane is a finger, not a palm, and
    it must not enter the measurement however it is weighted.
    """
    points, weights, (f, s, n, centroid) = _palm_fixture()
    points = points + [(_KNUCKLE_X + 0.030, 0.20, 0.0)]
    weights = weights + [{"LeftHand": 0.9}]
    extent = shell.palm_extent(points,
                               shell.palm_indices(weights, "LeftHand"),
                               centroid, f, s, n)
    assert extent["width_mm"] == pytest.approx(70.0, abs=1e-6)


# =====================================================================
# Station sampling: monotone, and order-independent
# =====================================================================

def _arm_fixture():
    """A crude arm: a 0.5 m axis along +X with a bulge at s = 0.2."""
    root, tip = (0.0, 0.0, 0.0), (0.5, 0.0, 0.0)
    points = []
    for i in range(21):
        x = i * 0.025
        r = 0.05 if abs(x - 0.10) > 0.02 else 0.09
        points += [(x, r, 0.0), (x, -r, 0.0), (x, 0.0, r), (x, 0.0, -r)]
    return points, root, tip


def test_default_stations_are_monotone():
    assert shell.is_monotone_stations(shell.STATIONS)
    assert len(shell.STATIONS) == 21
    assert shell.STATIONS[0] == 0.0 and shell.STATIONS[-1] == 1.0


def test_a_shuffled_station_list_is_caught():
    """KNOWN-BAD CONTROL: the monotonicity check must be able to fail."""
    assert not shell.is_monotone_stations((0.0, 0.5, 0.4, 1.0))
    assert not shell.is_monotone_stations((0.0, 0.0, 1.0))   # ties too


def test_station_positions_advance_along_the_axis():
    _, root, tip = _arm_fixture()
    u = shell.normalized(shell.sub(tip, root))
    ts = [shell.dot(shell.sub(p, root), u)
          for p in shell.station_positions(root, tip)]
    assert all(b > a for a, b in zip(ts, ts[1:]))
    assert ts[-1] == pytest.approx(0.5, abs=1e-9)


def test_station_profile_is_stable_under_vertex_reordering():
    points, root, tip = _arm_fixture()
    a = shell.station_profile(points, root, tip)
    b = shell.station_profile(list(reversed(points)), root, tip)
    c = shell.station_profile(points[7:] + points[:7], root, tip)
    assert a == b == c


def test_reordering_stability_is_not_a_vacuous_comparison():
    """KNOWN-BAD CONTROL: moving a vertex MUST change the profile.

    Without this, `a == b` above would also pass for an instrument that
    returned a constant.
    """
    points, root, tip = _arm_fixture()
    a = shell.station_profile(points, root, tip)
    moved = list(points)
    moved[1] = (moved[1][0], moved[1][1] * 3.0, moved[1][2])
    assert shell.station_profile(moved, root, tip) != a


def test_station_profile_records_the_absolute_position():
    """`s` alone cannot be compared between builds of different chain
    length; `station_mm` is what makes that checkable."""
    points, root, tip = _arm_fixture()
    rows = shell.station_profile(points, root, tip)
    assert rows[0]["station_mm"] == 0.0
    assert rows[-1]["station_mm"] == pytest.approx(500.0, abs=1e-4)
    assert rows[8]["station_mm"] == pytest.approx(200.0, abs=1e-4)


def test_an_empty_slab_reports_none_not_zero():
    """A station with no vertices is UNMEASURED, and must not read 0."""
    rows = shell.station_profile([(0.0, 0.05, 0.0)], (0.0, 0.0, 0.0),
                                 (0.5, 0.0, 0.0))
    assert rows[0]["n"] == 1 and rows[0]["max_mm"] == pytest.approx(50.0)
    assert rows[5]["n"] == 0
    assert rows[5]["max_mm"] is None and rows[5]["mean_mm"] is None


# =====================================================================
# The three ratios, against the committed evidence
# =====================================================================

@pytest.mark.parametrize("name", SHELL_EVIDENCE)
def test_ratio_table_reproduces_the_committed_ratios(name):
    """Fed each file's OWN station table, `ratio_table` must reproduce
    that file's own `ratios` block exactly -- all five measures, both
    sides, all three ratios. 30 numbers per file."""
    doc = _evidence(name)
    checked = 0
    for side, block in doc["sides"].items():
        got = shell.ratio_table(block["stations"])
        assert got == block["ratios"], f"{name} {side}"
        checked += sum(len(v) for v in got.values())
    assert checked == 30


@pytest.mark.parametrize("name", SHELL_EVIDENCE)
def test_a_perturbed_station_breaks_the_reproduction(name):
    """KNOWN-BAD CONTROL for the reproduction above.

    Bend one station by 1% and the ratios must stop matching. If they
    still matched, the test above would be comparing something to
    itself.
    """
    doc = _evidence(name)
    block = next(iter(doc["sides"].values()))
    stations = [dict(row) for row in block["stations"]]
    for row in stations:
        if abs(row["s"] - 0.40) < 1e-9:
            for key in shell.RATIO_MEASURES:
                if row[key] is not None:
                    row[key] = round(row[key] * 1.01, 4)
    assert shell.ratio_table(stations) != block["ratios"]


def test_the_landmark_stations_are_the_ones_the_spec_names():
    """The ratios are DEFINED by these station numbers. If one moves,
    every published ratio silently means something else."""
    assert shell.RATIO_LANDMARKS == {
        "deltoid_crest_over_supracondylar": (0.00, 0.40),
        "biceps_belly_over_supracondylar": (0.20, 0.40),
        "forearm_belly_over_wrist": (0.55, 1.00),
    }


def test_ratios_are_none_when_a_station_is_unmeasured():
    stations = [{"s": 0.0, "p90_mm": 100.0}, {"s": 0.4, "p90_mm": None},
                {"s": 0.2, "p90_mm": 50.0}, {"s": 0.55, "p90_mm": 30.0},
                {"s": 1.0, "p90_mm": 0.0}]
    got = shell.ratio_table(stations, measures=("p90_mm",))["p90_mm"]
    assert got["deltoid_crest_over_supracondylar"] is None
    assert got["forearm_belly_over_wrist"] is None       # zero denominator


def test_a_measured_zero_numerator_is_reported_not_swallowed():
    """The rescued arithmetic guarded with `if crest and supra`, so a
    genuine 0.0 became `None` -- indistinguishable from an empty slab.
    Here it reports 0.0."""
    stations = [{"s": 0.0, "p90_mm": 0.0}, {"s": 0.4, "p90_mm": 50.0},
                {"s": 0.2, "p90_mm": 50.0}, {"s": 0.55, "p90_mm": 30.0},
                {"s": 1.0, "p90_mm": 30.0}]
    got = shell.ratio_table(stations, measures=("p90_mm",))["p90_mm"]
    assert got["deltoid_crest_over_supracondylar"] == 0.0


def test_the_two_builds_measure_s_at_different_absolute_positions():
    """The caveat the report is built on, asserted rather than asserted
    in prose: the same `s` is a different landmark in the two files."""
    cur = _evidence("p1_shell_current.json")["sides"]["Left"]["chain_mm"]
    cand = _evidence("p1_shell_candidate.json")["sides"]["Left"]["chain_mm"]
    assert cur == pytest.approx(572.1146)
    assert cand == pytest.approx(494.9996)
    assert abs(cur * 0.40 - cand * 0.40) > 30.0     # 30.8 mm apart


@pytest.mark.parametrize("name", SHELL_EVIDENCE)
def test_the_palm_is_null_in_every_committed_measurement(name):
    """The defect, in the record. Every side of every measured build
    reports `None`. This is the state the fix has to change, and it
    pins the claim the report makes."""
    doc = _evidence(name)
    for block in doc["sides"].values():
        assert block["hand"]["mcp_outer_width_mm"] is None
        assert block["hand"]["mcp_outer_depth_mm"] is None


# =====================================================================
# Digits
# =====================================================================

def test_digit_profile_tapers_and_reports_its_axis():
    points = []
    for i in range(11):
        x = i * 0.005
        r = 0.008 - 0.0005 * i
        points += [(x, r, 0.0), (x, -r, 0.0)]
    prof = shell.digit_profile(points, (0.0, 0.0, 0.0), (0.05, 0.0, 0.0))
    assert prof["axis_len_mm"] == pytest.approx(50.0)
    assert prof["proximal_over_tip"] > 1.0        # thick base, thin tip
    assert [row["s"] for row in prof["stations"]] == list(
        shell.DIGIT_STATIONS)


def test_a_cylinder_does_not_taper():
    """KNOWN-BAD CONTROL: taper must read ~1.0 on a tube, or the
    instrument is reporting a taper that is not there."""
    points = [(i * 0.005, r, 0.0) for i in range(11) for r in (0.008, -0.008)]
    prof = shell.digit_profile(points, (0.0, 0.0, 0.0), (0.05, 0.0, 0.0))
    assert prof["proximal_over_tip"] == pytest.approx(1.0, abs=1e-6)


# =====================================================================
# UV islands, connected components, materials
# =====================================================================

#: Two quads that SHARE THE EDGE (1, 2) in 3D. Whether they are one UV
#: island or two depends entirely on the UVs, which is the point.
_TWO_QUAD_FACES = [(0, 1, 2, 3), (1, 4, 5, 2)]
_SEAMED_UVS = [((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
               ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
_WELDED_UVS = [((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
               ((1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0))]


def test_a_uv_seam_splits_two_faces_that_touch_in_3d():
    islands = mat.uv_islands(_TWO_QUAD_FACES, _SEAMED_UVS)
    assert len(islands) == 2
    assert sorted(len(i["faces"]) for i in islands) == [1, 1]
    assert sorted(len(i["vertices"]) for i in islands) == [4, 4]


def test_matching_uvs_across_the_shared_edge_are_one_island():
    islands = mat.uv_islands(_TWO_QUAD_FACES, _WELDED_UVS)
    assert len(islands) == 1
    assert islands[0]["vertices"] == [0, 1, 2, 3, 4, 5]


def test_uv_islands_sees_what_connected_components_cannot():
    """KNOWN-BAD CONTROL, and the reason this function exists.

    Both meshes are ONE connected component. If UV islands returned
    components -- the easy wrong implementation -- both would read 1
    and the separator would be dead without anyone noticing.
    """
    assert len(mat.mesh_components(_TWO_QUAD_FACES)) == 1
    assert len(mat.uv_islands(_TWO_QUAD_FACES, _WELDED_UVS)) == 1
    assert len(mat.uv_islands(_TWO_QUAD_FACES, _SEAMED_UVS)) == 2


def test_a_single_island_mesh_reports_one_without_erroring():
    """The verdict the brief asks for by name: if the arm is one
    island, say 1. Not raise, not 0, not None."""
    faces = [(0, 1, 2, 3)]
    uvs = [((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))]
    islands = mat.uv_islands(faces, uvs)
    assert len(islands) == 1
    assert islands[0]["vertices"] == [0, 1, 2, 3]


def test_uv_islands_refuses_mismatched_input():
    with pytest.raises(ValueError):
        mat.uv_islands(_TWO_QUAD_FACES, _SEAMED_UVS[:1])


def test_uv_islands_on_an_empty_mesh():
    assert mat.uv_islands([], []) == []


def test_mesh_components_separates_two_shells_and_keeps_loose_vertices():
    faces = [(0, 1, 2), (3, 4, 5)]
    comps = mat.mesh_components(faces, vertex_count=7)
    assert [len(c) for c in comps] == [3, 3, 1]      # + the loose vertex 6
    assert comps[-1] == [6]


def test_mesh_components_known_bad_two_shells_are_not_one():
    """KNOWN-BAD CONTROL: welding the shells must change the answer."""
    assert len(mat.mesh_components([(0, 1, 2), (2, 3, 4)])) == 1
    assert len(mat.mesh_components([(0, 1, 2), (3, 4, 5)])) == 2


def test_separator_verdict_calls_one_bucket_dead():
    verdict = mat.separator_verdict(1, 1, 3)
    assert verdict["material"]["status"] == "dead"
    assert verdict["connected_component"]["status"] == "dead"
    assert verdict["uv_island"]["status"] == "candidate"


def test_separator_verdict_known_bad_never_calls_a_split_dead():
    """KNOWN-BAD CONTROL: a real split must not be reported as dead."""
    assert mat.separator_verdict(2, 4, 9)["material"]["status"] == "candidate"
    assert mat.separator_verdict(0, 0, 0)["uv_island"]["status"] == "dead"


def test_point_segment_distance_stops_at_the_tail():
    """A hand vertex measured against an infinite upper-arm line reports
    a radius no part of the arm has. Segment, not line."""
    a, b = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)
    assert mat.point_segment_distance((0.5, 0.1, 0.0), a, b) == \
        pytest.approx(0.1)
    assert mat.point_segment_distance((2.0, 0.0, 0.0), a, b) == \
        pytest.approx(1.0)
    assert mat.point_segment_distance((-1.0, 0.0, 0.0), a, b) == \
        pytest.approx(1.0)


def test_island_radius_stats_finds_the_nearer_bone():
    axes = [("LeftUpperArm", (0.0, 0.0, 0.0), (0.2, 0.0, 0.0)),
            ("LeftLowerArm", (0.2, 0.0, 0.0), (0.4, 0.0, 0.0))]
    points = [(0.1, 0.05, 0.0), (0.3, 0.02, 0.0)]
    stats = mat.island_radius_stats(points, [0, 1], axes)
    assert stats["nearest_axis_counts"] == {"LeftLowerArm": 1,
                                            "LeftUpperArm": 1}
    assert stats["r_max_mm"] == pytest.approx(50.0)
    assert stats["r_min_mm"] == pytest.approx(20.0)


def test_material_buckets_expose_a_standoff_as_a_radius_outlier():
    """The armband signature: one bucket whose `r_max` is far above its
    `r_mean`. This is the shape of the recorded 134.243 / 56.744."""
    root, tip = (0.0, 0.0, 0.0), (0.5, 0.0, 0.0)
    points = [(0.1, 0.05, 0.0)] * 0 + [(i * 0.05, 0.05, 0.0)
                                       for i in range(10)]
    points.append((0.1, 0.13, 0.0))               # the band, standing proud
    vmats = {i: {0} for i in range(len(points))}
    buckets = mat.material_buckets(points, list(range(len(points))), vmats,
                                   ["LB_Body"], root, tip)
    band = buckets["LB_Body"]
    assert band["n"] == 11
    assert band["r_max"] == pytest.approx(130.0, abs=1e-3)
    assert band["r_max"] > band["r_mean"] * 2


def test_material_buckets_known_bad_a_smooth_arm_has_no_outlier():
    """KNOWN-BAD CONTROL: without a standoff, `r_max` sits next to
    `r_mean`. An instrument that always reports an outlier is not an
    instrument."""
    root, tip = (0.0, 0.0, 0.0), (0.5, 0.0, 0.0)
    points = [(i * 0.05, 0.05, 0.0) for i in range(10)]
    vmats = {i: {0} for i in range(len(points))}
    band = mat.material_buckets(points, list(range(len(points))), vmats,
                                ["LB_Body"], root, tip)["LB_Body"]
    assert band["r_max"] == pytest.approx(band["r_mean"], abs=1e-3)


def test_material_buckets_split_by_material():
    root, tip = (0.0, 0.0, 0.0), (0.5, 0.0, 0.0)
    points = [(0.1, 0.05, 0.0), (0.2, 0.12, 0.0)]
    vmats = {0: {0}, 1: {1}}
    buckets = mat.material_buckets(points, [0, 1], vmats,
                                   ["Skin", "Band"], root, tip)
    assert set(buckets) == {"Skin", "Band"}
    assert buckets["Band"]["r_max"] == pytest.approx(120.0, abs=1e-3)


# =====================================================================
# The committed material evidence, and cross-instrument agreement
# =====================================================================

def test_the_recorded_armband_constants_match_the_evidence():
    """The module carries 134.243 / 56.744 as a reference. If either
    was mistyped, every quotation of it downstream is wrong."""
    doc = _evidence("p2_materials.json")
    bucket = doc["left_arm_by_material"]["LB_Beeruz_Body"]
    assert bucket["r_max"] == mat.RECORDED_ARMBAND_R_MAX_MM
    assert bucket["r_mean"] == mat.RECORDED_ARMBAND_R_MEAN_MM


def test_the_material_separator_is_dead_on_the_recorded_evidence():
    """One material, one bucket. The finding that sent this lane
    looking for UV islands in the first place."""
    doc = _evidence("p2_materials.json")
    assert doc["materials"] == ["LB_Beeruz_Body"]
    assert len(doc["left_arm_by_material"]) == 1
    verdict = mat.separator_verdict(len(doc["materials"]), 1, 1)
    assert verdict["material"]["status"] == "dead"


def test_the_two_instruments_agree_on_the_arm_population():
    """CROSS-INSTRUMENT CHECK. `p1_shell` and `p2_materials` select the
    left arm independently. They must land on the same vertices, or one
    of them is measuring a different arm than the other -- and every
    ratio built on top would be comparing two populations."""
    p1 = _evidence("p1_shell_current.json")["sides"]["Left"]
    p2 = _evidence("p2_materials.json")["left_arm_by_material"]
    assert p1["arm_shell_verts"] == p2["LB_Beeruz_Body"]["n"] == 1553


def test_the_station_maximum_cannot_exceed_the_whole_arm_maximum():
    """KNOWN-BAD-SHAPED CHECK: stations sample 6 mm slabs, so their
    maximum radius must sit at or below the unsliced maximum. Above it
    would mean the two instruments disagree about the axis."""
    p1 = _evidence("p1_shell_current.json")["sides"]["Left"]
    p2 = _evidence("p2_materials.json")["left_arm_by_material"]
    station_max = max(r["max_mm"] for r in p1["stations"]
                      if r["max_mm"] is not None)
    assert station_max == pytest.approx(133.3895)
    assert station_max <= p2["LB_Beeruz_Body"]["r_max"]


# =====================================================================
# Identity: facts, not verdicts
# =====================================================================

def _bones_for(digits, sides=("Left", "Right")):
    out = ["Hips", "Spine", "Chest"]
    for side in sides:
        out += [f"{side}{n}" for n in ("Shoulder", "UpperArm", "LowerArm",
                                       "Hand")]
        for digit in digits:
            out += [f"{side}{digit}{j}" for j in ident.DEFAULT_JOINTS]
    return out


def test_a_four_digit_rig_reports_four_and_nothing_unexpected():
    census = ident.digit_census(_bones_for(ident.DEFAULT_DIGITS))
    assert census["present"] == ["Index", "Little", "Middle", "Thumb"]
    assert census["missing"] == []
    assert census["unexpected"] == []
    assert census["digit_count_per_side"] == {"Left": 4, "Right": 4}


def test_a_fifth_digit_is_reported_as_unexpected():
    """KNOWN-BAD CONTROL. The four-digit invariant is the identity of
    this character; a census that cannot see a Ring bone is worthless."""
    census = ident.digit_census(
        _bones_for(ident.DEFAULT_DIGITS + ("Ring",)))
    assert census["unexpected"] == ["Ring"]
    assert census["digit_count_per_side"] == {"Left": 5, "Right": 5}


def test_a_missing_digit_is_reported_as_missing():
    census = ident.digit_census(_bones_for(("Thumb", "Index", "Middle")))
    assert census["missing"] == ["Little"]
    assert census["unexpected"] == []


def test_a_half_built_digit_shows_its_joints():
    bones = [b for b in _bones_for(ident.DEFAULT_DIGITS)
             if b != "LeftIndexDistal"]
    census = ident.digit_census(bones)
    assert census["per_side"]["Left"]["Index"] == ["Proximal",
                                                   "Intermediate"]
    assert census["per_side"]["Right"]["Index"] == list(
        ident.DEFAULT_JOINTS)


def test_orphaned_digit_vertex_groups_are_found():
    """A rig can lose the bone and keep the weights. `p4_verify`
    checked exactly this for `Ring`."""
    groups = ["LeftHand", "LeftRingProximal", "LeftIndexProximal"]
    assert ident.unexpected_digit_groups(groups) == ["LeftRingProximal"]


def test_orphaned_group_check_known_bad_a_clean_rig_reports_none():
    groups = ["LeftHand", "LeftIndexProximal", "LeftLittleDistal"]
    assert ident.unexpected_digit_groups(groups) == []


def test_bilateral_deltas_reproduce_the_recorded_worst_pair():
    """From `verify_candidate.json`'s own published lengths: the worst
    Left/Right disagreement is `LeftHand`, and it is 0.000201 mm."""
    doc = _evidence("verify_candidate.json")
    lengths = {}
    for side, block in doc["sides"].items():
        lengths[f"{side}UpperArm"] = block["upper_arm_mm"]
        lengths[f"{side}LowerArm"] = block["lower_arm_mm"]
        lengths[f"{side}Hand"] = block["hand_bone_mm"]
    got = ident.bilateral_deltas(lengths)
    assert doc["bilateral"]["worst_bone"] == "LeftHand"
    assert got["worst_bone"] == "LeftHand"
    assert got["worst_length_delta_mm"] == pytest.approx(
        doc["bilateral"]["worst_length_delta_mm"], abs=1e-5)
    assert got["pairs_compared"] == 3


def test_bilateral_deltas_known_bad_an_asymmetric_rig_is_caught():
    """KNOWN-BAD CONTROL: a 5 mm longer left forearm must surface, and
    must be named."""
    lengths = {"LeftLowerArm": 227.75, "RightLowerArm": 222.75,
               "LeftHand": 123.0, "RightHand": 123.0}
    got = ident.bilateral_deltas(lengths)
    assert got["worst_bone"] == "LeftLowerArm"
    assert got["worst_length_delta_mm"] == pytest.approx(5.0)


def test_bilateral_deltas_report_an_unpaired_bone_instead_of_dropping_it():
    """`p4_verify.py:45` did `continue` on a bone with no mate. An arm
    bone that exists on one side only is the loudest possible asymmetry
    and it was invisible."""
    got = ident.bilateral_deltas({"LeftHand": 123.0, "RightHand": 123.0,
                                  "LeftRingProximal": 20.0})
    assert got["unpaired_sided_bones"] == ["LeftRingProximal"]
    assert got["pairs_compared"] == 1


def test_the_probe_carries_no_verdict_and_says_whose_job_it_is():
    """`bilateral_deltas` reports the threshold as INFORMATION. If a
    `status` or `PASS` ever appears here, refusal has leaked out of
    `factory/avatar/identity.py` and into the instrument."""
    got = ident.bilateral_deltas({"LeftHand": 1.0, "RightHand": 1.0})
    assert got["reference_threshold_mm"] == 0.01
    assert "status" not in got
    assert not any(str(v) in ("PASS", "FAIL") for v in got.values())


def test_headline_side_reproduces_the_published_derived_numbers():
    """`elbow_fraction` and `digit_over_palm` are DERIVED. Recomputing
    them from the evidence's own primary lengths must land on the
    evidence's own published values."""
    doc = _evidence("verify_candidate.json")["sides"]["Left"]
    lengths = {"LeftUpperArm": doc["upper_arm_mm"],
               "LeftLowerArm": doc["lower_arm_mm"],
               "LeftHand": doc["hand_bone_mm"]}
    points = {}
    for digit, block in doc["digits"].items():
        # The evidence publishes the digit TOTAL, not its three joints.
        # Split it evenly and lay it along +X: the total is preserved,
        # which is the only input `digit_over_palm` reads.
        third = block["bone_total_mm"] / 3.0
        for n, joint in enumerate(ident.DEFAULT_JOINTS):
            lengths[f"Left{digit}{joint}"] = third
            points[f"Left{digit}{joint}"] = (
                (n * third / 1000.0, 0.0, 0.0),
                ((n + 1) * third / 1000.0, 0.0, 0.0))
    got = ident.headline_side(lengths, points, "Left")
    assert got["elbow_fraction"] == pytest.approx(doc["elbow_fraction"])
    assert got["digit_over_palm"] == pytest.approx(doc["digit_over_palm"])
    assert got["digits"]["Middle"]["bone_total_mm"] == pytest.approx(
        doc["digits"]["Middle"]["bone_total_mm"])
    assert got["digits"]["Middle"]["straightness"] == pytest.approx(1.0)


def test_headline_side_known_bad_a_bent_digit_is_not_straight():
    """KNOWN-BAD CONTROL for `straightness`, which reads 1.0 for every
    digit in every committed measurement. A metric that has only ever
    returned 1.0 has never been shown to be able to return anything
    else."""
    lengths = {f"Left{j}": 30.0 for j in
               (f"Middle{x}" for x in ident.DEFAULT_JOINTS)}
    points = {"LeftMiddleProximal": ((0.0, 0.0, 0.0), (0.03, 0.0, 0.0)),
              "LeftMiddleIntermediate": ((0.03, 0.0, 0.0),
                                         (0.03, 0.03, 0.0)),
              "LeftMiddleDistal": ((0.03, 0.03, 0.0), (0.0, 0.03, 0.0))}
    got = ident.headline_side(lengths, points, "Left",
                              digits=("Middle",))
    assert got["digits"]["Middle"]["straightness"] < 0.5


def test_headline_side_reports_an_absent_digit_instead_of_raising():
    got = ident.headline_side({"LeftHand": 123.0}, {}, "Left")
    assert got["digits"]["Middle"] == {"present": False}
    assert got["hand_bone_mm"] == 123.0


def test_the_recorded_candidate_has_no_ring_anything():
    """The four-digit invariant as it stands in the record."""
    doc = _evidence("verify_candidate.json")
    assert doc["ring_bones"] == []
    assert doc["ring_vertex_groups"] == []
    assert doc["digits_present"] == ["Index", "Little", "Middle", "Thumb"]


# =====================================================================
# Probe hygiene: the rules the brief made non-negotiable
# =====================================================================

def test_every_probe_imports_without_blender():
    """The whole reason this file can exist. If any probe grew a
    top-level `bpy` dependency, none of the above would run."""
    for module in (shell, mat, ident):
        assert module.bpy is None or hasattr(module.bpy, "data")


def test_every_probe_frames_its_json():
    """A caller has to find the payload in Blender's noisy stdout."""
    for module in (shell, mat, ident):
        text = shell.framed_json(module.JSON_BEGIN, module.JSON_END,
                                 {"a": 1})
        lines = text.splitlines()
        assert lines[0] == module.JSON_BEGIN
        assert lines[-1] == module.JSON_END
        assert json.loads("\n".join(lines[1:-1])) == {"a": 1}
    assert len({shell.JSON_BEGIN, mat.JSON_BEGIN, ident.JSON_BEGIN}) == 3


def _code_strings(text):
    """Every string literal in a module EXCEPT its docstrings.

    Scanning raw source cannot tell "this probe measures Beeruz_Body"
    -- which these modules say, deliberately, because citing the defect
    is provenance -- from `objects["Beeruz_Body"]`, which is the defect.
    The AST can.
    """
    tree = ast.parse(text)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                docstrings.add(id(body[0].value))
    return [n.value for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in docstrings]


def test_no_probe_hardcodes_this_character():
    """`rescued/*` all did `bpy.data.objects["Beeruz_Body"]`. The
    productionised probes must not, and must demand an avatar id."""
    for path in ("limb_shell_probe.py", "limb_material_probe.py",
                 "limb_identity_probe.py"):
        text = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
                / path).read_text(encoding="utf-8")
        assert "Beeruz" not in "".join(_code_strings(text)), path
        assert "--avatar-id" in text, path
        assert "required=True" in text, path


def test_the_hardcoding_check_can_actually_fail():
    """KNOWN-BAD CONTROL for the check above. A test that reads source
    is exactly the kind that passes because its filter ate the
    evidence -- which is what the first draft of it did."""
    clean = '"""Docstring naming Beeruz_Body."""\nx = 1\n'
    dirty = '"""Docstring."""\nx = objects["Beeruz_Body"]\n'
    assert "Beeruz" not in "".join(_code_strings(clean))
    assert "Beeruz" in "".join(_code_strings(dirty))


def test_no_probe_saves_the_file_it_measures():
    """These are probes. Open read-only, write JSON, exit."""
    for path in ("limb_shell_probe.py", "limb_material_probe.py",
                 "limb_identity_probe.py"):
        text = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
                / path).read_text(encoding="utf-8")
        for forbidden in ("wm.save_", "save_mainfile", "save_as_mainfile"):
            assert forbidden not in text, f"{path} contains {forbidden}"


def test_no_probe_touches_the_forbidden_negative_control():
    """`rescued/s3_armvolume.py` is the radial redistribution. It is
    committed as a negative control and must never be called."""
    for path in ("limb_shell_probe.py", "limb_material_probe.py",
                 "limb_identity_probe.py"):
        text = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
                / path).read_text(encoding="utf-8")
        assert "s3_armvolume" not in text, path
        # The rescued directory may be CITED -- that is provenance --
        # but never imported from. It is a frozen record.
        assert "from blender_scripts.authoring.motion.rescued" not in text
        assert "import rescued" not in text, path
