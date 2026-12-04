"""The separator, held to a policy it cannot quietly move.

THE POINT OF THIS FILE. `skin_classifier` returned REFUSED on all three
builds. A refusal is only worth anything if the instrument could have
said yes, so the first two tests here are a POSITIVE and a NEGATIVE
CONTROL on synthetic geometry: a cylinder with a raised band must be
ACCEPTED, and a plain cylinder must be REFUSED. A gate that has never
passed and a gate that has never failed are equally untested, and this
campaign has already shipped a probe that failed its own known-four
control (`docs/r14/ZYVRAX-MASTER-DIGIT-COUNT.md`).

The third thing this file protects is the pre-registration itself. Every
threshold in `SEPARATOR_ACCEPTANCE` is asserted as a literal, so a later
edit that relaxes one to make a candidate pass has to delete a test
saying so.

Nothing here needs Blender. The classifier's decision layer is pure by
construction, which is what makes these controls possible at all.
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from blender_scripts.authoring.motion import limb_silhouette_probe as probe
from blender_scripts.authoring.motion import skin_classifier as sc

REPO_ROOT = Path(__file__).resolve().parents[3]

#: Measured by this lane on 2026-09-03, reproducing the committed
#: `sil_current` / `sil_candidate` records EXACTLY in the pose they were
#: taken in. Vendored as literals with their citation, the pattern
#: `test_limb_silhouette_probe.py` uses, because `builds/` is gitignored
#: and a fresh checkout must still get the real check.
LANE_REPRODUCTIONS = {
    "master_hang": {
        "build": "5.0.0-pc-chainrepair/c15_solved",
        "pose": "hang",
        "crest_half_width_mm": 299.323,
        "committed_record": "sil_current",
    },
    "cand_hang": {
        "build": "6.0.0-pc-armredesign/s5_sp66p0",
        "pose": "hang",
        "crest_half_width_mm": 259.854,
        "committed_record": "sil_candidate",
    },
}

PROBE_DIR = REPO_ROOT / "builds" / "_agents" / "z2a-shoulder-root" / "probe"


# ---------------------------------------------------------------------
# 1. The pre-registration is a literal, not a mood
# ---------------------------------------------------------------------

def test_acceptance_policy_thresholds_are_exactly_what_was_registered():
    policy = sc.SEPARATOR_ACCEPTANCE
    assert policy["C1_partitions"]["min_classes"] == 2
    assert policy["C2_plausible_size"]["min_fraction"] == 0.02
    assert policy["C2_plausible_size"]["max_fraction"] == 0.60
    assert policy["C3_forms_a_ring"]["min_azimuth_coverage_deg"] == 300.0
    assert policy["C4_stands_proud"]["min_prominence_mm"] == 8.0
    assert policy["C5_axially_localised"]["min_fraction_in_span"] == 0.80
    assert policy["C5_axially_localised"]["max_span_mm"] == 120.0


def test_every_criterion_is_scored_and_none_is_optional():
    rows = [{"s_m": 0.1, "r_m": 0.05, "az_rad": 0.0}]
    result = sc.evaluate_candidate("X", rows, [False])
    assert set(result["criteria"]) == {
        "C1_partitions", "C2_plausible_size", "C3_forms_a_ring",
        "C4_stands_proud", "C5_axially_localised"}
    assert result["accepted"] is False


# ---------------------------------------------------------------------
# 2. The controls. The instrument must be able to say yes AND no.
# ---------------------------------------------------------------------

def _cylinder(length_m=0.50, radius_m=0.040, rings=50, around=24,
              band=None):
    """A synthetic arm: a cylinder, optionally wearing a band.

    `band` is `(s_lo_m, s_hi_m, extra_m)` -- a raised ring, which is
    what an armband is. Returned in the classifier's own row shape so
    the policy scores it exactly as it scores a real subject.
    """
    rows = []
    truth = []
    for i in range(rings):
        s = length_m * i / (rings - 1)
        extra = 0.0
        on_band = False
        if band and band[0] <= s <= band[1]:
            extra = band[2]
            on_band = True
        for j in range(around):
            az = 2.0 * math.pi * j / around
            rows.append({"s_m": s, "r_m": radius_m + extra, "az_rad": az})
            truth.append(on_band)
    return rows, truth


def test_positive_control_a_cylinder_wearing_a_band_is_ACCEPTED():
    """The instrument can say yes."""
    rows, truth = _cylinder(band=(0.150, 0.230, 0.020))
    result = sc.evaluate_candidate("PROUD_RING", rows, truth, n_classes=2)
    failed = [k for k, c in result["criteria"].items() if not c["pass"]]
    assert failed == [], f"the positive control failed {failed}"
    assert result["accepted"] is True
    assert (sc.separator_verdict([result])["verdict"] == "ACCEPTED")
    assert sc.separator_verdict([result])["separator"] == "PROUD_RING"


def test_positive_control_measures_the_bands_real_prominence():
    rows, truth = _cylinder(band=(0.150, 0.230, 0.020))
    result = sc.evaluate_candidate("PROUD_RING", rows, truth, n_classes=2)
    prominence = result["criteria"]["C4_stands_proud"]["max_prominence_mm"]
    assert prominence == pytest.approx(20.0, abs=0.01)
    span = result["criteria"]["C5_axially_localised"]["span_mm"]
    # The band occupies 9 of the 10 mm bands and C5 asks for the
    # shortest run holding 80% of it, which is 7 bands. 70 mm is the
    # right answer, not 80: the criterion is deliberately not "the
    # whole class fits", so one stray vertex cannot fail a real band.
    assert span == pytest.approx(70.0, abs=1e-6)
    assert span <= sc.SEPARATOR_ACCEPTANCE["C5_axially_localised"]["max_span_mm"]


def test_negative_control_a_bare_cylinder_is_REFUSED():
    """The instrument can say no, and does, on geometry with no band."""
    rows, _ = _cylinder(band=None)
    flags = [r["r_m"] >= 0.040 for r in rows]      # everything
    result = sc.evaluate_candidate("PROUD_RING", rows, flags, n_classes=2)
    assert result["accepted"] is False
    assert "C2_plausible_size" in result["failed"]
    verdict = sc.separator_verdict([result])
    assert verdict["verdict"] == "REFUSED"
    assert verdict["separator"] is None


def test_negative_control_a_patch_is_not_a_ring():
    """Half a band on one side must fail C3 however proud it stands."""
    rows, truth = _cylinder(band=(0.150, 0.230, 0.020))
    flags = [t and math.cos(r["az_rad"]) > 0.2
             for r, t in zip(rows, truth)]
    result = sc.evaluate_candidate("PROUD_RING", rows, flags, n_classes=2)
    assert result["criteria"]["C3_forms_a_ring"]["pass"] is False
    assert result["accepted"] is False


def test_negative_control_two_bands_score_the_wide_span():
    """An armband AND a wrist cuff is not axially localised.

    The concept sheet shows both, so this is the real shape of the
    failure `axial_span_mm` has to catch: crediting the tighter of two
    lumps would let a two-lump class pass C5.
    """
    rows_a, truth_a = _cylinder(band=(0.05, 0.09, 0.020))
    rows_b, truth_b = _cylinder(band=(0.40, 0.44, 0.020))
    rows = rows_a
    flags = [a or b for a, b in zip(truth_a, truth_b)]
    result = sc.evaluate_candidate("PROUD_RING", rows, flags, n_classes=2)
    assert result["criteria"]["C5_axially_localised"]["pass"] is False
    assert result["criteria"]["C5_axially_localised"]["span_mm"] > 120.0
    assert rows is rows_a and rows_b is not rows_a


# ---------------------------------------------------------------------
# 3. The pieces the controls are built from
# ---------------------------------------------------------------------

def test_azimuth_coverage_reads_a_ring_high_and_a_patch_low():
    ring = [2 * math.pi * i / 24 for i in range(24)]
    assert sc.azimuth_coverage_deg(ring) == pytest.approx(360.0, abs=1e-6)
    patch = [math.radians(a) for a in range(0, 60, 5)]
    assert sc.azimuth_coverage_deg(patch) < 120.0
    assert sc.azimuth_coverage_deg([]) == 0.0
    assert sc.azimuth_coverage_deg([0.0]) == 0.0


def test_interpolated_skin_radius_refuses_to_extrapolate():
    bands = [
        {"band": 0, "skin_median_r_mm": 40.0, "armour_median_r_mm": None,
         "armour_n": 0},
        {"band": 1, "skin_median_r_mm": None, "armour_median_r_mm": 60.0,
         "armour_n": 5},
        {"band": 2, "skin_median_r_mm": 44.0, "armour_median_r_mm": None,
         "armour_n": 0},
    ]
    value, note = sc.interpolated_skin_radius(bands, 1)
    assert value == pytest.approx(42.0)
    assert "interpolated" in note
    # band 2 has skin below but nothing above: no baseline, not a guess
    value, note = sc.interpolated_skin_radius(bands, 3)
    assert value is None
    assert "guess" in note


def test_label_components_is_stable_and_first_seen_ordered():
    labels = sc.label_components(6, [(0, 1), (4, 5)])
    assert labels[0] == labels[1]
    assert labels[4] == labels[5]
    assert labels[0] != labels[2]
    assert labels == sc.label_components(6, [(4, 5), (0, 1)])
    assert sorted(set(labels)) == list(range(len(set(labels))))


def test_uv_and_crease_pair_builders_read_the_edge_flags():
    uv_edges = [(0, 1, False), (1, 2, True)]
    assert sc.uv_joined_pairs(uv_edges) == [(0, 1)]
    crease = [(0, 1, 10.0), (1, 2, 80.0)]
    assert sc.crease_joined_pairs(crease) == [(0, 1)]


def test_connected_cluster_indices_agrees_with_the_instrument():
    """The duplicated clusterer must behave like the probe's own.

    `skin_classifier` needs the INDICES and
    `limb_silhouette_probe._connected_cluster` returns the points, so
    the function is duplicated. A duplicate that drifted would reject a
    different second body from the one the width is measured over, so
    the two are held together here rather than by hope.
    """
    pts = [(0.0, 0.0), (0.005, 0.0), (0.011, 0.0),
           (0.20, 0.20), (0.205, 0.20)]
    mine = sc.connected_cluster_indices(pts, 0.012)
    theirs = probe._connected_cluster(pts, 0.012)
    assert sorted(pts[i] for i in mine) == sorted(theirs)
    assert 3 not in mine and 4 not in mine


# ---------------------------------------------------------------------
# 4. The region flood, and the failure it replaced
# ---------------------------------------------------------------------

def test_grow_arm_region_follows_mesh_edges_and_stops_at_the_box():
    rows = [{"s_m": s, "r_m": 0.04, "az_rad": 0.0}
            for s in (0.60, 0.40, 0.20, 0.0, -0.30)]
    adjacency = [{1}, {0, 2}, {1, 3}, {2, 4}, {3}]
    region = dict(sc.ARM_REGION, s_lo_m=-0.17, s_hi_m=0.70)
    kept, note = sc.grow_arm_region(rows, adjacency, region, set(), 0.45)
    assert kept == [0, 1, 2, 3]
    assert note["seeds"] == 1
    assert note["unreached_inside_box"] == 0


def test_grow_arm_region_reports_a_second_body_it_did_not_reach():
    rows = [{"s_m": 0.60, "r_m": 0.04, "az_rad": 0.0},
            {"s_m": 0.50, "r_m": 0.04, "az_rad": 0.0},
            {"s_m": 0.30, "r_m": 0.04, "az_rad": 0.0}]
    adjacency = [{1}, {0}, set()]              # vertex 2 is disconnected
    kept, note = sc.grow_arm_region(rows, adjacency, sc.ARM_REGION,
                                    set(), 0.45)
    assert kept == [0, 1]
    assert note["unreached_inside_box"] == 1


def test_grow_arm_region_excludes_the_ears_first():
    rows = [{"s_m": 0.60, "r_m": 0.04, "az_rad": 0.0},
            {"s_m": 0.50, "r_m": 0.04, "az_rad": 0.0}]
    adjacency = [{1}, {0}]
    kept, _ = sc.grow_arm_region(rows, adjacency, sc.ARM_REGION, {1}, 0.45)
    assert kept == [0]


# ---------------------------------------------------------------------
# 5. UNCLASSIFIED is a real answer and is never folded into SKIN
# ---------------------------------------------------------------------

def test_vertices_outside_the_region_are_unclassified_not_skin():
    classes = sc.classify_vertices(5, [1, 3], [False, True])
    assert classes == [sc.UNCLASSIFIED, sc.SKIN, sc.UNCLASSIFIED,
                       sc.ARMOUR, sc.UNCLASSIFIED]
    assert sc.class_counts(classes) == {sc.SKIN: 1, sc.ARMOUR: 1,
                                        sc.UNCLASSIFIED: 3}


def test_the_skin_only_filter_removes_armour_and_nothing_else():
    points = [(0, 0, 0), (1, 0, 0), (2, 0, 0)]
    classes = [sc.SKIN, sc.ARMOUR, sc.UNCLASSIFIED]
    kept = sc.skin_only_points(points, classes)
    assert kept == [(0, 0, 0), (2, 0, 0)]


def test_scene_skin_points_only_removes_the_body_meshs_armour():
    """The torso must survive the filter.

    The classification is per body-mesh vertex and the measurement is
    over the whole scene. Dropping every point the classifier did not
    examine would delete the torso and report the arm's own width as
    the body's.
    """
    scene = [(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)]
    source = [("Beeruz_Body", 0), ("Beeruz_Body", 1),
              ("LeftEye", 0), ("LeftEye", 1)]
    classes = [sc.SKIN, sc.ARMOUR]
    kept, removed = sc.scene_skin_points(scene, source, "Beeruz_Body",
                                         classes)
    assert removed == 1
    assert kept == [(0, 0, 0), (2, 0, 0), (3, 0, 0)]


# ---------------------------------------------------------------------
# 6. The module is READ-ONLY, and the definition is not re-owned
# ---------------------------------------------------------------------

SOURCE = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
          / "skin_classifier.py").read_text(encoding="utf-8")


#: The three ways a Blender script can overwrite the file it opened.
SAVE_CALLS = ("save_mainfile", "save_as_mainfile", "save_homefile")


def _called_attributes(source):
    """Every attribute actually CALLED in a module, from its AST.

    A text grep is the wrong instrument here and this repository has
    already paid for that: the neutrality check trips on a docstring
    that merely cites a path. `skin_classifier`'s own header states that
    it never calls these three, so a grep for the names finds them in
    the sentence promising they are absent. The AST sees calls.
    """
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call) and isinstance(node.func,
                                                     ast.Attribute):
            out.add(node.func.attr)
    return out


@pytest.mark.parametrize("call", SAVE_CALLS)
def test_the_classifier_never_writes_to_the_subject(call):
    assert call not in _called_attributes(SOURCE), (
        f"{call} is CALLED in skin_classifier.py; the subject blends are "
        f"not reproducible and exist in two copies")


def test_the_read_only_check_can_actually_fail():
    """The guard is tested, not trusted.

    A grep-shaped version of this test passed vacuously against a
    docstring. This asserts the detector fires on a real call and stays
    quiet on a mention of one, which is the whole difference.
    """
    assert "save_mainfile" in _called_attributes(
        "bpy.ops.wm.save_mainfile(filepath='x')")
    assert "save_mainfile" not in _called_attributes(
        "'there is no save_mainfile call in this module'")


def test_cap_depth_is_not_redefined_here():
    """The definition stays in the instrument it was productionised into.

    `docs/r14/z2-shoulder-root.md`: "An instrument for both already
    exists - do not build a second one." A second `deltoid_cap_depth`
    here would be a second definition, and two definitions is how
    93.873 and some other number both become "the cap depth".
    """
    tree = ast.parse(SOURCE)
    names = {node.name for node in ast.walk(tree)
             if isinstance(node, ast.FunctionDef)}
    assert "deltoid_cap_depth_mm" not in names
    assert "bideltoid_mm" not in names
    assert "half_width_rows" not in names
    assert "probe.cap_depth_record" in SOURCE


# ---------------------------------------------------------------------
# 7. The lane's own reproduction of the committed records
# ---------------------------------------------------------------------

def test_the_hang_pose_is_the_pose_the_records_were_measured_in():
    """`sil_current.json` says so in its own first field.

    This is the finding that made every number in this lane comparable
    with the campaign's. The committed evidence is present in the tree,
    so this check is real on a fresh checkout.
    """
    record = json.loads(
        (REPO_ROOT / "docs" / "r14" / "evidence" / "z-blender-1"
         / "sil_current.json").read_text(encoding="utf-8"))
    assert record["pose"] == "hang"
    crest = next(r for r in record["rows"]
                 if r["station"] == "deltoid crest")
    assert crest["half_width_mm"] == 299.323
    assert (LANE_REPRODUCTIONS["master_hang"]["crest_half_width_mm"]
            == crest["half_width_mm"])


def test_the_hang_pose_is_carried_verbatim_from_the_rescued_script():
    assert sc.HANG_POSE == (("UpperArm", 75.0), ("LowerArm", 6.0))
    rescued = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
               / "rescued" / "p3_silhouette.py").read_text(encoding="utf-8")
    assert "75.0" in rescued and "6.0" in rescued
    assert 'POSE == "hang"' in rescued


@pytest.mark.parametrize("key", sorted(LANE_REPRODUCTIONS))
def test_this_lanes_measurement_reproduced_the_committed_record(key):
    """Cross-checked against the artefact where the machine has it."""
    expected = LANE_REPRODUCTIONS[key]
    tag = {"master_hang": "sep_master_hang.json",
           "cand_hang": "sep_cand_hang.json"}[key]
    path = PROBE_DIR / tag
    if not path.is_file():
        pytest.skip(f"{path} is under gitignored builds/ and absent here")
    produced = json.loads(path.read_text(encoding="utf-8"))
    assert produced["pose"]["pose"] == expected["pose"]
    assert (produced["measurement"]["skin_plus_armour"]
            ["crest_half_width_mm"]) == expected["crest_half_width_mm"]


def test_the_refusal_is_recorded_as_UNMEASURED_never_as_a_number():
    """A refused separator may not leave a width behind it."""
    rows = [{"s_m": 0.1, "r_m": 0.05, "az_rad": 0.0}]
    refusal = sc.separator_verdict([
        sc.evaluate_candidate("UV_ISLAND", rows, [False])])
    assert refusal["verdict"] == "REFUSED"
    assert "UNMEASURED" in refusal["why"] or "cap depth" in refusal["why"]
    assert refusal["separator"] is None
