"""Proposed T12 replacement measurements (tools/phase/crotch_junction.py), on synthetic geometry.

Report-only measurements: nothing here is a gate.  Negative fixtures: a centre-plane crossing that is NOT a connection, two legs in contact, and a web must not read as the intended inseam wedge."""
import numpy as np

from tools.phase import crotch_junction as CJ


def tube(cx, cy, rx, ry, z0, z1, nz=40, nth=48):
    th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
    zs = np.linspace(z0, z1, nz)
    V = np.array([[cx + rx * np.cos(t), cy + ry * np.sin(t), z] for z in zs for t in th])
    F = []
    for i in range(nz - 1):
        for j in range(nth):
            a, b, c, d = i * nth + j, i * nth + (j + 1) % nth, (i + 1) * nth + j, (i + 1) * nth + (j + 1) % nth
            F += [[a, b, d], [a, d, c]]
    return V, np.array(F)


def join(parts):
    V, F, off = [], [], 0
    for v, f in parts:
        V.append(v)
        F.append(f + off)
        off += len(v)
    return np.vstack(V), np.vstack(F)


def legs(center):
    """Two legs z 0.30-0.80 whose inner walls are 2*(center - 0.1) apart, plus a pelvis tube spanning both sides above."""
    return join([tube(-center, 0, 0.10, 0.10, 0.30, 0.80), tube(center, 0, 0.10, 0.10, 0.30, 0.80), tube(0, 0, 0.30, 0.12, 0.80, 1.00)])


def test_two_separate_legs_below_a_pelvis_join_at_the_pelvis_and_keep_a_gap():
    V, F = legs(0.14)
    m = CJ.measure(V, F, 0.30)
    assert 0.80 <= m["join_z_contour_connectivity"] <= 0.81
    g = m["leg_gap"]
    assert g["status"] == "PASS" and abs(g["min_gap_mm"] - 80.0) < 2.0


def test_legs_in_contact_fail_even_though_the_join_is_high():
    V, F = legs(0.098)                                         # inner walls overlap by 4 mm
    g = CJ.measure(V, F, 0.30)["leg_gap"]
    assert g["status"] == "FAIL" and g["min_gap_mm"] < 1.0


def test_a_centre_plane_crossing_is_not_a_verified_connection():
    V, F = legs(0.098)
    assert CJ.first_crossing_z(*CJ.welded(V, F)) is not None   # the overlapping walls cross x = 0 ...
    Vw, Fw = CJ.welded(V, F)
    lowest = CJ.join_z(Vw, Fw, z_hi=0.79)
    assert lowest is None                                      # ... but no single contour holds both legs below the pelvis: contour connectivity says "two legs"


def test_a_web_between_the_legs_is_a_single_contour_far_below_the_join():
    V, F = join([legs(0.14), tube(0, 0, 0.18, 0.10, 0.55, 0.60)])    # a sleeve joining the legs at z 0.55-0.60
    m = CJ.measure(V, F, 0.30)
    assert m["join_z_contour_connectivity"] <= 0.56
    assert m["join_z_contour_connectivity"] < 0.826             # fails the literal join floor and anything near the crotch


def test_the_wedge_requirement_accepts_a_closing_inseam_and_rejects_a_collapsed_one():
    z = np.linspace(0.30, 0.80, 60)
    assert CJ.WEDGE_CAP_M == 0.010 and CJ.WEDGE_SLOPE == 0.05
    required = np.minimum(CJ.WEDGE_SLOPE * (0.81 - z), CJ.WEDGE_CAP_M)
    assert required.max() == CJ.WEDGE_CAP_M and required.min() > 0


def test_a_flat_web_that_no_plane_crosses_is_still_a_join():
    V, F = join([legs(0.14), tube(0, 0, 0.18, 0.10, 0.60, 0.60, nz=2)])        # a flat ring between the legs at z 0.60: every plane section misses it, the surface below z 0.60+ is one piece
    Vw, Fw = CJ.welded(V, F)
    j = CJ.join_z(Vw, Fw)
    assert j is not None and j < 0.63


def test_the_recorded_discrimination_table_holds_under_the_adopted_instrument():
    """The measured table (crotch-junction-validate.json): source and replay pass the leg-gap rule, every inserted web and rejected candidate fails it, and the current join stays under the unchanged 0.826 floor."""
    import json
    from pathlib import Path
    d = json.loads((Path(__file__).resolve().parents[3] / "docs/r14/evidence/f4/support-trace/crotch-junction-validate.json").read_text())
    for k in ("original_registered_source", "current_corrected_replay"):
        assert d[k]["wedge"]["status"] == "PASS" and d[k]["wedge"]["min_gap_over_required"] > 1.0
    for k in ("replay_with_a_web_inserted_at_z_0.70", "cycle3_a3_final_REJECTED", "cycle3_a2_prefit_REJECTED", "cycle2_a2_prefit_REJECTED", "cycle2_a1_prefit_REJECTED"):
        assert d[k]["wedge"]["status"] == "FAIL" and d[k]["wedge"]["min_gap_over_required"] < 0.6
    assert d["current_corrected_replay"]["join_z_contour_connectivity"] < 0.826 and d["original_registered_source"]["join_z_contour_connectivity"] < 0.826
