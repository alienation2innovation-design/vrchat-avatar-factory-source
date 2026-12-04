"""The hidden-surface test, and the three controls that make it falsifiable.

After the 1 micron weld the master is ONE CLOSED SHELL. An inward ray
always hits something -- the far side of the torso if nothing else -- so
a hit was never the question. The previous lineage inferred a substrate
under the forearm garment from exactly such a hit, authored ten
candidates against it, and only then measured that body and garment are
coincident within +/-1 mm across the whole 82-199 mm span.

The negative control is the one that matters: one closed cylinder with
nothing inside it must return False, via far-side rejection, and not
True.
"""
from __future__ import annotations

import math

from blender_scripts.authoring.lord_z import master_regions as MR


def hit(*, gap_mm=4.0, facing_deg=180.0, label="torso-back-pelvis",
        section_radius_mm=60.0, distance_mm=4.0, tangent=1.0):
    """One inward hit, described the way the classifier reads it."""
    return MR.classify_hit(
        gap_mm=gap_mm, facing_cos=math.cos(math.radians(facing_deg)),
        hit_label=label, section_radius_mm=section_radius_mm,
        hit_distance_mm=distance_mm, tangent=tangent)


# --- the seven parameters are fixed, and stated -----------------------

def test_the_parameters_are_declared_before_any_measurement():
    assert MR.MAX_GAP_MM == 12.0
    assert MR.MIN_HIT_COVERAGE == 0.80
    assert MR.RIM_EXCLUSION_MM == 3.0
    assert MR.TANGENT_FLOOR == 0.2
    assert MR.FAR_SIDE_MARGIN == 1.25
    assert 0.49 < MR.FACING_COS < 0.51          # cos(60 degrees)


def test_the_answer_is_three_valued():
    assert MR.UNMEASURED == "UNMEASURED"


# --- classification of a single hit -----------------------------------

def test_a_close_opposing_body_hit_is_body():
    assert hit() == MR.BODY


def test_a_hit_beyond_the_maximum_gap_is_the_far_side():
    assert hit(gap_mm=40.0, distance_mm=40.0) == MR.FAR_SIDE


def test_a_hit_past_the_local_section_radius_is_the_far_side():
    """The far wall of a closed shell is always further than the local
    cross-section, which is what distinguishes it from a substrate."""
    assert hit(distance_mm=120.0, section_radius_mm=60.0) == MR.FAR_SIDE


def test_a_surface_facing_away_is_not_a_substrate():
    """A back face is a back face. 20 degrees is not opposing."""
    assert hit(facing_deg=20.0) == MR.DISCARDED


def test_a_grazing_ray_is_discarded():
    assert hit(tangent=0.05) == MR.DISCARDED


def test_a_hit_on_another_garment_is_not_body():
    assert hit(label="accessories") == MR.OTHER_GARMENT
    assert hit(label="trousers-sash-panels") == MR.OTHER_GARMENT


def test_the_label_decides_not_the_distance():
    """Geometric provenance, never proximity and never colour."""
    assert hit(label="upper-garments", gap_mm=1.0) == MR.OTHER_GARMENT
    assert hit(label="torso-back-pelvis", gap_mm=1.0) == MR.BODY


# --- resolution over a sampled region ---------------------------------

def test_a_clear_body_majority_resolves_true():
    verdict, coverage, _counts = MR.resolve_hidden_surface(
        [MR.BODY] * 90 + [MR.FAR_SIDE] * 10)
    assert verdict is True
    assert coverage >= 0.80


def test_a_clear_far_side_majority_resolves_false():
    verdict, coverage, _counts = MR.resolve_hidden_surface(
        [MR.FAR_SIDE] * 95 + [MR.BODY] * 5)
    assert verdict is False
    assert coverage >= 0.80


def test_a_split_classification_is_unmeasured_not_false():
    """Half and half is not a measured no. It is not a measurement."""
    verdict, _coverage, _counts = MR.resolve_hidden_surface(
        [MR.BODY] * 50 + [MR.FAR_SIDE] * 50)
    assert verdict == MR.UNMEASURED


def test_too_many_discarded_rays_is_unmeasured():
    verdict, _coverage, _counts = MR.resolve_hidden_surface(
        [MR.BODY] * 50 + [MR.DISCARDED] * 50)
    assert verdict == MR.UNMEASURED


def test_nothing_sampled_is_unmeasured():
    assert MR.resolve_hidden_surface([])[0] == MR.UNMEASURED


# --- the three controls -----------------------------------------------

def test_positive_control_a_real_substrate_reads_true():
    """A cylinder inside a slightly larger cylinder, 4 mm apart, both
    closed. The inner is BODY, the outer GARMENT."""
    samples = [hit(gap_mm=4.0, distance_mm=4.0, section_radius_mm=60.0)
               for _ in range(96)]
    verdict, coverage, counts = MR.resolve_hidden_surface(samples)
    assert verdict is True
    assert coverage == 1.0
    assert counts[MR.BODY] == 96


def test_negative_control_one_closed_shell_reads_false_not_true():
    """THE control that matters.

    One closed cylinder labelled GARMENT throughout, nothing inside it.
    An inward ray still hits the far wall every time. Far-side rejection
    is what must catch it, and the answer must be False -- never True.
    """
    radius_mm = 60.0
    samples = [hit(gap_mm=2 * radius_mm, distance_mm=2 * radius_mm,
                   section_radius_mm=radius_mm, label="upper-garments")
               for _ in range(96)]
    verdict, _coverage, counts = MR.resolve_hidden_surface(samples)
    assert verdict is False
    assert counts[MR.FAR_SIDE] == 96
    assert counts[MR.BODY] == 0


def test_forearm_regression_coincident_surfaces_never_read_true():
    """The measured forearm: body and garment coincident within +/-1 mm
    across the whole 82-199 mm span (median -1.4 to +0.8 mm).

    There is no substrate under that garment. This fixture exists
    because the previous lineage concluded there was and spent ten
    candidates on the consequence; it must never return True again.
    """
    # Coincident surfaces give a ray no room: it either grazes, or it
    # crosses straight to the far wall of the limb.
    samples = []
    for i in range(48):
        if i % 3 == 0:
            samples.append(hit(tangent=0.05))            # grazing
        else:
            samples.append(hit(gap_mm=0.8, distance_mm=110.0,
                               section_radius_mm=45.0,
                               label="forearms-wrists"))  # far wall
    verdict, _coverage, counts = MR.resolve_hidden_surface(samples)
    assert verdict is not True
    assert verdict in (False, MR.UNMEASURED)
    assert counts[MR.BODY] == 0
