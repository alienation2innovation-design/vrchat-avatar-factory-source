"""Regression for the deliberate flexor-crease / extensor-bump sculpt added
to elbow_corrective_key_z4a.py (2026-11-02), after Gary rejected the v2
edge-length-only candidate -- "elbow is non existent" -- on the ground that
edge-length relaxation measures and removes LBS stretch, a different defect
than a missing anatomical landmark, which it cannot manufacture.

Calls the REAL production function (tools.phase.elbow_corrective_math.
sculpt_displacement), which elbow_corrective_key_z4a.py itself imports
unchanged, rather than a standalone reimplementation (Codex review of
commit 7b37c135 found the first version of this file duplicated the
geometry instead of exercising production code, so a bug introduced only
in the writer's own copy could never fail here). The writer module itself
still cannot be imported outside a held Blender-lease transaction
(factory.supervisor.lease.assert_inherited_transaction); the math module it
delegates to has no such gate.

Checked here:

1. A vertex on the flexor (inside-of-bend) side is pushed INWARD (toward the
   joint's bisector origin) and a vertex on the extensor (outside-of-bend)
   side is pushed FURTHER OUTWARD -- i.e. the two sides never get the same
   sign of correction, by construction of the m_hat bisector direction.
2. The correction is exactly zero at zero bend (sin(0/2) = 0) and grows
   monotonically with bend.
3. The correction decays with axial distance from the joint (the Gaussian
   feather), so it cannot reach the bicep belly or the forearm taper.
"""
import numpy as np
import pytest

from tools.phase.elbow_corrective_math import sculpt_displacement, radial_taper_displacement

SIDE = "Left"


def _pose_mats(J, Ua, Ha):
    """A lbs_sim.pose_bones-shaped dict: 4x4 matrices whose translation
    column is the bone head position, which is all sculpt_displacement
    reads from them."""
    def mat(p):
        m = np.eye(4)
        m[:3, 3] = p
        return m
    return {
        SIDE + "LowerArm": mat(J),
        SIDE + "UpperArm": mat(Ua),
        SIDE + "Hand": mat(Ha),
    }


def _bent_joint(bend_deg):
    """A joint at the origin, upper segment fixed along +X behind the joint,
    lower segment bent by bend_deg about Z."""
    J = np.array([0.0, 0.0, 0.0])
    Ua = J + np.array([0.15, 0.0, 0.0])
    theta = np.radians(180.0 - bend_deg)
    Ha = J + 0.2 * np.array([np.cos(theta), np.sin(theta), 0.0])
    return J, Ua, Ha


@pytest.mark.parametrize("bend_deg", [30.0, 60.0, 90.0, 120.0, 150.0])
def test_flexor_pushed_inward_extensor_pushed_outward(bend_deg):
    J, Ua, Ha = _bent_joint(bend_deg)
    pose = _pose_mats(J, Ua, Ha)
    a = (Ua - J) / np.linalg.norm(Ua - J)
    b = (Ha - J) / np.linalg.norm(Ha - J)
    m_hat = (a + b) / np.linalg.norm(a + b)

    r = 0.05
    flexor_pt = J + 0.02 * (Ua - J) / np.linalg.norm(Ua - J) + r * m_hat
    extensor_pt = J + 0.02 * (Ua - J) / np.linalg.norm(Ua - J) - r * m_hat
    X = np.array([flexor_pt, extensor_pt])
    up_w = np.array([1.0, 1.0])  # both dominated by UpperArm weight
    lo_w = np.array([0.0, 0.0])
    disp = sculpt_displacement(X, [0, 1], up_w, lo_w, pose, SIDE, bend_deg,
                                crease_m=0.0045, bump_m=0.0022, feather_m=0.03)

    flexor_before = np.linalg.norm((flexor_pt - J) @ m_hat)
    flexor_after = np.linalg.norm((flexor_pt + disp[0] - J) @ m_hat)
    assert flexor_after < flexor_before  # crease: moved toward the joint's bisector plane

    extensor_before = -((extensor_pt - J) @ m_hat)
    extensor_after = -((extensor_pt + disp[1] - J) @ m_hat)
    assert extensor_after > extensor_before  # bump: pushed further outward


def test_zero_bend_gives_zero_correction():
    J, Ua, Ha = _bent_joint(1e-9)  # m_hat is undefined exactly at bend=0 (straight arm); approach it
    pose = _pose_mats(J, Ua, Ha)
    pt = J + 0.02 * (Ua - J) / np.linalg.norm(Ua - J) + 0.05 * np.array([0.0, 1.0, 0.0])
    disp = sculpt_displacement(np.array([pt]), [0], np.array([1.0]), np.array([0.0]),
                                pose, SIDE, 0.0,
                                crease_m=0.0045, bump_m=0.0022, feather_m=0.03)
    assert np.linalg.norm(disp[0]) == pytest.approx(0.0, abs=1e-8)


def test_magnitude_scaling_law_is_monotonic_in_bend():
    """The crease/bump magnitude is crease_m * sin(bend_deg/2) (zero at zero
    bend, growing with bend). sculpt_displacement's own signature takes
    bend_deg as a parameter SEPARATE from the pose dict it derives m_hat/
    axial_hat/cosphi/feather from (the real writer happens to compute both
    from the same achieved pose, but the function itself does not couple
    them) -- so holding pose, and therefore every geometry-derived factor,
    fixed at one bend configuration while sweeping only the bend_deg
    argument isolates the scaling law through the production function with
    no placement confound (varying the test point's own position alongside
    bend is what made an earlier version of this test unreliable)."""
    J, Ua, Ha = _bent_joint(90.0)
    pose = _pose_mats(J, Ua, Ha)
    a = (Ua - J) / np.linalg.norm(Ua - J)
    b = (Ha - J) / np.linalg.norm(Ha - J)
    m_hat = (a + b) / np.linalg.norm(a + b)
    pt = J + 0.02 * (Ua - J) / np.linalg.norm(Ua - J) + 0.05 * m_hat
    X = np.array([pt])
    up_w, lo_w = np.array([1.0]), np.array([0.0])

    mags = [float(np.linalg.norm(sculpt_displacement(X, [0], up_w, lo_w, pose, SIDE, bend_deg,
                                                       crease_m=0.0045, bump_m=0.0022, feather_m=0.03)[0]))
            for bend_deg in (0.0, 20.0, 60.0, 100.0, 140.0, 180.0)]
    assert mags[0] == pytest.approx(0.0, abs=1e-8)
    assert all(mags[i] < mags[i + 1] for i in range(len(mags) - 1))


def test_feather_decays_with_axial_distance_from_joint():
    bend_deg = 90.0
    J, Ua, Ha = _bent_joint(bend_deg)
    pose = _pose_mats(J, Ua, Ha)
    a = (Ua - J) / np.linalg.norm(Ua - J)
    b = (Ha - J) / np.linalg.norm(Ha - J)
    m_hat = (a + b) / np.linalg.norm(a + b)
    near = J + 0.005 * (Ua - J) / np.linalg.norm(Ua - J) + 0.05 * m_hat
    far = J + 0.10 * (Ua - J) / np.linalg.norm(Ua - J) + 0.05 * m_hat
    X = np.array([near, far])
    disp = sculpt_displacement(X, [0, 1], np.array([1.0, 1.0]), np.array([0.0, 0.0]),
                                pose, SIDE, bend_deg,
                                crease_m=0.0045, bump_m=0.0022, feather_m=0.03)
    assert np.linalg.norm(disp[0]) > np.linalg.norm(disp[1])
    # far beyond ~3 feather-widths should be negligible (bicep belly / forearm taper untouched)
    assert np.linalg.norm(disp[1]) < 1e-5


def test_region_idx_only_touches_named_indices():
    """A vertex NOT listed in region_idx must stay at exactly zero
    displacement, even though it sits at the same place as a vertex that
    IS displaced -- proves the production loop is actually gated by
    region_idx and not accidentally looping over the whole array."""
    bend_deg = 90.0
    J, Ua, Ha = _bent_joint(bend_deg)
    pose = _pose_mats(J, Ua, Ha)
    a = (Ua - J) / np.linalg.norm(Ua - J)
    b = (Ha - J) / np.linalg.norm(Ha - J)
    m_hat = (a + b) / np.linalg.norm(a + b)
    pt = J + 0.02 * (Ua - J) / np.linalg.norm(Ua - J) + 0.05 * m_hat
    X = np.array([pt, pt])
    disp = sculpt_displacement(X, [0], np.array([1.0, 1.0]), np.array([0.0, 0.0]),
                                pose, SIDE, bend_deg,
                                crease_m=0.0045, bump_m=0.0022, feather_m=0.03)
    assert np.linalg.norm(disp[0]) > 1e-6
    assert np.linalg.norm(disp[1]) == pytest.approx(0.0, abs=1e-12)


def test_lower_arm_dominant_vertex_uses_hand_axis():
    """When lo_w > up_w, the axial (feather) direction must be measured from
    the Hand bone, not UpperArm -- flips which segment's taper the Gaussian
    feather protects. Checked by placing a vertex far along the UPPER-ARM
    axis (near the joint along the Hand axis, since the two axes are
    perpendicular at this bend): classified UpperArm-dominant, its axial
    distance s is large (weakly feathered); classified Hand-dominant
    instead, the SAME point's axial distance is measured along the Hand
    axis, where it sits close to the joint (strongly feathered) -- so the
    two classifications must disagree, and specifically the Hand-dominant
    reading must come out larger."""
    bend_deg = 90.0
    J, Ua, Ha = _bent_joint(bend_deg)
    pose = _pose_mats(J, Ua, Ha)
    a = (Ua - J) / np.linalg.norm(Ua - J)
    b = (Ha - J) / np.linalg.norm(Ha - J)
    m_hat = (a + b) / np.linalg.norm(a + b)
    upper_axis_hat = (Ua - J) / np.linalg.norm(Ua - J)
    pt = J + 0.08 * upper_axis_hat + 0.05 * m_hat

    disp_lower_dominant = sculpt_displacement(np.array([pt]), [0], np.array([0.0]), np.array([1.0]),
                                               pose, SIDE, bend_deg,
                                               crease_m=0.0045, bump_m=0.0022, feather_m=0.03)
    disp_upper_dominant = sculpt_displacement(np.array([pt]), [0], np.array([1.0]), np.array([0.0]),
                                               pose, SIDE, bend_deg,
                                               crease_m=0.0045, bump_m=0.0022, feather_m=0.03)
    assert np.linalg.norm(disp_lower_dominant[0]) > np.linalg.norm(disp_upper_dominant[0])


# ---- radial_taper_displacement: the full-circumference "waist" --------
# Added 2026-11-02 after matched renders (not a numeric proxy) showed the
# one-sided crease/bump above is invisible from the camera angle matching
# Gary's own reviewed evidence, regardless of magnitude -- traced to that
# pose putting neither the crease nor the bump usefully facing the camera.
# A full-circumference pull-in is not direction-dependent on which side
# faces a given camera, unlike the above.

def test_taper_pulls_every_direction_toward_the_axis():
    """Unlike sculpt_displacement (opposite signs on opposite sides), the
    taper must pull EVERY point of the circumference toward the limb axis
    -- checked at four points 90 degrees apart around the same cross-
    section, all of which must move closer to the axis line through J."""
    bend_deg = 90.0
    J, Ua, Ha = _bent_joint(bend_deg)
    pose = _pose_mats(J, Ua, Ha)
    axial_hat = (Ua - J) / np.linalg.norm(Ua - J)
    # two perpendicular directions spanning the cross-section plane
    arbitrary = np.array([0.0, 0.0, 1.0])
    perp1 = np.cross(axial_hat, arbitrary)
    perp1 /= np.linalg.norm(perp1)
    perp2 = np.cross(axial_hat, perp1)
    r = 0.05
    base = J + 0.02 * axial_hat
    pts = np.array([base + r * perp1, base - r * perp1, base + r * perp2, base - r * perp2])
    up_w = np.full(4, 1.0)
    lo_w = np.full(4, 0.0)
    disp = radial_taper_displacement(pts, range(4), up_w, lo_w, pose, SIDE, bend_deg,
                                      taper_m=0.004, feather_m=0.03)
    for k in range(4):
        r_before = np.linalg.norm((pts[k] - J) - ((pts[k] - J) @ axial_hat) * axial_hat)
        r_after = np.linalg.norm((pts[k] + disp[k] - J) - ((pts[k] + disp[k] - J) @ axial_hat) * axial_hat)
        assert r_after < r_before, "every point of the circumference must move toward the axis"


def test_taper_zero_bend_gives_zero_correction():
    J, Ua, Ha = _bent_joint(1e-9)
    pose = _pose_mats(J, Ua, Ha)
    pt = J + 0.02 * (Ua - J) / np.linalg.norm(Ua - J) + 0.05 * np.array([0.0, 1.0, 0.0])
    disp = radial_taper_displacement(np.array([pt]), [0], np.array([1.0]), np.array([0.0]),
                                      pose, SIDE, 0.0, taper_m=0.004, feather_m=0.03)
    assert np.linalg.norm(disp[0]) == pytest.approx(0.0, abs=1e-8)


def test_taper_never_pulls_past_the_axis():
    """A pathologically large taper_m must be clamped so a vertex never
    crosses to the opposite side of the limb axis (collapsing/inverting
    the cross-section), regardless of how large taper_m is requested."""
    bend_deg = 90.0
    J, Ua, Ha = _bent_joint(bend_deg)
    pose = _pose_mats(J, Ua, Ha)
    axial_hat = (Ua - J) / np.linalg.norm(Ua - J)
    arbitrary = np.array([0.0, 0.0, 1.0])
    perp1 = np.cross(axial_hat, arbitrary)
    perp1 /= np.linalg.norm(perp1)
    r = 0.01  # a small cross-section radius
    pt = J + 0.02 * axial_hat + r * perp1
    disp = radial_taper_displacement(np.array([pt]), [0], np.array([1.0]), np.array([0.0]),
                                      pose, SIDE, bend_deg, taper_m=10.0, feather_m=0.03)
    moved = pt + disp[0]
    r_after = np.linalg.norm((moved - J) - ((moved - J) @ axial_hat) * axial_hat)
    assert r_after >= 0.5 * r - 1e-9


def test_taper_decays_with_axial_distance_from_joint():
    bend_deg = 90.0
    J, Ua, Ha = _bent_joint(bend_deg)
    pose = _pose_mats(J, Ua, Ha)
    axial_hat = (Ua - J) / np.linalg.norm(Ua - J)
    arbitrary = np.array([0.0, 0.0, 1.0])
    perp1 = np.cross(axial_hat, arbitrary)
    perp1 /= np.linalg.norm(perp1)
    near = J + 0.005 * axial_hat + 0.05 * perp1
    far = J + 0.10 * axial_hat + 0.05 * perp1
    X = np.array([near, far])
    disp = radial_taper_displacement(X, [0, 1], np.array([1.0, 1.0]), np.array([0.0, 0.0]),
                                      pose, SIDE, bend_deg, taper_m=0.004, feather_m=0.03)
    assert np.linalg.norm(disp[0]) > np.linalg.norm(disp[1])
    assert np.linalg.norm(disp[1]) < 2e-5  # ~0.02mm: negligible at a 100mm axial offset
