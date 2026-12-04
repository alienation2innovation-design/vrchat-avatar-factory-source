"""Y1 / Y1b synthetics for tools/phase/arm_weights_v2.py (numpy only).

  * sphere-shoulder two-domain fixture: a torso and an arm hanging beside it with an air gap, joined only at the shoulder.  Euclidean-bled arm-ness fails the mask check (the torso face that looks at the
    arm reads as half arm); the geodesic arm-ness passes it.
  * two-belly cylinder: a limb with a joint in the middle bent 90 degrees under linear blend skinning.  Wide-band weights deflate the belly and fail the 0.92 area gate; tight bands pass.
"""
import numpy as np

from tools.phase import arm_weights_v2 as AW
from tools.phase import belly_area as BA


def ring_cylinder(x0, radius, z0, z1, rings, sides=16):
    """Vertices (rings*sides, 3) and quad-split faces of an open vertical cylinder centred at x0."""
    V, F = [], []
    for r in range(rings):
        z = z0 + (z1 - z0) * r / (rings - 1)
        for k in range(sides):
            a = 2 * np.pi * k / sides
            V.append((x0 + radius * np.cos(a), radius * np.sin(a), z))
    for r in range(rings - 1):
        for k in range(sides):
            a, b = r * sides + k, r * sides + (k + 1) % sides
            c, d = (r + 1) * sides + k, (r + 1) * sides + (k + 1) % sides
            F += [(a, b, c), (b, d, c)]
    return np.array(V, float), np.array(F, np.int64)


def shoulder_fixture():
    """Torso (x=0, r=0.10) and arm (x=0.20, r=0.05) 0.05 m apart, bridged at the top by a ring band; returns V, F, torso ids, arm ids."""
    Vt, Ft = ring_cylinder(0.0, 0.10, 0.0, 1.0, 21)
    Va, Fa = ring_cylinder(0.20, 0.05, 0.40, 1.0, 13)
    off = len(Vt)
    V = np.vstack([Vt, Va])
    F = np.vstack([Ft, Fa + off])
    # bridge: connect the top ring of the torso to the top ring of the arm (the shoulder), nearest-vertex quads
    top_t = np.arange(len(Vt) - 16, len(Vt))
    top_a = off + np.arange(len(Va) - 16, len(Va))
    bridge = []
    for i in top_t:
        j = top_a[np.argmin(np.linalg.norm(V[top_a] - V[i], axis=1))]
        bridge.append((i, j))
    extra = []
    for k in range(len(bridge)):
        (i0, j0), (i1, j1) = bridge[k], bridge[(k + 1) % len(bridge)]
        extra += [(i0, i1, j0), (i1, j1, j0)]
    F = np.vstack([F, np.array(extra, np.int64)])
    return V, F, np.arange(len(Vt)), off + np.arange(len(Va))


def test_geodesic_mask_separates_the_armpit_gap_and_the_euclidean_bleed_does_not():
    V, F, torso_ids, arm_ids = shoulder_fixture()
    t_seed = np.zeros(len(V), bool)
    t_seed[torso_ids[:80]] = True                                   # the low torso
    a_seed = np.zeros(len(V), bool)
    a_seed[arm_ids[:80]] = True                                     # the low arm (belly)
    a, g_t, g_a = AW.domain(V, F, None, None, None, 1.0, t_seed, a_seed, 0.05)
    # the torso ring at mid height facing the arm, and the arm ring at mid height facing the torso
    mid_t = torso_ids[10 * 16]                                      # ring 10, angle 0 -> +x side faces the arm
    mid_a = arm_ids[6 * 16 + 8]                                     # ring 6, angle pi -> -x side faces the torso
    assert a[mid_t] < 0.1 and a[mid_a] > 0.9
    # Euclidean version of the same ratio: distance to the nearest seed vertex in space
    def euclid(seed):
        P = V[np.flatnonzero(seed)]
        return np.linalg.norm(V[:, None, :] - P[None, :, :], axis=2).min(axis=1)
    e_t, e_a = euclid(t_seed), euclid(a_seed)
    a_euclid = AW.sm(0.5 + (e_t - e_a) / (2 * 0.05))
    assert not (a_euclid[mid_t] < 0.1 and a_euclid[mid_a] > 0.9), "a Euclidean mask would also have separated them; the fixture proves nothing"


def lbs_bend(V, w_low, joint_z, deg):
    """Bend the limb about the y axis through (0, joint_z): the 'low' bone rotates by deg, the 'high' bone stays; linear blend with w_low."""
    th = np.radians(deg)
    R = np.array([[np.cos(th), 0, np.sin(th)], [0, 1, 0], [-np.sin(th), 0, np.cos(th)]])
    pivot = np.array([0.0, 0.0, joint_z])
    low = (V - pivot) @ R.T + pivot
    return w_low[:, None] * low + (1 - w_low)[:, None] * V


def section_ratio(V, bent, z_station, slab=0.012):
    ids = np.flatnonzero(np.abs(V[:, 2] - z_station) <= slab)
    n_rest = np.array([0, 0, 1.0])
    a0 = BA.section_area(V[ids], n_rest)
    # the section plane follows the bone that owns this station: the low bone is rotated, the high one is not
    return ids, a0


def test_wide_bands_deflate_the_belly_and_tight_bands_keep_it():
    V, F = ring_cylinder(0.0, 0.05, 0.0, 0.40, 81)                  # a limb along z, joint at z = 0.20
    z = V[:, 2]
    results = {}
    for name, half in (("wide", 0.15), ("tight", 0.03)):
        w_low = 1.0 - AW.band_weight(z - 0.20, half)                # below the joint the low bone owns the vertex
        bent = lbs_bend(V, w_low, 0.20, 90.0)
        # belly station of the LOW segment, 0.07 below the joint: rigid if the band does not reach it
        ids = np.flatnonzero(np.abs(z - 0.13) <= 0.012)
        rigid = np.allclose(w_low[ids], 1.0, atol=0.05)
        # rest section area vs the section after the bend, measured in the plane normal to the low bone (rotated z axis)
        th = np.radians(90.0)
        axis_low = np.array([np.sin(th) * 0 + (-np.sin(th)), 0, np.cos(th)])
        a0 = BA.section_area(V[ids], np.array([0, 0, 1.0]))
        a1 = BA.section_area(bent[ids], axis_low)
        results[name] = (a1 / a0, rigid)
    assert results["tight"][0] >= 0.92 and results["tight"][1]
    assert results["wide"][0] < 0.92 and not results["wide"][1]


def test_band_weight_is_a_clean_smoothstep():
    x = np.array([-0.05, -0.03, 0.0, 0.03, 0.05])
    w = AW.band_weight(x, 0.03)
    assert w[0] == 0.0 and w[1] == 0.0 and abs(w[2] - 0.5) < 1e-9 and w[3] == 1.0 and w[4] == 1.0
