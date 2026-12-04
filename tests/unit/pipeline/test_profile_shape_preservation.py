"""A roomy garment must not inherit the body's changing row centres."""
import numpy as np
import pytest

from tools.phase import s6_profile as PR


def rings(radius, centres, zs):
    angles = (np.arange(192) + .5) * 2 * np.pi / 192
    return np.vstack([np.column_stack((radius * np.cos(angles) + cx,
                                      radius * np.sin(angles) + cy,
                                      np.full(len(angles), z)))
                      for (cx, cy), z in zip(centres, zs)])


def params(**overrides):
    return dict(clear_m=.004, cuff_m=.004, f_min=.4, f_max=2.2,
                z_smooth=0, z_smooth_cuff=0, th_dilate=0, th_smooth=0,
                th_dilate_cuff=0, th_smooth_cuff=0, refine_iters=3,
                additive=True, axis_policy="preserve_garment", **overrides)


def test_roomy_straight_cloth_does_not_inherit_a_bent_body_axis():
    zs = np.arange(.005, .505, .01)
    centres = np.column_stack((np.zeros(len(zs)), .04 * np.sin(2 * np.pi * zs / .5)))
    body = rings(.025, centres, zs)
    cloth = rings(.12, np.zeros_like(centres), zs)
    model = PR.ring_model(cloth, body, 0., .5, params(), 0.)
    result = PR._lookup(model, cloth)
    # More than 50 mm free space everywhere: fitting must be an identity,
    # including the rows where the garment axis lies outside the body.
    np.testing.assert_allclose(result, cloth, atol=1e-10, rtol=0)


def test_preserved_axis_still_expands_cloth_that_intersects_an_offset_body():
    zs = np.arange(.005, .105, .01)
    centres = np.tile([0., .03], (len(zs), 1))
    body = rings(.05, centres, zs)
    cloth = rings(.07, np.zeros_like(centres), zs)
    model = PR.ring_model(cloth, body, 0., .1, params(), 0.)
    result = PR._lookup(model, cloth)
    # Independent analytic circle clearance; changing only output centre to
    # ax_g without remeasuring the target leaves these points inside the body.
    distance = np.linalg.norm(result[:, :2] - [0., .03], axis=1) - .05
    assert distance.min() >= .0035
    assert np.max(result[:, 1]) > .08
    # The opposite, already-clear face is not pulled towards the body.
    opposite = cloth[:, 1] < -.069
    np.testing.assert_allclose(result[opposite], cloth[opposite], atol=1e-9)


def test_attachment_cuff_remains_centred_on_body():
    zs = np.arange(.005, .105, .01)
    centres = np.tile([.01, .03], (len(zs), 1))
    body = rings(.05, centres, zs)
    cloth = rings(.09, np.zeros_like(centres), zs)
    model = PR.ring_model(cloth, body, 0., .1, params(), .2)
    result = PR._lookup(model, cloth)
    np.testing.assert_allclose(result[:, :2].mean(0), [.01, .03], atol=1e-5)
    clearance = np.linalg.norm(result[:, :2] - [.01, .03], axis=1) - .05
    assert .0035 <= clearance.min() and clearance.max() <= .005


def test_collision_clearance_when_cloth_axis_is_outside_the_body():
    zs = np.arange(.005, .105, .01)
    centres = np.tile([0., .10], (len(zs), 1))
    body = rings(.05, centres, zs)
    cloth = rings(.07, np.zeros_like(centres), zs)
    model = PR.ring_model(cloth, body, 0., .1, {**params(), "f_max": 4.}, 0.)
    result = PR._lookup(model, cloth)
    distance = np.linalg.norm(result[:, :2] - [0., .10], axis=1) - .05
    assert distance.min() >= .0039, "interpolating a hit ray beside an empty ray must not underfill clearance"


def test_preservation_and_clearance_do_not_depend_on_world_xy_origin():
    zs = np.arange(.005, .105, .01)
    centres = np.tile([0., .03], (len(zs), 1))
    body, cloth = rings(.05, centres, zs), rings(.07, np.zeros_like(centres), zs)
    before = PR._lookup(PR.ring_model(cloth, body, 0., .1, params(), 0.), cloth)
    shift = np.array([2., -3., 0.])
    after = PR._lookup(PR.ring_model(cloth + shift, body + shift, 0., .1, params(), 0.), cloth + shift)
    np.testing.assert_allclose(after - shift, before, atol=1e-9)


def test_missing_body_evidence_is_not_mistaken_for_clear_space():
    zs = np.arange(.005, .105, .01)
    centres = np.zeros((len(zs), 2))
    body = rings(.05, centres, zs)
    body = body[body[:, 1] > 0]
    cloth = rings(.10, centres, zs)
    with pytest.raises(PR.ProfileSupportError):
        PR.ring_model(cloth, body, 0., .1, params(), 0.)


def test_unknown_axis_policy_refuses_instead_of_silently_using_old_fit():
    zs = np.arange(.005, .105, .01)
    centres = np.zeros((len(zs), 2))
    with pytest.raises(ValueError, match="axis_policy"):
        PR.ring_model(rings(.10, centres, zs), rings(.05, centres, zs),
                      0., .1, {**params(), "axis_policy": "typo"}, 0.)
