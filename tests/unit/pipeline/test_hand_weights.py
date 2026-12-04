"""Z2 digit weights: a five-finger hand fixture; heat-like blending fails the cross-digit limit, the authored weights pass.

2026-11-05 (audit): the fixture is now a MESH (faces), because who owns a vertex comes from independent digit membership (rest geometry + connectivity), never from the nearest bone chain; and the
controls below are the cases the old rule and the old checks got wrong."""
import numpy as np
import pytest

from tools.phase import finger_ownership as FO
from tools.phase import hand_weights as HW

SLOTS = HW.SLOTS
YS = [-0.04, -0.02, 0.0, 0.02, 0.04]


def fixture(extra=()):
    """(V, F, pov, names, bone_ends, heat).  A flat hand: a palm sheet, five finger strips separated by gaps beyond x = 0.095, joints at x = 0.08 / 0.105 / 0.13, tips at 0.155.
    `extra`: more vertices appended AFTER the hand (not part of the hand, no faces), e.g. a torso row."""
    be = {}
    be["LeftLowerArm"] = (np.array([-0.2, 0, 0.0]), np.array([0.0, 0, 0.0]))
    be["LeftHand"] = (np.array([0.0, 0, 0.0]), np.array([0.08, 0, 0.0]))
    names = ["LeftLowerArm", "LeftHand"]
    for s, y in zip(SLOTS, YS):
        pts = [np.array([0.08 + 0.025 * i, y, 0.0]) for i in range(4)]
        for k, sg in enumerate(HW.SEGS):
            be[f"Left{s}{sg}"] = (pts[k], pts[k + 1])
            names.append(f"Left{s}{sg}")
    xs, ys = np.linspace(0.02, 0.17, 40), np.linspace(-0.05, 0.05, 41)
    V, at = [], {}
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            if x > 0.095 and abs(((y + 0.04) / 0.02) - round((y + 0.04) / 0.02)) > 0.35:
                continue                                       # gaps between fingers up the finger
            at[(i, j)] = len(V)
            V.append((x, y, 0.0))
    F = []
    for (i, j), a in at.items():
        b, c, d = at.get((i + 1, j)), at.get((i, j + 1)), at.get((i + 1, j + 1))
        if b is not None and c is not None and d is not None:
            F += [(a, b, d), (a, d, c)]
    n_hand = len(V)
    V = np.array(V + [tuple(e) for e in extra])
    pov = [{"hand-left"} if i < n_hand else {"torso"} for i in range(len(V))]
    heat = np.zeros((len(V), len(names)))
    for i, v in enumerate(V):                                   # a heat-like baseline: inverse-distance blend over EVERY bone
        for k, n in enumerate(names):
            a, b = be[n]
            d = np.linalg.norm(v - 0.5 * (a + b)) + 0.01
            heat[i, k] = 1.0 / d ** 3
    heat /= heat.sum(axis=1, keepdims=True)
    return V, np.array(F), pov, names, be, heat


def _membership(V, F, be, hv=None):
    hv = range(len(V)) if hv is None else hv
    return FO.establish_membership(V, FO.edges_of_faces(F), be, "Left", hv)


def test_heat_baseline_has_cross_digit_weights():
    V, F, pov, names, be, heat = fixture()
    assert HW.max_cross_digit_weight(heat, names, pov, "Left") > 0.05


def test_authored_hand_weights_have_no_cross_digit_weight_and_normalise():
    V, F, pov, names, be, heat = fixture()
    out, rep = HW.apply(V, F, pov, names, be, heat)
    assert np.allclose(out.sum(axis=1), 1.0)
    assert HW.max_cross_digit_weight(out, names, pov, "Left") <= 0.05
    assert HW.max_cross_digit_weight(out, names, pov, "Left", membership=_membership(V, F, be)) <= 0.05
    assert all(n > 0 for n in rep["sides"]["Left"]["digit_vertices"].values())
    assert rep["sides"]["Left"]["membership"]["pieces"].keys() == set(SLOTS) and rep["sides"]["Left"]["undetermined"] == 0


def test_the_palm_belongs_to_the_hand_bone_and_the_tip_to_the_distal_bone():
    V, F, pov, names, be, heat = fixture()
    out, _ = HW.apply(V, F, pov, names, be, heat)
    idx = {n: i for i, n in enumerate(names)}
    palm = np.argmin(np.abs(V[:, 0] - 0.05) + np.abs(V[:, 1]))
    assert out[palm, idx["LeftHand"]] > 0.9
    tip = np.argmax(V[:, 0] - 1e3 * np.abs(V[:, 1]))
    assert out[tip, idx["LeftMiddleDistal"]] > 0.9


# --------------------------------------------------------------------------- the audit's negative controls (2026-11-05)
def test_ownership_is_not_the_nearest_bone_chain(monkeypatch):
    """The z2a fault in one fixture: move the Middle bone chain sideways, toward the Ring finger.  The Ring finger's near edge is then nearer the Middle chain.  Nearest-chain ownership would hand those
    vertices to the Middle bone; membership keeps the whole Ring finger with the Ring."""
    V, F, pov, names, be, heat = fixture()
    for sg in HW.SEGS:
        a, b = be["LeftMiddle" + sg]
        be["LeftMiddle" + sg] = (a + np.array([0, 0.011, 0]), b + np.array([0, 0.011, 0]))
    mem = _membership(V, F, be)
    ring_end = [v for v, d, z in zip(mem["vertices"], mem["digit"], mem["zone"]) if d == "Ring" and z == "end"]
    chains = np.stack([HW.polyline_project(V[ring_end], HW.chain_points(be, "Left", s))[0] for s in SLOTS], axis=1)
    assert (chains.argmin(axis=1) == SLOTS.index("Middle")).sum() > 0          # the trap is real: some Ring vertices ARE nearer the Middle chain
    out, _ = HW.apply(V, F, pov, names, be, heat)
    idx = {n: i for i, n in enumerate(names)}
    middle = sum(out[ring_end, idx["LeftMiddle" + sg]] for sg in HW.SEGS)
    assert float(middle.max()) == 0.0 and HW.max_cross_digit_weight(out, names, pov, "Left", membership=mem) <= 0.05


def test_a_vertex_carried_wholly_by_the_neighbouring_finger_is_seen_only_with_independent_membership():
    V, F, pov, names, be, heat = fixture()
    out, _ = HW.apply(V, F, pov, names, be, heat)
    mem = _membership(V, F, be)
    idx = {n: i for i, n in enumerate(names)}
    v = next(v for v, d, z in zip(mem["vertices"], mem["digit"], mem["zone"]) if d == "Ring" and z == "end")
    bad = out.copy()
    bad[v] = 0.0
    bad[v, idx["LeftMiddleIntermediate"]] = 1.0
    assert HW.max_cross_digit_weight(bad, names, pov, "Left") <= 0.05          # the old reading: its owner IS the Middle finger, so nothing is wrong
    assert HW.max_cross_digit_weight(bad, names, pov, "Left", membership=mem) == pytest.approx(1.0)


def test_rows_outside_the_hand_are_returned_byte_identical_even_when_they_do_not_sum_to_one():
    V, F, pov, names, be, heat = fixture(extra=[(0.0, 0.0, -0.5), (0.0, 0.1, -0.5)])
    heat[-2] = 0.0
    heat[-2, 0] = 0.5                                                          # an unrelated torso row with total 0.5
    heat[-1] = 0.0
    out, _ = HW.apply(V, F, pov, names, be, heat)
    assert out[-2].tobytes() == heat[-2].tobytes() and out[-1].tobytes() == heat[-1].tobytes()


def test_a_scoped_rewrite_touches_only_the_named_rows():
    V, F, pov, names, be, heat = fixture()
    mem = _membership(V, F, be)
    rows = [v for v, d, z in zip(mem["vertices"], mem["digit"], mem["zone"]) if d == "Ring" and z == "end"][:5]
    out, rep = HW.apply(V, F, pov, names, be, heat, membership={"Left": mem}, rows=rows)
    changed = np.nonzero((out != heat).any(axis=1))[0].tolist()
    assert changed == sorted(rows) and rep["sides"]["Left"]["rows_written"] == 5


def test_without_a_mesh_or_membership_nothing_is_written_by_guess():
    V, F, pov, names, be, heat = fixture()
    with pytest.raises(FO.MembershipRefused, match="never taken from the nearest bone chain"):
        HW.apply(V, None, pov, names, be, heat)
    mem = _membership(V, F, be)
    mem["digit"][mem["zone"].index("end")] = "Undetermined"
    with pytest.raises(FO.MembershipRefused, match="no established digit membership"):
        HW.apply(V, F, pov, names, be, heat, membership={"Left": mem})
