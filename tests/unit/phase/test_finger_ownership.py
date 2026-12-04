"""tools/phase/finger_ownership.census: wrong-finger weights are found topologically (cut at the finger roots, one piece per finger end).  Synthetic labels and edges only."""
from tools.phase import finger_ownership as FO


def _hand(side="Left", per_finger=20, joined=None):
    """Five finger ends as chains of `per_finger` vertices each (Intermediate then Distal), joined to a palm vertex through a Proximal vertex.  `joined`: (digit_a, digit_b) adds a face-like edge between the two finger ends."""
    labels, edges, start = [(side, "Palm", "Palm")], [], {}
    for d in FO.DIGITS:
        prox = len(labels)
        labels.append((side, d, "Proximal"))
        edges.append((0, prox))
        prev = prox
        start[d] = len(labels)
        for k in range(per_finger):
            labels.append((side, d, "Intermediate" if k < per_finger // 2 else "Distal"))
            edges.append((prev, len(labels) - 1))
            prev = len(labels) - 1
    if joined:
        edges.append((start[joined[0]] + 5, start[joined[1]] + 5))
    return labels, edges, start


def test_a_healthy_hand_has_five_pieces_and_no_wrong_finger_vertex():
    labels, edges, _ = _hand()
    c = FO.census(labels, edges)["Left"]
    assert c["piece_count"] == 5 and c["joined_pieces"] == 0 and c["wrong_finger_vertex_count"] == 0


def test_vertices_on_one_finger_carried_by_the_next_fingers_bone_are_found_even_though_no_face_joins_the_fingers():
    labels, edges, start = _hand()
    bad = [start["Ring"] + 3, start["Ring"] + 4, start["Ring"] + 7]          # three vertices of the RING finger's surface weighted to the Middle finger's bone
    for i in bad:
        labels[i] = ("Left", "Middle", "Intermediate")
    c = FO.census(labels, edges)["Left"]
    assert c["piece_count"] == 5 and c["joined_pieces"] == 0                  # still five separate finger ends: this is not a topology fault
    assert c["wrong_finger_vertices"] == bad
    ring = next(p for p in c["pieces"] if p["finger"] == "Ring")
    assert ring["wrong_finger_labels"] == ["MiddleIntermediate"]


def test_fingers_really_joined_above_the_roots_are_reported_as_joined_not_as_wrong_weights():
    labels, edges, _ = _hand(joined=("Index", "Middle"))
    c = FO.census(labels, edges)["Left"]
    assert c["piece_count"] == 4 and c["joined_pieces"] == 1 and c["wrong_finger_vertex_count"] == 0


def test_bone_names_are_labelled_by_side_digit_and_phalanx():
    assert FO.label("LeftMiddleIntermediate") == ("Left", "Middle", "Intermediate")
    assert FO.label("RightHand") == ("Right", "Palm", "Palm") and FO.label("Head") is None


# =========================================================================== independent membership (audit 2026-11-05): the controls the weight-derived census cannot pass
import numpy as np
import pytest

from tests.unit.pipeline.test_hand_weights import fixture
from tools.phase import hand_weights as HW


def _mesh_hand():
    V, F, pov, names, be, heat = fixture()
    out, _ = HW.apply(V, F, pov, names, be, heat)
    edges = FO.edges_of_faces(F)
    mem = FO.establish_membership(V, edges, be, "Left", range(len(V)))
    return V, F, names, be, out, edges, mem


def _labels(W, names):
    return [FO.label(names[int(g)]) for g in W.argmax(axis=1)]


def _ends(mem, digit):
    return [v for v, d, z in zip(mem["vertices"], mem["digit"], mem["zone"]) if d == digit and z == "end"]


def test_membership_finds_five_digits_with_their_roots_and_a_correct_hand_is_complete_and_clean():
    V, F, names, be, W, edges, mem = _mesh_hand()
    assert set(mem["pieces"]) == set(FO.DIGITS) and all(n >= 3 for n in mem["roots"].values()) and mem["undetermined"] == []
    chk = FO.ownership_check(_labels(W, names), mem)
    assert chk["complete"] and chk["wrong_owner_count"] == 0 and all(chk["inspected"][d] >= 12 and chk["roots_inspected"][d] >= 1 for d in FO.DIGITS)


def test_a_whole_ring_finger_given_to_the_middle_bone_is_five_clean_pieces_to_the_old_census_and_every_vertex_wrong_to_membership():
    V, F, names, be, W, edges, mem = _mesh_hand()
    ring = _ends(mem, "Ring")
    idx = {n: i for i, n in enumerate(names)}
    bad = W.copy()
    bad[ring] = 0.0
    bad[ring, idx["LeftMiddleIntermediate"]] = 1.0
    old = FO.census(_labels(bad, names), edges)["Left"]
    assert old["piece_count"] == 5 and old["wrong_finger_vertex_count"] == 0            # the weight-derived census: nothing to see
    chk = FO.ownership_check(_labels(bad, names), mem)
    assert chk["wrong_owner_count"] == len(ring) and {w["on"] for w in chk["wrong_owner"]} == {"Ring"} and {w["carried_by"] for w in chk["wrong_owner"]} == {"MiddleIntermediate"}


def test_a_whole_ring_finger_given_to_the_palm_drops_out_of_the_old_census_and_is_still_inspected_by_membership():
    V, F, names, be, W, edges, mem = _mesh_hand()
    ring = _ends(mem, "Ring")
    idx = {n: i for i, n in enumerate(names)}
    bad = W.copy()
    bad[ring] = 0.0
    bad[ring, idx["LeftHand"]] = 1.0
    old = FO.census(_labels(bad, names), edges)["Left"]
    assert old["piece_count"] == 4 and old["wrong_finger_vertex_count"] == 0            # the finger is simply not looked at
    chk = FO.ownership_check(_labels(bad, names), mem)
    assert chk["inspected"]["Ring"] == len(ring) and chk["wrong_owner_count"] == len(ring) and {w["carried_by"] for w in chk["wrong_owner"]} == {"Palm"}


def test_a_root_vertex_may_follow_its_own_digit_or_the_palm_but_not_the_neighbour():
    V, F, names, be, W, edges, mem = _mesh_hand()
    root = next(v for v, d, z in zip(mem["vertices"], mem["digit"], mem["zone"]) if d == "Ring" and z == "root")
    idx = {n: i for i, n in enumerate(names)}
    for bone, wrong in (("LeftHand", 0), ("LeftRingProximal", 0), ("LeftMiddleProximal", 1)):
        w = W.copy()
        w[root] = 0.0
        w[root, idx[bone]] = 1.0
        assert FO.ownership_check(_labels(w, names), mem)["wrong_owner_count"] == wrong, bone


def test_a_duplicated_digit_identity_is_refused():
    V, F, pov, names, be, heat = fixture()
    for sg in HW.SEGS:                                                                  # two chains with one identity: the Ring bones sit on the Middle bones
        be["LeftRing" + sg] = tuple(x.copy() for x in be["LeftMiddle" + sg])
    with pytest.raises(FO.MembershipRefused):
        FO.establish_membership(V, FO.edges_of_faces(F), be, "Left", range(len(V)))


def test_a_sixth_finger_end_or_two_fingers_joined_above_the_middle_joint_is_refused_not_labelled():
    V, F, pov, names, be, heat = fixture()
    edges = FO.edges_of_faces(F)
    ring = [i for i in range(len(V)) if V[i, 0] > 0.11 and abs(V[i, 1] - 0.02) < 0.008]
    cut = [e for e in edges if not ((V[e[0], 0] > 0.135) != (V[e[1], 0] > 0.135) and e[0] in ring and e[1] in ring)]     # the Ring finger severed in two beyond its middle joint: six ends
    with pytest.raises(FO.MembershipRefused, match="not five"):
        FO.establish_membership(V, cut, be, "Left", range(len(V)))
    a = min((i for i in range(len(V)) if V[i, 0] > 0.14 and abs(V[i, 1] - 0.0) < 0.008), key=lambda i: -V[i, 1])
    b = min((i for i in range(len(V)) if V[i, 0] > 0.14 and abs(V[i, 1] - 0.02) < 0.008), key=lambda i: V[i, 1])
    with pytest.raises(FO.MembershipRefused, match="not five"):                         # a face bridging Middle and Ring up the finger: four ends
        FO.establish_membership(V, edges + [(min(a, b), max(a, b))], be, "Left", range(len(V)))


def test_a_digit_with_no_root_coverage_is_refused():
    V, F, pov, names, be, heat = fixture()
    edges = FO.edges_of_faces(F)
    lone = [e for e in edges if not ((V[e[0], 0] >= 0.105) != (V[e[1], 0] >= 0.105) and abs(V[e[0], 1] - 0.04) < 0.008)]   # the Little finger's end floats free: nothing joins it to a knuckle
    with pytest.raises(FO.MembershipRefused, match="no root coverage for Little"):
        FO.establish_membership(V, lone, be, "Left", range(len(V)))


def test_a_finger_end_that_two_chains_claim_equally_is_refused_rather_than_guessed():
    V, F, pov, names, be, heat = fixture()
    for sg in HW.SEGS:                                                                  # the Middle and Ring chains both run down the gap between the two fingers
        for s in ("Middle", "Ring"):
            a, b = be["Left" + s + sg]
            be["Left" + s + sg] = (np.array([a[0], 0.01, 0.0]), np.array([b[0], 0.01, 0.0]))
    with pytest.raises(FO.MembershipRefused):
        FO.establish_membership(V, FO.edges_of_faces(F), be, "Left", range(len(V)))


def test_an_inspection_that_missed_a_finger_is_not_complete():
    V, F, names, be, W, edges, mem = _mesh_hand()
    keep = [i for i, (d, z) in enumerate(zip(mem["digit"], mem["zone"])) if not (d == "Thumb" and z == "root")]
    part = {**mem, "vertices": [mem["vertices"][i] for i in keep], "digit": [mem["digit"][i] for i in keep], "zone": [mem["zone"][i] for i in keep]}
    chk = FO.ownership_check(_labels(W, names), part)
    assert not chk["complete"] and any("Thumb: no root vertices inspected" in p for p in chk["problems"])
