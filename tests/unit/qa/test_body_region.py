"""A DECLARED body attachment region is verified vertex by vertex: everything outside it bit-identical, inside it the recorded old/new coordinates are exactly the approved/candidate ones, bounded, never on the limbs, and nothing undeclared differs."""
import copy

import pytest

from factory.avatar import garment_construction as GC

N = 40


def _xyz(i):
    return (i * 0.01, 0.1 + i * 0.001, 1.0 + i * 0.002)


def _docs():
    pin = {"vertex_count": N, "pos": [GC.vertex_hash(_xyz(i)) for i in range(N)], "keys": ["k%d" % i for i in range(N)], "limb_indices": [0, 1, 2, 3], "limb_pos_sha256": "limb"}
    cand = copy.deepcopy(pin)
    idx = [10, 11, 12]
    old = [list(_xyz(i)) for i in idx]
    new = [[c - 0.004 for c in o] for o in old]
    for k, i in enumerate(idx):
        cand["pos"][i] = GC.vertex_hash(new[k])
    region = {"indices": idx, "old": old, "new": new, "garments": ["G"]}
    return pin, cand, region


def test_a_correct_declared_region_passes():
    pin, cand, region = _docs()
    assert GC.body_region_problems(pin, cand, region) == []


def _mut(fn, needle):
    pin, cand, region = _docs()
    fn(pin, cand, region)
    got = GC.body_region_problems(pin, cand, region)
    assert any(needle in p for p in got), got


@pytest.mark.record_not_live
def test_must_fail_matrix():
    _mut(lambda p, c, r: c["pos"].__setitem__(20, "ffffffffffff"), "changed outside the declared region")
    _mut(lambda p, c, r: c["keys"].__setitem__(21, "zz"), "shape-key deltas changed outside")
    _mut(lambda p, c, r: r["indices"].append(25) or r["old"].append(list(_xyz(25))) or r["new"].append(list(_xyz(25))), "did not actually move")
    _mut(lambda p, c, r: r.__setitem__("old", [[x + 0.001 for x in o] for o in r["old"]]), "old coordinates are not the approved")
    _mut(lambda p, c, r: r.__setitem__("new", [[x + 0.001 for x in o] for o in r["new"]]), "new coordinates are not the candidate")
    _mut(lambda p, c, r: c.__setitem__("limb_pos_sha256", "changed"), "arms and hands")
    _mut(lambda p, c, r: p.__setitem__("limb_indices", [10]), "arms and hands")
    _mut(lambda p, c, r: c.__setitem__("vertex_count", N + 1), "vertex count")
    _mut(lambda p, c, r: r.__setitem__("garments", []), "names no garment")


def test_a_move_beyond_the_limit_fails():
    pin, cand, region = _docs()
    region["new"] = [[c - 0.08 for c in o] for o in region["old"]]
    for k, i in enumerate(region["indices"]):
        cand["pos"][i] = GC.vertex_hash(region["new"][k])
    assert any("limit" in p for p in GC.body_region_problems(pin, cand, region))


def test_a_move_just_inside_the_limit_passes_and_just_beyond_it_fails():
    for per_axis, ok in ((0.0575, True), (0.0585, False)):                  # 99.6 mm and 101.3 mm
        pin, cand, region = _docs()
        region["new"] = [[c - per_axis for c in o] for o in region["old"]]
        for k, i in enumerate(region["indices"]):
            cand["pos"][i] = GC.vertex_hash(region["new"][k])
        probs = GC.body_region_problems(pin, cand, region)
        assert (not any("limit" in p for p in probs)) == ok


def test_a_region_covering_much_of_the_body_fails():
    pin, cand, region = _docs()
    region["indices"] = list(range(10, 30))
    region["old"] = [list(_xyz(i)) for i in region["indices"]]
    region["new"] = [[c - 0.001 for c in o] for o in region["old"]]
    for k, i in enumerate(region["indices"]):
        cand["pos"][i] = GC.vertex_hash(region["new"][k])
    assert any("% of the body" in p for p in GC.body_region_problems(pin, cand, region))


def _digest(vertices="a"):
    return {"objects": {"Body": {"type": "MESH", "mesh": {"vertices": vertices, "topology": "t", "uv": "u", "weights": "w", "shape_keys": vertices, "faces": 1, "verts": 1, "vertex_groups": 1}}}, "hands_wrists": {"x": 1}, "materials": {}}


def test_protected_accepts_body_vertex_change_only_with_a_verified_region():
    pin_d, cand_d = _digest("a"), _digest("b")
    pin, cand, region = _docs()
    ok = GC.protected_problems(cand_d, pin_d, body_object="Body", body_pin_hashes=pin, body_region=region, body_candidate_hashes=cand)
    assert ok == []
    assert GC.protected_problems(cand_d, pin_d, body_object="Body")                      # no declaration: refused
    cand_d["objects"]["Body"]["mesh"]["topology"] = "changed"
    assert any("topology" in p for p in GC.protected_problems(cand_d, pin_d, body_object="Body", body_pin_hashes=pin, body_region=region, body_candidate_hashes=cand))
