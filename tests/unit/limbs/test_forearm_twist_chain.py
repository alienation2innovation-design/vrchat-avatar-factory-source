"""The forearm TWIST CHAIN (B10 step 2; recipe arm-mechanics 0.4.0).

  * the segment count is DERIVED -- cos(required / 2k) >= floor -- from the
    probe's required twist and the existing wrist-seam floor, never typed in;
  * the plan puts k - 1 rotation nodes under the elbow helper at stations
    i/k of the rig's own forearm, source weight 1 and GLOBAL weight i/k (a
    single source's weight cannot fraction the rotation: measured at
    verify-c493fe6c, tests/unit/limbs/test_chain_global_weight.py); k = 1 is
    the old plan exactly;
  * the chain split is piecewise-linear by station, keeps every total, and
    at k = 1 is the old split byte for byte;
  * a k-chain on a tube reaches the analytic LBS bound cos(tau / 2k), the
    same bound E2's counterfactual (factory.limbs.lbs_attrib) uses;
  * NEGATIVES: a zero global weight, a fraction on the source weight, a
    missing node and a node on the LowerArm are
    refused by the plan check, the helper gate and the oracle's builder; the
    oracle fails a node driven wrong, and an NLERP runtime at k = 3.

Numpy only. The Blender stage is NOT run here
(tests/unit/limbs/test_twist_transfer_synthetic.py is marked blender); the
slerp premise is verified only by the Unity Play-Mode run.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from factory import recipes
from factory.limbs import helperevidence as HE
from factory.limbs import helpergate as G
from factory.limbs import lbs_attrib as LA
from factory.limbs import mechfixtures as F
from factory.limbs import mechoracle as O
from factory.limbs import mechruntime as M
from factory.limbs import twist as T

REPO = Path(__file__).resolve().parents[3]
RECIPE = json.loads((REPO / "contracts/recipes/arm-mechanics.json").read_text(encoding="utf-8"))
REQ = RECIPE["runtime_requirements"]["helpers"]
CHAIN = REQ["chain"]
POSES = [F.pose(n) for n in ("rest.play", "forearm_twist_+4", "forearm_twist_+30", "forearm_twist_+60",
                             "forearm_twist_-60", "forearm_twist_+90", "combined_bend90_twist60_dev20",
                             "elbow_bend_90", "reach_forward_twist60")]


def synthetic_heads():
    """The bone heads of tests/blender_fixtures/synthetic_biped_rig.py (that
    script imports bpy), recomputed with its own formulas: 1.15 m, facing +Y,
    left at -X, 45 deg A-pose, 12 deg bind elbow."""
    heads = {}
    drop, bend = np.radians(45), np.radians(12)
    for side, s in (("Left", -1.0), ("Right", 1.0)):
        sh = np.array([s * 0.03, 0.0, 0.90])
        ua = np.array([s * 0.10, 0.0, 0.90])
        el = ua + np.array([s * np.cos(drop), 0.0, -np.sin(drop)]) * 0.17
        fdir = np.array([s * np.cos(drop + bend), np.sin(bend) * 0.5, -np.sin(drop + bend)])
        wr = el + fdir / np.linalg.norm(fdir) * 0.19
        heads.update({side + "Shoulder": sh, side + "UpperArm": ua, side + "LowerArm": el, side + "Hand": wr})
    return heads


# ------------------------------------------------------------------ derivation
def test_one_segment_suffices_for_a_small_twist():
    assert T.derive_forearm_segments(30.0, 0.85) == 1          # cos(15) = 0.966
    assert T.derive_forearm_segments(0.0, 0.85) == 1


def test_plus_minus_ninety_at_the_wrist_seam_floor_needs_two():
    assert T.derive_forearm_segments(90.0, 0.85) == 2          # cos(45) = .707 < .85 <= cos(22.5) = .924


def test_the_derivation_is_monotone():
    ks = [T.derive_forearm_segments(t, 0.85) for t in range(0, 360, 5)]
    assert ks == sorted(ks) and ks[0] == 1 and ks[-1] > 2
    floors = [T.derive_forearm_segments(90.0, f) for f in np.linspace(0.5, 0.99, 50)]
    assert floors == sorted(floors)
    for k, t in zip(ks, range(0, 360, 5)):                      # smallest k meeting the bound
        assert math.cos(math.radians(t) / (2 * k)) >= 0.85
        assert k == 1 or math.cos(math.radians(t) / (2 * (k - 1))) < 0.85


@pytest.mark.parametrize("twist,floor", [(90.0, 0.0), (90.0, 1.0), (360.0, 0.85), (-1.0, 0.85), (350.0, 0.9999)])
def test_impossible_inputs_refuse(twist, floor):
    with pytest.raises(T.TwistPlanError):
        T.derive_forearm_segments(twist, floor)


def test_the_inputs_come_from_their_cited_sources():
    # the floor: the recipe's file:line citation, read back
    path, lineno = CHAIN["floor_source"].rsplit(":", 1)
    line = (REPO / path).read_text(encoding="utf-8").splitlines()[int(lineno) - 1]
    assert line.startswith("SEAM_GIRTH_MIN_RATIO = ") and float(line.split("=")[1].split("#")[0]) == \
        T.WRIST_SEAM_GIRTH_FLOOR
    assert "floor_source" in T.WRIST_SEAM_GIRTH_FLOOR_SOURCE and CHAIN["floor_source"] in CHAIN["segments_rule"]
    # the twist: the probe's angle steps, whose table the recipe cites by line
    path, lineno = CHAIN["required_twist_source"].rsplit(":", 1)
    assert (REPO / path).read_text(encoding="utf-8").splitlines()[int(lineno) - 1].startswith("ANGLE_STEPS = (")
    deg, steps = T.required_forearm_twist_deg()
    assert deg == 90.0 and {"angle.pronate_90", "angle.supinate_90"} <= set(steps)
    d = T.forearm_chain_derivation()
    assert (d["segments"], d["derived_segments"], d["mode"]) == (2, 2, "auto")
    assert d["bound_at_segments"] == pytest.approx(math.cos(math.radians(22.5)))
    assert d["bound_at_one_fewer"] == pytest.approx(math.sqrt(0.5))
    assert "handprobe.py:75" in d["required_twist_source"] and "SEAM_GIRTH_MIN_RATIO" in d["girth_floor_source"]
    e = T.forearm_chain_derivation(segments=4)
    assert (e["segments"], e["derived_segments"], e["mode"]) == (4, 2, "explicit")
    with pytest.raises(T.TwistPlanError):
        T.required_forearm_twist_deg([("angle.elbow_90", (("Forearm Stretch", "elbow_flexion_deg", 90.0),))])


# ------------------------------------------------------------------ plan geometry
@pytest.mark.parametrize("k", [2, 3, 4])
def test_the_nodes_sit_on_the_synthetic_rigs_own_forearm(k):
    h = synthetic_heads()
    for side in ("Left", "Right"):
        p = T.plan(h, side, forearm_segments=k, derivation={"segments": k})
        L, H = h[side + "LowerArm"], h[side + "Hand"]
        names = T.chain_names(side, k)
        assert p["chain"]["nodes"] == names and p["chain"]["segments"] == k
        decl = {c["bone"]: c for c in p["constraints"]}
        for i, n in enumerate(names, start=1):
            b = p["bones"][n]
            assert np.allclose(b["head"], L + (H - L) * i / k, atol=1e-12)
            assert b["parent"] == "Z%sLowerArmTwist" % side and b["deform"] is True
            assert np.allclose(np.array(b["tail"]) - b["head"], (H - L) * T.HELPER_LENGTH_FRACTION / k)
            assert {kk: decl[n][kk] for kk in ("kind", "source", "weight", "global_weight", "axes", "local")} == {
                "kind": "rotation", "source": side + "LowerArm", "weight": 1.0, "global_weight": i / k,
                "axes": "xyz", "local": False}
            # sorts after every humanoid name (the importer sorts siblings)
            assert sorted([n, side + "LowerArm", side + "Hand"])[-1] == n
        assert T.chain_problems(p) == []
        # the existing helpers are exactly where they were
        base = T.plan(h, side)
        for b in base["bones"]:
            assert p["bones"][b] == base["bones"][b]


def test_k_one_is_the_old_plan_byte_for_byte():
    h = synthetic_heads()
    for side in ("Left", "Right"):
        old = T.plan(h, side)
        assert json.dumps(T.plan(h, side, forearm_segments=1), sort_keys=True) == json.dumps(old, sort_keys=True)
        assert "chain" not in old and T.chain_names(side, 1) == []


def test_the_manifest_schema_bounds_the_chain():
    with pytest.raises(T.TwistPlanError):
        T.plan(synthetic_heads(), "Left", forearm_segments=T.MAX_FOREARM_SEGMENTS + 1)
    with pytest.raises(T.TwistPlanError):
        T.plan(synthetic_heads(), "Left", forearm_segments=0)
    assert 2 + 2 * (T.MAX_FOREARM_SEGMENTS - 1) <= 16


def test_declarations_carry_only_manifest_schema_fields():
    schema = json.loads((REPO / "schema/avatar-build-manifest-0.1.0.schema.json").read_text(encoding="utf-8"))

    def find(o):
        if isinstance(o, dict):
            if "helper_constraints" in o.get("properties", {}):
                return o["properties"]["helper_constraints"]
            for v in o.values():
                r = find(v)
                if r:
                    return r
        return None
    allowed = set(find(schema)["items"]["properties"])
    p = T.plan(synthetic_heads(), "Left", forearm_segments=3)
    for c in p["constraints"]:
        assert set(c) <= allowed, set(c) - allowed


# ------------------------------------------------------------------ split
def test_the_chain_split_is_piecewise_linear_by_station_and_keeps_totals():
    rng = np.random.default_rng(7)
    w = rng.uniform(0.0, 1.0, 400)
    t = rng.uniform(-0.2, 1.2, 400)
    for k in (2, 3, 5):
        cols = T.split_chain(w, t, k)
        assert len(cols) == k + 1
        assert np.max(np.abs(np.sum(cols, axis=0) - w)) <= 1e-15
        assert all(np.all(c >= 0.0) for c in cols)
        tc = np.clip(t, 0, 1)
        for m, c in enumerate(cols):                               # the hat function of frame m
            hat = np.clip(1.0 - np.abs(tc * k - m), 0.0, 1.0)
            assert np.allclose(c, w * hat, atol=1e-15)
        # at a node's own station it carries the whole weight
        for m in range(k + 1):
            at = T.split_chain(np.array([0.6]), np.array([m / k]), k)
            assert at[m][0] == pytest.approx(0.6) and sum(float(c[0]) for j, c in enumerate(at) if j != m) \
                == pytest.approx(0.0)


def test_k_one_split_is_the_old_split_byte_for_byte():
    rng = np.random.default_rng(3)
    w, t = rng.uniform(0, 1, 257), rng.uniform(0, 1, 257)
    old_h, old_b = T.split(w, t)
    new_h, new_b = T.split_chain(w, t, 1)
    assert new_h.tobytes() == old_h.tobytes() and new_b.tobytes() == old_b.tobytes()


def test_the_split_is_e2s_counterfactual_distribution():
    """lbs_attrib.chain_weights (the B10 step 2 prediction) and the production
    split distribute the same mass the same way."""
    rng = np.random.default_rng(11)
    n = 300
    mass, t = rng.uniform(0, 1, n), rng.uniform(0, 1, n)
    h0, l0 = T.split(mass, t)

    class Skin:
        cols = ["ZLeftLowerArmTwist", "LeftLowerArm", "LeftHand"]
        W = np.c_[h0, l0, 1.0 - mass]

        def col(self, name):
            return self.W[:, self.cols.index(name)]
    for k in (2, 4):
        W, nodes = LA.chain_weights(Skin(), "Left", t, k)
        cols = T.split_chain(mass, t, k)
        assert np.allclose(np.array(cols), nodes, atol=1e-12)
        assert np.allclose(W[:, 2], 1.0 - mass)                   # the other group untouched


# ------------------------------------------------------------------ the LBS bound
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_a_k_chain_on_a_tube_reaches_cos_tau_over_2k(k):
    tau = 90.0
    t = np.linspace(0.0, 1.0, 801)
    cols = np.array(T.split_chain(np.ones_like(t), t, k)).T
    thetas = [tau * j / k for j in range(k + 1)]                 # node j carries j/k of the twist
    ret = LA.ring_bound(cols, thetas)
    assert ret.min() == pytest.approx(math.cos(math.radians(tau) / (2 * k)), abs=1e-9)
    # the same, by actually skinning a tube: rings about the axis, each frame
    # rotated about it by its fraction, blended by the plan's weights
    axis = np.array([0.3, -0.2, 0.93])
    axis /= np.linalg.norm(axis)
    e1 = np.cross(axis, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    R = [LA.axis_angle(axis, th) for th in thetas]
    worst = 1.0
    for ti, row in zip(t[::20], cols[::20]):
        ph = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = 0.03 * (np.outer(np.cos(ph), e1) + np.outer(np.sin(ph), e2)) + ti * 0.2 * axis
        posed = sum(wj * (ring @ Rj.T) for wj, Rj in zip(row, R))
        radial = posed - np.outer(posed @ axis, axis)
        worst = min(worst, float(np.linalg.norm(radial, axis=1).mean()) / 0.03)
    assert worst == pytest.approx(math.cos(math.radians(tau) / (2 * k)), abs=1e-9)
    # and the E2 table's two-segment row: .921-.947 measured, bound .924
    if k == 2:
        assert 0.92 < worst < 0.93


# ------------------------------------------------------------------ negatives: the plan check
def _plan(k=3):
    return T.plan(synthetic_heads(), "Left", forearm_segments=k)


def test_a_zero_global_weight_node_is_refused_by_the_plan_check():
    p = _plan()
    next(c for c in p["constraints"] if c["bone"] == "ZLeftLowerArmTwist1")["global_weight"] = 0.0
    assert any("ZLeftLowerArmTwist1" in x and "global_weight 0.0" in x for x in T.chain_problems(p))
    p = _plan()
    del next(c for c in p["constraints"] if c["bone"] == "ZLeftLowerArmTwist1")["global_weight"]
    assert any("ZLeftLowerArmTwist1" in x and "global_weight None" in x for x in T.chain_problems(p))


def test_a_fraction_on_the_source_weight_is_refused_by_the_plan_check():
    p = _plan()
    c = next(c for c in p["constraints"] if c["bone"] == "ZLeftLowerArmTwist1")
    c["weight"] = 1 / 3
    assert any("ZLeftLowerArmTwist1" in x and "source weight" in x and "verify-c493fe6c" in x
               for x in T.chain_problems(p))


def test_a_missing_node_is_refused_by_the_plan_check():
    p = _plan()
    del p["bones"]["ZLeftLowerArmTwist2"]
    assert any("ZLeftLowerArmTwist2" in x and "missing" in x for x in T.chain_problems(p))
    p = _plan()
    p["constraints"] = [c for c in p["constraints"] if c["bone"] != "ZLeftLowerArmTwist1"]
    assert any("dead bone" in x for x in T.chain_problems(p))


def test_a_node_on_the_lowerarm_is_refused_by_the_plan_check():
    p = _plan()
    p["bones"]["ZLeftLowerArmTwist1"]["parent"] = "LeftLowerArm"
    assert any("parented to 'LeftLowerArm'" in x for x in T.chain_problems(p))


# ------------------------------------------------------------------ the helper gate
def _block(k, overrides=None):
    return F.chain_constraint_rows(F.helper_constraint_rows(), k, overrides=overrides)


def _runtime(block, **over):
    out = []
    for r in block["helpers"]:
        x = {"bone": r["bone"], "driver_moved_deg": 90.0, "helper_moved_deg": 45.0, "influence_mm": 5.0,
             "reset_deg": 0.0, "reset_mm": 0.0, "design_error_deg": 0.01, "design_error_at": "x"}
        x.update(over.get(r["bone"], {}))
        out.append(x)
    return out


def test_the_gate_proves_a_complete_running_chain():
    b = _block(3)
    assert G.refusals(REQ, b, _runtime(b), chain_segments={"Left": 3, "Right": 3}) == []


def test_the_gate_refuses_an_unknown_segment_count():
    b = _block(2)
    r = G.refusals(REQ, b, _runtime(b), chain_segments=None)
    assert r and all("UNMEASURED" in x for x in r)


def test_the_gate_refuses_a_full_global_weight_and_a_source_weight_fraction():
    """A reported global_weight of 1 follows the LowerArm fully; a source
    weight other than 1 is a fraction the runtime normalises away (the
    bridge reports a declared weight <= 0 as 1, so 0.0 never arrives)."""
    b = _block(2, {"ZLeftLowerArmTwist1": {"global_weight": 1.0}})
    r = G.refusals(REQ, b, _runtime(b), chain_segments={"Left": 2, "Right": 2})
    assert any("ZLeftLowerArmTwist1" in x and "global_weight 1.0" in x for x in r)
    b = _block(2, {"ZLeftLowerArmTwist1": {"weight": 0.5}})
    r = G.refusals(REQ, b, _runtime(b), chain_segments={"Left": 2, "Right": 2})
    assert any("ZLeftLowerArmTwist1" in x and "source weight 0.5" in x for x in r)


def test_the_gate_refuses_a_missing_node():
    b = _block(3, {"ZRightLowerArmTwist2": {"_drop": True}})
    r = G.refusals(REQ, b, _runtime(b), chain_segments={"Left": 3, "Right": 3})
    assert any("ZRightLowerArmTwist2" in x and "not declared" in x for x in r)
    # and a rig that declared a 2-chain where its derivation said 3
    b = _block(2)
    r = G.refusals(REQ, b, _runtime(b), chain_segments={"Left": 3, "Right": 3})
    assert any("ZLeftLowerArmTwist2" in x and "not declared" in x for x in r)
    assert any("weight" in x for x in r)                       # 1/2 is not 1/3


def test_the_gate_refuses_a_node_parented_to_the_lowerarm():
    b = _block(2)
    row = next(r for r in b["helpers"] if r["bone"] == "ZLeftLowerArmTwist1")
    row["target_path"] = row["target_path"].replace("/ZLeftLowerArmTwist/ZLeftLowerArmTwist1",
                                                    "/ZLeftLowerArmTwist1")
    assert row["target_path"].endswith("/LeftLowerArm/ZLeftLowerArmTwist1")
    r = G.refusals(REQ, b, _runtime(b), chain_segments={"Left": 2, "Right": 2})
    assert any("ZLeftLowerArmTwist1" in x and "elbow helper" in x for x in r)


def test_the_gate_refuses_an_undriven_or_unmeasured_node():
    b = _block(2)
    r = G.refusals(REQ, b, _runtime(b, ZLeftLowerArmTwist1={"helper_moved_deg": 0.0}),
                   chain_segments={"Left": 2, "Right": 2})
    assert any("DISCONNECTED DRIVER" in x and "ZLeftLowerArmTwist1" in x for x in r)
    rt = [x for x in _runtime(b) if x["bone"] != "ZRightLowerArmTwist1"]
    r = G.refusals(REQ, b, rt, chain_segments={"Left": 2, "Right": 2})
    assert any("ZRightLowerArmTwist1" in x and "UNMEASURED" in x for x in r)


# ------------------------------------------------------------------ the oracle's builder and the oracle
def _decl(doc, block):
    return M.declarations_from_constraints(block, REQ, doc, subject_sha256=F.SUBJECT_SHA256,
                                           spec_sha256=F.SPEC_SHA256)


@pytest.mark.parametrize("k", [2, 3])
def test_a_correct_chain_passes_the_oracle_with_the_expected_fraction(k):
    doc = F.build_dump(POSES, helpers=("forearm",), chain_k=k)
    decl, bad, _ = _decl(doc, _block(k))
    assert bad == []
    nodes = [d for d in decl["helpers"] if d["strength_relation"] == "chain_fraction"]
    assert len(nodes) == 2 * (k - 1)
    for d in nodes:
        i = d["chain_index"]
        assert (d["carrier"], d["driven"], d["parent_helper"]) == (
            d["side"] + "UpperArm", d["side"] + "LowerArm", "Z%sLowerArmTwist" % d["side"])
        assert d["signed_gain"] == pytest.approx(i / k) == d["constraint_strength"]
    r = O.evaluate(doc, decl, F.SPEC)
    assert r["verdict"] == "PASS", [h["reasons"] for h in r["helpers"]]
    by = {h["bone"]: h for h in r["helpers"]}
    p90 = next(p for p in by["ZLeftLowerArmTwist1"]["poses"] if p["sweep"] == "forearm_twist_+90")
    assert p90["actual_response_deg"] == pytest.approx(p90["driver_twist_deg"] / k, abs=1e-3)


@pytest.mark.parametrize("mutation", ["full", "disconnected"])
def test_a_node_driven_wrong_fails_the_oracle(mutation):
    doc = F.build_dump(POSES, helpers=("forearm",), chain_k=2, chain_mutation=mutation)
    decl, bad, _ = _decl(doc, _block(2))
    assert bad == []
    r = O.evaluate(doc, decl, F.SPEC)
    by = {h["bone"]: h for h in r["helpers"]}
    assert by["ZLeftLowerArmTwist"]["verdict"] == "PASS"            # the helper is not blamed
    assert by["ZLeftLowerArmTwist1"]["verdict"] == "FAIL"
    assert "RESIDUAL" in [x["code"] for x in by["ZLeftLowerArmTwist1"]["reasons"]]


def test_the_slerp_assumption_is_what_the_oracle_and_the_design_check_test():
    """An NLERP runtime is indistinguishable at k = 2 (w = 1/2) and fails at
    k = 3: the Play-Mode run is what settles the blend law."""
    doc2 = F.build_dump(POSES, helpers=("forearm",), chain_k=2, chain_mutation="nlerp")
    assert O.evaluate(doc2, _decl(doc2, _block(2))[0], F.SPEC)["verdict"] == "PASS"
    doc3 = F.build_dump(POSES, helpers=("forearm",), chain_k=3, chain_mutation="nlerp")
    assert O.evaluate(doc3, _decl(doc3, _block(3))[0], F.SPEC)["verdict"] == "FAIL"
    decls = [HE.declaration(r) for r in _block(3)["helpers"]]
    clean = {r["bone"]: r for r in HE.records_from_transforms(F.build_dump(POSES, helpers=("forearm",), chain_k=3),
                                                              decls)}
    nl = {r["bone"]: r for r in HE.records_from_transforms(doc3, decls)}
    assert clean["ZLeftLowerArmTwist1"]["design_error_deg"] < 1e-3
    assert clean["ZLeftLowerArmTwist1"]["driver_moved_deg"] > 80.0            # the LowerArm against the helper
    assert clean["ZLeftLowerArmTwist1"]["helper_moved_deg"] == pytest.approx(30.0, abs=0.01)
    assert nl["ZLeftLowerArmTwist1"]["design_error_deg"] > 0.5


def test_the_builder_refuses_a_node_parented_to_the_lowerarm():
    doc = F.build_dump(POSES, helpers=("forearm",), chain_k=2,
                       chain_parents={"ZLeftLowerArmTwist1": "LeftLowerArm"})
    decl, bad, _ = _decl(doc, _block(2))
    assert "CHAIN_TOPOLOGY" in [x["code"] for x in bad]
    assert "ZLeftLowerArmTwist1" not in {d["bone"] for d in decl["helpers"]}


def test_the_builder_refuses_wrong_weights_and_a_gap():
    doc = F.build_dump(POSES, helpers=("forearm",), chain_k=3)
    _, bad, _ = _decl(doc, _block(3, {"ZLeftLowerArmTwist1": {"weight": 1 / 3}}))    # a source-weight fraction
    assert "HELPER_WEIGHT" in [x["code"] for x in bad]
    _, bad, _ = _decl(doc, _block(3, {"ZLeftLowerArmTwist1": {"global_weight": 0.0}}))
    assert "CHAIN_GLOBAL_WEIGHT" in [x["code"] for x in bad]
    _, bad, _ = _decl(doc, _block(3, {"ZLeftLowerArmTwist1": {"global_weight": 1.0}}))
    assert "CHAIN_GLOBAL_WEIGHT" in [x["code"] for x in bad]
    _, bad, _ = _decl(doc, _block(3, {"ZLeftLowerArmTwist1": {"global_weight": 2 / 3}}))  # node 2's fraction
    assert "CHAIN_WEIGHT" in [x["code"] for x in bad]
    _, bad, _ = _decl(doc, _block(3, {"ZLeftLowerArmTwist1": {"_drop": True}}))
    assert "CHAIN_INCOMPLETE" in [x["code"] for x in bad]


def test_the_oracle_refuses_an_inconsistent_chain_declaration():
    doc = F.build_dump(POSES, helpers=("forearm",), chain_k=2)
    decl, _, _ = _decl(doc, _block(2))
    for d in decl["helpers"]:
        if d["bone"] == "ZLeftLowerArmTwist1":
            d["parent_helper"] = "LeftLowerArm"
    by = {h["bone"]: h for h in O.evaluate(doc, decl, F.SPEC)["helpers"]}
    assert by["ZLeftLowerArmTwist1"]["verdict"] == "FAIL"
    assert [x["code"] for x in by["ZLeftLowerArmTwist1"]["reasons"]] == ["DECLARATION_INCONSISTENT"]


def test_a_rig_without_a_chain_is_unchanged_for_the_builder():
    doc = F.build_dump(POSES, helpers=("forearm",))
    decl, bad, _ = _decl(doc, F.helper_constraint_rows())
    assert bad == [] and [d["strength_relation"] for d in decl["helpers"]] == ["aim_cancel", "aim_cancel"]


# ------------------------------------------------------------------ the recipe
def test_the_recipe_names_the_chain_and_keeps_its_thresholds():
    doc = recipes.load(REPO, "contracts/recipes/arm-mechanics.json")
    assert doc["version"] == "1.0.0"
    assert "GLOBAL weight" in CHAIN["weight_rule"]
    assert REQ["thresholds"] == {"driver_moved_deg": 5.0, "helper_moved_min_deg": 1.0, "influence_min_mm": 0.5,
                                 "reset_max_deg": 0.5, "reset_max_mm": 0.5, "helper_design_error_max_deg": 1.0}
    assert CHAIN["required"] is True and CHAIN["kind"] == "rotation"
    assert G.chain_node_name(CHAIN, "Left", 1) == T.chain_names("Left", 2)[0]
    assert "Play-Mode" in CHAIN["verification"] and "10-calibration-package-b.md" in CHAIN["evidence"]
    assert "cos(required_twist / (2k))" in CHAIN["segments_rule"]
