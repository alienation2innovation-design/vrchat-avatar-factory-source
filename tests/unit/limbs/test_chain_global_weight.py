"""The forearm twist chain's fraction is the constraint's GLOBAL weight.

MEASURED (Unity Play Mode, builds/_work/lord-z-replay-r1/verify-c493fe6c;
excerpt tests/fixtures/limbs/c493fe6c with provenance): the chain node
`Z<Side>LowerArmTwist1`, a kind-"rotation" VRCRotationConstraint with ONE
source (<Side>LowerArm) at Weight 0.5 and GlobalWeight 1, followed the
LowerArm COMPLETELY -- node-vs-LowerArm 0.00 deg, node-vs-helper the full
twist. VRC constraints normalise source weights, so a single source's weight
cannot fraction the rotation; the fraction now lives on `global_weight`,
which blends between the node's unconstrained rotation (riding the elbow
helper: swing without twist) and the fully constrained one (the LowerArm's).

These are NEGATIVE regressions first: the declaration that produced the
measured failure is refused everywhere it is read (plan check, helper gate,
oracle builder, design-conformance evidence), a global weight outside
(0, 1) is refused by the schema and the gate, and the real rows FAIL both the
oracle and the conformance check once the intended fraction is declared.
The slerp blend law itself is still the Lead's Play-Mode question.

Numpy only; no Blender, no Unity.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from factory.avatar import manifest as manifest_mod
from factory.limbs import helperevidence as HE
from factory.limbs import helpergate as G
from factory.limbs import mechfixtures as F
from factory.limbs import mechoracle as O
from factory.limbs import mechruntime as M
from factory.limbs import twist as T

from tests.unit.limbs.test_forearm_twist_chain import POSES, synthetic_heads

REPO = Path(__file__).resolve().parents[3]
FIX = REPO / "tests" / "fixtures" / "limbs" / "c493fe6c"
BRIDGE = REPO / "unity" / "bridge"
RECIPE = json.loads((REPO / "contracts/recipes/arm-mechanics.json").read_text(encoding="utf-8"))
REQ = RECIPE["runtime_requirements"]["helpers"]
K2 = {"Left": 2, "Right": 2}
MEASURED = "verify-c493fe6c"
SUBJECT = "c" * 64


def _j(name):
    return json.loads((FIX / name).read_text(encoding="utf-8"))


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


# ------------------------------------------------------------------ the real evidence, pinned
def test_the_excerpt_is_what_its_provenance_says():
    prov = _j("provenance.json")
    assert set(prov["files"]) == {"pose-transforms-excerpt.json", "assemble-helper-constraints.json"}
    for name, rec in prov["files"].items():
        assert hashlib.sha256((FIX / name).read_bytes()).hexdigest() == rec["excerpt_sha256"], name
        assert rec["source"].startswith("builds/_work/lord-z-replay-r1/verify-c493fe6c/unity-parity/")
        assert len(rec["source_sha256"]) == 64
        assert b"\r\n" not in (FIX / name).read_bytes()


def test_the_real_node_followed_the_lowerarm_completely():
    """The measurement itself, from the committed rows: the node moved with
    its LowerArm (under a tenth of a degree) and the full ~90 deg against
    the elbow helper it hangs from, at angle.pronate_90."""
    doc = _j("pose-transforms-excerpt.json")
    ix = {b["name"]: i for i, b in enumerate(doc["bones"])}
    rest = next(p for p in doc["poses"] if p["source"] == "rest")["transforms"]
    pro = next(p for p in doc["poses"] if p.get("sweep") == "angle.pronate_90")["transforms"]

    def moved(a, b):          # b's motion relative to a since rest, degrees
        rel = lambda T_: HE._qmul(HE._qinv(HE._q(T_[ix[a]])), HE._q(T_[ix[b]]))     # noqa: E731
        return HE._qangle((1.0, 0.0, 0.0, 0.0), HE._qmul(HE._qinv(rel(rest)), rel(pro)))
    for side in ("Left", "Right"):
        node = "Z%sLowerArmTwist1" % side
        assert moved(side + "LowerArm", node) < 0.2
        assert 89.5 < moved("Z%sLowerArmTwist" % side, node) < 90.5
    rows = {r["bone"]: r for r in _j("assemble-helper-constraints.json")["helper_constraints"]["helpers"]}
    assert rows["ZLeftLowerArmTwist1"]["weight"] == 0.5 and "global_weight" not in rows["ZLeftLowerArmTwist1"]


# ------------------------------------------------------------------ (a) weight 0.5, no global_weight
def test_a_node_declared_at_weight_half_without_global_weight_is_refused_by_the_plan_check():
    p = T.plan(synthetic_heads(), "Left", forearm_segments=2)
    c = next(c for c in p["constraints"] if c["bone"] == "ZLeftLowerArmTwist1")
    c["weight"] = 0.5
    del c["global_weight"]
    bad = [x for x in T.chain_problems(p) if "ZLeftLowerArmTwist1" in x]
    assert any("source weight 0.5" in x and MEASURED in x for x in bad)
    assert any("global_weight None" in x for x in bad)


def test_the_real_c493fe6c_declaration_is_refused_by_the_gate_with_the_measured_reason():
    blk = _j("assemble-helper-constraints.json")["helper_constraints"]
    r = G.refusals(REQ, blk, _runtime(blk), chain_segments=K2)
    for side in ("Left", "Right"):
        node = "Z%sLowerArmTwist1" % side
        mine = [x for x in r if x.startswith(node + ":")]
        assert any("source weight 0.5" in x and MEASURED in x and "normalised" in x for x in mine), mine
        assert any("no global_weight reported" in x and MEASURED in x for x in mine), mine
    # and nothing about the aim helpers
    assert not [x for x in r if x.startswith("ZLeftLowerArmTwist:") or x.startswith("ZRightLowerArmTwist:")]


def test_the_real_c493fe6c_declaration_is_refused_by_the_oracle_builder():
    doc = _j("pose-transforms-excerpt.json")
    blk = _j("assemble-helper-constraints.json")["helper_constraints"]
    decl, bad, _ = M.declarations_from_constraints(blk, REQ, doc, subject_sha256=SUBJECT, spec_sha256="0" * 64)
    codes = [(x["code"], x["detail"].split(":")[0]) for x in bad]
    for side in ("Left", "Right"):
        assert ("HELPER_WEIGHT", "Z%sLowerArmTwist1" % side) in codes
        assert ("CHAIN_GLOBAL_WEIGHT", "Z%sLowerArmTwist1" % side) in codes
    assert all(MEASURED in x["detail"] for x in bad)
    assert [d["strength_relation"] for d in decl["helpers"]] == ["aim_cancel", "aim_cancel"]


def test_the_real_c493fe6c_declaration_has_no_design_model_in_the_evidence():
    """helperevidence will not model a fraction the runtime never ran: the
    old 45.16 deg 'design error' compared the rows with a weight-0.5 blend
    no constraint was asked for."""
    doc = _j("pose-transforms-excerpt.json")
    blk = _j("assemble-helper-constraints.json")["helper_constraints"]
    recs = {r["bone"]: r for r in HE.records_from_transforms(doc, [HE.declaration(r) for r in blk["helpers"]])}
    for side in ("Left", "Right"):
        n = recs["Z%sLowerArmTwist1" % side]
        assert n["design_error_deg"] is None and MEASURED in n["design_error_refused"]
        assert recs["Z%sLowerArmTwist" % side]["design_error_deg"] < 0.01          # the helpers still conform
    r = G._runtime_refusals("ZLeftLowerArmTwist1", dict(recs["ZLeftLowerArmTwist1"], influence_mm=5.0, reset_deg=0.0,
                                                        reset_mm=0.0), REQ["thresholds"])
    assert any("design conformance UNMEASURED" in x and MEASURED in x for x in r)


# ------------------------------------------------------------------ (b) global_weight out of range
def _manifest(helpers):
    slots = ["Hips", "Spine", "Chest", "Neck", "Head"]
    for side in ("Left", "Right"):
        slots += [side + s for s in ("Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg", "LowerLeg", "Foot")]
    return {"manifest_version": "0.1.0", "avatar": {"id": "synthetic-biped", "name": "Synthetic Biped"},
            "unity": {"project": "builds/_unity/p"},
            "rig": {"animation_type": "Humanoid", "human_bones": [{"human": s, "bone": s} for s in slots],
                    "helper_constraints": helpers}}


def _load(tmp_path, helpers):
    (tmp_path / "schema").mkdir(exist_ok=True)
    (tmp_path / "schema" / manifest_mod.SCHEMA_FILE).write_bytes(
        (REPO / "schema" / manifest_mod.SCHEMA_FILE).read_bytes())
    (tmp_path / "manifests").mkdir(exist_ok=True)
    path = tmp_path / "manifests" / "synthetic-biped.json"
    path.write_text(json.dumps(_manifest(helpers)), encoding="utf-8")
    (tmp_path / "builds/_unity/p/Assets").mkdir(parents=True, exist_ok=True)
    return manifest_mod.load(path, tmp_path)


def _plan_rows():
    h = synthetic_heads()
    return [c for side in ("Left", "Right") for c in T.plan(h, side, forearm_segments=3)["constraints"]
            if c["kind"] == "rotation"]


def test_the_schema_accepts_the_planned_chain_declarations(tmp_path):
    rows = _plan_rows()
    data = _load(tmp_path, rows)
    got = {h["bone"]: h for h in data["rig"]["helper_constraints"]}
    assert got["ZLeftLowerArmTwist1"]["global_weight"] == pytest.approx(1 / 3)
    assert got["ZRightLowerArmTwist2"]["weight"] == 1.0


@pytest.mark.parametrize("gw", [0, 0.0, 1.5, -1, "0.5"])
def test_the_schema_refuses_a_global_weight_outside_zero_one(tmp_path, gw):
    rows = _plan_rows()
    rows[0] = dict(rows[0], global_weight=gw)
    with pytest.raises(manifest_mod.ManifestError) as err:
        _load(tmp_path, rows)
    assert any("global_weight" in p for p in err.value.problems), err.value.problems


def test_the_schema_refuses_a_global_weight_on_an_aim(tmp_path):
    aim = {"bone": "ZLeftLowerArmTwist", "kind": "aim", "source": "LeftHand", "up_object": "ZLeftLowerArmTwistUp",
           "weight": 1.0, "global_weight": 0.5}
    with pytest.raises(manifest_mod.ManifestError):
        _load(tmp_path, [aim])


@pytest.mark.parametrize("gw", [0.0, 1.5, 1.0, -0.5, None, True])
def test_the_gate_refuses_a_global_weight_outside_zero_one(gw):
    over = {"global_weight": gw}
    b = _block(2, {"ZLeftLowerArmTwist1": over})
    if gw is None:
        del next(r for r in b["helpers"] if r["bone"] == "ZLeftLowerArmTwist1")["global_weight"]
    r = G.refusals(REQ, b, _runtime(b), chain_segments=K2)
    assert any(x.startswith("ZLeftLowerArmTwist1:") and "global_weight" in x for x in r), r
    assert not any(x.startswith("ZRightLowerArmTwist1:") for x in r)
    doc = F.build_dump(POSES, helpers=("forearm",), chain_k=2)
    _, bad, _ = M.declarations_from_constraints(b, REQ, doc, subject_sha256=F.SUBJECT_SHA256,
                                                spec_sha256=F.SPEC_SHA256)
    assert "CHAIN_GLOBAL_WEIGHT" in [x["code"] for x in bad]


def test_the_gate_proves_a_correct_global_weight_chain():
    for k in (2, 3):
        b = _block(k)
        assert G.refusals(REQ, b, _runtime(b), chain_segments={"Left": k, "Right": k}) == []


# ------------------------------------------------------------------ (c) the node that follows fully FAILS
def _records(doc, block):
    return {r["bone"]: r for r in HE.records_from_transforms(doc, [HE.declaration(r) for r in block["helpers"]])}


def test_a_synthetic_node_following_the_lowerarm_fully_fails_the_evidence_and_the_oracle():
    b = _block(2)
    full = F.build_dump(POSES, helpers=("forearm",), chain_k=2, chain_mutation="full")
    rec = _records(full, b)["ZLeftLowerArmTwist1"]
    assert rec["global_weight"] == 0.5 and rec["design_fraction"] == 0.5
    assert rec["design_error_deg"] == pytest.approx(45.0, abs=0.5)
    r = G._runtime_refusals("ZLeftLowerArmTwist1", dict(rec, influence_mm=5.0, reset_deg=0.0, reset_mm=0.0),
                            REQ["thresholds"])
    assert any("departs" in x and "design" in x for x in r)
    decl, bad, _ = M.declarations_from_constraints(b, REQ, full, subject_sha256=F.SUBJECT_SHA256,
                                                   spec_sha256=F.SPEC_SHA256)
    assert bad == []
    by = {h["bone"]: h for h in O.evaluate(full, decl, F.SPEC)["helpers"]}
    assert by["ZLeftLowerArmTwist1"]["verdict"] == "FAIL" and by["ZLeftLowerArmTwist"]["verdict"] == "PASS"


def test_a_synthetic_node_half_blended_passes_the_evidence_and_the_oracle():
    b = _block(2)
    good = F.build_dump(POSES, helpers=("forearm",), chain_k=2)
    rec = _records(good, b)["ZLeftLowerArmTwist1"]
    assert rec["design_error_deg"] < 1e-3 and rec["helper_moved_deg"] == pytest.approx(45.0, abs=0.01)
    assert G._runtime_refusals("ZLeftLowerArmTwist1", dict(rec, influence_mm=5.0, reset_deg=0.0, reset_mm=0.0),
                               REQ["thresholds"]) == []
    decl, bad, _ = M.declarations_from_constraints(b, REQ, good, subject_sha256=F.SUBJECT_SHA256,
                                                   spec_sha256=F.SPEC_SHA256)
    assert bad == [] and O.evaluate(good, decl, F.SPEC)["verdict"] == "PASS"


def test_evidence_refuses_a_chain_node_reported_at_global_weight_one():
    b = _block(2, {"ZLeftLowerArmTwist1": {"global_weight": 1.0}})
    full = F.build_dump(POSES, helpers=("forearm",), chain_k=2, chain_mutation="full")
    rec = _records(full, b)["ZLeftLowerArmTwist1"]
    assert rec["design_error_deg"] is None and "follows its source fully" in rec["design_error_refused"]


def _fixed_real_block():
    """The real rows as the corrected bridge would report the INTENDED
    declaration: source weight 1, global weight 1/2."""
    blk = copy.deepcopy(_j("assemble-helper-constraints.json")["helper_constraints"])
    for r in blk["helpers"]:
        if r["kind"] == "rotation":
            r.update(weight=1.0, global_weight=0.5)
    return blk


def test_the_real_rows_fail_conformance_at_the_intended_fraction():
    """What c493fe6c's nodes DID (follow the LowerArm) against what a
    global weight of 1/2 must do: ~45 deg from the slerp model, refused."""
    doc = _j("pose-transforms-excerpt.json")
    recs = _records(doc, _fixed_real_block())
    for side in ("Left", "Right"):
        n = recs["Z%sLowerArmTwist1" % side]
        assert n["design_error_deg"] == pytest.approx(45.04, abs=0.05) and n["design_error_at"] == "angle.pronate_90"
        r = G._runtime_refusals(n["bone"], dict(n, influence_mm=5.0, reset_deg=0.0, reset_mm=0.0), REQ["thresholds"])
        assert any("departs" in x for x in r)


def test_the_real_rows_fail_the_oracle_at_the_intended_fraction():
    doc = _j("pose-transforms-excerpt.json")
    decl, bad, _ = M.declarations_from_constraints(_fixed_real_block(), REQ, doc, subject_sha256=SUBJECT,
                                                   spec_sha256=O.spec_digest(F.SPEC))
    assert bad == []
    res = O.evaluate(doc, decl, F.SPEC, evidence_subject_sha256=SUBJECT)
    by = {h["bone"]: h for h in res["helpers"]}
    for side in ("Left", "Right"):
        assert by["Z%sLowerArmTwist" % side]["verdict"] == "PASS"
        node = by["Z%sLowerArmTwist1" % side]
        assert node["verdict"] == "FAIL" and "RESIDUAL" in [x["code"] for x in node["reasons"]]
        (p,) = node["poses"]
        assert abs(p["expected_response_deg"]) == pytest.approx(abs(p["driver_twist_deg"]) / 2.0, abs=1e-6)
        assert abs(p["actual_response_deg"]) == pytest.approx(abs(p["driver_twist_deg"]), abs=0.05)


# ------------------------------------------------------------------ (d) k = 1 is untouched
#: sha256 of json.dumps(plan(synthetic_heads(), side), sort_keys=True) computed
#: with factory/limbs/twist.py at e8eb3465, BEFORE the global-weight change
K1_GOLDEN = {"Left": "df01ebdffdbc654013bf359be39678af9c43d1e281074e23309c2e51d163e84c",
             "Right": "c321a5e342e5592407e6e480c264d38e90dc75f90d5df39dba8c66631b448d56"}


def test_k_one_is_byte_identical_to_the_plan_before_the_change():
    h = synthetic_heads()
    for side, want in K1_GOLDEN.items():
        for p in (T.plan(h, side), T.plan(h, side, forearm_segments=1)):
            assert hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest() == want
            assert not [c for c in p["constraints"] if "global_weight" in c]


def test_only_the_node_declarations_changed_at_k_two():
    p = T.plan(synthetic_heads(), "Left", forearm_segments=2)
    rot = [c for c in p["constraints"] if c["kind"] == "rotation"]
    assert [(c["bone"], c["weight"], c["global_weight"]) for c in rot] == [("ZLeftLowerArmTwist1", 1.0, 0.5)]
    assert all("global_weight" not in c for c in p["constraints"] if c["kind"] == "aim")


# ------------------------------------------------------------------ the bridge and the replay, as text
def test_the_bridge_sets_and_reports_the_global_weight_and_refuses_out_of_range():
    code = (BRIDGE / "HelperConstraints.cs").read_text(encoding="utf-8")
    rot = code[code.index("var target = all.FirstOrDefault(t => t.name == helper.bone);"):
               code.index("private static bool AddAimHelper")]
    assert "constraint.GlobalWeight = globalWeight;" in rot and "constraint.GlobalWeight = 1f;" not in rot
    assert "helper.global_weight != -1f" in rot
    assert "!(helper.global_weight > 0f && helper.global_weight <= 1f)" in rot
    assert "refused, never clamped" in rot and "Errors.Add(" in rot
    assert '.Set("global_weight", constraint.GlobalWeight)' in rot and '.Set("weight", ' in rot
    # set before activation, like every other setting
    assert rot.index("constraint.GlobalWeight = globalWeight;") < rot.index("constraint.ActivateConstraint();")
    # the aim path is untouched: still GlobalWeight 1
    aim = code[code.index("private static bool AddAimHelper"):code.index("private static JsonObj AimVecJson")]
    assert "constraint.GlobalWeight = 1f;" in aim and "global_weight" not in aim
    cls = (BRIDGE / "Manifest.cs").read_text(encoding="utf-8")
    cls = cls[cls.index("public class MHelperConstraint"):cls.index("public class MCorrectives")]
    assert "public float global_weight = -1f;" in cls


def test_the_influence_replay_measures_the_chain_nodes():
    from blender_scripts.qa import unity_pose_replay as R
    for n in ("ZLeftLowerArmTwist", "ZRightLowerArmTwist", "ZLeftLowerArmTwist1", "ZRightLowerArmTwist3",
              "ZLeftUpperArmTwist"):
        assert R.HELPER_BONE_RE.fullmatch(n), n
    for n in ("ZLeftLowerArmTwistUp", "LeftLowerArm", "ZLeftLowerArmTwist1Up", "XLeftLowerArmTwist1"):
        assert not R.HELPER_BONE_RE.fullmatch(n), n
    src = (REPO / "blender_scripts/qa/unity_pose_replay.py").read_text(encoding="utf-8")
    assert "HELPER_BONE_RE.fullmatch(b.name)" in src and 'b.name.endswith("Twist")' not in src
    # the output schema is kept: one row per helper, same keys
    assert '{"weighted_vertices": len(hv), "max_influence_mm": 0.0, "at": None, "per_pose": {}}' in src
    assert '"schema": "af-helper-influence/1"' in src
