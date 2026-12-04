"""TRANSFER: the arm twist method runs on a SYNTHETIC second avatar with its
own dimensions, facing and names, and nothing of Lord Z leaks in.

The real stage (`blender_scripts/authoring/limb/twist_helpers.py`) is run
through the same leased, attested launcher production uses
(`tools.af.lord_z_replay.run_cli_stage`), on a rig built by
`tests/blender_fixtures/synthetic_biped_rig.py`: 1.15 m, facing +Y with its
left at -X (Lord Z faces -Y), a 45 deg A-pose with a 12 deg bind elbow, mesh
`SynthFigure`, no garments. The helpers must land on ITS joints, the up
objects on ITS hinge and medial side, the derived forearm twist chain
(recipe 0.4.0) at ITS mid-forearm, its skin split, its rest surface
unchanged; the report must carry no Lord Z name, lineage, candidate hash or
measurement; and the recipe's helper gate must refuse it until its own
runtime evidence exists.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from factory.limbs import helpergate as G
from factory.limbs import twist as T

pytestmark = pytest.mark.blender
REPO = Path(__file__).resolve().parents[3]
LORD_Z_TOKENS = ("Beeruz", "lord-z", "lord_z", "Zyvrax", "365a8304", "b328e382", "ForearmCuff")


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    from tools.lb_retopo import blender_exe
    d = tmp_path_factory.mktemp("synthetic-biped")
    blend = d / "synthetic.blend"
    proc = subprocess.run([str(blender_exe()), "-b", "--factory-startup", "--python",
                           str(REPO / "tests/blender_fixtures/synthetic_biped_rig.py"), "--", "--out", str(blend)],
                          capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0 and "SYNTH_OK" in proc.stdout, proc.stdout[-2000:] + proc.stderr[-2000:]
    return d, blend


@pytest.fixture(scope="module")
def stage(synthetic):
    from tools.af import lord_z_replay as RR
    d, blend = synthetic
    out = d / "t1"
    res = RR.run_cli_stage(REPO / "blender_scripts/authoring/limb/twist_helpers.py",
                           ["--subject", str(blend), "--out", str(out), "--mesh", "SynthFigure"],
                           out_dir=out, stage="t1_twist_helpers", run_id="synthetic-transfer",
                           source_path=None, timeout=900, repo_root=REPO)
    rep = json.loads((out / "twist_helpers.json").read_text(encoding="utf-8"))
    return res, rep


def test_the_stage_runs_attested_on_the_synthetic_rig(stage):
    res, rep = stage
    assert res["returncode"] == 0 and res["transaction_attestation"] == "PASS", res
    assert rep["verdict"] == "ADDED", rep["refusals"]
    # recipe arm-mechanics 0.4.0: the forearm helper + its hinge up-object per side, the DERIVED forearm
    # twist chain (k = 2 for +-90 deg at the 0.85 wrist-seam floor: one node per side), and NO upper-arm
    # helper unless explicitly requested (it is superseded; the upper arm uses Unity's native twist)
    fc = rep["forearm_chain"]
    assert (fc["mode"], fc["derived_segments"], fc["applied_segments"]) == ("auto", 2, 2)
    assert fc["required_twist_deg"] == 90.0 and fc["girth_floor"] == T.WRIST_SEAM_GIRTH_FLOOR
    assert sorted(rep["bones_added"]) == sorted(
        ["Z%sLowerArmTwist%s" % (s, u) for s in ("Left", "Right") for u in ("", "Up")]
        + [n for s in ("Left", "Right") for n in T.chain_names(s, 2)])
    assert rep["superseded_segments"] == []
    assert max(rep["proofs"]["rest_evaluated_max_delta_m"].values()) <= 1e-6
    assert rep["proofs"]["existing_bones_moved"] == []
    assert all(rep["proofs"]["coordinates_shapekeys_uvs_materials_unchanged"].values())


def test_the_chain_nodes_sit_at_mid_forearm_under_the_helper_and_are_declared(stage):
    _res, rep = stage
    for side in ("Left", "Right"):
        p = rep["plans"][side]
        seg = p["segments"]["Z%sLowerArmTwist" % side]
        (node,) = T.chain_names(side, 2)
        b = p["bones"][node]
        assert b["parent"] == "Z%sLowerArmTwist" % side and b["deform"] is True
        assert np.allclose(b["head"], (np.array(seg["from"]) + seg["to"]) / 2.0, atol=1e-9)
        d = {h["bone"]: h for h in rep["helper_constraints"]}[node]
        # the fraction is the GLOBAL weight; the single source is weight 1
        # (a source weight cannot fraction it: measured at verify-c493fe6c)
        assert (d["kind"], d["source"], d["weight"], d["global_weight"], d["axes"], d["local"]) == (
            "rotation", side + "LowerArm", 1.0, 0.5, "xyz", False)
        assert p["chain"]["derivation"]["segments"] == 2


def test_helpers_sit_on_its_own_joints_and_facing(stage):
    _res, rep = stage
    p = rep["plans"]["Left"]
    fore = p["bones"]["ZLeftLowerArmTwist"]
    seg = p["segments"]
    assert np.allclose(fore["head"], seg["ZLeftLowerArmTwist"]["from"])           # its elbow
    assert np.array(fore["head"])[0] < 0            # the synthetic avatar's left is -X
    lateral = np.array(p["measured"]["lateral"])
    assert lateral[0] < -0.99                       # MEASURED, not Lord Z's +X
    assert 0.16 < p["measured"]["upper_len"] < 0.18 and 0.18 < p["measured"]["fore_len"] < 0.20


def test_its_skin_was_split_and_nothing_of_lord_z_leaked(stage):
    _res, rep = stage
    w = rep["weights"]["SynthFigure"]["vertices_per_group"]
    assert w["ZLeftLowerArmTwist"] > 0 and w["ZRightLowerArmTwist"] > 0
    assert w["ZLeftLowerArmTwist1"] > 0 and w["ZRightLowerArmTwist1"] > 0      # the chain split
    assert not any("UpperArmTwist" in g for g in w)
    assert rep["weights"]["SynthFigure"]["total_drift"] <= 1e-6
    text = json.dumps(rep)
    leaked = [t for t in LORD_Z_TOKENS if t in text]
    assert not leaked, leaked


def test_the_recipe_gate_refuses_until_its_own_runtime_evidence_exists(stage):
    _res, rep = stage
    recipe = json.loads((REPO / "contracts/recipes/arm-mechanics.json").read_text(encoding="utf-8"))
    req = recipe["runtime_requirements"]["helpers"]
    declared = {h["bone"] for h in rep["helper_constraints"]}
    assert set(G.required_helpers(req)) <= declared            # the stage declares what the recipe needs
    kinds = {h["bone"]: h["kind"] for h in rep["helper_constraints"]}
    rows = []
    for h in rep["helper_constraints"]:
        row = {"bone": h["bone"], "kind": h["kind"], "ok": True, "is_active": True, "locked": True}
        if h["kind"] == "rotation":             # as the bridge's rotation path reports a chain node
            side = "Left" if h["bone"].startswith("ZLeft") else "Right"
            row.update({"source": h["source"], "weight": h["weight"], "global_weight": h["global_weight"],
                        "axes": h["axes"], "solve_in_local_space": h["local"],
                        "target_path": "Armature/%sLowerArm/Z%sLowerArmTwist/%s" % (side, side, h["bone"])})
        rows.append(row)
    assert sorted(set(kinds.values())) == ["aim", "rotation"]
    block = {"declared": len(declared), "added": len(declared), "helpers": rows}
    k = rep["forearm_chain"]["applied_segments"]
    r = G.refusals(req, block, runtime=[], chain_segments={"Left": k, "Right": k})
    assert r and all("UNMEASURED" in x for x in r)             # no Unity run yet: never proven
