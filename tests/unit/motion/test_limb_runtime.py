"""limb-runtime-1: the hand plan carries the LIMB steps and the limb surface,
acceptance refuses a run that did not sweep them or record the runtime
surface, and the runtime-mesh reader FINDS the bake frame instead of
assuming one.

Why: every limb gate so far judged the solver's linear blend. What a wearer
sees is Unity's own skinned bake, and when that bake was tried as a surface
it was ~100x wrong both ways because the import scale sits on the armature
parent (docs/r14/evidence/replay-r1/pinch-frame-false-green.json). The probe
now records both bakes and every matrix; the reader must prove which one is
the world skin at rest before any pose figure is read.
"""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

import pytest

from factory.motion import handprobe as H
from factory.motion import runtimemesh as RM

REPO = Path(__file__).resolve().parents[3]
PROBE_CS = REPO / "unity" / "bridge" / "MotionProbe.cs"
FBX = "f" * 64
FRAME = {"thumb_pad_to_distal_head_mm": 9.0, "partner_pad_to_distal_head_mm": 11.0}
CHAIN = {"chain_cross_check": {"edge_triangle_crossings": 0, "thumb_chain_to_partner_chain_mm": 1.2}}


def _manifest():
    m = json.loads((REPO / "manifests" / "lord-z-replay-r1.json").read_text(encoding="utf-8"))
    m["rig"]["anatomy_contract"] = "contracts/anatomy/lord-z.json"
    return m


@pytest.fixture
def plan():
    return H.hand_plan(REPO, _manifest())


# --- the plan --------------------------------------------------------------

def test_the_plan_carries_the_limb_steps_and_surface(plan):
    names = [s["sweep"] for s in plan["limb_steps"]]
    assert names[:3] == ["elbow_30+twist_-1", "elbow_30+twist_0", "elbow_30+twist_+1"]
    assert names[-3:] == ["wrist.flex+elbow_90", "hand.fist+elbow_90", "arm.overhead+elbow_90"]
    assert len(names) == 4 * 3 + 3
    limb = plan["limb"]
    assert "LeftUpperArm" in limb["humanoid_slots"] and "RightIndexDistal" in limb["humanoid_slots"]
    # the plan carries EXACTLY what the manifest declares: nothing invented,
    # nothing dropped (the verify chain rewrites the lineage manifest with the
    # candidate's own helpers, so the list is read, never hard-coded)
    declared = [h["bone"] for h in (_manifest().get("rig") or {}).get("helper_constraints") or []
                if h.get("kind") in ("rotation", "aim")]
    assert [h["bone"] for h in limb["helpers"]] == declared
    assert limb["arm_chains"]["Left"]["declared"] and limb["arm_chains"]["Right"]["declared"]
    assert limb["elbow_fraction_basis"]["assumed"] is True


def test_limb_step_muscles_are_a_list_of_exact_names_never_a_dict(plan):
    """JsonUtility cannot deserialise a dictionary (Manifest.cs, human_bones)."""
    for st in plan["limb_steps"]:
        assert isinstance(st["muscles"], list) and st["muscles"]
        for m in st["muscles"]:
            assert set(m) == {"name", "value"}
            assert re.match(r"^(Left|Right) ", m["name"])
    e30 = next(s for s in plan["limb_steps"] if s["sweep"] == "elbow_30+twist_+1")
    assert {"name": "Left Forearm Stretch", "value": -0.375} in e30["muscles"]
    assert {"name": "Right Forearm Twist In-Out", "value": 1.0} in e30["muscles"]
    assert e30["beyond_unit_range"] is False
    e120 = next(s for s in plan["limb_steps"] if s["sweep"] == "elbow_120+twist_0")
    assert e120["beyond_unit_range"] is True     # emitted as-is, flagged, measured


def test_the_fist_at_the_elbow_drives_every_planned_digit(plan):
    fist = next(s for s in plan["limb_steps"] if s["sweep"] == "hand.fist+elbow_90")
    names = {m["name"] for m in fist["muscles"]}
    for hand in plan["hands"]:
        for d in hand["digits"]:
            for n in (1, 2, 3):
                assert "%s %s %d Stretched" % (hand["side"], d["name"], n) in names
    assert "Left Forearm Stretch" in names and "Right Forearm Stretch" in names


def test_helpers_come_from_the_manifest_when_declared():
    m = _manifest()
    m["rig"]["helper_constraints"] = [
        {"bone": "LeftElbowSupport", "kind": "rotation", "source": "LeftLowerArm", "weight": 0.6,
         "axes": "xyz", "local": False},
        {"bone": "LeftThing", "kind": "position", "source": "LeftHand"},       # not a rotation: not read
    ]
    plan = H.hand_plan(REPO, m)
    assert plan["limb"]["helpers"] == [{"bone": "LeftElbowSupport", "source": "LeftLowerArm", "weight": 0.6,
                                        "axes": "xyz", "local": False}]


def test_the_probe_version_moved_with_the_plan_writer():
    code = PROBE_CS.read_text(encoding="utf-8")
    assert H.PROBE_VERSION == "2026-09-29.twist-helpers-3"
    assert re.search(r'const string ProbeVersion = "%s"' % re.escape(H.PROBE_VERSION), code)
    assert "LimbSweepSteps(plan.limb_steps)" in code
    assert "BeginRuntimeMesh(root, animator, plan);" in code
    assert code.count("RecordRuntimeMesh(new JsonObj()") == 2      # every sweep step, every refined start
    # limb-runtime-2: every rest-matrix case, in both dumps, from a fresh label each
    assert code.count("RecordRuntimeMesh(RestCaseLabel(") == 1
    assert code.count("RecordPoseTransforms(RestCaseLabel(") == 1


# --- acceptance ------------------------------------------------------------

def _report(plan, sha="a" * 64):
    """A report that passes every clause (the shape test_hand_probe_plan uses)."""
    keys = ["%s.%s" % (h["side"], d["name"]) for h in plan["hands"] for d in h["digits"]]
    names = sorted({d["name"] for h in plan["hands"] for d in h["digits"]})
    fist = {k: {"curl_deg": 90.0, "complete": True, "joint_deg": "30,30,30", "distal_head": "0.10,0.20,0.30"}
            for k in keys}
    opened = {k: {"curl_deg": 20.0, "complete": True, "joint_deg": "7,7,6", "distal_head": "0.10,0.24,0.33"}
              for k in keys}
    poses = [{"sweep": "hand.fist", "digits_driven": list(names), "digits": fist},
             {"sweep": "hand.open", "digits_driven": list(names), "digits": opened}]
    for n in names:
        poses.append({"sweep": "hand.curl." + n, "digits_driven": [n],
                      "digits": {k: {"curl_deg": (90.0 if k.endswith("." + n) else 0.0), "complete": True}
                                 for k in keys}})
    for st in plan["limb_steps"]:
        poses.append({"sweep": st["sweep"], "muscles_driven": len(st["muscles"]), "digits_driven": [],
                      "digits": copy.deepcopy(fist)})
    side = {"validated": True, "best": dict(FRAME, **CHAIN, gap_mm=1.2, penetration_mm=0.4, start=0),
            "refined_starts": [dict(FRAME, **CHAIN, gap_mm=1.2, penetration_mm=0.4, start=0)],
            "rest": dict(FRAME, gap_mm=60.0, penetration_mm=0.0)}
    return {"schema": "af-unity-motion/1", "result": "PASS", "errors": [],
            "probe_version": H.PROBE_VERSION,
            "binding": {"hand_plan": {"sha256": sha}, "model_assets": [{"sha256": FBX}]},
            "digit_mapping": {"required_unmapped": [], "unexpected_mapped": []},
            "sweep": {"poses": poses},
            "runtime_mesh": {"recorded": True, "pose_count": len(poses), "renderer_count": 1},
            "pinch": {"sides": {h["side"]: copy.deepcopy(side) for h in plan["hands"]}}}


def test_a_complete_report_with_limb_steps_is_accepted(plan):
    v = H.evaluate(_report(plan), plan, "a" * 64, {"fbx_sha256": FBX})
    assert v["acceptance"] == "ACCEPTED", v["failures"]
    assert "limb steps swept and the runtime surface recorded" in v["checked"]


def test_a_missing_limb_step_is_rejected(plan):
    r = _report(plan)
    r["sweep"]["poses"] = [p for p in r["sweep"]["poses"] if p["sweep"] != "elbow_90+twist_0"]
    v = H.evaluate(r, plan, "a" * 64, {"fbx_sha256": FBX})
    assert v["acceptance"] == "REJECTED"
    assert any("limb step elbow_90+twist_0 is absent" in f for f in v["failures"])


def test_a_limb_step_that_drove_fewer_muscles_than_planned_is_rejected(plan):
    r = _report(plan)
    next(p for p in r["sweep"]["poses"] if p["sweep"] == "arm.overhead+elbow_90")["muscles_driven"] = 1
    v = H.evaluate(r, plan, "a" * 64, {"fbx_sha256": FBX})
    assert any("arm.overhead+elbow_90 drove 1 muscles, planned 4" in f for f in v["failures"])


@pytest.mark.parametrize("runtime_mesh,needle", [
    (None, "no runtime_mesh in the report"),
    ({"recorded": False, "reason": "no limb-dominated skinned vertices were found"}, "not recorded"),
    ({"recorded": True, "pose_count": 3}, "holds 3 poses"),
])
def test_a_run_without_the_runtime_surface_is_rejected(plan, runtime_mesh, needle):
    r = _report(plan)
    if runtime_mesh is None:
        r.pop("runtime_mesh")
    else:
        r["runtime_mesh"] = runtime_mesh
    v = H.evaluate(r, plan, "a" * 64, {"fbx_sha256": FBX})
    assert v["acceptance"] == "REJECTED" and any(needle in f for f in v["failures"]), v["failures"]


# --- the reader ------------------------------------------------------------

SCALE = 100.0
T = (0.0, 1.0, 0.0)


def _world(p):
    """The armature parent: a quarter turn about z, scale 100, then T."""
    x, y, z = p
    return (-SCALE * y + T[0], SCALE * x + T[1], SCALE * z + T[2])


def _mat_world():
    # column-major, m[row + 4 col]: col0 = (0, s, 0, 0), col1 = (-s, 0, 0, 0), col2 = (0, 0, s, 0)
    s = SCALE
    return ",".join(repr(float(v)) for v in [0, s, 0, 0, -s, 0, 0, 0, 0, 0, s, 0, T[0], T[1], T[2], 1])


def _mat_diag(scale, t):
    return ",".join(repr(float(v)) for v in [scale, 0, 0, 0, 0, scale, 0, 0, 0, 0, scale, 0, t[0], t[1], t[2], 1])


def _flat(ps):
    return [c for p in ps for c in p]


def _dump(with_shape=True):
    """A one-renderer dump in the false-green shape: the mesh is in
    centimetre-ish units, the import scale and orientation live on the
    armature parent, the renderer's own scale is 1, and only bake_unscaled
    through the PARENT's matrix is the world skin. bake_scaled is a decoy."""
    local = [(0.001, 0.002, 0.003), (0.004, 0.0, -0.002), (-0.003, 0.005, 0.001), (0.002, -0.001, 0.0)]
    world = [_world(p) for p in local]
    mats = {"renderer_local_to_world": _mat_diag(1.0, (0, 0, 0)),
            "renderer_lossy_scale": [1.0, 1.0, 1.0],
            "root_local_to_world": _mat_diag(1.0, (0, 0, 0)),
            "root_bone_local_to_world": _mat_diag(SCALE, (T[0], T[1] + 0.5, T[2])),
            "scaled_ancestors": [{"path": "Armature", "local_to_world": _mat_world()}]}
    row = {"path": "Body", "bake_scaled": _flat(local), "bake_unscaled": _flat(local),
           "control_lbs": _flat(world), "matrices": mats, "blendshapes": []}
    delta = [(0.001, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.002, 0.0), (0.0, 0.0, 0.0)]
    world_delta = [(-SCALE * dy, SCALE * dx, SCALE * dz) for dx, dy, dz in delta]
    ctl = {"measured": True, "shape": "vrc.v_aa", "driven_weight": 100.0, "frame_weight": 100.0,
           "zero": {"bake_scaled": _flat(local), "bake_unscaled": _flat(local)},
           "one": {"bake_scaled": _flat(local),
                   "bake_unscaled": _flat([(x + dx, y + dy, z + dz)
                                           for (x, y, z), (dx, dy, dz) in zip(local, delta)])},
           "shape_delta_mesh_space": _flat(delta),
           "shape_delta_world_lbs": _flat(world_delta)}
    # the posed control moves 10 mm in world x; the posed bake, through the
    # frame, moves 12 mm (a -0.00012 step in mesh y is +0.012 in world x)
    posed_control = [(x + 0.010, y, z) for x, y, z in world]
    posed_bake = [(x, y - 0.00012, z) for x, y, z in local]
    return {"schema": RM.SCHEMA, "probe_version": H.PROBE_VERSION,
            "renderers": [{"path": "Body", "blendshape_control": ctl if with_shape
                           else {"measured": False, "reason": "the mesh has no blend shape"}}],
            "rest": {"source": "rest", "renderers": [row]},
            "poses": [{"source": "sweep", "sweep": "arm.forward",
                       "renderers": [dict(row, control_lbs=_flat(posed_control),
                                          bake_unscaled=_flat(posed_bake))]}]}


def test_the_reader_finds_the_frame_that_reproduces_the_control_and_names_it():
    f = RM.fit_frame(_dump()["rest"]["renderers"][0])
    assert f["status"] == "FOUND"
    assert f["frame"]["bake"] == "bake_unscaled"
    assert f["frame"]["transform"] == "scaled_ancestor:Armature"
    assert f["frame"]["max_mm"] <= RM.FIT_MM
    # the decoys are on the list, with their residuals, not hidden
    tried = {(r["bake"], r["transform"]): r["max_mm"] for r in f["tried"]}
    assert tried[("bake_scaled", "renderer_local_to_world")] > 100.0
    assert tried[("bake_unscaled", "root_bone_local_to_world")] > 100.0


def test_a_frame_nothing_reproduces_is_unmeasured_not_guessed():
    d = _dump()
    d["rest"]["renderers"][0]["matrices"]["scaled_ancestors"] = []
    f = RM.fit_frame(d["rest"]["renderers"][0])
    assert f["status"] == "UNMEASURED" and f["frame"] is None
    assert "no recorded transform reproduces" in f["why"]
    # the rotation-free similarity fit is on the list and did NOT reach 0.01 mm
    assert any(r["transform"].startswith("similarity_fit") and r["max_mm"] > RM.FIT_MM for r in f["tried"])
    c = RM.compare(d)
    assert all(r["status"] == "UNMEASURED" for p in c["poses"] for r in p["renderers"])
    assert c["worst_runtime_vs_control_mm"] is None
    assert RM.blendshape_check(d)["Body"]["status"] == "UNMEASURED"


def test_the_comparison_reports_the_runtime_surface_against_the_control_per_pose():
    c = RM.compare(_dump())
    rest, forward = c["poses"]
    assert rest["renderers"][0]["status"] == "MEASURED" and rest["renderers"][0]["max_mm"] <= RM.FIT_MM
    # Unity's surface moved 12 mm where the solver moved 10: a 2 mm runtime-vs-control figure
    assert forward["renderers"][0]["transform"] == "scaled_ancestor:Armature"
    assert math.isclose(forward["renderers"][0]["max_mm"], 2.0, abs_tol=1e-3), forward
    assert c["worst_runtime_vs_control_mm"] == forward["renderers"][0]["max_mm"]


def test_the_blendshape_control_passes_through_the_fitted_frame_and_fails_through_a_wrong_one():
    ok = RM.blendshape_check(_dump())["Body"]
    assert ok["status"] == "PASS" and ok["shape"] == "vrc.v_aa" and ok["shape_max_mm"] > 1.0
    d = _dump()
    # a probe whose world delta disagreed with its bake by the parent's scale
    d["renderers"][0]["blendshape_control"]["shape_delta_world_lbs"] = \
        d["renderers"][0]["blendshape_control"]["shape_delta_mesh_space"]
    assert RM.blendshape_check(d)["Body"]["status"] == "FAIL"
    assert RM.blendshape_check(_dump(with_shape=False))["Body"]["status"] == "NOT_MEASURED"


def test_a_dump_of_another_schema_is_refused(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema": "af-unity-pose-transforms/1"}), encoding="utf-8")
    with pytest.raises(RM.RuntimeMeshError):
        RM.load(p)
