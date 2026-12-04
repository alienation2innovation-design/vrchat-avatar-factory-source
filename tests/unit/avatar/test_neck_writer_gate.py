"""The neck-shoulders profile of the writer launch gate (rev 1 order R4): diagnostic launch on a PENDING torso candidate only with the A1 pin; production launch keeps the full dependency rule."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from factory.avatar import neck_launch as NL
from factory.avatar import neck_region as N
from factory.avatar import writer_gate as G

SRC = "a" * 64


REAL_REFERENCE_PROBLEMS = G.reference_problems


@pytest.fixture(autouse=True)
def _reference_admission_is_tested_elsewhere(monkeypatch):
    """The region's reference package and the recipe the launch will run (writer_gate.reference_problems, added 2026-11-15) are exercised in tests/unit/qa/test_region_form.py
    and in one test below; the tests in this file are about the launch gate's other checks."""
    monkeypatch.setattr(G, "reference_problems", lambda *a, **k: [])
DAG = {"milestone": "AF-R15", "lineage_id": "lord-z-full-rebuild-v1", "mission_state": "ACTIVE", "mission_status": {"active_subset": "lord-z-full-rebuild-v1"},
       "nodes": [{"task_id": "r15-neck-shoulders"}, {"task_id": "r15-torso-back-pelvis"}]}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _export(path, z=1.266):
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    V, F = [], []
    for r, zz in enumerate((z - 0.05, z)):
        V += [[0.1 * np.cos(t), 0.1 * np.sin(t), zz] for t in th]
    for k in range(48):
        a, b, c, d = k, (k + 1) % 48, 48 + (k + 1) % 48, 48 + k
        F += [[a, b, c], [a, c, d]]
    np.savez(path, V=np.array(V), F=np.array(F, np.int32).ravel(), F_len=np.full(len(F), 3, np.int32))


@pytest.fixture
def world(tmp_path):
    root = tmp_path
    (root / "contracts/components/lord-z/packages").mkdir(parents=True)
    torso_sha = "b" * 64
    (root / NL.TORSO_PACKAGE_REL).write_text(json.dumps({"status": "PENDING_GARY_VISUAL_APPROVAL", "is_frozen_pin": False, "visual_decision_event_id": None, "candidate": {"sha256": torso_sha}}), "utf-8")
    export = root / "delivered.npz"
    _export(export)
    ring, _ids = N.input_ring_from_export(export, plane_z=1.266)
    pin = {"candidate_sha256": torso_sha, "export_path": str(export), "export_sha256": sha(export), "ring_sha256": N.ring_sha256(ring), "ring_vertices": len(ring)}
    params = root / "params.json"
    params.write_text(json.dumps({"schema": NL.SCHEMA, "source_sha256": SRC, "parameters": {"upper_girdle_z_m": 1.266, "shoulder_planes": [], "head_plane": {}, "ring_offsets_m": {}, "armpit_web_constraint": {},
                                                                                     "allocation": {}, "input_ring_pin": pin}}), "utf-8")
    region = root / "region.npz"
    np.savez(region, V=np.zeros((3, 3)), F=np.array([0, 1, 2]), F_len=np.array([3]))
    receipt = root / "receipt.json"
    receipt.write_text(json.dumps({"declaration": "SOURCE_SURFACE_RETOPOLOGY", "source": {"sha256": SRC}, "source_parameters": {"path": str(params), "sha256": sha(params)},
                                   "source_region": {"path": str(region), "sha256": sha(region)}, "correspondence": {"derived_vertices": 100, "max_mm": 0.01},
                                   "constructed_zones": {"rings": ["input", "head", "shoulder-left", "shoulder-right"]}}), "utf-8")
    glb = root / "master.glb"
    glb.write_bytes(b"x")
    pipe = {"tasks": [{"task_id": "r15-torso-back-pelvis", "depends_on": [], "evidence": NL.TORSO_PACKAGE_REL},
                      {"task_id": "r15-neck-shoulders", "depends_on": ["r15-torso-back-pelvis"], "evidence": "contracts/components/lord-z/packages/neck-shoulders.json"}]}
    launch = {"profile": "neck-shoulders", "task_id": "r15-neck-shoulders", "source_sha256": SRC, "sources": [{"role": "neck_master", "path": str(glb), "sha256": SRC}],
              "metrics": {}, "derivation": {"declaration": "SOURCE_SURFACE_RETOPOLOGY", "receipt_path": str(receipt), "receipt_sha256": sha(receipt)}, "input_pin": pin, "input_pin_plane_z": 1.266,
              "diagnostic": True, "label": "DIAGNOSTIC", "diagnostic_problems": ["recorded, not refused"]}
    return root, launch, pipe, {NL.TORSO_PACKAGE_REL, "contracts/components/lord-z/packages/neck-shoulders.json"}, torso_sha


def probs(world, **over):
    root, launch, pipe, tracked, _t = world
    launch = {**launch, **over}
    glb = str(root / "master.glb")
    fsha = lambda p: SRC if str(p) == glb else (sha(p) if Path(p).is_file() else None)       # the master is declared by its resolved sha; every other file is hashed for real
    return G.launch_problems(root, launch, dag=DAG, pipeline=pipe, tracked=tracked, file_sha=fsha, authority_resolver=lambda *_a, **_k: {"glb_sha256": SRC, "glb_path": "x"})


def test_diagnostic_launch_on_a_pending_torso_with_a_valid_pin_is_admitted(world):
    assert probs(world) == []


def test_production_launch_keeps_the_frozen_neighbour_rule(world):
    p = probs(world, diagnostic=False, label=None)
    assert any("r15-torso-back-pelvis" in x and "not satisfied" in x for x in p)


def test_a_torso_rebuilt_after_the_pin_invalidates_the_launch(world):
    root, *_rest = world
    (root / NL.TORSO_PACKAGE_REL).write_text(json.dumps({"status": "PENDING_GARY_VISUAL_APPROVAL", "is_frozen_pin": False, "visual_decision_event_id": None, "candidate": {"sha256": "c" * 64}}), "utf-8")
    assert any("re-read" in x for x in probs(world))


def test_wrong_source_missing_derivation_and_wrong_label_are_refused(world):
    root, launch, *_ = world
    assert any("neck_master" in x for x in probs(world, sources=[{"role": "neck_master", "path": launch["sources"][0]["path"], "sha256": "0" * 64}]))
    assert any("no derivation declared" in x for x in probs(world, derivation=None))
    assert any("diagnostic launch must use" in x for x in probs(world, label="CANDIDATE"))
    assert any("record the metric problems" in x for x in probs(world, diagnostic_problems=None))


def test_a_receipt_whose_correspondence_exceeds_the_tolerance_is_refused(world):
    root, launch, *_ = world
    receipt = Path(launch["derivation"]["receipt_path"])
    r = json.loads(receipt.read_text("utf-8"))
    r["correspondence"]["max_mm"] = 0.4
    receipt.write_text(json.dumps(r), "utf-8")
    assert any("correspondence" in x for x in probs(world, derivation={**launch["derivation"], "receipt_sha256": sha(receipt)}))


def _fill_hold(root, decision="ACCEPT", quote="keep it as sculpted"):
    from factory.chronicle.writer import Chronicle
    Chronicle(root, "lord-z").append("decided", actor_type="gary", status="REPORTED", user_quote=quote, evidence_path="chat", hold_id=NL.HOLD_ID, decision=decision,
                                     headline="source asymmetry", logical_key="test:hold:" + decision + quote[:5])


def test_the_source_asymmetry_hold_keeps_production_builds_refused_until_gary_quotes_a_decision(world):
    root = world[0]
    assert NL.hold_entry(root)["status"] == "OPEN"
    assert any(NL.HOLD_ID in x for x in probs(world, diagnostic=False, label=None))                 # production: refused (the torso rule refuses it too; the hold is its own reason)
    assert not any(NL.HOLD_ID in x for x in probs(world))                                           # diagnostic: the hold does not block
    _fill_hold(root, "MAYBE")
    assert NL.hold_entry(root)["status"] == "OPEN"                                                  # only SYMMETRIZE or ACCEPT counts
    _fill_hold(root, "ACCEPT", "keep it as sculpted")
    e = NL.hold_entry(root)
    assert e["status"] == "FILLED" and e["decision"] == "ACCEPT"
    assert not any(NL.HOLD_ID in x for x in probs(world, diagnostic=False, label=None))
