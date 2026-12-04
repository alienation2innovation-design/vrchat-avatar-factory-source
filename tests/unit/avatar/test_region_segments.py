"""Part B region machinery (overnight order): limb marching and landmarks, plane cuts by seed, ring classification, input pins, and the region profile of the writer launch gate."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from factory.avatar import neck_region as N
from factory.avatar import region_launch as RL
from factory.avatar import region_pins as P
from factory.avatar import segment_region as S
from factory.avatar import writer_gate as G


REAL_REFERENCE_PROBLEMS = G.reference_problems


@pytest.fixture(autouse=True)
def _reference_admission_is_tested_elsewhere(monkeypatch):
    """The region's reference package and the recipe the launch will run (writer_gate.reference_problems, added 2026-11-15) are exercised in tests/unit/qa/test_region_form.py
    and in one test below; the tests in this file are about the launch gate's other checks."""
    monkeypatch.setattr(G, "reference_problems", lambda *a, **k: [])


def _limb(z0=0.0, z1=1.0, n=48, rows=100, radius=None):
    """A vertical tube whose radius follows `radius(z)`: thigh-like bulge, a knee waist, a calf bulge, an ankle waist, then a widening foot."""
    radius = radius or (lambda z: 0.10 + 0.04 * np.exp(-((z - 0.12) / 0.10) ** 2) - 0.045 * np.exp(-((z - 0.42) / 0.05) ** 2) + 0.05 * np.exp(-((z - 0.62) / 0.10) ** 2) - 0.05 * np.exp(-((z - 0.82) / 0.05) ** 2) + 0.07 * np.exp(-((z - 0.97) / 0.05) ** 2))
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    zs = np.linspace(z0, z1, rows + 1)
    V = np.array([[radius(z) * np.cos(t), radius(z) * np.sin(t), z] for z in zs for t in th])
    F = []
    for r in range(rows):
        for k in range(n):
            a, b, c, d = r * n + k, r * n + (k + 1) % n, (r + 1) * n + (k + 1) % n, (r + 1) * n + k
            F += [[a, b, c], [a, c, d]]
    return V, np.asarray(F, np.int64)


def test_march_and_landmarks_find_the_two_joint_waists_of_a_limb_profile():
    V, F = _limb()
    st = S.march_limb(V, F, [0, 0, 0.02], [0, 0, 1.0], step_m=0.01, max_steps=95)
    assert len(st) > 90
    lm = S.limb_landmarks(st, kind="leg", skip_m=0.04)
    zs = [s["centroid"][2] for s in st]
    assert abs(zs[lm["first_joint"]] - 0.42) < 0.03 and abs(zs[lm["second_joint"]] - 0.82) < 0.03            # knee and ankle waists, not the bulges
    c, n = S.station_plane(st, lm["first_joint"])
    assert abs(n[2]) > 0.99 and abs(c[2] - 0.42) < 0.03


def test_a_tube_has_no_joint_and_the_detector_says_so():
    V, F = _limb(radius=lambda z: 0.08)
    st = S.march_limb(V, F, [0, 0, 0.02], [0, 0, 1.0], step_m=0.01, max_steps=90)
    with pytest.raises(S.SegmentError):
        S.limb_landmarks(st, kind="leg")


def test_segment_cut_keeps_only_the_piece_that_holds_the_seed_and_cuts_exactly_on_the_planes():
    V1, F1 = _limb()
    V2, F2 = V1 + np.array([0.5, 0.0, 0.0]), F1 + len(V1)                             # a second, separate limb in the same mesh
    V, F = np.vstack([V1, V2]), np.vstack([F1, F2])
    out = S.segment_cut(V, F, [(np.array([0, 0, 0.30]), np.array([0, 0, -1.0])), (np.array([0, 0, 0.60]), np.array([0, 0, 1.0]))], seeds=[[0.1, 0, 0.45]])
    P_ = out["vertices"]
    assert P_[:, 0].max() < 0.3 and abs(P_[:, 2].min() - 0.30) < 1e-9 and abs(P_[:, 2].max() - 0.60) < 1e-9
    assert len(out["loops"]) == 2 and out["ledger"]["components_before_seed"] == 2 and out["ledger"]["components_kept"] == 1


def test_segment_cut_groups_never_intersects_the_half_spaces_of_two_sides():
    V1, F1 = _limb(z0=0.3, z1=0.7, rows=40)
    V2, F2 = V1 + np.array([0.5, 0.0, 0.0]), F1 + len(V1)
    V, F = np.vstack([V1, V2]), np.vstack([F1, F2])
    rings = [{"name": "a-left", "side": "left", "centre": np.array([0, 0, 0.4]), "normal": np.array([0, 0, -1.0])}, {"name": "b-left", "side": "left", "centre": np.array([0, 0, 0.6]), "normal": np.array([0, 0, 1.0])},
             {"name": "a-right", "side": "right", "centre": np.array([0.5, 0, 0.35]), "normal": np.array([0, 0, -1.0])}, {"name": "b-right", "side": "right", "centre": np.array([0.5, 0, 0.65]), "normal": np.array([0, 0, 1.0])}]
    out = S.segment_cut_groups(V, F, rings, {"left": [[0.1, 0, 0.5]], "right": [[0.6, 0, 0.5]]})
    assert len(out["loops"]) == 4 and out["ledger"]["components_kept"] == 2
    cls = S.make_classifier({r["name"]: r["centre"] for r in rings})
    named = cls([N.ring_report(out["vertices"], lp, name=str(i)) for i, lp in enumerate(out["loops"])])
    assert set(named) == {"a-left", "b-left", "a-right", "b-right", "unclassified"} and named["unclassified"] == []


def _export(tmp_path, name="ex.npz", z=0.5, shift=0.0):
    th = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    V = np.array([[0.1 * np.cos(t) + (shift if r == 1 else 0), 0.1 * np.sin(t), zz] for r, zz in enumerate((z - 0.05, z)) for t in th])
    F = []
    for k in range(40):
        F += [[k, (k + 1) % 40, 40 + (k + 1) % 40], [k, 40 + (k + 1) % 40, 40 + k]]
    p = tmp_path / name
    np.savez(p, V=V, F=np.array(F, np.int32).ravel(), F_len=np.full(len(F), 3, np.int32))
    return p, list(range(40, 80))


def test_a_pin_goes_stale_when_the_neighbours_current_candidate_changes_or_its_export_does(tmp_path):
    ex, ids = _export(tmp_path)
    cur = tmp_path / "manifest.json"
    cur.write_text(json.dumps({"candidate": {"sha256": "a" * 64}}))
    pin = P.pin_from_export("hip-left", ex, ids, current_source={"path": cur, "key": ["candidate", "sha256"]})
    assert P.pin_problems([pin]) == [] and len(P.pin_points(pin)) == 40
    cur.write_text(json.dumps({"candidate": {"sha256": "b" * 64}}))                    # the neighbour was rebuilt
    assert any("re-read" in x for x in P.pin_problems([pin]))
    cur.write_text(json.dumps({"candidate": {"sha256": "a" * 64}}))
    _other, _ = _export(tmp_path, name="ex.npz", shift=0.001)                          # same path, other bytes
    assert any("export on disk" in x for x in P.pin_problems([pin]))
    assert P.pin_problems([])                                                          # no pin at all is a refusal


def _launch_world(tmp_path, region="upper-arms-elbows"):
    ex, ids = _export(tmp_path)
    cur = tmp_path / "manifest.json"
    cur.write_text(json.dumps({"candidate": {"sha256": "a" * 64}}))
    pin = P.pin_from_export("shoulder-left", ex, ids, current_source={"path": cur, "key": ["candidate", "sha256"]})
    src = "c" * 64
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"schema": RL.SCHEMA, "source_sha256": src, "parameters": {"ring_planes": {}, "ring_offsets_m": {}, "allocation": {}, "input_pins": [pin], "landmarks": {}}}))
    reg = tmp_path / "region.npz"
    np.savez(reg, V=np.zeros((3, 3)), F=np.array([0, 1, 2]), F_len=np.array([3]))
    receipt = tmp_path / "receipt.json"
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    receipt.write_text(json.dumps({"declaration": "SOURCE_SURFACE_RETOPOLOGY", "source": {"sha256": src}, "source_parameters": {"path": str(params), "sha256": sha(params)},
                                   "source_region": {"path": str(reg), "sha256": sha(reg)}, "correspondence": {"derived_vertices": 10, "max_mm": 0.0}, "constructed_zones": {"rings": ["shoulder-left"]}}))
    glb = tmp_path / "master.glb"
    glb.write_bytes(b"x")
    pipe = {"tasks": [{"task_id": "r15-neck-shoulders", "depends_on": [], "evidence": "ev/ns.json"}, {"task_id": "r15-" + region, "depends_on": ["r15-neck-shoulders"], "evidence": "ev/r.json"}]}
    dag = {"milestone": "AF-R15", "lineage_id": "lord-z-full-rebuild-v1", "mission_state": "ACTIVE", "mission_status": {"active_subset": "lord-z-full-rebuild-v1"}, "nodes": [{"task_id": "r15-" + region}]}
    launch = {"profile": region, "task_id": "r15-" + region, "source_sha256": src, "sources": [{"role": "region_master", "path": str(glb), "sha256": src}], "metrics": {},
              "derivation": {"declaration": "SOURCE_SURFACE_RETOPOLOGY", "receipt_path": str(receipt), "receipt_sha256": sha(receipt)}, "input_pins": [pin], "pin_tasks": ["r15-neck-shoulders"],
              "diagnostic": True, "label": "DIAGNOSTIC", "diagnostic_problems": ["recorded"]}
    return launch, pipe, dag, src, glb, cur


def _problems(tmp_path, launch, pipe, dag, src, glb, tracked):
    fsha = lambda p: src if str(p) == str(glb) else (hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).is_file() else None)
    return G.launch_problems(tmp_path, launch, dag=dag, pipeline=pipe, tracked=tracked, file_sha=fsha, authority_resolver=lambda *_a, **_k: {"glb_sha256": src, "glb_path": "x"})


def test_a_region_diagnostic_launch_rests_on_its_pins_and_a_production_launch_does_not(tmp_path):
    launch, pipe, dag, src, glb, cur = _launch_world(tmp_path)
    tracked = {"ev/r.json"}                                                             # the neighbour's evidence is not committed: the pin stands in for it
    assert _problems(tmp_path, launch, pipe, dag, src, glb, tracked) == []
    prod = {k: v for k, v in launch.items() if k not in ("diagnostic", "label", "diagnostic_problems")}
    assert any("r15-neck-shoulders" in x for x in _problems(tmp_path, prod, pipe, dag, src, glb, tracked))
    cur.write_text(json.dumps({"candidate": {"sha256": "b" * 64}}))                    # the neighbour was rebuilt after the pin
    assert any("re-read" in x for x in _problems(tmp_path, launch, pipe, dag, src, glb, tracked))


def test_a_region_launch_without_a_pin_a_derivation_or_with_the_wrong_label_is_refused(tmp_path):
    launch, pipe, dag, src, glb, _cur = _launch_world(tmp_path)
    tracked = {"ev/r.json"}
    assert _problems(tmp_path, {**launch, "input_pins": []}, pipe, dag, src, glb, tracked)
    assert any("no derivation" in x for x in _problems(tmp_path, {**launch, "derivation": None}, pipe, dag, src, glb, tracked))
    assert any("diagnostic launch must use" in x for x in _problems(tmp_path, {**launch, "label": "CANDIDATE"}, pipe, dag, src, glb, tracked))


def test_every_region_profile_binds_a_task_that_exists_in_the_component_dag():
    dag = json.loads((Path(__file__).resolve().parents[3] / "contracts/pipeline/lord-z-components.json").read_text("utf-8"))
    ids = {t["task_id"] for t in dag["tasks"]}
    for region in G.REGION_PROFILES:
        assert G.PROFILES[region]["task_id"] in ids, region                     # lower-legs-ankles-feet is r15-lower-legs-feet in the DAG (rev 1 launch refusal)
