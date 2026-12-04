"""c007 build order: R1 join sliver merge, W1 chain selector, W2 diagnostic job, promotion detector (W4)."""
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from factory.avatar import c007_seamless as C
from factory.components import diagnostic, store
from factory.supervisor import torso_job as TJ

ROOT = Path(__file__).resolve().parents[3]
LOFT, ZONE, SKIN = C.AUTHORED_UNDER_GARMENT_LOFT, C.UNDER_GARMENT_ZONE, C.EXPOSED_ZONE


def strip(n=6, spacing=0.01, sliver=0.001):
    """Three rows of a flat grid.  Row 0 is zone (fixed), row 1 is loft, row 2 is skin; loft vertex 2 sits `sliver` from zone vertex 2."""
    xs = np.arange(n) * spacing
    rows = [np.stack([xs, np.full(n, y * spacing), np.zeros(n)], axis=1) for y in range(3)]
    rows[1][2, 1] = sliver
    v = np.vstack(rows)
    f = []
    for r in range(2):
        for i in range(n - 1):
            a, b, c, d = r * n + i, r * n + i + 1, (r + 1) * n + i + 1, (r + 1) * n + i
            f.append([a, b, c])
            f.append([a, c, d])
    zones = np.array([ZONE] * n + [LOFT] * n + [SKIN] * n, object)
    return v, np.asarray(f, np.int64), zones


def test_sliver_merge_collapses_the_short_loft_edge_onto_the_fixed_vertex_and_moves_nothing_else():
    v, f, z = strip()
    m = C.merge_join_slivers(v, f, z, min_edge_m=0.0025)
    assert m["report"]["collapses"] == 1
    assert len(m["vertices"]) == len(v) - 1
    keep = [k for k, zz in enumerate(m["vertex_zones"]) if zz != LOFT]
    assert np.allclose(m["vertices"][keep], v[m["kept_vertex_ids"][keep]])
    assert m["report"]["faces_after"] == len(f) - 2          # faces died only because two corners became one


def test_sliver_merge_leaves_long_edges_and_non_loft_edges_alone():
    v, f, z = strip(sliver=0.006)
    assert C.merge_join_slivers(v, f, z, min_edge_m=0.0025)["report"]["collapses"] == 0
    v, f, z = strip()
    z[:] = ZONE
    assert C.merge_join_slivers(v, f, z, min_edge_m=0.0025)["report"]["collapses"] == 0


def test_sliver_merge_never_moves_a_boundary_vertex():
    v, f, z = strip(n=4)
    v[4] = v[0] + np.array([0.0, 0.001, 0.0])               # loft vertex 4 (the strip's left edge) nearly touches zone vertex 0
    m = C.merge_join_slivers(v, f, np.array([ZONE] * 4 + [LOFT] * 4 + [SKIN] * 4, object), min_edge_m=0.0025)
    assert m["report"]["skipped"]["boundary"] >= 1
    assert 4 in m["kept_vertex_ids"]
    assert np.allclose(m["vertices"][list(m["kept_vertex_ids"]).index(4)], v[4])


def test_sliver_merge_output_stays_a_clean_manifold_strip():
    v, f, z = strip()
    m = C.merge_join_slivers(v, f, z, min_edge_m=0.0025)
    edges = {}
    for tri in m["faces"]:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges[(a, b)] = edges.get((a, b), 0) + 1
    assert max(edges.values()) == 1                         # no directed edge is used twice: winding stays consistent and nothing doubled
    n = np.cross(m["vertices"][m["faces"][:, 1]] - m["vertices"][m["faces"][:, 0]], m["vertices"][m["faces"][:, 2]] - m["vertices"][m["faces"][:, 0]])
    assert (n[:, 2] > 0).all()                               # no face flipped


# ---- W1: the chain selector -------------------------------------------------------------------------------------------------------------------------
def test_chain_legacy_refuses_torso_and_c007_is_the_default():
    with pytest.raises(TJ.ChainRefused, match="NOT_FOR_PRODUCTION"):
        TJ.require_chain("legacy")
    assert TJ.require_chain("c007") == "c007"
    with pytest.raises(TJ.ChainRefused):
        TJ.require_chain("template")


def test_start_with_legacy_chain_spawns_nothing(monkeypatch, capsys, tmp_path):
    spawned = []
    monkeypatch.setattr(TJ.subprocess, "Popen", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr(TJ, "JOBS", tmp_path)
    rc = TJ.main(["start", "--iteration", "x1", "--bones", "b.json", "--chain", "legacy"])
    assert rc == 2 and not spawned
    assert "NOT_FOR_PRODUCTION" in capsys.readouterr().out
    assert not (tmp_path / "x1").exists()


def test_run_with_a_legacy_job_state_is_refused_before_any_step(monkeypatch, tmp_path):
    monkeypatch.setattr(TJ, "JOBS", tmp_path)
    called = []
    monkeypatch.setitem(TJ.RUNNERS, "preflight", lambda job, a: called.append("preflight"))
    job_dir = tmp_path / "x3"
    job_dir.mkdir()
    (job_dir / "state.json").write_text(json.dumps({"iteration": "x3", "status": "NEW", "steps": {"preflight": {"status": "DONE"}}, "chain": "legacy"}))
    assert TJ.main(["run", "--iteration", "x3", "--bones", "b.json"]) == 2
    assert not called
    assert json.loads((job_dir / "state.json").read_text())["status"] == "REFUSED_CHAIN"


# ---- W2: a diagnostic job never queues, never commits ----------------------------------------------------------------------------------------------
def diag_job(tmp_path, monkeypatch, diagnostic_flag=True):
    monkeypatch.setattr(TJ, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(TJ, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(TJ, "EVIDENCE", tmp_path / "evidence")
    job = TJ.Job("d1")
    job.state["diagnostic"] = diagnostic_flag
    job.state["chain"] = "c007"
    return job


def test_diagnostic_queue_step_writes_nothing(tmp_path, monkeypatch):
    job = diag_job(tmp_path, monkeypatch)
    res = TJ.step_queue(job, SimpleNamespace())
    assert res["skipped"] == "DIAGNOSTIC" and res["queued"] is False
    assert not (tmp_path / "queue").exists()


def test_diagnostic_commit_step_runs_no_git_and_writes_under_c007_diagnostic(tmp_path, monkeypatch):
    job = diag_job(tmp_path, monkeypatch)
    blend = tmp_path / "x.blend"
    blend.write_bytes(b"b")
    Path(str(blend) + ".report.json").write_text("{}")
    chain = tmp_path / "chain.json"
    chain.write_text("{}")
    normal = tmp_path / "n.png"
    normal.write_bytes(b"p")
    (job.dir / "metrics-delivered.json").write_text("{}")
    job.state["steps"] = {
        "build": {"status": "DONE", "result": {"blend": str(blend), "blend_sha256": "a" * 64, "writer_report": {}, "launch_permitted": False, "host_gate_verdict": "X",
                                               "host_gate_failed": [], "chain_record": str(chain)}},
        "gates": {"status": "DONE", "result": {"diagnostic_gate_failures": {"3_topology": ["x"]}, "problems": ["x"], "metrics": {}, "rendered_relief": {}}},
        "bake_evidence": {"status": "DONE", "result": {"normal_png": str(normal)}},
        "preflight": {"status": "DONE", "result": {"head": "h", "job_pid": 1}}}

    def no_git(*a, **k):
        raise AssertionError("a diagnostic job ran a subprocess (git)")
    monkeypatch.setattr(subprocess, "run", no_git)
    res = TJ.step_commit(job, SimpleNamespace(commit=True, author_agent=None))
    assert res["committed"] is False
    ev = tmp_path / "evidence" / TJ.DIAGNOSTIC_DIR / "d1"
    report = json.loads((ev / "run-report.json").read_text())
    assert report["label"] == "DIAGNOSTIC" and report["promotable"] is False and report["queued"] is False
    assert report["launch_permitted"] is False                      # reported as computed, never flipped
    assert not (tmp_path / "evidence" / "d1").exists()


def test_a_non_diagnostic_job_keeps_its_evidence_directory(tmp_path, monkeypatch):
    job = diag_job(tmp_path, monkeypatch, diagnostic_flag=False)
    assert TJ.evidence_dir(job) == tmp_path / "evidence" / "d1"


# ---- W2: a DIAGNOSTIC candidate can never be promoted ------------------------------------------------------------------------------------------------
def test_a_diagnostic_candidate_is_refused_by_the_promotion_path(tmp_path):
    sha = "ab" * 32
    assert diagnostic.refusal(tmp_path, sha) is None
    diagnostic.register(tmp_path, sha, candidate_path="builds/x.blend", iteration="d1", reason="test")
    assert "DIAGNOSTIC" in diagnostic.refusal(tmp_path, sha)
    published = SimpleNamespace(candidate_sha256=sha, path=tmp_path, component_id="torso-back-pelvis", candidate_id="c", package_digest="d")
    with pytest.raises(store.StoreError, match="diagnostic candidate can never be promoted"):
        store.freeze_component(published, repo_root=tmp_path, receipt_sha256="r" * 64, visual_decision_event_id="e")
    # negative control: an unregistered hash is not stopped by this detector (it fails later, for its own reasons)
    other = SimpleNamespace(candidate_sha256="cd" * 32, path=tmp_path, component_id="t", candidate_id="c", package_digest="d")
    try:
        store.freeze_component(other, repo_root=tmp_path, receipt_sha256="r" * 64, visual_decision_event_id="e")
    except Exception as exc:                                         # noqa: BLE001
        assert "diagnostic candidate" not in str(exc)


def test_registering_twice_never_rewrites_an_entry(tmp_path):
    sha = "12" * 32
    first = diagnostic.register(tmp_path, sha, candidate_path="a", iteration="d1", reason="one")
    second = diagnostic.register(tmp_path, sha, candidate_path="b", iteration="d2", reason="two")
    assert first == second and second["iteration"] == "d1"


def test_diagnostic_registry_that_cannot_be_read_fails_closed(tmp_path):
    p = diagnostic.registry_path(tmp_path)
    p.parent.mkdir(parents=True)
    p.write_text("{not json")
    with pytest.raises(diagnostic.DiagnosticRefused):
        diagnostic.refusal(tmp_path, "ef" * 32)


# ---- W4: the chain's gate table is the rev 12 gate table (R1 changed only the row it was built for) -------------------------------------------------
def test_chain_uses_the_rev12_gate_table_and_r1_changed_only_g2():
    from tools import c007_chain, c007_rev12_gates
    assert c007_chain.table is c007_rev12_gates.table
    ev = ROOT / "docs/r14/evidence/base-v1/candidate5/torso"
    rev12 = json.loads((ev / "c007-rev12/C2-join-gate-table.json").read_text("utf-8"))["gates"]
    r1 = json.loads((ev / "c007-diagnostic/R1-sliver-merge.json").read_text("utf-8"))["gates"]
    assert r1["order"] == rev12["order"]
    changed = [n for n in rev12["order"] if rev12[n]["status"] != r1[n]["status"]]
    assert changed == ["G2_POST_S2"] and rev12["G2_POST_S2"]["status"] == "FAIL" and r1["G2_POST_S2"]["status"] == "PASS"


# ---- seam order C3: the two declaration/formula fixes, with negative controls ---------------------------------------------------------------------
def _hemisphere(inverted=False):
    n_lat, n_lon = 8, 24
    pts = [[0, 0, 1.0]]
    for i in range(1, n_lat + 1):
        th = (np.pi / 2) * i / n_lat
        for j in range(n_lon):
            ph = 2 * np.pi * j / n_lon
            pts.append([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
    pts = np.array(pts)
    f = [[0, 1 + j, 1 + (j + 1) % n_lon] for j in range(n_lon)]
    for i in range(1, n_lat):
        for j in range(n_lon):
            a, b = 1 + (i - 1) * n_lon + j, 1 + (i - 1) * n_lon + (j + 1) % n_lon
            c, d = 1 + i * n_lon + j, 1 + i * n_lon + (j + 1) % n_lon
            f += [[a, c, b], [b, c, d]]
    f = np.array(f)
    if inverted:
        f = f[:, ::-1]
    ring = list(range(1 + (n_lat - 1) * n_lon, 1 + n_lat * n_lon))
    return pts, f, ring


def test_ring_closed_signed_volume_is_positive_for_an_outward_mesh_and_negative_for_an_inverted_one():
    from factory.avatar import c5_torso
    for inverted, sign in ((False, 1), (True, -1)):
        pts, f, ring = _hemisphere(inverted)
        m = c5_torso.source_orientation_metrics(pts, [list(map(int, x)) for x in f], np.zeros(len(f), bool), pts, f, {"r": {"loop": ring}})
        assert m["ring_closed_signed_volume_m3"] * sign > 1.0, (inverted, m["ring_closed_signed_volume_m3"])   # the hemisphere is 2.09 m3


def test_the_socket_measurement_is_required_only_when_the_contract_declares_a_socket():
    from factory.avatar import c5_compat
    base_metrics = {}
    absent = [x for x in c5_compat.torso_problems(base_metrics) if "authored tail socket" in x]
    assert absent                                                       # legacy behaviour: nothing declared, nothing measured -> missing
    declared_none = [x for x in c5_compat.torso_problems({"authored_socket_regions": []}) if "authored tail socket" in x]
    assert declared_none == []                                          # the contract says there is no socket
    declared_one = [x for x in c5_compat.torso_problems({"authored_socket_regions": ["tail-root"]}) if "authored tail socket" in x]
    assert declared_one                                                 # a declared socket still has to be measured


# ---- seam order C4: clean_cut_loop controls on a synthetic cylinder ---------------------------------------------------------------------------------
def _cylinder(n_around=48, rows=20, height=0.2, radius=0.12, jitter=0.0, seed=1):
    rng = np.random.default_rng(seed)
    zs = np.linspace(0.0, height, rows)
    pts, faces = [], []
    for k, z in enumerate(zs):
        for i in range(n_around):
            a = 2 * np.pi * i / n_around
            zz = z + (jitter * rng.uniform(-1, 1) if 0 < k < rows - 1 else 0.0)
            pts.append([radius * np.cos(a), radius * np.sin(a), zz])
    for k in range(rows - 1):
        for i in range(n_around):
            a, b = k * n_around + i, k * n_around + (i + 1) % n_around
            c, d = (k + 1) * n_around + i, (k + 1) * n_around + (i + 1) % n_around
            faces += [[a, b, d], [a, d, c]]
    return np.array(pts), np.array(faces)


def _sliver_report(v, f, loop, h):
    return C.cut_loop_problems(v, f, loop, target_edge_m=h, name="ring", plane=None)


def test_clean_cut_loop_removes_the_slivers_a_mid_face_cut_leaves():
    from factory.avatar import region_derive as RD
    h = 0.0063
    v, f = _cylinder(jitter=0.0012)                              # a ragged source: vertex heights jitter by 1.2 mm
    z_cut = 0.0713                                                # mid-face: between source rows
    v1, f1, _i, _r, _rep = RD.snap_then_split_plane_tri(v, f, np.arange(len(f)), centre=[0, 0, z_cut], normal=[0, 0, 1.0], keep="pos", snap_epsilon_m=0.0)
    loop1 = C._plane_loop(v1, f1, z_cut)
    before = _sliver_report(v1, f1, loop1, h)
    assert before["measurements"]["bad_ratio_faces"] > 0 or before["measurements"]["tiny_faces"] > 0 or before["measurements"]["dihedral_max_deg"] > 20
    cleaned = C.clean_cut_loop(v1, f1, plane_z=z_cut, keep="pos", offset_m=0.0054, min_edge_m=0.4 * h)
    after = C.cut_loop_problems(cleaned["vertices"], cleaned["faces"], cleaned["loop"], target_edge_m=h, name="ring", plane=([0, 0, cleaned["plane_z"]], [0, 0, 1]))
    assert after["measurements"]["planarity_mm"] < 1e-6 and after["measurements"]["tiny_faces"] == 0
    assert len(cleaned["loop"]) <= len(loop1)
    dev = np.abs(np.linalg.norm(cleaned["vertices"][:, :2], axis=1) - 0.12).max()
    assert dev < 3e-4                                             # the surface did not move off the cylinder (a 48-gon itself sags 0.26 mm)


def test_a_plane_through_a_vertex_row_gives_the_same_clean_result():
    h = 0.0063
    v, f = _cylinder(jitter=0.0)                                  # rows exactly at z = k * 0.2/19
    z_cut = float(np.unique(np.round(v[:, 2], 12))[7])            # the plane goes THROUGH a vertex row (degenerate case)
    cleaned = C.clean_cut_loop(v, f, plane_z=z_cut - 0.0006, keep="pos", offset_m=0.0006, min_edge_m=0.4 * h)
    rep = C.cut_loop_problems(cleaned["vertices"], cleaned["faces"], cleaned["loop"], target_edge_m=h, name="ring", plane=([0, 0, cleaned["plane_z"]], [0, 0, 1]))
    assert len(cleaned["loop"]) in (48, 96) and rep["measurements"]["planarity_mm"] < 1e-6 and rep["measurements"]["tiny_faces"] == 0


def test_cut_loop_detectors_refuse_a_sawtooth_ring_a_wrong_count_and_a_tilted_loop():
    h = 0.0063
    v, f = _cylinder()
    ring = list(range(5 * 48, 6 * 48))
    ok = C.cut_loop_problems(v, f, ring, target_edge_m=h, name="r", plane=([0, 0, v[ring[0], 2]], [0, 0, 1]), expected_count=48)
    assert ok["problems"] == []
    assert C.cut_loop_problems(v, f, ring, target_edge_m=h, name="r", plane=None, expected_count=47)["problems"]       # wrong count
    tilted = v.copy()
    tilted[ring, 2] += np.linspace(0, 0.004, 48)
    assert any("planarity" in p for p in C.cut_loop_problems(tilted, f, ring, target_edge_m=h, name="r", plane=([0, 0, v[ring[0], 2]], [0, 0, 1]))["problems"])
    saw = v.copy()
    saw[ring[::2], 2] += 0.003                                    # a sawtooth of 3 mm
    assert C.cut_loop_problems(saw, f, ring, target_edge_m=h, name="r", plane=None)["problems"]
