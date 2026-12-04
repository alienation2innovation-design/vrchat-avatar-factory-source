from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from factory.supervisor import torso_job as TJ


def test_commit_coauthor_is_cli_owned_and_absent_by_default():
    assert TJ.coauthor_trailer(None) == ""
    assert TJ.coauthor_trailer("Agent Example <agent@example.test>") == (
        "\n\nCo-Authored-By: Agent Example <agent@example.test>"
    )
    assert "Claude Sonnet" not in TJ.coauthor_trailer(None)


def test_torso_runtime_paths_share_one_builds_root():
    assert TJ.OUT_DIR.is_relative_to(TJ.BUILDS_ROOT)
    assert TJ.JOBS.is_relative_to(TJ.BUILDS_ROOT)
    assert TJ.QUEUE.is_relative_to(TJ.BUILDS_ROOT)


def test_delivered_plan_reconstruction_preserves_authored_face_authority(tmp_path):
    plan_path = tmp_path / "plan-c001.npz"
    np.savez(
        plan_path,
        V=np.zeros((4, 3)),
        V0=np.zeros((4, 3)),
        F=np.array([0, 1, 2, 0, 2, 3]),
        F_len=np.array([3, 3]),
        skin_idx=np.array([0, 1, 2, 3]),
        relief_idx=np.array([0, 1]),
        authored_face=np.array([0, 1], dtype=np.int8),
            stretch_source_edges=np.array([[0, 1], [1, 2]], dtype=np.int32),
            stretch_source_lengths_m=np.array([.01, .01]),
            stretch_source_sha256=np.asarray("3" * 64),
            source_surface_V=np.zeros((4, 3)),
            source_surface_F=np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32),
    )
    with np.load(plan_path) as saved:
        plan = TJ._delivered_plan_from_saved_arrays(
            saved,
            rings={"upper_girdle": [0, 1]},
            meta={"x_sh": 0.25, "z_top": 1.26, "z_hip": .71,
                  "stretch_pre": {"max": 1.0, "p99": 1.0},
                  "tail_center": [0, 0, 1]},
        )

    assert plan["authored_face"].tolist() == [False, True]


def test_fixture_proof_keeps_old_source_candidates_non_governing(monkeypatch):
    class Job:
        def result(self, step):
            return {"frozen_gate_sha256s": TJ._gate_snapshot(),
                    "source_authority": {"glb_sha256": "353afadc323becfbd671e53d70c58a1fee49f2ca9733c610413e10ae08513973"}} if step == "preflight" else {}

    proof = TJ.step_fixture_proof(Job(), argparse.Namespace())

    assert any("construction authority was not partitioned" in problem for problem in proof["problems"])
    assert proof["authority_status"] == "WRONG_SOURCE_NON_GOVERNING"
    assert set(proof["known_bad_fixture_table"]) == {"i002", "i003", "i004", "i005", "i006"}
    assert all(not row["governing"] for row in proof["known_bad_fixture_table"].values())
    assert proof["source_parameter_rebound"]["fixtures"] == ["c001", "i002", "i003", "i004", "i005", "i006"]


def test_fixture_proof_requires_new_source_geometry_flattening_control():
    class Job:
        def result(self, step):
            return {"frozen_gate_sha256s": TJ._gate_snapshot(),
                    "source_authority": {"glb_sha256": "353afadc323becfbd671e53d70c58a1fee49f2ca9733c610413e10ae08513973"}} if step == "preflight" else {}

    proof = TJ.step_fixture_proof(Job(), argparse.Namespace())

    control = proof["new_source_geometry_control"]
    assert control["id"] == "c-flat-001"
    assert control["verdict"] == "FAIL_AS_REQUIRED"
    assert control["failing_gate"] == "relief"
    assert control["other_failing_gates"] == []
    assert any("relief abdomen_front:" in problem
               for problem in control["relief_gate_problems"])
    assert any("relief midline_abdomen:" in problem
               for problem in control["relief_gate_problems"])
    assert Path(control["blend"]).is_file()
    assert hashlib.sha256(Path(control["blend"]).read_bytes()).hexdigest() == control["blend_sha256"]


def test_frozen_gate_snapshot_refuses_a_mid_run_change(monkeypatch):
    class Job:
        it = "v2-c002"
        def result(self, step):
            return {"frozen_gate_sha256s": {"wrong": "hash"}}
    with pytest.raises(RuntimeError, match="frozen gate files changed"):
        TJ._require_frozen_gates(Job())


def test_flattened_abdomen_control_removes_local_variation():
    from factory.avatar import torso_board, torso_source_parameters
    rgba = np.zeros((1000, 900, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[..., :3] = np.indices((1000, 900))[1][..., None] % 255
    params = json.loads((TJ.REPO / torso_source_parameters.PARAMETER_PATH).read_text("utf-8"))
    view = {row["name"]: row for row in torso_board.view_list([0, 0, 1], params)}["close_abdomen_navel"]
    out, pixels = TJ._flatten_abdomen_control(
        rgba, view, torso_board.relief_rects(params)["abdomen_front"])
    assert pixels > 500
    assert np.count_nonzero(out[..., :3] != rgba[..., :3]) > 500


def test_saved_normal_map_is_reopened_as_a_file_image():
    script = (TJ.REPO / "blender_scripts/authoring/base_v1_torso_package.py").read_text("utf-8")
    assert "nrm.source = \"FILE\"" in script
    assert "nrm.reload()" in script


def test_bake_evidence_precedes_numeric_gates():
    assert TJ.STEPS.index("bake_evidence") < TJ.STEPS.index("gates")


def test_normal_bake_resets_invalid_reached_texels_before_feathering():
    script = (TJ.REPO / "blender_scripts/authoring/base_v1_torso_package.py").read_text("utf-8")
    assert "invalid_normal_texels" in script
    assert "invalid_normal_fraction" in script
    assert "npx[invalid] = neutral" in script
    assert script.index("npx[invalid] = neutral") < script.index("npx = neutral + wt")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _state(tmp_path: Path, verdict: str) -> dict:
    blend = tmp_path / "c001.blend"
    blend.write_bytes(b"candidate")
    normal = tmp_path / "c001-normal.png"
    normal.write_bytes(b"normal")
    log = tmp_path / "prescreen.log"
    log.write_text(verdict or "", encoding="utf-8")
    return {
        "iteration": "c001",
        "status": "RUNNING",
        "steps": {
            "build": {"status": "DONE", "result": {
                "blend": str(blend), "blend_sha256": _sha(b"candidate"),
                "leased_by": "test", "writer_report": {},
            }},
            "board": {"status": "DONE", "result": {
                "dir": str(tmp_path / "board"), "manifest": str(tmp_path / "board.json"),
                "manifest_sha256": "1" * 64, "views": 3,
            }},
            "prescreen": {"status": "DONE", "result": {
                "verdict": verdict, "log": str(log), "log_sha256": _sha((verdict or "").encode()),
            }},
            "gates": {"status": "DONE", "result": {
                "gate_audit": [], "section0": {}, "zones": {}, "metrics": {"tris": 30000},
            }},
            "bake_evidence": {"status": "DONE", "result": {
                "normal_png": str(normal), "normal_png_sha256": _sha(b"normal"),
            }},
            "preview": {"status": "DONE", "result": {
                "preview_id": "pv-c001", "state": "CURRENT", "opened": True,
                "visible_bake": {"status": "PASS", "capture_sha256": "2" * 64,
                                 "dependency_sha256": {"normal_map": _sha(b"normal")}},
            }},
        },
    }


def _job(tmp_path: Path, verdict: str) -> TJ.Job:
    job = object.__new__(TJ.Job)
    job.it = "c001"
    job.dir = tmp_path
    job.state_p = tmp_path / "state.json"
    job.state = _state(tmp_path, verdict)
    job.save()
    return job


@pytest.mark.parametrize("verdict", ["PRESCREEN_FAIL", "PRESCREEN_UNAVAILABLE", None])
def test_queue_refuses_anything_other_than_an_explicit_prescreen_pass(tmp_path, monkeypatch, verdict):
    monkeypatch.setattr(TJ, "QUEUE", tmp_path / "queue")
    job = _job(tmp_path, verdict)
    with pytest.raises(TJ.PrescreenRejected):
        TJ.step_queue(job, argparse.Namespace())
    assert not list((tmp_path / "queue").glob("*.json"))
    refusal = json.loads((tmp_path / "rejected-prescreen.json").read_text("utf-8"))
    assert refusal["status"] == "REJECTED_PRESCREEN"
    assert refusal["prescreen_verdict"] == verdict


def test_queue_allows_exact_prescreen_pass_and_binds_preview_dependencies(tmp_path, monkeypatch):
    monkeypatch.setattr(TJ, "QUEUE", tmp_path / "queue")
    job = _job(tmp_path, "PRESCREEN_PASS")
    result = TJ.step_queue(job, argparse.Namespace())
    item = json.loads(Path(result["queue_item"]).read_text("utf-8"))
    assert any("every other region of Lord Z is derived from the superseded source 54cde75e" in defect
               and "re-derived from 353afadc" in defect
               for defect in item["known_defects"])
    assert item["status"] == "PENDING_GARY_VISUAL_APPROVAL"
    assert item["prescreen"]["verdict"] == "PRESCREEN_PASS"
    assert item["preview_dependencies"] == [{
        "role": "normal_map", "path": job.result("bake_evidence")["normal_png"],
        "sha256": job.result("bake_evidence")["normal_png_sha256"],
        "target_name": "c001-normal.png",
    }]
    assert item["preview"]["visible_bake"]["capture_sha256"] == "2" * 64


def test_queue_refuses_when_visible_bake_preview_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(TJ, "QUEUE", tmp_path / "queue")
    job = _job(tmp_path, "PRESCREEN_PASS")
    job.state["steps"].pop("preview")
    with pytest.raises(RuntimeError, match="visible-bake capture"):
        TJ.step_queue(job, argparse.Namespace())
    assert not list((tmp_path / "queue").glob("*.json"))


def test_preview_never_publishes_a_prescreen_failure(tmp_path, monkeypatch):
    job = _job(tmp_path, "PRESCREEN_FAIL")
    called = []
    from factory.avatar import livepreview
    monkeypatch.setattr(livepreview, "publish", lambda *a, **k: called.append(True))
    with pytest.raises(TJ.PrescreenRejected):
        TJ.step_preview(job, argparse.Namespace())
    assert called == []


def test_gates_never_run_after_a_prescreen_failure(tmp_path):
    job = _job(tmp_path, "PRESCREEN_FAIL")
    with pytest.raises(TJ.PrescreenRejected):
        TJ.step_gates(job, argparse.Namespace())
    assert (tmp_path / "rejected-prescreen.json").is_file()


def test_prescreen_result_records_cli_provenance(tmp_path, monkeypatch):
    job = _job(tmp_path, "PRESCREEN_PASS")
    job.state["steps"]["board"]["result"]["dir"] = str(tmp_path / "board")
    keys = ["full_front", "full_back", "close_chest", "close_abdomen_navel", "close_obliques_left", "close_tail_socket"]
    (tmp_path / "board").mkdir(exist_ok=True)
    (job.dir / "board_work/raw/cand_geo").mkdir(parents=True, exist_ok=True)
    for k in keys:                                                             # the rule keys each panel by its render sha
        (tmp_path / "board" / f"{k}.png").write_bytes(b"panel-" + k.encode())
        (job.dir / "board_work/raw/cand_geo" / f"{k}.png").write_bytes(b"render-" + k.encode())
    monkeypatch.setattr(TJ, "PRESCREEN_STORE", tmp_path / "panels.json")
    monkeypatch.setattr(TJ, "_require_job_authority", lambda _job: {})
    monkeypatch.setattr(TJ.shutil, "which", lambda _name: "C:/bin/claude.exe")
    import factory.avatar.prescreen_rule as PR
    monkeypatch.setattr(PR.shutil, "which", lambda _name: "C:/bin/claude.exe")
    monkeypatch.setattr(PR.subprocess, "run", lambda *a, **k: argparse.Namespace(stdout=chr(10).join(f"PANEL {k_}: PASS" for k_ in keys), stderr="", returncode=0))
    result = TJ.step_prescreen(job, argparse.Namespace())
    assert result["verdict"] == "PRESCREEN_PASS" and result["rule"]["changed"] == keys and result["rule"]["inherited"] == []
    assert result["cli_found"] is True
    assert result["cli_exit_code"] == 0
    assert result["verdict_source"] == "claude-cli"
    assert result["judge_state"] == "JUDGED"
    assert result["judges"][1]["verdict"] == "UNAVAILABLE"
    again = TJ.step_prescreen(job, argparse.Namespace())                           # the same renders inherit: nothing is re-judged
    assert sorted(again["rule"]["inherited"]) == sorted(keys) and again["rule"]["changed"] == []


def test_prescreen_unavailable_is_the_job_state(tmp_path, monkeypatch):
    monkeypatch.setattr(TJ, "STEPS", ("prescreen",))
    monkeypatch.setattr(TJ, "jdir", lambda _it: tmp_path / "job")
    unavailable = {"verdict": "PRESCREEN_UNAVAILABLE", "cli_found": False,
                   "cli_exit_code": None, "verdict_source": "claude-cli"}
    monkeypatch.setattr(TJ, "RUNNERS", {"prescreen": lambda _j, _a: (_ for _ in ()).throw(TJ.PrescreenUnavailable(unavailable))})
    assert TJ.run(argparse.Namespace(iteration="x")) == 0
    state = json.loads((tmp_path / "job" / "state.json").read_text("utf-8"))
    assert state["status"] == "PRESCREEN_UNAVAILABLE"
    assert state["steps"]["prescreen"]["result"] == unavailable


def test_preview_requires_current_visible_bake_proof(tmp_path, monkeypatch):
    job = _job(tmp_path, "PRESCREEN_PASS")
    from factory import source_authority
    from factory.avatar import livepreview
    authority = {"glb_path": str(tmp_path / "source.glb"),
                 "glb_sha256": "a" * 64}
    job.state["steps"]["preflight"] = {
        "status": "DONE", "result": {"source_authority": authority}}
    monkeypatch.setattr(source_authority, "resolve", lambda *_a, **_k: authority)
    monkeypatch.setattr(livepreview, "identity", lambda **kw: dict(kw))
    monkeypatch.setattr(livepreview, "publish", lambda *a, **k: {
        "preview_id": "pv-failed", "state": "AVAILABLE", "opened": False,
        "visible_bake": None,
    })
    with pytest.raises(RuntimeError, match="visible-bake preview"):
        TJ.step_preview(job, argparse.Namespace())


def test_queue_refuses_a_second_pending_torso_candidate(tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    queue.mkdir()
    (queue / "torso-old.json").write_text(json.dumps({
        "component": "torso-back-pelvis",
        "candidate_id": "old",
        "status": "PENDING_GARY_VISUAL_APPROVAL",
    }), encoding="utf-8")
    monkeypatch.setattr(TJ, "QUEUE", queue)
    with pytest.raises(RuntimeError, match="one candidate in the queue"):
        TJ.step_queue(_job(tmp_path, "PRESCREEN_PASS"), argparse.Namespace())
    assert not (queue / "torso-c001.json").exists()


def test_failed_or_superseded_queue_records_do_not_block_c001(tmp_path, monkeypatch):
    queue = tmp_path / "queue"
    queue.mkdir()
    for name, status in (("i005", "SUPERSEDED_BY_TORSO_SPEC_REV3_WITHDRAWN_FROM_REVIEW"),
                         ("i006", "REJECTED_PRESCREEN")):
        (queue / f"torso-{name}.json").write_text(json.dumps({
            "component": "torso-back-pelvis", "candidate_id": name, "status": status,
        }), encoding="utf-8")
    monkeypatch.setattr(TJ, "QUEUE", queue)
    out = TJ.step_queue(_job(tmp_path, "PRESCREEN_PASS"), argparse.Namespace())
    assert Path(out["queue_item"]).name == "torso-c001.json"


def test_run_stops_as_rejected_without_running_commit(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    jobdir = jobs / "c001"
    jobdir.mkdir(parents=True)
    state = _state(jobdir, "PRESCREEN_FAIL")
    (jobdir / "state.json").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(TJ, "JOBS", jobs)
    monkeypatch.setattr(TJ, "jdir", lambda it: jobs / it)
    monkeypatch.setattr(TJ, "QUEUE", tmp_path / "queue")
    monkeypatch.setattr(TJ, "STEPS", ("queue", "commit"))
    committed = []
    monkeypatch.setattr(TJ, "RUNNERS", {
        "queue": TJ.step_queue,
        "commit": lambda job, args: committed.append(True),
    })
    rc = TJ.run(argparse.Namespace(iteration="c001"))
    final = json.loads((jobdir / "state.json").read_text("utf-8"))
    assert rc == 0
    assert final["status"] == "REJECTED_PRESCREEN"
    assert final["steps"]["queue"]["status"] == "REJECTED_PRESCREEN"
    assert committed == []
    assert not list((tmp_path / "queue").glob("*.json"))

