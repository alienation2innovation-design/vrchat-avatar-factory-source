"""The controller-repair operation (factory/ops/operations.py) and its executor (tools/phase/controller_repair.py) on fixtures: the Unity chain is stubbed, every gate is real.
A controller repair changes the Unity FX controller of a successor whose Blender candidate is byte-identical to its parent."""
import json
import os
from pathlib import Path

import pytest

from factory import storage as ST
from factory.ops import operations as OPS, ownership as OWN, prepared as PREP
from tests.unit.ops.test_ops_recovery import PRODUCT, cat, world  # noqa: F401 - fixture
from tests.unit.ops.test_ops_studio_bridge import declare
from tools.phase import controller_repair as CR

FX = {"joints": [{"side": "L", "joint": "hip", "param": "AFC_Hip_L", "tag": "AFC_Hip_L", "renderer": "G", "keys": []}],
      "pairs": [{"param_x": "AFC_Hip_L", "param_y": "AFC_Hip_R", "renderer": "G", "samples": [{"ax": 0, "ay": 0, "shape": ""}, {"ax": 30, "ay": 0, "shape": "CorrB_LSit", "shape_straight": "CorrB_LRaise", "knee_param": "AFC_Knee_L", "knee_ang": 90, "value": 30, "value_straight": 30}]}],
      "prefab_in": "Assets/X/Toggles.prefab", "prefab_out": "Assets/X/{tag}.prefab", "dir": "Assets/X/Fx", "report": "", "gate_param": "T", "extra_gates": [], "verify_angles": [30, 90]}


@pytest.fixture
def cworld(world, monkeypatch):  # noqa: F811
    """world + a parent ship pointer for the job's candidate, and a stubbed Unity chain that records what it was asked and writes what the executor reads."""
    repo, job = world.repo, world.job
    ship = repo / "avatar-projects" / PRODUCT / "ship"
    ship.mkdir(parents=True, exist_ok=True)
    (ship / "SHIP-CANDIDATE-p1.json").write_text(json.dumps({"schema": "af-pc-master-pointer/2", "current": job["spec"]["blend"], "current_sha256": job["candidate_sha256"], "succeeds": None}), "utf-8")
    (repo / "manifests").mkdir(exist_ok=True)
    (repo / "manifests" / ("%s-ship-p1.json" % PRODUCT)).write_text(json.dumps({"provenance": {"master_pointer": "avatar-projects/%s/ship/SHIP-CANDIDATE-p1.json" % PRODUCT}}), "utf-8")
    world.runs, world.records = [], []

    def sr_main(argv, repo=None):
        """Stands for tools.phase.successor_records.main (it needs the product's full manifest, export record and master pointer): records what it was asked and writes the pointer."""
        world.records.append(argv)
        assert "--same-export-bytes" in argv                                  # a controller repair is a Unity-only successor: FBX and blend byte-identical to the parent
        new = argv[argv.index("--to") + 1]
        (ship / ("SHIP-CANDIDATE-%s.json" % new)).write_text(json.dumps({"schema": "af-pc-master-pointer/2", "current": job["spec"]["blend"], "current_sha256": job["candidate_sha256"], "succeeds": {"tag": "p1", "current_sha256": job["candidate_sha256"]}}), "utf-8")
    from tools.phase import successor_records as SR
    monkeypatch.setattr(SR, "main", sr_main)

    def run_stub(repo_, bound):
        """Stands for tools.phase.controller_repair.run: the launch step and the exclusive receipt are real (the executor's own code), only the chain is a stub."""
        world.runs.append(bound)
        return CR.run(repo_, bound, log=lambda *a: None, chain_factory=lambda: FakeChain(repo_, bound))
    monkeypatch.setattr(OPS.B, "run_controller_repair", run_stub, raising=False)
    world.cjob = {"schema": CR.SCHEMA, "product": PRODUCT, "lineage": job["lineage"], "defect_id": job["defect_id"], "candidate_sha256": job["candidate_sha256"], "parent_tag": "p1", "tag": "p2",
                  "blend": job["spec"]["blend"], "fx_spec": FX, "poses": ["rest", "lhip30"], "report": str(world.repairs / "controller-01.report.json"), "title": "fixture", "note": "fixture"}
    return world


def UR_proc_start():
    from factory.avatar.livepreview import proc_start
    return proc_start(os.getpid())


class FakeChain:
    """The attributes and calls controller_repair.run uses, with no Unity and no Blender."""

    def __init__(self, repo, job):
        from types import SimpleNamespace
        self.repo = repo
        tag, parent = job["tag"], job["parent_tag"]
        self.ship = repo / "builds" / "_work" / "ship"
        self.ship.mkdir(parents=True, exist_ok=True)
        (self.ship / ("lord-z-asm-v5i-ship-%s.fbx" % parent)).write_bytes(b"parent fbx")
        (self.ship / ("chain-%s" % parent)).mkdir(exist_ok=True)
        (self.ship / ("chain-%s" % parent) / "export.json").write_text('{"sha256": "x", "material_expect": {}, "object_facts": {"Armature": null, "G": {"material_slots": ["x"]}}}', "utf-8")
        self.fbx = self.ship / ("lord-z-asm-v5i-ship-%s.fbx" % tag)
        self.cdir = self.ship / ("chain-%s" % tag)
        self.avatar_id = "%s-ship-%s" % (PRODUCT, tag)
        self.work = repo / "builds" / "_avatar" / ("%s-ship-%s" % (PRODUCT, tag))
        self.cfg = {"fx_spec": "x"}
        self.rt_prefab = "Assets/X/%s_rt.prefab" % tag
        self.stages, self.unity_calls = [], []
        self.ns = SimpleNamespace

    def run(self, stages):
        self.stages += stages
        return {}

    omit = ()                                                               # what a broken run leaves out: "pose", "dump", "done", "fx", "walk"

    def unity(self, method, name, args, **kw):
        """Stands for the chain's Unity call: writes what a COMPLETE run leaves behind for the job's poses, minus whatever `omit` names."""
        import hashlib
        self.unity_calls.append((method, name))
        poses = args[args.index("-afPoses") + 1].split(",") if "-afPoses" in args else ["rest", "lhip30"]
        out = self.work / "midraise"
        (out / "dump").mkdir(parents=True, exist_ok=True)
        rows = [{"pose": p, "piece": {"behind_host_fraction": 0.0, "edge_stretch_max": 1.06, "fold_overs": 0}, "host": {"inside_body_fraction": 0.0}, "driven_weights_over_0_5": "CorrB_LRaise=30"} for p in poses]
        if "pose" in self.omit:
            rows = rows[:-1]                                                # the last requested pose was never measured
        (out / "garment.json").write_text(json.dumps({"poses": rows}), "utf-8")
        (out / "dump" / "geometry.json").write_text(json.dumps({"vertices": 2}), "utf-8")
        import struct
        for p in poses:
            if not ("dump" in self.omit and p == poses[-1]):
                (out / "dump" / ("%s_driven_V.f32" % p)).write_bytes(struct.pack("<6f", 0.1, 0.2, 0.3, 0.4, 0.5, 0.6))
        if "done" not in self.omit:
            (out / "DONE.json").write_text(json.dumps({"status": "COMPLETED", "run_id": "r1", "avatar_id": self.work.name, "candidate_sha256": hashlib.sha256(self.fbx.read_bytes()).hexdigest(), "operation": "AFGarment.Run"}), "utf-8")
        if "fx" not in self.omit:
            (self.work / "fx.txt").write_text("verify AFC_Hip_L angle 30 proximity 0.2626 -> CorrB_LRaise=30" + chr(10), "utf-8")
        (self.work / "regression" / "walk").mkdir(parents=True, exist_ok=True)
        if "walk" not in self.omit:
            (self.work / "regression" / "walk" / "garment.json").write_text(json.dumps({"poses": [{"pose": "w0", "piece": {"behind_host_fraction": 0.0, "edge_stretch_max": 1.0, "fold_overs": 0}, "host": {}}]}), "utf-8")
        (self.work / "toggles.txt").write_text("toggles" + chr(10), "utf-8")
        # the host's record of the run, as tools/runtime_probe/unity_run.run_job writes it: what it bound, by hash
        if name == "midraise":
            import time
            self.declared = [Path(o) for o in kw.get("outputs") or ()]
            (self.work / "chain-logs").mkdir(parents=True, exist_ok=True)
            (self.work / "chain-logs" / "run-manifest-r1.json").write_text(json.dumps({"method": "AFGarment.Run", "status": "COMPLETED", "started": time.time(), "identity": {"avatar_id": self.work.name},
                "binding": {"status": "BOUND", "files": [{"path": str(o), "sha256": hashlib.sha256(o.read_bytes()).hexdigest()} for o in self.declared if o.is_file()]}}), "utf-8")


@pytest.fixture(autouse=True)
def _assembly(monkeypatch):
    from tools.phase import lord_z_mission_handlers as H
    monkeypatch.setattr(H, "unity_assembly", lambda cfg, avatar_id: {"assembly_sha256": "a" * 64 if avatar_id.endswith("p2") else "b" * 64,
                                                                     "classes": full_classes(("1" if avatar_id.endswith("p2") else "2") * 64)})


def full_classes(fx="2" * 64, **over):
    return {"fx_controller": fx, "model": "3" * 64, "material:x": "4" * 64, "renderers": "5" * 64, "descriptor": "6" * 64, "physbones": "7" * 64, **over}


def test_a_controller_repair_runs_once_through_the_launch_step_and_leaves_a_receipt_awaiting_verification(cworld):
    w = cworld
    doc = w.call("controller-repair", job=w.cjob, avatar="%s-ship-p1" % PRODUCT, request_id="rq-c1")
    assert doc["state"] == "OK" and doc["stage"] == "AWAITING_VERIFICATION", doc.get("failure")
    assert doc["data"]["measured"]["unity_classes_changed"] == ["fx_controller"] and doc["data"]["successor"]["tag"] == "p2" and len(w.runs) == 1
    rp = (w.repairs / "controller-01.report.json").with_suffix(".execution.json")
    rec = json.loads(rp.read_text("utf-8"))
    assert rec["state"] == "AWAITING_VERIFICATION" and rec["job"]["operation_id"] == doc["operation_id"] and rec["job"]["request_id"] == "rq-c1"
    assert (w.repo / "avatar-projects" / PRODUCT / "ship" / "SHIP-CANDIDATE-p2.json").is_file()                               # the successor's pointer was recorded
    assert json.loads((w.repo / "builds" / "_work" / "ship" / "chain-p2" / "export-receipt.json").read_text("utf-8"))["source_blend"]["sha256"] == w.job["candidate_sha256"]   # the parent's export, bound to the same bytes
    assert (w.repo / "builds" / "_work" / "ship" / "chain-p2" / "export.json").is_file()                                             # and the exporter's report of those bytes, which the readback stage reads (z4j failed there without it)
    again = w.call("controller-repair", job=w.cjob)                                                                              # the same job again reads its receipt, runs nothing
    assert again["operation_id"] == doc["operation_id"] and again["stage"] == "AWAITING_VERIFICATION" and len(w.runs) == 1
    d = OWN.launch_dir(w.repo, PRODUCT)
    assert not d.is_dir() or not list(d.glob("*.json"))                                                                          # the recorded outcome ended the launch registration
    assert ST.reservations(w.repo)["live"] and ST.reservations(w.repo)["live"][0]["need_gb"] == 0.0                              # the job's reservation stays open for its closing report, reserving nothing more
    from factory.avatar import defect_inventory as DI
    rows = [r for r in DI._jsonl(w.repo / DI.RC.STORE) if r.get("event") == "attempt" and (r.get("attempt") or {}).get("method") == CR.METHOD]
    assert rows and rows[-1]["attempt"]["outcome"] == "unverified"                                                              # the attempt is in the defect store


def test_a_controller_repair_is_refused_for_the_wrong_candidate_a_rejected_parent_or_a_used_tag(cworld):
    w = cworld
    bad = dict(w.cjob, candidate_sha256="1" * 64)
    doc = w.call("controller-repair", job=bad, avatar="%s-ship-p1" % PRODUCT)
    assert doc["state"] == "REFUSED" and cat(doc) == "WRONG_CANDIDATE" and w.runs == []
    ship = w.repo / "avatar-projects" / PRODUCT / "ship"
    (ship / "SHIP-CANDIDATE-p2.json").write_text(json.dumps({"schema": "af-pc-master-pointer/2", "current_sha256": "2" * 64, "succeeds": {"tag": "p1"}}), "utf-8")
    used = w.call("controller-repair", job=w.cjob)
    assert used["state"] == "REFUSED" and "already has a ship pointer" in used["failure"]["detail"] and w.runs == []
    (ship / "SHIP-CANDIDATE-p2.json").unlink()
    ptr = json.loads((ship / "SHIP-CANDIDATE-p1.json").read_text("utf-8"))
    ptr["lead_disposition"] = {"state": "REJECTED_NOT_RETAINED", "by": "lead", "reason": "fixture"}
    (ship / "SHIP-CANDIDATE-p1.json").write_text(json.dumps(ptr), "utf-8")
    rej = w.call("controller-repair", job=w.cjob)
    assert rej["state"] == "REFUSED" and "recorded rejected" in rej["failure"]["detail"] and w.runs == []
    assert not (w.repairs / "controller-01.report.execution.json").exists()


def test_a_controller_repair_is_under_the_same_authority_as_every_launch(cworld):
    w = cworld
    declare(w.repo, interface="studio", interface_session="elsewhere")
    doc = w.call("controller-repair", job=w.cjob)
    assert doc["state"] == "REFUSED" and cat(doc) == "POLICY_REFUSED" and "held by the studio" in doc["failure"]["detail"] and w.runs == []
    with OWN.acting_as("studio", "elsewhere"):
        ok = w.call("controller-repair", job=w.cjob)
    assert ok["state"] == "OK" and len(w.runs) == 1


def test_a_failed_chain_leaves_a_failed_receipt_and_the_parent_untouched(cworld, monkeypatch):
    w = cworld

    class Broken(FakeChain):
        def run(self, stages):
            raise RuntimeError("Unity build failed: compile error in AFFx.cs")
    monkeypatch.setattr(OPS.B, "run_controller_repair",
                        lambda repo_, bound: CR.run(repo_, bound, log=lambda *a: None, chain_factory=lambda: Broken(repo_, bound)), raising=False)
    doc = w.call("controller-repair", job=w.cjob)
    assert doc["state"] == "FAILED" and "compile error" in doc["failure"]["detail"] and doc["candidate"]["sha256"] == w.job["candidate_sha256"]
    rec = json.loads((w.repairs / "controller-01.report.execution.json").read_text("utf-8"))
    assert rec["state"] == "REPAIR_FAILED" and ST.reservations(w.repo)["live"] == []
    ptr = json.loads((w.repo / "avatar-projects" / PRODUCT / "ship" / "SHIP-CANDIDATE-p1.json").read_text("utf-8"))
    assert ptr["current_sha256"] == w.job["candidate_sha256"] and "lead_disposition" not in ptr                                 # the parent is as it was


def test_a_prepared_descriptor_may_carry_a_controller_repair(cworld, monkeypatch):
    from factory.avatar import active_mission as AM
    w = cworld
    monkeypatch.setattr(AM, "derive", lambda *a, **k: {"status": "CURRENT", "plan": {"id": "plan-fixture"}, "candidate": {"sha256": w.job["candidate_sha256"]}})
    doc = {"schema": "af-prepared-operation/1", "label": "banner raise correctives at walking angles", "subject": {"product": PRODUCT, "candidate": {"tag": "p1", "sha256": w.job["candidate_sha256"]}},
           "operation": "controller-repair", "args": {"job": w.cjob, "avatar": "%s-ship-p1" % PRODUCT}, "scope": "the FX controller only", "authority_reference": "lane 4 / lz-banner-burial"}
    path = w.repo / "prepared-controller.json"
    path.write_text(json.dumps(doc), "utf-8")
    p = PREP.Prepared(w.repo, path)
    assert p.problem is None, p.problem
    assert p.receipt() == (w.repairs / "controller-01.report.json").with_suffix(".execution.json") and p.has_artifacts() is False
    from factory.ops import jobs as J
    assert p.operation_id == J.operation_id("controller-repair", {"job": w.cjob}, w.job["candidate_sha256"])                  # the id the executor binds into its receipt (it was derived under the finish-repair name)
    doc_run = w.call("controller-repair", job=w.cjob, avatar="%s-ship-p1" % PRODUCT)
    assert doc_run["operation_id"] == p.operation_id
    wrong = dict(doc, args={"job": dict(w.cjob, parent_tag="p0"), "avatar": "%s-ship-p1" % PRODUCT})
    path.write_text(json.dumps(wrong), "utf-8")
    assert "selected candidate's tag" in str(PREP.Prepared(w.repo, path).problem)


# =========================================================================== 'built and measured' is a claim: missing evidence keeps the job INCOMPLETE
@pytest.mark.parametrize("omit,expect", [("pose", "pose lhip30 has no garment measurement"), ("dump", "pose lhip30 has no vertex dump"), ("done", "no completion marker"),
                                         ("fx", "output file missing"), ("walk", "output file missing")])
def test_a_run_that_left_any_requested_measurement_or_output_out_stays_incomplete(cworld, monkeypatch, omit, expect):
    w = cworld

    class Partial(FakeChain):
        pass
    Partial.omit = (omit,)
    monkeypatch.setattr(OPS.B, "run_controller_repair", lambda repo_, bound: (w.runs.append(bound), CR.run(repo_, bound, log=lambda *a: None, chain_factory=lambda: Partial(repo_, bound)))[1], raising=False)
    doc = w.call("controller-repair", job=w.cjob)
    assert doc["state"] == "FAILED" and cat(doc) == "MISSING_ARTIFACT" and doc["stage"] == "INCOMPLETE" and expect in doc["failure"]["detail"] and "NOT measured" in doc["summary"]
    rec = json.loads((w.repairs / "controller-01.report.execution.json").read_text("utf-8"))
    assert rec["state"] == "INCOMPLETE" and any(expect in m for m in rec["missing"])
    again = w.call("controller-repair", job=w.cjob)                                                                              # never resumed: the same job reads its incomplete receipt
    assert again["stage"] == "INCOMPLETE" and len(w.runs) == 1


@pytest.mark.parametrize("which", ["successor", "parent"])
def test_an_unresolved_or_missing_unity_identity_keeps_the_job_incomplete(cworld, monkeypatch, which):
    from tools.phase import lord_z_mission_handlers as H
    w = cworld

    def assembly(cfg, avatar_id):
        mine = avatar_id.endswith("p2")
        if (which == "successor") == mine:
            return {"assembly_sha256": "a" * 64, "classes": full_classes("UNRESOLVED")}
        return {"assembly_sha256": "b" * 64, "classes": full_classes()}
    monkeypatch.setattr(H, "unity_assembly", assembly)
    doc = w.call("controller-repair", job=w.cjob)
    assert doc["state"] == "FAILED" and doc["stage"] == "INCOMPLETE" and ("%s's Unity assembly identity is unresolved for: fx_controller" % which) in doc["failure"]["detail"]
    monkeypatch.setattr(H, "unity_assembly", lambda cfg, avatar_id: None if (which == "successor") == avatar_id.endswith("p3") else {"assembly_sha256": "b" * 64, "classes": full_classes()})
    nxt = dict(w.cjob, tag="p3", report=str(w.repairs / "controller-03.report.json"))
    doc = w.call("controller-repair", job=nxt)
    assert doc["stage"] == "INCOMPLETE" and ("%s's Unity assembly identity is missing" % which) in doc["failure"]["detail"]


def test_a_stale_measurement_from_before_this_job_is_not_a_measurement(cworld, monkeypatch, tmp_path):
    """A garment file and completion marker older than the job (a re-used directory, a copied run) do not count, whatever they say."""
    import os
    import time
    w = cworld

    class Stale(FakeChain):
        def unity(self, method, name, args, **kw):
            super().unity(method, name, args, **kw)
            old = time.time() - 3600
            for f in (self.work / "midraise" / "garment.json", self.work / "midraise" / "DONE.json"):
                os.utime(f, (old, old))
    monkeypatch.setattr(OPS.B, "run_controller_repair", lambda repo_, bound: CR.run(repo_, bound, log=lambda *a: None, chain_factory=lambda: Stale(repo_, bound)), raising=False)
    doc = w.call("controller-repair", job=w.cjob)
    assert doc["stage"] == "INCOMPLETE" and "predates this job" in doc["failure"]["detail"]


def test_a_marker_of_another_candidate_or_an_unfinished_run_is_not_a_measurement(cworld, monkeypatch):
    w = cworld

    class Wrong(FakeChain):
        def unity(self, method, name, args, **kw):
            super().unity(method, name, args, **kw)
            (self.work / "midraise" / "DONE.json").write_text(json.dumps({"status": "FAILED", "avatar_id": "lord-z-ship-other", "candidate_sha256": "9" * 64}), "utf-8")
    monkeypatch.setattr(OPS.B, "run_controller_repair", lambda repo_, bound: CR.run(repo_, bound, log=lambda *a: None, chain_factory=lambda: Wrong(repo_, bound)), raising=False)
    doc = w.call("controller-repair", job=w.cjob)
    d = doc["failure"]["detail"]
    assert doc["stage"] == "INCOMPLETE" and "names candidate 999999999999" in d and "names avatar lord-z-ship-other" in d and "not COMPLETED" in d


# =========================================================================== recovery: a dead bridge is not a dead worker
def _interrupted(w, monkeypatch):
    """The state z4k was left in: launch registered by a dispatcher that is gone, receipt PREPARED, stage logs on disk."""
    op_id = CR.op_key(w.cjob)
    rp = CR.receipt_path(w.repo, w.cjob)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps({"state": "PREPARED", "job": {**w.cjob, "operation_id": op_id}}), "utf-8")
    d = OWN.launch_dir(w.repo, PRODUCT)
    d.mkdir(parents=True, exist_ok=True)
    (d / (op_id + ".json")).write_text(json.dumps({"schema": "af-launch-registration/1", "operation_id": op_id, "product": PRODUCT, "receipt": str(rp), "label": "controller:%s:%s" % (PRODUCT, w.cjob["defect_id"]),
                                                   "pid": 999999, "proc_start": "gone"}), "utf-8")
    logs = w.repo / "builds" / "_avatar" / ("%s-ship-p2" % PRODUCT) / "chain-logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "compile-preflight.log").write_text("x", "utf-8")
    monkeypatch.setattr(CR, "unity_lease_held", lambda repo: False)
    monkeypatch.setattr(CR, "unity_for_project", lambda project, command_lines=None: [])
    return op_id, rp, logs, d / (op_id + ".json")


def test_a_dead_bridge_does_not_allow_resolution_while_the_jobs_unity_worker_lives(cworld, monkeypatch):
    from tools.runtime_probe import unity_run as UR
    w = cworld
    op_id, rp, logs, reg = _interrupted(w, monkeypatch)
    (logs / "active-unity-r1.json").write_text(json.dumps({"run_id": "r1", "editor_pid": os.getpid(), "proc_start": UR_proc_start(), "method": "AFFx.Build", "started_utc": "t"}), "utf-8")
    st = OWN.launch_state(w.repo, reg)
    assert st["state"] == OWN.IN_FLIGHT and "still running" in st["why"]
    got = OWN.resolve_launch(w.repo, PRODUCT, op_id, by="lead", reason="the bridge is dead")
    assert got["state"] == "REFUSED" and OWN.resolved_operation(w.repo, op_id) is None
    assert UR.active_editors(logs)["live"][0]["run_id"] == "r1"
    (logs / "active-unity-r1.json").write_text(json.dumps({"run_id": "r1", "editor_pid": 999999, "proc_start": "gone", "method": "AFFx.Build"}), "utf-8")   # that Editor has ended
    assert OWN.launch_state(w.repo, reg)["state"] == OWN.UNCERTAIN


@pytest.mark.parametrize("what,expect", [("project", "project open"), ("lease", "writer lease"), ("list", "cannot be read"), ("lease_unknown", "cannot be read")])
def test_an_editor_on_the_project_a_held_lease_or_an_unreadable_host_also_refuses_resolution(cworld, monkeypatch, what, expect):
    w = cworld
    op_id, rp, logs, reg = _interrupted(w, monkeypatch)
    if what == "project":
        monkeypatch.setattr(CR, "unity_for_project", lambda project, command_lines=None: ["123 Unity.exe -projectPath x"])
    elif what == "lease":
        monkeypatch.setattr(CR, "unity_lease_held", lambda repo: True)
    elif what == "list":
        monkeypatch.setattr(CR, "unity_for_project", lambda project, command_lines=None: None)
    else:
        monkeypatch.setattr(CR, "unity_lease_held", lambda repo: None)
    assert OWN.launch_state(w.repo, reg)["state"] == OWN.IN_FLIGHT
    got = OWN.resolve_launch(w.repo, PRODUCT, op_id, by="lead", reason="r")
    assert got["state"] == "REFUSED" and expect in got["why"][0] and OWN.resolved_operation(w.repo, op_id) is None


def test_an_interrupted_job_reports_its_stage_receipts_is_resolved_explicitly_and_is_never_resubmitted(cworld, monkeypatch):
    w = cworld
    op_id, rp, logs, reg = _interrupted(w, monkeypatch)
    (logs / "run-manifest-a.json").write_text(json.dumps({"method": "AFToggles.Build", "status": "COMPLETED", "identity": {"operation": "toggles"}}), "utf-8")
    st = CR.reconcile(w.repo, rp)
    assert st["state"] == "INTERRUPTED" and st["stage_receipts"][0]["status"] == "COMPLETED" and st["last_stage"] == "compile-preflight" and st["unity_lease_held"] is False
    assert OWN.launch_state(w.repo, reg)["state"] == OWN.UNCERTAIN
    declare(w.repo)
    monkeypatch.setenv("AF_MISSION_NO_HOST_PROBE", "1")
    blocked = OWN.hand_over(w.repo, to_interface="studio", to_session="s", by="x", reason="y", products=[PRODUCT])
    assert blocked["state"] == "REFUSED" and op_id in blocked["why"][0]                                    # uncertain work blocks a handover until it is resolved
    assert OWN.resolve_launch(w.repo, PRODUCT, op_id, by="the terminal Lead (fixture)", reason="interrupted; no worker; nothing measured")["state"] == "RESOLVED"
    assert json.loads(rp.read_text("utf-8"))["state"] == "PREPARED" and w.runs == []                        # the receipt stays what it is; nothing ran
    (rp).unlink()                                                                                          # even with the receipt gone the resolved operation never dispatches again
    again = w.call("controller-repair", job=w.cjob)
    assert again["state"] == "REFUSED" and "explicitly resolved" in again["failure"]["detail"] and w.runs == []


# =========================================================================== the dump is a measurement of this run, not a file with the right name
def _with(cworld, monkeypatch, after):
    class Broken(FakeChain):
        def unity(self, method, name, args, **kw):
            super().unity(method, name, args, **kw)
            if name == "midraise":
                after(self)
    monkeypatch.setattr(OPS.B, "run_controller_repair", lambda repo_, bound: CR.run(repo_, bound, log=lambda *a: None, chain_factory=lambda: Broken(repo_, bound)), raising=False)
    return cworld.call("controller-repair", job=cworld.cjob)


def _dump(ch, pose="lhip30"):
    return ch.work / "midraise" / "dump" / ("%s_driven_V.f32" % pose)


def test_the_measuring_run_declares_every_file_the_verdict_reads(cworld, monkeypatch):
    chains = []

    class Keep(FakeChain):
        def __init__(self, *a):
            super().__init__(*a)
            chains.append(self)
    monkeypatch.setattr(OPS.B, "run_controller_repair", lambda repo_, bound: CR.run(repo_, bound, log=lambda *a: None, chain_factory=lambda: Keep(repo_, bound)), raising=False)
    doc = cworld.call("controller-repair", job=cworld.cjob)
    assert doc["stage"] == "AWAITING_VERIFICATION"
    assert {o.name for o in chains[0].declared} == {"garment.json", "geometry.json", "rest_driven_V.f32", "lhip30_driven_V.f32"}


def test_an_empty_dump_stays_incomplete(cworld, monkeypatch):
    doc = _with(cworld, monkeypatch, lambda ch: _dump(ch).write_bytes(b""))
    assert doc["stage"] == "INCOMPLETE" and "pose lhip30's vertex dump is empty" in doc["failure"]["detail"]


def test_a_stale_dump_stays_incomplete(cworld, monkeypatch):
    import os
    import time
    doc = _with(cworld, monkeypatch, lambda ch: os.utime(_dump(ch), (time.time() - 3600, time.time() - 3600)))
    assert doc["stage"] == "INCOMPLETE" and "pose lhip30's vertex dump predates this job" in doc["failure"]["detail"]


@pytest.mark.parametrize("size", [12, 13, 36])
def test_a_dump_of_the_wrong_size_for_the_mesh_stays_incomplete(cworld, monkeypatch, size):
    doc = _with(cworld, monkeypatch, lambda ch: _dump(ch).write_bytes(b"\x01" * size))
    assert doc["stage"] == "INCOMPLETE" and ("vertex dump is %d bytes, not 24" % size) in doc["failure"]["detail"]


@pytest.mark.parametrize("bytes_,why", [(bytes(24), "all zeros"), (b"\x00\x00\xc0\x7f" * 6, "not finite")])
def test_a_dump_of_the_right_size_that_holds_no_coordinates_stays_incomplete(cworld, monkeypatch, bytes_, why):
    doc = _with(cworld, monkeypatch, lambda ch: _dump(ch).write_bytes(bytes_))
    assert doc["stage"] == "INCOMPLETE" and why in doc["failure"]["detail"]


@pytest.mark.parametrize("text,why", [(None, "no geometry record"), ('{"triangles": []}', "names no vertex count"), ('{"vertices": 0}', "names no vertex count")])
def test_no_vertex_count_means_no_dump_can_be_checked(cworld, monkeypatch, text, why):
    def after(ch):
        g = ch.work / "midraise" / "dump" / "geometry.json"
        g.unlink() if text is None else g.write_text(text, "utf-8")
    doc = _with(cworld, monkeypatch, after)
    assert doc["stage"] == "INCOMPLETE" and why in doc["failure"]["detail"]


def test_a_dump_replaced_after_the_run_is_not_the_bound_measurement(cworld, monkeypatch):
    import struct
    doc = _with(cworld, monkeypatch, lambda ch: _dump(ch).write_bytes(struct.pack("<6f", 9, 9, 9, 9, 9, 9)))
    assert doc["stage"] == "INCOMPLETE" and "lhip30_driven_V.f32 is not the bytes bound to the measuring run" in doc["failure"]["detail"]


def _edit_manifest(ch, **over):
    f = ch.work / "chain-logs" / "run-manifest-r1.json"
    f.write_text(json.dumps({**json.loads(f.read_text("utf-8")), **over}), "utf-8")


@pytest.mark.parametrize("over,why", [({"binding": {"status": "UNBOUND", "files": []}}, "not bound to it (UNBOUND)"), ({"binding": None}, "not bound to it (no binding)"),
                                      ({"status": "COMPLETION_UNCONFIRMED"}, "not a completed AFGarment.Run"), ({"method": "AFCapture.Run"}, "not a completed AFGarment.Run"),
                                      ({"identity": {"avatar_id": "other"}}, "names avatar other"), ({"started": 1.0}, "started before this job")])
def test_a_measuring_run_the_host_did_not_bind_is_not_a_measurement(cworld, monkeypatch, over, why):
    doc = _with(cworld, monkeypatch, lambda ch: _edit_manifest(ch, **over))
    assert doc["stage"] == "INCOMPLETE" and why in doc["failure"]["detail"]


def test_a_marker_naming_a_run_with_no_manifest_binds_nothing(cworld, monkeypatch):
    doc = _with(cworld, monkeypatch, lambda ch: (ch.work / "chain-logs" / "run-manifest-r1.json").unlink())
    assert doc["stage"] == "INCOMPLETE" and "has no readable run manifest" in doc["failure"]["detail"]


def test_a_measuring_run_that_fails_leaves_the_job_incomplete_not_a_repair_verdict(cworld, monkeypatch):
    from tools.phase import ship_finish_chain as SC

    class Refused(FakeChain):
        def unity(self, method, name, args, **kw):
            if name == "midraise":
                raise SC.ChainError("unity job midraise failed: REFUSED_RESOURCES available RAM 3.0 GB")
            super().unity(method, name, args, **kw)
    monkeypatch.setattr(OPS.B, "run_controller_repair", lambda repo_, bound: CR.run(repo_, bound, log=lambda *a: None, chain_factory=lambda: Refused(repo_, bound)), raising=False)
    doc = cworld.call("controller-repair", job=cworld.cjob)
    assert doc["stage"] == "INCOMPLETE" and "the measuring run did not complete" in doc["failure"]["detail"] and "NOT measured" in doc["summary"]


# =========================================================================== the identities are the expected ones, not whichever keys happen to exist
@pytest.mark.parametrize("who", ["successor", "parent"])
def test_a_controller_only_identity_stays_incomplete(cworld, monkeypatch, who):
    from tools.phase import lord_z_mission_handlers as H

    def assembly(cfg, avatar_id):
        mine = avatar_id.endswith("p2")
        full = full_classes(("1" if mine else "2") * 64)
        return {"assembly_sha256": "a" * 64, "classes": {"fx_controller": full["fx_controller"]} if (who == "successor") == mine else full}
    monkeypatch.setattr(H, "unity_assembly", assembly)
    d = cworld.call("controller-repair", job=cworld.cjob)
    assert d["stage"] == "INCOMPLETE" and ("the %s's Unity assembly identity has no: model, renderers, descriptor, physbones, material:x" % who) in d["failure"]["detail"]


@pytest.mark.parametrize("gone", ["model", "renderers", "material:x"])
def test_any_one_expected_identity_missing_on_both_sides_is_noticed(cworld, monkeypatch, gone):
    """Comparing two records cannot see this: the class is absent from both, so nothing 'changed'."""
    from tools.phase import lord_z_mission_handlers as H

    def assembly(cfg, avatar_id):
        c = full_classes(("1" if avatar_id.endswith("p2") else "2") * 64)
        c.pop(gone)
        return {"assembly_sha256": "a" * 64, "classes": c}
    monkeypatch.setattr(H, "unity_assembly", assembly)
    d = cworld.call("controller-repair", job=cworld.cjob)
    assert d["stage"] == "INCOMPLETE" and ("has no: %s" % gone) in d["failure"]["detail"]


def test_a_class_hashed_over_nothing_identifies_nothing(cworld, monkeypatch):
    """A project with no prefab still has a well-formed `renderers`: the hash of an empty group (z4k's unbuilt project, 2026-11-06)."""
    from tools.phase import lord_z_mission_handlers as H
    monkeypatch.setattr(H, "unity_assembly", lambda cfg, a: {"assembly_sha256": "a" * 64, "classes": full_classes(("1" if a.endswith("p2") else "2") * 64, renderers=CR.EMPTY_CLASS)})
    d = cworld.call("controller-repair", job=cworld.cjob)
    assert d["stage"] == "INCOMPLETE" and "identity is over nothing for: renderers" in d["failure"]["detail"]


def test_an_export_report_that_names_no_materials_stays_incomplete(cworld, monkeypatch):
    doc = _with(cworld, monkeypatch, lambda ch: (ch.cdir / "export.json").write_text('{"object_facts": {}}', "utf-8"))
    assert doc["stage"] == "INCOMPLETE" and "does not say which materials" in doc["failure"]["detail"]


# =========================================================================== reading a finished controller repair back through a prepared descriptor (z4l: KeyError('spec') turned a real result into UNKNOWN)
def _finished_prepared(w, monkeypatch, tmp_receipt_edit=None):
    """A real finished controller repair (the executor's own receipt and successor pointer) and a NEW bridge reading it, as a restart would. Nothing is submitted."""
    from factory.avatar import active_mission as AM
    from factory.ops import service
    monkeypatch.setattr(AM, "derive", lambda *a, **k: {"status": "CURRENT", "plan": {"id": "plan-fixture"}, "candidate": {"sha256": w.job["candidate_sha256"]}})
    doc = {"schema": "af-prepared-operation/1", "label": "banner raise correctives at walking angles", "subject": {"product": PRODUCT, "candidate": {"tag": "p1", "sha256": w.job["candidate_sha256"]}},
           "operation": "controller-repair", "args": {"job": w.cjob, "avatar": "%s-ship-p1" % PRODUCT}, "scope": "the FX controller only", "authority_reference": "lane 4 / lz-banner-burial"}
    path = w.repo / "prepared-controller.json"
    path.write_text(json.dumps(doc), "utf-8")
    first = w.call("controller-repair", job=w.cjob, avatar="%s-ship-p1" % PRODUCT, request_id="prepared-fixture")
    assert first["stage"] == "AWAITING_VERIFICATION", first.get("failure")
    receipt = (w.repairs / "controller-01.report.json").with_suffix(".execution.json")
    if tmp_receipt_edit:
        rec = json.loads(receipt.read_text("utf-8"))
        tmp_receipt_edit(rec)
        receipt.write_text(json.dumps(rec), "utf-8")
    declare(w.repo, interface="studio", interface_session="fixture")
    (w.repo / "factory" / "ops").mkdir(parents=True, exist_ok=True)
    return service.Bridge(w.repo, session="fixture", prepared_operation=path), receipt


def test_a_finished_controller_repair_is_read_back_against_its_declared_blend_and_nothing_runs_again(cworld, monkeypatch):
    w = cworld
    b, receipt = _finished_prepared(w, monkeypatch)
    before = receipt.read_bytes()
    status = b.prepared_status()
    job = status["job"]
    assert job["state"] == "OK" and job["stage"] == "AWAITING_VERIFICATION" and job["failure"] is None
    assert job["data"]["job_state"] == "AWAITING_VERIFICATION" and job["data"]["successor"]["tag"] == "p2" and job["data"]["measured"]["unity_classes_changed"] == ["fx_controller"]
    assert job["candidate"] == {**job["candidate"], "sha256": w.job["candidate_sha256"], "tag": "p1"}      # the parent stays the candidate; the successor holds the same blend bytes and is not named as it
    assert job["operation_id"] == b.prepared.operation_id and job["avatar"]["avatar_id"] == "%s-ship-p1" % PRODUCT
    assert status["enabled"] is False and status["request"]["envelope"]["state"] == "OK"                  # recovered, and never offered again
    assert b.submit_prepared({}, status["descriptor_sha256"], wait_s=1)[1]["envelope"]["stage"] == "AWAITING_VERIFICATION"
    assert len(w.runs) == 1 and receipt.read_bytes() == before                                             # the read launched nothing and rewrote nothing


def test_an_earlier_unknown_record_of_the_same_request_does_not_outrank_the_executor_receipt(cworld, monkeypatch):
    """z4l's first bridge recorded UNKNOWN because of the reader's own bug. The record stays as history; the receipt decides what is shown."""
    from factory.ops import jobs as J
    w = cworld
    b, _ = _finished_prepared(w, monkeypatch)
    stale = E_unknown(b.prepared)
    acc = b.prepared.acceptance_path()
    acc.parent.mkdir(parents=True, exist_ok=True)
    acc.write_text(json.dumps({"schema": "af-studio-prepared-request/1", "descriptor_sha256": b.prepared.sha256, "state": "DONE",
                               "request": {"request_id": b.prepared.request_id, "operation": "controller-repair", "args_sha256": J.args_digest(b.prepared.args()), "state": "DONE", "operation_id": b.prepared.operation_id, "envelope": stale}}), "utf-8")
    before = acc.read_bytes()
    status = b.prepared_status()
    assert status["request"]["envelope"]["state"] == "OK" and status["job"]["stage"] == "AWAITING_VERIFICATION" and len(w.runs) == 1
    assert acc.read_bytes() == before


def E_unknown(p):
    from factory.ops import envelope as E
    return E.make(p.doc["operation"], p.operation_id, state="UNKNOWN", stage="ACCEPTED_OUTCOME_UNKNOWN", summary="The prepared request has executor evidence, but its exact outcome is unverified. Nothing will be retried.",
                  failure=E.failure("TRANSPORT_UNKNOWN_OUTCOME", "The executor receipt cannot be verified (KeyError)."))


@pytest.mark.parametrize("edit,why", [(lambda r: r.update(output_path=r["output_path"] + ".other.blend"), "names an output outside"),
                                      (lambda r: r.update(output_sha256="f" * 64), "differ from the parent")])
def test_a_controller_receipt_naming_another_output_is_not_a_result(cworld, monkeypatch, edit, why):
    w = cworld
    b, _ = _finished_prepared(w, monkeypatch, edit)
    job = b.prepared_status()["job"]
    assert job["state"] == "UNKNOWN" and cat(job) == "WRONG_CANDIDATE" and why in job["failure"]["detail"]
    assert len(w.runs) == 1


def _verified(w, receipt, state="RETAINED", **over):
    """A verification record and its defect row, as the Lead writes them."""
    import hashlib
    from factory.avatar import defect_inventory as DI
    op = json.loads(receipt.read_text("utf-8"))["job"]["operation_id"]
    rec = {"schema": "af-controller-repair-verification/1", "operation_id": op, "successor": "p2", "parent": "p1", "blend_sha256": w.job["candidate_sha256"], "receipt_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
           "disposition": "%s: fixture" % state, "still_open": "fixture: walk w1 still cut", **over}
    path = w.repo / "verification.json"
    path.write_text(json.dumps(rec), "utf-8")
    row = {"event": "measure", "defect_id": w.job["defect_id"], "candidate_sha256": w.job["candidate_sha256"], "id": "dr-fixture", "measured": {}, "evidence": [{"path": "verification.json", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}]}
    store = w.repo / DI.RC.STORE
    store.parent.mkdir(parents=True, exist_ok=True)
    with store.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + chr(10))
    return path


def _judge(w, state="RETAINED"):
    from factory.recipes import learning as LN
    assert LN.record_disposition(w.repo, PRODUCT, "p2", state, by="lead", reason="fixture reason")["ok"]


@pytest.mark.parametrize("state", ["RETAINED", "REJECTED_NOT_RETAINED"])
def test_a_bound_disposition_is_shown_with_the_result_and_nothing_runs_again(cworld, monkeypatch, state):
    w = cworld
    b, receipt = _finished_prepared(w, monkeypatch)
    assert "lead_disposition" not in b.prepared_status()["job"]["data"]                                    # unjudged until recorded
    before = receipt.read_bytes()
    _verified(w, receipt, state)
    _judge(w, state)
    job = b.prepared_status()["job"]
    assert job["state"] == "OK" and job["stage"] == "AWAITING_VERIFICATION" and job["data"]["job_state"] == "AWAITING_VERIFICATION"  # the executor's state is what it wrote
    assert job["data"]["lead_disposition"]["state"] == state and state in job["summary"] and "not a visual approval" in job["summary"]
    assert job["data"]["verification"]["rollback"] == "p1" and job["data"]["verification"]["successor"] == "p2" and "walk w1" in job["data"]["verification"]["still_open"]
    assert job["data"]["appearance_review"]["state"] == "INTERNAL_REVIEW_REQUIRED"  # disposition does not create a human obligation
    assert job["candidate"]["tag"] == "p1" and len(w.runs) == 1 and receipt.read_bytes() == before


def _pointer(w, tag="p2"):
    return w.repo / "avatar-projects" / PRODUCT / "ship" / ("SHIP-CANDIDATE-%s.json" % tag)


def _edit(path, change):
    doc = json.loads(path.read_text("utf-8"))
    change(doc)
    path.write_text(json.dumps(doc), "utf-8")


@pytest.mark.parametrize("change,why", [
    (lambda d: d.update(current_sha256="f" * 64), "not the job's byte-identical"),
    (lambda d: d.pop("current_sha256"), "not the job's byte-identical"),
    (lambda d: d["succeeds"].update(tag="other"), "not the job's parent p1"),
    (lambda d: d["succeeds"].update(current_sha256="f" * 64), "not the job's parent p1"),
    (lambda d: d.pop("succeeds"), "not the job's parent p1")])
def test_a_disposition_on_a_mismatched_successor_pointer_is_not_this_repairs_outcome(cworld, monkeypatch, change, why):
    w = cworld
    b, receipt = _finished_prepared(w, monkeypatch)
    _verified(w, receipt)
    _judge(w)
    before = receipt.read_bytes()
    _edit(_pointer(w), change)
    job = b.prepared_status()["job"]
    assert job["state"] == "UNKNOWN" and cat(job) == "WRONG_CANDIDATE" and why in job["failure"]["detail"] and "lead_disposition" not in job["data"]
    assert len(w.runs) == 1 and receipt.read_bytes() == before                                             # nothing rewritten, nothing relaunched
    assert "RETAINED" not in job["summary"]


def test_a_disposition_whose_parent_pointer_names_other_bytes_is_refused(cworld, monkeypatch):
    w = cworld
    b, receipt = _finished_prepared(w, monkeypatch)
    _verified(w, receipt)
    _judge(w)
    _edit(_pointer(w, "p1"), lambda d: d.update(current_sha256="f" * 64))
    job = b.prepared_status()["job"]
    assert job["state"] == "UNKNOWN" and "own pointer does not name" in job["failure"]["detail"]


@pytest.mark.parametrize("over,why", [({"successor": "p9"}, "says successor"), ({"parent": "p0"}, "says parent"), ({"blend_sha256": "f" * 64}, "says blend_sha256"), ({"receipt_sha256": "f" * 64}, "says receipt_sha256"),
                                      ({"disposition": "REJECTED_NOT_RETAINED: other"}, "does not state the recorded disposition")])
def test_verification_evidence_for_anything_else_does_not_support_the_disposition(cworld, monkeypatch, over, why):
    w = cworld
    b, receipt = _finished_prepared(w, monkeypatch)
    _verified(w, receipt, **over)
    _judge(w)
    job = b.prepared_status()["job"]
    assert job["state"] == "UNKNOWN" and cat(job) == "WRONG_CANDIDATE" and why in job["failure"]["detail"] and "lead_disposition" not in job["data"]


def test_a_missing_or_edited_verification_record_does_not_support_the_disposition(cworld, monkeypatch):
    w = cworld
    b, receipt = _finished_prepared(w, monkeypatch)
    _judge(w)
    job = b.prepared_status()["job"]
    assert job["state"] == "UNKNOWN" and "no verification record" in job["failure"]["detail"]              # disposition with no evidence at all
    path = _verified(w, receipt)
    assert b.prepared_status()["job"]["state"] == "OK"
    _edit(path, lambda d: d.update(still_open="nothing"))
    job = b.prepared_status()["job"]
    assert job["state"] == "UNKNOWN" and "does not match the hash" in job["failure"]["detail"]
    path.unlink()
    assert b.prepared_status()["job"]["state"] == "UNKNOWN"
    receipt_before = receipt.read_bytes()
    _verified(w, receipt)
    receipt.write_bytes(receipt_before + b" ")                                                             # the receipt the record names is no longer these bytes
    assert "says receipt_sha256" in b.prepared_status()["job"]["failure"]["detail"]


def test_garys_appearance_feedback_replaces_awaiting_review_and_never_reads_as_approval(cworld, monkeypatch):
    w = cworld
    b, receipt = _finished_prepared(w, monkeypatch)
    _verified(w, receipt)
    _judge(w)
    assert b.prepared_status()["job"]["data"]["appearance_review"]["state"] == "INTERNAL_REVIEW_REQUIRED"
    _edit(_pointer(w), lambda d: d.update(appearance_feedback={"state": "AWAITING_GARY", "what": "old pending label"}))
    assert b.prepared_status()["job"]["data"]["appearance_review"]["state"] == "INTERNAL_REVIEW_REQUIRED"
    _edit(_pointer(w), lambda d: d.update(appearance_feedback={"state": "REJECTED_BY_GARY", "what": "bulges"}))
    job = b.prepared_status()["job"]
    assert job["state"] == "OK" and job["data"]["appearance_review"] == {"state": "REJECTED_BY_GARY", "detail": "bulges"}
    assert job["data"]["lead_disposition"]["state"] == "RETAINED" and len(w.runs) == 1                    # the technical record stays as it is
