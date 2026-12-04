"""Exercise the repair dispatch through its real inventory and guarded runner boundary."""
import hashlib
import json
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace

import pytest

from factory.avatar import finish as FIN, blender_lock as BL
from tests.unit.avatar import reference_fixtures as RF
from tools.phase import finish_methods as FM, repair_cycle as RC


@pytest.fixture(autouse=True)
def no_blender_version_process(monkeypatch):
    # Only substitute the external executable probe; these tests never run Blender.
    monkeypatch.setattr(FM,"locate_blender",lambda config: SimpleNamespace(exe=Path("verified-blender.exe")), raising=False)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup_job(tmp_path):
    source = tmp_path / "input.blend"
    source.write_bytes(b"candidate")
    ref = tmp_path / "ref.png"
    ref.write_bytes(b"reference")
    RC.append_event(dict(event="open", product="another-avatar", lineage="repair-1",
        component="collar", defect_id="collar-gap", candidate_sha256=digest(source),
        region="collar", symptom="clips skin", kind="technical", measured={}, hypotheses=[],
        owner="lead", dependencies=[], authority={"scope":"finish", "citation":"user repair request"},
        closure_criterion={"text":"no clipping", "metric":"clip_mm", "op":"<=", "value":0},
        reference_views=[{"path":str(ref), "sha256":digest(ref)}], candidate_views=[]), repo=tmp_path)
    script = tmp_path / "tools/phase/yoke_author.py"
    script.parent.mkdir(parents=True)
    script.write_text("# stand-in writer invoked only at external process boundary")
    policy = tmp_path / "contracts/pipeline/repair-methods.json"
    policy.write_text(json.dumps({"rigid_yoke":{"allowed":{"*": ["yoke_rebuild"]}, "forbidden":[]},
        "implemented":{"yoke_rebuild":"tools.phase.finish_methods:yoke_rebuild"}}))
    job = dict(schema="af-finish-repair/1", product="another-avatar", lineage="repair-1",
        defect_id="collar-gap", candidate_sha256=digest(source), item_class="rigid_yoke",
        defect_kind="CLIPPING", method="yoke_rebuild", spec=dict(blend=str(source),
        out_blend=str(tmp_path / "repaired.blend"), report=str(tmp_path / "report.json"),
        body="AvatarSkin", garment="AvatarClothes", centre_world=[0,0,1], neck_origin=[0,0,1]))
    # yoke_rebuild rebuilds visible geometry, so the job names its region and the region has a reference package (factory.avatar.reference_package.writer_gate_problems).
    # The job is bound to a recorded technical defect, so the stage is scoped_repair and the LEAST package suffices: this candidate and one usable visual reference.
    job["region_change"] = {"region": "collar", "scope": ["collar_surface"], "depends_on": []}
    RF.install(tmp_path, "another-avatar", "collar", job["candidate_sha256"], complete=False)
    return job


def test_actual_dispatch_uses_guarded_runner_and_keeps_result_unverified(tmp_path, monkeypatch):
    job = setup_job(tmp_path)
    calls = []
    def process(cmd, label, **kw):
        calls.append((cmd, kw))
        spec = json.loads(Path(cmd[-1]).read_text())
        Path(spec["out_blend"]).write_bytes(b"repaired candidate")
        Path(spec["report"]).write_text(json.dumps({"invariants":{"ok":True}}))
        return CompletedProcess(cmd, 0, "", "")
    monkeypatch.setattr(BL, "run_registered", process)
    result = FIN.run_repair(tmp_path, job)
    assert result["state"] == "AWAITING_VERIFICATION"
    assert result["output_sha256"] == digest(job["spec"]["out_blend"])
    assert calls[0][1]["repo_root"] == tmp_path
    assert FIN.finish_status(tmp_path, job["product"], job["candidate_sha256"])["state"] == FIN.NOT_COMPLETE
    with pytest.raises(ValueError, match="already executed"):
        FIN.run_repair(tmp_path, job)
    assert len(calls) == 1


@pytest.mark.parametrize("field,value", [("product","foreign"), ("lineage","foreign"), ("candidate_sha256","f"*64), ("method","projection_to_source")])
def test_wrong_subject_or_method_never_launches(tmp_path, monkeypatch, field, value):
    job = setup_job(tmp_path)
    job[field] = value
    monkeypatch.setattr(BL, "run_registered", lambda *a, **k: pytest.fail("launched invalid job"))
    with pytest.raises(ValueError):
        FIN.run_repair(tmp_path, job)


def test_technical_work_does_not_become_another_permission_request(tmp_path):
    job = setup_job(tmp_path)
    status = FIN.finish_status(tmp_path, job["product"], job["candidate_sha256"])
    action = status["next_actions"][0]
    assert action["action"] == "PREPARE_REPAIR"
    assert action["owner"] == "lead"
    assert action["defect_id"] == "collar-gap"


def test_stale_report_is_never_returned_as_current_result(tmp_path, monkeypatch):
    job = setup_job(tmp_path)
    Path(job["spec"]["report"]).write_text('{"ok":true}')
    monkeypatch.setattr(BL, "run_registered", lambda *a, **k: pytest.fail("stale output launched"))
    with pytest.raises(ValueError, match="already exists"):
        FM.run_writer("tools/phase/yoke_author.py", job["spec"], "repair", repo_root=tmp_path)


def test_clean_exit_without_new_candidate_is_failure(tmp_path, monkeypatch):
    job = setup_job(tmp_path)
    monkeypatch.setattr(BL, "run_registered", lambda *a, **k: CompletedProcess(a[0],0,"",""))
    result = FIN.run_repair(tmp_path, job)
    assert result["state"] == "REPAIR_FAILED"
    assert result["returncode"] != 0


def test_failure_continues_to_next_action_without_claiming_closure(tmp_path, monkeypatch):
    job = setup_job(tmp_path)
    monkeypatch.setattr(BL, "run_registered", lambda *a, **k: CompletedProcess(a[0],1,"","refused"))
    result = FIN.run_repair(tmp_path, job)
    assert result["state"] == "REPAIR_FAILED"
    action = FIN.finish_status(tmp_path,job["product"],job["candidate_sha256"])["next_actions"][0]
    assert action["action"] == "REASSESS_REPAIR"
    assert action["tried_methods"] == ["yoke_rebuild"]


def test_cli_refuses_foreign_job_before_writer(tmp_path, monkeypatch, capsys):
    from factory.avatar import cli
    job = setup_job(tmp_path)
    pointer = tmp_path / "avatar-projects/another-avatar/ship/SHIP-CANDIDATE-test.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_text(json.dumps({"current_sha256":"f"*64}))
    manifest = {"provenance":{"master_pointer":str(pointer.relative_to(tmp_path))}}
    monkeypatch.setattr(cli, "_load", lambda *a: manifest)
    monkeypatch.setattr(BL,"run_registered",lambda *a, **k: pytest.fail("foreign job launched"))
    spec = tmp_path / "job.json"
    spec.write_text(json.dumps(job))
    code = cli.main(["--repo-root",str(tmp_path),"finish-repair","another-avatar","--job",str(spec)])
    assert code == 1
    assert json.loads(capsys.readouterr().out)["state"] == "REPAIR_REFUSED"


def test_cli_executes_registered_method_without_a_scratch_launcher(tmp_path, monkeypatch, capsys):
    from factory.avatar import cli
    job = setup_job(tmp_path)
    pointer = tmp_path / "avatar-projects/another-avatar/ship/SHIP-CANDIDATE-test.json"
    pointer.parent.mkdir(parents=True)
    pointer.write_text(json.dumps({"current_sha256":job["candidate_sha256"]}))
    manifest = {"provenance":{"master_pointer":str(pointer.relative_to(tmp_path))}}
    monkeypatch.setattr(cli,"_load",lambda *a: manifest)
    def process(cmd,*a,**k):
        spec = json.loads(Path(cmd[-1]).read_text())
        Path(spec["out_blend"]).write_bytes(b"candidate repaired")
        Path(spec["report"]).write_text('{"invariants":{"ok":true}}')
        return CompletedProcess(cmd,0,"","")
    monkeypatch.setattr(BL,"run_registered",process)
    spec = tmp_path / "job.json"
    spec.write_text(json.dumps(job))
    assert cli.main(["--repo-root",str(tmp_path),"finish-repair","another-avatar","--job",str(spec)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "AWAITING_VERIFICATION"


def test_unrelated_candidate_cannot_borrow_a_defect(tmp_path, monkeypatch):
    job = setup_job(tmp_path)
    unrelated = tmp_path / "other.blend"
    unrelated.write_bytes(b"other candidate with no recorded ancestry")
    job["spec"]["blend"] = str(unrelated)
    job["candidate_sha256"] = digest(unrelated)
    monkeypatch.setattr(BL,"run_registered",lambda *a, **k: pytest.fail("foreign candidate launched"))
    with pytest.raises(ValueError, match="recorded subject|descendant"):
        FIN.run_repair(tmp_path, job)


def test_job_subject_reaches_existing_plan_and_writer_guards(tmp_path, monkeypatch):
    from tools.phase import plan_gate, writer_gate
    job = setup_job(tmp_path)
    store = tmp_path / RC.STORE
    store.write_text(store.read_text().replace('another-avatar','lord-z'))
    job["product"] = "lord-z"
    RF.install(tmp_path, "lord-z", "collar", job["candidate_sha256"], complete=False)        # the renamed product needs its own package: another avatar's is not read for it
    def process(cmd, *a, **k):
        spec = json.loads(Path(cmd[-1]).read_text())
        assert plan_gate.is_gated(cmd)
        assert writer_gate._touches_lord_z(cmd,spec)
        assert spec["product"] == "lord-z"
        return CompletedProcess(cmd,1,"","test refusal")
    monkeypatch.setattr(BL,"run_registered",process)
    assert FIN.run_repair(tmp_path,job)["state"] == "REPAIR_FAILED"


def test_blender_writer_gate_uses_requested_checkout(tmp_path, monkeypatch):
    from tools.phase import plan_gate, writer_gate
    monkeypatch.setattr(plan_gate,"check",lambda *a: None)
    def refuse(cmd,repo_root=None):
        assert repo_root == tmp_path
        raise writer_gate.GateRefused("test gate refusal")
    monkeypatch.setattr(writer_gate,"grant",refuse)
    monkeypatch.setattr(BL.subprocess,"Popen",lambda *a,**k: pytest.fail("refused writer launched"))
    with pytest.raises(writer_gate.GateRefused,match="test gate refusal"):
        BL.run_registered(["blender","-b"],"test",repo_root=tmp_path)


def test_post_launch_invariant_failure_is_recorded_as_failed_attempt(tmp_path, monkeypatch):
    from tools.phase import writer_invariants as WI
    job = setup_job(tmp_path)
    def process(cmd, *a, **k):
        Path(job["spec"]["out_blend"]).write_bytes(b"bad output")
        raise WI.InvariantRefused("outside-scope geometry changed")
    monkeypatch.setattr(BL,"run_registered",process)
    result = FIN.run_repair(tmp_path,job)
    assert result["state"] == "REPAIR_FAILED"
    action = FIN.finish_status(tmp_path,job["product"],job["candidate_sha256"])["next_actions"][0]
    assert action["action"] == "REASSESS_REPAIR"
    assert action["tried_methods"] == ["yoke_rebuild"]


@pytest.mark.parametrize("script", ["yoke_author.py", "tail_hem_weave.py", "lid_sheet_texel.py"])
def test_real_registered_invariant_profile_cannot_be_silently_skipped(tmp_path, script):
    from tools.phase import writer_invariants as WI
    root = Path(__file__).resolve().parents[3]
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"report":str(tmp_path / "missing.json")}))
    cmd = ["blender","--python",str(root / "tools/phase" / script),"--",str(spec)]
    assert WI.post_run_problems(cmd,root), "production profile was declared but never enforced"


def test_result_ingestion_refuses_untyped_evidence_without_appending(tmp_path):
    job = setup_job(tmp_path)
    report = tmp_path / "claims.json"
    report.write_text('{"PASS":true}')
    event = {k:job[k] for k in ("product","lineage","defect_id","candidate_sha256")}
    event.update(event="closure", component="collar", closure={"measured":{"clip_mm":0},
        "evidence":[{"path":str(report),"sha256":digest(report)}]})
    store = tmp_path / RC.STORE
    before = store.read_bytes()
    with pytest.raises(ValueError,match="measurement|typed"):
        FIN.record_repair_result(tmp_path,event)
    assert store.read_bytes() == before


def test_result_ingestion_closes_only_with_bound_measurement(tmp_path):
    from factory.avatar import defect_inventory as DI
    job = setup_job(tmp_path)
    base = json.loads((tmp_path / RC.STORE).read_text())
    candidate = Path(job["spec"]["blend"])
    doc = {"schema":"af-evidence/1","type":"MEASUREMENT","tool":"fixture-measure",
        "run_utc":"2026-10-29T00:00:00Z", "subject":{k:base[k] for k in
        ("product","lineage","component","defect_id","candidate_sha256")},
        "covers":{job["defect_id"]:{"verdict":"PASS","measured":{"clip_mm":0},
        "criterion_sha256":DI.criterion_sha256(base["closure_criterion"])}}}
    doc["subject"].update(candidate={"path":str(candidate),"sha256":digest(candidate)},
        sources={r["path"]:r["sha256"] for r in base["reference_views"]})
    report = tmp_path / "measured.json"
    report.write_text(json.dumps(doc))
    event = {k:base[k] for k in ("product","lineage","component","defect_id","candidate_sha256")}
    event.update(event="closure",closure={"measured":{},"evidence":[{"path":str(report),"sha256":digest(report)}]})
    result = FIN.record_repair_result(tmp_path,event)
    assert result["state"] == "DEFECT_VERIFIED"
    assert FIN.finish_status(tmp_path,job["product"],job["candidate_sha256"])["technical_open"] == []


def test_method_uses_configured_pin_and_explicit_avatar_objects(tmp_path, monkeypatch):
    job = setup_job(tmp_path)
    called = []
    def locator(config):
        called.append(config)
        return SimpleNamespace(exe=tmp_path / "pinned-blender.exe")
    def process(cmd,*a,**k):
        assert cmd[0] == str(tmp_path / "pinned-blender.exe")
        return CompletedProcess(cmd,1,"","fixture")
    monkeypatch.setattr(FM,"locate_blender",locator)
    monkeypatch.setattr(BL,"run_registered",process)
    FIN.run_repair(tmp_path,job)
    assert called == [tmp_path / "config/factory.toml"]


def test_generic_dispatch_cannot_fall_back_to_lord_z_object_names(tmp_path, monkeypatch):
    job = setup_job(tmp_path)
    del job["spec"]["body"]
    monkeypatch.setattr(BL,"run_registered",lambda *a,**k: pytest.fail("implicit avatar object launched"))
    with pytest.raises(ValueError,match="body"):
        FIN.run_repair(tmp_path,job)


def test_pack_authority_comes_from_selected_checkout(tmp_path, monkeypatch):
    from tools.phase import writer_gate as WG
    selected, other = tmp_path / "selected", tmp_path / "other"
    for root, pack in ((selected,"b"*64),(other,"a"*64)):
        project = root / "avatar-projects/lord-z"
        (project / "designs").mkdir(parents=True)
        (project / "PROJECT.json").write_text(json.dumps({"route":{"custom_construction_scopes":[
            {"id":WG.PACK_SCOPE,"set_by":"Gary","covers":["reconstruct_garment"]}]}}))
        (project / "designs/design-pack-approvals.json").write_text(json.dumps({"packs":{
            "collar":{"status":"APPROVED","approved_by":"Gary","pack_sha256":pack}}}))
    registry = selected / "contracts/pipeline/writer-gate.json"
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({"scripts":{"tools/phase/yoke_author.py":{"class":"visible_geometry"}}}))
    receipt = tmp_path / "derivation.json"
    receipt.write_text(json.dumps({"product":"lord-z","component":"collar","pack_sha256":"a"*64}))
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"product":"lord-z","derivation":{
        "kind":WG.PACK_KIND,"source_sha256":"a"*64,"receipt":str(receipt)}}))
    monkeypatch.setattr(WG,"REPO",other)
    monkeypatch.setattr(WG,"_run_started",lambda *a,**k: {})
    monkeypatch.delenv("AF_WRITER_GATE",raising=False)
    cmd = ["blender","--python",str(selected / "tools/phase/yoke_author.py"),"--",str(spec)]
    with pytest.raises(WG.GateRefused,match="approved pack hash"):
        WG.grant(cmd,repo_root=selected)
