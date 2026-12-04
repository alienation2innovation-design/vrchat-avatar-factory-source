"""The fidelity records (face_fidelity_record) and the stage wrapper's live preconditions.  Host only, SYNTHETIC fixtures only: the scratch repo of test_face_records_live.py with the
synthetic head world of fidelity_fixtures.py on top.  Nothing here is Relay geometry or Relay evidence, and the real registry is untouched.

Reader-side acceptance (a registered tool + launcher + ledger row) is exercised in test_fidelity_launcher_e2e.py; here the records are checked as pure documents."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.qa import face_fidelity as FF
from factory.qa import face_fidelity_record as REC
from factory.qa import face_records as FR
from tests.unit.chronicle.region_glb import NODES_COMPLETE, make_glb
from tests.unit.qa import fidelity_fixtures as X
from tests.unit.qa import test_face_records_live as T

BASE = "builds/_work/relay-v1"
SYN = f"{BASE}/synthetic-control"
PLAN, WRITER = T.PLAN, T.WRITER


@pytest.fixture
def world(tmp_path, monkeypatch):
    root = T.build_repo(tmp_path, monkeypatch)
    env = X.build_env(root)                                    # overwrites the scratch contract/source with the synthetic GLB world (operational, frozen captures)
    return SimpleNamespace(root=root, env=env)


def _measure(w, **over):
    return X.measure(w.env, out_dir=w.root / BASE / "m" / "captures", **over)


def _paths(w, d="out"):
    base = w.root / (SYN if d.startswith("syn") else BASE) / d
    return dict(record_path=base / "op.json", invocation_path=base / "inv.json", receipt_path=base / "fidelity-receipt.json")


def _write(w, result, d="out", **over):
    kw = dict(product="relay", lineage="relay-v1", plan_id=PLAN, writer_id=WRITER, operation_id="op-1", **_paths(w, d))
    kw.update(over)
    return REC.write_fidelity_records(w.root, result, **kw)


def _tree(root):
    return sorted(p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file())


def _load(w, ref):
    return json.loads((w.root / ref["path"]).read_text("utf-8"))


# ------------------------------------------------------------------ positive
def test_records_are_written_validated_and_agree(world):
    res = _measure(world)
    refs = _write(world, res)
    rec, rcp = _load(world, refs["record"]), _load(world, refs["receipt"])
    assert REC.record_problems(rec) == [] and REC.receipt_problems(rcp, rec) == []
    assert rec["kind"] == "fidelity" and rec["stage"] == FR.FIDELITY_STAGE == REC.FIDELITY_STAGE
    assert [i["role"] for i in rec["inputs"]] == ["candidate", "source", "capture_manifest"] and [o["role"] for o in rec["outputs"]] == ["evidence"]
    out = rec["outputs"][0]
    assert out["json_pointer"] == "evidence" and out["path"] == refs["receipt"]["path"] and out["sha256"] == FR._canon_sha(rcp["evidence"])
    assert rcp["operation_record"] == refs["record"] and rec["invocation"] == refs["invocation"]
    assert rcp["candidate"] == res["candidate"] and rcp["source"] == res["source"] and rcp["capture_manifest"] == res["capture_manifest"]
    assert rcp["synthetic_control"] is False and rec["parameters"]["synthetic_control"] is False


def test_the_receipt_carries_numbers_and_no_verdict_boolean(world):
    refs = _write(world, _measure(world))
    rcp = _load(world, refs["receipt"])
    assert REC._bools(rcp["evidence"]) == [] and REC._bools(rcp["thresholds"]) == []
    assert not [k for k in rcp if k in ("ok", "passed", "pass", "verdict", "state", "result_kind")]


def test_the_scaffold_registry_tool_identity_is_recorded_when_one_is_registered(world):
    refs = _write(world, _measure(world))
    rec = _load(world, refs["record"])
    assert rec["tool"]["name"] == "scaffold-fidelity" and rec["tool"]["code_sha256"] == FR._code_sha(world.root, FR.registered_tools(world.root, "fidelity")[0])


def test_writing_is_deterministic(world):
    res = _measure(world)
    a = _write(world, res)
    first = {k: (world.root / v["path"]).read_bytes() for k, v in a.items()}
    b = _write(world, res)
    assert a == b and first == {k: (world.root / v["path"]).read_bytes() for k, v in b.items()}


def test_a_candidate_over_the_frozen_limits_is_recorded_honestly_and_the_reader_numbers_reject_it(world, monkeypatch):
    # perturbed candidate bytes at the candidate path of the same scratch repo
    X.write_glb(world.env["candidate"], X.candidate_parts(flatten=0.9, swap_iris=True))
    res = _measure(world)
    refs = _write(world, res)
    rcp = _load(world, refs["receipt"])
    monkeypatch.setattr(FR, "operation_record_problems", lambda *a, **k: (None, []))      # the ledger is the e2e's business; the numbers are real
    _d, _s, problems = FR.fidelity_receipt_problems(world.root, "relay", world.root / refs["receipt"]["path"])
    assert any("exceeds the frozen limit" in p for p in problems), problems
    assert rcp["evidence"]["cameras"][0]["measurements"]["depth_p95_norm"] > rcp["thresholds"]["matched_view_max"]["depth_p95_norm"]


# ------------------------------------------------------------------ synthetic controls
def test_a_synthetic_control_only_writes_under_a_synthetic_control_path_and_is_never_relay_evidence(world, monkeypatch):
    res = _measure(world)
    with pytest.raises(REC.RecordRefused, match="synthetic control may not write"):
        _write(world, res, d="out", synthetic_control=True)
    assert not (world.root / BASE / "out").exists()
    res2 = X.measure(world.env, out_dir=world.root / SYN / "m" / "captures")
    with pytest.raises(REC.RecordRefused, match="synthetic control may not write"):
        _write(world, res2, d="syn-a", synthetic_control=True, receipt_path=world.root / BASE / "fidelity-receipt.json")        # one path outside the directory is enough
    refs = _write(world, res2, d="syn-b", synthetic_control=True)
    assert "synthetic-control" in refs["receipt"]["path"]
    monkeypatch.setattr(FR, "operation_record_problems", lambda *a, **k: (None, []))
    assert any("synthetic control is never Relay evidence" in p for p in FR.fidelity_receipt_problems(world.root, "relay", world.root / refs["receipt"]["path"])[2])


def test_a_real_result_is_never_written_under_the_synthetic_directory(world):
    with pytest.raises(REC.RecordRefused, match="not a synthetic control"):
        _write(world, _measure(world), d="syn-real")


# ------------------------------------------------------------------ must-fail: nothing is written
def _tamper(r, key, sha):
    r["evidence"]["cameras"][0][key]["sha256"] = sha
    r["evidence_sha256"] = FR._canon_sha(r["evidence"])             # a consistent lie about the capture bytes: only the re-hash of the file can catch it


@pytest.mark.parametrize("mutate,why", [
    (lambda r: r.update(state="UNMEASURED"), "not 'MEASURED'"),
    (lambda r: r.pop("evidence"), "lacks 'evidence'"),
    (lambda r: r["evidence"]["cameras"][0]["measurements"].update(depth_p95_norm=True), "finite numbers"),
    (lambda r: r["evidence"]["cameras"][0]["measurements"].update(depth_p95_norm=float("nan")), "finite numbers"),
    (lambda r: r["evidence"]["cameras"][0].update(passed=True), "boolean"),
    (lambda r: r["evidence"].update(ok=True), "boolean"),
    (lambda r: r["evidence"]["normal_continuity"].pop("p99_deg"), "normal_continuity"),
    (lambda r: r["evidence"].update(cameras=[]), "no camera measurements"),
    (lambda r: r.update(evidence_sha256="0" * 64), "evidence_sha256"),
    (lambda r: r.update(thresholds_sha256="0" * 64), "thresholds_sha256"),
    (lambda r: r["thresholds"].update(normal_p99_deg_max=999.0), "thresholds_sha256"),
    (lambda r: r["candidate"].update(sha256="0" * 64), "candidate file"),
    (lambda r: r["source"].update(sha256="1" * 64), "source file"),
    (lambda r: r["capture_manifest"].update(sha256="2" * 64), "capture manifest"),
    (lambda r: _tamper(r, "candidate_capture", "3" * 64), "candidate capture"),
    (lambda r: _tamper(r, "source_capture", "4" * 64), "source capture"),
    (lambda r: r["candidate"].update(path="builds/_work/nope.glb"), "missing"),
])
def test_must_fail__a_bad_measurement_result_writes_nothing(world, mutate, why):
    res = copy.deepcopy(_measure(world))
    mutate(res)
    before = _tree(world.root)
    with pytest.raises(REC.RecordRefused, match=why):
        _write(world, res)
    assert _tree(world.root) == before


def test_must_fail__a_non_object_result_writes_nothing(world):
    before = _tree(world.root)
    with pytest.raises(REC.RecordRefused):
        _write(world, None)
    assert _tree(world.root) == before


# ------------------------------------------------------------------ exact roles are enforced on the record
def _good_record(world):
    return _load(world, _write(world, _measure(world))["record"])


@pytest.mark.parametrize("edit,why", [
    (lambda r: r["inputs"].pop(0), "role 'candidate' is missing"),
    (lambda r: r["inputs"].append(dict(r["inputs"][0])), "duplicated"),
    (lambda r: r["inputs"].append({**r["inputs"][0], "role": "interface"}), "not allowed"),
    (lambda r: r["inputs"].append({**r["inputs"][0], "role": "left_packet"}), "not allowed"),
    (lambda r: r["outputs"].append({**r["outputs"][0], "role": "extra"}), "not allowed"),
    (lambda r: r["outputs"].pop(), "role 'evidence' is missing"),
    (lambda r: r["outputs"].append(dict(r["outputs"][0])), "duplicated"),
    (lambda r: r["outputs"][0].pop("json_pointer"), "json_pointer"),
    (lambda r: r.update(kind="producer"), "kind"),
    (lambda r: r.update(stage="relay_baseline_assemble"), "stage"),
    (lambda r: r["parameters"].pop("thresholds_sha256"), "thresholds_sha256"),
])
def test_must_fail__record_exact_roles_and_bindings(world, edit, why):
    rec = _good_record(world)
    edit(rec)
    assert any(why in p for p in REC.record_problems(rec)), REC.record_problems(rec)


def test_must_fail__a_receipt_that_disagrees_with_its_record(world):
    refs = _write(world, _measure(world))
    rec, rcp = _load(world, refs["record"]), _load(world, refs["receipt"])
    assert REC.receipt_problems(rcp, rec) == []
    for edit in (lambda d: d["candidate"].update(sha256="9" * 64), lambda d: d["evidence"]["normal_continuity"].update(p99_deg=0.5),
                 lambda d: d.update(camera_set_sha256="8" * 64), lambda d: d["operation"].update(operation_id="other")):
        c = copy.deepcopy(rcp)
        edit(c)
        assert REC.receipt_problems(c, rec), edit


# ------------------------------------------------------------------ the stage wrapper's live preconditions (direct calls, no launcher)
def _args(w, d="wrap", **over):
    job = w.root / BASE / "job.json"
    job.parent.mkdir(parents=True, exist_ok=True)
    job.write_text(json.dumps({"product": "relay", "plan_id": PLAN, "writer_id": WRITER}), encoding="utf-8")
    rel = lambda p: Path(p).resolve().relative_to(w.root.resolve()).as_posix()
    out = f"{BASE}/{d}"
    ns = dict(job=rel(job), candidate=rel(w.env["candidate"]), source=rel(w.env["source"]), contract=rel(w.env["contract"]), capture_manifest=rel(w.env["manifest"]),
              out_dir=out, af_operation_record=f"{out}/op.json", af_operation_invocation=f"{out}/inv.json", synthetic_control=False, repo_root=None, threshold_class="source_copy_integrity")
    ns.update(over)
    return SimpleNamespace(**ns)


def _run(w, **over):
    from blender_scripts.authoring import relay_baseline_fidelity as W
    return W.run(_args(w, **over), repo_root=w.root, operation_id="op-w")


def test_the_wrapper_stage_name_is_the_registry_stage():
    from blender_scripts.authoring import relay_baseline_fidelity as W
    assert W.STAGE == FR.FIDELITY_STAGE == REC.FIDELITY_STAGE


def test_the_wrapper_measures_and_writes_records_for_a_real_run(world):
    out = _run(world)
    assert out["synthetic_control"] is False and out["candidate_sha256"] == REC.file_sha(world.env["candidate"])
    rec, rcp = _load(world, out["record"]), _load(world, out["receipt"])
    assert REC.record_problems(rec) == [] and REC.receipt_problems(rcp, rec) == []
    assert Path(world.root / out["receipt"]["path"]).parent.name == "wrap"


def test_must_fail__wrapper_draft_contract_is_unmeasured_and_produces_no_numbers(world):
    doc = json.loads(world.env["contract"].read_text("utf-8"))
    doc.update(status="DRAFT_UNMEASURED", operational_use="REFUSED")
    world.env["contract"].write_text(json.dumps(doc), encoding="utf-8")
    _args(world)                                            # creates the job file
    before = _tree(world.root)
    with pytest.raises(SystemExit, match="UNMEASURED"):
        _run(world)
    assert _tree(world.root) == before                      # not even a capture directory: the refusal comes BEFORE measuring


def test_must_fail__wrapper_refuses_before_measuring_for_each_live_precondition(world):
    from blender_scripts.authoring import relay_baseline_fidelity as W
    cand = world.env["candidate"]
    sha = REC.file_sha(cand)
    # the interface as the candidate
    with pytest.raises(SystemExit, match="interface"):
        _run(world, candidate=T.IFACE_PATH)
    # a region packet
    marker = {"schema": "region-packet/1", "packet_kind": "REGION_ONLY", "authored_sides": ["right"], "result_kind": "FOCUSED_DIAGNOSTIC_PASS", "certifiable": False}
    keep = cand.read_bytes()
    make_glb(cand, ["Relay_RegionWindow", "Relay_RightEye"], marker=marker)
    with pytest.raises(SystemExit, match="region_packet|complete face"):
        _run(world)
    cand.write_bytes(keep)
    # an incomplete face
    make_glb(cand, ["Relay_Body"])
    with pytest.raises(SystemExit, match="complete face"):
        _run(world)
    cand.write_bytes(keep)
    assert REC.file_sha(cand) == sha
    # a ruled candidate
    T._rule(world.root, sha)
    with pytest.raises(SystemExit, match="refusal|ruling"):
        _run(world)
    (world.root / "avatar-projects/relay/candidate-rulings.json").unlink()
    # the interface as the reference
    with pytest.raises(SystemExit, match="approved Meshy source|interface"):
        _run(world, source=T.IFACE_PATH)
    # a source that is not the approved one
    other = world.root / "builds/_vault/src/other.glb"
    X.write_glb(other, X.candidate_parts(flatten=0.5))
    with pytest.raises(SystemExit, match="not the approved"):
        _run(world, source=other.relative_to(world.root).as_posix())
    # a lookalike contract outside the repository's own
    twin = world.root / "contracts/identity/visual/twin.json"
    twin.write_bytes(world.env["contract"].read_bytes())
    with pytest.raises(SystemExit, match="not the repository's visual identity contract"):
        _run(world, contract=twin.relative_to(world.root).as_posix())
    # still measures fine once everything is clean
    assert W.STAGE in _run(world)["stage"]


def test_must_fail__wrapper_synthetic_flag_vs_path_is_checked_before_measuring(world):
    _args(world)
    before = _tree(world.root)
    with pytest.raises(SystemExit, match="synthetic control may not write"):
        _run(world, synthetic_control=True)
    assert _tree(world.root) == before
    with pytest.raises(SystemExit, match="synthetic-control"):
        _run(world, out_dir=f"{SYN}/x", af_operation_record=f"{SYN}/x/op.json", af_operation_invocation=f"{SYN}/x/inv.json")


def test_the_wrapper_runs_a_labelled_synthetic_control_under_the_synthetic_directory(world):
    out = _run(world, out_dir=f"{SYN}/ok", af_operation_record=f"{SYN}/ok/op.json", af_operation_invocation=f"{SYN}/ok/inv.json", synthetic_control=True)
    assert out["synthetic_control"] is True and "synthetic-control" in out["receipt"]["path"]
    assert _load(world, out["receipt"])["synthetic_control"] is True


def test_a_missing_input_is_unmeasured_not_a_number(world):
    world.env["manifest"].unlink()
    with pytest.raises(SystemExit, match="UNMEASURED"):
        _run(world)


def test_the_wrapper_refuses_without_an_operation_id(world, monkeypatch):
    from blender_scripts.authoring import relay_baseline_fidelity as W
    monkeypatch.delenv(W.RUN_ENV, raising=False)
    with pytest.raises(SystemExit, match="operation id"):
        W.run(_args(world), repo_root=world.root)
