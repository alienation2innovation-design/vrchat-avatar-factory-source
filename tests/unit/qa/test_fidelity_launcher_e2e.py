"""END-TO-END, host only, for the FIDELITY stage: tools.lb_qa.run_stage -> attest.spawn_blender -> the REAL child bootstrap -> the REAL stage wrapper
(`relay_baseline_fidelity.main`, which runs the REAL numpy measurement core on a synthetic head) -> the REAL attestation verifier -> admit_registered_operation ->
operation_ledger.admit_launched -> a canonical ledger row -> resolve_completion -> face_records.fidelity_receipt_problems.

WHAT IS REAL: the launcher, the capacity-1 lease, the transaction token and its environment hand-off, the spawn and both attestation halves, `attest.verify_paths` (PASS is derived), the
registry pin / code hash / exact-role / re-hash verification, the chronicle, the stage wrapper, the measurement core and the record writers, and the reader's numeric recomputation.
WHAT IS SIMULATED: there is no Blender.  `lb_qa.blender_exe` is a placeholder and `attest.subprocess.Popen` is wrapped so the command Blender would receive is run by plain python through a
tiny shim that mimics Blender's argv and its `--python-exit-code` behaviour.  The registry is the SCAFFOLD one of test_face_records_live.py (the real registry stays EMPTY) and the tool
identity recorded is that scaffold's.  The geometry is a procedural sphere 'head' (fidelity_fixtures.py), the contract is a stand-in OPERATIONAL contract, and the plan/writer receipts are
stand-ins.  Nothing here says anything about real Blender, Relay, the real contract (which is DRAFT_UNMEASURED) or any real source capture.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from factory.chronicle import lessons
from factory.qa import face_fidelity_record as REC
from factory.qa import face_records as FR
from factory.qa import operation_ledger as OL
from factory.supervisor import attest
from factory.supervisor import lease as L
from tests.unit.qa import fidelity_fixtures as X
from tests.unit.qa import test_face_records_live as T
from tools import lb_qa

REPO = Path(__file__).resolve().parents[3]
STAGE = FR.FIDELITY_STAGE
OP = "op-fid-e2e-1"
FAKE_BLENDER = "fake-blender-never-executed"
BASE = "builds/_work/relay-v1"

SHIM = '''\
"""Plain-python stand-in for `blender --background --factory-startup --python-exit-code N --python X -- ...` (argv shape and exit-code behaviour only)."""
import runpy, sys, traceback
a = sys.argv[1:]
exit_code = int(a[a.index("--python-exit-code") + 1])
boot = a[a.index("--python") + 1]
sys.argv = ["blender", *a]
try:
    runpy.run_path(boot, run_name="__main__")
except SystemExit as e:
    c = e.code
    if c not in (None, 0) and not isinstance(c, int):
        print(c, file=sys.stderr)
    sys.exit(0 if c in (None, 0) else (c if isinstance(c, int) else 1))
except BaseException:
    traceback.print_exc()
    sys.exit(exit_code)
'''

# the scaffold stage: the REAL wrapper and the REAL measurement core, with the scratch repo's identity/registry stand-ins (the parent's monkeypatches do not cross the process boundary).
# `tamper` lets a negative control corrupt the record AFTER the wrapper wrote it, which is exactly what a misbehaving registered stage could do.
STAGE_SCRIPT = '''\
import json, os, sys
from pathlib import Path
cfg = json.loads(Path(os.environ["E2E_CFG"]).read_text("utf-8"))
from factory.qa import face_records as FR, operation_ledger as OL
FR.scope = lambda repo_root, product: {"product": "relay", "lineage": "relay-v1"}
committed = Path(cfg["committed"]).read_bytes()
OL._git_head_bytes = lambda repo_root, rel: committed if rel == FR.REGISTRY else None
if cfg["mode"] == "silent":                      # exits 0 and writes no operation record
    raise SystemExit(0)
from blender_scripts.authoring import relay_baseline_fidelity as W
rc = W.main(sys.argv[sys.argv.index("--") + 1:])
t = cfg.get("tamper")
if t:
    p = Path(cfg["root"]) / t["record"]
    rec = json.loads(p.read_text("utf-8"))
    exec(t["code"], {"rec": rec, "json": json})
    p.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
raise SystemExit(rc)
'''


@pytest.fixture
def world(tmp_path, monkeypatch):
    return _build(tmp_path, monkeypatch)


def _build(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    T.build_repo(root, monkeypatch)
    env = X.build_env(root)                                                     # the synthetic head world: source GLB, OPERATIONAL contract, frozen captures, candidate
    monkeypatch.setattr(attest, "verify_paths", T._REAL_VERIFY_PATHS)           # PASS is DERIVED by the real verifier here
    monkeypatch.delitem(L._HELD, L.BLENDER, raising=False)                      # the launcher takes the real lease itself
    monkeypatch.setattr(lessons, "product_scope", lambda repo_root, name, *a, **k: {"product": "relay", "current_lineage_id": "relay-v1", "lineage_id": "relay-v1"}
                        if str(name).lower() == "relay" else (_ for _ in ()).throw(lessons.LessonError(f"unknown product {name!r}")))
    monkeypatch.setattr(lb_qa, "blender_exe", lambda: FAKE_BLENDER)
    # NOT EXERCISED HERE: the project-package work-authority gate (`relay` is a REQUIRED_PRODUCT); that wiring is the Lead's.  This test is about spawn -> attest -> admission -> reader.
    monkeypatch.setattr(lb_qa, "require_product_authority", lambda *a, **k: None)
    shim = tmp_path / "shim" / "fake_blender_shim.py"
    shim.parent.mkdir()
    shim.write_text(SHIM, encoding="utf-8")
    real_popen = subprocess.Popen
    seen = []

    def popen(command, **kw):
        assert command[0] == FAKE_BLENDER and "--python" in command, command
        seen.append(list(command))
        i = command.index("--python")
        boot = REPO / attest.BOOTSTRAP                                        # the REAL child bootstrap (the scratch repo has no copy of it)
        cmd = [sys.executable, str(shim), *command[1:i + 1], str(boot), *command[i + 2:]]
        e = dict(kw["env"])
        e["PYTHONPATH"] = str(REPO) + os.pathsep + e.get("PYTHONPATH", "")
        return real_popen(cmd, **{**kw, "env": e})
    monkeypatch.setattr(attest, "subprocess", SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT))
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir()
    (stage_dir / f"{STAGE}.py").write_text(STAGE_SCRIPT, encoding="utf-8")
    committed = tmp_path / "committed-registry.bin"
    committed.write_bytes(T._COMMITTED["registry"])
    job = root / BASE / "job.json"
    job.write_text(json.dumps({"product": "relay", "plan_id": T.PLAN, "writer_id": T.WRITER}), encoding="utf-8")
    return SimpleNamespace(root=root, env=env, stage_dir=stage_dir, committed=committed, tmp=tmp_path, popen_commands=seen, job=job, out=f"{BASE}/e2e")


def _cfg(w, monkeypatch, mode="ok", tamper=None):
    p = w.tmp / "cfg.json"
    p.write_text(json.dumps({"mode": mode, "root": str(w.root), "committed": str(w.committed), "tamper": tamper}), encoding="utf-8")
    monkeypatch.setenv("E2E_CFG", str(p))


def _rel(w, p):
    return Path(p).resolve().relative_to(w.root.resolve()).as_posix()


def _args(w, **over):
    a = {"--job": str(w.job),                                                   # absolute: lb_qa reads --job relative to ITS cwd, not repo_root
         "--candidate": _rel(w, w.env["candidate"]), "--source": T.SRC_PATH, "--contract": FR.CONTRACT, "--capture-manifest": _rel(w, w.env["manifest"]),
         "--out-dir": w.out, "--af-operation-record": f"{w.out}/op.json", "--af-operation-invocation": f"{w.out}/inv.json", "--repo-root": str(w.root),
         "--threshold-class": "source_copy_integrity"}
    a.update(over)
    return [x for kv in a.items() for x in kv]


def _launch(w, monkeypatch, mode="ok", tamper=None, args=None, run_id=OP, quiet=True):
    _cfg(w, monkeypatch, mode, tamper)
    return lb_qa.run_stage(STAGE, _args(w) if args is None else args, stage_dir=w.stage_dir, repo_root=w.root, run_id=run_id, quiet=quiet, timeout=180)


def _receipt(w):
    return w.root / w.out / "fidelity-receipt.json"


# ------------------------------------------------------------------ the positive chain
def test_the_launched_fidelity_stage_is_admitted_and_its_receipt_verifies_clean(world, monkeypatch):
    res = _launch(world, monkeypatch)
    assert res["returncode"] == 0 and res["ok"] is True, res["operation_admission"]
    assert res["transaction_attestation"] == attest.PASS and res["attestation_is_derived"] is True and res["lease_held_across_subprocess"] is True
    assert res["mode"] == "blender" and world.popen_commands and world.popen_commands[0][0] == FAKE_BLENDER and "--af-stage" in world.popen_commands[0]
    adm = res["operation_admission"]
    assert adm["admitted"] is True and adm["kind"] == "fidelity", adm
    entry, problems = OL.resolve_completion(world.root, "relay", "fidelity", OP)
    assert problems == [] and entry["operation_id"] == OP and entry["stage"] == STAGE and entry["tool"]["name"] == "scaffold-fidelity"
    assert [i["role"] for i in entry["inputs"]] == ["candidate", "source", "capture_manifest"] and [o["role"] for o in entry["outputs"]] == ["evidence"]
    assert entry["outputs"][0]["json_pointer"] == "evidence"
    doc, _sha, probs = FR.fidelity_receipt_problems(world.root, "relay", _receipt(world))
    assert probs == [], probs                      # the scratch contract is OPERATIONAL and the run is not synthetic, so NO documented gate remains
    assert doc["synthetic_control"] is False and doc["operation"]["operation_id"] == OP and doc["operation"]["stage"] == STAGE


def test_the_attestation_pair_on_disk_is_the_launchers_and_correlates(world, monkeypatch):
    res = _launch(world, monkeypatch)
    d = world.root / "builds/_attest/lb_qa" / STAGE / OP
    parent, child = attest.load(d / f"{STAGE}.parent-attestation.json"), attest.load(d / f"{STAGE}.child-attestation.json")
    assert parent["launcher"] == "tools/lb_qa.py" and parent["run_id"] == OP and parent["spawned_child_pid"] == child["child_pid"] and res["attestation"]["correlated"] is True
    assert child["inherited_transaction"] == parent["transaction_token"] and child["inherited_transaction"]


def test_a_record_file_alone_is_not_evidence_until_a_ledger_row_exists(world, monkeypatch):
    _launch(world, monkeypatch)
    entry, problems = OL.resolve_completion(world.root, "relay", "fidelity", "some-other-id")
    assert entry is None and any("no canonical completion row" in p for p in problems)


def test_the_receipt_reader_rejects_a_receipt_whose_record_was_never_admitted(world, monkeypatch):
    # run the wrapper's writer directly (no launcher, no ledger): a perfectly formed receipt that no registered tool's ledger row backs
    from blender_scripts.authoring import relay_baseline_fidelity as W
    ns = SimpleNamespace(job=str(world.job), candidate=_rel(world, world.env["candidate"]), source=T.SRC_PATH, contract=FR.CONTRACT, capture_manifest=_rel(world, world.env["manifest"]),
                         out_dir=world.out, af_operation_record=f"{world.out}/op.json", af_operation_invocation=f"{world.out}/inv.json", synthetic_control=False, repo_root=None,
                         threshold_class="source_copy_integrity")
    W.run(ns, repo_root=world.root, operation_id="never-admitted")
    probs = FR.fidelity_receipt_problems(world.root, "relay", _receipt(world))[2]
    assert any("no canonical completion row" in p for p in probs), probs


# ------------------------------------------------------------------ the measurement is what the reader recomputes
def test_must_fail__a_candidate_exceeding_the_frozen_limits_is_admitted_as_a_measurement_and_the_reader_rejects_it(world, monkeypatch):
    X.write_glb(world.env["candidate"], X.candidate_parts(flatten=0.9, swap_iris=True))
    res = _launch(world, monkeypatch)
    assert res["ok"] is True and res["operation_admission"]["admitted"] is True          # a measurement is not a verdict: the numbers are recorded honestly
    _doc, _sha, probs = FR.fidelity_receipt_problems(world.root, "relay", _receipt(world))
    assert probs and any("exceeds the frozen limit" in p for p in probs), probs
    assert not [p for p in probs if "operation record" in p or "completion" in p]       # the ONLY rejection is numeric


def test_must_fail__a_candidate_changed_after_the_measurement_is_stale(world, monkeypatch):
    _launch(world, monkeypatch)
    X.write_glb(world.env["candidate"], X.candidate_parts(bump=0.05))
    probs = FR.fidelity_receipt_problems(world.root, "relay", _receipt(world))[2]
    assert any("stale" in p or "changed since the operation" in p for p in probs), probs


# ------------------------------------------------------------------ exact-role must-fails (a registered stage that wrote a wrong record is NOT admitted)
def _admitted(res):
    return bool(res["operation_admission"] and res["operation_admission"].get("admitted"))


def _tamper(w, monkeypatch, code):
    res = _launch(w, monkeypatch, tamper={"record": f"{w.out}/op.json", "code": code})
    entry, _ = OL.resolve_completion(w.root, "relay", "fidelity", OP)
    return res, entry


@pytest.mark.parametrize("code,why", [
    ("rec['inputs'] = [i for i in rec['inputs'] if i['role'] != 'capture_manifest']", "capture_manifest"),
    ("rec['inputs'].append(dict(rec['inputs'][0]))", "duplicated"),
    ("rec['inputs'].append(dict(rec['inputs'][0], role='interface'))", "not allowed"),
    ("rec['outputs'].append(dict(rec['outputs'][0], role='unexpected'))", "not allowed"),
    ("rec['outputs'] = []", "evidence"),
    ("rec['outputs'].append(dict(rec['outputs'][0]))", "duplicated"),
])
def test_must_fail__exact_roles_are_enforced_by_the_ledger(world, monkeypatch, code, why):
    res, entry = _tamper(world, monkeypatch, code)
    assert res["returncode"] == 0 and res["ok"] is False and not _admitted(res)
    assert why in res["operation_admission"]["reason"], res["operation_admission"]
    assert entry is None


def test_must_fail__a_ruled_extra_input_is_not_admitted(world, monkeypatch):
    extra = world.root / "builds/_work/extra.bin"
    extra.write_bytes(b"a ruled file")
    T._rule(world.root, REC.file_sha(extra))
    code = f"rec['inputs'].append({{'role': 'extra', 'path': 'builds/_work/extra.bin', 'sha256': {REC.file_sha(extra)!r}}})"
    res, entry = _tamper(world, monkeypatch, code)
    assert not _admitted(res) and res["ok"] is False and "not allowed" in res["operation_admission"]["reason"]
    assert entry is None


def test_must_fail__a_ruled_candidate_is_refused_before_measuring(world, monkeypatch):
    T._rule(world.root, REC.file_sha(world.env["candidate"]))
    res = _launch(world, monkeypatch)
    assert res["returncode"] != 0 and res["ok"] is False and not _admitted(res)
    assert not _receipt(world).exists() and not (world.root / world.out / "captures").exists()


# ------------------------------------------------------------------ live preconditions through the launcher
def test_must_fail__a_draft_unmeasured_contract_is_refused_with_no_numbers(world, monkeypatch):
    doc = json.loads((world.root / FR.CONTRACT).read_text("utf-8"))
    doc.update(status="DRAFT_UNMEASURED", operational_use="REFUSED")
    (world.root / FR.CONTRACT).write_text(json.dumps(doc), encoding="utf-8")
    res = _launch(world, monkeypatch)
    assert res["returncode"] != 0 and res["ok"] is False and not _admitted(res)
    assert not _receipt(world).exists() and not (world.root / world.out / "captures").exists() and not (world.root / world.out / "op.json").exists()
    assert OL.resolve_completion(world.root, "relay", "fidelity", OP)[0] is None


def test_must_fail__the_interface_as_the_reference_is_refused(world, monkeypatch):
    res = _launch(world, monkeypatch, args=_args(world, **{"--source": T.IFACE_PATH}))
    assert res["returncode"] != 0 and res["ok"] is False and not _admitted(res) and not _receipt(world).exists()


def test_must_fail__the_interface_as_the_candidate_is_refused(world, monkeypatch):
    res = _launch(world, monkeypatch, args=_args(world, **{"--candidate": T.IFACE_PATH}))
    assert res["returncode"] != 0 and res["ok"] is False and not _admitted(res) and not _receipt(world).exists()


def test_must_fail__a_region_packet_candidate_is_refused(world, monkeypatch):
    marker = {"schema": "region-packet/1", "packet_kind": "REGION_ONLY", "authored_sides": ["right"], "result_kind": "FOCUSED_DIAGNOSTIC_PASS", "certifiable": False}
    X.write_glb(world.env["candidate"], X.candidate_parts(), marker=marker)
    res = _launch(world, monkeypatch)
    assert res["returncode"] != 0 and res["ok"] is False and not _admitted(res) and not _receipt(world).exists()


def test_must_fail__an_incomplete_face_candidate_is_refused(world, monkeypatch):
    X.write_glb(world.env["candidate"], X.candidate_parts(nodes=("Relay_Body",)))
    res = _launch(world, monkeypatch)
    assert res["returncode"] != 0 and res["ok"] is False and not _admitted(res) and not _receipt(world).exists()


def test_must_fail__a_synthetic_record_under_the_real_path_never_gets_that_far(world, monkeypatch):
    res = _launch(world, monkeypatch, args=_args(world) + ["--synthetic-control"])
    assert res["returncode"] != 0 and res["ok"] is False and not _admitted(res) and not _receipt(world).exists()


def test_a_labelled_synthetic_control_runs_but_the_reader_never_accepts_it_as_relay_evidence(world, monkeypatch):
    syn = f"{BASE}/synthetic-control/e2e"
    res = _launch(world, monkeypatch, args=_args(world, **{"--out-dir": syn, "--af-operation-record": f"{syn}/op.json", "--af-operation-invocation": f"{syn}/inv.json"}) + ["--synthetic-control"])
    assert res["ok"] is True and _admitted(res)
    probs = FR.fidelity_receipt_problems(world.root, "relay", world.root / syn / "fidelity-receipt.json")[2]
    assert any("synthetic control is never Relay evidence" in p for p in probs), probs


# ------------------------------------------------------------------ launcher-level negatives
def test_a_stage_that_returns_nonzero_is_not_admitted_and_ok_is_false(world, monkeypatch):
    X.write_glb(world.env["candidate"], X.candidate_parts(nodes=("Relay_Body",)))          # the wrapper refuses and the stage exits nonzero
    res = _launch(world, monkeypatch)
    assert res["returncode"] != 0 and res["ok"] is False and res["stage_outcome"] == "FAIL"
    assert res["transaction_attestation"] == attest.PASS                                       # the ownership dimension is separate: the failure was safely owned
    adm = res["operation_admission"]
    assert adm["admitted"] is False and "returned" in adm["reason"]
    entry, problems = OL.resolve_completion(world.root, "relay", "fidelity", OP)
    assert entry is None and any("no canonical completion row" in p for p in problems)


def test_a_registered_stage_whose_tool_code_changed_after_review_is_not_admitted(world, monkeypatch):
    (world.root / T.TOOL_FILES["fidelity"]).write_text("# scaffold fidelity tool, edited after the registry pin" + chr(10), encoding="utf-8")
    res = _launch(world, monkeypatch)
    assert res["returncode"] == 0 and res["ok"] is False and "dirty or unreviewed tool code" in res["operation_admission"]["reason"]
    assert OL.resolve_completion(world.root, "relay", "fidelity", OP)[0] is None


def test_a_registered_stage_without_the_operation_flags_is_not_admitted(world, monkeypatch):
    args = _args(world)
    stripped = args[:args.index("--af-operation-record")] + args[args.index("--repo-root"):]
    res = _launch(world, monkeypatch, args=stripped)
    assert res["returncode"] != 0 and res["ok"] is False and res["operation_admission"]["admitted"] is False


def test_a_registered_stage_that_exits_zero_without_a_record_is_reported_not_admitted(world, monkeypatch):
    res = _launch(world, monkeypatch, mode="silent")
    assert res["ok"] is False and res["operation_admission"]["admitted"] is False


def test_the_real_registry_is_still_empty():
    assert FR.registered_tools(REPO, "fidelity") == [] and FR.registered_tools(REPO, "producer") == []
