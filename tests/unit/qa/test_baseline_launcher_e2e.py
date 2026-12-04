"""END-TO-END, host only: tools.lb_qa.run_stage -> attest.spawn_blender -> the REAL child bootstrap -> a scaffold registered producer stage -> the REAL attestation verifier ->
admit_registered_operation -> operation_ledger.admit_launched -> a canonical ledger row -> resolve_completion / face_records.producer_receipt_problems.

WHAT IS REAL: the launcher, the capacity-1 lease (a real file lock in the scratch repo), the transaction token and its environment hand-off, the spawn and both attestation halves, the REAL
`attest.verify_paths` (PASS is derived, not stubbed), the registry pin / code hash / exact-role / re-hash verification, the chronicle, the stage wrapper (`relay_baseline_assemble.main`) and the
record writers.
WHAT IS SIMULATED (see the report): there is no Blender.  `lb_qa.blender_exe` is replaced by a placeholder and `attest.subprocess.Popen` is wrapped so the command Blender would receive
(`exe --background --factory-startup --python-exit-code 17 --python _attest_child.py -- --af-stage <script> <args>`) is run by plain python through a tiny shim that mimics Blender's argv and its
`--python-exit-code` behaviour.  The geometry core (`factory.qa.face_producer.produce`) is a FAKE.  Nothing here says anything about real Blender, bpy, the real producer or Relay.
The real registry stays EMPTY: the registry here is the scratch scaffold of test_face_records_live.py.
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
from factory.qa import face_producer_record as REC
from factory.qa import face_records as FR
from factory.qa import operation_ledger as OL
from factory.supervisor import attest
from factory.supervisor import lease as L
from tests.unit.qa import test_face_records_live as T
from tests.unit.qa import test_face_producer_record as P
from tools import lb_qa

REPO = Path(__file__).resolve().parents[3]
STAGE = FR.PRODUCER_STAGE
OP = "op-e2e-1"
FAKE_BLENDER = "fake-blender-never-executed"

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

# the scaffold stage: the REAL wrapper, with a FAKE geometry core and the scratch repo's identity/registry stand-ins (the parent's monkeypatches do not cross the process boundary)
STAGE_SCRIPT = '''\
import json, os, sys, types
from pathlib import Path
cfg = json.loads(Path(os.environ["E2E_CFG"]).read_text("utf-8"))
from factory.qa import face_records as FR, operation_ledger as OL
FR.scope = lambda repo_root, product: {"product": "relay", "lineage": "relay-v1"}
committed = Path(cfg["committed"]).read_bytes()
OL._git_head_bytes = lambda repo_root, rel: committed if rel == FR.REGISTRY else None
from tests.unit.qa import face_fixtures as FX
mod = types.ModuleType("factory.qa.face_producer")
mod.__dict__.update({k: v for k, v in vars(__import__("factory.qa.face_producer", fromlist=["x"])).items() if not k.startswith("__")})        # the real constants and helpers; only produce() is the fake
def produce(**kw):
    if cfg["mode"] == "crash":
        raise RuntimeError("scaffold producer crashed")
    res = json.loads(json.dumps(cfg["result"]))
    sha = FX.scaffold_candidate(Path(cfg["root"]) / res["candidate_path"])           # byte-identical to the scaffold the parent hashed; the reconstruction evidence files sit beside it
    assert sha == res["candidate_sha256"]
    return res
mod.produce = produce
sys.modules["factory.qa.face_producer"] = mod
import factory.qa
factory.qa.face_producer = mod
if cfg["mode"] == "silent":                      # exits 0 and writes no operation record
    raise SystemExit(0)
from blender_scripts.authoring import relay_baseline_assemble as W
raise SystemExit(W.main(sys.argv[sys.argv.index("--") + 1:]))
'''

UNREGISTERED_SCRIPT = 'print("an unregistered scaffold stage")\n'


@pytest.fixture
def world(tmp_path, monkeypatch):
    return _build(tmp_path, monkeypatch)


def _build(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    T.build_repo(root, monkeypatch)
    monkeypatch.setattr(attest, "verify_paths", T._REAL_VERIFY_PATHS)          # PASS is DERIVED by the real verifier here
    monkeypatch.delitem(L._HELD, L.BLENDER, raising=False)                      # the launcher takes the real lease itself
    monkeypatch.setattr(lessons, "product_scope", lambda repo_root, name, *a, **k: {"product": "relay", "current_lineage_id": "relay-v1", "lineage_id": "relay-v1"}
                        if str(name).lower() == "relay" else (_ for _ in ()).throw(lessons.LessonError(f"unknown product {name!r}")))
    monkeypatch.setattr(lb_qa, "blender_exe", lambda: FAKE_BLENDER)
    # NOT EXERCISED HERE: the project-package work-authority gate.  `relay` is a REQUIRED_PRODUCT, so a real Relay launch must carry a PROJECT.json action/region/source/derivation stamped job and
    # an open writer iteration, and is then held to sourcegate.postflight.  That wiring is the Lead's (see the report); this test is about spawn -> attest -> admission.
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
        env = dict(kw["env"])
        env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
        return real_popen(cmd, **{**kw, "env": env})
    monkeypatch.setattr(attest, "subprocess", SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT))
    stage_dir = tmp_path / "stages"
    stage_dir.mkdir()
    (stage_dir / f"{STAGE}.py").write_text(STAGE_SCRIPT, encoding="utf-8")
    (stage_dir / "unregistered_scaffold_stage.py").write_text(UNREGISTERED_SCRIPT, encoding="utf-8")
    committed = tmp_path / "committed-registry.bin"
    committed.write_bytes(T._COMMITTED["registry"])
    pair = T._accepted_pair(root)
    result = P.make_result(root, pair, tag="e2e")
    (root / result["candidate_path"]).unlink()                                    # the (fake) producer must write it inside the launched stage
    job = root / P.BASE / "job.json"
    job.write_text(json.dumps({"product": "relay", "plan_id": T.PLAN, "writer_id": T.WRITER}), encoding="utf-8")
    return SimpleNamespace(root=root, pair=pair, result=result, stage_dir=stage_dir, committed=committed, tmp=tmp_path, popen_commands=seen, job=job)


def _cfg(w, monkeypatch, mode="ok"):
    p = w.tmp / "cfg.json"
    p.write_text(json.dumps({"mode": mode, "root": str(w.root), "committed": str(w.committed), "result": w.result}), encoding="utf-8")
    monkeypatch.setenv("E2E_CFG", str(p))


def _args(w, out="e2e"):
    rel = lambda p: T._rel(w.root, p) if Path(p).is_absolute() else p
    d = f"{P.BASE}/{out}"
    return ["--job", str(w.job),   # absolute: lb_qa reads --job relative to ITS cwd, not repo_root
             "--source", T.SRC_PATH, "--interface", T.IFACE_PATH, "--left-packet", rel(w.pair["left"][0]), "--right-packet", rel(w.pair["right"][0]),
            "--out-dir", d, "--control-set-hash", T.CTRL, "--af-operation-record", f"{d}/op.json", "--af-operation-invocation", f"{d}/inv.json", "--repo-root", str(w.root)]


def _launch(w, monkeypatch, mode="ok", stage=STAGE, passthrough=None, run_id=OP):
    _cfg(w, monkeypatch, mode)
    return lb_qa.run_stage(stage, _args(w) if passthrough is None else passthrough, stage_dir=w.stage_dir, repo_root=w.root, run_id=run_id, quiet=True, timeout=120)


# ------------------------------------------------------------------ the positive chain
def test_the_launched_scaffold_producer_is_admitted_and_its_receipt_verifies(world, monkeypatch):
    res = _launch(world, monkeypatch)
    assert res["returncode"] == 0 and res["ok"] is True, res["operation_admission"]
    assert res["transaction_attestation"] == attest.PASS and res["attestation_is_derived"] is True and res["lease_held_across_subprocess"] is True
    assert res["mode"] == "blender" and world.popen_commands and world.popen_commands[0][0] == FAKE_BLENDER and "--af-stage" in world.popen_commands[0]
    adm = res["operation_admission"]
    assert adm["admitted"] is True and adm["kind"] == "producer", adm
    entry, problems = OL.resolve_completion(world.root, "relay", "producer", OP)
    assert problems == [] and entry["operation_id"] == OP and entry["stage"] == STAGE and entry["tool"]["name"] == "scaffold-producer"
    assert [i["role"] for i in entry["inputs"]] == ["source", "left_packet", "right_packet", "interface"] and [o["role"] for o in entry["outputs"]] == ["candidate"]
    receipt = world.root / P.BASE / "e2e" / "producer-receipt.json"
    _doc, _sha, probs = FR.producer_receipt_problems(world.root, "relay", receipt)
    assert probs == []
    assert REC.receipt_extension_problems(world.root, receipt) == []
    doc = json.loads(receipt.read_text("utf-8"))
    assert doc["synthetic_control"] is False and doc["operation"]["operation_id"] == OP and doc["source"]["sha256"] == T.SRC


def test_the_attestation_pair_on_disk_is_the_launchers_and_correlates(world, monkeypatch):
    res = _launch(world, monkeypatch)
    d = world.root / "builds/_attest/lb_qa" / STAGE / OP
    parent, child = attest.load(d / f"{STAGE}.parent-attestation.json"), attest.load(d / f"{STAGE}.child-attestation.json")
    assert parent["launcher"] == "tools/lb_qa.py" and parent["run_id"] == OP and parent["spawned_child_pid"] == child["child_pid"] and res["attestation"]["correlated"] is True
    assert child["inherited_transaction"] == parent["transaction_token"] and child["inherited_transaction"]


def test_a_record_file_alone_is_not_evidence_until_a_ledger_row_exists(world, monkeypatch):
    _launch(world, monkeypatch)
    entry, problems = OL.resolve_completion(world.root, "relay", "producer", "some-other-id")
    assert entry is None and any("no canonical completion row" in p for p in problems)


# ------------------------------------------------------------------ negatives
def test_a_stage_that_returns_nonzero_is_not_admitted_and_ok_is_false(world, monkeypatch):
    res = _launch(world, monkeypatch, mode="crash")
    assert res["returncode"] == lb_qa.PYTHON_EXIT_CODE and res["ok"] is False and res["stage_outcome"] == "FAIL"
    # the ownership dimension is separate: the failure was safely owned
    assert res["transaction_attestation"] == attest.PASS
    adm = res["operation_admission"]
    assert adm["admitted"] is False and "returned 17" in adm["reason"]
    entry, problems = OL.resolve_completion(world.root, "relay", "producer", OP)
    assert entry is None and any("no canonical completion row" in p for p in problems)
    assert not (world.root / P.BASE / "e2e" / "producer-receipt.json").exists()


def test_an_unregistered_stage_gets_no_operation_admission(world, monkeypatch):
    res = _launch(world, monkeypatch, stage="unregistered_scaffold_stage", passthrough=[])
    assert res["returncode"] == 0 and res["operation_admission"] is None and res["ok"] is True
    assert res["transaction_attestation"] == attest.PASS
    entry, problems = OL.resolve_completion(world.root, "relay", "producer", OP)
    assert entry is None


def test_a_registered_stage_whose_tool_code_changed_after_review_is_not_admitted(world, monkeypatch):
    (world.root / T.TOOL_FILES["producer"]).write_text("# scaffold producer tool, edited after the registry pin" + chr(10), encoding="utf-8")
    res = _launch(world, monkeypatch)
    assert res["returncode"] == 0 and res["ok"] is False
    adm = res["operation_admission"]
    assert adm["admitted"] is False and "dirty or unreviewed tool code" in adm["reason"]
    entry, _ = OL.resolve_completion(world.root, "relay", "producer", OP)
    assert entry is None


def test_a_registered_stage_without_the_operation_flags_is_not_admitted(world, monkeypatch):
    args = _args(world)
    stripped = args[:args.index("--af-operation-record")] + args[args.index("--repo-root"):]
    res = _launch(world, monkeypatch, passthrough=stripped)
    # the wrapper itself refuses without its required flags (argparse exit 2), and the launcher then admits nothing
    assert res["returncode"] != 0 and res["ok"] is False and res["operation_admission"]["admitted"] is False


def test_a_stage_that_wrote_a_synthetic_record_under_the_real_path_never_gets_that_far(world, monkeypatch):
    args = _args(world) + ["--synthetic-control"]
    res = _launch(world, monkeypatch, passthrough=args)
    assert res["returncode"] != 0 and res["ok"] is False and res["operation_admission"]["admitted"] is False
    assert not (world.root / P.BASE / "e2e" / "producer-receipt.json").exists()


def test_a_registered_stage_that_exits_zero_without_a_record_is_reported_not_admitted(world, monkeypatch):
    res = _launch(world, monkeypatch, mode="silent")
    assert res["ok"] is False and res["operation_admission"]["admitted"] is False
