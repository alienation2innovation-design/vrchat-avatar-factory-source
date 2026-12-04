import json

import pytest

from factory.avatar import blender_lock as BL
from tools.phase import plan_gate, writer_gate
from tools.phase import writer_invariants as W

SCRIPT = "tools/phase/fake_writer.py"


class FakeProc:
    pid = 4242
    returncode = 0

    def communicate(self):
        return b"", b""


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_BLENDER_LOCK_DIR", str(tmp_path / "locks"))
    monkeypatch.setattr(plan_gate, "check", lambda *a, **k: None)
    monkeypatch.setattr(writer_gate, "grant", lambda *a, **k: None)
    monkeypatch.setattr(BL.subprocess, "Popen", lambda cmd, **kw: FakeProc())
    entry = {"class": "visible_geometry", "post_invariants_profile": "topology_preserving", "post_invariants_required": True}
    reg = {SCRIPT: entry}
    monkeypatch.setattr(writer_gate, "classify", lambda script, repo_root=None: reg.get(str(script).replace("\\", "/")))
    report = tmp_path / "report.json"
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"report": str(report)}), "utf-8")
    cmd = ["blender", "--background", "--python", SCRIPT, "--", str(spec)]
    return {"cmd": cmd, "report": report, "reg": reg, "entry": entry, "spec": spec, "tmp": tmp_path}


def run(env):
    return BL.run_registered(env["cmd"], "t", repo_root=env["tmp"])


def test_refuses_when_report_lacks_invariants_block(env):
    env["report"].write_text(json.dumps({"ok": True}), "utf-8")
    with pytest.raises(W.InvariantRefused, match="invariants"):
        run(env)


def test_refuses_when_report_missing(env):
    with pytest.raises(W.InvariantRefused, match="could not be located"):
        run(env)


def test_refuses_when_spec_missing_or_unparsable(env):
    env["spec"].write_text("not json", "utf-8")
    with pytest.raises(W.InvariantRefused):
        run(env)


def test_refuses_not_ok_or_wrong_profile(env):
    env["report"].write_text(json.dumps({"invariants": {"ok": False, "profile": "topology_preserving"}}), "utf-8")
    with pytest.raises(W.InvariantRefused):
        run(env)
    env["report"].write_text(json.dumps({"invariants": {"ok": True, "profile": "texture_only"}}), "utf-8")
    with pytest.raises(W.InvariantRefused, match="does not match"):
        run(env)


def test_passes_when_block_present_and_ok(env):
    env["report"].write_text(json.dumps({"invariants": {"ok": True, "profile": "topology_preserving"}}), "utf-8")
    assert run(env).returncode == 0


def test_block_from_verify_round_trips_through_the_gate(env):
    from tests.unit.phase.test_writer_invariants import make_snap, mutate
    a = make_snap()
    r = W.require(W.verify("topology_preserving", a, mutate(a), [3, 4]))
    env["report"].write_text(json.dumps({"invariants": W.report_block(r)}), "utf-8")
    assert run(env).returncode == 0


def test_a_declared_profile_is_enforced_without_the_flag_and_only_an_entry_with_neither_is_unchanged(env):
    env["entry"].pop("post_invariants_required")                      # since 02c1abcf a DECLARED profile enforces itself: no second boolean flag
    with pytest.raises(W.InvariantRefused, match="could not be located"):
        run(env)                                                       # profile declared, no report: refused
    env["entry"].pop("post_invariants_profile")                       # an entry with no profile and no flag is a legacy registration
    assert run(env).returncode == 0                                   # no report at all, still fine
    env["reg"].clear()                                                # unregistered by this stub
    assert run(env).returncode == 0


def test_failing_process_is_not_masked(env, monkeypatch):
    class Bad(FakeProc):
        returncode = 3
    monkeypatch.setattr(BL.subprocess, "Popen", lambda cmd, **kw: Bad())
    assert run(env).returncode == 3                                   # the process error is reported by the caller as before


def test_real_registry_entries_do_not_carry_the_flag_yet():
    reg = writer_gate.load_registry()["scripts"]
    assert not [k for k, v in reg.items() if v.get("post_invariants_required")]
    assert W.post_run_problems(["blender", "--python", "tools/phase/collar_relax.py", "--", "x.json"]) == []
