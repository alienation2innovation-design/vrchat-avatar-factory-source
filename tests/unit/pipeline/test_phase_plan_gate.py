"""R-E detector + synthetic: a tools/phase Blender writer on a lord-z candidate refuses without an OPEN plan."""
import pytest

from tools.phase import plan_gate as G

WRITER = ["blender.exe", "-b", "--python", "C:/repo/tools/phase/s4_rig.py", "--", "spec.json", "builds/_work/base-v1/lord-z-asm.blend"]
READER = ["blender.exe", "-b", "--python", "C:/repo/tools/phase/s4_deform_gate.py", "--", "builds/_work/base-v1/lord-z-asm.blend"]
OTHER_AVATAR = ["blender.exe", "-b", "--python", "C:/repo/tools/phase/s4_rig.py", "--", "builds/_work/relay/relay.blend"]
NOT_PHASE = ["blender.exe", "-b", "--python", "C:/repo/blender_scripts/qa/x.py", "--", "lord-z.blend"]


def test_gating_rules():
    assert G.is_gated(WRITER)
    assert not G.is_gated(READER)          # read-only measurement
    assert not G.is_gated(OTHER_AVATAR)    # another product
    assert not G.is_gated(NOT_PHASE)       # lb_qa covers blender_scripts


def test_writer_without_a_plan_refuses(tmp_path, monkeypatch):
    monkeypatch.delenv("AF_PLAN_GATE", raising=False)
    with pytest.raises(G.PlanGateRefused) as e:
        G.check(WRITER, tmp_path)           # an empty repo root has no iteration at all
    assert "without an open plan" in str(e.value)


def test_reader_and_other_avatar_pass_without_a_plan(tmp_path):
    G.check(READER, tmp_path)
    G.check(OTHER_AVATAR, tmp_path)


def test_writer_with_the_gate_off_passes(tmp_path, monkeypatch):
    monkeypatch.setenv("AF_PLAN_GATE", "off")
    G.check(WRITER, tmp_path)


def test_a_json_spec_naming_lord_z_gates_the_command(tmp_path):
    spec = tmp_path / "spec.json"
    spec.write_text('{"blend": "builds/_work/base-v1/lord-z-asm.blend"}', encoding="utf-8")
    assert G.is_gated(["blender.exe", "--python", "C:/repo/tools/phase/s4_rig.py", "--", str(spec)])


def test_run_registered_calls_the_gate(tmp_path, monkeypatch):
    from factory.avatar import blender_lock
    monkeypatch.delenv("AF_PLAN_GATE", raising=False)
    with pytest.raises(G.PlanGateRefused):
        blender_lock.run_registered(WRITER, "t", repo_root=tmp_path)
