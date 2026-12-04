"""The QA probe launcher binds source and keeps every run immutable."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import tools.lb_qa as lb_qa


class _Lease:
    held = True

    def __init__(self, *_args, **_kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def test_blender_probe_forwards_source_and_uses_a_run_specific_attestation(
        tmp_path, monkeypatch):
    stage_dir = tmp_path / "qa"
    stage_dir.mkdir()
    (stage_dir / "probe.py").write_text("# probe\n", encoding="utf-8")
    source = tmp_path / "candidate.blend"
    source.write_bytes(b"candidate")
    captured = {}

    def spawn_blender(**kwargs):
        captured.update(kwargs)
        child = kwargs["out_dir"] / "probe.child-attestation.json"
        return (SimpleNamespace(returncode=0, stdout_text=""),
                {"command": ["blender"]}, child)

    monkeypatch.setattr(lb_qa, "WriterLease", _Lease)
    monkeypatch.setattr(lb_qa, "blender_exe", lambda: "blender")
    monkeypatch.setattr(lb_qa.attest, "spawn_blender", spawn_blender)
    monkeypatch.setattr(lb_qa.attest, "verify_paths", lambda *_args: {
        "lease_held_across_subprocess": True,
        "transaction_owner": "lb_qa:probe:test",
        "transaction_attestation": "PASS",
    })

    result = lb_qa.run_stage(
        "probe", ["--out", "result.json"], repo_root=tmp_path,
        stage_dir=stage_dir, run_id="run-123", source_path=source,
        quiet=True)

    assert result["ok"] is True
    assert captured["source_path"] == source
    assert captured["out_dir"] == (
        tmp_path / "builds" / "_attest" / "lb_qa" / "probe" / "run-123")
    assert result["source_path"] == source.as_posix()


def test_read_only_probe_refuses_an_unbound_source():
    script = lb_qa.REPO_ROOT / "blender_scripts" / "qa" / "posed_hand_probe.py"

    with pytest.raises(SystemExit, match="--source"):
        lb_qa.validate_source_binding(
            script, ["--blend", "candidate.blend"], None)


def test_probe_source_must_be_the_same_file_as_its_blend_argument(tmp_path):
    script = lb_qa.REPO_ROOT / "blender_scripts" / "qa" / "posed_hand_probe.py"
    attested = tmp_path / "attested.blend"
    opened = tmp_path / "opened.blend"
    attested.write_bytes(b"a")
    opened.write_bytes(b"b")

    with pytest.raises(SystemExit, match="different.*--blend"):
        lb_qa.validate_source_binding(
            script, ["--blend", str(opened)], attested)

    assert lb_qa.validate_source_binding(
        script, ["--blend", str(attested)], attested) == attested
