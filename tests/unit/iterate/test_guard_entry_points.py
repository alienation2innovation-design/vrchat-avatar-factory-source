"""Fast-loop outputs cannot be promoted, certified, built, published or human-tested.

Each test drives the REAL entry point with a fast-loop marker and shows refusal.
"""
import json
from pathlib import Path

import pytest

from factory.avatar import bridge as bridge_mod
from factory.avatar import cli
from factory.avatar import humantest
from factory.iterate import FAST_MARKER, FAST_STATUS, guard
from factory.iterate.loop import write_fast_marker

REPO = Path(__file__).resolve().parents[3]


def _under_dev(tmp_path):
    f = tmp_path / "builds" / "_dev" / "relay" / "eye-author" / "20261007T000000Z" / "cand.fbx"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"fbx")
    return f


def _marked(tmp_path):
    d = tmp_path / "elsewhere" / "run"
    d.mkdir(parents=True)
    write_fast_marker(d, reason="t", inputs={})
    f = d / "cand.fbx"
    f.write_bytes(b"fbx")
    return f


def _receipt(tmp_path):
    f = tmp_path / "receipt.json"
    f.write_text(json.dumps({"verdict": {"fast_loop": True, "certifiable": False, "status": FAST_STATUS}}))
    return f


@pytest.fixture(params=["under_dev", "marker", "receipt"])
def fast_fbx(request, tmp_path):
    return {"under_dev": _under_dev, "marker": _marked, "receipt": _receipt}[request.param](tmp_path)


def _manifest(fbx):
    return {"avatar": {"id": "an-avatar"}, "source_assets": {"fbx": str(fbx)},
            "unity": {"project": "builds/_unity/p"}}


def test_assert_certifiable_refusals(tmp_path):
    for f in (_under_dev(tmp_path),):
        with pytest.raises(guard.FastLoopRefused):
            guard.assert_certifiable(f)
    with pytest.raises(guard.FastLoopRefused):
        guard.assert_certifiable(_marked(tmp_path))
    with pytest.raises(guard.FastLoopRefused):
        guard.assert_certifiable(_receipt(tmp_path))
    for rec in ({"fast_loop": True}, {"certifiable": False}, {"status": FAST_STATUS}, {"a": [{"fast_loop": True}]}):
        with pytest.raises(guard.FastLoopRefused):
            guard.assert_certifiable(rec)
    ok = tmp_path / "builds" / "relay-v1" / "x.fbx"
    ok.parent.mkdir(parents=True)
    ok.write_bytes(b"1")
    guard.assert_certifiable(ok)
    guard.assert_certifiable({"status": "PASS", "fast_loop": False})


def test_dotdot_cannot_launder_a_dev_path(tmp_path):
    with pytest.raises(guard.FastLoopRefused):
        guard.assert_certifiable("builds/x/../_dev/relay/a.fbx")
    with pytest.raises(guard.FastLoopRefused):
        guard.assert_certifiable("builds\\_DEV\\relay\\a.fbx")


def test_humantest_certify_refuses_fast_candidate(tmp_path, fast_fbx):
    with pytest.raises(humantest.HumanTestError, match="FAST_LOOP"):
        humantest.certify(tmp_path, _manifest(fast_fbx), "Windows", "LOCAL_BUILD_TEST", "floor")


def test_bridge_run_refuses_fast_candidate(tmp_path, fast_fbx):
    with pytest.raises(bridge_mod.BridgeError, match="FAST_LOOP"):
        bridge_mod.run(tmp_path, _manifest(fast_fbx), verb="inspect")


def test_lb_qa_downstream_inputs_refuse_fast_construction_source(tmp_path, fast_fbx):
    import tools.lb_qa as lb_qa
    job = {"construction_source": {"candidate": {"path": str(fast_fbx)}}}
    with pytest.raises(SystemExit) as e:
        lb_qa.require_product_authority("relay_export", [], REPO, "relay", job=job)
    assert "FAST_LOOP" in str(e.value)


@pytest.mark.parametrize("command,extra", [
    ("assemble", []), ("build", []), ("test", []),
    ("publish", ["--private"]), ("certify-motion", []), ("certify-release", []),
    ("attest", ["--platform", "Windows", "--worn"]),
    ("human-test", ["--platform", "Windows", "--environment", "LOCAL_BUILD_TEST"]),
])
def test_cli_entry_points_refuse_fast_candidate(monkeypatch, capsys, tmp_path, command, extra):
    fbx = _under_dev(tmp_path)
    monkeypatch.setattr(cli, "_load", lambda root, avatar_id: dict(_manifest(fbx), _path="stub"))
    called = []
    monkeypatch.setattr(bridge_mod, "run", lambda *a, **k: called.append(1) or {})
    code = cli.main(["--repo-root", str(tmp_path), command, "an-avatar", "--json", *extra])
    out = capsys.readouterr().out
    assert code == 1 and "BLOCKED" in out and "FAST_LOOP" in out
    assert not called


def test_cli_certify_motion_candidate_path_is_guarded(monkeypatch, capsys, tmp_path):
    clean = tmp_path / "clean.fbx"
    clean.write_bytes(b"x")
    monkeypatch.setattr(cli, "_load", lambda root, avatar_id: dict(_manifest(clean), _path="stub"))
    code = cli.main(["--repo-root", str(tmp_path), "certify-motion", "an-avatar", "--json",
                     "--candidate", str(_under_dev(tmp_path / "c"))])
    assert code == 1 and "FAST_LOOP" in capsys.readouterr().out
