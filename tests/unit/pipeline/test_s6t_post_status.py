"""Post-processing must not turn a failed detector or renderer into exit zero."""
import json
import runpy
import sys
from types import SimpleNamespace

import pytest

from factory.avatar import blender_lock as BL
from tools.phase import coarse_review as CR
from tools.phase import s6t_checks as CK
from tools.phase import s6t_expo as EX
from tools.phase import s6t_post as POST
from tools.phase import render_board as RB


@pytest.mark.parametrize("green, expected", [(True, 0), (False, 1), ("true", 1), (1, 1)])
def test_check_cli_exits_with_real_boolean_verdict(monkeypatch, tmp_path, green, expected):
    # Detector geometry is expensive; exercise the actual CLI dispatch and exit.
    monkeypatch.setattr(CK, "main", lambda argv: {"green": green})
    monkeypatch.setattr(sys, "argv", ["s6t_post", str(tmp_path), "checks"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(POST.__file__, run_name="__main__")
    assert stopped.value.code == expected


@pytest.mark.parametrize("rc", [0, 7])
def test_bake_main_returns_blender_status(monkeypatch, tmp_path, rc):
    monkeypatch.setattr(CR, "require_reviewed", lambda *args, **kwargs: "reviewed")
    monkeypatch.setattr(POST, "bake", lambda directory: rc)
    assert POST.main([str(tmp_path), "bake"]) == rc


@pytest.mark.parametrize("rc", [0, 9])
def test_exposure_main_returns_renderer_status(monkeypatch, tmp_path, rc):
    monkeypatch.setattr(EX, "render", lambda directory: (rc, tmp_path / "exposure"))
    assert POST.main([str(tmp_path), "expo"]) == rc


@pytest.mark.parametrize("args", [[], ["candidate", "unknown"], ["candidate", "boards", "--views", "unknown"]])
def test_invalid_post_command_is_not_a_success(args):
    with pytest.raises(SystemExit) as stopped:
        POST.main(args)
    assert stopped.value.code == 2


def test_direct_bake_refuses_unreviewed_geometry_before_creating_work(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise PermissionError("final geometry is not reviewed")

    monkeypatch.setattr(CR, "require_reviewed", refuse)
    # Any launch here is a failure; this protects the direct function entry point.
    monkeypatch.setattr(BL, "run_registered", lambda *args, **kwargs: pytest.fail("launched Blender before review"))
    with pytest.raises(PermissionError):
        POST.bake(tmp_path)
    assert not (tmp_path / "bake.spec.json").exists()


def test_bake_spec_uses_current_geometry_that_finalizer_will_receive(monkeypatch, tmp_path):
    monkeypatch.setattr(CR, "require_reviewed", lambda *args, **kwargs: "reviewed")
    # Return a failure so this test never invokes the separate finalizer.
    monkeypatch.setattr(BL, "run_registered", lambda *args, **kwargs: SimpleNamespace(returncode=7))
    assert POST.bake(tmp_path) == 7
    spec = json.loads((tmp_path / "bake.spec.json").read_text(encoding="utf-8"))
    assert spec["lo"] == str(tmp_path / "trousers.npz")


def test_boards_bind_each_supported_view_to_its_reference(monkeypatch, tmp_path):
    monkeypatch.setattr(RB, "render_spec_dict", lambda spec, diagnostic: spec, raising=False)
    views = [{"name": "full_front"}, {"name": "threeq"}, {"name": "waist"}]
    spec = POST.boards(tmp_path, views, "boards", diagnostic=True)
    assert spec["views"][0]["reference"] == CR.REFERENCES["front"]
    assert spec["views"][1]["reference"] == CR.REFERENCES["threeq"]
    assert "reference" not in spec["views"][2]
    assert views == [{"name": "full_front"}, {"name": "threeq"}, {"name": "waist"}]
