"""M8: a writer that cannot start fails in seconds with its reason: scripts are py_compiled before launch, Blender is started with --python-exit-code 1, and an exited writer is reported at once."""
import sys
import time
from pathlib import Path

import pytest

from factory.avatar import writer_progress as WP

ROOT = Path(__file__).resolve().parents[3]
BROKEN = 'print("REGION_PACKAGE_DONE", REGION,, json.dumps({}))\n'          # the dry-ns1 typo: a double comma


def _args(tmp, cmd, **kw):
    inp = tmp / "in.blend"
    inp.write_bytes(b"INPUT")
    hooks = {"spawn_window": lambda sp: None, "release_viewers": lambda r, p: [{"closed": True, "blocked": False}], "blender_processes": lambda: [], "sleep": time.sleep}
    a = dict(repo_root=tmp, product="lord-z", candidate_name="fail-fast", writer_cmd=cmd, progress_dir=tmp / "progress", input_path=inp, stage="s", operation="op", output_path=tmp / "out.blend",
             poll_s=0.05, window_wait_s=0.2, hooks=hooks, launch_gate=lambda root, launch: None, max_gap_s=600.0, start_grace_s=600.0)
    a.update(kw)
    return a


def test_a_broken_writer_script_is_refused_in_milliseconds_with_its_file_and_line(tmp_path):
    script = tmp_path / "package.py"
    script.write_text(BROKEN)
    t = time.time()
    with pytest.raises(WP.WriterScriptRefused) as exc:
        WP.run_visible_writer(**_args(tmp_path, [sys.executable, str(script)]))
    assert time.time() - t < 10 and "package.py" in str(exc.value) and "invalid syntax" in str(exc.value)
    assert not (tmp_path / "progress").exists()                           # refused before any window, state file or Blender process


def test_a_broken_blender_script_named_inside_a_runner_is_found_too(tmp_path):
    script = tmp_path / "package.py"
    script.write_text(BROKEN)
    runner = tmp_path / "runner.py"
    runner.write_text(f"import subprocess,sys\nsys.exit(subprocess.run(['blender','-b','--python-exit-code','1','--python',{str(script)!r},'--','spec']).returncode)\n")
    t = time.time()
    with pytest.raises(WP.WriterScriptRefused) as exc:
        WP.run_visible_writer(**_args(tmp_path, [sys.executable, str(runner)]))
    assert time.time() - t < 10 and "package.py" in str(exc.value)


def test_a_clean_runner_and_script_pass_the_compile_check(tmp_path):
    ok = tmp_path / "ok.py"
    ok.write_text("x = 1\n")
    assert WP.script_compile_problems(tmp_path, [sys.executable, str(ok)]) == []


def test_a_writer_that_exits_zero_without_its_output_is_a_failure_with_a_reason_at_once(tmp_path):
    script = tmp_path / "quiet.py"
    script.write_text("import sys\nsys.exit(0)\n")              # what Blender does after swallowing a script error without --python-exit-code 1
    t = time.time()
    res = WP.run_visible_writer(**_args(tmp_path, [sys.executable, str(script)]))
    assert time.time() - t < 10 and res["build_ok"] is False and res["exit_code"] == 0
    assert "without its output" in res["failure_reason"] and "swallowed" in res["failure_reason"]


def test_a_writer_that_dies_non_zero_is_reported_at_once_not_after_a_capture_timeout(tmp_path):
    script = tmp_path / "boom.py"
    script.write_text("import sys\nprint('Traceback: boom')\nsys.exit(3)\n")
    t = time.time()
    res = WP.run_visible_writer(**_args(tmp_path, [sys.executable, str(script)], max_gap_s=3600.0, start_grace_s=3600.0))
    assert time.time() - t < 10 and res["build_ok"] is False and res["exit_code"] == 3 and "exited 3" in res["failure_reason"]


@pytest.mark.parametrize("path", ["factory/avatar/torso_board.py", "tools/base_v1_torso_c007_build.py", "tools/base_v1_torso_derive_build.py", "tools/base_v1_neck_shoulders_build.py"])
def test_every_generated_blender_runner_starts_blender_with_python_exit_code_1(path):
    text = (ROOT / path).read_text("utf-8")
    assert "'--python-exit-code','1','--python'" in text, path


def test_every_blender_script_a_job_launches_compiles():
    scripts = ["blender_scripts/authoring/base_v1_torso_package.py", "blender_scripts/qa/base_v1_torso_board_render.py", "blender_scripts/qa/base_v1_torso_export.py"]
    assert WP.script_compile_problems(ROOT, [str(ROOT / s) for s in scripts]) == []
