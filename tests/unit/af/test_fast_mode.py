"""`--fast`: the changed subset first, the slow families last, and a miss is never the proof."""
import subprocess
from pathlib import Path

from tools.af import fast
from tools.af.slow_families import SLOW_PATHS, is_slow


def make_repo(tmp_path):
    def w(rel, text=""):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    w("factory/avatar/alpha.py", "X = 1\n")
    w("factory/avatar/beta.py", "Y = 1\n")
    w("tests/unit/avatar/test_alpha.py", "from factory.avatar import alpha\n")
    w("tests/unit/avatar/test_uses_beta.py", "import factory.avatar.beta\n")
    w("tests/unit/avatar/test_unrelated.py", "def test_x(): pass\n")
    w("tests/unit/af/test_current_status.py", "import factory.avatar.alpha\n")
    for cmd in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base"]):
        subprocess.run(["git", *cmd], cwd=tmp_path, check=True, capture_output=True)
    return tmp_path


def test_a_changed_module_selects_its_named_and_importing_tests_not_unrelated_ones(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "factory/avatar/beta.py").write_text("Y = 2\n", encoding="utf-8")
    pl = fast.plan(repo=repo)
    assert pl["changed"] == ["factory/avatar/beta.py"]
    assert pl["phase1"] == ["tests/unit/avatar/test_uses_beta.py"]


def test_a_changed_test_file_and_an_untracked_one_are_selected(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "tests/unit/avatar/test_unrelated.py").write_text("def test_x(): assert True\n", encoding="utf-8")
    (repo / "tests/unit/avatar/test_new.py").write_text("def test_n(): pass\n", encoding="utf-8")
    assert fast.plan(repo=repo)["phase1"] == ["tests/unit/avatar/test_new.py", "tests/unit/avatar/test_unrelated.py"]


def test_the_slow_families_are_reported_apart_and_never_in_phase_one(tmp_path):
    repo = make_repo(tmp_path)
    (repo / "factory/avatar/alpha.py").write_text("X = 2\n", encoding="utf-8")
    pl = fast.plan(repo=repo)
    assert "tests/unit/af/test_current_status.py" in pl["affected_but_slow"]
    assert "tests/unit/af/test_current_status.py" not in pl["phase1"]
    assert "tests/unit/avatar/test_alpha.py" in pl["phase1"]


def test_is_slow_matches_files_and_directories_and_node_ids():
    assert is_slow("tests/unit/af/test_current_status.py::test_x[a b]")
    assert is_slow(r"tests\unit\rc1g\test_silhouettes.py")
    assert is_slow("tests/unit/generation_silhouette_score/test_calibration.py::t")
    assert not is_slow("tests/unit/af/test_current_statusX.py")
    assert not is_slow("tests/unit/rc1g/test_posecamera.py")
    assert all(s.startswith("tests/") for s in SLOW_PATHS)


def test_pytest_marks_the_slow_families(pytestconfig):
    import subprocess as sp, sys
    out = sp.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-m", "slow", "-p", "no:cacheprovider",
                  "tests/unit/af/test_current_status.py", "tests/unit/rc1g/test_posecamera.py"],
                 cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True).stdout
    assert "test_current_status.py" in out and "test_posecamera.py" not in out
