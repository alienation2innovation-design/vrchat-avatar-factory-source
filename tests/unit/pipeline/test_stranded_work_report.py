"""P2 detector: the stranded-work report finds a seeded orphan commit in a fixture repo, treats a cherry-picked commit as merged, and applies the verdict rules."""
import subprocess
from datetime import date

from tools.phase import stranded_work_report as SW


def g(cwd, *a):
    subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True)


def test_orphan_commit_found_and_cherry_pick_counts_as_merged(tmp_path):
    g(tmp_path, "init", "-q", "-b", "m1")
    g(tmp_path, "config", "user.email", "t@t"); g(tmp_path, "config", "user.name", "t")
    (tmp_path / "a.txt").write_text("a"); g(tmp_path, "add", "."); g(tmp_path, "commit", "-qm", "base")
    g(tmp_path, "checkout", "-qb", "orphan"); (tmp_path / "b.txt").write_text("b"); g(tmp_path, "add", "."); g(tmp_path, "commit", "-qm", "orphan work")
    g(tmp_path, "checkout", "-qb", "picked", "m1"); (tmp_path / "c.txt").write_text("c"); g(tmp_path, "add", "."); g(tmp_path, "commit", "-qm", "picked work")
    g(tmp_path, "checkout", "-q", "m1"); g(tmp_path, "cherry-pick", "picked")
    rows = {r["branch"]: r for r in SW.report(str(tmp_path), "m1", with_status=False)}
    assert rows["orphan"]["unique_commits"] == 1 and rows["orphan"]["verdict"] == "MERGE-CANDIDATE"
    assert rows["picked"]["unique_commits"] == 0 and rows["picked"]["verdict"] == "ABANDON"


def test_verdict_rules():
    t = date(2026, 10, 21)
    assert SW.verdict(0, "", None, t) == "ABANDON"
    assert SW.verdict(3, "2026-08-01", None, t) == "PORT-OR-ABANDON"
    assert SW.verdict(3, "2026-10-15", None, t) == "MERGE-CANDIDATE"
    assert SW.verdict(3, "2026-10-15", "prog", t).startswith("CLAIMED:")
