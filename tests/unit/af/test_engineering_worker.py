"""Engineering assignments: bounded ownership in an isolated tree, acceptance run by the controller before integration, merge only when accepted, an identical failing assignment is not launched twice."""
import subprocess
import sys
from pathlib import Path

import pytest

from tools.af import engineering_worker as EW


def _repo(tmp):
    def g(*a):
        subprocess.run(["git", *a], cwd=str(tmp), check=True, capture_output=True)
    g("init", "-q", "-b", "main")
    g("config", "user.name", "t")
    g("config", "user.email", "t@t")
    (tmp / "keep.txt").write_text("x", encoding="utf-8")
    (tmp / ".gitignore").write_text("builds/\n", encoding="utf-8")
    g("add", "-A")
    g("commit", "-q", "-m", "init")
    return tmp


def _brief(**kw):
    b = {"id": "b1", "product": "p", "candidate_sha256": "a" * 64, "deliverable": "write tools/new.py defining ANSWER = 42", "owner_paths": ["tools/new.py", "tests/test_new.py"],
         "acceptance": [sys.executable, "-c", "import sys; sys.path.insert(0, 'tools'); import new; assert new.ANSWER == 42"], "context": ["keep.txt"], "timeout": 60}
    b.update(kw)
    return b


def _writer(files):
    def runner(text, tree, timeout, max_turns):
        assert "a" * 64 in text and "tools/new.py" in text
        for rel, body in files.items():
            p = Path(tree) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
        return "DONE"
    return runner


def _head(repo):
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True).stdout.strip()


def test_an_accepted_deliverable_inside_the_owned_paths_is_merged(tmp_path):
    repo = _repo(tmp_path)
    before = _head(repo)
    res = EW.run(repo, _brief(), runner=_writer({"tools/new.py": "ANSWER = 42\n"}))
    assert res["status"] == "integrated" and _head(repo) != before
    assert (repo / "tools" / "new.py").read_text(encoding="utf-8") == "ANSWER = 42\n"


def test_a_change_outside_the_owned_paths_rejects_everything(tmp_path):
    repo = _repo(tmp_path)
    before = _head(repo)
    res = EW.run(repo, _brief(), runner=_writer({"tools/new.py": "ANSWER = 42\n", "contracts/record.json": "{}"}))
    assert res["status"] == "rejected" and "contracts/record.json" in res["detail"] and _head(repo) == before and not (repo / "tools" / "new.py").exists()


def test_the_workers_claim_is_not_acceptance(tmp_path):
    repo = _repo(tmp_path)
    before = _head(repo)
    res = EW.run(repo, _brief(), runner=_writer({"tools/new.py": "ANSWER = 41\n"}))                   # the worker says DONE; the acceptance check says otherwise
    assert res["status"] == "failed" and "acceptance failed" in res["detail"] and _head(repo) == before


def test_a_worker_that_changes_nothing_has_not_delivered(tmp_path):
    res = EW.run(_repo(tmp_path), _brief(), runner=_writer({}))
    assert res["status"] == "failed" and "changed nothing" in res["detail"]


def test_an_identical_failed_assignment_is_not_launched_again_but_a_revised_one_is(tmp_path):
    repo = _repo(tmp_path)
    calls = []

    def bad(text, tree, timeout, max_turns):
        calls.append(1)
        return "DONE"
    assert EW.run(repo, _brief(), runner=bad)["status"] == "failed"
    again = EW.run(repo, _brief(), runner=bad)
    assert again["status"] == "repeat_refused" and len(calls) == 1
    revised = EW.run(repo, _brief(deliverable="write tools/new.py defining ANSWER = 42 (the acceptance imports it from tools/)"), runner=_writer({"tools/new.py": "ANSWER = 42\n"}))
    assert revised["status"] == "integrated"


def test_the_assignment_id_follows_the_context_the_worker_will_read(tmp_path):
    repo = _repo(tmp_path)
    a = EW.assignment_id(repo, _brief())
    (repo / "keep.txt").write_text("changed", encoding="utf-8")
    assert EW.assignment_id(repo, _brief()) != a
