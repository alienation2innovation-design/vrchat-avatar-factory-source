"""The production writer carries no uncommitted code.

A clean worktree is what Gary asked for and it is currently unobtainable
-- the committed tree does not import. So this proves the narrower and
stronger thing: every repository module the writer's own process imported
is committed and unmodified. Negative fixtures throughout, because a
survey that believes its input is not a survey.
"""
from __future__ import annotations

import subprocess
import types

import pytest

from factory.qa import writerprovenance as W


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        done = subprocess.run(["git"] + list(args), cwd=str(tmp_path),
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout
    git("init", "-q")
    git("config", "user.email", "t@example.invalid")
    git("config", "user.name", "T")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    for name in ("clean.py", "edited.py"):
        (pkg / name).write_text("VALUE = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "base")
    (pkg / "edited.py").write_text("VALUE = 2\n", encoding="utf-8")
    (pkg / "brand_new.py").write_text("VALUE = 3\n", encoding="utf-8")
    return tmp_path


def _modules(repo, *names):
    """Fake sys.modules: name -> a module object with a __file__."""
    out = {}
    for name in names:
        module = types.ModuleType(name.replace("/", "."))
        module.__file__ = str(repo / name)
        out[name] = module
    out["json"] = __import__("json")            # outside the repo
    out["nofile"] = types.ModuleType("nofile")  # a namespace package
    return out


# --- what it sees --------------------------------------------------------

def test_only_repository_python_modules_are_surveyed(repo):
    paths = W.imported_repo_modules(repo, _modules(repo, "pkg/clean.py"))
    assert paths == ["pkg/clean.py"]


def test_a_module_outside_the_repository_is_not_this_modules_business(repo):
    """The stdlib and site-packages are pinned by config/factory.toml and
    the Blender pin, not by git."""
    paths = W.imported_repo_modules(repo, _modules(repo, "pkg/clean.py"))
    assert not any("json" in p for p in paths)


# --- what it refuses -----------------------------------------------------

def test_a_modified_imported_module_is_refused(repo):
    block = W.survey(repo, modules=_modules(repo, "pkg/clean.py",
                                            "pkg/edited.py"))
    assert block["clean"] is False
    assert any(r["path"] == "pkg/edited.py"
               and r["git"] == "MODIFIED_UNCOMMITTED" for r in block["dirty"])
    assert any("no uncommitted code" in p for p in W.refusals(block))


def test_an_untracked_imported_module_is_refused(repo):
    block = W.survey(repo, modules=_modules(repo, "pkg/brand_new.py"))
    assert [r["git"] for r in block["dirty"]] == ["UNTRACKED"]
    assert W.refusals(block)


def test_a_staged_but_uncommitted_module_is_still_refused(repo):
    """Staging is not committing, and `git add` is how the last
    contamination got in."""
    subprocess.run(["git", "add", "pkg/brand_new.py"], cwd=str(repo),
                   check=True, capture_output=True)
    block = W.survey(repo, modules=_modules(repo, "pkg/brand_new.py"))
    assert block["clean"] is False


def test_an_all_committed_writer_passes(repo):
    block = W.survey(repo, modules=_modules(repo, "pkg/clean.py"))
    assert block["clean"] is True
    assert W.refusals(block) == []
    assert W.require(repo, modules=_modules(repo, "pkg/clean.py")) == block


def test_require_raises_when_anything_is_dirty(repo):
    with pytest.raises(RuntimeError):
        W.require(repo, modules=_modules(repo, "pkg/edited.py"))


# --- it cannot be satisfied by assertion ---------------------------------

def test_a_survey_that_saw_nothing_is_not_a_survey(repo):
    block = W.survey(repo, modules={})
    assert any("names no imported modules" in p for p in W.refusals(block))


def test_a_caller_written_clean_flag_is_not_read(repo):
    block = W.survey(repo, modules=_modules(repo, "pkg/edited.py"))
    block["clean"] = True
    block["provenance_ok"] = True
    assert W.refusals(block), "refusals must read `dirty`, not a flag"


def test_a_foreign_document_is_refused(repo):
    assert W.refusals({"schema": "something-else", "dirty": []})


# --- the live tree -------------------------------------------------------

def test_this_very_process_can_be_surveyed():
    """Not an assertion about cleanliness -- an assertion that the
    instrument runs against the real repository and returns real rows."""
    block = W.survey(".")
    assert block["schema"] == W.SCHEMA
    assert block["imported_repo_modules"] >= 1
    assert len(block["head"]) == 40
    for row in block["modules"]:
        assert row["git"] == W.CLEAN or row["git"] in W.DIRTY_CODES.values()
