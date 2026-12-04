"""Lesson seq 59 (event b07e0b35-e00b-5756-8d49-ef8d9136260e), negative.

Failure mode: the accepted P-8k rest form (laneA_prep.py) and the worn
wrist station were produced by scripts that lived only in session
scratchpads, so a recipe step could name a producer that existed on one
disk and in no commit -- `problems()` checked only that the path existed.

`problems()` now refuses a step whose executable is not a
repository-relative path, and -- in a git work tree -- one that is not
committed at HEAD.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from factory import recipes as R
from tests.unit.recipes.test_production_recipes import _install, _recipe

REPO = Path(__file__).resolve().parents[3]


def _git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True,
                   capture_output=True)


def _git_repo(root: Path) -> Path:
    root.mkdir(parents=True)
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@t")
    _git(root, "config", "user.name", "t")
    _git(root, "config", "core.autocrlf", "false")
    return root


def _commit_all(root):
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "c")


def test_an_uncommitted_producer_is_refused(tmp_path):
    """THE 2026-09-26 SHAPE: the producer exists on this disk, nowhere else."""
    root = _git_repo(tmp_path / "repo")
    doc = _recipe(root)
    _install(root, doc)
    _commit_all(root)
    assert R.load_all(root), "positive control: the committed recipe loads"

    lane = "blender_scripts/laneA_prep.py"
    (root / lane).write_text("# lived in a scratchpad\n", encoding="utf-8")
    doc["steps"][0]["executable"]["path"] = lane
    _install(root, doc)
    with pytest.raises(R.RecipeError, match="not COMMITTED at HEAD"):
        R.load_all(root)


def test_a_staged_but_uncommitted_producer_is_still_refused(tmp_path):
    root = _git_repo(tmp_path / "repo")
    doc = _recipe(root)
    _install(root, doc)
    _commit_all(root)
    lane = "blender_scripts/armsweep.py"
    (root / lane).write_text("# staged only\n", encoding="utf-8")
    _git(root, "add", lane)
    doc["steps"][0]["executable"]["path"] = lane
    _install(root, doc)
    assert any("not COMMITTED" in p for p in R.problems(root, doc))


def test_a_scratchpad_path_outside_the_repository_is_refused(tmp_path):
    """Before this, an ABSOLUTE path joined onto repo_root resolved to the
    scratchpad file itself, so `_exists` passed -- with or without git."""
    scratch = tmp_path / "Temp" / "claude" / "scratchpad" / "laneA_prep.py"
    scratch.parent.mkdir(parents=True)
    scratch.write_text("# scratchpad producer\n", encoding="utf-8")
    root = tmp_path / "repo"
    root.mkdir()
    for path in (str(scratch), "../Temp/claude/scratchpad/laneA_prep.py"):
        doc = _recipe(root)
        doc["steps"][0]["executable"]["path"] = path
        assert (root / path).exists(), "the fixture needs the file to exist"
        bad = R.problems(root, doc)
        assert any("not a repository-relative path" in p for p in bad), bad


def test_outside_a_git_work_tree_the_commit_question_is_not_answered(tmp_path):
    """Honest scope: `committed_paths` says None, never 'all committed'."""
    root = tmp_path / "plain"
    root.mkdir()
    assert R.committed_paths(root, ["x.py"]) is None


def test_the_live_recipes_name_only_committed_producers():
    """LIVE: every recipe under contracts/recipes, against HEAD."""
    committed = R.committed_paths(REPO, ["pyproject.toml"])
    if committed is None:
        pytest.skip("this checkout is not a git work tree")
    for doc in R.load_all(REPO):
        paths = [s["executable"]["path"] for s in doc["steps"]]
        assert set(paths) <= R.committed_paths(REPO, paths), doc["recipe_id"]
