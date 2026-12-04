"""``factory.gitenv.git_env`` — the repair, and the shape it must keep.

The last test in this file is the one that matters: it drives a REAL
``git`` through the exact malformed environment the sanctioned launcher
exports and asserts git starts. Everything above it is the unit-level
account of why it starts.

The negative control sits beside it. A test that only ever saw the
repaired environment succeed could not tell a working repair from a
``git`` that never minded the missing value in the first place, so
``test_the_unrepaired_environment_really_does_break_git`` asserts the
defect is still real on this machine.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

from factory.gitenv import COUNT, KEY, VALUE, git_env

#: Exactly what cmd.exe leaves behind when `set "GIT_CONFIG_VALUE_0="`
#: DELETES the variable instead of setting it empty.
LAUNCHER_BROKEN = {COUNT: "1", KEY.format(0): "credential.helper"}

needs_git = pytest.mark.skipif(
    shutil.which("git") is None,
    reason="git is not on PATH; the end-to-end half of this file needs it")


# --- the repair ------------------------------------------------------

def test_a_complete_pair_is_left_exactly_as_it_was():
    base = {COUNT: "1", KEY.format(0): "credential.helper",
            VALUE.format(0): ""}
    assert git_env(base) == base


def test_a_complete_pair_with_a_real_value_is_not_rewritten():
    base = {COUNT: "2",
            KEY.format(0): "credential.helper", VALUE.format(0): "",
            KEY.format(1): "core.autocrlf", VALUE.format(1): "false"}
    assert git_env(base) == base


def test_a_missing_value_is_supplied_as_the_empty_string():
    out = git_env(dict(LAUNCHER_BROKEN))
    assert out[VALUE.format(0)] == ""
    assert out[COUNT] == "1"


def test_only_the_incomplete_pair_is_touched():
    base = {COUNT: "3",
            KEY.format(0): "core.autocrlf", VALUE.format(0): "false",
            KEY.format(1): "credential.helper",
            KEY.format(2): "gc.auto", VALUE.format(2): "0"}
    out = git_env(base)
    assert out[VALUE.format(0)] == "false"
    assert out[VALUE.format(1)] == ""
    assert out[VALUE.format(2)] == "0"
    assert out[COUNT] == "3"


def test_a_missing_key_cannot_be_repaired_so_the_count_is_lowered():
    # An empty key is itself a parse error, so index 1 must become
    # unreachable. Git indexes positionally, so the count drops to the
    # number of LEADING complete pairs.
    base = {COUNT: "2",
            KEY.format(0): "core.autocrlf", VALUE.format(0): "false",
            VALUE.format(1): "orphan"}
    out = git_env(base)
    assert out[COUNT] == "1"
    assert out[KEY.format(0)] == "core.autocrlf"


def test_a_missing_key_at_the_front_excludes_everything_after_it():
    # A later complete pair is UNREACHABLE once the count has to drop
    # below it: lowering to "one complete pair" here would leave git
    # reading the broken index 0 again.
    base = {COUNT: "2", KEY.format(1): "core.autocrlf",
            VALUE.format(1): "false"}
    assert git_env(base)[COUNT] == "0"


# --- the no-ops ------------------------------------------------------

def test_no_count_at_all_is_a_no_op():
    base = {"PATH": "/usr/bin", "HOME": "/home/developer"}
    assert git_env(base) == base


def test_a_non_integer_count_is_a_no_op():
    # git will refuse this itself, and it should: guessing what "two"
    # meant would hide a different bug than the one we are fixing.
    base = {COUNT: "two", KEY.format(0): "credential.helper"}
    assert git_env(base) == base


def test_a_zero_count_is_a_no_op():
    base = {COUNT: "0", KEY.format(0): "credential.helper"}
    assert git_env(base) == base


# --- the property that is not negotiable -----------------------------

def test_the_keys_are_supplied_and_never_deleted():
    """Deleting GIT_CONFIG_* also makes git start. That is the trap.

    The launcher clears ``credential.helper`` on purpose. Dropping the
    variables would silently restore the system credential helper for
    every git call in the process tree -- a quiet capability regression
    bought with a loud failure. The repair must keep the intent.
    """
    out = git_env(dict(LAUNCHER_BROKEN))
    assert COUNT in out and out[COUNT] != "0"
    assert out[KEY.format(0)] == "credential.helper"
    assert VALUE.format(0) in out
    assert out[VALUE.format(0)] == ""


def test_the_source_mapping_is_never_mutated():
    base = dict(LAUNCHER_BROKEN)
    git_env(base)
    assert base == LAUNCHER_BROKEN


def test_the_default_base_is_the_process_environment(monkeypatch):
    monkeypatch.setenv(COUNT, "1")
    monkeypatch.setenv(KEY.format(0), "credential.helper")
    monkeypatch.delenv(VALUE.format(0), raising=False)
    assert git_env()[VALUE.format(0)] == ""


def test_the_tools_af_module_exposes_the_same_function():
    # tools/af/ imports by basename; the shim must be the same object,
    # never a second copy of the repair that can drift.
    import gitenv as tools_gitenv
    assert tools_gitenv.git_env is git_env


# --- the end-to-end proof --------------------------------------------

@needs_git
def test_the_unrepaired_environment_really_does_break_git(tmp_path):
    """The negative control: without this fix git does not start.

        error: missing config value GIT_CONFIG_VALUE_0
        fatal: unable to parse command-line config      (exit 128)
    """
    broken = {**_minimal_os_env(), **LAUNCHER_BROKEN}
    done = subprocess.run(["git", "init", "-q", str(tmp_path / "broken")],
                          capture_output=True, text=True, timeout=60,
                          env=broken)
    assert done.returncode != 0
    assert "GIT_CONFIG_VALUE_0" in done.stderr


@needs_git
def test_a_real_git_command_survives_the_malformed_environment(tmp_path):
    repaired = git_env({**_minimal_os_env(), **LAUNCHER_BROKEN})
    repo = tmp_path / "repo"

    def run(*args):
        return subprocess.run(["git", *args], capture_output=True,
                              text=True, timeout=60, env=repaired)

    assert run("init", "-q", str(repo)).returncode == 0, "git init failed"

    def in_repo(*args):
        return subprocess.run(["git", "-C", str(repo), *args],
                              capture_output=True, text=True, timeout=60,
                              env=repaired)

    assert in_repo("status", "--porcelain").returncode == 0

    # And the launcher's INTENT survived the repair. `--get-all` lists
    # every configured value in precedence order, and command-line
    # config is last; an empty value there is git's own spelling of
    # "no helper", which resets the chain. So the final entry must be
    # the empty string -- a machine with a system helper installed will
    # show it above, and that is exactly what is being overridden.
    shown = in_repo("config", "--get-all", "credential.helper")
    assert shown.returncode == 0
    assert shown.stdout.splitlines()[-1] == "", shown.stdout


def _minimal_os_env() -> dict:
    """Just enough real environment for git to run on this platform."""
    import os
    keep = ("PATH", "SYSTEMROOT", "SystemRoot", "COMSPEC", "TEMP", "TMP",
            "HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "PATHEXT")
    return {k: os.environ[k] for k in keep if k in os.environ}
