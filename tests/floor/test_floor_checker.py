"""The floor checker, driven to failure.

Lane ``z14-test-floor``.

A checker that has only ever seen a clean floor has not been tested, so
most of this file is about making the checker say ``UNEXPECTED: 1`` --
against synthetic runs here, and against a real pytest run with a real
injected failure in ``tools/af/testfloor.py``'s live demonstration.

The other half pins the rule the whole lane exists to defend: **no test
in this repository is deleted, skipped, xfailed or marked to make the
red count go down**. ``test_no_test_is_xfailed_anywhere`` is that rule
as an assertion rather than a paragraph, and it was GREEN when written
-- the tree carries zero ``xfail`` markers, so the first one to appear
is a deliberate act somebody has to defend.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
FLOOR_DIR = REPO_ROOT / "tests" / "floor"
COMMITTED_FLOOR = FLOOR_DIR / "zyvrax-test-floor.json"
BASELINE_SUMMARY = (FLOOR_DIR / "evidence"
                    / "baseline-worktree-prenamespace-summary.txt")


def _load_testfloor():
    """Import ``tools/af/testfloor.py`` the way this repo imports tools.

    ``tools/af`` is not an installed package; its modules are imported by
    basename with that directory on ``sys.path``, the way
    ``tests/conftest.py`` and the probe scripts already do it. Loading it
    by explicit file location instead means this file cannot be fooled by
    a same-named module somewhere else on the path.
    """
    path = REPO_ROOT / "tools" / "af" / "testfloor.py"
    spec = importlib.util.spec_from_file_location("af_testfloor", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["af_testfloor"] = module
    spec.loader.exec_module(module)
    return module


testfloor = _load_testfloor()


# --------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------

def _junit(tmp_path: Path, cases, name="run.xml") -> Path:
    """Write a JUnit XML in the shape pytest emits.

    ``cases`` is a sequence of ``(classname, name, outcome)``. An empty
    classname is how pytest reports a whole file that failed to COLLECT.
    """
    parts = ['<?xml version="1.0" encoding="utf-8"?>',
             '<testsuites name="pytest tests"><testsuite name="pytest">']
    for classname, case, outcome in cases:
        body = ""
        if outcome == "failure":
            body = '<failure message="assert 1 == 2">boom</failure>'
        elif outcome == "error":
            body = '<error message="collection failure">boom</error>'
        elif outcome == "skipped":
            body = '<skipped message="no blender"/>'
        parts.append(f'<testcase classname="{classname}" name="{case}" '
                     f'time="0.001">{body}</testcase>')
    parts.append("</testsuite></testsuites>")
    path = tmp_path / name
    path.write_text("".join(parts), encoding="utf-8", newline="\n")
    return path


def _floor(tmp_path: Path, entries, min_observed=3, name="floor.json",
           environments=("worktree", "main")) -> Path:
    payload = {
        "schema_version": testfloor.SCHEMA_VERSION,
        "base_sha": "0" * 40,
        "environments": list(environments),
        "invocation": {"argv": ["pytest"], "cwd_kind": "worktree"},
        "min_observed_tests": min_observed,
        "entries": entries,
    }
    path = tmp_path / name
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8",
                    newline="\n")
    return path


def _entry(node_id, classification="STRUCTURAL", outcome="failure",
           environments=("worktree",)):
    return {"id": node_id, "outcome": outcome,
            "classification": classification,
            "reason": "pinned by this test", "environments": list(environments)}


# --------------------------------------------------------------------
# canonical ids: the three spellings of one test
# --------------------------------------------------------------------

def test_the_three_spellings_of_one_test_fold_onto_one_key():
    """JUnit, short summary and floor id must all compare equal.

    They genuinely differ on disk: the summary says
    ``tests/unit/a/test_b.py::test_c`` and JUnit splits the same test
    into ``classname="tests.unit.a.test_b"`` plus ``name="test_c"``. If
    these did not fold together the checker would call every floor entry
    UNEXPECTED, which is the loud failure -- but it would also call a
    now-passing entry "not observed", which is the quiet one.
    """
    from_summary = testfloor.canonical_id("tests/unit/a/test_b.py::test_c")
    from_junit = testfloor.canonical_from_junit("tests.unit.a.test_b",
                                                "test_c")
    assert from_summary == from_junit == "tests/unit/a/test_b/test_c"


def test_a_class_based_node_id_folds_the_same_way():
    assert (testfloor.canonical_id("tests/unit/a/test_b.py::TestC::test_d")
            == testfloor.canonical_from_junit("tests.unit.a.test_b.TestC",
                                              "test_d"))


def test_a_parametrisation_suffix_survives_verbatim():
    """``[a.b/c]`` contains the separators canonicalisation rewrites.

    Folding the parameters too would merge two distinct parametrisations
    onto one key, and one of them would then be silently unrepresented.
    """
    key = testfloor.canonical_id("tests/unit/a/test_b.py::test_c[x.y/z]")
    assert key == "tests/unit/a/test_b/test_c[x.y/z]"
    assert key == testfloor.canonical_from_junit("tests.unit.a.test_b",
                                                 "test_c[x.y/z]")


def test_a_collection_error_folds_onto_its_file():
    """pytest reports a collection error with an EMPTY classname.

    The module path lands in ``name``, dotted. A file-level floor entry
    is written as the path, so both sides must reach the same key or a
    whole file's worth of collection failure reads as one UNEXPECTED red
    with no matching entry.
    """
    assert (testfloor.canonical_from_junit("", "tests.unit.a.test_b")
            == testfloor.canonical_id("tests/unit/a/test_b.py")
            == "tests/unit/a/test_b")


# --------------------------------------------------------------------
# the three numbers
# --------------------------------------------------------------------

def test_a_run_that_matches_its_floor_reports_zero_unexpected(tmp_path):
    floor = testfloor.Floor.load(_floor(tmp_path, [
        _entry("tests/unit/a/test_b.py::test_red"),
    ]))
    observations = testfloor.parse_junit(_junit(tmp_path, [
        ("tests.unit.a.test_b", "test_red", "failure"),
        ("tests.unit.a.test_b", "test_green", "passed"),
        ("tests.unit.a.test_b", "test_other", "passed"),
    ]))
    result = testfloor.compare(floor, observations, "worktree", "test")
    assert (len(result.expected_and_present),
            len(result.expected_and_now_passing),
            len(result.unexpected)) == (1, 0, 0)
    assert result.ok


def test_an_injected_extra_failure_reports_unexpected_one(tmp_path):
    """THE ONE THAT MATTERS.

    Same floor, same run, plus one red the floor does not name. The
    count must be exactly 1 and the offending node id must be in the
    rendered report -- a number without a name sends the reader back to
    eyeballing, which is the practice this lane replaces.
    """
    floor = testfloor.Floor.load(_floor(tmp_path, [
        _entry("tests/unit/a/test_b.py::test_red"),
    ]))
    observations = testfloor.parse_junit(_junit(tmp_path, [
        ("tests.unit.a.test_b", "test_red", "failure"),
        ("tests.unit.a.test_b", "test_green", "passed"),
        ("tests.unit.c.test_d", "test_brand_new_regression", "failure"),
    ]))
    result = testfloor.compare(floor, observations, "worktree", "test")
    assert len(result.unexpected) == 1
    assert len(result.expected_and_present) == 1
    assert not result.ok

    rendered = testfloor.render(result)
    assert "UNEXPECTED:               1" in rendered
    assert "test_brand_new_regression" in rendered


def test_an_unexpected_collection_error_is_also_caught(tmp_path):
    """A file that will not import is the loudest possible regression.

    It is also the one most likely to be missed, because it does not
    appear in a FAILED line at all -- it appears as ERROR, with an empty
    classname, and it takes every test in that file out of the run.
    """
    floor = testfloor.Floor.load(_floor(tmp_path, [
        _entry("tests/unit/a/test_b.py::test_red"),
    ]))
    observations = testfloor.parse_junit(_junit(tmp_path, [
        ("tests.unit.a.test_b", "test_red", "failure"),
        ("tests.unit.a.test_b", "test_green", "passed"),
        ("", "tests.unit.z.test_will_not_import", "error"),
    ]))
    result = testfloor.compare(floor, observations, "worktree", "test")
    assert len(result.unexpected) == 1
    assert result.unexpected[0].outcome == "error"


def test_a_floor_entry_that_now_passes_is_counted_not_ignored(tmp_path):
    """A red that got fixed must be visible, so the floor can shrink.

    If this were folded into "not observed" the floor would only ever
    grow, and an entry whose subject was fixed years ago would go on
    excusing a future red with the same name.
    """
    floor = testfloor.Floor.load(_floor(tmp_path, [
        _entry("tests/unit/a/test_b.py::test_red"),
        _entry("tests/unit/a/test_b.py::test_was_red", "FIXABLE"),
    ]))
    observations = testfloor.parse_junit(_junit(tmp_path, [
        ("tests.unit.a.test_b", "test_red", "failure"),
        ("tests.unit.a.test_b", "test_was_red", "passed"),
        ("tests.unit.a.test_b", "test_green", "passed"),
    ]))
    result = testfloor.compare(floor, observations, "worktree", "test")
    assert result.expected_and_now_passing == [
        "tests/unit/a/test_b.py::test_was_red"]
    assert len(result.unexpected) == 0


def test_a_floor_entry_that_was_skipped_is_not_called_passing(tmp_path):
    """Skipped is not passing, and must never shrink the floor.

    ``-m "not blender"`` and a missing Blender both turn tests into
    skips. Counting a skip as a fix would delete a real red from the
    floor on the strength of a run that never executed it.
    """
    floor = testfloor.Floor.load(_floor(tmp_path, [
        _entry("tests/unit/a/test_b.py::test_red"),
    ]))
    observations = testfloor.parse_junit(_junit(tmp_path, [
        ("tests.unit.a.test_b", "test_red", "skipped"),
        ("tests.unit.a.test_b", "test_green", "passed"),
        ("tests.unit.a.test_b", "test_other", "passed"),
    ]))
    result = testfloor.compare(floor, observations, "worktree", "test")
    assert result.expected_and_now_passing == []
    assert result.not_observed == ["tests/unit/a/test_b.py::test_red"]


def test_an_entry_from_another_environment_is_not_unexpected(tmp_path):
    """A red described for the MAIN repo is still a described red.

    The netguard pair is green in the main repo and red in every
    worktree. If a main-only entry counted as UNEXPECTED in a worktree,
    the number that matters would carry known noise, and a reader who
    learns to discount it has lost the whole instrument.
    """
    floor = testfloor.Floor.load(_floor(tmp_path, [
        _entry("tests/unit/a/test_b.py::test_red", environments=("worktree",)),
        _entry("tests/unit/a/test_b.py::test_main_only",
               environments=("main",)),
    ]))
    observations = testfloor.parse_junit(_junit(tmp_path, [
        ("tests.unit.a.test_b", "test_red", "failure"),
        ("tests.unit.a.test_b", "test_main_only", "failure"),
        ("tests.unit.a.test_b", "test_green", "passed"),
    ]))
    result = testfloor.compare(floor, observations, "worktree", "test")
    assert len(result.unexpected) == 0
    assert result.expected_and_present == ["tests/unit/a/test_b.py::test_red"]


# --------------------------------------------------------------------
# refusals: the false-green vectors
# --------------------------------------------------------------------

def test_a_collapsed_run_is_refused_rather_than_reported_clean(tmp_path):
    """The flattering shape of a broken run.

    A run interrupted during collection reports a handful of tests and
    therefore almost no unexpected reds. Reporting UNEXPECTED: 0 on that
    would be a false green of the exact kind this repository keeps
    paying for, so it refuses instead.
    """
    floor = testfloor.Floor.load(_floor(tmp_path, [
        _entry("tests/unit/a/test_b.py::test_red"),
    ], min_observed=900))
    observations = testfloor.parse_junit(_junit(tmp_path, [
        ("", "tests.unit.avatar.test_parity_readers", "error"),
    ]))
    with pytest.raises(testfloor.RunRefused) as excinfo:
        testfloor.compare(floor, observations, "worktree", "test")
    assert "did not finish" in str(excinfo.value)


def test_a_floor_with_no_entries_at_all_still_compares(tmp_path):
    """The repaired tree must not be the one case the checker refuses.

    Found by the live injection demonstration, not by reasoning: the
    environment list was originally INFERRED from the entries, so a floor
    that named no failures knew no environments and refused every run
    against it. That is backwards -- a floor with zero entries is this
    lane's goal state, and the checker must be able to say
    ``UNEXPECTED: 0`` about it and then ``UNEXPECTED: 1`` the moment
    something breaks.
    """
    floor = testfloor.Floor.load(_floor(tmp_path, [], min_observed=2,
                                        environments=("worktree",)))
    assert floor.environments() == {"worktree"}

    clean = testfloor.parse_junit(_junit(tmp_path, [
        ("tests.unit.a.test_b", "test_one", "passed"),
        ("tests.unit.a.test_b", "test_two", "passed"),
    ], name="clean.xml"))
    result = testfloor.compare(floor, clean, "worktree", "test")
    assert (len(result.expected_and_present), len(result.unexpected)) == (0, 0)

    dirty = testfloor.parse_junit(_junit(tmp_path, [
        ("tests.unit.a.test_b", "test_one", "passed"),
        ("tests.unit.a.test_b", "test_two", "failure"),
    ], name="dirty.xml"))
    assert len(testfloor.compare(floor, dirty, "worktree", "test")
               .unexpected) == 1


def test_an_entry_scoped_to_an_undeclared_environment_is_refused(tmp_path):
    """An unmeasured environment name would excuse a red forever.

    ``environments: ["staging"]`` on a floor that only ever measured
    ``worktree`` removes that entry from every comparison while still
    reading, to a human, like the failure is accounted for.
    """
    entry = _entry("tests/unit/a/test_b.py::test_red",
                   environments=("staging",))
    with pytest.raises(ValueError, match="never declared"):
        testfloor.Floor.load(_floor(tmp_path, [entry],
                                    environments=("worktree",)))


def test_the_committed_floor_declares_its_environments():
    floor = testfloor.Floor.load(COMMITTED_FLOOR)
    assert floor.environments() == {"worktree"}, (
        "this floor was measured in a worktree only; 'main' is a different "
        "environment and asking about it must refuse, not guess")


def test_an_environment_the_floor_does_not_describe_is_refused(tmp_path):
    floor = testfloor.Floor.load(_floor(tmp_path, [
        _entry("tests/unit/a/test_b.py::test_red"),
    ], min_observed=0))
    with pytest.raises(testfloor.RunRefused):
        testfloor.compare(floor, [], "some-machine-nobody-measured", "test")


def test_a_floor_entry_without_a_reason_is_refused(tmp_path):
    entry = _entry("tests/unit/a/test_b.py::test_red")
    entry["reason"] = "   "
    with pytest.raises(ValueError, match="no reason"):
        testfloor.Floor.load(_floor(tmp_path, [entry]))


def test_an_invented_classification_is_refused(tmp_path):
    entry = _entry("tests/unit/a/test_b.py::test_red")
    entry["classification"] = "PROBABLY_FINE"
    with pytest.raises(ValueError, match="PROBABLY_FINE"):
        testfloor.Floor.load(_floor(tmp_path, [entry]))


def test_a_floor_entry_describing_a_pass_is_refused(tmp_path):
    """The floor may only describe reds.

    An entry with outcome ``passed`` would be a way to list a green test
    as "expected", and the next reader would take the entry count for a
    red count.
    """
    entry = _entry("tests/unit/a/test_b.py::test_red", outcome="passed")
    with pytest.raises(ValueError, match="describes a RED"):
        testfloor.Floor.load(_floor(tmp_path, [entry]))


def test_a_duplicate_entry_is_refused(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        testfloor.Floor.load(_floor(tmp_path, [
            _entry("tests/unit/a/test_b.py::test_red"),
            _entry("tests/unit/a/test_b.py::test_red", "FIXABLE"),
        ]))


# --------------------------------------------------------------------
# the CLI: the exit code is the third number
# --------------------------------------------------------------------

def test_the_cli_exits_zero_when_nothing_is_unexpected(tmp_path, capsys):
    floor = _floor(tmp_path, [_entry("tests/unit/a/test_b.py::test_red")])
    run = _junit(tmp_path, [
        ("tests.unit.a.test_b", "test_red", "failure"),
        ("tests.unit.a.test_b", "test_green", "passed"),
        ("tests.unit.a.test_b", "test_other", "passed"),
    ])
    code = testfloor.main(["check", "--junit-xml", str(run),
                           "--floor", str(floor), "--environment", "worktree"])
    assert code == 0
    assert "UNEXPECTED:               0" in capsys.readouterr().out


def test_the_cli_exits_one_on_an_unexpected_red(tmp_path, capsys):
    floor = _floor(tmp_path, [_entry("tests/unit/a/test_b.py::test_red")])
    run = _junit(tmp_path, [
        ("tests.unit.a.test_b", "test_red", "failure"),
        ("tests.unit.a.test_b", "test_green", "passed"),
        ("tests.unit.c.test_d", "test_new", "failure"),
    ])
    code = testfloor.main(["check", "--junit-xml", str(run),
                           "--floor", str(floor), "--environment", "worktree"])
    assert code == 1
    assert "UNEXPECTED:               1" in capsys.readouterr().out


def test_the_cli_exits_two_on_a_refused_run(tmp_path, capsys):
    """A refusal is neither pass nor fail, and must not read as either."""
    floor = _floor(tmp_path, [_entry("tests/unit/a/test_b.py::test_red")],
                   min_observed=5000)
    run = _junit(tmp_path, [("tests.unit.a.test_b", "test_red", "failure")])
    code = testfloor.main(["check", "--junit-xml", str(run),
                           "--floor", str(floor), "--environment", "worktree"])
    assert code == 2
    assert "RUN REFUSED" in capsys.readouterr().out


def test_the_cli_writes_a_json_comparison(tmp_path):
    floor = _floor(tmp_path, [_entry("tests/unit/a/test_b.py::test_red")])
    run = _junit(tmp_path, [
        ("tests.unit.a.test_b", "test_red", "failure"),
        ("tests.unit.a.test_b", "test_green", "passed"),
        ("tests.unit.c.test_d", "test_new", "failure"),
    ])
    out = tmp_path / "comparison.json"
    testfloor.main(["check", "--junit-xml", str(run), "--floor", str(floor),
                    "--environment", "worktree", "--json", str(out)])
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["unexpected"] == 1
    assert payload["detail"]["unexpected"][0]["id"].endswith("test_new")


# --------------------------------------------------------------------
# the short-summary reader
# --------------------------------------------------------------------

def test_the_short_summary_reader_agrees_with_junit(tmp_path):
    """``-rfE`` text and JUnit must produce the same keys.

    The text reader exists because a saved console log is often the only
    surviving evidence of a run. It is lossy -- it sees only reds -- so
    it must at least agree with JUnit about WHICH reds.
    """
    summary = tmp_path / "run.txt"
    summary.write_text(
        "=========================== short test summary info "
        "===========================\n"
        "FAILED tests/unit/a/test_b.py::test_red - assert 1 == 2\n"
        "ERROR tests/unit/a/test_b.py - AssertionError: nope\n"
        "1 failed, 2 passed in 1.00s\n", encoding="utf-8", newline="\n")
    keys = {o.key for o in testfloor.parse_short_summary(summary)}
    assert keys == {"tests/unit/a/test_b/test_red", "tests/unit/a/test_b"}


# --------------------------------------------------------------------
# the committed floor
# --------------------------------------------------------------------

def test_the_committed_floor_loads_and_is_fully_classified():
    """Every entry, a classification from the fixed set and a reason.

    ``Floor.load`` enforces both, so this is the assertion that the
    COMMITTED file -- not a fixture -- satisfies them.
    """
    floor = testfloor.Floor.load(COMMITTED_FLOOR)
    assert floor.entries, "an empty floor describes nothing"
    for entry in floor.entries:
        assert entry.classification in testfloor.CLASSIFICATIONS
        assert entry.reason.strip()
        assert entry.environments


def test_the_committed_floor_names_the_exact_invocation_it_describes():
    """A floor that does not say how it was measured is not checkable.

    ``-m "not blender"`` deselects a different set from a full run, and a
    worktree has no ``builds/`` while the main repo does. Two numbers
    measured under different invocations do not subtract.
    """
    floor = testfloor.Floor.load(COMMITTED_FLOOR)
    invocation = floor.invocation
    assert invocation["argv"], "the floor must record the argv it describes"
    assert "-m" in invocation["argv"]
    assert invocation["markers"] == "not blender"
    assert invocation["cwd_kind"] in ("worktree", "main")
    assert invocation["builds_present"] is False


def test_the_committed_floor_matches_the_recorded_baseline_run():
    """The floor is exactly the reds of the run it cites -- no more.

    Without this, an entry could be added for a failure that never
    happened, and it would then excuse that failure the first time it
    appeared for real.
    """
    floor = testfloor.Floor.load(COMMITTED_FLOOR)
    measured = {o.key for o in testfloor.parse_short_summary(BASELINE_SUMMARY)}
    declared = {e.key for e in floor.for_environment("worktree")}
    assert declared == measured, (
        "floor-only: " + repr(sorted(declared - measured)) +
        " ; run-only: " + repr(sorted(measured - declared)))


def test_the_recorded_baseline_run_checks_clean_against_the_floor(tmp_path):
    """Negative control for the whole instrument.

    The checker must say UNEXPECTED: 0 for the very run the floor was
    cut from. If it does not, the floor and the checker disagree about
    what an id is, and every later comparison is noise.
    """
    floor = testfloor.Floor.load(COMMITTED_FLOOR)
    observations = list(testfloor.parse_short_summary(BASELINE_SUMMARY))
    # The text reader sees only reds, so pad the observation count with
    # the passes the recorded run reported; the padding is green and
    # cannot affect any of the three numbers.
    passes = floor.min_observed_tests - len(observations)
    observations += [testfloor.Observation(f"pad/test_{i}", f"pad::{i}",
                                           "passed")
                     for i in range(max(0, passes))]
    result = testfloor.compare(floor, observations, "worktree", "recorded")
    assert len(result.unexpected) == 0, testfloor.render(result)
    assert len(result.expected_and_present) == len(
        floor.for_environment("worktree"))


def test_injecting_one_red_into_the_real_recorded_run_reports_unexpected_one():
    """The demonstration required by the brief, on the REAL floor.

    Same recorded baseline, plus one red that does not exist. Against
    the committed floor -- not a fixture -- the answer must be exactly
    one, and it must name the intruder.
    """
    floor = testfloor.Floor.load(COMMITTED_FLOOR)
    observations = list(testfloor.parse_short_summary(BASELINE_SUMMARY))
    observations.append(testfloor.Observation(
        testfloor.canonical_id(
            "tests/unit/avatar/test_region_contract.py::test_injected"),
        "tests/unit/avatar/test_region_contract.py::test_injected",
        "failure", "injected by test_floor_checker"))
    observations += [testfloor.Observation(f"pad/test_{i}", f"pad::{i}",
                                           "passed")
                     for i in range(floor.min_observed_tests)]
    result = testfloor.compare(floor, observations, "worktree", "injected")
    assert len(result.unexpected) == 1
    assert "test_injected" in testfloor.render(result)


# --------------------------------------------------------------------
# the rule this lane exists to defend
# --------------------------------------------------------------------

def test_no_test_is_xfailed_anywhere():
    """No red may be converted into an invisible one.

    Measured at base ``20191c8``: the whole ``tests/`` tree carries zero
    ``xfail`` markers. That is worth keeping, because ``xfail`` is the
    cheapest possible way to make this lane's number go down while making
    the repository strictly less honest. If you are here because this
    test went red, the question is not how to appease it -- it is whether
    the marker you just added is a decision somebody is willing to sign.
    """
    offenders = []
    for path in sorted((REPO_ROOT / "tests").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        if path == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if "xfail" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == [], (
        "xfail markers appeared in: " + ", ".join(offenders))
