"""tools.af.unity_tests.judge: PASS only for a complete, successful run.

Codex 2026-09-29 reproduced PASS for a FAILED NUnit suite that contained one
passed test (the first version counted test cases and ignored the exit code
and the suites). Every negative here is a way a run can look green."""
from __future__ import annotations

import time

from tools.af import unity_tests as U

EXPECTED = ["A.one", "A.two"]


def xml(tmp_path, *, run="Passed", suite="Passed", site=None, cases=(("A.one", "Passed"), ("A.two", "Passed")),
        counters=""):
    s = ['<?xml version="1.0"?>', '<test-run result="%s"%s>' % (run, counters),
         '<test-suite type="TestFixture" fullname="A" result="%s"%s>' % (suite, ' site="%s"' % site if site else "")]
    for name, res in cases:
        s.append('<test-case fullname="%s" result="%s"/>' % (name, res))
    s += ["</test-suite>", "</test-run>"]
    p = tmp_path / "r.xml"
    p.write_text("\n".join(s), encoding="utf-8")
    return p


def test_a_complete_successful_run_passes(tmp_path):
    assert U.judge(xml(tmp_path), 0, EXPECTED)["verdict"] == "PASS"


def test_a_failed_suite_with_one_passed_test_fails(tmp_path):
    """Codex's reproduction."""
    r = U.judge(xml(tmp_path, run="Failed", suite="Failed", cases=(("A.one", "Passed"),)), 0, ["A.one"])
    assert r["verdict"] == "FAIL" and any("suite A: Failed" in x for x in r["reasons"])


def test_a_fixture_setup_or_teardown_failure_fails(tmp_path):
    for site in ("SetUp", "TearDown"):
        r = U.judge(xml(tmp_path, run="Failed", suite="Failed", site=site), 0, EXPECTED)
        assert r["verdict"] == "FAIL" and any(site in x for x in r["reasons"])


def test_a_nonzero_exit_fails_even_with_green_results(tmp_path):
    r = U.judge(xml(tmp_path), 1, EXPECTED)
    assert r["verdict"] == "FAIL" and any("exited 1" in x for x in r["reasons"])


def test_missing_empty_or_stale_results_are_no_results(tmp_path):
    assert U.judge(tmp_path / "absent.xml", 0, EXPECTED)["verdict"] == "NO_RESULTS"
    (tmp_path / "empty.xml").write_text("", encoding="utf-8")
    assert U.judge(tmp_path / "empty.xml", 0, EXPECTED)["verdict"] == "NO_RESULTS"
    p = xml(tmp_path)
    assert U.judge(p, 0, EXPECTED, started_at=time.time() + 60)["verdict"] == "NO_RESULTS"


def test_an_incomplete_selection_fails(tmp_path):
    r = U.judge(xml(tmp_path, cases=(("A.one", "Passed"),)), 0, EXPECTED)
    assert r["verdict"] == "FAIL" and r["missing_expected"] == ["A.two"]


def test_a_skipped_or_inconclusive_expected_test_fails(tmp_path):
    for res in ("Skipped", "Inconclusive"):
        r = U.judge(xml(tmp_path, cases=(("A.one", "Passed"), ("A.two", res))), 0, EXPECTED)
        assert r["verdict"] == "FAIL" and any("did not pass" in x for x in r["reasons"])


def test_no_expected_list_cannot_pass(tmp_path):
    r = U.judge(xml(tmp_path), 0, [])
    assert r["verdict"] == "FAIL" and any("coverage cannot be judged" in x for x in r["reasons"])


def test_the_receipt_is_bound_to_code():
    b = U.code_binding()
    assert len(b["head"]) == 40 and b["sources"] and len(b["sources_sha256"]) == 64
    assert any(k.startswith("unity/bridge/") for k in b["sources"])


def test_a_duplicated_identity_cannot_mask_a_failure(tmp_path):
    r = U.judge(xml(tmp_path, cases=(("A.one", "Failed"), ("A.one", "Passed"), ("A.two", "Passed"))), 0, EXPECTED)
    assert r["verdict"] == "FAIL" and any("duplicate test identities" in x for x in r["reasons"])


def test_duplicate_expected_entries_fail(tmp_path):
    r = U.judge(xml(tmp_path), 0, ["A.one", "A.one", "A.two"])
    assert r["verdict"] == "FAIL" and any("duplicate entries in the expected" in x for x in r["reasons"])


def test_contradictory_counters_fail(tmp_path):
    r = U.judge(xml(tmp_path, counters=' total="3" passed="3" failed="0"'), 0, EXPECTED)
    assert r["verdict"] == "FAIL" and any("total counter says 3" in x for x in r["reasons"])
    assert U.judge(xml(tmp_path, counters=' total="2" passed="2" failed="0"'), 0, EXPECTED)["verdict"] == "PASS"


def test_a_count_preserving_substitution_fails(tmp_path):
    """Two cases ran, two expected -- but one of them is not the expected one."""
    r = U.judge(xml(tmp_path, cases=(("A.one", "Passed"), ("A.renamed", "Passed"))), 0, EXPECTED)
    assert r["verdict"] == "FAIL"
    assert any("did not run" in x and "A.two" in x for x in r["reasons"])
    assert any("does not name" in x and "A.renamed" in x for x in r["reasons"])


def test_incomplete_parameterized_coverage_fails(tmp_path):
    exp = ["A.m(1)", "A.m(2)", "A.m(3)"]
    r = U.judge(xml(tmp_path, cases=(("A.m(1)", "Passed"), ("A.m(2)", "Passed"))), 0, exp)
    assert r["verdict"] == "FAIL" and r["missing_expected"] == ["A.m(3)"]
