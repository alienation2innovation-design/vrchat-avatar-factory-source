"""The enforcement LINK view (contracts/lessons/enforcement-links.json) may
lift a historical row to IMPLEMENTED only on the same proof a structured
entry gets: the check resolves and the negative regression is COLLECTED.
A link is never credited by name. Negative fixtures, record_not_live style:
each link below WOULD have fooled a reader that trusts named files.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.chronicle import enforcement as EN

ROW = {"event_id": "11111111-1111-5111-8111-111111111111", "seq": 9,
       "event_type": "lesson_retained",
       "enforcement": ["tests/unit/test_subject.py"]}      # legacy, file-only


class StubCollector:
    """Collects exactly the node ids it is given -- no pytest run."""

    def __init__(self, nodes):
        self.nodes = set(nodes)

    def prefetch(self, files):
        pass

    def collected(self, node):
        return node in self.nodes


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "factory").mkdir()
    (tmp_path / "factory" / "guard.py").write_text(
        "def refuse(x):\n    return not x\n", encoding="utf-8")
    (tmp_path / "tests" / "unit").mkdir(parents=True)
    (tmp_path / "tests" / "unit" / "test_guard.py").write_text(
        "def test_refuses():\n    assert True\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "run.json").write_text("{}", encoding="utf-8")
    return tmp_path


def _link(repo, entries, seq=9):
    path = repo / EN.LINKS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema": "af-lesson-enforcement-links/1",
                                "links": {ROW["event_id"]: {"seq": seq,
                                                            "enforcement": entries}}}),
                    encoding="utf-8")


NODE = "tests/unit/test_guard.py::test_refuses"
GOOD = {"check": "factory/guard.py::refuse", "negative_regression": NODE}


def test_without_a_link_a_file_only_row_stays_not_implemented(repo):
    got = EN.implementation(ROW, repo, StubCollector({NODE}))
    assert not got["ok"]


def test_a_link_with_a_resolving_check_and_a_collected_regression_implements(repo):
    _link(repo, [GOOD])
    got = EN.implementation(ROW, repo, StubCollector({NODE}))
    assert got["ok"] and got["source"] == "link overlay"


def test_a_linked_regression_that_is_not_collected_does_not_implement(repo):
    _link(repo, [GOOD])
    got = EN.implementation(ROW, repo, StubCollector(set()))
    assert not got["ok"]
    assert any("not collected" in r for r in got["reasons"])


def test_a_linked_check_symbol_that_does_not_exist_does_not_implement(repo):
    _link(repo, [dict(GOOD, check="factory/guard.py::protects_everything")])
    got = EN.implementation(ROW, repo, StubCollector({NODE}))
    assert not got["ok"]


def test_a_linked_evidence_file_is_not_a_check(repo):
    _link(repo, [dict(GOOD, check="docs/run.json")])
    got = EN.implementation(ROW, repo, StubCollector({NODE}))
    assert not got["ok"]
    assert any("evidence or output" in r for r in got["reasons"])


def test_a_link_naming_another_seq_links_nothing(repo):
    _link(repo, [GOOD], seq=10)
    assert EN.linked_entries(repo, ROW) is None
    got = EN.implementation(ROW, repo, StubCollector({NODE}))
    assert not got["ok"]


def test_the_real_links_file_names_only_existing_rows_and_checks():
    repo = Path(__file__).resolve().parents[3]
    doc = json.loads((repo / EN.LINKS_PATH).read_text(encoding="utf-8"))
    rows = {}
    for product in ("lord-z", "lord-zyvrax"):
        for line in (repo / "chronicle" / product / "events.jsonl").read_text(
                encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("event_type") == "lesson_retained":
                rows[r["event_id"]] = r
    for eid, link in doc["links"].items():
        assert eid in rows, eid
        assert rows[eid]["seq"] == link["seq"], eid
        for e in link["enforcement"]:
            path, symbol = EN.split_ref(e["check"])
            assert not EN.check_kind_problem(path), e
            assert (repo / path).is_file(), e
            if symbol:
                assert EN.resolve_symbol(repo, path, symbol)["ok"], e
            npath, name = EN.split_ref(e["negative_regression"])
            assert EN.is_test_path(npath) and name, e
            assert (repo / npath).is_file(), e


def test_a_helper_only_link_does_not_implement_even_when_it_resolves(repo):
    """seq 34 (2026-09-28): the back-off helper resolves and its regression
    is collected, but nothing on the production path calls it. A helper
    that protects nothing in production stays RECORDED, with the reason."""
    _link(repo, [dict(GOOD, integration="helper_only",
                      integration_note="no production caller")])
    got = EN.implementation(ROW, repo, StubCollector({NODE}))
    assert not got["ok"]
    assert any("HELPER-ONLY" in r for r in got["reasons"])
