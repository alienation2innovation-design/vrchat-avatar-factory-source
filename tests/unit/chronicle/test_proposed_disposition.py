"""PROPOSED:<path> accounts for a failed item with a validated lesson PROPOSAL; it is never a retained or enforced lesson."""
import json
from pathlib import Path

from factory.chronicle import iteration as IT


def test_proposed_is_a_known_disposition_and_validates_the_file(tmp_path):
    assert "PROPOSED" in IT.DISPOSITIONS
    assert IT._proposal_problems(tmp_path, "nope.json") and "does not exist" in IT._proposal_problems(tmp_path, "nope.json")[0]
    (tmp_path / "p.json").write_text(json.dumps({"lessons": [{"headline": "h", "the_general_rule": "r"}]}), encoding="utf-8")
    assert IT._proposal_problems(tmp_path, "p.json") == []
    (tmp_path / "bad.json").write_text(json.dumps({"lessons": [{"headline": "h"}]}), encoding="utf-8")
    assert IT._proposal_problems(tmp_path, "bad.json")
    (tmp_path / "empty.json").write_text("{}", encoding="utf-8")
    assert IT._proposal_problems(tmp_path, "empty.json")


def test_proposal_outside_the_repository_is_refused(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    (tmp_path / "out.json").write_text(json.dumps({"lessons": [{"headline": "h", "the_general_rule": "r"}]}), encoding="utf-8")
    assert "outside the repository" in IT._proposal_problems(repo, "../out.json")[0]
