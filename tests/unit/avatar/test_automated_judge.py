import hashlib

from factory.avatar import automated_judge as J


def test_second_judge_stub_leaves_single_pass_judged_not_approved():
    first = {"family": "anthropic", "verdict": "PRESCREEN_PASS", "verdict_source": "claude-cli"}
    second = J.second_judge_stub()
    assert J.aggregate([first, second]) == "JUDGED"
    assert second["verdict"] == "UNAVAILABLE"


def test_two_distinct_families_can_approve_and_any_failure_rejects():
    assert J.aggregate([{"family": "anthropic", "verdict": "PASS"},
                        {"family": "xai", "verdict": "PASS"}]) == "APPROVED"
    assert J.aggregate([{"family": "anthropic", "verdict": "PASS"},
                        {"family": "xai", "verdict": "FAIL"}]) == "REJECTED"


def test_automated_verdict_rehashes_all_three_evidence_classes(tmp_path):
    evidence = {}
    for key in ("gate_table", "prescreen_log", "known_bad_control"):
        p = tmp_path / key
        p.write_text(key)
        evidence[key] = {"path": str(p), "sha256": hashlib.sha256(key.encode()).hexdigest()}
    verdict = {"by": "automated_judge", "candidate_sha256": "a" * 64,
               "state": "APPROVED", "evidence": evidence,
               "judges": [{"family": "anthropic", "verdict": "PASS"},
                           {"family": "xai", "verdict": "PASS"}]}
    assert J.verdict_problems(verdict, candidate_sha256="a" * 64, repo_root=tmp_path) == []
    (tmp_path / "gate_table").write_text("changed")
    assert any("does not rehash" in p for p in J.verdict_problems(
        verdict, candidate_sha256="a" * 64, repo_root=tmp_path))
