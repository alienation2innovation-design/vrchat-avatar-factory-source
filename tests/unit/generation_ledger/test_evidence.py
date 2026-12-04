"""The lane's required outputs are artifacts, not green dots.

Each one is regenerated here and checked for the specific facts it
exists to carry. A report that could be written without running the
code is not evidence.
"""

from __future__ import annotations

import json

import pytest

from . import evidence


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    out = tmp_path_factory.mktemp("evidence")
    written = evidence.write_all(out)
    return {name: json.loads(path.read_text(encoding="utf-8"))
            for name, path in written.items()}


def test_every_required_output_is_produced(artifacts):
    assert set(artifacts) == {
        "ledger_design.json", "atomicity_evidence.json",
        "spend_gate_matrix.json", "reconciliation_evidence.json",
        "egress_guard.json", "result.json"}
    for payload in artifacts.values():
        assert payload["approves"].startswith("NOTHING")


def test_the_result_digests_the_artifacts_it_names(artifacts):
    result = artifacts["result.json"]
    assert set(result["artifact_digests"]) == set(evidence.BUILDERS)
    assert all(len(d) == 64 for d in result["artifact_digests"].values())
    assert result["canonical_write"] is False
    assert result["blockers"] == "none"
    assert result["shared_defect"] == "none"


def test_the_result_says_what_was_deliberately_not_done(artifacts):
    result = artifacts["result.json"]
    joined = " ".join(result["deliberately_not_done"]).lower()
    assert "no http" in joined
    assert "not reimplemented" in joined
    assert "visual_pass" in joined
    # Every open item is labelled as a shared defect or not, explicitly.
    assert result["open_for_the_lead"]
    for item in result["open_for_the_lead"]:
        assert item["is_a_shared_defect"] is False


def test_the_design_artifact_names_what_was_not_done(artifacts):
    design = artifacts["ledger_design.json"]
    assert design["schema"]["validated_on_every_write"] is True
    assert design["state_machine"]["paid_state"] == "SUBMITTING"
    # Nothing leads back to SUBMITTING; from it there is no way to
    # AUTHORIZED, which is what makes "no second POST" structural.
    assert "AUTHORIZED" not in design["state_machine"][
        "exits_from_submitting"]
    assert design["durable_authorisation"]["token_storage"].startswith(
        "NEVER")
    assert any("no HTTP" in item for item in design["not_done"])
    assert design["example_record"]["state"] == "SUBMITTED"
    assert design["example_record"]["submit_attempts"] == 1


def test_the_atomicity_artifact_shows_a_clean_disk_after_every_crash(
        artifacts):
    atomicity = artifacts["atomicity_evidence.json"]
    for case in atomicity["crash_cases"]:
        assert case["raised"] is not None, case
        assert case["temp_files_left"] == [], case
    with_previous = [c for c in atomicity["crash_cases"]
                     if "previous record present" in c["crash_point"]
                     or "os.replace" in c["crash_point"]]
    assert with_previous and all(c["record_unchanged"] for c in with_previous)
    first_write = [c for c in atomicity["crash_cases"]
                   if "FIRST write" in c["crash_point"]][0]
    assert first_write["record_exists"] is False


def test_the_atomicity_artifact_proves_the_ordering_rule(artifacts):
    ordering = artifacts["atomicity_evidence.json"]["ordering_rule"]
    assert ordering["fsync_precedes_submit"] is True
    assert ordering["state_on_disk_at_that_instant"] == "SUBMITTING"
    assert ordering["submit_attempts_on_disk_at_that_instant"] == 1
    assert ordering["remote_task_id_at_that_instant"] is None

    undurable = artifacts["atomicity_evidence.json"][
        "an_undurable_write_sends_nothing"]
    assert undurable["driver_submit_calls"] == 0
    assert undurable["state_on_disk"] == "AUTHORIZED"


def test_the_atomicity_artifact_records_both_monotonicity_refusals(
        artifacts):
    monotonic = artifacts["atomicity_evidence.json"]["monotonicity"]
    assert monotonic["writing_the_same_revision_refused"] is True
    assert monotonic["reader_refusal_on_a_restored_older_file"] is not None
    assert "rolled-back" in monotonic["reader_refusal_on_a_restored_older_file"]


def test_the_spend_matrix_covers_all_eight_preconditions(artifacts):
    matrix = artifacts["spend_gate_matrix.json"]
    covered = {row["precondition"] for row in matrix["matrix"]}
    assert covered == {1, 2, 34, 5, 6, 7, 8}
    assert matrix["all_eight_in_one_pass"]["reason_count"] >= 8
    # The only row that is legitimately allowed to be empty.
    empty = [row for row in matrix["matrix"] if row["reason_count"] == 0]
    assert len(empty) == 1
    assert "NO ceiling" in empty[0]["scenario"]


def test_the_spend_matrix_shows_the_cumulative_arithmetic(artifacts):
    sums = artifacts["spend_gate_matrix.json"][
        "cumulative_credit_arithmetic"]
    assert [row["cumulative"] for row in sums["table"]] == [30, 60]
    assert sums["second_slot_refused"]
    assert any("exceeds the campaign credit ceiling 40" in reason
               for reason in sums["second_slot_refused"])
    assert sums["driver_submit_calls_for_the_refused_slot"] == 0


def test_the_reconciliation_artifact_shows_retrieve_first(artifacts):
    scenarios = artifacts["reconciliation_evidence.json"]["scenarios"]
    retrieved = scenarios[0]
    assert retrieved["retrieve_calls"] == ["task-1"]
    assert retrieved["list_recent_calls"] == []
    assert retrieved["state_after"] == "SUCCEEDED_REMOTE"


def test_the_reconciliation_artifact_shows_every_way_it_stays_blocked(
        artifacts):
    scenarios = {s["scenario"]: s for s in
                 artifacts["reconciliation_evidence.json"]["scenarios"]}
    blocked = [s for name, s in scenarios.items()
               if s["state_after"] == "SUBMISSION_OUTCOME_UNKNOWN"]
    assert len(blocked) >= 4
    for scenario in blocked:
        assert scenario["report"]["clear"] is False
        assert scenario["report"]["blocked"]

    matched = [s for s in scenarios.values()
               if s["state_after"] == "SUBMITTED"]
    assert len(matched) == 2                      # window match, key match
    for scenario in matched:
        assert scenario["report"]["recognised"][0]["evidence"]


def test_the_reconciliation_artifact_records_the_human_exit(artifacts):
    exit_block = artifacts["reconciliation_evidence.json"][
        "the_only_human_exit"]
    assert exit_block["state_after"] == "REFUSED"
    assert exit_block["terminal"] is True
    assert exit_block["submit_attempts_after"] == 1
    assert exit_block["campaign_blockers_before"]
    assert exit_block["campaign_blockers_after"] == []
    assert exit_block["leads_back_towards_a_post"] is False


def test_the_egress_guard_shows_this_lane_could_not_have_spent(artifacts):
    guard = artifacts["egress_guard.json"]
    assert guard["remote"]["allowed"] is False
    # `in_worktree` was True while this lane ran in its own worktree and
    # is False now the code lives in the main repo. That is an
    # environment fact that legitimately changed at integration, not a
    # property; the property is that the call is refused, with reasons.
    assert len(guard["remote"]["refusals"]) >= 2
    assert guard["loopback"]["allowed"] is True
    assert guard["credits_spent_by_this_lane"] == 0
    assert guard["provider_calls_made_by_this_lane"] == 0


def test_no_artifact_names_a_provider(artifacts, repo_root):
    """The neutrality scan covers ``factory/``; these files are evidence
    and are checked here instead.

    The patterns are loaded from the scanner itself rather than copied,
    so a name added there is enforced here too — a hand-kept duplicate
    of that list would drift the moment somebody added a provider.
    """
    import importlib.util
    import re
    import sys

    path = repo_root / "tests" / "unit" / "generation" / "neutrality.py"
    spec = importlib.util.spec_from_file_location("_neutrality", path)
    module = importlib.util.module_from_spec(spec)
    # `@dataclass` looks its own class's module up in sys.modules, so a
    # module loaded by path has to be registered before it is executed.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)

    assert len(module.PROVIDER_PATTERNS) >= 6
    blob = json.dumps(artifacts)
    for name, pattern in module.PROVIDER_PATTERNS.items():
        assert not re.search(pattern, blob, re.IGNORECASE), name
