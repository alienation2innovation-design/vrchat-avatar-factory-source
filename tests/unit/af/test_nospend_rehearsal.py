"""The no-spend rehearsal: prove the plumbing, on fixtures, end to end.

WHAT IT PROVES: that the chain from a stale lane through dispatch,
admission, a failed check, durable collection and the spending gate
behaves as declared.

WHAT IT DOES NOT PROVE, and this is the point rather than a disclaimer:
nothing here says anything about Meshy quality, mesh acceptability,
visual approval or release certification. A rehearsal that appeared to
grant any of those would be worse than no rehearsal, because it would be
a green light nobody meant to give.

IT CONSUMES NONE OF THE h1 VIEW FILES. That is the only reason it may
run before the input pack is complete, so it is ENFORCED AT RUNTIME by
`no_view_reads` below -- a fixture that makes opening anything under
`docs/r14/evidence/h1-views/` raise -- and not asserted by scanning this
file for filenames, which would pass just as happily if the read moved
into an imported module.
"""
from __future__ import annotations

import builtins
import json
import pathlib

import pytest

from factory.supervisor import board as B
from factory.supervisor import verdict as V
from tools.af import frontier as F
from tools.af import lead as L

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
H1_VIEWS = REPO_ROOT / "docs" / "r14" / "evidence" / "h1-views"


@pytest.fixture
def no_view_reads(monkeypatch):
    """Make any read under `h1-views/` fail loudly, for one test.

    The independence has to be a property of what the code DOES, not of
    what this file says. Both `open` and `Path.open` are covered because
    `read_text`, `read_bytes` and every image reader in the repo funnel
    through one or the other.
    """
    real_open = builtins.open
    touched: list[str] = []

    def _forbidden(target) -> bool:
        try:
            return H1_VIEWS in pathlib.Path(target).resolve().parents
        except (OSError, ValueError, TypeError):
            return False

    def guarded_open(file, *a, **kw):
        if _forbidden(file):
            touched.append(str(file))
            raise AssertionError(
                f"the rehearsal read {file}: it must consume none of the "
                f"h1 view artifacts, or 'the rehearsal passed' starts "
                f"carrying information about the input pack")
        return real_open(file, *a, **kw)

    def guarded_path_open(self, *a, **kw):
        return guarded_open(self, *a, **kw)

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(pathlib.Path, "open", guarded_path_open)
    yield touched
    assert touched == []


def test_the_guard_itself_actually_fires(no_view_reads):
    """A guard nobody proved is a guard that might be watching nothing.

    Without this, every test below could be passing because the fixture
    silently matched no path at all.
    """
    with pytest.raises(AssertionError, match="must consume none"):
        (H1_VIEWS / "views.json").read_text(encoding="utf-8")
    no_view_reads.clear()   # that one read was deliberate

    # and it does not block the rest of the repository
    assert (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")


# =====================================================================
# 1 - stale-lane exclusion
# =====================================================================

def _dag(nodes, capacity=12):
    return {"milestone": "AF-REHEARSAL",
            "resource_classes": {"blender": {"capacity": 1},
                                 "unity": {"capacity": 1},
                                 "host": {"capacity": capacity}},
            "nodes": nodes, "human_decisions_outstanding": []}


def _quiet_machine(monkeypatch, free_gib=32.0, total_gib=64.0, load=40):
    monkeypatch.setattr(F, "live_workers_detail", lambda: [])
    monkeypatch.setattr(F, "_live_workers", lambda: 0)
    monkeypatch.setattr(F, "memory_headroom",
                        lambda: {"total_gib": total_gib,
                                 "free_gib": free_gib,
                                 "load_pct": load,
                                 "commit_free_gib": free_gib})
    monkeypatch.setattr(F, "_blender_busy", lambda: False)
    monkeypatch.setattr(F, "lane_blockers", lambda repo=None: {
        "human_ruling": [], "unclassified": [], "malformed": [],
        "unclassified_count": 0, "malformed_count": 0})
    monkeypatch.setattr(F, "_lane_outcome", lambda t: None)
    monkeypatch.setattr(F, "_has_worktree", lambda t: False)


def test_stale_lanes_are_excluded_from_dispatch(monkeypatch, no_view_reads):
    """Closed, terminal and DEFERRED work never reaches the schedule.

    Three different reasons not to run and one shared consequence: they
    are not offered, and they do not satisfy a dependent either --
    deferring or closing work does not do it.
    """
    _quiet_machine(monkeypatch)
    nodes = [
        {"task_id": "live", "state": "READY", "resource": "host",
         "depends_on": []},
        {"task_id": "ruled-out", "state": "CLOSED_BY_RULING",
         "resource": "host", "depends_on": []},
        {"task_id": "terminal", "state": "TERMINAL", "resource": "host",
         "depends_on": []},
        {"task_id": "deferred", "state": "DEFERRED", "resource": "host",
         "depends_on": []},
        {"task_id": "downstream", "state": "READY", "resource": "host",
         "depends_on": ["deferred"]},
    ]
    monkeypatch.setattr(F, "load_dag", lambda m: _dag(nodes))
    result = F.evaluate("AF-REHEARSAL")

    assert result["startable_now"] == ["live"]
    for stale in ("ruled-out", "terminal", "deferred"):
        assert stale in result["closed"], stale
    assert "downstream" in result["blocked"], (
        "a deferred dependency must not satisfy its dependent")


# =====================================================================
# 2 - dispatch and admission
# =====================================================================

def test_dispatch_offers_work_when_the_machine_can_hold_it(monkeypatch,
                                                           no_view_reads):
    """Startable work beside a free slot, and the exit code that follows.

    I ASSERTED `CONTINUE` HERE AND IT WAS WRONG, which is worth keeping
    written down because the naming genuinely misleads. `frontier` sets
    `orchestrator_defect` for exactly this healthy case -- its own
    renderer reads "N node(s) can start right now ... LAUNCH THEM" -- and
    `decide()` maps any defect to FAILED so that a defect can never
    masquerade as "no work remaining". The two are reconciled at the exit
    code, on purpose and with the reasoning written at `lead.py:80`: a
    defect answers "may the Lead stop?" with NO, so it takes 3 beside
    CONTINUE, and 4 stays reserved for a FAILED that is not a defect.

    So the contract this pins is the JOIN, not the word: never terminal,
    never 4, and the operator is told which lanes to launch.
    """
    _quiet_machine(monkeypatch)
    nodes = [{"task_id": f"lane-{i}", "state": "READY", "resource": "host",
              "depends_on": []} for i in range(3)]
    monkeypatch.setattr(F, "load_dag", lambda m: _dag(nodes))
    result = F.evaluate("AF-REHEARSAL")

    assert len(result["startable_now"]) == 3
    assert result["host_free"] >= 3

    assessment = B.assess(evaluation=result)
    assert assessment["board"]["orchestrator_defect"] is True
    assert L.exit_code_for(assessment) == L.EXIT_CONTINUE
    assert L.exit_code_for(assessment) != L.EXIT_TERMINAL, "not finished"
    assert L.exit_code_for(assessment) != L.EXIT_FAILED, (
        "a launchable frontier is not a supervisor failure")


def test_the_defect_message_names_the_launchable_lanes(monkeypatch,
                                                       no_view_reads):
    """It used to say the bookkeeping was inconsistent. It is not.

    `decide()` prefers `defect_detail` and falls back to prose about
    corrupt supervisor state -- which sends the reader hunting for a
    problem that does not exist, when the actionable fact is a list of
    lane names. `defect_detail` was read by `decide()` and absent from
    `BOARD_KEYS`, so nothing caught it.
    """
    _quiet_machine(monkeypatch)
    monkeypatch.setattr(F, "load_dag", lambda m: _dag(
        [{"task_id": "lane-alpha", "state": "READY", "resource": "host",
          "depends_on": []}]))

    assessment = B.assess(evaluation=F.evaluate("AF-REHEARSAL"))
    why = assessment["verdict_row"]["why"]

    assert "lane-alpha" in why
    assert "can start right now" in why
    assert "bookkeeping is inconsistent" not in why

    assert "defect_detail" in B.BOARD_KEYS, (
        "decide() reads it, so the drift tuple has to list it")
    assert set(assessment["board"]) == set(B.BOARD_KEYS)


def test_dispatch_withholds_and_says_memory_when_it_cannot(monkeypatch,
                                                           no_view_reads):
    """And the whole chain agrees with it, down to the exit code.

    This is the live condition today: withheld for memory is not FAILED
    and is not finished, and every stage between the frontier and the
    process exit has to keep saying so.
    """
    _quiet_machine(monkeypatch, free_gib=4.0, total_gib=32.0, load=87)
    monkeypatch.setattr(F, "load_dag", lambda m: _dag(
        [{"task_id": "lane", "state": "READY", "resource": "host",
          "depends_on": []}]))

    result = F.evaluate("AF-REHEARSAL")
    assert result["startable_now"] == []
    assert {row["reason"] for row in result["withheld"]} == {"MEMORY_BLOCKED"}

    assessment = B.assess(evaluation=result)
    assert assessment["verdict"] == V.RESOURCE_BLOCKED
    assert L.exit_code_for(assessment) == L.EXIT_RESOURCE_BLOCKED
    assert L.exit_code_for(assessment) != L.EXIT_TERMINAL, "not finished"
    assert L.exit_code_for(assessment) != L.EXIT_FAILED, "not a defect"


# =====================================================================
# 3 - a failed check routes, rather than passing quietly
# =====================================================================

def test_a_failed_check_is_not_absorbed_by_a_clean_exit(no_view_reads):
    """Exit 0 with announced failures is FAIL, and silence is UNMEASURED.

    A stage that crashes is easy. A stage that exits cleanly while
    reporting failures is the one that used to be recorded as PASS, and
    it is the route this rehearsal has to exercise.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "_lbretopo_rehearsal", REPO_ROOT / "tools" / "lb_retopo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    failed = module.join_outcome(
        0, {"stage": "s", "ok": True, "failures": [{"pose": "x"}]})
    assert failed["stage_outcome"] == "FAIL"
    assert "stage_returncode" in failed["stage_outcome_joined"], (
        "the raw code stays visible as an input to the joined verdict")
    assert any("failures" in d for d in failed["stage_outcome_decided_by"]), (
        "and the announcement is what actually decided it")

    unmeasured = module.join_outcome(0, None, "the stage announced nothing")
    assert unmeasured["stage_outcome"] == "UNMEASURED"
    assert unmeasured["stage_outcome"] != "PASS"

    clean = module.join_outcome(0, {"stage": "s", "ok": True,
                                    "failures": []})
    assert clean["stage_outcome"] == "PASS"


# =====================================================================
# 4 - durable collection gates destruction
# =====================================================================

def test_durable_collection_precedes_destruction(no_view_reads):
    """Collection is checked BEFORE anything is removed, not after.

    Proven behaviourally in `test_durable_collection.py`; asserted here
    as an ordering, because the rehearsal's subject is that the steps
    connect in the right sequence.
    """
    from tools.af import broker

    assert hasattr(broker, "collect") and hasattr(broker, "uncollected")
    source = pathlib.Path(broker.__file__).read_text(encoding="utf-8")
    guard = source.index("refusing destructive cleanup")
    removal = source.index('"worktree", "remove", "--force"')
    assert guard < removal, (
        "the collection guard must be tested before anything is removed")


# =====================================================================
# 5 - the spending gate, and what a rehearsal may never do
# =====================================================================

def test_the_spending_gate_refuses_without_a_key_or_a_price(no_view_reads):
    """No key and no reviewed price -- no POST. Each is its own refusal."""
    from factory.generation import remote_contract as RC

    source = pathlib.Path(RC.__file__).read_text(encoding="utf-8")
    assert "no API key is present in the environment" in source
    assert "refusing rather than paying for an unreviewed" in source
    assert callable(RC.submit_refusals)


def test_the_consumed_campaign_cannot_be_reused(no_view_reads):
    """LIVE, not a fixture. The rejected attempt's consent is spent."""
    ledger = (REPO_ROOT / "builds" / "_ledger" / "generation"
              / "zyvrax-hand-1" / "slots" / "hand1-a.json")
    if not ledger.is_file():
        pytest.skip("the ledger record is not in this checkout")
    record = json.loads(ledger.read_text(encoding="utf-8"))
    assert record["submit_attempts"] == 1
    assert record["consumed_credits"] == 30

    campaign = json.loads(
        (REPO_ROOT / "agents" / "campaigns" / "zyvrax-hand-1.json")
        .read_text(encoding="utf-8"))
    assert campaign["spend"]["durable_authorization"] is False, (
        "a durable authorisation would let a spent consent be reused")


def test_the_rehearsal_grants_nothing(no_view_reads):
    """The clause that stops this from becoming a green light.

    Passing here says the plumbing connects. It says nothing about a
    mesh, an appearance or a release -- so the spend boundary must hang
    off the ARTIFACTS, never off a rehearsal that consumed none of them,
    and the three human gates must all still be unasked.
    """
    dag = json.loads((REPO_ROOT / "agents" / "dag" / "af-r14.json")
                     .read_text(encoding="utf-8"))
    nodes = {n["task_id"]: n for n in dag["nodes"]}

    boundary = nodes["HUMAN_BOUNDARY:h1-bounded-cost"]
    assert "h1-input-views" in boundary["depends_on"], (
        "the spend boundary must depend on the view artifacts")
    # I ASSERTED THE OPPOSITE HERE AND IT WAS WRONG. The rehearsal IS a
    # legitimate prerequisite of the cost request -- Gary's own ordering
    # was "the no-spend rehearsal ... THEN the bounded cost". Sequencing
    # the ask after the plumbing check is not the rehearsal granting
    # anything; what would be wrong is the rehearsal standing in for the
    # ARTIFACTS, which the h1-input-views edge above prevents.
    assert "h1-rehearsal" in boundary["depends_on"]

    # THE RULE, NOT THE MOMENT. Asserting all three gates are NOT_ASKED
    # was true when written and became false the moment Gary answered
    # the cost boundary -- turning his decision into a red test. What
    # holds always: each is a HUMAN node, and the two gates this
    # rehearsal must never influence are still unasked.
    for gate in ("HUMAN_BOUNDARY:h1-bounded-cost",
                 "HUMAN_BOUNDARY:h1-visual-approval",
                 "HUMAN_BOUNDARY:h1-quest-test"):
        assert nodes[gate].get("resource") == "human", gate
    for gate in ("HUMAN_BOUNDARY:h1-visual-approval",
                 "HUMAN_BOUNDARY:h1-quest-test"):
        assert nodes[gate]["state"] == "NOT_ASKED", (
            f"{gate} must not be reachable through a plumbing rehearsal")
