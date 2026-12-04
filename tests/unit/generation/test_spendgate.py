"""The netguard allow rule for paid Meshy calls exists ONLY inside the gated path (spendgate.PaidRun); an ungated script is still refused."""
import json
from pathlib import Path

import pytest

from factory.generation import netguard, spendgate
from factory.generation.providers.meshy.endpoints import API_HOST
from factory.generation.providers.meshy.transport import Transport, RequestPhase
from factory.chronicle.writer import Chronicle

REPO = Path(__file__).resolve().parents[3]
SCRIPT = "tools/s6_meshy_garments.py"
SESSION = {"CLAUDECODE": "1", "CLAUDE_CODE_ENTRYPOINT": "cli"}
WT = "C:/Projects/vrchat-avatar-factory/worktrees/x"


def refusals(modules=None):
    """What netguard says for the Meshy host from an assistant session in a worktree (a simulated non-pytest process unless `modules` says otherwise)."""
    return netguard.egress_refusals(API_HOST, allowed_hosts=(API_HOST,), module_file=WT + "/factory/generation/netguard.py", env=SESSION, modules={} if modules is None else modules, cwd=WT, argv0=WT + "/t.py")


def run(tmp_path, script=SCRIPT, provider="meshy", main=None):
    return spendgate.PaidRun(script, provider, chronicle=Chronicle(tmp_path, "lord-z"), authority_resolver=lambda *a, **k: {"stub": True}, main_script=main or (str(REPO / SCRIPT)))


def test_without_a_paid_run_an_assistant_session_in_a_worktree_is_refused():
    r = refusals()
    assert any("worker lane" in x for x in r) and any("assistant session" in x for x in r)


def test_an_unregistered_script_cannot_open_a_paid_run(tmp_path):
    with pytest.raises(spendgate.SpendRefused, match="not registered"):
        with run(tmp_path, script="tools/phase/y4_build.py", main=str(REPO / "tools/phase/y4_build.py")):
            pass
    assert refusals()                                           # and nothing leaked


def test_a_script_other_than_the_registered_one_cannot_enter(tmp_path):
    with pytest.raises(spendgate.SpendRefused, match="not the registered"):
        with run(tmp_path, main="C:/somewhere/else.py"):
            pass


def test_a_provider_without_a_spend_policy_is_refused(tmp_path):
    with pytest.raises(spendgate.SpendRefused):
        with run(tmp_path, provider="other"):
            pass


def test_inside_a_paid_run_only_the_lane_and_session_refusals_are_lifted(tmp_path):
    with run(tmp_path) as pr:
        assert pr.run_id and pr.event_id
        assert refusals() == []                                  # worker lane + assistant session lifted for the Meshy host
        assert refusals(modules={"pytest": object()})            # the test-session refusal is absolute
        other = netguard.egress_refusals("evil.example.com", allowed_hosts=(API_HOST,), module_file=WT + "/factory/generation/netguard.py", env=SESSION, modules={}, cwd=WT, argv0=WT + "/t.py")
        assert other                                              # a host the policy does not name is still refused
        wrong_host = netguard.egress_refusals("api.meshy.ai", allowed_hosts=("api.example.com",), module_file=WT + "/f.py", env=SESSION, modules={}, cwd=WT, argv0=WT + "/t.py")
        assert any("allow-list" in x for x in wrong_host)         # the provider's own allow-list is never lifted
    assert refusals()                                             # leaving the run closes the rule


def test_run_started_is_in_the_chronicle_and_paid_calls_are_capped_and_recorded(tmp_path):
    c = Chronicle(tmp_path, "lord-z")
    with run(tmp_path) as pr:
        pol = pr.policy
        with pytest.raises(spendgate.SpendRefused, match="per-call maximum"):
            pr.authorise("x-a1", pol["per_call_max_credits"] + 1)
        n = pol["per_run_cap_credits"] // 30
        for i in range(n):
            pr.authorise("p%d-a1" % i, 30)
            assert pr.consume() == "p%d-a1" % i
        with pytest.raises(spendgate.SpendRefused, match="per-run cap"):
            pr.authorise("one-too-many", 30)
        evs = c.read()
        assert any(e["event_type"] == "run_started" for e in evs)
        assert sum(1 for e in evs if str(e.get("logical_key", "")).startswith("paid-call:")) == n


def test_a_post_needs_exactly_one_authorisation(tmp_path):
    with run(tmp_path) as pr:
        with pytest.raises(spendgate.SpendRefused, match="without an authorisation"):
            spendgate.consume_paid_authorisation(API_HOST)
        pr.authorise("a-a1", 30)
        assert spendgate.consume_paid_authorisation(API_HOST) == "a-a1"
        with pytest.raises(spendgate.SpendRefused):
            spendgate.consume_paid_authorisation(API_HOST)


def test_the_transport_refuses_a_live_post_outside_a_paid_run_before_any_socket():
    t = Transport(env={"MESHY_API_KEY": "msy_" + "x" * 30})
    with pytest.raises(netguard.EgressRefused, match="SPEND REFUSED"):
        t.perform(method="POST", url="https://api.meshy.ai/openapi/v1/multi-image-to-3d", phase=RequestPhase.SUBMIT, payload={"a": 1})


def test_the_spend_policy_names_the_caps():
    p = json.loads((REPO / "contracts/spend.json").read_text(encoding="utf-8"))["providers"]["meshy"]
    assert p["per_run_cap_credits"] >= 270 and p["per_call_max_credits"] >= 30 and "api.meshy.ai" in p["hosts"] and set(p["hosts"]) <= {"api.meshy.ai", "assets.meshy.ai"}
