"""Unity MCP admission policy. Every test is a refusal fixture.

THE SERVER IS NOT THE BOUNDARY AND IS NEVER ASKED TO BE. Upstream's own
group gating is client-side -- `tool_groups.py` says "Use manage_tools
to activate/deactivate groups per session" -- and its tools are
verb-dispatched, so `manage_gameobject` covers create, modify, delete
and duplicate under one name. Neither a group setting nor a name
allow-list can express the read/write line, which is why admission here
is per `(tool, action)` pair behind typed capability names.

What these tests prove is that the FACTORY refuses to construct the
call. They prove nothing about whether the server would have declined
it, and that distinction is asserted below rather than left implied.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.unity.mcp.policy import (CONTRACT_PATH, PINNED_COMMIT,
                                      PINNED_TAG, SCHEMA, TELEMETRY_OFF_ENV,
                                      UnityMcpRefused, load_policy)

CONTRACT = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def policy():
    return load_policy()


# ------------------------------------------------------- the pinned build

def test_the_commit_is_the_pin_not_the_tag(policy):
    assert policy.pinned_commit == PINNED_COMMIT
    assert len(policy.pinned_commit) == 40
    assert policy.pinned_tag == PINNED_TAG
    assert CONTRACT["upstream"]["annotated_tag_object"] != PINNED_COMMIT, (
        "the annotated tag OBJECT and the commit it dereferences to are "
        "different sha values; conflating them is how a pin drifts")


def test_a_server_that_is_not_the_pinned_build_is_refused(policy):
    with pytest.raises(UnityMcpRefused, match="the pin is"):
        policy.check_server_identity("0" * 40)


def test_the_pinned_build_is_accepted(policy):
    """The control. A check that refuses everything proves nothing."""
    assert policy.check_server_identity(PINNED_COMMIT, PINNED_TAG) is None


# ------------------------------------------------- Gary's denial fixtures

@pytest.mark.parametrize("tool", [
    "execute_code",            # arbitrary C#
    "manage_script",           # script mutation
    "script_apply_edits",      # script mutation
    "manage_packages",         # package install / manifest mutation
    "manage_build",            # build execution
    "generate_image",          # paid hosted provider + upload
    "generate_audio",
    "generate_model",
    "find_in_file",            # arbitrary filesystem read
    "execute_menu_item",       # arbitrary menu execution
    "manage_scene",            # scene mutation
    "manage_prefabs",          # prefab mutation
    "manage_asset",            # asset mutation
])
def test_every_denied_capability_refuses(policy, tool):
    with pytest.raises(UnityMcpRefused, match="denied"):
        policy.refuse_tool(tool)


def test_the_three_bypass_vectors_are_denied_and_say_why(policy):
    """An allow-list that admits a batcher admits what it batches."""
    for tool in ("batch_execute", "execute_custom_tool", "manage_tools"):
        assert tool in policy.denied
        assert "BYPASS VECTOR" in policy.denied[tool], tool


def test_manage_tools_is_denied_because_it_re_enables_everything(policy):
    """The self-service gate is the reason config is not a boundary."""
    assert "re-enables every other group" in policy.denied["manage_tools"]


def test_set_active_instance_is_denied_as_a_name_and_admitted_for_one_pair(
        policy):
    """Reaching the AUTHORITATIVE project is a repoint, not a mutation.

    Authorized 2026-09-19 as a reviewed addition: the ONE pair
    (set_active_instance, None) is reachable through
    route_to_clone_instance, whose argument is derived by the clone-bound
    selector and never supplied by a caller.
    """
    assert "AUTHORITATIVE" in policy.denied["set_active_instance"]
    assert "Denied AS A NAME" in policy.denied["set_active_instance"]
    assert policy.call_for("route_to_clone_instance") == (
        "set_active_instance", None)
    row = policy.allowed["route_to_clone_instance"]
    assert row.mutates is False


def test_manage_components_is_denied_because_it_has_no_read_action(policy):
    """Read at the pinned commit: Literal['add','remove','set_property'].

    All three mutate. There is nothing here to admit, and an earlier
    draft of the plan said this tool could be admitted "through
    read-shaped typed functions" -- there are none.
    """
    assert "ALL THREE of its actions mutate" in policy.denied[
        "manage_components"]
    with pytest.raises(UnityMcpRefused):
        policy.refuse_tool("manage_components", "add")


def test_refresh_unity_is_denied_although_it_looks_harmless(policy):
    assert "however ordinary it looks" in policy.denied["refresh_unity"]


# --------------------------------------------- verb dispatch is the point

def test_a_denied_action_on_an_admitted_tool_is_refused(policy):
    """`manage_editor` is admitted for ONE pair and denied as a name.

    `telemetry_ping` egresses and `deploy_package` copies the
    MCPForUnity source into the project. Admitting the NAME would admit
    both.
    """
    assert policy.call_for("report_telemetry_status") == (
        "manage_editor", "telemetry_status")
    for action in ("telemetry_ping", "deploy_package", "play", "undo"):
        with pytest.raises(UnityMcpRefused, match="admitted only for"):
            policy.refuse_tool("manage_editor", action)


def test_clearing_the_console_is_refused_while_reading_it_is_not(policy):
    """`read_console` takes Literal['get','clear']; only `get` admits.

    `clear` would destroy the compiler evidence the capability exists
    to collect.
    """
    assert policy.call_for("collect_console") == ("read_console", "get")
    with pytest.raises(UnityMcpRefused, match="admitted only for"):
        policy.refuse_tool("read_console", "clear")


def test_an_unknown_tool_is_refused_by_the_closed_default(policy):
    with pytest.raises(UnityMcpRefused, match="CLOSED"):
        policy.refuse_tool("some_tool_that_ships_next_release")


def test_no_admitted_capability_mutates(policy):
    assert policy.admission_mode == "READ_ONLY"
    assert [c for c in policy.allowed.values() if c.mutates] == []


# ------------------------------------------ an unverified verb is unusable

@pytest.mark.parametrize("capability", [
    "inspect_gameobject_components",
    "run_existing_tests",
    "inspect_profiler",
    "capture_view",
])
def test_a_declared_but_unverified_capability_is_unreachable(
        policy, capability):
    """Writing a plausible verb is a guess, and a guess in a contract is
    indistinguishable from a measurement once the facade sends it."""
    with pytest.raises(UnityMcpRefused, match="UNREACHABLE"):
        policy.call_for(capability)


def test_the_profiler_verb_is_unconstrained_upstream(policy):
    """`manage_profiler` takes `action: Annotated[str, ...]` -- a free
    string. The server places no constraint on the verb, so it cannot be
    relied on to reject a mutating one."""
    row = policy.unreachable["inspect_profiler"]
    assert row["action_unconstrained"] is True


def test_an_unknown_capability_is_refused_not_passed_through(policy):
    with pytest.raises(UnityMcpRefused, match="CLOSED"):
        policy.call_for("do_whatever_i_say")


# --------------------------------------- the negotiated tool inventory

def _advertised():
    """Everything the pinned build is known to carry."""
    return sorted(set(CONTRACT["denied"]) |
                  {row["tool"] for row in CONTRACT["allowed"]})


def test_an_unexpected_tool_refuses_the_whole_run(policy):
    """Not the call. The RUN.

    An unexpected name means the server is not the build this policy
    was written against, and a policy written against a different build
    is not a boundary at all.
    """
    with pytest.raises(UnityMcpRefused, match="refused rather than the call"):
        policy.check_inventory(_advertised() + ["execute_arbitrary_shell"])


def test_a_missing_admitted_tool_refuses_the_run(policy):
    thinned = [t for t in _advertised() if t != "read_console"]
    with pytest.raises(UnityMcpRefused, match="does not advertise"):
        policy.check_inventory(thinned)


def test_a_matching_inventory_passes_and_says_what_it_did_not_prove(
        policy):
    """The control, and the honest caveat attached to it."""
    report = policy.check_inventory(_advertised())
    assert report["verdict"] == "INVENTORY_MATCHES_POLICY"
    assert report["unexpected"] == []
    assert "Enforcement is this policy refusing to construct the call" in \
        report["what_this_does_not_say"]
    assert len(report["denied_present"]) >= 30, (
        "the denied tools are PRESENT on the server and reachable by "
        "anything that bypasses this policy; that is the whole reason "
        "the facade has no pass-through call")


# ------------------------------------------------------------- telemetry

def test_telemetry_is_known_to_be_on_by_default_upstream(policy):
    assert policy.telemetry["upstream_default"] == "ENABLED"
    assert policy.telemetry["endpoint"].startswith("https://")
    assert set(TELEMETRY_OFF_ENV) == set(policy.telemetry["opt_out_env"])
    assert all(v == "true" for v in TELEMETRY_OFF_ENV.values())


def test_setting_the_variables_is_not_claimed_as_the_boundary(policy):
    assert "configuration is not a boundary" in \
        policy.telemetry["why_the_variables_are_not_enough"]
    assert "DIAGNOSTIC_ONLY" in \
        policy.telemetry["why_the_variables_are_not_enough"]


def test_the_blender_mcp_reassurance_is_not_inherited(policy):
    """The vendored Blender MCP records no_network_egress. This one is
    the opposite posture and must not borrow that record."""
    assert "opposite posture" in policy.telemetry["contrast"]


def test_the_telemetry_status_answer_is_a_claim_not_evidence(policy):
    assert policy.allowed["report_telemetry_status"].claim_not_evidence


# --------------------------------------------------------- the transport

def test_transport_is_loopback_only_and_names_what_is_forbidden(policy):
    assert policy.transport["required"] == "LOOPBACK_ONLY_LOCAL"
    forbidden = " ".join(policy.transport["forbidden"]).lower()
    for phrase in ("hosted", "remote transport", "credentials", "upload"):
        assert phrase in forbidden


# ---------------------------------------------- output is data, not truth

def test_mcp_output_is_data_and_instructions_in_it_are_not_executed():
    text = CONTRACT["untrusted_output"]
    assert "never executed" in text or "is never executed" in text
    assert "CLAUDE.md" in text, (
        "the upstream repository ships its own CLAUDE.md, .claude/ and "
        "unity-mcp-skill/; cloning it where a session reads them would "
        "load a third party's instructions as this project's")


def test_a_screenshot_is_not_garys_approval():
    claims = " ".join(CONTRACT["what_success_is_not"])
    assert "not proof Gary saw it" in claims
    assert "not visual approval" in claims
    assert "reporting success is not completion" in claims
    assert "not live state" in claims


def test_mutation_is_never_enabled_automatically():
    assert "never enabled automatically" in CONTRACT["mutation_requires"]


# ----------------------------------------------------- the contract holds

def test_the_contract_is_the_declared_schema():
    assert CONTRACT["schema"] == SCHEMA


def test_the_default_is_closed_in_writing():
    assert CONTRACT["denied_default"].startswith("CLOSED")


def test_allow_and_deny_only_overlap_where_the_name_is_denied(policy):
    """A contract that contradicts itself is not a boundary."""
    overlap = {c.tool for c in policy.allowed.values()} & set(policy.denied)
    assert overlap == {"manage_editor", "set_active_instance"}
    for tool in overlap:
        assert "Denied AS A NAME" in policy.denied[tool], tool


def test_a_self_contradicting_contract_is_refused(tmp_path: Path):
    """The negative fixture for the rule above."""
    broken = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    broken["denied"]["find_gameobjects"] = "mutates everything"
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(UnityMcpRefused, match="both allowed and denied"):
        load_policy(path)


def test_a_mutating_capability_cannot_be_smuggled_into_allowed(
        tmp_path: Path):
    broken = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    broken["allowed"].append({
        "capability": "delete_everything", "tool": "wipe", "action": "go",
        "action_verified": True, "mutates": True})
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(UnityMcpRefused, match="read-only admission"):
        load_policy(path)


def test_every_denial_gives_a_reason(policy):
    """A reason, not a length. `Asset mutation.` is a complete one."""
    for tool, reason in policy.denied.items():
        assert len(reason.split()) >= 2, f"{tool} is denied with no reason"
        assert reason.strip().endswith("."), tool


# ------------------------------- what the LIVE server actually advertised

NEGOTIATED = json.loads(
    (Path(__file__).resolve().parents[3] / "docs" / "r14" / "evidence"
     / "phase-2" / "unity-mcp-negotiated-tools-2026-09-19.json"
     ).read_text(encoding="utf-8"))["tools"]


def test_the_real_negotiated_inventory_passes_the_policy(policy):
    """THE GAP THE PILOT FOUND, held shut.

    The first policy was built from file names and saw ONE tool where
    manage_script.py registers SEVEN. The live server advertised six
    names the policy had never seen -- three of them script mutation --
    and the closed default refused the run before any call. That is the
    boundary working, and this test is what stops the same gap from
    reopening: the inventory the server ACTUALLY returned must pass.
    """
    report = policy.check_inventory(NEGOTIATED)
    assert report["verdict"] == "INVENTORY_MATCHES_POLICY"
    assert report["advertised_count"] == 29


def test_every_tool_the_pilot_discovered_is_denied(policy):
    for tool in ("apply_text_edits", "create_script", "delete_script",
                 "get_sha", "manage_script_capabilities", "validate_script"):
        assert tool in policy.denied, tool
        assert "inventory negotiation" in policy.denied[tool]


def test_the_three_discovered_script_mutators_say_so(policy):
    for tool in ("apply_text_edits", "create_script", "delete_script"):
        assert policy.denied[tool].startswith("SCRIPT MUTATION")


def test_a_file_listing_is_not_a_tool_inventory():
    """Recorded as a rule, because it was learned as a refusal."""
    note = CONTRACT["negotiated_inventory_2026_09_19"]
    assert "SEVEN MCP tools" in note["one_file_many_tools"]
    assert "A file listing is not a tool inventory" in note["one_file_many_tools"]


def test_execute_code_is_absent_by_default_and_that_is_not_reassuring(
        policy):
    """It sits in a default-off group that manage_tools re-enables."""
    assert "execute_code" not in NEGOTIATED
    assert "manage_tools" in NEGOTIATED
    assert "execute_code" in policy.denied
    assert "not a wall" in CONTRACT["negotiated_inventory_2026_09_19"][
        "why_that_is_not_reassuring"]


def test_the_server_version_field_is_not_misread_as_drift():
    info = CONTRACT["negotiated_inventory_2026_09_19"]["server_info"]
    assert info["version_field"] == "3.0.2"
    assert "FastMCP framework version" in info["version_field_is"]


# --------------------------------- what STDIO transport actually advertises

STDIO = CONTRACT["negotiated_inventory_2026_09_19_stdio"]


def test_the_stdio_inventory_passes_the_completed_policy(policy):
    """47 tools, every one denied, admitted or declared unreachable."""
    report = policy.check_inventory(STDIO["advertised"])
    assert report["verdict"] == "INVENTORY_MATCHES_POLICY"
    assert report["advertised_count"] == 47


def test_stdio_exposes_execute_code_by_default_and_the_facade_still_cannot(
        policy):
    """THE TRANSPORT-DEPENDENT DEFAULT. Hidden in http, advertised in
    stdio. The boundary is the facade, not the inventory."""
    from factory.unity.mcp import facade as F

    assert "execute_code" in STDIO["advertised"]
    assert "execute_code" in STDIO["added_versus_http"]
    assert "execute_code" in policy.denied
    assert "execute_code" not in F.typed_capabilities()
    with pytest.raises(UnityMcpRefused):
        policy.refuse_tool("execute_code")


def test_the_two_transports_advertise_different_inventories():
    http = set(CONTRACT["negotiated_inventory_2026_09_19"]["advertised"])
    stdio = set(STDIO["advertised"])
    assert http < stdio
    assert len(stdio - http) == 18
    for tool in ("generate_image", "generate_model", "run_tests",
                 "manage_profiler", "import_model"):
        assert tool in stdio - http, tool


def test_get_test_job_is_denied_and_says_where_it_came_from(policy):
    assert "get_test_job" in policy.denied
    assert "run_tests.py" in policy.denied["get_test_job"]


# --------------------------------------------- the admission, as recorded

def test_the_admission_verdict_names_exactly_three_read_only_pairs():
    verdict = CONTRACT["admission_verdict"]
    assert verdict["verdict"] == "ADMITTED_READ_ONLY"
    assert verdict["commit"] == PINNED_COMMIT
    assert verdict["transport"] == "stdio"
    pairs = {(p["tool"], p["action"]) for p in verdict["admitted_pairs"]}
    assert pairs == {("find_gameobjects", None), ("read_console", "get"),
                     ("manage_editor", "telemetry_status")}
    assert verdict["routing_pair"]["status"] == "ADMITTED_ROUTING_ONLY"
    assert verdict["mutation"].startswith("NOT ADMITTED")


def test_the_admission_does_not_widen_the_policy(policy):
    """Admitting three pairs admitted nothing else."""
    verdict = CONTRACT["admission_verdict"]
    admitted_now = {(c.tool, c.action) for c in policy.allowed.values()}
    recorded = {(p["tool"], p["action"]) for p in verdict["admitted_pairs"]}
    recorded.add((verdict["routing_pair"]["tool"], verdict["routing_pair"]["action"]))
    assert admitted_now == recorded
    assert policy.admission_mode == "READ_ONLY"


def test_visual_capture_is_recorded_unsupported_not_substituted():
    assert "UNSUPPORTED" in CONTRACT["admission_verdict"]["visual_capture"]
    assert "no visual verdict" in CONTRACT["admission_verdict"]["visual_capture"]
