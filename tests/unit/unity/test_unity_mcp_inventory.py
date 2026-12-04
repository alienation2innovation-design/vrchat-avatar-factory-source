"""Inventory identity: commit + transport + configuration + names + schemas.

NOT ONE GLOBAL HASH. The third pilot refused because a hash retained
from HTTP was held against a stdio listing, and the two transports
advertise different inventories at the same commit -- 29 versus 47 --
because the group filter is HTTP-only. These tests pin the identity
that replaces the global hash, and each of Gary's proofs is a fixture.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from factory.unity.mcp import facade as F
from factory.unity.mcp import inventory as INV
from factory.unity.mcp.clone import CloneIdentity
from factory.unity.mcp.policy import PINNED_COMMIT, UnityMcpRefused, load_policy
from factory.unity.mcp.session import SessionIdentity

REPO_ROOT = Path(__file__).resolve().parents[3]
STDIO = json.loads(INV.inventory_path("stdio").read_text(encoding="utf-8"))
HTTP = json.loads(INV.inventory_path("http").read_text(encoding="utf-8"))
STDIO_TOOLS = STDIO["tools"]


def _session(tmp_path, **over) -> SessionIdentity:
    values = {"operation_id": "op-pilot-004", "candidate_id": "lord-zyvrax",
              "candidate_sha256": "c" * 64, "unity_version": "2022.3.22f1",
              "sdk_version": "3.10.4", "unity_mcp_commit": PINNED_COMMIT,
              "manifest_sha256": "d" * 64, "lockfile_sha256": "e" * 64}
    values.update(over)
    return SessionIdentity(identity=CloneIdentity(**values),
                           clone_root=str(tmp_path / "clone"),
                           started_utc="2026-09-19T15:00:00Z", pid=1)


# ----------------------------------------------- the two records exist

def test_the_two_transports_are_two_separate_records():
    assert STDIO["identity"]["transport"] == "stdio"
    assert HTTP["identity"]["transport"] == "http"
    assert STDIO["identity"]["commit"] == HTTP["identity"]["commit"] == \
        PINNED_COMMIT
    assert STDIO["identity"]["digest"] != HTTP["identity"]["digest"]


def test_the_http_record_is_preserved_as_captured_names_only():
    """Pilot 2's client kept names. The record says so and is not
    dressed up as more."""
    assert HTTP["identity"]["digest_covers"] == "names_only"
    assert HTTP["identity"]["tool_count"] == 29
    assert HTTP["identity"]["listing_filter_applied"] is True
    assert "NAMES ONLY" in HTTP["identity"]["source"]
    # and the names-only digest reproduces the hash pilots 1-3 retained
    assert HTTP["identity"]["digest"] == INV.names_only_digest(
        [t["name"] for t in HTTP["tools"]])
    assert HTTP["identity"]["digest"].startswith("215e38fd")


def test_the_stdio_record_is_complete():
    assert STDIO["identity"]["digest_covers"] == "names+schemas"
    assert STDIO["identity"]["tool_count"] == 47
    assert STDIO["identity"]["listing_filter_applied"] is False
    assert all("inputSchema" in t and t["inputSchema"] for t in STDIO_TOOLS)


def test_the_stdio_digest_is_reproducible_from_the_record():
    """Deterministic: sorted names + normalised schemas, nothing else."""
    assert INV.inventory_digest(STDIO_TOOLS) == STDIO["identity"]["digest"]
    shuffled = list(reversed(STDIO_TOOLS))
    assert INV.inventory_digest(shuffled) == STDIO["identity"]["digest"]


def test_the_digest_covers_schemas_not_names_alone():
    """Proof 3. Same names, one schema changed -> different digest."""
    tools = copy.deepcopy(STDIO_TOOLS)
    victim = next(t for t in tools if t["name"] == "read_console")
    victim["inputSchema"]["properties"]["action"]["enum"] = ["get", "clear",
                                                             "wipe_all"]
    assert [t["name"] for t in tools] == [t["name"] for t in STDIO_TOOLS]
    assert INV.inventory_digest(tools) != STDIO["identity"]["digest"]


def test_prose_does_not_change_the_digest():
    """A docs commit is not a schema change."""
    tools = copy.deepcopy(STDIO_TOOLS)
    for t in tools:
        t["inputSchema"]["description"] = "reworded"
        for prop in t["inputSchema"].get("properties", {}).values():
            if isinstance(prop, dict):
                prop["description"] = "reworded"
    assert INV.inventory_digest(tools) == STDIO["identity"]["digest"]


# --------------------------------------- proof 4: transport is binding

def test_an_http_record_cannot_satisfy_a_stdio_operation():
    """The HTTP listing, offered to a stdio negotiation, refuses --
    on transport identity and on the 18 missing tools both."""
    http_as_tools = [{"name": t["name"], "inputSchema": {}} for t in HTTP["tools"]]
    with pytest.raises(UnityMcpRefused) as caught:
        INV.verify_negotiated(commit=PINNED_COMMIT, transport="stdio",
                              tools=http_as_tools)
    text = " ".join(caught.value.refusals)
    assert "recorded tool(s) not advertised" in text
    assert "execute_code" in text


def test_a_stdio_listing_cannot_satisfy_an_http_operation():
    """Vice versa: and the http record is names-only, which can never
    admit a live operation at all."""
    with pytest.raises(UnityMcpRefused) as caught:
        INV.verify_negotiated(commit=PINNED_COMMIT, transport="http",
                              tools=STDIO_TOOLS)
    text = " ".join(caught.value.refusals)
    assert "advertised that the recorded http inventory does not carry" in text
    assert "names only" in text


def test_an_unknown_transport_refuses():
    with pytest.raises(UnityMcpRefused, match="not one of"):
        INV.load_expected("websocket")


def test_a_wrong_commit_refuses():
    with pytest.raises(UnityMcpRefused, match="not the pinned"):
        INV.verify_negotiated(commit="0" * 40, transport="stdio",
                              tools=STDIO_TOOLS)


# ------------------------------ proof 5: added / removed / changed refuse

def test_the_exact_recorded_stdio_listing_matches():
    """The control."""
    report = INV.verify_negotiated(commit=PINNED_COMMIT, transport="stdio",
                                   tools=STDIO_TOOLS)
    assert report["verdict"] == "INVENTORY_IDENTITY_MATCHES"
    assert report["tool_count"] == 47
    assert report["digest"] == STDIO["identity"]["digest"]


def test_an_added_tool_refuses():
    tools = STDIO_TOOLS + [{"name": "execute_shell", "inputSchema": {}}]
    with pytest.raises(UnityMcpRefused, match="advertised that the recorded"):
        INV.verify_negotiated(commit=PINNED_COMMIT, transport="stdio",
                              tools=tools)


def test_a_removed_tool_refuses():
    tools = [t for t in STDIO_TOOLS if t["name"] != "read_console"]
    with pytest.raises(UnityMcpRefused, match="not advertised"):
        INV.verify_negotiated(commit=PINNED_COMMIT, transport="stdio",
                              tools=tools)


def test_a_schema_changed_tool_refuses_by_name():
    """A name that survives a schema change is a different tool
    wearing it."""
    tools = copy.deepcopy(STDIO_TOOLS)
    victim = next(t for t in tools if t["name"] == "find_gameobjects")
    victim["inputSchema"]["properties"]["also_delete"] = {"type": "boolean"}
    with pytest.raises(UnityMcpRefused) as caught:
        INV.verify_negotiated(commit=PINNED_COMMIT, transport="stdio",
                              tools=tools)
    text = " ".join(caught.value.refusals)
    assert "changed their input schema" in text
    assert "find_gameobjects" in text


def test_a_new_optional_argument_is_a_schema_change():
    """Optional is still reachable behaviour."""
    tools = copy.deepcopy(STDIO_TOOLS)
    victim = next(t for t in tools if t["name"] == "read_console")
    victim["inputSchema"]["properties"]["also_clear"] = {"type": "boolean",
                                                          "default": False}
    with pytest.raises(UnityMcpRefused, match="changed their input schema"):
        INV.verify_negotiated(commit=PINNED_COMMIT, transport="stdio",
                              tools=tools)


# -------------------- proof 6: all 47 individually classified, closed

def test_all_47_stdio_tools_are_individually_classified():
    policy = load_policy()
    admitted = {c.tool for c in policy.allowed.values()}
    unreachable = {row["tool"] for row in policy.unreachable.values()
                   if row.get("tool")}
    unclassified = [t["name"] for t in STDIO_TOOLS
                    if t["name"] not in policy.denied
                    and t["name"] not in admitted
                    and t["name"] not in unreachable]
    assert unclassified == []
    classes = {"admitted": 0, "denied": 0, "unreachable": 0}
    for t in STDIO_TOOLS:
        n = t["name"]
        if n in admitted:
            classes["admitted"] += 1
        elif n in policy.denied:
            classes["denied"] += 1
        else:
            classes["unreachable"] += 1
    assert sum(classes.values()) == 47
    assert classes["admitted"] == 4      # find_gameobjects, read_console,
    #                                      manage_editor, set_active_instance


def test_the_default_is_closed_against_a_48th():
    policy = load_policy()
    with pytest.raises(UnityMcpRefused, match="CLOSED"):
        policy.refuse_tool("a_tool_from_a_future_release")


# --------------------------- proof 7: the named surfaces stay unreachable

@pytest.mark.parametrize("tool", [
    "execute_code",                                   # arbitrary C#
    "manage_tools",                                   # group activation
    "generate_image", "generate_audio", "generate_model",   # hosted gen
    "import_model", "import_model_file",              # hosted import
    "run_tests", "get_test_job",                      # third-party code
    "manage_script", "script_apply_edits",            # script mutation
    "apply_text_edits", "create_script", "delete_script",
    "manage_packages",                                # packages
    "manage_build",                                   # build
    "execute_menu_item", "batch_execute", "execute_custom_tool",
])
def test_the_named_surfaces_are_unreachable_through_the_facade(tool):
    policy = load_policy()
    typed = F.typed_capabilities()
    assert tool not in typed
    assert tool not in {policy.allowed[c].tool for c in typed}
    with pytest.raises(UnityMcpRefused):
        policy.refuse_tool(tool)


def test_publishing_and_upload_have_no_tool_and_no_capability():
    """There is no publish or upload tool in either inventory, and no
    capability could reach one if there were."""
    names = {t["name"] for t in STDIO_TOOLS}
    for word in ("publish", "upload", "login"):
        assert not any(word in n for n in names), word
        assert not any(word in c for c in F.typed_capabilities()), word


# ------------------------------------ negotiation through the facade

def test_the_facade_negotiates_the_identity_not_just_the_names(tmp_path):
    made = F.UnityMcpFacade(session=_session(tmp_path))
    report = made.negotiate(STDIO_TOOLS, transport="stdio")
    assert report["verdict"] == "INVENTORY_MATCHES_POLICY"
    assert report["identity"]["verdict"] == "INVENTORY_IDENTITY_MATCHES"
    assert report["transport"] == "stdio"


def test_names_alone_cannot_admit_a_live_operation(tmp_path):
    made = F.UnityMcpFacade(session=_session(tmp_path))
    with pytest.raises(UnityMcpRefused, match="names alone cannot verify"):
        made.negotiate([t["name"] for t in STDIO_TOOLS], transport="stdio")


def test_the_http_names_through_a_stdio_facade_refuse(tmp_path):
    made = F.UnityMcpFacade(session=_session(tmp_path))
    http_as_tools = [{"name": t["name"], "inputSchema": {}} for t in HTTP["tools"]]
    with pytest.raises(UnityMcpRefused):
        made.negotiate(http_as_tools, transport="stdio")


def test_a_non_stdio_operation_state_refuses_at_sealing(tmp_path):
    from factory.unity.mcp import instance as I

    clone = tmp_path / "clone"
    clone.mkdir()
    with pytest.raises(UnityMcpRefused, match="approved pilot transport"):
        I.seal_operation_state(tmp_path / "s.json", session=_session(tmp_path),
                               authoritative_root=tmp_path / "A",
                               launched_unity_pid=1,
                               launched_unity_create_time="x",
                               transport="http")


def test_the_sealed_state_carries_the_transport(tmp_path):
    from factory.unity.mcp import instance as I

    clone = tmp_path / "clone"
    clone.mkdir()
    state = I.seal_operation_state(tmp_path / "s.json",
                                   session=_session(tmp_path),
                                   authoritative_root=tmp_path / "A",
                                   launched_unity_pid=1,
                                   launched_unity_create_time="x")
    assert state.transport == "stdio"
    assert I.read_operation_state(tmp_path / "s.json").transport == "stdio"
