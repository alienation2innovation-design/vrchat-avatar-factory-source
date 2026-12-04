"""The DCC adapters and the vendored Blender MCP are separate, provably.

THE ALLOW-LIST IS PINNED BY DIGEST. Five tools, recorded as a SHA-256
over the canonical list, and the vendored server's own @mcp.tool set
must equal them. The DCC adapter layer and the Unity MCP adapter may
route work through typed factory operations, but they may not gain a
second Blender writer or an unrestricted execution channel -- and that
is proven here by reading source, not by reading a policy sentence.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICY = REPO_ROOT / "tools" / "mcp" / "policy.json"
VENDOR = REPO_ROOT / "vendor" / "blender-mcp" / "1.8.7"

#: Recorded 2026-09-19 from the file as it stood before the DCC layer
#: existed. If this ever changes, someone changed the allow-list.
ALLOWED_TOOLS_SHA256 = (
    "327e21fe96ad41b6da7bb1bae6e59b1d81a37f06863c97821b9e864dd4788ce7")
ALLOWED_TOOLS = ["get_addon_status", "get_scene_info", "get_object_info",
                 "get_viewport_screenshot", "execute_blender_code"]

DCC_SURFACE = [REPO_ROOT / "factory" / "dcc", REPO_ROOT / "factory" / "unity",
               REPO_ROOT / "tools" / "af" / "dcc.py"]


def _policy() -> dict:
    return json.loads(POLICY.read_text(encoding="utf-8"))


def _sources():
    for root in DCC_SURFACE:
        if root.is_file():
            yield root, root.read_text(encoding="utf-8", errors="replace")
        elif root.is_dir():
            for path in sorted(root.rglob("*.py")):
                yield path, path.read_text(encoding="utf-8", errors="replace")


# ------------------------------------------------ the allow-list by digest

def test_the_allow_list_is_byte_identical_to_the_recorded_digest():
    policy = _policy()
    canonical = json.dumps(policy["allowed_tools"], separators=(",", ":"),
                           sort_keys=True).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == ALLOWED_TOOLS_SHA256
    assert policy["allowed_tools"] == ALLOWED_TOOLS
    assert policy["dcc_boundary"]["allowed_tools_sha256"] == ALLOWED_TOOLS_SHA256


def test_the_vendored_server_exposes_exactly_those_five():
    candidates = sorted(VENDOR.rglob("server.py"))
    assert candidates, "vendored server.py not found"
    tree = ast.parse(candidates[0].read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if (isinstance(target, ast.Attribute) and target.attr == "tool"
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "mcp"):
                    names.add(node.name)
    assert names == set(ALLOWED_TOOLS)


def test_no_acquisition_tool_returned_and_the_flag_is_still_off():
    policy = _policy()
    assert not set(policy["allowed_tools"]) & set(policy["removed_acquisition_tools"])
    assert policy["python_execution"]["production_surface_exposes_unrestricted"] is False
    assert policy["python_execution"]["execute_code_requires_open_transaction"] is True


def test_the_boundary_key_is_documentation_only():
    key = _policy()["dcc_boundary"]
    assert key["what"].startswith("DOCUMENTATION ONLY")
    assert "SEPARATE" in key["rule"]


# ---------------------------------------- the DCC layer stays on its side

def test_no_dcc_or_unity_module_imports_bpy_or_the_vendored_server():
    offenders = []
    for path, text in _sources():
        if re.search(r"^\s*(import|from)\s+bpy\b", text, re.M):
            offenders.append(f"{path.relative_to(REPO_ROOT)}: imports bpy")
        if "blender_mcp" in text or "tools.mcp" in text or "tools/mcp" in text:
            offenders.append(f"{path.relative_to(REPO_ROOT)}: reaches the vendored MCP")
    assert offenders == [], offenders


HOST_SURFACE = [REPO_ROOT / "factory" / "dcc", REPO_ROOT / "factory" / "unity"]
LAUNCHER = REPO_ROOT / "tools" / "af" / "dcc.py"
IMPORTER_REL = "blender_scripts/authoring/dcc_ingest.py"


def test_no_host_side_dcc_or_unity_module_takes_the_blender_lease():
    """The only Blender-side DCC writer is dcc_ingest.py, which does, and
    it lives under blender_scripts/, not here. Host-side modules must
    not. The Unity adapter's `unity` lease is a different resource."""
    offenders = []
    for path, text in _sources():
        if path == LAUNCHER:
            continue                       # pinned separately, below
        if "BlendWriter(" in text:
            offenders.append(f"{path.relative_to(REPO_ROOT)}: BlendWriter")
        for match in re.finditer(r"WriterLease\(([^)]*)\)", text):
            if "unity" not in match.group(1).lower():   # UNITY_RESOURCE
                offenders.append(f"{path.relative_to(REPO_ROOT)}: "
                                 f"WriterLease({match.group(1).strip()[:40]})")
    assert offenders == [], offenders


def test_the_launcher_takes_the_lease_exactly_once_for_the_importer_only():
    """`tools/af/dcc.py ingest` is a LAUNCHER, not a second writer.

    It may take the capacity-one lease because the importer refuses to
    run without the transaction token only a lease holder can stamp.
    That permission is pinned narrowly: ONE `WriterLease(` call, inside
    the launcher function, spawning through the shared
    `attest.spawn_blender`, naming exactly one script literal -- the
    importer -- and refusing a request that names any other.
    """
    text = LAUNCHER.read_text(encoding="utf-8")
    tree = ast.parse(text)
    lease_calls = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            target = node.func
            name = target.attr if isinstance(target, ast.Attribute) else                 getattr(target, "id", None)
            if name == "WriterLease":
                lease_calls.append(node)
    assert len(lease_calls) == 1, "exactly one lease acquisition"
    launcher_fn = next(n for n in ast.walk(tree)
                       if isinstance(n, ast.FunctionDef)
                       and n.name == "_leased_importer_launcher")
    assert any(n is lease_calls[0] for n in ast.walk(launcher_fn)),         "the lease is taken inside the launcher function"
    assert "BlendWriter(" not in text
    assert "spawn_blender(" in text
    assert "subprocess" not in text, "the launcher spawns through attest only"
    from factory.supervisor import census

    assert census._named_scripts(text) == [IMPORTER_REL]


def test_the_launcher_census_counts_the_dcc_launcher_as_owning():
    """Measured by the same census that reports unleased launchers."""
    from factory.supervisor import census

    rows = {r["launcher"]: r for r in census.launchers(REPO_ROOT)}
    row = rows.get("tools/af/dcc.py")
    assert row is not None, "the DCC launcher is not visible to the census"
    assert row["holds_lease"] is True
    assert row["passes_token"] is True
    assert row["owns_transaction"] is True
    assert row["generic_runner"] is False
    assert row["named_scripts"] == [IMPORTER_REL]


def test_the_only_blender_side_dcc_writer_takes_the_lease():
    ingest = REPO_ROOT / "blender_scripts" / "authoring" / "dcc_ingest.py"
    text = ingest.read_text(encoding="utf-8")
    assert "BlendWriter(" in text
    assert "from factory.supervisor.blendwriter import BlendWriter" in text


def test_the_unity_mcp_adapter_has_its_own_contract_not_this_policy():
    """A separate adapter behind the same principles, not a reuse of
    this policy's state model."""
    unity_contract = REPO_ROOT / "contracts" / "unity" / "unity-mcp-capabilities.json"
    assert unity_contract.is_file()
    unity = json.loads(unity_contract.read_text(encoding="utf-8"))
    assert unity["schema"] == "af-unity-mcp-capabilities/1"
    assert "allowed_tools" not in unity          # different vocabulary on purpose
    assert not set(t["tool"] for t in unity["allowed"]) & set(ALLOWED_TOOLS)


def test_no_dcc_surface_offers_general_shell_or_arbitrary_code():
    """Names that would BE an unrestricted channel, absent by source."""
    banned = re.compile(r"def\s+(run_shell|shell|exec_code|execute_code|"
                        r"eval_code|run_python|python_exec)\s*\(")
    offenders = [str(path.relative_to(REPO_ROOT)) for path, text in _sources()
                 if banned.search(text)]
    assert offenders == [], offenders
