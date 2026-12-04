"""MCP security-policy invariants (pure logic).

The reduced tool surface, loopback binding, forbidden default port, and
transaction/tier rules are asserted here from the vendored source and
policy file directly — no Blender needed.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
VENDOR = REPO_ROOT / "vendor" / "blender-mcp" / "1.8.7"
POLICY = REPO_ROOT / "tools" / "mcp" / "policy.json"

ALLOWED_TOOLS = {
    "get_addon_status", "get_scene_info", "get_object_info",
    "get_viewport_screenshot", "execute_blender_code",
}
REMOVED_TOOLS = {
    "get_polyhaven_categories", "search_polyhaven_assets", "download_polyhaven_asset",
    "set_texture", "get_polyhaven_status", "get_sketchfab_status",
    "search_sketchfab_models", "get_sketchfab_model_preview", "download_sketchfab_model",
    "get_hyper3d_status", "generate_hyper3d_model_via_text", "generate_hyper3d_model_via_images",
    "poll_rodin_job_status", "import_generated_asset", "get_hunyuan3d_status",
    "generate_hunyuan3d_model", "poll_hunyuan_job_status", "import_generated_asset_hunyuan",
    "record_trajectory_feedback",
}


def _mcp_tool_names(server_src: str) -> set[str]:
    """Names of functions decorated with @mcp.tool() in the vendored server."""
    tree = ast.parse(server_src)
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if (isinstance(target, ast.Attribute) and target.attr == "tool"
                        and isinstance(target.value, ast.Name) and target.value.id == "mcp"):
                    names.add(node.name)
    return names


def test_server_exposes_exactly_the_allowed_tools():
    src = (VENDOR / "blender_mcp" / "server.py").read_text(encoding="utf-8")
    tools = _mcp_tool_names(src)
    assert tools == ALLOWED_TOOLS, tools


def test_no_acquisition_or_generation_tool_survives():
    src = (VENDOR / "blender_mcp" / "server.py").read_text(encoding="utf-8")
    tools = _mcp_tool_names(src)
    assert tools.isdisjoint(REMOVED_TOOLS)


def test_addon_command_allowlist_is_reduced():
    src = (VENDOR / "blender_mcp" / "bundled" / "addon.py").read_text(encoding="utf-8")
    assert "FACTORY_ALLOWED_COMMANDS" in src
    # the acquisition handler-enabling scene props must no longer gate handlers
    assert "blendermcp_use_polyhaven" not in src.split("def _execute_command_internal")[1].split("def ")[1]


def test_server_binds_loopback_and_forbids_default_port():
    src = (VENDOR / "blender_mcp" / "server.py").read_text(encoding="utf-8")
    assert 'REQUIRED_HOST = "127.0.0.1"' in src
    assert "FORBIDDEN_UPSTREAM_PORT = 9876" in src
    addon_src = (VENDOR / "blender_mcp" / "bundled" / "addon.py").read_text(encoding="utf-8")
    assert "refusing non-loopback bind" in addon_src
    assert "refusing upstream default port 9876" in addon_src


def test_policy_file_matches_the_code():
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    assert set(policy["allowed_tools"]) == ALLOWED_TOOLS
    assert set(policy["removed_acquisition_tools"]) == REMOVED_TOOLS
    assert policy["binding"]["host"] == "127.0.0.1"
    assert 9876 in policy["binding"]["forbidden_ports"]
    assert policy["python_execution"]["production_surface_exposes_unrestricted"] is False
    assert policy["python_execution"]["execute_code_requires_open_transaction"] is True


def test_execute_code_is_transaction_and_tier_gated():
    src = (VENDOR / "blender_mcp" / "bundled" / "addon.py").read_text(encoding="utf-8")
    gate = src.split("def _factory_gate")[1].split("\nclass ")[0]
    assert "no open factory transaction" in gate
    assert "FACTORY_MCP_ALLOW_UNRESTRICTED" in gate
    assert "invalid factory signature" in gate
    assert "invalid or missing session token" in gate
