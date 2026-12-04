"""MCP client entry point for the Avatar Factory Blender channel.

Launched by the MCP client via `.mcp.json`. This is a thin, pinned
launcher: it puts the locked runtime deps and the vendored (patched)
blender-mcp source on sys.path, asserts the pinned mcp version, binds
to the CURRENT factory session's loopback port + token (started
separately via `factory mcp start`), and runs the reduced vendored
server. It never resolves anything from the network and never invokes
`uvx`/latest.

Through this MCP surface, execute_blender_code is refused unless a
factory transaction is open AND (for unrestricted code) the session was
started with --allow-unrestricted; typed factory operations go through
the `factory mcp` CLI, which signs them. Inspection tools work always.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

TOOLS_MCP = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_MCP.parent.parent

sys.path.insert(0, str(TOOLS_MCP))
import session as S  # noqa: E402


def _prepare_path(config: dict) -> None:
    libs = TOOLS_MCP / "libs"
    vendor = REPO_ROOT / config["vendor_dir"]
    for p in (str(libs), str(vendor)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _assert_pinned_mcp() -> None:
    from importlib.metadata import version

    mcp_version = version("mcp")
    if not mcp_version.startswith("1.9"):
        raise SystemExit(
            f"pinned mcp 1.9.x required, found {mcp_version}; "
            "reinstall from tools/mcp/requirements.lock"
        )


def main() -> None:
    config = S.load_mcp_config()
    _prepare_path(config)
    _assert_pinned_mcp()

    pointer = S.read_current_session(config)
    if not pointer:
        raise SystemExit(
            "no live factory MCP session; run `factory mcp start` first "
            "(the launcher binds to that session's loopback port + token)"
        )
    session_id = pointer["session_id"]
    manifest = S.read_manifest(session_id, config)
    token = S.read_token(session_id, config)

    os.environ["FACTORY_MCP_MANAGED"] = "1"
    os.environ["FACTORY_MCP_TOKEN"] = token
    os.environ["BLENDER_HOST"] = "127.0.0.1"
    os.environ["BLENDER_PORT"] = str(manifest["port"])
    os.environ["DISABLE_TELEMETRY"] = "true"

    from blender_mcp.server import main as server_main

    server_main()


if __name__ == "__main__":
    main()
