"""Runs INSIDE the factory-managed Blender session (headless).

Launched by the wrapper as:
  blender --background --factory-startup --python session_blender.py

Reads its configuration from the environment (set by the wrapper),
loads the vendored addon module, starts the loopback bridge server on
the factory port with the session token, and then pumps the command
queue on the main thread until a `stop` file appears in the session
dir (or the process is killed). No Blender preferences are modified and
no addon is copied into the user addons directory — the module is
imported for this session only.

Environment (all set by tools/mcp/launcher.py):
  FACTORY_MCP_MANAGED=1
  FACTORY_MCP_TOKEN, BLENDER_HOST, BLENDER_PORT
  FACTORY_MCP_SESSION_DIR, FACTORY_MCP_SESSION_ID, FACTORY_MCP_PROJECT_ROOT
  FACTORY_MCP_VENDOR_DIR
  FACTORY_MCP_BLEND        (optional: a .blend to open)
  FACTORY_MCP_ALLOW_UNRESTRICTED (optional: "1")
"""

import importlib.util
import os
import sys
import time

import bpy

VENDOR_DIR = os.environ["FACTORY_MCP_VENDOR_DIR"]
SESSION_DIR = os.environ["FACTORY_MCP_SESSION_DIR"]
PORT = int(os.environ["BLENDER_PORT"])
HOST = os.environ.get("BLENDER_HOST", "127.0.0.1")

# Load the bundled addon as a STANDALONE module by file path. Importing it
# through the blender_mcp package would run __init__.py, which pulls in the
# MCP server and its `mcp`/`httpx` deps — absent from Blender's bundled
# Python. The bundled addon has no relative imports, so this is clean.
_addon_path = os.path.join(VENDOR_DIR, "blender_mcp", "bundled", "addon.py")
_spec = importlib.util.spec_from_file_location("factory_blender_addon", _addon_path)
fx_addon = importlib.util.module_from_spec(_spec)
sys.modules["factory_blender_addon"] = fx_addon
_spec.loader.exec_module(fx_addon)


def _log(msg: str) -> None:
    line = f"{time.time():.3f} session_blender: {msg}"
    print(line, flush=True)
    try:
        with open(os.path.join(SESSION_DIR, "mcp.log"), "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def main() -> None:
    blend = os.environ.get("FACTORY_MCP_BLEND", "")
    if blend:
        bpy.ops.wm.open_mainfile(filepath=blend)
        _log(f"opened blend {blend}")

    server = fx_addon.BlenderMCPServer(host=HOST, port=PORT)
    server.start()
    if not server.running:
        _log("server refused to start (policy or bind failure) - exiting")
        # write a ready file recording failure so the wrapper stops waiting
        with open(os.path.join(SESSION_DIR, "start-failed"), "w", encoding="utf-8") as fh:
            fh.write("server did not start")
        return

    with open(os.path.join(SESSION_DIR, "ready"), "w", encoding="utf-8") as fh:
        fh.write(str(os.getpid()))
    _log(f"bridge listening on {HOST}:{PORT} pid={os.getpid()}")

    stop_file = os.path.join(SESSION_DIR, "stop")
    try:
        while not os.path.exists(stop_file):
            # In background mode there is no bpy event loop, so pump the
            # queued commands ourselves on the main thread.
            server._drain_command_queue()
            time.sleep(0.02)
    finally:
        _log("stop requested - shutting down bridge")
        server.stop()
        with open(os.path.join(SESSION_DIR, "stopped"), "w", encoding="utf-8") as fh:
            fh.write("ok")


if __name__ == "__main__":
    main()
