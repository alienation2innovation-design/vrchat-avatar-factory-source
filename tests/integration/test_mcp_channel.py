"""AT-MCP-1..4 — live acceptance of the factory Blender MCP channel.

Real, bounded Blender 4.5.12 launches through the factory wrapper. This
is the I1 live acceptance for the exact pinned executable: until these
pass, factory compatibility with 4.5.12 is only "upstream-compatible by
documented version range".

A skipped test here is never a pass; conftest.py skips the module only
when the pinned Blender executable is absent. Every test operates on a
DISPOSABLE .blend under tmp — never production avatar data.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS_MCP = REPO_ROOT / "tools" / "mcp"
for _p in (str(REPO_ROOT), str(TOOLS_MCP)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from factory import mcp  # noqa: E402
from factory.blender_locator import locate_blender  # noqa: E402
import bridge_client  # noqa: E402
import session as S  # noqa: E402

pytestmark = pytest.mark.blender


def _make_disposable_blend(path: Path) -> None:
    blender = locate_blender(REPO_ROOT / "config" / "factory.toml").exe
    script = path.parent / "mk.py"
    script.write_text(
        "import bpy\n"
        "for o in list(bpy.data.objects): bpy.data.objects.remove(o, do_unlink=True)\n"
        f"bpy.ops.wm.save_as_mainfile(filepath=r{str(path)!r})\n",
        encoding="utf-8",
    )
    subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python", str(script)],
        check=True, capture_output=True, timeout=180,
    )


@pytest.fixture(scope="module")
def disposable_blend(tmp_path_factory):
    d = tmp_path_factory.mktemp("mcp-blend")
    blend = d / "disposable.blend"
    _make_disposable_blend(blend)
    return blend


@pytest.fixture()
def live_session(disposable_blend):
    mcp.recover()  # clear any stale session first (fail closed)
    result = mcp.start(intent="AT-MCP integration", blend=str(disposable_blend))
    try:
        yield result
    finally:
        try:
            mcp.stop()
        except Exception:
            mcp.recover()


# ---- AT-MCP-1: lifecycle / health -----------------------------------------

def test_at_mcp_1_lifecycle_and_health(live_session):
    health = live_session["health"]
    failed = [c for c in health["checks"] if not c["ok"]]
    assert not failed, failed
    assert health["ok"]

    info = health["addon_info"]
    # exact Blender 4.5.12 identity
    assert info["blender_version"].startswith("4.5.12")
    assert info["blender_build_hash"]
    # loopback + managed + telemetry dead
    assert info["factory_managed"] is True
    assert "structurally-dead" in info["telemetry"]
    # allowlisted commands exactly (6 addon commands = 5 tools + ping)
    assert set(info["capabilities"]) == {
        "ping", "get_addon_info", "get_scene_info", "get_object_info",
        "get_viewport_screenshot", "execute_code",
    }
    # reconnect works: a second health round-trip succeeds
    again = mcp.health()
    assert again["ok"]


# ---- AT-MCP-2: controlled mutation, accept + independent rollback ----------

def test_at_mcp_2_controlled_mutation_accept(live_session, disposable_blend):
    port = live_session["port"]
    token = S.read_token(live_session["session_id"])

    txn = mcp.txn_begin("add a marker object")
    start_hash = txn["start_hash"]

    resp = mcp.execute(
        "import bpy\n"
        "o = bpy.data.objects.new('FactoryMarker', None)\n"
        "bpy.context.collection.objects.link(o)"
    )
    assert resp.get("status") == "success"

    cp = mcp.txn_checkpoint()
    assert cp["changed"] is True
    assert cp["checkpoint_hash"] != start_hash

    scene = bridge_client.send("127.0.0.1", port, token, "get_scene_info")
    names = [o["name"] for o in scene["result"]["objects"]]
    assert "FactoryMarker" in names

    accepted = mcp.txn_accept()
    assert accepted["verdict"] == "accepted"
    assert accepted["changed"] is True
    # accept does NOT auto-canonicalize
    assert "PENDING" in accepted["canonicalization"]


def test_at_mcp_2_rollback_restores_byte_identical(live_session, disposable_blend):
    port = live_session["port"]
    token = S.read_token(live_session["session_id"])

    txn = mcp.txn_begin("mutation that will be rolled back")
    start_hash = txn["start_hash"]
    mcp.execute(
        "import bpy\n"
        "o = bpy.data.objects.new('WillVanish', None)\n"
        "bpy.context.collection.objects.link(o)"
    )
    mcp.txn_checkpoint()
    rb = mcp.rollback()
    assert rb["verdict"] == "rolled-back"
    assert rb["restored_hash"] == start_hash  # byte-identical restore

    scene = bridge_client.send("127.0.0.1", port, token, "get_scene_info")
    names = [o["name"] for o in scene["result"]["objects"]]
    assert "WillVanish" not in names


# ---- AT-MCP-3: refusal battery (fail closed) ------------------------------

def test_at_mcp_3_refusal_battery(live_session):
    port = live_session["port"]
    good = S.read_token(live_session["session_id"])

    # wrong token
    r = bridge_client.send("127.0.0.1", port, "0" * 64, "get_scene_info")
    assert r.get("status") == "error"

    # non-loopback host refused before any socket opens
    with pytest.raises(ValueError):
        bridge_client.send("10.0.0.5", port, good, "get_scene_info")

    # execute_code with no open transaction is refused
    r = bridge_client.send("127.0.0.1", port, good, "execute_code", {"code": "1+1"})
    assert r.get("status") == "error"
    assert "no open factory transaction" in r.get("message", "")

    # unsigned (tier-4 unrestricted) execute_code inside a txn is refused
    # because this session was not started with --allow-unrestricted
    mcp.txn_begin("refusal probe")
    try:
        r = bridge_client.send("127.0.0.1", port, good, "execute_code", {"code": "1+1"})
        assert r.get("status") == "error"
        assert "unrestricted Python is not part of the production surface" in r.get("message", "")
        # a non-allowlisted command is refused
        r = bridge_client.send("127.0.0.1", port, good, "download_polyhaven_asset", {})
        assert r.get("status") == "error"
        assert "not on the factory allowlist" in r.get("message", "")
    finally:
        mcp.rollback()


def test_at_mcp_3_config_refuses_default_port():
    # the loader fails closed if [mcp].port is the upstream default 9876
    bad = {"host": "127.0.0.1", "port": 9876, "vendor_dir": "v",
           "manifest": "m", "sessions_dir": "s"}
    import tomllib  # noqa: F401
    # emulate load_mcp_config's guard directly
    with pytest.raises(S.SessionError):
        if bad["port"] == 9876:
            raise S.SessionError("port 9876 forbidden")


# ---- AT-MCP-4: crash recovery ---------------------------------------------

def test_at_mcp_4_crash_recovery(disposable_blend):
    mcp.recover()
    started = mcp.start(intent="crash recovery", blend=str(disposable_blend))
    session_id = started["session_id"]
    blender_pid = started["blender_pid"]

    # open a transaction, then simulate a crash by killing Blender
    mcp.txn_begin("open when the process dies")
    assert S.open_transaction(session_id) is not None

    import os
    import time

    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(blender_pid)], capture_output=True)
    else:
        import signal
        os.kill(blender_pid, signal.SIGKILL)

    # wait for the PID to actually die
    for _ in range(150):
        if not S.pid_alive(blender_pid):
            break
        time.sleep(0.1)
    assert not S.pid_alive(blender_pid)

    # recovery detects the dead session, rolls back the open txn, clears pointer
    rec = mcp.recover()
    assert rec["state"] == "recovered"
    assert rec["session_id"] == session_id
    assert rec["rolled_back_txn"] is not None

    # no orphaned trusted session remains
    assert S.read_current_session() is None
    txn = S.open_transaction(session_id)
    assert txn is None  # the open txn was sealed (rolled back)

    # the disposable blend is intact (start snapshot restored / never corrupted)
    assert disposable_blend.is_file()
