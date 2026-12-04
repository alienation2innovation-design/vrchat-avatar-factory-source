"""`factory mcp ...` — the Avatar Factory Blender MCP wrapper (milestone I1).

Turns the vendored, policy-locked blender-mcp 1.8.7 into a project-scoped
authoring/inspection adapter: loopback-only, token-authenticated,
tool-reduced, telemetry-dead, and transactional. This module owns the
lifecycle (start/stop/status/health) and the transaction model
(begin/accept/rollback) plus crash recovery. All mutating interaction
happens on a snapshot; a prompt-driven change never becomes canonical
factory state without a deterministic re-derivation.

Nothing here touches production avatar data: I1 operates on disposable
authoring/test .blend files only.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TOOLS_MCP = Path(__file__).resolve().parent.parent / "tools" / "mcp"
if str(TOOLS_MCP) not in sys.path:
    sys.path.insert(0, str(TOOLS_MCP))

import bridge_client  # noqa: E402
import session as S  # noqa: E402

from factory.blender_locator import locate_blender  # noqa: E402
from factory.gitenv import git_env  # noqa: E402

REPO_ROOT = S.REPO_ROOT
VENDOR_SUBDIR = "blender_mcp"


# ---------------------------------------------------------------------------
# integrity + environment
# ---------------------------------------------------------------------------

def verify_vendor_integrity(config: dict) -> dict:
    """Every vendored file hash must match MANIFEST.json; the manifest must
    record the pinned wheel hash. Returns the manifest. Fail closed."""
    manifest_path = REPO_ROOT / config["manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("pypi_wheel_sha256") != (
        "4f34f67d1d306a6a520ee7b01bac38f92e821cee4ac216906c2ce9095630a9df"
    ):
        raise S.SessionError("vendor manifest wheel hash does not match the pin")
    vendor_dir = REPO_ROOT / config["vendor_dir"]
    bad = []
    for rel, entry in manifest["files"].items():
        path = vendor_dir / rel
        if not path.is_file():
            bad.append((rel, "missing"))
            continue
        if S.sha256_file(path) != entry["patched_sha256"]:
            bad.append((rel, "hash mismatch"))
    if bad:
        raise S.SessionError(f"vendored file integrity failure: {bad}")
    return manifest


def _libs_dir() -> Path:
    return TOOLS_MCP / "libs"


def _server_env(manifest_dir: Path, token: str, port: int, session_dir: Path,
                session_id: str, allow_unrestricted: bool, blend: str | None) -> dict:
    env = dict(os.environ)
    env["FACTORY_MCP_MANAGED"] = "1"
    env["FACTORY_MCP_TOKEN"] = token
    env["BLENDER_HOST"] = "127.0.0.1"
    env["BLENDER_PORT"] = str(port)
    env["FACTORY_MCP_SESSION_DIR"] = str(session_dir)
    env["FACTORY_MCP_SESSION_ID"] = session_id
    env["FACTORY_MCP_PROJECT_ROOT"] = str(REPO_ROOT)
    env["FACTORY_MCP_VENDOR_DIR"] = str(manifest_dir)
    env["FACTORY_MCP_TXN_FLAG"] = str(session_dir / "active_txn")
    env["DISABLE_TELEMETRY"] = "true"
    if allow_unrestricted:
        env["FACTORY_MCP_ALLOW_UNRESTRICTED"] = "1"
    if blend:
        env["FACTORY_MCP_BLEND"] = blend
    # libs on path for any factory-side use (server launched separately)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_libs_dir()), str(manifest_dir), env.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
    return env


# ---------------------------------------------------------------------------
# lifecycle
# ---------------------------------------------------------------------------

def start(intent: str = "", blend: str | None = None, allow_unrestricted: bool = False,
          wait_timeout: float = 60.0, config: dict | None = None) -> dict:
    config = config or S.load_mcp_config()
    manifest = verify_vendor_integrity(config)
    blender = locate_blender(REPO_ROOT / "config" / "factory.toml")

    # Crash-safe: refuse a second live session; recover a dead one first.
    existing = S.read_current_session(config)
    if existing:
        recovered = recover(config=config)
        if recovered.get("state") == "live":
            raise S.SessionError(
                f"a live MCP session already exists ({existing['session_id']}); stop it first"
            )

    now = time.time()
    session_id = S.new_session_id(now)
    sdir = S.session_dir(session_id, config)
    sdir.mkdir(parents=True, exist_ok=True)
    token = S.new_token()
    token_path = sdir / "token"
    token_path.write_text(token, encoding="utf-8")
    try:
        os.chmod(token_path, 0o600)
    except OSError:
        pass
    # stable, env-pointed transaction marker (empty = no open txn)
    (sdir / "active_txn").write_text("", encoding="utf-8")

    vendor_dir = REPO_ROOT / config["vendor_dir"]
    manifest_dir = str(vendor_dir)

    port = int(config["port"])
    env = _server_env(vendor_dir, token, port, sdir, session_id, allow_unrestricted, blend)

    blend_hash = S.sha256_file(Path(blend)) if blend and Path(blend).is_file() else None

    manifest_record = {
        "session_id": session_id,
        "started_at": now,
        "host": "127.0.0.1",
        "port": port,
        "blender_exe": str(blender.exe),
        "blender_version": blender.version,
        "blender_build_hash": blender.build_hash,
        "project_root": str(REPO_ROOT),
        "git_commit": _git_commit(),
        "vendor_version": manifest["version"],
        "vendor_upstream_commit": manifest["upstream_commit"],
        "vendor_wheel_sha256": manifest["pypi_wheel_sha256"],
        "vendor_manifest_sha256": S.vendor_manifest_hash(config),
        "allow_unrestricted": allow_unrestricted,
        "blend_path": blend,
        "blend_sha256_start": blend_hash,
        "intent": intent,
        "launcher_pid": os.getpid(),
    }
    S.write_json(sdir / "session.json", S.redact(manifest_record))

    # Launch the Blender session (detached so it outlives this call).
    session_script = TOOLS_MCP / "session_blender.py"
    creationflags = 0
    if os.name == "nt":
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP | 0x00000008  # DETACHED_PROCESS
    proc = subprocess.Popen(
        [str(blender.exe), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(session_script)],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )

    ready = sdir / "ready"
    failed = sdir / "start-failed"
    deadline = time.time() + wait_timeout
    while time.time() < deadline:
        if failed.is_file():
            raise S.SessionError("Blender session refused to start the bridge (see mcp.log)")
        if ready.is_file():
            break
        if proc.poll() is not None and not ready.is_file():
            raise S.SessionError(f"Blender exited early (code {proc.returncode}) before the bridge was ready")
        time.sleep(0.1)
    else:
        raise S.SessionError(f"Blender bridge did not become ready within {wait_timeout}s")

    blender_pid = int(ready.read_text(encoding="utf-8").strip())
    manifest_record["blender_pid"] = blender_pid
    manifest_record["launcher_subprocess_pid"] = proc.pid
    S.write_json(sdir / "session.json", S.redact(manifest_record))
    S.write_json(
        S.current_session_pointer(config),
        {"session_id": session_id, "port": port, "blender_pid": blender_pid},
    )
    _log(sdir, f"session {session_id} started; blender pid {blender_pid} port {port}")

    health_result = health(session_id=session_id, config=config)
    return {"session_id": session_id, "port": port, "blender_pid": blender_pid, "health": health_result}


def stop(config: dict | None = None) -> dict:
    config = config or S.load_mcp_config()
    pointer = S.read_current_session(config)
    if not pointer:
        return {"stopped": False, "reason": "no current session"}
    session_id = pointer["session_id"]
    sdir = S.session_dir(session_id, config)

    # roll back any open transaction before tearing down
    open_txn = S.open_transaction(session_id, config)
    if open_txn:
        rollback(session_id=session_id, config=config)

    (sdir / "stop").write_text("stop", encoding="utf-8")
    blender_pid = pointer.get("blender_pid", 0)
    deadline = time.time() + 15.0
    while time.time() < deadline:
        if (sdir / "stopped").is_file() or not S.pid_alive(blender_pid):
            break
        time.sleep(0.1)
    S.current_session_pointer(config).unlink(missing_ok=True)
    _log(sdir, f"session {session_id} stopped")
    return {"stopped": True, "session_id": session_id}


def status(config: dict | None = None) -> dict:
    config = config or S.load_mcp_config()
    pointer = S.read_current_session(config)
    if not pointer:
        return {"state": "none"}
    session_id = pointer["session_id"]
    manifest = S.read_manifest(session_id, config)
    alive = S.pid_alive(manifest.get("blender_pid", 0))
    return {
        "state": "live" if alive else "dead",
        "session_id": session_id,
        "port": manifest["port"],
        "blender_pid": manifest.get("blender_pid"),
        "open_transaction": (S.open_transaction(session_id, config) or {}).get("txn_id"),
        "manifest": manifest,
    }


def recover(config: dict | None = None) -> dict:
    """Detect a stale session (pointer present, Blender PID dead), roll back
    any open transaction, and clear the pointer. Fail closed, never trust a
    dead session."""
    config = config or S.load_mcp_config()
    pointer = S.read_current_session(config)
    if not pointer:
        return {"state": "none"}
    session_id = pointer["session_id"]
    try:
        manifest = S.read_manifest(session_id, config)
    except S.SessionError:
        S.current_session_pointer(config).unlink(missing_ok=True)
        return {"state": "cleared", "reason": "no manifest"}
    if S.pid_alive(manifest.get("blender_pid", 0)):
        return {"state": "live", "session_id": session_id}
    # dead: roll back open txn, clear pointer
    rolled = None
    open_txn = S.open_transaction(session_id, config)
    if open_txn:
        rolled = _rollback_files(session_id, open_txn, config, reason="crash-recovery")
    S.current_session_pointer(config).unlink(missing_ok=True)
    sdir = S.session_dir(session_id, config)
    _log(sdir, f"recovered crashed session {session_id}; rolled_back={bool(rolled)}")
    return {"state": "recovered", "session_id": session_id, "rolled_back_txn": (rolled or {}).get("txn_id")}


# ---------------------------------------------------------------------------
# health
# ---------------------------------------------------------------------------

def health(session_id: str | None = None, config: dict | None = None) -> dict:
    config = config or S.load_mcp_config()
    if session_id is None:
        pointer = S.read_current_session(config)
        if not pointer:
            raise S.SessionError("no current MCP session")
        session_id = pointer["session_id"]
    manifest = S.read_manifest(session_id, config)
    token = S.read_token(session_id, config)
    host, port = "127.0.0.1", int(manifest["port"])

    checks: list[dict] = []

    def check(name, ok, expected, actual):
        checks.append({"name": name, "ok": bool(ok), "expected": expected, "actual": actual})

    # ping with the correct token
    pong = bridge_client.send(host, port, token, "ping")
    check("ping_authenticated", pong.get("status") == "success", "success", pong.get("status"))

    info_resp = bridge_client.send(host, port, token, "get_addon_info")
    info = info_resp.get("result", {})
    check("blender_version_pinned", info.get("blender_version", "").startswith(manifest["blender_version"]),
          manifest["blender_version"], info.get("blender_version"))
    check("blender_pid_matches", info.get("pid") == manifest.get("blender_pid"),
          manifest.get("blender_pid"), info.get("pid"))
    check("project_root_matches", info.get("factory_project_root") == str(REPO_ROOT),
          str(REPO_ROOT), info.get("factory_project_root"))
    caps = set(info.get("capabilities", []))
    check("allowed_commands_exact", caps == {
        "ping", "get_addon_info", "get_scene_info", "get_object_info",
        "get_viewport_screenshot", "execute_code",
    }, "the 6 allowlisted commands", sorted(caps))
    check("telemetry_dead", "structurally-dead" in str(info.get("telemetry", "")),
          "structurally-dead", info.get("telemetry"))
    check("factory_managed", info.get("factory_managed") is True, True, info.get("factory_managed"))
    check("unrestricted_flag_matches", info.get("unrestricted_enabled") == manifest["allow_unrestricted"],
          manifest["allow_unrestricted"], info.get("unrestricted_enabled"))

    # wrong token must be refused
    bad = bridge_client.send(host, port, "deadbeef" * 8, "get_scene_info")
    check("wrong_token_refused", bad.get("status") == "error", "error", bad.get("status"))

    ok = all(c["ok"] for c in checks)
    return {"session_id": session_id, "ok": ok, "checks": checks, "addon_info": info}


# ---------------------------------------------------------------------------
# transactions
# ---------------------------------------------------------------------------

def _require_live(config: dict) -> tuple[str, dict, str, int]:
    pointer = S.read_current_session(config)
    if not pointer:
        raise S.SessionError("no current MCP session")
    session_id = pointer["session_id"]
    manifest = S.read_manifest(session_id, config)
    if not S.pid_alive(manifest.get("blender_pid", 0)):
        raise S.SessionError("current session's Blender process is not alive (run recover)")
    return session_id, manifest, "127.0.0.1", int(manifest["port"])


def txn_begin(intent: str, config: dict | None = None) -> dict:
    config = config or S.load_mcp_config()
    session_id, manifest, host, port = _require_live(config)
    if S.open_transaction(session_id, config):
        raise S.SessionError("a transaction is already open; accept or rollback it first")
    blend = manifest.get("blend_path")
    if not blend or not Path(blend).is_file():
        raise S.SessionError("session has no on-disk .blend to snapshot")

    index = S.next_transaction_index(session_id, config)
    txn_id = f"txn-{index}"
    tdir = S.session_dir(session_id, config) / txn_id
    tdir.mkdir(parents=True, exist_ok=True)
    snapshot = tdir / "snapshot.blend"
    shutil.copyfile(blend, snapshot)
    start_hash = S.sha256_file(snapshot)

    record = {
        "txn_id": txn_id,
        "session_id": session_id,
        "intent": intent,
        "blend_path": blend,
        "snapshot": str(snapshot),
        "start_hash": start_hash,
        "verdict": "open",
        "began_at": time.time(),
    }
    S.write_json(tdir / "txn.json", record)
    (tdir / "flag").write_text(txn_id, encoding="utf-8")
    # The addon's env-pointed marker (FACTORY_MCP_TXN_FLAG -> active_txn)
    # now names the open txn; execute_code is refused unless it is set.
    (S.session_dir(session_id, config) / "active_txn").write_text(txn_id, encoding="utf-8")
    _log(S.session_dir(session_id, config), f"{txn_id} begin: {intent}")
    return record


def _clear_active_txn(session_id: str, config: dict) -> None:
    (S.session_dir(session_id, config) / "active_txn").write_text("", encoding="utf-8")


def execute(code: str, config: dict | None = None) -> dict:
    """Run factory-signed (tier-2/3) code inside the open transaction."""
    config = config or S.load_mcp_config()
    session_id, manifest, host, port = _require_live(config)
    open_txn = S.open_transaction(session_id, config)
    if not open_txn:
        raise S.SessionError("no open transaction; run txn begin first")
    token = S.read_token(session_id, config)
    sig = bridge_client.sign_code(token, open_txn["txn_id"], code)
    resp = bridge_client.send(host, port, token, "execute_code", {"code": code}, factory_sig=sig)
    return resp


def _save_and_reopen(session_id: str, manifest: dict, config: dict) -> str:
    """Save the in-memory scene to its .blend and reopen it; return new hash."""
    token = S.read_token(session_id, config)
    host, port = "127.0.0.1", int(manifest["port"])
    open_txn = S.open_transaction(session_id, config)
    blend = manifest["blend_path"]
    code = f"import bpy; bpy.ops.wm.save_as_mainfile(filepath=r'{blend}')"
    sig = bridge_client.sign_code(token, open_txn["txn_id"], code)
    bridge_client.send(host, port, token, "execute_code", {"code": code}, factory_sig=sig)
    return S.sha256_file(Path(blend))


def txn_checkpoint(config: dict | None = None) -> dict:
    config = config or S.load_mcp_config()
    session_id, manifest, host, port = _require_live(config)
    open_txn = S.open_transaction(session_id, config)
    if not open_txn:
        raise S.SessionError("no open transaction")
    final_hash = _save_and_reopen(session_id, manifest, config)
    tdir = S.session_dir(session_id, config) / open_txn["txn_id"]
    record = json.loads((tdir / "txn.json").read_text(encoding="utf-8"))
    record["checkpoint_hash"] = final_hash
    record["changed"] = final_hash != record["start_hash"]
    S.write_json(tdir / "txn.json", record)
    return record


def txn_accept(canonicalization: str = "", config: dict | None = None) -> dict:
    config = config or S.load_mcp_config()
    session_id, manifest, host, port = _require_live(config)
    open_txn = S.open_transaction(session_id, config)
    if not open_txn:
        raise S.SessionError("no open transaction")
    final_hash = _save_and_reopen(session_id, manifest, config)
    tdir = S.session_dir(session_id, config) / open_txn["txn_id"]
    record = json.loads((tdir / "txn.json").read_text(encoding="utf-8"))
    record["final_hash"] = final_hash
    record["changed"] = final_hash != record["start_hash"]
    record["verdict"] = "accepted"
    record["accepted_at"] = time.time()
    # Accept does NOT canonicalize by itself: an accepted authoring result
    # becomes production only through a deterministic re-derivation, recorded
    # here as a pointer. Until then the snapshot is retained.
    record["canonicalization"] = canonicalization or "PENDING - not yet canonicalized to deterministic factory data"
    S.write_json(tdir / "txn.json", record)
    (tdir / "flag").unlink(missing_ok=True)
    _clear_active_txn(session_id, config)
    _log(S.session_dir(session_id, config), f"{open_txn['txn_id']} accepted (changed={record['changed']})")
    return record


def _seal_rollback(record: dict, tdir: Path, reason: str) -> dict:
    blend = record.get("blend_path")
    record["verdict"] = "rolled-back"
    record["rolled_back_at"] = time.time()
    record["rollback_reason"] = reason
    record["restored_hash"] = S.sha256_file(Path(blend)) if blend and Path(blend).is_file() else None
    S.write_json(tdir / "txn.json", record)
    (tdir / "flag").unlink(missing_ok=True)
    return record


def _rollback_files(session_id: str, open_txn: dict, config: dict, reason: str) -> dict:
    """Disk-only rollback (used by crash recovery — no live session to reopen)."""
    tdir = S.session_dir(session_id, config) / open_txn["txn_id"]
    record = json.loads((tdir / "txn.json").read_text(encoding="utf-8"))
    blend = record.get("blend_path")
    snapshot = record.get("snapshot")
    if snapshot and Path(snapshot).is_file() and blend:
        shutil.copyfile(snapshot, blend)  # restore on-disk state byte-for-byte
    record = _seal_rollback(record, tdir, reason)
    _clear_active_txn(session_id, config)
    return record


def rollback(session_id: str | None = None, config: dict | None = None) -> dict:
    config = config or S.load_mcp_config()
    if session_id is None:
        pointer = S.read_current_session(config)
        if not pointer:
            raise S.SessionError("no current MCP session")
        session_id = pointer["session_id"]
    open_txn = S.open_transaction(session_id, config)
    if not open_txn:
        raise S.SessionError("no open transaction")

    # Reopen the restored snapshot in the live session BEFORE sealing, while
    # the txn flag is still set (so the signed reopen is accepted).
    manifest = S.read_manifest(session_id, config)
    tdir = S.session_dir(session_id, config) / open_txn["txn_id"]
    record = json.loads((tdir / "txn.json").read_text(encoding="utf-8"))
    if Path(record["snapshot"]).is_file() and record.get("blend_path"):
        shutil.copyfile(record["snapshot"], record["blend_path"])
        if S.pid_alive(manifest.get("blender_pid", 0)):
            token = S.read_token(session_id, config)
            host, port = "127.0.0.1", int(manifest["port"])
            code = f"import bpy\nbpy.ops.wm.open_mainfile(filepath=r{record['blend_path']!r})"
            sig = bridge_client.sign_code(token, open_txn["txn_id"], code)
            bridge_client.send(host, port, token, "execute_code", {"code": code}, factory_sig=sig)

    record = _seal_rollback(record, tdir, reason="explicit")
    _clear_active_txn(session_id, config)
    _log(S.session_dir(session_id, config), f"{open_txn['txn_id']} rolled back")
    return record


# ---------------------------------------------------------------------------
# helpers + CLI
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
            env=git_env(),
        )
        return out.stdout.strip() if out.returncode == 0 else ""
    except Exception:
        return ""


def _log(session_dir: Path, message: str) -> None:
    try:
        with open(session_dir / "mcp.log", "a", encoding="utf-8") as fh:
            fh.write(f"{time.time():.3f} wrapper: {message}\n")
    except OSError:
        pass


def main(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="factory mcp")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status")
    sub.add_parser("health")
    sub.add_parser("stop")
    sub.add_parser("recover")
    p_start = sub.add_parser("start")
    p_start.add_argument("--intent", default="")
    p_start.add_argument("--blend", default=None)
    p_start.add_argument("--allow-unrestricted", action="store_true")
    p_txn = sub.add_parser("txn")
    txn_sub = p_txn.add_subparsers(dest="txn_action", required=True)
    b = txn_sub.add_parser("begin")
    b.add_argument("--intent", required=True)
    txn_sub.add_parser("checkpoint")
    a = txn_sub.add_parser("accept")
    a.add_argument("--canonicalization", default="")
    txn_sub.add_parser("rollback")

    args = parser.parse_args(argv)
    try:
        if args.action == "status":
            result = status()
        elif args.action == "health":
            result = health()
        elif args.action == "stop":
            result = stop()
        elif args.action == "recover":
            result = recover()
        elif args.action == "start":
            result = start(intent=args.intent, blend=args.blend, allow_unrestricted=args.allow_unrestricted)
        elif args.action == "txn":
            if args.txn_action == "begin":
                result = txn_begin(args.intent)
            elif args.txn_action == "checkpoint":
                result = txn_checkpoint()
            elif args.txn_action == "accept":
                result = txn_accept(canonicalization=args.canonicalization)
            elif args.txn_action == "rollback":
                result = rollback()
            else:
                raise AssertionError(args.txn_action)
        else:
            raise AssertionError(args.action)
    except S.SessionError as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2))
        return 1
    print(json.dumps(result, indent=2, default=str))
    ok = result.get("ok", True) if isinstance(result, dict) else True
    return 0 if ok else 1
