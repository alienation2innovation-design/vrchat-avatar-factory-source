"""Avatar Factory Blender MCP — session & transaction state (pure logic).

No bpy, no sockets. Owns the on-disk layout under builds/_mcp/, token
generation, session manifests, transaction records, and the fail-closed
ownership/policy checks. Host-importable so the wrapper, the health
check, and the unit tests share one source of truth.

Layout (all under the gitignored sessions root, default builds/_mcp/):
  current-session.json         pointer to the live session id (no secrets)
  <session-id>/session.json    session manifest (no token)
  <session-id>/token           the per-session token (gitignored, chmod-best-effort)
  <session-id>/mcp.log         connection/lifecycle log
  <session-id>/code_exec.jsonl verbatim executed code (written by the addon)
  <session-id>/stop            presence signals the Blender session to exit
  <session-id>/txn-<n>/        transaction dirs (snapshot.blend, txn.json, flag)
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import time
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = REPO_ROOT / "config" / "factory.toml"


class SessionError(Exception):
    """A session/transaction policy or state violation (fail closed)."""


def load_mcp_config(config_path: Path = CONFIG_PATH) -> dict:
    data = tomllib.loads(Path(config_path).read_text(encoding="utf-8"))
    mcp = data.get("mcp")
    if not isinstance(mcp, dict):
        raise SessionError(f"[mcp] section missing from {config_path}")
    for key in ("host", "port", "vendor_dir", "manifest", "sessions_dir"):
        if key not in mcp:
            raise SessionError(f"[mcp].{key} missing from {config_path}")
    if mcp["host"] != "127.0.0.1":
        raise SessionError(f"[mcp].host must be 127.0.0.1 (loopback), got {mcp['host']!r}")
    if int(mcp["port"]) == 9876:
        raise SessionError("[mcp].port must not be the upstream default 9876")
    return mcp


def sessions_root(config: dict | None = None) -> Path:
    config = config or load_mcp_config()
    return (REPO_ROOT / config["sessions_dir"]).resolve()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def vendor_manifest_hash(config: dict | None = None) -> str:
    config = config or load_mcp_config()
    return sha256_file(REPO_ROOT / config["manifest"])


def new_token() -> str:
    return secrets.token_hex(32)


def new_session_id(now: float) -> str:
    # deterministic-shaped, unique per start; not security-bearing
    return time.strftime("mcp-%Y%m%dT%H%M%SZ", time.gmtime(now)) + "-" + secrets.token_hex(3)


def current_session_pointer(config: dict | None = None) -> Path:
    return sessions_root(config) / "current-session.json"


def read_current_session(config: dict | None = None) -> dict | None:
    pointer = current_session_pointer(config)
    if not pointer.is_file():
        return None
    return json.loads(pointer.read_text(encoding="utf-8"))


def session_dir(session_id: str, config: dict | None = None) -> Path:
    return sessions_root(config) / session_id


def read_manifest(session_id: str, config: dict | None = None) -> dict:
    path = session_dir(session_id, config) / "session.json"
    if not path.is_file():
        raise SessionError(f"no session manifest for {session_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_token(session_id: str, config: dict | None = None) -> str:
    path = session_dir(session_id, config) / "token"
    if not path.is_file():
        raise SessionError(f"no token for session {session_id}")
    return path.read_text(encoding="utf-8").strip()


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        # os.kill(pid, 0) is unreliable on Windows for exited processes;
        # tasklist is authoritative. A dead PID is simply absent.
        import subprocess

        try:
            out = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True, text=True, timeout=10,
            )
        except Exception:
            return False
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def transaction_dirs(session_id: str, config: dict | None = None) -> list[Path]:
    base = session_dir(session_id, config)
    return sorted(p for p in base.glob("txn-*") if p.is_dir())


def next_transaction_index(session_id: str, config: dict | None = None) -> int:
    existing = transaction_dirs(session_id, config)
    return len(existing) + 1


def open_transaction(session_id: str, config: dict | None = None) -> dict | None:
    """Return the single open transaction's record, or None. An 'open'
    txn has a `flag` file present and verdict still 'open'."""
    for txn_dir in transaction_dirs(session_id, config):
        record_path = txn_dir / "txn.json"
        if not record_path.is_file():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        if record.get("verdict") == "open" and (txn_dir / "flag").is_file():
            return record
    return None


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def redact(manifest: dict) -> dict:
    """A manifest is written without secrets; this is defense in depth for
    anything that might echo one into a log or committed artifact."""
    clean = dict(manifest)
    for key in ("token", "factory_sig"):
        clean.pop(key, None)
    return clean
