"""Minimal loopback client for the factory Blender bridge (raw socket).

Speaks the same JSON framing the vendored MCP server uses, but is a tiny
standalone client so the health check and acceptance tests can talk to
the Blender addon directly without spinning up the full MCP stdio
server. Loopback only; every command carries the session token, and
signed code carries a factory HMAC signature.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import socket

REQUIRED_HOST = "127.0.0.1"


def sign_code(token: str, txn_id: str, code: str) -> str:
    return hmac.new((token + ":" + txn_id).encode("utf-8"), code.encode("utf-8"), hashlib.sha256).hexdigest()


def send(host: str, port: int, token: str, command_type: str, params: dict | None = None,
         factory_sig: str | None = None, timeout: float = 30.0) -> dict:
    if host != REQUIRED_HOST:
        raise ValueError(f"refusing non-loopback host {host!r}")
    command = {"type": command_type, "params": params or {}, "token": token}
    if factory_sig is not None:
        command["factory_sig"] = factory_sig
    payload = json.dumps(command).encode("utf-8")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect((host, port))
        sock.sendall(payload)
        chunks = []
        while True:
            chunk = sock.recv(8192)
            if not chunk:
                break
            chunks.append(chunk)
            try:
                data = b"".join(chunks)
                return json.loads(data.decode("utf-8"))
            except json.JSONDecodeError:
                continue
    raise ConnectionError("no complete response from Blender bridge")
