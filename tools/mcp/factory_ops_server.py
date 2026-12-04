"""Factory operations over MCP: a stdio server exposing the SAME registry as `python -m tools.af.ops` (factory/ops; docs/FACTORY-OPERATIONS.md).

    python tools/mcp/factory_ops_server.py [--repo PATH] [--read-only]

It speaks the Model Context Protocol's stdio transport directly (JSON-RPC 2.0, one message per line: initialize, ping, tools/list, tools/call) and has no dependency: the pinned `mcp`
SDK of tools/mcp/requirements.lock belongs to the vendored Blender MCP's own runtime and is not importable by the factory interpreter.  This server is SEPARATE from that Blender MCP: it
imports none of it, starts no Blender session, and adds no tool to tools/mcp/policy.json.  Every tool call is `factory.ops.registry.call`, so a call, its checks and its refusals are exactly
those of the CLI; the tool result's text is the envelope JSON the CLI prints.  `--read-only` answers every state-changing operation with CAPABILITY_UNAVAILABLE (the caller then runs the same
operation through the CLI).  stdout carries protocol messages only; anything an operation prints goes to stderr.
"""
from __future__ import annotations

import argparse
import json
import sys
import re
from pathlib import Path
from urllib import request as HTTP, error as HTTP_ERROR
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.ops import registry  # noqa: E402

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "avatar-factory-ops", "version": "1"}


class Server:
    def __init__(self, repo, read_only=False, subject=None, bridge_url=None, prepared_sha256=None):
        if bool(bridge_url) != bool(prepared_sha256):
            raise ValueError("prepared transport needs both bridge URL and descriptor SHA-256")
        if bridge_url:
            url = urlparse(bridge_url)
            if url.scheme != "http" or url.hostname != "127.0.0.1" or not url.port or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment:
                raise ValueError("prepared operations require the same explicit localhost bridge")
            if not re.fullmatch(r"[a-f0-9]{64}", prepared_sha256):
                raise ValueError("prepared descriptor SHA-256 is required")
        self.repo, self.read_only = str(repo), bool(read_only or bridge_url)
        self.subject = subject
        self.bridge_url, self.prepared_sha256 = bridge_url, prepared_sha256

    def tools(self):
        say = lambda cap: ("yes: " if cap[0] else "no: ") + cap[1]
        rows = [{"name": op.name, "description": "%s Resume: %s. Cancel: %s." % (op.summary, say(op.resume), say(op.cancel)), "inputSchema": registry.json_schema(op),
                 "annotations": {"readOnlyHint": not op.mutating}} for op in registry.operations().values() if not (self.read_only and op.mutating)]
        if self.bridge_url:
            rows.append({"name": "run-prepared-operation", "description": "Submit the ONE immutable operation prepared for this service and candidate. No arguments can change it. Repeated calls read the same request. Native cancellation does not cancel accepted factory work.",
                         "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}, "annotations": {"readOnlyHint": False}})
        return rows

    def _run_prepared(self):
        req = HTTP.Request(self.bridge_url.rstrip("/") + "/prepared-operation", data=b"{}", method="POST",
                           headers={"Content-Type": "application/json", "X-AF-Ops-Bridge": "1", "X-AF-Prepared-Operation": self.prepared_sha256})
        # No proxy, redirect, or transport retry: only the service owns dispatch.
        class NoRedirect(HTTP.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None
        opener = HTTP.build_opener(HTTP.ProxyHandler({}), NoRedirect())
        try:
            with opener.open(req, timeout=30) as response:
                return json.load(response)
        except HTTP_ERROR.HTTPError as exc:
            return json.loads(exc.read())
        except (OSError, ValueError) as exc:
            return {"error": "Prepared submission outcome is unknown; query the bridge/executor by the stable request id. No retry was made.", "code": "TRANSPORT_UNKNOWN_OUTCOME", "detail": type(exc).__name__, "request_id": "prepared-" + self.prepared_sha256}

    def call_tool(self, name, arguments):
        if name == "run-prepared-operation":
            doc = ({"error": "run-prepared-operation accepts no arguments and requires its bound bridge", "code": "PREPARED_ARGUMENTS"}
                   if arguments not in (None, {}) or not self.bridge_url else self._run_prepared())
            return {"content": [{"type": "text", "text": json.dumps(doc, indent=1, ensure_ascii=False)}], "structuredContent": doc,
                    "isError": bool(doc.get("error")) or (doc.get("envelope") or {}).get("state") in ("REFUSED", "FAILED", "UNKNOWN")}
        if name == "context" and self.subject is not None:
            arguments = {**(arguments or {}), "selection": self.subject}
        doc = registry.call(self.repo, name, arguments or {}, read_only=self.read_only)
        return {"content": [{"type": "text", "text": json.dumps(doc, indent=1, ensure_ascii=False)}], "structuredContent": doc, "isError": doc["state"] not in ("OK", "PENDING")}

    def handle(self, msg):
        """The response to one JSON-RPC message, or None for a notification."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
            return {"jsonrpc": "2.0", "id": msg.get("id") if isinstance(msg, dict) else None, "error": {"code": -32600, "message": "not a JSON-RPC 2.0 request"}}
        method, params, mid = msg["method"], msg.get("params") or {}, msg.get("id")
        if "id" not in msg:
            return None                                                    # notifications/initialized, notifications/cancelled: nothing to answer (a running operation is never terminated)
        if method == "initialize":
            asked = params.get("protocolVersion")
            result = {"protocolVersion": asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0], "capabilities": {"tools": {"listChanged": False}}, "serverInfo": SERVER_INFO,
                      "instructions": "Avatar Factory operations return af-operation-result/1 envelopes; run-prepared-operation returns the same service-owned request and its envelope. Read that existing request after reconnect; never substitute a new job. state OK is not approval; a refusal is final on every transport."}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": self.tools()}
        elif method == "tools/call":
            if not isinstance(params.get("name"), str) or not isinstance(params.get("arguments") or {}, dict):
                return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "tools/call takes {name, arguments}"}}
            result = self.call_tool(params["name"], params.get("arguments"))
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found: %s" % method}}
        return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve(stdin, stdout, repo, read_only=False, subject=None, bridge_url=None, prepared_sha256=None):
    """Answer newline-delimited JSON-RPC messages from `stdin` on `stdout` until it closes."""
    server = Server(repo, read_only, subject, bridge_url, prepared_sha256)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            out = [r for r in (server.handle(m) for m in msg) if r is not None] if isinstance(msg, list) else server.handle(msg)
        if out:
            stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
            stdout.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(REPO_ROOT))
    ap.add_argument("--read-only", action="store_true", help="expose only operations that change nothing")
    ap.add_argument("--subject", type=json.loads, help="bind context calls to this Studio selection JSON")
    ap.add_argument("--bridge-url", help="the same service-owned localhost prepared operation endpoint")
    ap.add_argument("--prepared-sha256", help="immutable prepared descriptor hash; not model arguments")
    a = ap.parse_args(argv)
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8", newline="\n")
    protocol, sys.stdout = sys.stdout, sys.stderr                           # an operation that prints must not corrupt the protocol stream
    try:
        serve(sys.stdin, protocol, a.repo, a.read_only, a.subject, a.bridge_url, a.prepared_sha256)
    finally:
        sys.stdout = protocol
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
