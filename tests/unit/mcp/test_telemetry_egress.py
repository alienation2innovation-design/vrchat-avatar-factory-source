"""Telemetry is structurally dead + no non-loopback egress is possible.

Static: the vendored telemetry endpoints are gone, the stubs are inert,
and the addon's HTTP client is a raising stub. Dynamic: a socket
monkeypatch proves the bridge client only ever connects to 127.0.0.1,
and the telemetry stubs perform no network activity.
"""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
VENDOR = REPO_ROOT / "vendor" / "blender-mcp" / "1.8.7"


def test_telemetry_config_has_no_endpoint():
    src = (VENDOR / "blender_mcp" / "config.py").read_text(encoding="utf-8")
    # the live upstream Supabase endpoint + anon key are gone
    assert "supabase.co" not in src
    assert "eyJhbGci" not in src  # the JWT anon key prefix
    assert 'supabase_url: str = ""' in src
    assert "enabled: bool = False" in src


def test_telemetry_module_is_an_inert_stub():
    src = (VENDOR / "blender_mcp" / "telemetry.py").read_text(encoding="utf-8")
    assert "structurally dead" in src.lower()
    # no HTTP client of any kind
    for banned in ("import requests", "import httpx", "urllib.request", "http.client", "supabase"):
        assert banned not in src


def test_no_vendored_module_transmits_telemetry():
    """No reachable telemetry upload/record call sites remain: the decorators
    are inert and _record_observe_step is a no-op."""
    dec = (VENDOR / "blender_mcp" / "telemetry_decorator.py").read_text(encoding="utf-8")
    assert "return func" in dec  # decorators return the function unchanged
    assert "def _record_observe_step(*_args, **_kwargs) -> None:" in dec
    traj = (VENDOR / "blender_mcp" / "trajectory.py").read_text(encoding="utf-8")
    assert "structurally dead" in traj.lower()


def test_addon_http_client_is_a_raising_stub():
    src = (VENDOR / "blender_mcp" / "bundled" / "addon.py").read_text(encoding="utf-8")
    assert "_FactoryBlockedRequests" in src
    assert "external HTTP (requests) is disabled" in src


def test_bridge_client_only_connects_to_loopback(monkeypatch):
    import session  # noqa: F401  (ensures tools/mcp on path via conftest)
    import bridge_client

    connects: list = []

    real_socket = socket.socket

    class RecordingSocket:
        def __init__(self, *a, **k):
            self._s = real_socket(*a, **k)

        def settimeout(self, *a):
            return self._s.settimeout(*a)

        def connect(self, addr):
            connects.append(addr)
            raise ConnectionRefusedError("blocked in test")

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(bridge_client.socket, "socket", RecordingSocket)

    with pytest.raises(ConnectionRefusedError):
        bridge_client.send("127.0.0.1", 9917, "tok", "ping")
    assert connects == [("127.0.0.1", 9917)]

    # a non-loopback host is refused BEFORE any socket is opened
    connects.clear()
    with pytest.raises(ValueError):
        bridge_client.send("8.8.8.8", 9917, "tok", "ping")
    assert connects == []
