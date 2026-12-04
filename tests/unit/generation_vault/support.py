"""Instruments for the vault lane: a loopback server, GLBs, fake drivers.

Everything here exists so that the *production* download path can be
exercised end to end without a live provider. That is a deliberate
choice over a stubbed transport: ``netguard`` exempts loopback from all
three of its refusals, and ``tests/conftest.py`` leaves ``127.0.0.1``
alone, precisely so a lane can point its real fetcher at a real socket.
A test that swapped in a fake HTTP client would prove that the fake
works.

The one place a fake stream IS used is the ``Content-Length`` check, and
the reason is written down where it is used: a real ``http.client``
enforces the declared length itself and surfaces a short body as
``IncompleteRead``, so driving our own check through it would leave that
check untested. A lying transport is the only way to reach it.
"""

from __future__ import annotations

import json
import struct
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator, Sequence

import numpy as np

from factory.generation.remote_contract import (
    DownloadItem,
    RedactedUrl,
    RemoteState,
    RemoteTaskSnapshot,
)

# =====================================================================
# 1. A loopback file server that can misbehave on purpose
# =====================================================================


@dataclass
class Served:
    """One response the mock server is prepared to give.

    ``declared_length`` and ``send_bytes`` are separate so a test can
    describe a server that lies about the size, one that dies mid-body,
    and one that behaves — using the same body.
    """

    body: bytes
    status: int = 200
    #: What goes in the ``Content-Length`` header. ``None`` = len(body).
    declared_length: int | None = None
    #: How many bytes actually leave the socket. ``None`` = all of them.
    send_bytes: int | None = None
    #: Omit the ``Content-Length`` header entirely.
    omit_content_length: bool = False
    hits: int = 0


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *args: Any) -> None:      # noqa: D102
        pass

    def do_GET(self) -> None:                        # noqa: N802
        route = self.path.split("?", 1)[0]
        served: Served | None = self.server.routes.get(route)   # type: ignore
        if served is None:
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        served.hits += 1
        body = served.body
        declared = served.declared_length if served.declared_length is not None \
            else len(body)
        count = served.send_bytes if served.send_bytes is not None else len(body)
        self.send_response(served.status)
        self.send_header("Content-Type", "application/octet-stream")
        if not served.omit_content_length:
            self.send_header("Content-Length", str(declared))
        self.end_headers()
        try:
            self.wfile.write(body[:count])
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):     # pragma: no cover
            pass


@contextmanager
def loopback_server(routes: dict[str, Served]) -> Iterator[str]:
    """A real HTTP server on 127.0.0.1. Yields its base URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.routes = routes                                  # type: ignore
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# =====================================================================
# 2. A lying transport, for the one check a real client hides
# =====================================================================


class LyingStream:
    """Declares one length and yields another, without complaining."""

    def __init__(self, body: bytes, declared: int | None, *,
                 status: int = 200, fail_after: int | None = None) -> None:
        self._body = body
        self._offset = 0
        self._fail_after = fail_after
        self.status = status
        self.content_length = declared

    def read(self, size: int) -> bytes:
        if self._fail_after is not None and self._offset >= self._fail_after:
            raise ConnectionResetError("the peer went away mid-body")
        block = self._body[self._offset:self._offset + size]
        self._offset += len(block)
        return block


def lying_fetcher(body: bytes, declared: int | None, *, status: int = 200,
                  fail_after: int | None = None):
    @contextmanager
    def _open(url: RedactedUrl) -> Iterator[LyingStream]:
        yield LyingStream(body, declared, status=status,
                          fail_after=fail_after)
    return _open


# =====================================================================
# 3. GLBs, built here so a corrupt one can be described exactly
# =====================================================================


def _pad(raw: bytes, filler: bytes) -> bytes:
    remainder = len(raw) % 4
    return raw if not remainder else raw + filler * (4 - remainder)


def assemble_glb(document: dict, binary: bytes, *, magic: int = 0x46546C67,
                 version: int = 2, declared_length: int | None = None,
                 trailing: bytes = b"",
                 json_payload: bytes | None = None) -> bytes:
    """A GLB from parts, with every header field overridable.

    The overrides are what make a *specific* corruption describable — a
    wrong magic, a glTF 1.0 file, a header that claims more bytes than
    the file holds — instead of a random byte flip that could be
    anything.
    """
    body = json_payload if json_payload is not None else \
        json.dumps(document, separators=(",", ":")).encode("utf-8")
    json_chunk = _pad(body, b" ")
    bin_chunk = _pad(binary, b"\0") if binary else b""
    chunks = struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
    if bin_chunk:
        chunks += struct.pack("<II", len(bin_chunk), 0x004E4942) + bin_chunk
    total = 12 + len(chunks)
    header = struct.pack("<III", magic, version,
                         total if declared_length is None else declared_length)
    return header + chunks + trailing


def box_mesh(scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        dtype=np.float32) * scale
    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], dtype=np.uint32)
    return verts, faces


def build_glb(*, scale: float = 1.0, generator: str = "af-c1-vault-tests",
              extra_primitive_mode: int | None = None,
              embedded_image: bool = False,
              external_image: bool = False, **overrides: Any) -> bytes:
    """A small, valid, watertight GLB — plus whatever defect is asked for."""
    verts, faces = box_mesh(scale)
    position = verts.tobytes()
    indices = faces.astype("<u4").tobytes()
    binary = position + indices
    views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(position)},
        {"buffer": 0, "byteOffset": len(position), "byteLength": len(indices)},
    ]
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": int(len(verts)),
         "type": "VEC3", "min": verts.min(axis=0).tolist(),
         "max": verts.max(axis=0).tolist()},
        {"bufferView": 1, "componentType": 5125,
         "count": int(faces.size), "type": "SCALAR"},
    ]
    primitives = [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]
    if extra_primitive_mode is not None:
        primitives.append({"attributes": {"POSITION": 0}, "indices": 1,
                           "mode": int(extra_primitive_mode)})
    document: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": generator},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "candidate"}],
        "meshes": [{"name": "candidate_mesh", "primitives": primitives}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    if embedded_image:
        pixel = b"\x89PNG\r\n\x1a\n" + b"\0" * 24
        offset = len(binary)
        binary = binary + pixel
        document["bufferViews"].append(
            {"buffer": 0, "byteOffset": offset, "byteLength": len(pixel)})
        document["buffers"][0]["byteLength"] = len(binary)
        document["images"] = [{"bufferView": len(views),
                               "mimeType": "image/png"}]
        document["materials"] = [{"name": "candidate_material"}]
    if external_image:
        document.setdefault("images", []).append({"uri": "base_color.png"})
        document.setdefault("materials", [{"name": "candidate_material"}])
    return assemble_glb(document, binary, **overrides)


# =====================================================================
# 4. Drivers
# =====================================================================


@dataclass
class RecordingDriver:
    """Two free methods and nothing else. NO submit method exists.

    That absence is the point: if the vault can vault a candidate
    through an object that has no way to spend, then no vault code path
    can spend.
    """

    snapshots: list[RemoteTaskSnapshot]
    plans: list[Sequence[DownloadItem]]
    provider_name: str = "loopback-fixture"
    retrieve_calls: list[str] = field(default_factory=list)
    plan_calls: list[str] = field(default_factory=list)
    #: Appended to by the caller's fetcher, so a test can assert that
    #: the retrieve happened BEFORE the first byte was fetched.
    events: list[str] = field(default_factory=list)

    def retrieve(self, remote_task_id: str) -> RemoteTaskSnapshot:
        self.retrieve_calls.append(remote_task_id)
        self.events.append("retrieve")
        index = min(len(self.retrieve_calls) - 1, len(self.snapshots) - 1)
        return self.snapshots[index]

    def download_plan(self, snapshot: RemoteTaskSnapshot
                      ) -> tuple[DownloadItem, ...]:
        self.plan_calls.append(snapshot.remote_task_id)
        self.events.append("download_plan")
        index = min(len(self.plan_calls) - 1, len(self.plans) - 1)
        return tuple(self.plans[index])


class TripwireDriver(RecordingDriver):
    """Everything ``RecordingDriver`` does, plus a submit that screams.

    A driver with no submit proves the vault does not *need* one. This
    one proves it does not *reach* for one when things go wrong, which
    is the case that matters: the duplicate-payment defect is born in a
    failure path, not a happy one.
    """

    submitted: int = 0

    def submit(self, plan: Any) -> Any:
        raise AssertionError(
            "the vault called submit(). This is the one thing wave C1 "
            "exists to make impossible: a download failure reaching a paid "
            "call")


def snapshot(task_id: str = "task-abc", *, expires_ms: int | None = None,
             state: RemoteState = RemoteState.SUCCEEDED_REMOTE,
             **kwargs: Any) -> RemoteTaskSnapshot:
    return RemoteTaskSnapshot(remote_task_id=task_id, state=state,
                              expires_ms=expires_ms, raw_status="SUCCEEDED",
                              **kwargs)


def item(base_url: str, route: str, *, name: str, kind: str,
         expected_sha256: str | None = None,
         expected_bytes: int | None = None,
         query: str = "?sig=deadbeef&expires=99") -> DownloadItem:
    """A download item whose URL carries a signature, like a real one."""
    return DownloadItem(name=name, kind=kind,
                        url=RedactedUrl(f"{base_url}{route}{query}"),
                        expected_sha256=expected_sha256,
                        expected_bytes=expected_bytes)
