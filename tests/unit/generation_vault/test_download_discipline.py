"""The download discipline, step by step, against a real loopback server.

Each test below is named for the step of the discipline it proves. The
ones that matter most are the failures: a downloader that only works
when the network works is a downloader nobody has tested.
"""

from __future__ import annotations

import hashlib
import threading
import time

import pytest

from factory.generation import vault as V

from . import support
from .support import Served, item, loopback_server


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------
# The happy path: mesh + PBR textures + thumbnails
# ---------------------------------------------------------------------


def test_a_full_artifact_set_downloads_and_promotes(layout, fetcher,
                                                    mesh_glb):
    textures = {name: (f"px-{name}".encode() * 40)
                for name in ("base_color", "metallic", "normal",
                             "roughness", "emission")}
    thumbs = {view: (f"thumb-{view}".encode() * 30)
              for view in ("front", "right", "back", "left")}
    routes = {"/model.glb": Served(mesh_glb)}
    routes.update({f"/{n}.png": Served(b) for n, b in textures.items()})
    routes.update({f"/t_{v}.png": Served(b) for v, b in thumbs.items()})

    with loopback_server(routes) as base:
        items = [item(base, "/model.glb", name="model.glb", kind="mesh",
                      expected_sha256=_sha(mesh_glb))]
        items += [item(base, f"/{n}.png", name=f"{n}.png", kind="pbr",
                       expected_sha256=_sha(b))
                  for n, b in textures.items()]
        items += [item(base, f"/t_{v}.png", name=f"{v}.png", kind="thumbnail",
                       expected_sha256=_sha(b))
                  for v, b in thumbs.items()]
        outcomes = V.download_all(items, layout, fetcher=fetcher)

    assert all(o.ok and o.promoted for o in outcomes), \
        [o.to_dict() for o in outcomes if not o.ok]

    # The layout in the brief, on disk, exactly.
    assert (layout.vault_dir / "model.glb").read_bytes() == mesh_glb
    for name, body in textures.items():
        assert (layout.vault_dir / "textures" / f"{name}.png"
                ).read_bytes() == body
    for view, body in thumbs.items():
        assert (layout.vault_dir / "thumbnails" / f"{view}.png"
                ).read_bytes() == body


def test_a_signed_url_never_reaches_an_outcome(layout, fetcher, mesh_glb):
    """The recorded shape is host + path digest. Never the signature."""
    with loopback_server({"/model.glb": Served(mesh_glb)}) as base:
        one = item(base, "/model.glb", name="model.glb", kind="mesh",
                   query="?sig=SUPER-SECRET-SIGNATURE&expires=1")
        outcome = V.download_item(one, layout, fetcher=fetcher)

    assert outcome.ok
    assert set(outcome.source_url) == {"host", "path_sha256", "query_present"}
    assert outcome.source_url["query_present"] is True
    assert "SUPER-SECRET-SIGNATURE" not in repr(outcome)
    assert "SUPER-SECRET-SIGNATURE" not in str(outcome.to_dict())


# ---------------------------------------------------------------------
# Step 1 + 5: the .part is staged outside the vault, and only a
# COMPLETE artifact ever appears under its real name
# ---------------------------------------------------------------------


def test_the_part_file_is_staged_outside_the_vault_directory(layout, fetcher,
                                                             mesh_glb):
    one = item("http://127.0.0.1:1", "/model.glb", name="model.glb",
               kind="mesh")
    part = layout.part_path(one)
    assert layout.vault_dir not in part.parents
    assert part.name.endswith(".part")
    # Same filesystem, so the promote is a rename and never a copy.
    assert part.parts[:len(layout.root.parts)] == layout.root.parts


def test_a_failed_download_promotes_nothing_and_keeps_the_part(layout,
                                                               fetcher):
    body = b"these are not the bytes you asked for" * 10
    with loopback_server({"/model.glb": Served(body)}) as base:
        one = item(base, "/model.glb", name="model.glb", kind="mesh",
                   expected_sha256=_sha(b"the bytes we asked for"))
        outcome = V.download_item(one, layout, fetcher=fetcher)

    assert outcome.ok is False
    assert outcome.promoted is False
    assert "sha256 mismatch" in outcome.reasons[0]
    # Nothing under the real name...
    assert not (layout.vault_dir / "model.glb").exists()
    # ...and the wrong bytes are KEPT, because they are the only record
    # of what the server actually served.
    assert outcome.evidence_part == "model.glb.part"
    kept = layout.incoming_dir / outcome.evidence_part
    assert kept.read_bytes() == body


def test_no_part_file_survives_a_successful_promote(layout, fetcher,
                                                    mesh_glb):
    with loopback_server({"/model.glb": Served(mesh_glb)}) as base:
        one = item(base, "/model.glb", name="model.glb", kind="mesh")
        outcome = V.download_item(one, layout, fetcher=fetcher)

    assert outcome.ok
    assert not layout.part_path(one).exists()
    assert list(layout.vault_dir.rglob("*.part")) == []


# ---------------------------------------------------------------------
# Step 2: Content-Length
# ---------------------------------------------------------------------


def test_a_truncated_stream_is_a_failure_not_a_smaller_file(layout, fetcher):
    """A real server that declares a length and then dies mid-body."""
    body = b"A" * 200_000
    served = Served(body, send_bytes=40_000)
    with loopback_server({"/model.glb": served}) as base:
        one = item(base, "/model.glb", name="model.glb", kind="mesh")
        outcome = V.download_item(one, layout, fetcher=fetcher)

    assert outcome.ok is False
    assert outcome.promoted is False
    assert not (layout.vault_dir / "model.glb").exists()
    joined = " ".join(outcome.reasons)
    assert "short read" in joined or "stream failed" in joined, joined
    assert outcome.bytes_written < len(body)


def test_our_own_content_length_check_is_not_dead_code(layout):
    """A lying transport, because a real client hides this from us.

    ``http.client`` enforces the declared length itself and raises
    ``IncompleteRead``, so the check in :func:`download_item` would
    never be reached through a real socket — and an unreached check is
    indistinguishable from a missing one. A transport that declares 400
    bytes and calmly returns 120 is the only way to prove ours fires.
    """
    body = b"B" * 120
    one = item("http://127.0.0.1:1", "/model.glb", name="model.glb",
               kind="mesh")
    outcome = V.download_item(
        one, layout, fetcher=support.lying_fetcher(body, declared=400))

    assert outcome.ok is False
    assert "short read" in outcome.reasons[0]
    assert "declared Content-Length 400" in outcome.reasons[0]
    assert outcome.bytes_written == 120
    assert not (layout.vault_dir / "model.glb").exists()


def test_a_missing_content_length_is_not_an_error(layout, fetcher, mesh_glb):
    """Absence of a header is UNKNOWN, not a failure. The sha still rules."""
    served = Served(mesh_glb, omit_content_length=True)
    with loopback_server({"/model.glb": served}) as base:
        one = item(base, "/model.glb", name="model.glb", kind="mesh",
                   expected_sha256=_sha(mesh_glb))
        outcome = V.download_item(one, layout, fetcher=fetcher)

    assert outcome.ok, outcome.reasons
    assert outcome.content_length is None
    assert outcome.sha256 == _sha(mesh_glb)


def test_a_declared_byte_count_is_checked_too(layout, fetcher, mesh_glb):
    with loopback_server({"/model.glb": Served(mesh_glb)}) as base:
        one = item(base, "/model.glb", name="model.glb", kind="mesh",
                   expected_bytes=len(mesh_glb) + 1)
        outcome = V.download_item(one, layout, fetcher=fetcher)

    assert outcome.ok is False
    assert "byte count mismatch" in outcome.reasons[0]


# ---------------------------------------------------------------------
# Step 3: the hash describes the bytes that were written
# ---------------------------------------------------------------------


def test_the_hash_is_computed_while_streaming(layout, fetcher, mesh_glb):
    with loopback_server({"/model.glb": Served(mesh_glb)}) as base:
        one = item(base, "/model.glb", name="model.glb", kind="mesh")
        outcome = V.download_item(one, layout, fetcher=fetcher,
                                  chunk_size=97)

    assert outcome.sha256 == _sha(mesh_glb)
    assert outcome.bytes_written == len(mesh_glb)
    assert _sha((layout.vault_dir / "model.glb").read_bytes()) \
        == outcome.sha256


# ---------------------------------------------------------------------
# HTTP status
# ---------------------------------------------------------------------


def test_a_non_2xx_response_writes_nothing(layout, fetcher):
    with loopback_server({}) as base:
        one = item(base, "/missing.glb", name="model.glb", kind="mesh")
        outcome = V.download_item(one, layout, fetcher=fetcher)

    assert outcome.ok is False
    assert outcome.bytes_written == 0
    assert not layout.part_path(one).exists()
    assert not (layout.vault_dir / "model.glb").exists()
    # MEASURED: urllib raises HTTPError for a 4xx/5xx, so a real socket
    # reaches the transport branch and not the status branch. That is
    # why the next test exists.
    assert "the fetch failed" in outcome.reasons[0]


def test_a_transport_that_reports_a_5xx_body_writes_nothing_either(layout):
    """A transport that hands back an error page as a normal body.

    A caching proxy or a future non-``urllib`` transport can do exactly
    this: 503 with a plausible body and a Content-Length that matches.
    Without the status check the vault would promote an HTML error page
    under the name ``model.glb``.
    """
    body = b"<html>service unavailable</html>"
    one = item("http://127.0.0.1:1", "/model.glb", name="model.glb",
               kind="mesh")
    outcome = V.download_item(
        one, layout,
        fetcher=support.lying_fetcher(body, declared=len(body), status=503))

    assert outcome.ok is False
    assert "HTTP 503" in outcome.reasons[0]
    assert outcome.bytes_written == 0
    assert not (layout.vault_dir / "model.glb").exists()


# ---------------------------------------------------------------------
# Local disk failure
# ---------------------------------------------------------------------


def test_a_disk_write_failure_is_local_and_leaves_no_real_name(layout,
                                                               fetcher,
                                                               mesh_glb):
    """A directory sitting where the .part must go. No injection needed."""
    one = item("http://127.0.0.1:1", "/model.glb", name="model.glb",
               kind="mesh")
    part = layout.part_path(one)
    part.mkdir(parents=True)

    with loopback_server({"/model.glb": Served(mesh_glb)}) as base:
        blocked = item(base, "/model.glb", name="model.glb", kind="mesh")
        outcome = V.download_item(blocked, layout, fetcher=fetcher)

    assert outcome.ok is False
    assert outcome.local_failure is True
    assert "could not open the staging file" in outcome.reasons[0]
    assert not (layout.vault_dir / "model.glb").exists()


def test_a_mid_write_disk_failure_keeps_nothing_under_a_real_name(layout,
                                                                  mesh_glb,
                                                                  monkeypatch):
    one = item("http://127.0.0.1:1", "/model.glb", name="model.glb",
               kind="mesh")

    real_open = open
    state = {"handle": None}

    class _FailingHandle:
        def __init__(self, inner):
            self._inner = inner
            self._written = 0

        def write(self, block):
            self._written += len(block)
            if self._written > 4096:
                raise OSError(28, "No space left on device")
            return self._inner.write(block)

        def close(self):
            self._inner.close()

    def _open(path, mode="r", *args, **kwargs):
        handle = real_open(path, mode, *args, **kwargs)
        if str(path).endswith(".part"):
            wrapped = _FailingHandle(handle)
            state["handle"] = wrapped
            return wrapped
        return handle

    monkeypatch.setattr("builtins.open", _open)
    outcome = V.download_item(
        one, layout,
        fetcher=support.lying_fetcher(b"C" * 200_000, declared=200_000),
        chunk_size=1024)

    assert outcome.ok is False
    assert outcome.local_failure is True
    assert "No space left on device" in outcome.reasons[0]
    assert not (layout.vault_dir / "model.glb").exists()
    # The partial bytes are kept as a .part -- named so that nothing
    # downstream can mistake them for an artifact.
    assert outcome.evidence_part == "model.glb.part"


# ---------------------------------------------------------------------
# Atomicity under a concurrent reader
# ---------------------------------------------------------------------


def watch_destination(destination, stop):
    """Poll a path hard, recording every read that SUCCEEDED and every
    error that did not. Returns (contents, errors)."""
    contents: list[str] = []
    errors: list[str] = []

    def _watch():
        while not stop.is_set():
            try:
                if destination.exists():
                    contents.append(_sha(destination.read_bytes()))
            except OSError as exc:
                errors.append(f"{type(exc).__name__}:{exc.errno}")
            time.sleep(0)

    return _watch, contents, errors


def test_the_promote_is_atomic_under_a_concurrent_reader(layout, fetcher):
    """A reader watching the final name never sees a PARTIAL file.

    It polls hard while a two-megabyte download runs and, every time the
    file exists, reads it whole. If the promote were a copy, the reader
    would eventually catch a short read; because it is an
    ``os.replace``, the directory entry appears only when the bytes are
    already complete.

    MEASURED, and stated rather than smoothed over: on Windows a reader
    that opens the destination at the exact instant of the replace can
    get a **sharing violation** — the open fails outright. That is a
    different and much weaker failure than a short read: the reader
    learns it could not read, instead of being handed half a mesh and
    believing it. So the assertion is that every read which *succeeded*
    returned the complete file, and a transient open failure is counted
    and reported rather than asserted away.
    """
    body = bytes(range(256)) * 8192            # 2 MiB, self-describing
    expected = _sha(body)
    destination = layout.vault_dir / "model.glb"
    layout.vault_dir.mkdir(parents=True, exist_ok=True)

    stop = threading.Event()
    target, contents, errors = watch_destination(destination, stop)
    watcher = threading.Thread(target=target, daemon=True)
    watcher.start()
    try:
        with loopback_server({"/model.glb": Served(body)}) as base:
            one = item(base, "/model.glb", name="model.glb", kind="mesh")
            outcome = V.download_item(one, layout, fetcher=fetcher,
                                      chunk_size=4096)
    finally:
        # Give the watcher a chance to observe the promoted file.
        time.sleep(0.05)
        stop.set()
        watcher.join(timeout=5)

    assert outcome.ok and outcome.promoted
    assert contents, "the watcher never read the file; the test proves nothing"
    assert set(contents) == {expected}, (
        f"a reader saw {len(set(contents))} distinct contents under the "
        f"final name; a partial artifact was visible")
    # Errors are permitted, but ONLY as failures to open. A reader that
    # got bytes got all of them.
    assert all(e.startswith(("PermissionError", "FileNotFoundError",
                             "OSError"))
               for e in errors), errors


# ---------------------------------------------------------------------
# Re-download
# ---------------------------------------------------------------------


def test_re_download_after_a_failure_succeeds_and_leaves_one_file(layout,
                                                                  fetcher,
                                                                  mesh_glb):
    """Retrying is free and may happen any number of times."""
    wrong = b"not the mesh" * 100
    served = Served(wrong)
    with loopback_server({"/model.glb": served}) as base:
        one = item(base, "/model.glb", name="model.glb", kind="mesh",
                   expected_sha256=_sha(mesh_glb))
        first = V.download_item(one, layout, fetcher=fetcher)
        assert first.ok is False

        for _ in range(4):
            again = V.download_item(one, layout, fetcher=fetcher)
            assert again.ok is False

        served.body = mesh_glb
        served.declared_length = None
        final = V.download_item(one, layout, fetcher=fetcher)

    assert final.ok and final.promoted
    assert (layout.vault_dir / "model.glb").read_bytes() == mesh_glb
    assert served.hits == 6
    # The stale .part was consumed by the promote, not left behind.
    assert not layout.part_path(one).exists()
