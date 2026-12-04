"""AF-C1 — the vault: where the vendor's ``SUCCEEDED`` becomes *we have it*.

A hosted generator keeps what it made for a **fixed retention window**
and serves it from **signed URLs that expire**. So the moment the vendor
reports success is not the end of a generation; it is the start of a
race, and it is a race we get to run exactly once for free. This module
runs it and then proves it won.

``SUCCEEDED_REMOTE`` means the vendor has a mesh. ``VAULTED`` means
**we** do: every declared artifact on our disk, hashed, atomically
promoted under its real name, with a checksum manifest and a provenance
record beside it. Those are two different states in
:class:`~factory.generation.remote_contract.RemoteState` and the whole
reason they are two is that a pipeline which conflates them owns
nothing.

THE DOWNLOAD DISCIPLINE, AND WHY EVERY STEP IS THERE
-----------------------------------------------------

For every artifact, in this order, with no shortcuts:

1. **Stream to** ``<name>.part`` **in a temp directory on the same
   filesystem as the vault**, so that step 5 is a rename and not a
   copy. A copy has a window in which a reader sees half a mesh under
   its real name.
2. **Verify ``Content-Length``** when the response carries one. A short
   read is a *failure*, never a smaller file. This is the one defect
   that would otherwise be completely silent: a GLB truncated at a
   chunk boundary can still parse.
3. **Hash while streaming**, so nothing is ever read twice and the hash
   describes the bytes that were actually written.
4. **On an ``expected_sha256`` mismatch: fail, KEEP the ``.part`` as
   evidence, do not promote.** The wrong bytes are the only record of
   what went wrong.
5. **``os.replace()`` into the vault.** Only now does the file exist
   under its real name. On every platform this repo runs on, that is an
   atomic directory-entry swap.
6. Write ``checksums.json``, then ``provenance.json``, then declare
   ``VAULTED``.

**A ``.part`` file is never a vaulted artifact.** Nothing downstream may
ever see a partially written mesh under its final name, and the part
files do not even live inside the vault directory — they live in a
sibling ``.incoming`` tree, so a reader walking the vault cannot trip
over one.

RE-DOWNLOAD IS FREE, AND CANNOT REACH THE SUBMIT PATH
------------------------------------------------------

Remote success with an incomplete local copy is
``SUCCEEDED_DOWNLOAD_PENDING``, which **self-loops**: retrying costs
nothing and may happen any number of times. So the dangerous shape here
is not a failed download, it is a retry helper that some future change
points at a POST.

This module therefore has **no retry helper at all**. Retrying is the
caller calling :func:`vault_candidate` again. And the driver it works
through is narrowed to two free methods by :class:`RetrieveOnly` before
anything else happens, so the paid method is not on the object this
code holds. Both properties are asserted statically by this lane's
tests: the module source contains no reference to a submit attribute,
and it defines no function whose name suggests a retry loop.

WHY IT ALWAYS RE-RETRIEVES FIRST
---------------------------------

The vendor documentation does not state whether re-fetching a task
mints fresh asset URLs (recorded as AMBIGUITY 1 in
``docs/afgen/C1-API-EVIDENCE.md``). Re-fetching immediately before
downloading is the behaviour that is correct under **either** answer:
if it mints fresh URLs we get the freshest ones, and if it does not we
have lost nothing but a free GET.

If the snapshot's ``expires_ms`` is already in the past the slot goes to
``ASSETS_EXPIRED`` — a **refusal**, not a retry. Recovering from there
means generating again, which costs new credits, and that is Gary's
decision and not a machine's.

This module names no vendor, knows no endpoint, and reads no vendor
field. It consumes :class:`~factory.generation.remote_contract.\
DownloadItem` values from the frozen driver protocol and writes files.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import struct
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Protocol, Sequence

from factory.generation import netguard
from factory.generation.provenance import (
    PROVENANCE_FILENAME,
    ProvenanceRecord,
    write_provenance,
)
from factory.generation.remote_contract import (
    DownloadItem,
    RedactedUrl,
    RemoteState,
    RemoteTaskSnapshot,
    check_transition,
)

VAULT_VERSION = "afgen-vault-0.1.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Where a vault lives, relative to the repo root. ``builds/`` is
#: gitignored and that is correct: these are large binaries that must
#: never enter git.
VAULT_ROOT_RELATIVE = "builds/_vault"

#: The subdirectory of the vault root that holds generated candidates.
GENERATION_DIR = "generation"

#: Part files live OUTSIDE the vault directory, in a sibling tree, so a
#: reader walking a vault dir can never see one.
INCOMING_DIR = ".incoming"

CHECKSUMS_FILENAME = "checksums.json"
GLB_VALIDATION_FILENAME = "glb_validation.json"

#: The canonical stem of the primary artifact. The layout in the lane
#: brief names it ``model.glb``; the suffix comes from the item so a
#: second mesh format lands as ``model.fbx`` rather than colliding.
MESH_STEM = "model"

#: Where each artifact kind lands inside the vault directory.
KIND_SUBDIR: Mapping[str, str] = {
    "mesh": "",
    "texture": "textures",
    "pbr": "textures",
    "thumbnail": "thumbnails",
    "metadata": "",
}

_CHUNK = 1 << 16

#: A vendor-supplied artifact name is UNTRUSTED INPUT. A name carrying a
#: separator, a drive letter or ``..`` writes outside the vault, and it
#: would do so through a perfectly ordinary-looking ``os.replace``.
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

#: The same rule for a path segment we take from the vendor: the task id.
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_GLB_MAGIC = 0x46546C67
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942

#: The Blender-free GLB reader, reused rather than reimplemented. It is
#: a hash-bound input in this lane's manifest.
CANDIDATE_RENDER_RELATIVE = "blender_scripts/authoring/afgen_candidate_render.py"

__all__ = [
    "VAULT_VERSION",
    "VAULT_ROOT_RELATIVE",
    "KIND_SUBDIR",
    "VaultError",
    "VaultRefused",
    "UnsafeArtifactName",
    "VaultLayout",
    "ResponseStream",
    "Fetcher",
    "http_fetcher",
    "DownloadOutcome",
    "download_item",
    "download_all",
    "RetrieveOnly",
    "glb_header_facts",
    "validate_glb",
    "write_checksums",
    "verify_vault",
    "artifacts_block",
    "VaultOutcome",
    "vault_candidate",
    "default_vault_root",
]


class VaultError(RuntimeError):
    """Something about a vault operation does not hold."""


class VaultRefused(VaultError):
    """A refusal, carrying every reason at once. NOT a failure."""

    def __init__(self, reasons: Any) -> None:
        if isinstance(reasons, str):
            reasons = [reasons]
        self.reasons: tuple[str, ...] = tuple(str(r) for r in reasons)
        if not self.reasons:
            raise ValueError("a vault refusal must carry a reason")
        super().__init__("; ".join(self.reasons))


class UnsafeArtifactName(VaultRefused):
    """A vendor-supplied name that would write outside the vault."""


def default_vault_root(repo_root: Path | str | None = None) -> Path:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    return root / VAULT_ROOT_RELATIVE


# ---------------------------------------------------------------------
# 1. Layout
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class VaultLayout:
    """Where one candidate's artifacts live.

    ::

        <root>/generation/<provider>/<task_id>/
            model.glb
            textures/<name>.<ext>
            thumbnails/<view>.png
            provenance.json
            checksums.json

    The vault directory is **immutable once complete**, the same rule
    that governs ``builds/<id>/<ts>-<hash8>/``. Complete means
    ``provenance.json`` exists — the last file written, on purpose, so
    that its presence is a truthful completion marker rather than a
    hopeful one.
    """

    root: Path
    provider: str
    task_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "root", Path(self.root))
        for name in ("provider", "task_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or \
                    not _SAFE_SEGMENT_RE.match(value):
                raise UnsafeArtifactName(
                    f"vault.{name}: {value!r} is not a safe path segment. "
                    f"A task id comes from the vendor and is untrusted "
                    f"input; it must match {_SAFE_SEGMENT_RE.pattern}")

    @property
    def vault_dir(self) -> Path:
        return self.root / GENERATION_DIR / self.provider / self.task_id

    @property
    def incoming_dir(self) -> Path:
        """Part files. Same filesystem as the vault so promote is a
        rename; outside the vault so a reader never sees one."""
        return (self.root / GENERATION_DIR / INCOMING_DIR / self.provider
                / self.task_id)

    @property
    def provenance_path(self) -> Path:
        return self.vault_dir / PROVENANCE_FILENAME

    @property
    def checksums_path(self) -> Path:
        return self.vault_dir / CHECKSUMS_FILENAME

    def is_complete(self) -> bool:
        return self.provenance_path.is_file()

    def relative_destination(self, item: DownloadItem) -> str:
        """Where *item* lands, relative to the vault dir, POSIX-style."""
        name = getattr(item, "name", None)
        if not isinstance(name, str) or not _SAFE_NAME_RE.match(name):
            raise UnsafeArtifactName(
                f"artifact name {name!r} is not safe to join onto a path. "
                f"A vendor-supplied name must match {_SAFE_NAME_RE.pattern}; "
                f"a name carrying a separator or '..' would promote a file "
                f"outside the vault")
        kind = getattr(item, "kind", None)
        if kind not in KIND_SUBDIR:
            raise VaultRefused(
                f"artifact {name!r} has kind {kind!r}; the vault places "
                f"only {sorted(KIND_SUBDIR)} and refuses to invent a "
                f"location for a kind it does not know")
        if kind == "mesh":
            suffix = Path(name).suffix or ".glb"
            leaf = f"{MESH_STEM}{suffix}"
        else:
            leaf = name
        subdir = KIND_SUBDIR[kind]
        return f"{subdir}/{leaf}" if subdir else leaf

    def destination(self, item: DownloadItem) -> Path:
        return self.vault_dir / self.relative_destination(item)

    def part_path(self, item: DownloadItem) -> Path:
        relative = self.relative_destination(item)
        return self.incoming_dir / (relative + ".part")

    def to_dict(self) -> dict:
        return {
            "root": self.root.as_posix(),
            "provider": self.provider,
            "task_id": self.task_id,
            # POSIX separators everywhere a path is RECORDED. A record
            # written on Windows is read on Linux by the next tool along,
            # and a backslash there is a path that does not exist.
            "vault_dir": self.vault_dir.as_posix(),
            "incoming_dir": self.incoming_dir.as_posix(),
            "complete": self.is_complete(),
        }


def _assert_unique_destinations(layout: VaultLayout,
                                items: Sequence[DownloadItem]) -> None:
    seen: dict[str, str] = {}
    clashes: list[str] = []
    for item in items:
        relative = layout.relative_destination(item)
        if relative in seen:
            clashes.append(
                f"{item.name!r} and {seen[relative]!r} both land at "
                f"{relative!r}; one would silently overwrite the other")
        seen[relative] = item.name
    if clashes:
        raise VaultRefused(clashes)


# ---------------------------------------------------------------------
# 2. The transport seam
# ---------------------------------------------------------------------


class ResponseStream(Protocol):
    """The minimum a download needs from a response."""

    status: int
    content_length: int | None

    def read(self, size: int) -> bytes:
        ...


#: A fetcher opens a :class:`ResponseStream` for one redacted URL, as a
#: context manager. Injectable so a test can describe a truncating
#: server, a wrong-length server or a server that dies mid-body without
#: needing one to exist.
Fetcher = Callable[[RedactedUrl], Any]


class _UrllibStream:
    __slots__ = ("_response", "status", "content_length")

    def __init__(self, response: Any) -> None:
        self._response = response
        self.status = int(getattr(response, "status", 0) or 0)
        raw_length = response.headers.get("Content-Length")
        try:
            self.content_length = int(raw_length) \
                if raw_length is not None else None
        except (TypeError, ValueError):
            self.content_length = None

    def read(self, size: int) -> bytes:
        return self._response.read(size)


def http_fetcher(*, timeout: float = 60.0,
                 allowed_hosts: Sequence[str] = ()) -> Fetcher:
    """The real transport, guarded.

    :func:`~factory.generation.netguard.assert_egress_allowed` is called
    immediately before the socket is opened, never at import time. In a
    worker worktree, under pytest, or inside an assistant session it
    refuses everything except loopback — which is exactly why this
    lane's tests can drive the *real* fetcher against a mock server on
    ``127.0.0.1`` instead of a stand-in that proves less.
    """
    import urllib.request

    @contextmanager
    def _open(url: RedactedUrl) -> Iterator[ResponseStream]:
        if not isinstance(url, RedactedUrl):
            raise VaultRefused(
                f"a download URL must arrive as a RedactedUrl, not "
                f"{type(url).__name__}; a bare string is a credential that "
                f"nothing stops from being logged")
        netguard.assert_egress_allowed(url.host, allowed_hosts=allowed_hosts)
        # `.reveal()` on the URL is legal exactly here, at the point the
        # request is made. It is never assigned to anything that could
        # outlive this call.
        response = urllib.request.urlopen(url.reveal(), timeout=timeout)
        try:
            yield _UrllibStream(response)
        finally:
            response.close()

    return _open


# ---------------------------------------------------------------------
# 3. One artifact, downloaded properly
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class DownloadOutcome:
    """What happened to one artifact. Never a bare boolean."""

    name: str
    kind: str
    relative_path: str
    ok: bool
    promoted: bool
    sha256: str | None
    bytes_written: int
    content_length: int | None
    expected_sha256: str | None
    expected_bytes: int | None
    source_url: Mapping[str, Any]
    reasons: tuple[str, ...] = ()
    #: A failure of OUR disk, not of the network. Retrying a local
    #: failure is not free in the way retrying a fetch is, and it is a
    #: different remote state.
    local_failure: bool = False
    #: The retained ``.part``, relative to the incoming dir. Kept on
    #: purpose: wrong bytes are the only evidence of what went wrong.
    evidence_part: str | None = None

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind,
            "relative_path": self.relative_path,
            "ok": self.ok,
            "promoted": self.promoted,
            "sha256": self.sha256,
            "bytes_written": self.bytes_written,
            "content_length": self.content_length,
            "expected_sha256": self.expected_sha256,
            "expected_bytes": self.expected_bytes,
            "source_url": dict(self.source_url),
            "reasons": list(self.reasons),
            "local_failure": self.local_failure,
            "evidence_part": self.evidence_part,
        }


def _failed(item: DownloadItem, layout: VaultLayout, relative: str, *,
            reasons: Sequence[str], sha: str | None = None,
            written: int = 0, content_length: int | None = None,
            local: bool = False, part: Path | None = None) -> DownloadOutcome:
    evidence = None
    if part is not None and part.exists():
        evidence = str(part.relative_to(layout.incoming_dir)
                       ).replace("\\", "/")
    return DownloadOutcome(
        name=item.name, kind=item.kind, relative_path=relative, ok=False,
        promoted=False, sha256=sha, bytes_written=written,
        content_length=content_length,
        expected_sha256=item.expected_sha256,
        expected_bytes=item.expected_bytes,
        source_url=item.url.to_dict(), reasons=tuple(reasons),
        local_failure=local, evidence_part=evidence)


def download_item(item: DownloadItem, layout: VaultLayout, *,
                  fetcher: Fetcher,
                  chunk_size: int = _CHUNK) -> DownloadOutcome:
    """Fetch one artifact under the discipline in this module's docstring.

    Returns an outcome rather than raising for an expected failure: a
    caller downloading eight artifacts wants all eight verdicts, not the
    first exception. Genuine programming errors — an unsafe name, an
    unknown kind — still raise, because they are not outcomes.
    """
    relative = layout.relative_destination(item)
    destination = layout.destination(item)
    part = layout.part_path(item)

    try:
        part.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return _failed(item, layout, relative,
                       reasons=[f"could not create the staging directory "
                                f"{part.parent}: {exc}"], local=True)

    sha = hashlib.sha256()
    written = 0
    content_length: int | None = None

    try:
        with fetcher(item.url) as stream:
            status = int(getattr(stream, "status", 200) or 0)
            if not 200 <= status < 300:
                return _failed(item, layout, relative,
                               reasons=[f"the server answered HTTP {status}; "
                                        f"nothing was written"],
                               content_length=None)
            content_length = getattr(stream, "content_length", None)
            try:
                handle = open(part, "wb")
            except OSError as exc:
                return _failed(item, layout, relative,
                               reasons=[f"could not open the staging file "
                                        f"{part.name}: {exc}"],
                               content_length=content_length, local=True)
            try:
                while True:
                    try:
                        block = stream.read(chunk_size)
                    except Exception as exc:      # noqa: BLE001 - transport
                        return _failed(
                            item, layout, relative,
                            reasons=[f"the stream failed after {written} "
                                     f"bytes: {type(exc).__name__}: {exc}"],
                            sha=sha.hexdigest(), written=written,
                            content_length=content_length, part=part)
                    if not block:
                        break
                    try:
                        handle.write(block)
                    except OSError as exc:
                        return _failed(
                            item, layout, relative,
                            reasons=[f"writing to {part.name} failed after "
                                     f"{written} bytes: {exc}"],
                            sha=sha.hexdigest(), written=written,
                            content_length=content_length, local=True,
                            part=part)
                    sha.update(block)
                    written += len(block)
            finally:
                handle.close()
    except netguard.EgressRefused:
        raise
    except OSError as exc:
        return _failed(item, layout, relative,
                       reasons=[f"the fetch failed: {type(exc).__name__}: "
                                f"{exc}"], part=part)

    digest_hex = sha.hexdigest()

    # 2. Content-Length. A short read is a failure, never a smaller file.
    if content_length is not None and written != content_length:
        return _failed(
            item, layout, relative,
            reasons=[f"short read: the response declared "
                     f"Content-Length {content_length} and {written} bytes "
                     f"arrived. A truncated artifact can still parse, so "
                     f"this is refused rather than kept"],
            sha=digest_hex, written=written, content_length=content_length,
            part=part)

    if item.expected_bytes is not None and written != item.expected_bytes:
        return _failed(
            item, layout, relative,
            reasons=[f"byte count mismatch: expected "
                     f"{item.expected_bytes}, received {written}"],
            sha=digest_hex, written=written, content_length=content_length,
            part=part)

    # 4. Hash. On a mismatch the .part is KEPT: the wrong bytes are the
    #    only record of what the server actually served.
    if item.expected_sha256 is not None and digest_hex != item.expected_sha256:
        return _failed(
            item, layout, relative,
            reasons=[f"sha256 mismatch: expected {item.expected_sha256}, "
                     f"computed {digest_hex}. The .part is kept as evidence "
                     f"and nothing was promoted"],
            sha=digest_hex, written=written, content_length=content_length,
            part=part)

    # 5. Promote. Only now does the file exist under its real name.
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.replace(part, destination)
    except OSError as exc:
        return _failed(
            item, layout, relative,
            reasons=[f"promoting {part.name} to {relative} failed: {exc}. "
                     f"Nothing exists under the real name"],
            sha=digest_hex, written=written, content_length=content_length,
            local=True, part=part)

    return DownloadOutcome(
        name=item.name, kind=item.kind, relative_path=relative, ok=True,
        promoted=True, sha256=digest_hex, bytes_written=written,
        content_length=content_length,
        expected_sha256=item.expected_sha256,
        expected_bytes=item.expected_bytes,
        source_url=item.url.to_dict(), reasons=(), local_failure=False,
        evidence_part=None)


def download_all(items: Sequence[DownloadItem], layout: VaultLayout, *,
                 fetcher: Fetcher) -> tuple[DownloadOutcome, ...]:
    """Every artifact, every verdict. No short circuit on the first
    failure: a caller deciding whether to re-download wants to know how
    much is missing, not merely that something is."""
    _assert_unique_destinations(layout, items)
    return tuple(download_item(item, layout, fetcher=fetcher)
                 for item in items)


# ---------------------------------------------------------------------
# 4. The driver, narrowed to the free half
# ---------------------------------------------------------------------


class RetrieveOnly:
    """A driver with the paid method structurally absent.

    Everything the vault does is free — a GET to poll, a GET per
    artifact — so the vault never needs the one method that spends. It
    takes the two bound methods it uses and keeps nothing else, and it
    is what :func:`vault_candidate` immediately wraps its argument in.

    This is a *structural* guarantee about what this module holds, and
    it is honest about its own limit: Python has no way to make an
    object's method unreachable through ``__self__`` to somebody who
    goes looking. What it does guarantee is that no code path in this
    module names a submit method, that the object handed around here
    does not expose one, and that :func:`vault_candidate` works
    perfectly against a driver object that has no submit method at all.
    All three are asserted by this lane's tests.
    """

    __slots__ = ("_retrieve", "_download_plan", "provider_name", "calls")

    def __init__(self, driver: Any) -> None:
        for required in ("retrieve", "download_plan"):
            if not callable(getattr(driver, required, None)):
                raise VaultRefused(
                    f"the vault needs a driver with a callable {required}(); "
                    f"{type(driver).__name__} has none")
        self._retrieve = driver.retrieve
        self._download_plan = driver.download_plan
        self.provider_name = str(getattr(driver, "provider_name", "unknown"))
        self.calls: dict[str, int] = {"retrieve": 0, "download_plan": 0}

    def retrieve(self, remote_task_id: str) -> RemoteTaskSnapshot:
        self.calls["retrieve"] += 1
        return self._retrieve(remote_task_id)

    def download_plan(self, snapshot: RemoteTaskSnapshot
                      ) -> tuple[DownloadItem, ...]:
        self.calls["download_plan"] += 1
        return tuple(self._download_plan(snapshot))


# ---------------------------------------------------------------------
# 5. GLB validation
# ---------------------------------------------------------------------


_candidate_render_module: Any = None


def candidate_render(repo_root: Path | str | None = None) -> Any:
    """The Blender-free GLB reader, loaded BY PATH.

    ``afgen_candidate_render.py`` is not importable as a package member;
    it is a script under ``blender_scripts/authoring/``. It is a
    hash-bound input in this lane's manifest, so it is loaded where it
    lies and neither copied nor edited. Loading it by path rather than
    by ``sys.path`` insertion keeps the import surface of this module
    honest: nothing else in the repo becomes importable as a side
    effect.
    """
    global _candidate_render_module
    if _candidate_render_module is not None:
        return _candidate_render_module
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = root / CANDIDATE_RENDER_RELATIVE
    if not path.is_file():
        raise VaultRefused(
            f"the GLB reader is missing at {path}; the vault does not "
            f"carry its own copy on purpose")
    name = "afgen_candidate_render"
    existing = sys.modules.get(name)
    if existing is not None and getattr(existing, "__file__", None) and \
            Path(existing.__file__).resolve() == path.resolve():
        _candidate_render_module = existing
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    _candidate_render_module = module
    return module


def glb_header_facts(raw: bytes) -> dict:
    """Header and chunk structure, REPORTED rather than raised on.

    The shared reader refuses a malformed GLB, which is the right
    behaviour for a reader and the wrong behaviour for a validator: a
    validator has to say *what* was wrong, and a file that fails is kept
    as evidence rather than thrown. So the twelve-byte header and the
    chunk walk are read here, for reporting, and every question about
    geometry is delegated to the reader unchanged.
    """
    facts: dict[str, Any] = {
        "bytes": len(raw),
        "magic_ok": False,
        "gltf_version": None,
        "declared_length": None,
        "length_matches": None,
        "chunks": [],
        "json_chunk_parses": None,
        "reasons": [],
    }
    reasons: list[str] = facts["reasons"]
    if len(raw) < 12:
        reasons.append(f"not a GLB: {len(raw)} bytes is shorter than the "
                       f"12-byte header")
        return facts
    magic, version, declared = struct.unpack_from("<III", raw, 0)
    facts["magic_ok"] = magic == _GLB_MAGIC
    facts["gltf_version"] = int(version)
    facts["declared_length"] = int(declared)
    facts["length_matches"] = int(declared) == len(raw)
    if not facts["magic_ok"]:
        reasons.append(f"not a GLB: magic {magic:#010x}, expected "
                       f"{_GLB_MAGIC:#010x}")
    if version != 2:
        reasons.append(f"glTF version {version}; only glTF 2.0 is supported")
    if declared > len(raw):
        reasons.append(f"the header declares {declared} bytes and the file "
                       f"holds {len(raw)}: the file is truncated")
    elif declared < len(raw):
        reasons.append(f"the header declares {declared} bytes and the file "
                       f"holds {len(raw)}: {len(raw) - declared} trailing "
                       f"bytes are unaccounted for")

    offset = 12
    limit = min(int(declared), len(raw))
    document: Any = None
    while offset + 8 <= limit:
        chunk_length, chunk_type = struct.unpack_from("<II", raw, offset)
        payload = raw[offset + 8:offset + 8 + chunk_length]
        kind = {_CHUNK_JSON: "JSON", _CHUNK_BIN: "BIN"}.get(
            chunk_type, f"0x{chunk_type:08x}")
        complete = len(payload) == chunk_length
        facts["chunks"].append({"type": kind, "declared_bytes":
                                int(chunk_length), "present_bytes":
                                len(payload), "complete": complete})
        if not complete:
            reasons.append(f"truncated {kind} chunk: declared "
                           f"{chunk_length} bytes, {len(payload)} present")
            break
        if chunk_type == _CHUNK_JSON and document is None:
            try:
                document = json.loads(payload.decode("utf-8"))
                facts["json_chunk_parses"] = True
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                facts["json_chunk_parses"] = False
                reasons.append(f"the JSON chunk does not parse: {exc}")
        offset += 8 + chunk_length
    if not any(c["type"] == "JSON" for c in facts["chunks"]):
        reasons.append("the GLB carries no JSON chunk")
    facts["_document"] = document
    return facts


def _texture_delivery(document: Any) -> dict:
    """Embedded in the GLB, or served separately? BOTH are normal.

    The lane brief is explicit that this is a fact to record, not an
    error to raise — so it is recorded as a fact with its evidence, and
    ``UNKNOWN`` when the document could not be read at all.
    """
    if not isinstance(document, Mapping):
        return {"delivery": "UNKNOWN", "embedded_images": None,
                "external_images": None,
                "note": "the JSON chunk could not be read"}
    images = document.get("images") or []
    embedded = sum(1 for image in images
                   if isinstance(image, Mapping) and "bufferView" in image)
    external = sum(1 for image in images
                   if isinstance(image, Mapping) and "uri" in image)
    if embedded and external:
        delivery = "BOTH"
    elif embedded:
        delivery = "EMBEDDED"
    elif external:
        delivery = "SEPARATE"
    else:
        delivery = "NONE"
    return {
        "delivery": delivery,
        "embedded_images": int(embedded),
        "external_images": int(external),
        "image_count": len(images),
        "material_count": len(document.get("materials") or []),
        "note": "EMBEDDED and SEPARATE are both normal deliveries; NONE "
                "means the mesh carries no image at all, which is a fact "
                "about the request, not a defect in the file.",
    }


def validate_glb(path: Path | str, *,
                 repo_root: Path | str | None = None) -> dict:
    """Validate one GLB and report everything, refusing nothing.

    A file that fails is **kept**: bad output is evidence, and a slot
    whose mesh does not validate goes to ``FAILED_LOCAL`` with these
    reasons attached rather than losing the bytes that would explain it.

    Non-triangle primitive modes are **reported, never silently
    dropped** — the shared reader already lists them, and a validator
    that swallowed that list would let a mesh whose surface is half
    line-strips look like a clean pass.
    """
    path = Path(path)
    report: dict[str, Any] = {
        "what": "whether this file is a glTF 2.0 binary this factory can "
                "read, and what is in it",
        "path": str(path),
        "exists": path.is_file(),
        "valid": False,
        "reasons": [],
        "vertices": None,
        "faces": None,
        "bbox": None,
        "extents": None,
        "primitives": [],
        "dropped_primitives": [],
        "all_primitives_triangles": None,
        "generator": None,
        "textures": {"delivery": "UNKNOWN"},
        "structural_reasons": [],
        "approves": "NOTHING. A readable mesh is not a good mesh.",
    }

    def _verdict() -> dict:
        """Settle the verdict on EVERY exit path.

        A dropped non-triangle primitive is a reported fact and does not
        fail the file: the triangles that WERE read are still the
        surface the request paid for, and the note travels with them.
        Everything else is structural and fails.
        """
        structural = [r for r in report["reasons"]
                      if not r.startswith("primitive ")]
        report["structural_reasons"] = structural
        report["valid"] = not structural
        return report

    if not report["exists"]:
        report["reasons"].append(f"{path} does not exist")
        return _verdict()

    raw = path.read_bytes()
    header = glb_header_facts(raw)
    document = header.pop("_document", None)
    report["header"] = header
    report["reasons"].extend(header["reasons"])
    report["sha256"] = hashlib.sha256(raw).hexdigest()
    report["bytes"] = len(raw)
    report["textures"] = _texture_delivery(document)

    acr = candidate_render(repo_root)
    try:
        mesh = acr.read_glb(path, axis_convention="RAW")
    except Exception as exc:                          # noqa: BLE001
        report["reasons"].append(
            f"{type(exc).__name__}: {exc}")
        return _verdict()

    report["generator"] = mesh.get("generator")
    report["primitives"] = list(mesh.get("primitives", ()))
    dropped = list(mesh.get("dropped", ()))
    report["dropped_primitives"] = dropped
    report["all_primitives_triangles"] = not dropped
    for entry in dropped:
        report["reasons"].append(
            f"primitive {entry.get('primitive')!r} was not read: "
            f"{entry.get('why')}. It is REPORTED here rather than silently "
            f"dropped, because a surface that is partly not triangles is "
            f"not the surface the request paid for")

    try:
        inspection = acr.inspect_mesh(mesh["verts"], mesh["faces"])
    except Exception as exc:                          # noqa: BLE001
        report["reasons"].append(f"{type(exc).__name__}: {exc}")
        return _verdict()

    inspection.pop("labels", None)
    report["vertices"] = int(inspection["vertices"])
    report["faces"] = int(inspection["faces"])
    report["bbox"] = inspection["bounds"]
    report["extents"] = inspection["extents"]
    report["inspection"] = {
        key: value for key, value in inspection.items()
        if key not in ("bounds", "extents", "watertight_note")}
    report["non_mesh_nodes"] = list(mesh.get("non_mesh_nodes", ()))

    if report["vertices"] == 0 or report["faces"] == 0:
        report["reasons"].append(
            "the file parsed but carries no geometry")

    return _verdict()


# ---------------------------------------------------------------------
# 6. Checksums
# ---------------------------------------------------------------------


def write_checksums(layout: VaultLayout, *,
                    exclude: Sequence[str] = ()) -> dict:
    """Hash every artifact in the vault dir and write the manifest.

    Written BEFORE ``provenance.json``, which is why provenance is not
    in it: a manifest cannot describe a file that does not exist yet.
    That is stated in the file rather than left for a reader to work
    out, because "checksums.json does not list provenance.json" looks
    exactly like an omission until somebody explains the ordering.
    """
    skip = {CHECKSUMS_FILENAME, PROVENANCE_FILENAME, *exclude}
    files: dict[str, dict] = {}
    for path in sorted(p for p in layout.vault_dir.rglob("*") if p.is_file()):
        relative = str(path.relative_to(layout.vault_dir)).replace("\\", "/")
        if relative in skip:
            continue
        raw = path.read_bytes()
        files[relative] = {"sha256": hashlib.sha256(raw).hexdigest(),
                           "bytes": len(raw)}
    payload = {
        "checksums_version": VAULT_VERSION,
        "vault_dir": layout.vault_dir.as_posix(),
        "provider": layout.provider,
        "task_id": layout.task_id,
        "covers": "every artifact promoted into this vault directory.",
        "excluded": sorted(skip),
        "excluded_why": "checksums.json cannot contain its own hash, and "
                        "provenance.json is written AFTER this file so that "
                        "its presence is a truthful completion marker.",
        "files": files,
    }
    text = json.dumps(payload, indent=2, sort_keys=True,
                      ensure_ascii=False) + "\n"
    layout.checksums_path.parent.mkdir(parents=True, exist_ok=True)
    layout.checksums_path.write_bytes(text.encode("utf-8"))
    return payload


def verify_vault(layout: VaultLayout) -> dict:
    """Re-hash a finished vault against its own manifest.

    A checksum manifest nobody ever checks is a comment. This is the
    call anything downstream makes before it trusts a vault directory it
    did not write — and it reports the three ways a tree can disagree
    with its manifest separately, because they mean different things:
    a **mismatch** is corruption, a **missing** file is loss, and an
    **unlisted** file is something that arrived after the manifest was
    written, which in an immutable directory should be impossible.
    """
    if not layout.checksums_path.is_file():
        return {"what": "whether a vault matches its own checksum manifest",
                "vault_dir": layout.vault_dir.as_posix(), "verified": False,
                "reasons": [f"{CHECKSUMS_FILENAME} is not present; this "
                            f"directory was never completed"],
                "mismatched": [], "missing": [], "unlisted": [],
                "checked": 0, "approves": "NOTHING."}
    manifest = json.loads(layout.checksums_path.read_text(encoding="utf-8"))
    listed = manifest.get("files", {})
    excluded = set(manifest.get("excluded", ()))
    on_disk = {
        str(p.relative_to(layout.vault_dir)).replace("\\", "/")
        for p in layout.vault_dir.rglob("*") if p.is_file()}

    mismatched, missing = [], []
    for relative, entry in sorted(listed.items()):
        path = layout.vault_dir / relative
        if not path.is_file():
            missing.append(relative)
            continue
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if actual != entry.get("sha256") or len(raw) != entry.get("bytes"):
            mismatched.append({"path": relative,
                               "recorded_sha256": entry.get("sha256"),
                               "actual_sha256": actual,
                               "recorded_bytes": entry.get("bytes"),
                               "actual_bytes": len(raw)})
    unlisted = sorted(on_disk - set(listed) - excluded)
    reasons = []
    if mismatched:
        reasons.append(f"{len(mismatched)} file(s) do not match their "
                       f"recorded hash: the bytes changed after they were "
                       f"promoted")
    if missing:
        reasons.append(f"{len(missing)} recorded file(s) are gone: "
                       f"{', '.join(missing)}")
    if unlisted:
        reasons.append(f"{len(unlisted)} file(s) are present but unlisted: "
                       f"{', '.join(unlisted)}. A completed vault is "
                       f"immutable, so something wrote into it afterwards")
    return {
        "what": "whether a vault matches its own checksum manifest",
        "vault_dir": layout.vault_dir.as_posix(),
        "verified": not reasons,
        "checked": len(listed),
        "mismatched": mismatched,
        "missing": missing,
        "unlisted": unlisted,
        "reasons": reasons,
        "approves": "NOTHING. Intact bytes are not a good mesh.",
    }


def artifacts_block(outcome: "VaultOutcome") -> dict:
    """The provenance ``artifacts`` block, built from the CHECKSUM
    manifest rather than from the download list.

    The two differ by exactly the files the vault itself wrote — the GLB
    validation report — and building the block by hand from downloads is
    how a record ends up omitting one. Deriving it from the manifest
    makes ``checksums.json`` and ``provenance.json`` agree by
    construction instead of by discipline.

    Kinds are taken from the download that produced each file; anything
    the vault wrote itself is ``metadata``, which is what it is.
    """
    if outcome.checksums is None:
        raise VaultRefused(
            "artifacts_block needs a checksum manifest; it is derived from "
            "what is on disk, not from what a caller remembers downloading")
    by_path = {d.relative_path: d for d in outcome.downloads}
    files = []
    for relative, entry in sorted(outcome.checksums["files"].items()):
        download = by_path.get(relative)
        record: dict[str, Any] = {
            "name": relative,
            "kind": download.kind if download is not None else "metadata",
            "sha256": entry["sha256"],
            "bytes": entry["bytes"],
        }
        if download is not None:
            record["source_url"] = dict(download.source_url)
        files.append(record)
    validation = outcome.glb_validation or {}
    mesh = next((d for d in outcome.downloads if d.kind == "mesh"), None)
    return {
        "vault_dir": outcome.layout.vault_dir.as_posix(),
        "files": files,
        "mesh_sha256": mesh.sha256 if mesh is not None else None,
        "mesh_bytes": mesh.bytes_written if mesh is not None else None,
        "mesh_vertices": validation.get("vertices"),
        "mesh_faces": validation.get("faces"),
        "mesh_validated": bool(validation.get("valid")),
        "mesh_validation_notes": list(validation.get("reasons", ())),
    }


# ---------------------------------------------------------------------
# 7. The whole move: SUCCEEDED_REMOTE -> VAULTED
# ---------------------------------------------------------------------


@dataclass(frozen=True)
class VaultOutcome:
    """What one vaulting attempt achieved, and what it did not."""

    state: RemoteState
    entry_state: RemoteState
    layout: VaultLayout
    downloads: tuple[DownloadOutcome, ...] = ()
    glb_validation: Mapping[str, Any] | None = None
    checksums: Mapping[str, Any] | None = None
    provenance_sha256: str | None = None
    retrieve_calls: int = 0
    reasons: tuple[str, ...] = ()
    expires_ms: int | None = None
    approves: str = ("NOTHING. VAULTED means the bytes are ours; it says "
                     "nothing at all about whether the mesh is any good.")

    @property
    def vaulted(self) -> bool:
        return self.state is RemoteState.VAULTED

    def to_dict(self) -> dict:
        return {
            "state": self.state.value,
            "entry_state": self.entry_state.value,
            "vault_dir": self.layout.vault_dir.as_posix(),
            "downloads": [d.to_dict() for d in self.downloads],
            "glb_validation": (dict(self.glb_validation)
                               if self.glb_validation is not None else None),
            "checksums_files": (sorted(self.checksums["files"])
                                if self.checksums else []),
            "provenance_sha256": self.provenance_sha256,
            "retrieve_calls": self.retrieve_calls,
            "reasons": list(self.reasons),
            "expires_ms": self.expires_ms,
            "approves": self.approves,
        }


#: Signature of the provenance factory `vault_candidate` calls once the
#: artifacts are on disk. It is a callable rather than a dict so that
#: the record is built from the MEASURED outcome -- real hashes, real
#: byte counts, the real validation verdict -- instead of from something
#: a caller assembled before the download happened.
ProvenanceFactory = Callable[["VaultOutcome"], ProvenanceRecord]
PreFinalizeHook = Callable[["VaultOutcome"], None]


def vault_candidate(*, driver: Any, remote_task_id: str,
                    layout: VaultLayout,
                    provenance_factory: ProvenanceFactory | None = None,
                    pre_finalize_hook: PreFinalizeHook | None = None,
                    fetcher: Fetcher | None = None,
                    entry_state: RemoteState = RemoteState.SUCCEEDED_REMOTE,
                    now_ms: int | None = None,
                    mesh_kind: str = "mesh",
                    repo_root: Path | str | None = None) -> VaultOutcome:
    """Turn a remote success into local completion, or say why not.

    The sequence is fixed and each step is refusable:

    ``retrieve`` (always, first) → expiry check → ``download_plan`` →
    download every item → validate the mesh → ``checksums.json`` →
    ``provenance.json`` → ``VAULTED``.

    Every state move goes through
    :func:`~factory.generation.remote_contract.check_transition`, so an
    outcome this function reports is one the frozen table allows. It
    never calls, names, or holds the driver's paid method: the driver is
    narrowed by :class:`RetrieveOnly` on the first line.
    """
    if entry_state not in (RemoteState.SUCCEEDED_REMOTE,
                           RemoteState.SUCCEEDED_DOWNLOAD_PENDING):
        raise VaultRefused(
            f"the vault runs from SUCCEEDED_REMOTE or "
            f"SUCCEEDED_DOWNLOAD_PENDING; it was handed "
            f"{entry_state.value}. Downloading from any other state would "
            f"mean acting on a task whose outcome is not established")

    narrowed = RetrieveOnly(driver)

    def _settle(state: RemoteState, reasons: Sequence[str], **extra: Any
                ) -> VaultOutcome:
        check_transition(entry_state, state)
        return VaultOutcome(state=state, entry_state=entry_state,
                            layout=layout,
                            retrieve_calls=narrowed.calls["retrieve"],
                            reasons=tuple(reasons), **extra)

    if layout.is_complete():
        return _settle(
            RemoteState.FAILED_LOCAL,
            [f"{layout.vault_dir} is already complete and a vault directory "
             f"is immutable once complete. Re-vaulting would overwrite an "
             f"artifact somebody may already have measured"])

    # 1. ALWAYS re-retrieve, immediately before downloading. Free, and
    #    correct under either answer to the "does re-fetching mint fresh
    #    URLs?" ambiguity.
    snapshot = narrowed.retrieve(remote_task_id)
    if not isinstance(snapshot, RemoteTaskSnapshot):
        raise VaultRefused(
            f"retrieve() returned {type(snapshot).__name__}; the vault "
            f"reads only RemoteTaskSnapshot and will not guess at a "
            f"provider-shaped dict")

    # 2. Expiry is a REFUSAL. Recovering costs new credits.
    if now_ms is None:
        import time
        now_ms = int(time.time() * 1000)
    if snapshot.expires_ms is not None and snapshot.expires_ms <= now_ms:
        return _settle(
            RemoteState.ASSETS_EXPIRED,
            [f"the vendor's retention window closed at {snapshot.expires_ms} "
             f"and it is now {now_ms}. This is a refusal, not a retry: "
             f"recovering means generating again, which costs new credits, "
             f"and that is Gary's decision"],
            expires_ms=snapshot.expires_ms)

    items = narrowed.download_plan(snapshot)
    if not items:
        return _settle(
            RemoteState.FAILED_LOCAL,
            ["the snapshot offers no artifacts to download. An empty plan "
             "for a task the vendor called successful is a defect in the "
             "translation, not an empty success"],
            expires_ms=snapshot.expires_ms)

    if fetcher is None:
        fetcher = http_fetcher()

    downloads = download_all(items, layout, fetcher=fetcher)
    failures = [d for d in downloads if not d.ok]
    if failures:
        local = any(d.local_failure for d in failures)
        reasons = [f"{d.name}: {reason}" for d in failures
                   for reason in d.reasons]
        if local:
            return _settle(
                RemoteState.FAILED_LOCAL,
                reasons + ["at least one failure was OUR disk, not the "
                           "network. Nothing exists under a real name for "
                           "the artifacts that failed"],
                downloads=downloads, expires_ms=snapshot.expires_ms)
        return _settle(
            RemoteState.SUCCEEDED_DOWNLOAD_PENDING,
            reasons + ["the vendor still holds this task. Re-running the "
                       "vault costs nothing and touches no paid call"],
            downloads=downloads, expires_ms=snapshot.expires_ms)

    meshes = [d for d in downloads if d.kind == mesh_kind]
    validation: dict | None = None
    if meshes:
        validation = validate_glb(layout.vault_dir / meshes[0].relative_path,
                                  repo_root=repo_root)
        # The report is written whether or not it passed: a FAILED_LOCAL
        # slot keeps both the bytes and the reasons they were rejected.
        text = json.dumps(validation, indent=2, sort_keys=True,
                          ensure_ascii=False) + "\n"
        (layout.vault_dir / GLB_VALIDATION_FILENAME).write_bytes(
            text.encode("utf-8"))
        if not validation["valid"]:
            return _settle(
                RemoteState.FAILED_LOCAL,
                [f"the mesh did not validate: {r}"
                 for r in validation["structural_reasons"]]
                + ["the bytes are KEPT. Bad output is evidence, and a mesh "
                   "deleted for being bad cannot be diagnosed"],
                downloads=downloads, glb_validation=validation,
                expires_ms=snapshot.expires_ms)

    # 6. A campaign-owned import hook may write durable classification
    # evidence (for example source-authority.json) while the vault is still
    # mutable.  It runs before checksums so its bytes are covered by the
    # immutable manifest.  Any failure is local and leaves the remote result
    # available for a free resume; an unclassified generation never becomes
    # silently trusted.
    if pre_finalize_hook is not None:
        before_checksums = VaultOutcome(
            state=entry_state, entry_state=entry_state, layout=layout,
            downloads=downloads, glb_validation=validation,
            retrieve_calls=narrowed.calls["retrieve"],
            expires_ms=snapshot.expires_ms)
        try:
            pre_finalize_hook(before_checksums)
        except Exception as exc:  # noqa: BLE001
            return _settle(
                RemoteState.FAILED_LOCAL,
                [f"vault import classification failed before finalization: {exc}"],
                downloads=downloads, glb_validation=validation,
                expires_ms=snapshot.expires_ms)

    # 7. checksums.json, then provenance.json, then VAULTED.
    checksums = write_checksums(layout)

    provisional = VaultOutcome(
        state=entry_state, entry_state=entry_state, layout=layout,
        downloads=downloads, glb_validation=validation, checksums=checksums,
        retrieve_calls=narrowed.calls["retrieve"],
        expires_ms=snapshot.expires_ms)

    if provenance_factory is None:
        return _settle(
            RemoteState.SUCCEEDED_DOWNLOAD_PENDING,
            ["every artifact is downloaded and hashed, but no provenance "
             "factory was supplied, so no provenance.json was written. "
             "VAULTED requires the record: artifacts without provenance are "
             "bytes nobody can account for"],
            downloads=downloads, glb_validation=validation,
            checksums=checksums, expires_ms=snapshot.expires_ms)

    record = provenance_factory(provisional)
    provenance_sha = write_provenance(record, layout.provenance_path,
                                      repo_root=repo_root)

    return _settle(RemoteState.VAULTED, [], downloads=downloads,
                   glb_validation=validation, checksums=checksums,
                   provenance_sha256=provenance_sha,
                   expires_ms=snapshot.expires_ms)
