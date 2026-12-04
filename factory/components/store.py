"""Immutable component packages and their two-level pins.

WHERE BYTES LIVE. A candidate is built under the same-volume staging
namespace `builds/_components/lord-z/lord-z-full-rebuild-v1/.incoming/
<run-id>/`. When it is complete every member is hashed, the canonical
`package.json` is written LAST and flushed, and the directory is
published with ONE exclusive same-volume `os.rename` to
`.../<component-id>/<package-digest>/`. Never `os.replace`. Windows
crash durability is claimed at file level only; this module does not
pretend Python portably fsyncs a Windows directory. Every member is
rehashed after the rename, because a rename is not a proof.

WHAT A CANDIDATE ID IS. `lord-z-<component>-iNN-<hash8>`, where hash8
is the first eight hex characters of the sha256 of the canonical
iteration projection WITH THE DERIVED ID OMITTED -- not a timestamp and
not a self-hash. Two runs of the same iteration over the same input
that produce the same bytes produce the same id, and the second is
ALREADY_PUBLISHED.

WHAT A PIN IS. Two documents, deliberately: the immutable VERSION PIN
`contracts/components/lord-z/packages/<component>/<candidate-id>.json`
(exclusive-created, never edited) and the small CURRENT SELECTOR
`contracts/components/lord-z/packages/<component>.json`. The first
selection creates the selector exclusively. A later approved correction
advances it only by compare-and-swap against the exact prior selector
digest, records the prior selector and version pin under `supersedes`,
and leaves the old package and old pin byte-identical. A stale CAS
refuses. Readers resolve the selector, rehash the version pin it names,
and rehash every package member.

NO bpy.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Mapping

from factory.components import catalog
from factory.motion.contracts import ContractError, canonical_json

MANIFEST_SCHEMA = "af-component-package-manifest/1"
SELECTOR_SCHEMA = "af-component-selector/1"

MANIFEST_NAME = "package.json"
INCOMING = ".incoming"

EXCLUDED_MEMBER_NAMES = frozenset({"Thumbs.db", ".DS_Store"})


class StoreError(ContractError):
    """A package or pin that cannot be trusted, or a publish refused."""


@dataclass(frozen=True, slots=True)
class IterationContext:
    component_id: str
    sequence: int
    input_sha256: str
    output_dir: Path
    foundation_sha256: str | None = None

    @property
    def path(self) -> Path:
        return self.output_dir


@dataclass(frozen=True, slots=True)
class PublishedPackage:
    component_id: str
    candidate_id: str
    candidate_sha256: str
    package_digest: str
    path: Path
    status: str
    members: Mapping[str, Mapping[str, object]]
    manifest: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class FrozenComponent:
    component_id: str
    candidate_id: str
    candidate_sha256: str
    foundation_sha256: str
    receipt_sha256: str
    visual_decision_event_id: str
    package_digest: str
    package_path: Path
    version_pin_path: Path
    selector_path: Path
    version_pin_sha256: str


# --- helpers ---------------------------------------------------------------------

def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_exclusive(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n").encode("utf-8")


def package_root(repo_root) -> Path:
    return Path(repo_root) / Path(*catalog.PACKAGE_ROOT.split("/"))


def pins_root(repo_root) -> Path:
    return Path(repo_root) / Path(*catalog.CONTRACTS_DIR.split("/")) / "packages"


def _rel(repo_root, path: Path) -> str:
    return PurePosixPath(Path(path).resolve().relative_to(
        Path(repo_root).resolve())).as_posix()


def _walk_members(root: Path) -> dict[str, dict]:
    members = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for name in sorted(filenames):
            if name in EXCLUDED_MEMBER_NAMES or name == MANIFEST_NAME:
                continue
            full = Path(dirpath) / name
            rel = full.relative_to(root).as_posix()
            sha, size = _sha256_file(full)
            members[rel] = {"sha256": sha, "bytes": size}
    return members


def package_digest_of(component_id: str, members: Mapping) -> str:
    rows = [[k, members[k]["sha256"], int(members[k]["bytes"])]
            for k in sorted(members)]
    return _sha256_bytes(canonical_json(
        {"component_id": component_id, "members": rows}).encode("utf-8"))


#: Namespaces the store publishes beside the twelve components: the
#: whole-character assembly and the inspected source scene. Neither is
#: a component; neither has a plan, a visual gate or an interface.
SOURCE_COMPONENT_ID = "source"
RESERVED_NAMESPACES = ("final-assembly", SOURCE_COMPONENT_ID)


def candidate_id_for(component_id: str, sequence: int, projection: Mapping
                     ) -> str:
    """`lord-z-<component>-iNN-<hash8>` over the projection minus its
    own derived id."""
    if component_id not in catalog.COMPONENT_IDS and \
            component_id not in RESERVED_NAMESPACES:
        raise StoreError(f"{component_id!r} is not a component")
    body = {k: v for k, v in dict(projection).items() if k != "candidate_id"}
    hash8 = _sha256_bytes(canonical_json(body).encode("utf-8"))[:8]
    return f"lord-z-{component_id}-i{int(sequence):03d}-{hash8}"


# --- staging ---------------------------------------------------------------------

def begin_iteration(repo_root, component_id: str, sequence: int,
                    input_sha256: str, *, run_id: str | None = None,
                    foundation_sha256: str | None = None) -> IterationContext:
    """An exclusive staging directory. Same args, same run id, refused."""
    if component_id not in catalog.COMPONENT_IDS and \
            component_id not in RESERVED_NAMESPACES:
        raise StoreError(f"{component_id!r} is not a component")
    if not isinstance(sequence, int) or sequence < 0:
        raise StoreError(f"sequence must be a non-negative integer, not "
                         f"{sequence!r}")
    if not (isinstance(input_sha256, str) and len(input_sha256) == 64):
        raise StoreError("input_sha256 must be a full sha256")
    run_id = run_id or f"{component_id}-i{sequence:03d}-{input_sha256[:8]}"
    if "/" in run_id or "\\" in run_id or run_id in (".", ".."):
        raise StoreError(f"run_id {run_id!r} is not a single path segment")
    staging = package_root(repo_root) / INCOMING / run_id
    staging.parent.mkdir(parents=True, exist_ok=True)
    try:
        staging.mkdir(parents=False, exist_ok=False)
    except FileExistsError:
        raise StoreError(
            f"staging namespace {staging} already exists; a retry uses a "
            f"new namespace, never the old one") from None
    return IterationContext(component_id, sequence, input_sha256, staging,
                            foundation_sha256)


# --- publication ---------------------------------------------------------------------

def _load_manifest(path: Path) -> dict:
    try:
        return json.loads((path / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreError(f"{path / MANIFEST_NAME} unreadable: {exc}") from exc


def rehash_package(path: Path) -> dict:
    """The manifest, after every member it names rehashes to it."""
    path = Path(path)
    manifest = _load_manifest(path)
    live = _walk_members(path)
    problems = []
    for rel, row in manifest.get("members", {}).items():
        if rel not in live:
            problems.append(f"{rel} is listed and missing")
        elif live[rel]["sha256"] != row["sha256"] or \
                live[rel]["bytes"] != row["bytes"]:
            problems.append(f"{rel} does not rehash to its manifest sha256")
    for rel in live:
        if rel not in manifest.get("members", {}):
            problems.append(f"{rel} exists and is not in the manifest")
    if manifest.get("package_digest") != package_digest_of(
            manifest.get("component_id"), manifest.get("members", {})):
        problems.append("package_digest does not cover the members")
    if path.name != manifest.get("package_digest"):
        problems.append(f"directory {path.name} is not the package digest")
    if problems:
        raise StoreError(
            f"package {path} does not rehash: " + "; ".join(problems[:5]),
            path, problems)
    return manifest


def publish_component(staging_dir, *, repo_root, package: Mapping,
                      _digest_override: str | None = None) -> PublishedPackage:
    """Hash, manifest last, rename once, rehash. Never replace."""
    staging = Path(staging_dir)
    if not staging.is_dir():
        raise StoreError(f"staging directory is absent: {staging}")
    component_id = package.get("component_id")
    if component_id not in catalog.COMPONENT_IDS and \
            component_id not in RESERVED_NAMESPACES:
        raise StoreError(f"package names no component: {component_id!r}")
    sequence = int(package.get("sequence", 0))
    members = _walk_members(staging)
    if not members:
        raise StoreError(f"staging {staging} holds no members to publish")
    if (staging / MANIFEST_NAME).exists():
        raise StoreError(f"{staging} already carries a {MANIFEST_NAME}; the "
                         f"manifest is written by publication, last")
    projection = {k: v for k, v in dict(package).items()
                  if k != "candidate_id"}
    projection["members"] = members
    projection["schema"] = MANIFEST_SCHEMA
    candidate_id = candidate_id_for(component_id, sequence, projection)
    digest = _digest_override or package_digest_of(component_id, members)
    # the candidate's own digest is the digest of its primary member
    # when there is exactly one .blend, else the package digest
    blends = sorted(k for k in members if k.endswith(".blend"))
    candidate_sha = (members[blends[0]]["sha256"] if len(blends) == 1
                     else digest)
    manifest = dict(projection)
    manifest.update({
        "candidate_id": candidate_id,
        "candidate_sha256": candidate_sha,
        "package_digest": digest,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
    })
    target_dir = package_root(repo_root) / component_id
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / digest

    if target.exists():
        try:
            existing = rehash_package(target)
        except StoreError as exc:
            raise StoreError(
                f"a divergent directory already sits at {target}: {exc}; "
                f"neither it nor the staging is touched") from exc
        if existing.get("members") == members and \
                existing.get("candidate_id") == candidate_id:
            shutil.rmtree(staging)
            return PublishedPackage(
                component_id, candidate_id, existing["candidate_sha256"],
                digest, target, "ALREADY_PUBLISHED",
                MappingProxyType(existing["members"]),
                MappingProxyType(existing))
        raise StoreError(
            f"a divergent package already sits at {target}; refusing to "
            f"replace it and leaving the staging where it is")

    _write_exclusive(staging / MANIFEST_NAME, _json_bytes(manifest))
    try:
        os.rename(staging, target)
    except FileExistsError:
        raise StoreError(
            f"{target} appeared during publication; a divergent package "
            f"is never replaced") from None
    try:
        rehash_package(target)
    except StoreError as exc:
        raise StoreError(
            f"published package {target} does not rehash after the rename: "
            f"{exc}") from exc
    return PublishedPackage(component_id, candidate_id, candidate_sha, digest,
                            target, "PUBLISHED", MappingProxyType(members),
                            MappingProxyType(manifest))


# --- pins ------------------------------------------------------------------------------

def version_pin_path(repo_root, component_id: str, candidate_id: str) -> Path:
    return pins_root(repo_root) / component_id / f"{candidate_id}.json"


def selector_path(repo_root, component_id: str) -> Path:
    return pins_root(repo_root) / f"{component_id}.json"


def freeze_component(published: PublishedPackage, *, repo_root,
                     receipt_sha256: str, visual_decision_event_id: str,
                     expected_selector_sha256: str | None = None,
                     receipt_path: str | None = None,
                     visual_request_id: str | None = None,
                     decision_by: str = "Gary",
                     decision_evidence: dict | None = None) -> FrozenComponent:
    """Exclusive version pin, then the selector: created once, advanced
    only by CAS against the prior selector digest."""
    repo_root = Path(repo_root)
    from factory.components import diagnostic
    try:
        diagnostic.require_promotable(repo_root, published.candidate_sha256)
    except diagnostic.DiagnosticRefused as exc:
        raise StoreError(f"freeze refused: {exc}") from exc
    manifest = rehash_package(published.path)
    if not visual_decision_event_id:
        raise StoreError("a freeze needs the resolver's visual decision "
                         "event id; nothing else may stand in for it")
    if decision_by == "automated_judge":
        from factory.avatar import automated_judge
        verdict = dict(decision_evidence or {}, by="automated_judge",
                       candidate_sha256=published.candidate_sha256)
        problems = automated_judge.verdict_problems(
            verdict, candidate_sha256=published.candidate_sha256,
            repo_root=repo_root)
        if problems:
            raise StoreError("automated freeze refused: " + "; ".join(problems))
    elif decision_by != "Gary":
        raise StoreError(f"unknown freeze decision actor {decision_by!r}")
    pin_doc = {
        "schema": catalog.PACKAGE_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "component_id": published.component_id,
        "candidate_id": published.candidate_id,
        "candidate_sha256": published.candidate_sha256,
        "foundation_sha256": manifest.get("foundation_sha256", "0" * 64),
        "iteration": f"i{int(manifest.get('sequence', 0)):03d}",
        "sequence": int(manifest.get("sequence", 0)),
        "members": dict(manifest["members"]),
        "package_digest": published.package_digest,
        "package_path": _rel(repo_root, published.path),
        "receipt_sha256": receipt_sha256,
        "receipt_path": receipt_path,
        "visual_decision_event_id": visual_decision_event_id,
        "decision_by": decision_by,
        "decision_evidence": decision_evidence,
        "visual_request_id": visual_request_id,
        "supersedes": None,
    }
    sel = selector_path(repo_root, published.component_id)
    prior = None
    if sel.exists():
        prior_bytes = sel.read_bytes()
        prior_sha = _sha256_bytes(prior_bytes)
        if expected_selector_sha256 is None:
            raise StoreError(
                f"selector {sel} already exists; a first freeze creates it "
                f"exclusively and a correction must present the prior "
                f"selector digest for compare-and-swap")
        if prior_sha != expected_selector_sha256:
            raise StoreError(
                f"stale compare-and-swap: selector {sel} hashes {prior_sha}, "
                f"the correction expected {expected_selector_sha256}")
        prior = json.loads(prior_bytes.decode("utf-8"))
        pin_doc["supersedes"] = {
            "selector_sha256": prior_sha,
            "version_pin_path": prior.get("version_pin_path"),
            "version_pin_sha256": prior.get("version_pin_sha256"),
            "candidate_id": prior.get("candidate_id"),
        }
    elif expected_selector_sha256 is not None:
        raise StoreError(
            f"a correction presented a prior selector digest but {sel} does "
            f"not exist")
    vpin = version_pin_path(repo_root, published.component_id,
                            published.candidate_id)
    pin_bytes = _json_bytes(pin_doc)
    try:
        _write_exclusive(vpin, pin_bytes)
    except FileExistsError:
        if vpin.read_bytes() != pin_bytes:
            raise StoreError(
                f"version pin {vpin} exists with different content; a "
                f"version pin is never rewritten") from None
    selector = {
        "schema": SELECTOR_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "component_id": published.component_id,
        "candidate_id": published.candidate_id,
        "candidate_sha256": published.candidate_sha256,
        "version_pin_path": _rel(repo_root, vpin),
        "version_pin_sha256": _sha256_bytes(pin_bytes),
        "package_digest": published.package_digest,
        "supersedes": pin_doc["supersedes"],
    }
    sel_bytes = _json_bytes(selector)
    if prior is None:
        try:
            _write_exclusive(sel, sel_bytes)
        except FileExistsError:
            raise StoreError(f"selector {sel} appeared concurrently") from None
    else:
        tmp = sel.with_name(sel.name + f".cas-{os.getpid()}")
        _write_exclusive(tmp, sel_bytes)
        # re-check the CAS immediately before the swap
        if _sha256_bytes(sel.read_bytes()) != expected_selector_sha256:
            os.remove(tmp)
            raise StoreError(f"stale compare-and-swap on {sel} at the swap")
        os.replace(tmp, sel)
    return FrozenComponent(
        published.component_id, published.candidate_id,
        published.candidate_sha256, pin_doc["foundation_sha256"],
        receipt_sha256, visual_decision_event_id, published.package_digest,
        published.path, vpin, sel, selector["version_pin_sha256"])


def _read_json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise StoreError(f"{what} is absent: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise StoreError(f"{what} unreadable: {exc}") from exc


def resolve_component(ref, *, repo_root) -> FrozenComponent:
    """From a selector (or a version pin) to a rehashed frozen package."""
    repo_root = Path(repo_root)
    ref = Path(ref)
    if not ref.is_absolute():
        ref = repo_root / ref
    doc = _read_json(ref, "component pin")
    if doc.get("source_status") == "SUPERSEDED_SOURCE_NOT_FOR_ASSEMBLY":
        raise StoreError(
            f"{ref} is SUPERSEDED_SOURCE_NOT_FOR_ASSEMBLY by "
            f"{doc.get('source_supersession_event_id')!r}; it cannot resolve "
            "as a component or assembly input")
    if doc.get("schema") == SELECTOR_SCHEMA:
        selector_file = ref
        vpin = repo_root / Path(*doc["version_pin_path"].split("/"))
        pin_bytes = vpin.read_bytes() if vpin.is_file() else None
        if pin_bytes is None:
            raise StoreError(f"selector {ref} names an absent version pin {vpin}")
        if _sha256_bytes(pin_bytes) != doc.get("version_pin_sha256"):
            raise StoreError(
                f"version pin {vpin} does not hash to the selector's "
                f"version_pin_sha256")
        pin = json.loads(pin_bytes.decode("utf-8"))
    elif doc.get("schema") == catalog.PACKAGE_SCHEMA:
        selector_file = selector_path(repo_root, doc["component_id"])
        vpin = ref
        pin = doc
        pin_bytes = ref.read_bytes()
    else:
        raise StoreError(f"{ref} is neither a selector nor a version pin")
    for key in ("component_id", "candidate_id", "candidate_sha256",
                "package_digest", "package_path", "receipt_sha256",
                "visual_decision_event_id", "foundation_sha256"):
        if not pin.get(key):
            raise StoreError(f"version pin {vpin} lacks {key}")
    package = repo_root / Path(*pin["package_path"].split("/"))
    manifest = rehash_package(package)
    if manifest.get("package_digest") != pin["package_digest"]:
        raise StoreError(f"package {package} digest differs from the pin")
    if manifest.get("candidate_sha256") != pin["candidate_sha256"]:
        raise StoreError(f"package {package} candidate sha256 differs from "
                         f"the pin")
    if manifest.get("members") != pin.get("members"):
        raise StoreError(f"package {package} members differ from the pin")
    return FrozenComponent(
        pin["component_id"], pin["candidate_id"], pin["candidate_sha256"],
        pin["foundation_sha256"], pin["receipt_sha256"],
        pin["visual_decision_event_id"], pin["package_digest"], package,
        vpin, selector_file, _sha256_bytes(pin_bytes))


def verify_pin(ref, *, repo_root) -> dict:
    try:
        frozen = resolve_component(ref, repo_root=repo_root)
    except StoreError as exc:
        return {"result": "REFUSED", "why": str(exc),
                "problems": list(exc.problems or [])}
    return {"result": "VERIFIED", "component_id": frozen.component_id,
            "candidate_id": frozen.candidate_id,
            "candidate_sha256": frozen.candidate_sha256,
            "package_digest": frozen.package_digest,
            "package_path": str(frozen.package_path),
            "version_pin_path": str(frozen.version_pin_path),
            "version_pin_sha256": frozen.version_pin_sha256,
            "selector_path": str(frozen.selector_path),
            "receipt_sha256": frozen.receipt_sha256,
            "visual_decision_event_id": frozen.visual_decision_event_id,
            "foundation_sha256": frozen.foundation_sha256}
