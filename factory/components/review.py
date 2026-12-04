"""Inspect: freeze the matched review packet and file the visual request.

WHAT `inspect` DOES, and in what order, because the order is the
transaction. It rehashes the still-unpublished candidate against its
iteration receipt, copies every board plus `technical.json` into a
fresh `.review-incoming/<run>/` directory beside `review-packet.json`,
hashes every member, and exclusive-renames the directory to its
digest-addressed immutable path. It then exclusive-creates the TRACKED
`chronicle/lord-z/visual-evidence/<request-id>/request.json` and
`request-receipt.json`, appends ONE `visual_review_requested` chronicle
event (actor lead, VERIFIED, subject = the full candidate digest,
logical_key `visual:<request-id>`), writes the fixed local review
selector `runtime/lord-z/reviews/<component>.json`, and completes the
caller's result journal.

THE RESULT IS A JOURNAL. `--result` begins as an exclusive-created
INCOMPLETE document carrying the operation id -- a digest over the
closed inputs -- so a crash after any publication boundary leaves a
resumable record. An exact retry reopens the owned journal, reconciles
every already-published piece byte for byte (the review package by
digest, the request and receipt by content, the event by id) and
completes what is missing. A different input, a changed file or a
foreign journal refuses. Once COMPLETE it is immutable.

Render images stay under builds/ and are never staged into git. The
request hashes the review package; the inspect result hashes the
request; the request never hashes the result.

NO bpy; nothing here records a decision.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Mapping

from factory.chronicle import event as E
from factory.chronicle.writer import Chronicle
from factory.components import catalog, runner, store
from factory.components.contracts import load_component_plan, load_foundation
from factory.motion.contracts import ContractError, canonical_json, validate_against

REQUEST_SCHEMA = "af-component-visual-request/1"
RECEIPT_SCHEMA = "af-component-visual-request-receipt/1"
INSPECT_RESULT_SCHEMA = "af-lord-z-inspect-result/1"
REVIEW_PACKET_SCHEMA = "af-component-review-packet/1"
REVIEW_SELECTOR_SCHEMA = "af-lord-z-review-selector/1"

REQUEST_SCHEMA_FILE = "af-component-visual-request-1.schema.json"
RECEIPT_SCHEMA_FILE = "af-component-visual-request-receipt-1.schema.json"
INSPECT_RESULT_SCHEMA_FILE = "af-lord-z-inspect-result-1.schema.json"

VISUAL_EVIDENCE_DIR = "chronicle/lord-z/visual-evidence"
REVIEW_SELECTORS_DIR = "runtime/lord-z/reviews"
REVIEW_INCOMING = ".review-incoming"

EVENT_TYPE = "visual_review_requested"


class ReviewError(ContractError):
    """A review transaction this module refuses."""


@dataclass(frozen=True, slots=True)
class ReviewOutcome:
    request_id: str
    request_path: Path
    request_sha256: str
    receipt_path: Path
    receipt_sha256: str
    event_id: str
    review_package_path: Path
    review_package_sha256: str
    result_path: Path
    selector_path: Path


# --- helpers ---------------------------------------------------------------------

def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(doc) -> bytes:
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n").encode("utf-8")


def _write_exclusive(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _replace_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    _write_exclusive(tmp, data)
    os.replace(tmp, path)


def _read_json(path: Path, what: str) -> dict:
    if not path.is_file():
        raise ReviewError(f"{what} is absent: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReviewError(f"{what} unreadable: {exc}") from exc


def _require_visual_clear(receipt, *, repo_root=None) -> None:
    """No review request is written for a candidate the visual-regression
    gate has not cleared (spec 7, 12.1 E): a PASS string is not evidence.

    The row must name `preserve.visualgate` and carry the digest of a
    sealed report under the receipt's staging; the report must rehash to
    that digest and say VISUAL_REGRESSION_CLEAR. The i004 receipt's
    `matched_review = {"status": "PASS"}` carries none of that and is
    refused here -- which is the point: no NEW request for an unmeasured
    candidate, while the existing request stays untouched because
    `inspect` is never re-run for it.
    """
    from factory.fidelity import sealed
    from factory.fidelity.identity import FidelityRefused
    row = dict(receipt.technical.get("matched_review") or {})
    digest = row.get("evidence_sha256")
    if not digest or row.get("instrument") != "preserve.visualgate":
        raise ReviewError(
            "no review request without a clear visual-regression report: the "
            "matched_review row carries no preserve.visualgate evidence digest")
    staging = (_abs(repo_root, receipt.staging_root) if repo_root is not None
               else Path(receipt.staging_root))
    path = staging / str(row.get("evidence_path") or "visual-regression.json")
    if not path.is_file():
        raise ReviewError(f"visual-regression report {path} is absent")
    report = _read_json(path, "visual-regression report")
    try:
        actual = sealed.verify_digest(report)
    except FidelityRefused as exc:
        raise ReviewError(f"visual-regression report is not a sealed record: {exc}") from exc
    if actual != digest:
        raise ReviewError("visual-regression report digest does not match the receipt row")
    if report.get("verdict") != "VISUAL_REGRESSION_CLEAR":
        raise ReviewError(f"visual-regression report verdict is {report.get('verdict')}; "
                          f"no request is written")


def _schema(doc, schema_file, what) -> None:
    root = Path(__file__).resolve().parents[2]
    try:
        validate_against(doc, schema_file, root, path=what)
    except ContractError as exc:
        raise ReviewError(f"{what} violates {schema_file}: "
                          + "; ".join(exc.problems or [str(exc)]),
                          what, exc.problems) from exc


def _rel(repo_root, path) -> str:
    return PurePosixPath(Path(path).resolve().relative_to(
        Path(repo_root).resolve())).as_posix()


def _abs(repo_root, path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(repo_root) / p


def _safe_under(repo_root: Path, path: Path, what: str) -> Path:
    """Beneath the root, no traversal, no reparse component."""
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(repo_root.resolve())
    except ValueError:
        raise ReviewError(f"{what} {path} escapes the repository root")
    cur = repo_root.resolve()
    for part in rel.parts:
        cur = cur / part
        try:
            st = os.lstat(cur)
        except OSError:
            break
        if os.path.islink(cur) or (getattr(st, "st_file_attributes", 0) & 0x400):
            raise ReviewError(f"{what} {cur} is a symlink or reparse point")
    return resolved


def _board_treatment(name: str) -> str:
    low = name.lower()
    if "clay" in low:
        return "clay"
    if "textured" in low or "tex" in low:
        return "textured"
    if "measure" in low:
        return "measurement"
    return "other"


def _camera_id(name: str) -> str:
    stem = Path(name).stem
    for suffix in ("-clay", "-textured", "_clay", "_textured", "-measurement"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


# --- the review package ---------------------------------------------------------------

def build_review_package(receipt: runner.IterationReceipt, plan, out_root: Path,
                         *, repo_root, run_id: str, gate: str | None = None) -> tuple[Path, str, dict]:
    """Copy boards + technical.json into an immutable digest-addressed
    package with review-packet.json; return (path, digest, packet).
    `gate` names the packet's gate explicitly (the template review); when
    None it is derived from the catalog as before."""
    staging = _abs(repo_root, receipt.staging_root)
    boards = sorted(rel for rel in receipt.members if rel.startswith("review/")
                    and rel.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
    if not boards:
        raise ReviewError(
            f"the candidate at {staging} carries no review boards under "
            f"review/; a visual request without boards asks Gary to judge "
            f"nothing")
    incoming = out_root / REVIEW_INCOMING / run_id
    if incoming.exists():
        raise ReviewError(f"review staging {incoming} already exists; a retry "
                          f"uses a fresh namespace")
    incoming.mkdir(parents=True, exist_ok=False)
    members: dict[str, dict] = {}
    board_rows = []
    for rel in boards + (["technical.json"] if "technical.json" in receipt.members
                         else []):
        src = staging / Path(*rel.split("/"))
        dst = incoming / Path(*rel.split("/"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        sha = _sha256_file(dst)
        if sha != receipt.members[rel]["sha256"]:
            raise ReviewError(f"{rel} changed while being copied into the "
                              f"review package")
        members[rel] = {"sha256": sha, "bytes": dst.stat().st_size}
        if rel.startswith("review/"):
            board_rows.append({"path": rel, "sha256": sha,
                               "bytes": members[rel]["bytes"],
                               "treatment": _board_treatment(rel),
                               "camera_id": _camera_id(rel)})
    packet = {
        "schema": REVIEW_PACKET_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "component_id": receipt.component_id,
        "gate": (gate if gate is not None else
                 catalog.visual_gate(receipt.component_id)
                 if receipt.component_id in catalog.COMPONENT_IDS
                 else catalog.ASSEMBLY_VISUAL_GATE),
        "candidate_id": receipt.candidate_id,
        "candidate_sha256": receipt.candidate_sha256,
        "iteration_id": receipt.iteration_id,
        "sequence": receipt.sequence,
        "parent_candidate_sha256": receipt.document.get("parent_candidate_sha256"),
        "defect_id": receipt.document.get("defect_id"),
        "what_changed": (
            "iteration zero: the first authored candidate from the bound "
            "sources" if receipt.sequence == 0 else
            f"correction of defect {receipt.document.get('defect_id')} over "
            f"the parent {str(receipt.document.get('parent_candidate_sha256'))[:12]}"),
        "boards": board_rows,
        "technical": dict(receipt.technical),
        "members": members,
        "produced_utc": _utc(),
    }
    packet_bytes = _json_bytes(packet)
    _write_exclusive(incoming / "review-packet.json", packet_bytes)
    members_with_packet = dict(members)
    members_with_packet["review-packet.json"] = {
        "sha256": _sha256_bytes(packet_bytes), "bytes": len(packet_bytes)}
    digest = _sha256_bytes(canonical_json(
        [[k, members_with_packet[k]["sha256"], members_with_packet[k]["bytes"]]
         for k in sorted(members_with_packet)]).encode("utf-8"))
    target = out_root / digest
    if target.exists():
        existing = rehash_review_package(target)
        if existing == digest:
            shutil.rmtree(incoming)
            return target, digest, packet
        raise ReviewError(f"a divergent review package sits at {target}")
    os.rename(incoming, target)
    if rehash_review_package(target) != digest:
        raise ReviewError(f"review package {target} does not rehash after publish")
    return target, digest, packet


def rehash_review_package(path: Path) -> str:
    """The digest recomputed from the members on disk."""
    path = Path(path)
    members = {}
    for dirpath, dirnames, filenames in os.walk(path):
        dirnames.sort()
        for name in sorted(filenames):
            full = Path(dirpath) / name
            rel = full.relative_to(path).as_posix()
            members[rel] = {"sha256": _sha256_file(full),
                            "bytes": full.stat().st_size}
    if "review-packet.json" not in members:
        raise ReviewError(f"{path} carries no review-packet.json")
    return _sha256_bytes(canonical_json(
        [[k, members[k]["sha256"], members[k]["bytes"]]
         for k in sorted(members)]).encode("utf-8"))


# --- the transaction -------------------------------------------------------------

def _operation_id(receipt: runner.IterationReceipt, plan_sha: str,
                  staging: str) -> str:
    return _sha256_bytes(canonical_json({
        "op": "inspect", "iteration_receipt_sha256": receipt.sha256,
        "candidate_sha256": receipt.candidate_sha256, "plan_sha256": plan_sha,
        "staging": staging}).encode("utf-8"))


def _journal_open(result_path: Path, operation_id: str, seed: dict) -> dict:
    """Exclusive-create the INCOMPLETE journal, or reopen an owned one."""
    if result_path.exists():
        doc = _read_json(result_path, "inspect result journal")
        if doc.get("status") == "COMPLETE":
            raise ReviewError(
                f"{result_path} is a COMPLETE inspect result; it is immutable "
                f"and a new inspection uses a fresh result path")
        if doc.get("operation_id") != operation_id:
            raise ReviewError(
                f"{result_path} journals a different operation "
                f"({str(doc.get('operation_id'))[:12]}); a retry must repeat "
                f"the exact inputs")
        return doc
    doc = dict(seed)
    doc.update({"schema": INSPECT_RESULT_SCHEMA, "status": "INCOMPLETE",
                "operation_id": operation_id})
    _write_exclusive(result_path, _json_bytes(doc))
    return doc


def inspect(plan, iteration_receipt, staging, out, result, *, repo_root,
            crash_after: str | None = None) -> ReviewOutcome:
    """The `inspect` verb. `crash_after` is a test hook that raises after
    the named publication boundary, to prove exact retry converges."""
    repo_root = Path(repo_root)
    plan_path = _abs(repo_root, plan)
    plan_doc = _read_json(plan_path, "component plan")
    plan_sha = _sha256_file(plan_path)
    component_id = plan_doc.get("component_id")
    foundation = load_foundation(repo_root)
    component = load_component_plan(component_id, repo_root, foundation)
    receipt = runner.load_receipt(iteration_receipt, repo_root=repo_root,
                                  require_staging=True)
    if receipt.component_id != component_id:
        raise ReviewError("the iteration receipt is for another component")
    if receipt.plan_sha256 != plan_sha:
        raise ReviewError("the iteration receipt was produced against a "
                          "different plan")
    _require_visual_clear(receipt, repo_root=repo_root)
    staging_path = _abs(repo_root, staging)
    if staging_path.resolve() != _abs(repo_root, receipt.staging_root).resolve():
        raise ReviewError(
            f"--staging {staging_path} is not the receipt's staging root "
            f"{receipt.staging_root}")
    gate = component.visual_gate
    request_id = (f"vr-{component_id}-{receipt.iteration_id}-"
                  f"{receipt.candidate_sha256[:8]}")
    selector_path = repo_root / Path(*REVIEW_SELECTORS_DIR.split("/")) / \
        f"{component_id}.json"
    expected_published = (f"{catalog.PACKAGE_ROOT}/{component_id}/"
                          f"<package-digest>")
    return file_visual_request(
        receipt, gate=gate, component_id=component_id, plan_path=plan_path,
        plan_sha=plan_sha, request_id=request_id,
        expected_published=expected_published, selector_path=selector_path,
        out=out, result=result, repo_root=repo_root, crash_after=crash_after)


def file_visual_request(receipt, *, gate, component_id, plan_path, plan_sha, request_id,
                        expected_published, selector_path, out, result, repo_root,
                        crash_after=None) -> ReviewOutcome:
    """Steps 1-5 of a visual request transaction: review package, tracked
    request, chronicle event, tracked receipt, selector, COMPLETE. Shared by
    `inspect` (component candidates) and the template review
    (`factory.preserve.templatereview`). `receipt` is a
    `runner.IterationReceipt` VALUE; checking it is the caller's business."""
    repo_root = Path(repo_root)
    from factory.qa import approval_readiness
    review_purpose = "shape_target" if getattr(receipt, "document", {}).get("schema") == "af-preserve-template-receipt/1" else "appearance"
    try:
        approval_readiness.require(repo_root, catalog.AVATAR_ID,
                                   receipt.candidate_sha256, component_id, purpose=review_purpose)
    except approval_readiness.NotReady as exc:
        raise ReviewError(str(exc)) from exc
    plan_path = _abs(repo_root, plan_path)
    selector_path = _abs(repo_root, selector_path)
    staging_path = _abs(repo_root, receipt.staging_root)
    out_root = _abs(repo_root, out)
    result_path = _abs(repo_root, result)
    operation_id = _operation_id(receipt, plan_sha, str(staging_path))
    evidence_dir = repo_root / Path(*VISUAL_EVIDENCE_DIR.split("/")) / request_id
    request_path = evidence_dir / "request.json"
    receipt_path = evidence_dir / "request-receipt.json"
    chronicle = Chronicle(repo_root, catalog.AVATAR_ID)
    journal = _journal_open(result_path, operation_id, {
        "request_id": request_id, "component_id": component_id, "gate": gate,
        "chronicle_path": _rel(repo_root, chronicle.path) if chronicle.path.is_file()
        else _rel_join(VISUAL_EVIDENCE_DIR.rsplit("/", 1)[0], "events.jsonl"),
        "iteration_receipt_path": _rel(repo_root, receipt.path),
        "iteration_receipt_sha256": receipt.sha256,
        "candidate_id": receipt.candidate_id,
        "candidate_sha256": receipt.candidate_sha256,
        "staging_path": str(staging_path),
        "expected_published_path": expected_published,
        "review_selector_path": _rel(repo_root, selector_path),
        "request_path": _rel_join(VISUAL_EVIDENCE_DIR, request_id, "request.json"),
        "request_sha256": "0" * 64,
        "request_receipt_path": _rel_join(VISUAL_EVIDENCE_DIR, request_id,
                                          "request-receipt.json"),
        "request_receipt_sha256": "0" * 64,
        "request_event_id": "pending",
        "review_package_path": "pending", "review_package_sha256": "0" * 64,
    })

    # 1. the review package (idempotent by digest)
    package_path = None
    if journal.get("review_package_path") not in (None, "pending"):
        candidate = _abs(repo_root, journal["review_package_path"])
        if candidate.is_dir() and rehash_review_package(candidate) == \
                journal["review_package_sha256"]:
            package_path = candidate
            package_digest = journal["review_package_sha256"]
            packet = _read_json(candidate / "review-packet.json", "review packet")
    if package_path is None:
        package_path, package_digest, packet = build_review_package(
            receipt, None, out_root, repo_root=repo_root,
            run_id=f"{request_id}-{operation_id[:8]}-{os.getpid()}", gate=gate)
        journal["review_package_path"] = str(package_path)
        journal["review_package_sha256"] = package_digest
        _replace_atomic(result_path, _json_bytes(journal))
    if crash_after == "review_package":
        raise RuntimeError("crash injected after the review package")

    packet_sha = _sha256_file(package_path / "review-packet.json")
    boards = packet["boards"]

    # 2. the tracked request (idempotent by content)
    request_doc = {
        "schema": REQUEST_SCHEMA,
        "avatar_id": catalog.AVATAR_ID, "lineage_id": catalog.LINEAGE_ID,
        "request_id": request_id, "operation_id": operation_id, "gate": gate,
        "component_id": component_id,
        "iteration_receipt_path": _rel(repo_root, receipt.path),
        "iteration_receipt_sha256": receipt.sha256,
        "iteration_id": receipt.iteration_id,
        "candidate_id": receipt.candidate_id,
        "candidate_sha256": receipt.candidate_sha256,
        "candidate_members": dict(receipt.members),
        "staging_path": str(staging_path),
        "expected_published_path": expected_published,
        "review_package_path": str(package_path),
        "review_package_sha256": package_digest,
        "review_packet_sha256": packet_sha,
        "boards": boards,
        "input_component_sha256s": [],
        "what_changed": packet["what_changed"],
        "requested_utc": journal.get("requested_utc") or _utc(),
        "requested_by": "lead",
    }
    _schema(request_doc, REQUEST_SCHEMA_FILE, "visual request")
    request_bytes = _json_bytes(request_doc)
    if request_path.exists():
        if request_path.read_bytes() != request_bytes:
            # the utc is the only field a retry cannot know; accept a
            # stored request whose other bindings are identical
            stored = _read_json(request_path, "visual request")
            if {k: v for k, v in stored.items() if k != "requested_utc"} != \
                    {k: v for k, v in request_doc.items() if k != "requested_utc"}:
                raise ReviewError(
                    f"{request_path} already exists with different bindings; "
                    f"a request is never rewritten")
            request_bytes = request_path.read_bytes()
            request_doc = stored
    else:
        _write_exclusive(request_path, request_bytes)
    journal["requested_utc"] = request_doc["requested_utc"]
    request_sha = _sha256_bytes(request_bytes)
    journal["request_sha256"] = request_sha
    _replace_atomic(result_path, _json_bytes(journal))
    if crash_after == "request":
        raise RuntimeError("crash injected after the request")

    # 3. the chronicle event (idempotent by event id)
    event = E.build(
        avatar_id=catalog.AVATAR_ID, event_type=EVENT_TYPE, actor_type="lead",
        status="VERIFIED",
        subject={"path": f"candidate:{receipt.candidate_id}",
                 "sha256": receipt.candidate_sha256},
        logical_key=f"visual:{request_id}",
        gate=gate, component_id=component_id, request_id=request_id, review_purpose=review_purpose,
        request_path=_rel(repo_root, request_path), request_sha256=request_sha,
        request_receipt_path=_rel(repo_root, receipt_path),
        review_package_sha256=package_digest, candidate_id=receipt.candidate_id,
        iteration_receipt_sha256=receipt.sha256,
        why="the Lead asks Gary for a scoped visual decision on exactly these "
            "bytes; the answer comes back only through the local-console "
            "ceremony and is never typed by a session")
    stamped, _created = chronicle.append_event(event, admitted_by="lead")
    journal["request_event_id"] = stamped["event_id"]
    journal["chronicle_path"] = _rel(repo_root, chronicle.path)
    _replace_atomic(result_path, _json_bytes(journal))
    if crash_after == "event":
        raise RuntimeError("crash injected after the chronicle event")

    # 4. the tracked receipt (idempotent by content)
    receipt_doc = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": catalog.AVATAR_ID, "lineage_id": catalog.LINEAGE_ID,
        "request_id": request_id, "operation_id": operation_id,
        "request_path": _rel(repo_root, request_path),
        "request_sha256": request_sha, "gate": gate,
        "component_id": component_id,
        "candidate_id": receipt.candidate_id,
        "candidate_sha256": receipt.candidate_sha256,
        "iteration_receipt_sha256": receipt.sha256,
        "review_package_sha256": package_digest,
        "review_packet_sha256": packet_sha,
        "boards": boards,
        "chronicle_event_id": stamped["event_id"],
        "chronicle_logical_key": f"visual:{request_id}",
        "received_utc": journal.get("received_utc") or _utc(),
    }
    _schema(receipt_doc, RECEIPT_SCHEMA_FILE, "visual request receipt")
    receipt_bytes = _json_bytes(receipt_doc)
    if receipt_path.exists():
        stored = _read_json(receipt_path, "request receipt")
        if {k: v for k, v in stored.items() if k != "received_utc"} != \
                {k: v for k, v in receipt_doc.items() if k != "received_utc"}:
            raise ReviewError(f"{receipt_path} exists with different bindings")
        receipt_bytes = receipt_path.read_bytes()
        receipt_doc = stored
    else:
        _write_exclusive(receipt_path, receipt_bytes)
    journal["received_utc"] = receipt_doc["received_utc"]
    journal["request_receipt_sha256"] = _sha256_bytes(receipt_bytes)
    if crash_after == "receipt":
        _replace_atomic(result_path, _json_bytes(journal))
        raise RuntimeError("crash injected after the receipt")

    # 5. the fixed local selector, then COMPLETE
    selector = {
        "schema": REVIEW_SELECTOR_SCHEMA,
        "component_id": component_id, "request_id": request_id, "gate": gate,
        "request_path": _rel(repo_root, request_path),
        "request_sha256": request_sha,
        "request_receipt_path": _rel(repo_root, receipt_path),
        "request_receipt_sha256": journal["request_receipt_sha256"],
        "iteration_receipt_path": _rel(repo_root, receipt.path),
        "iteration_receipt_sha256": receipt.sha256,
        "candidate_id": receipt.candidate_id,
        "candidate_sha256": receipt.candidate_sha256,
        "candidate_location": str(staging_path),
        "plan_path": _rel(repo_root, plan_path),
        "plan_sha256": plan_sha,
        "review_package_path": str(package_path),
        "review_package_sha256": package_digest,
        "inspect_result_path": str(result_path),
        "run_evidence_dir": str(result_path.parent.parent),
        "decision_result_path": str(result_path.parent / "visual-decision-result.json"),
        "freeze_result_path": str(result_path.parent / "freeze-result.json"),
        "operation_id": operation_id,
        "opened_utc": _utc(),
    }
    if selector_path.exists():
        stored = _read_json(selector_path, "review selector")
        if stored.get("request_id") != request_id:
            supersession = _supersession(repo_root, stored, receipt, component_id)
            if supersession is None:
                raise ReviewError(
                    f"{selector_path} already selects review {stored.get('request_id')}; "
                    f"one open review per component, and a selector is never "
                    f"silently replaced")
            # ON THE RECORD: the rejected review is archived beside the new
            # selector with what superseded it, and the correction that
            # produced this candidate is closed by the review it reached.
            archived = selector_path.with_name(
                f"{component_id}.{stored['request_id']}.superseded.json")
            old = dict(stored)
            old.update({"superseded_by": request_id, "superseded_utc": _utc(),
                        "superseded_why": supersession["why"]})
            _write_exclusive(archived, _json_bytes(old))
            selector["supersedes"] = supersession
            _replace_atomic(selector_path, _json_bytes(selector))
            _close_correction_selector(repo_root, component_id,
                                       supersession["defect_id"], request_id)
    else:
        _write_exclusive(selector_path, _json_bytes(selector))
    journal["status"] = "COMPLETE"
    _schema(journal, INSPECT_RESULT_SCHEMA_FILE, "inspect result")
    _replace_atomic(result_path, _json_bytes(journal))
    return ReviewOutcome(request_id, request_path, request_sha, receipt_path,
                         journal["request_receipt_sha256"], stamped["event_id"],
                         package_path, package_digest, result_path, selector_path)


REJECTING_RESPONSES = ("REJECT_VISUAL", "CHANGE_AGAIN")


def _supersession(repo_root: Path, stored: Mapping, receipt, component_id: str):
    """The one case a selector is replaced: the stored review was DECIDED
    with a rejecting response, and this candidate is the correction of
    exactly that rejected candidate under the open defect packet. Returns
    the supersession record, or None."""
    decision_path = Path(stored.get("decision_result_path") or "")
    if not decision_path.is_file():
        return None
    decision = _read_json(decision_path, "decision result")
    response = decision.get("response")
    if decision.get("status") != "COMPLETE" or response not in REJECTING_RESPONSES:
        return None
    response_rel = decision.get("response_receipt_path") or ""
    response_path = repo_root / Path(*str(response_rel).split("/")) if response_rel else None
    if response_path is None or not response_path.is_file():
        return None
    doc = receipt.document
    if int(receipt.sequence) < 1 or not doc.get("defect_id"):
        return None
    if doc.get("parent_candidate_sha256") != stored.get("candidate_sha256"):
        return None
    if not receipt.defect_path:
        return None
    packet = runner.load_defect(receipt.defect_path, repo_root=repo_root)
    if packet.parent_candidate_sha256 != stored.get("candidate_sha256") or \
            packet.target_component_id != component_id or \
            packet.defect_id != doc.get("defect_id"):
        return None
    return {"request_id": stored["request_id"], "response": response,
            "decision_event_id": decision.get("decision_event_id"),
            "decision_result_path": str(decision_path),
            "response_receipt_path": response_rel,
            "rejected_candidate_sha256": stored.get("candidate_sha256"),
            "defect_id": packet.defect_id,
            "defect_packet_path": _rel(repo_root, packet.path),
            "why": f"{response} on {stored['request_id']}; this candidate is "
                   f"the correction {packet.defect_id} of that rejected candidate"}


def _close_correction_selector(repo_root: Path, component_id: str, defect_id: str,
                               request_id: str) -> None:
    path = repo_root / "runtime" / "lord-z" / "corrections" / f"{component_id}.json"
    if not path.is_file():
        return
    sel = _read_json(path, "correction selector")
    if sel.get("defect_id") != defect_id or sel.get("closed"):
        return
    sel.update({"closed": True, "closed_by_request_id": request_id,
                "closed_utc": _utc(),
                "closed_why": "the corrected candidate reached its visual review"})
    _replace_atomic(path, _json_bytes(sel))


def _rel_join(*parts) -> str:
    return "/".join(p.strip("/") for p in parts)


# --- readers ----------------------------------------------------------------------

def load_request(path, *, repo_root) -> Mapping:
    path = _abs(repo_root, path)
    doc = _read_json(path, "visual request")
    _schema(doc, REQUEST_SCHEMA_FILE, "visual request")
    return MappingProxyType(doc)


def load_request_receipt(path, *, repo_root) -> Mapping:
    path = _abs(repo_root, path)
    doc = _read_json(path, "visual request receipt")
    _schema(doc, RECEIPT_SCHEMA_FILE, "visual request receipt")
    return MappingProxyType(doc)


def verify_request_pair(request_path, receipt_path, *, repo_root) -> dict:
    """Both tracked archives, rehashed, cross-bound, boards rehashed."""
    repo_root = Path(repo_root)
    request_path = _safe_under(repo_root, _abs(repo_root, request_path), "request")
    receipt_path = _safe_under(repo_root, _abs(repo_root, receipt_path), "receipt")
    request = load_request(request_path, repo_root=repo_root)
    receipt = load_request_receipt(receipt_path, repo_root=repo_root)
    request_sha = _sha256_file(request_path)
    problems = []
    if receipt["request_sha256"] != request_sha:
        problems.append("the receipt's request_sha256 does not match the request bytes")
    if receipt["request_id"] != request["request_id"]:
        problems.append("request and receipt name different request ids")
    for key in ("gate", "component_id", "candidate_id", "candidate_sha256",
                "iteration_receipt_sha256", "review_package_sha256",
                "review_packet_sha256", "operation_id"):
        if receipt.get(key) != request.get(key):
            problems.append(f"request and receipt disagree on {key}")
    if [dict(b) for b in receipt["boards"]] != [dict(b) for b in request["boards"]]:
        problems.append("request and receipt list different boards")
    package = Path(request["review_package_path"])
    if not package.is_dir():
        problems.append(f"review package {package} is absent")
    else:
        try:
            if rehash_review_package(package) != request["review_package_sha256"]:
                problems.append("the review package does not rehash to the request")
        except ReviewError as exc:
            problems.append(str(exc))
        for board in request["boards"]:
            member = package / Path(*board["path"].split("/"))
            if not member.is_file() or _sha256_file(member) != board["sha256"]:
                problems.append(f"board {board['path']} does not rehash")
        packet = package / "review-packet.json"
        if not packet.is_file() or _sha256_file(packet) != request["review_packet_sha256"]:
            problems.append("review-packet.json does not rehash to the request")
    if problems:
        raise ReviewError("the visual request pair is not intact: "
                          + "; ".join(problems), request_path, problems)
    return {"request": request, "receipt": receipt, "request_sha256": request_sha,
            "request_receipt_sha256": _sha256_file(receipt_path),
            "request_path": request_path, "request_receipt_path": receipt_path}
