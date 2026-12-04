"""Immutable, defect-driven component iterations.

THE ITERATION IS THE WORKING UNIT, for every region, garment and item:

    exact candidate -> readable renders and measurements
      -> one SPECIFIC visible defect -> one scoped correction
      -> matched rerender

`run_iteration` is that unit's producer side. `i000` takes the source
import and nothing else. Every `iNN` above zero takes the IMMEDIATELY
preceding receipt for the same component and a defect packet bound to
that exact parent, to a rejection Gary actually recorded, and to a
bounded mask; the correction module and its focused test must be
tracked in HEAD, the tracked tree must be clean, and both hashes are
bound into the receipt. A reused defect, a skipped sequence, a changed
plan or foundation, or a module whose declared mask differs from the
packet refuses BEFORE Blender is launched.

WHAT A DEFECT PACKET IS. `record_defect` accepts a rejection
(`REJECT_VISUAL` or `CHANGE_AGAIN`) whose observed candidate is either
the parent itself or a final assembly that lists the parent's exact
candidate among its inputs, plus a schema-valid correction spec with a
non-empty bounded mask. It derives the ONLY allowed module and test
paths from component, next sequence and slug; the caller cannot
substitute any path. It never takes a free candidate, actor, verdict,
digest, module or registry argument.

WHAT A WITHDRAWN ATTEMPT IS. A packet is consumed once, by the
candidate Gary is asked about. A candidate the Lead inspects and
withdraws on measured evidence BEFORE any visual request names it
(i002's first run: radii smooth within 4.7 mm, rings zig-zagging
57 mm because the slice centres followed the point density) is an
attempt, not a correction: `withdraw_candidate` records it beside its
receipt with the reason, the measurements and the boards seen, deletes
nothing, and the rerun binds every withdrawn attempt into its own
receipt and the packet's consumed marker. A request in
`chronicle/lord-z/visual-evidence` naming the candidate refuses the
withdrawal; a withdrawal that does not rehash to the marker's receipt
frees nothing.

WHAT THIS MODULE CANNOT DO. Record a visual decision, publish a
package, or freeze anything. Those are `visual` and `store`, and they
each check the resolver themselves.

NO bpy. The producer is injectable so the rules are proved without
Blender; the production producer launches the closed dispatcher
through `tools.lb_qa.run_stage` inside the held capacity-1 lease.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Callable, Mapping

from factory.components import catalog, store
from factory.components.contracts import (
    ComponentContractError,
    load_component_plan,
    load_foundation,
)
from factory.components.store import (  # noqa: F401  (re-exported)
    IterationContext,
    StoreError,
    begin_iteration,
)
from factory.motion.contracts import ContractError, validate_against

RECEIPT_SCHEMA = "af-component-iteration-receipt/1"
#: The STAGE's receipt, inside the staging; never the runner's final receipt.
STAGE_RECEIPT_NAME = "stage-receipt.json"
WITHDRAWN_SCHEMA = "af-component-candidate-withdrawn/1"
CONSUMED_SCHEMA = "af-component-defect-consumed/1"
VISUAL_EVIDENCE_DIR = "chronicle/lord-z/visual-evidence"
DEFECT_SCHEMA = "af-component-defect/1"
CORRECTION_SPEC_SCHEMA = "af-component-correction-spec/1"
DEFECT_SCHEMA_FILE = "af-component-defect-1.schema.json"
CORRECTION_SPEC_SCHEMA_FILE = "af-component-correction-spec-1.schema.json"

DISPATCHER_PATH = "blender_scripts/authoring/lord_z_component_stage.py"
WRITER_CENSUS_TEST_PATH = "tests/unit/supervisor/test_blend_write_paths.py"
ITERATIONS_DIR = "blender_scripts/authoring/lord_z/iterations"
ITERATION_TESTS_DIR = "tests/unit/avatar/lord_z_iterations"

_ITERATION_RE = re.compile(r"^i(\d{3})$")
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,47}$")
_MASK_DECL_RE = re.compile(r'^MUTABLE_MASK_SHA256\s*=\s*"([0-9a-f]{64})"\s*$',
                           re.MULTILINE)

REJECTING_VERDICTS = ("REJECT_VISUAL", "CHANGE_AGAIN")


class IterationError(ContractError):
    """An iteration this runner refuses. Nothing was launched."""


@dataclass(frozen=True, slots=True)
class DefectPacket:
    observed_candidate_sha256: str
    parent_candidate_sha256: str
    target_component_id: str
    defect_id: str
    visible_defect: str
    camera_ids: tuple[str, ...]
    mutable_mask_path: str
    mutable_mask_sha256: str
    protected_neighbor_hashes: Mapping[str, str]
    intended_visible_change: str
    iteration_module_path: str
    iteration_test_path: str
    dispatcher_path: str
    writer_census_test_path: str
    next_sequence: int
    path: Path


@dataclass(frozen=True, slots=True)
class CorrectionReceipt:
    input_sha256: str
    output_sha256: str
    defect_id: str
    changed_vertices: tuple[int, ...]
    unexplained_vertices_outside_mask: int


@dataclass(frozen=True, slots=True)
class IterationReceipt:
    path: Path
    sha256: str
    component_id: str
    sequence: int
    iteration_id: str
    candidate_id: str
    candidate_sha256: str
    input_sha256: str
    plan_sha256: str
    foundation_sha256: str
    staging_root: str
    members: Mapping[str, Mapping[str, object]]
    technical: Mapping[str, Mapping[str, object]]
    parent_receipt_path: str | None
    defect_path: str | None
    producer_git_sha: str
    document: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class CorrectionSpec:
    path: Path
    component_id: str
    defect_slug: str
    visible_defect: str
    intended_visible_change: str
    camera_ids: tuple[str, ...]
    mutable_mask: Mapping[str, tuple]

    @property
    def mask_path(self) -> Path:
        return self.path


@dataclass(frozen=True, slots=True)
class RejectedVisual:
    """A rejection Gary recorded, as the review module reads it back."""
    request_id: str
    gate: str
    candidate_id: str
    candidate_sha256: str
    verdict: str
    request_path: str
    request_sha256: str
    response_path: str
    response_sha256: str
    input_component_sha256s: tuple[str, ...] = ()
    camera_ids: tuple[str, ...] = ()


# --- git ---------------------------------------------------------------------------

class RepoGit:
    """The three facts the runner binds, asked of the real repository."""

    def __init__(self, repo_root):
        self.repo_root = Path(repo_root)

    def _run(self, *args):
        from factory.gitenv import git_env
        done = subprocess.run(["git", *args], cwd=str(self.repo_root),
                              capture_output=True, text=True, timeout=60,
                              env=git_env())
        if done.returncode != 0:
            raise IterationError(
                f"git {' '.join(args)} failed in {self.repo_root}: "
                f"{done.stderr.strip()[:200]}")
        return done.stdout

    def head_sha(self) -> str:
        return self._run("rev-parse", "HEAD").strip()

    def is_tracked(self, rel: str) -> bool:
        done = subprocess.run(["git", "ls-files", "--error-unmatch", "--", rel],
                              cwd=str(self.repo_root), capture_output=True,
                              text=True)
        return done.returncode == 0

    def tracked_tree_dirty(self) -> bool:
        # `git diff HEAD` rather than `status --porcelain`: fifteen files
        # here are permanently ` M` from line-ending cache drift
        return bool(self._run("diff", "HEAD", "--name-only").strip())


# --- helpers ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read_json(path: Path, what: str) -> dict:
    if not Path(path).is_file():
        raise IterationError(f"{what} is absent: {path}")
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IterationError(f"{what} unreadable: {exc}") from exc


def _schema(doc, schema_file: str, what: str) -> None:
    schema_root = Path(__file__).resolve().parents[2]
    try:
        validate_against(doc, schema_file, schema_root, path=what)
    except ContractError as exc:
        raise IterationError(
            f"{what} violates {schema_file}: " + "; ".join(exc.problems or
                                                         [str(exc)]),
            what, exc.problems) from exc


def _rel(repo_root, path) -> str:
    try:
        return PurePosixPath(Path(path).resolve().relative_to(
            Path(repo_root).resolve())).as_posix()
    except ValueError:
        return PurePosixPath(Path(path).resolve()).as_posix()


def _abs(repo_root, path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else Path(repo_root) / p


def _write_exclusive(path: Path, doc) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n").encode("utf-8")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    return data


def _python_ident(component_id: str) -> str:
    return re.sub(r"[^a-z0-9]", "_", component_id.lower())


def _slug_ident(slug: str) -> str:
    return re.sub(r"[^a-z0-9]", "_", slug.lower())


# --- receipts -------------------------------------------------------------------------

def load_receipt(path, *, repo_root, require_staging: bool = False
                 ) -> IterationReceipt:
    path = _abs(repo_root, path)
    doc = _read_json(path, "iteration receipt")
    if doc.get("schema") != RECEIPT_SCHEMA:
        raise IterationError(f"{path} is not an {RECEIPT_SCHEMA} receipt")
    for key in ("component_id", "sequence", "iteration_id", "candidate_id",
                "candidate_sha256", "input_sha256", "plan_sha256",
                "foundation_sha256", "staging_root", "members", "technical",
                "producer_git_sha"):
        if key not in doc:
            raise IterationError(f"receipt {path} lacks {key}")
    if require_staging:
        staging = _abs(repo_root, doc["staging_root"])
        if not staging.is_dir():
            raise IterationError(f"staging {staging} is absent; the receipt "
                                 f"names bytes that are not there")
        for rel, row in doc["members"].items():
            member = staging / Path(*rel.split("/"))
            if not member.is_file():
                raise IterationError(f"member {rel} is missing from {staging}")
            if _sha256_file(member) != row["sha256"]:
                raise IterationError(
                    f"member {rel} does not rehash to the receipt's sha256")
    return IterationReceipt(
        path=path, sha256=_sha256_file(path), component_id=doc["component_id"],
        sequence=int(doc["sequence"]), iteration_id=doc["iteration_id"],
        candidate_id=doc["candidate_id"], candidate_sha256=doc["candidate_sha256"],
        input_sha256=doc["input_sha256"], plan_sha256=doc["plan_sha256"],
        foundation_sha256=doc["foundation_sha256"],
        staging_root=doc["staging_root"],
        members=MappingProxyType(dict(doc["members"])),
        technical=MappingProxyType(dict(doc["technical"])),
        parent_receipt_path=doc.get("parent_receipt_path"),
        defect_path=doc.get("defect_path"),
        producer_git_sha=doc["producer_git_sha"],
        document=MappingProxyType(doc))


# --- correction specs and defects ---------------------------------------------------------

def load_correction_spec(path) -> CorrectionSpec:
    path = Path(path)
    doc = _read_json(path, "correction spec")
    _schema(doc, CORRECTION_SPEC_SCHEMA_FILE, "correction spec")
    mask = doc["mutable_mask"]
    if not (mask.get("vertex_ids") or mask.get("material_slots")
            or mask.get("interface_ids")):
        raise IterationError(
            "the correction spec's mutable_mask is empty; a correction "
            "without a bounded mask is not scoped")
    if not _SLUG_RE.match(doc["defect_slug"]):
        raise IterationError(f"defect_slug {doc['defect_slug']!r} is not safe")
    return CorrectionSpec(
        path=path, component_id=doc["component_id"],
        defect_slug=doc["defect_slug"], visible_defect=doc["visible_defect"],
        intended_visible_change=doc["intended_visible_change"],
        camera_ids=tuple(doc.get("camera_ids") or ()),
        mutable_mask=MappingProxyType({k: tuple(v) for k, v in mask.items()}))


def derived_paths(component_id: str, next_sequence: int, slug: str) -> dict:
    comp = _python_ident(component_id)
    ident = _slug_ident(slug)
    return {
        "iteration_module_path":
            f"{ITERATIONS_DIR}/{comp}/i{next_sequence:03d}_{ident}.py",
        "iteration_test_path":
            f"{ITERATION_TESTS_DIR}/test_{comp}_i{next_sequence:03d}_{ident}.py",
        "dispatcher_path": DISPATCHER_PATH,
        "writer_census_test_path": WRITER_CENSUS_TEST_PATH,
    }


def record_defect(rejected_visual: RejectedVisual,
                  parent_receipt: IterationReceipt,
                  correction_spec: CorrectionSpec, *, repo_root, out,
                  protected_neighbor_hashes=None) -> DefectPacket:
    """Freeze the one defect the next iteration may correct."""
    if rejected_visual.verdict not in REJECTING_VERDICTS:
        raise IterationError(
            f"a defect is recorded only against REJECT_VISUAL or "
            f"CHANGE_AGAIN; the response is {rejected_visual.verdict!r}")
    observed = rejected_visual.candidate_sha256
    if observed != parent_receipt.candidate_sha256:
        if rejected_visual.gate != catalog.ASSEMBLY_VISUAL_GATE:
            raise IterationError(
                f"the rejection's observed candidate {observed[:12]} is not "
                f"the parent receipt's candidate "
                f"{parent_receipt.candidate_sha256[:12]}")
        if parent_receipt.candidate_sha256 not in \
                rejected_visual.input_component_sha256s:
            raise IterationError(
                f"the assembly rejection does not list this component's "
                f"candidate {parent_receipt.candidate_sha256[:12]} among its "
                f"twelve inputs; a defect may target only a member")
    if correction_spec.component_id != parent_receipt.component_id:
        raise IterationError(
            f"the correction spec is for component "
            f"{correction_spec.component_id!r}; the parent receipt is "
            f"{parent_receipt.component_id!r}")
    next_sequence = parent_receipt.sequence + 1
    paths = derived_paths(parent_receipt.component_id, next_sequence,
                          correction_spec.defect_slug)
    mask_sha = _sha256_file(correction_spec.mask_path)
    defect_id = (f"defect-{parent_receipt.component_id}-i{next_sequence:03d}-"
                 f"{correction_spec.defect_slug}-{observed[:8]}")
    doc = {
        "schema": DEFECT_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "defect_id": defect_id,
        "target_component_id": parent_receipt.component_id,
        "observed_candidate_sha256": observed,
        "observed_candidate_id": rejected_visual.candidate_id,
        "observed_gate": rejected_visual.gate,
        "parent_candidate_sha256": parent_receipt.candidate_sha256,
        "parent_candidate_id": parent_receipt.candidate_id,
        "parent_receipt_path": _rel(repo_root, parent_receipt.path),
        "parent_receipt_sha256": parent_receipt.sha256,
        "parent_sequence": parent_receipt.sequence,
        "next_sequence": next_sequence,
        "next_iteration_id": f"i{next_sequence:03d}",
        "request_id": rejected_visual.request_id,
        "request_path": rejected_visual.request_path,
        "request_sha256": rejected_visual.request_sha256,
        "response_path": rejected_visual.response_path,
        "response_sha256": rejected_visual.response_sha256,
        "response_verdict": rejected_visual.verdict,
        "visible_defect": correction_spec.visible_defect,
        "intended_visible_change": correction_spec.intended_visible_change,
        "camera_ids": list(correction_spec.camera_ids
                           or rejected_visual.camera_ids),
        "mutable_mask": {k: list(v) for k, v in
                         correction_spec.mutable_mask.items()},
        "mutable_mask_path": _rel(repo_root, correction_spec.mask_path),
        "mutable_mask_sha256": mask_sha,
        "correction_spec_sha256": mask_sha,
        "plan_sha256": parent_receipt.plan_sha256,
        "foundation_sha256": parent_receipt.foundation_sha256,
        "protected_neighbor_hashes": dict(protected_neighbor_hashes or {}),
        **paths,
    }
    # a correction of an already-frozen component must advance the
    # selector by CAS against exactly this digest
    current_selector = store.selector_path(repo_root, parent_receipt.component_id)
    if current_selector.exists():
        doc["prior_selector_path"] = _rel(repo_root, current_selector)
        doc["prior_selector_sha256"] = _sha256_file(current_selector)
    _schema(doc, DEFECT_SCHEMA_FILE, "defect packet")
    out = _abs(repo_root, out)
    try:
        _write_exclusive(out, doc)
    except FileExistsError:
        raise IterationError(f"defect packet {out} already exists; a defect "
                             f"is recorded once") from None
    return DefectPacket(
        observed, parent_receipt.candidate_sha256,
        parent_receipt.component_id, defect_id,
        correction_spec.visible_defect, tuple(doc["camera_ids"]),
        doc["mutable_mask_path"], mask_sha,
        MappingProxyType(dict(doc["protected_neighbor_hashes"])),
        correction_spec.intended_visible_change,
        paths["iteration_module_path"], paths["iteration_test_path"],
        DISPATCHER_PATH, WRITER_CENSUS_TEST_PATH, next_sequence, out)


def load_defect(path, *, repo_root) -> DefectPacket:
    path = _abs(repo_root, path)
    doc = _read_json(path, "defect packet")
    _schema(doc, DEFECT_SCHEMA_FILE, "defect packet")
    return DefectPacket(
        doc["observed_candidate_sha256"], doc["parent_candidate_sha256"],
        doc["target_component_id"], doc["defect_id"], doc["visible_defect"],
        tuple(doc["camera_ids"]), doc["mutable_mask_path"],
        doc["mutable_mask_sha256"],
        MappingProxyType(dict(doc["protected_neighbor_hashes"])),
        doc["intended_visible_change"], doc["iteration_module_path"],
        doc["iteration_test_path"], doc["dispatcher_path"],
        doc["writer_census_test_path"], int(doc["next_sequence"]), path)


def authorize_correction(context: IterationContext, *, defect_path
                         ) -> DefectPacket:
    if not defect_path:
        raise IterationError(
            f"iteration i{context.sequence:03d} of {context.component_id} "
            f"needs a frozen defect packet; a correction without one is "
            f"refused")
    packet = load_defect(defect_path, repo_root=context.output_dir.parents[4])
    if packet.target_component_id != context.component_id:
        raise IterationError("the defect packet targets another component")
    if packet.next_sequence != context.sequence:
        raise IterationError("the defect packet binds another sequence")
    return packet


# --- the producer -------------------------------------------------------------------------

def _consumed_marker(defect_path: Path) -> Path:
    return defect_path.with_name(defect_path.name + ".consumed.json")


def _withdrawal_path(receipt_path: Path) -> Path:
    return receipt_path.with_name(receipt_path.stem + ".withdrawn.json")


def _write_replacing(path: Path, doc) -> bytes:
    """A whole-file replacement of a marker: written beside it, fsynced,
    then renamed over the old bytes so a crash leaves one or the other."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False)
            + "\n").encode("utf-8")
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return data


def _requests_naming(candidate_sha256: str, repo_root: Path) -> list:
    """Every tracked visual request that names this candidate."""
    root = repo_root / Path(*VISUAL_EVIDENCE_DIR.split("/"))
    found = []
    if not root.is_dir():
        return found
    for request in sorted(root.glob("*/request.json")):
        try:
            doc = json.loads(request.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            found.append(_rel(repo_root, request))      # unreadable counts as asked
            continue
        if doc.get("candidate_sha256") == candidate_sha256:
            found.append(_rel(repo_root, request))
    return found


def withdraw_candidate(receipt_path, *, repo_root, reason: str, measured: Mapping,
                       boards) -> Path:
    """The Lead withdraws a produced candidate nobody has been asked
    about: the boards showed the defect its packet exists to remove."""
    repo_root = Path(repo_root)
    receipt = load_receipt(receipt_path, repo_root=repo_root, require_staging=True)
    if not str(reason or "").strip():
        raise IterationError("a withdrawal states its reason")
    if not measured or not isinstance(measured, Mapping):
        raise IterationError("a withdrawal carries the measurements that decided it")
    boards = [Path(b) for b in (boards or [])]
    if not boards:
        raise IterationError("a withdrawal names the boards the Lead saw")
    rows = []
    for board in boards:
        if not board.is_file():
            raise IterationError(f"board {board} is not a file")
        rows.append({"path": _rel(repo_root, board), "sha256": _sha256_file(board)})
    asked = _requests_naming(receipt.candidate_sha256, repo_root)
    if asked:
        raise IterationError(
            f"candidate {receipt.candidate_sha256[:12]} has been asked about "
            f"({', '.join(asked)}); a requested candidate is Gary's to reject")
    out = _withdrawal_path(receipt.path)
    if out.exists():
        raise IterationError(f"{out} already withdraws this candidate")
    doc = {
        "schema": WITHDRAWN_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "actor_type": "lead",
        "withdrawn_utc": _utc_now(),
        "component_id": receipt.component_id,
        "iteration_id": receipt.iteration_id,
        "sequence": receipt.sequence,
        "candidate_id": receipt.candidate_id,
        "candidate_sha256": receipt.candidate_sha256,
        "iteration_receipt_path": _rel(repo_root, receipt.path),
        "iteration_receipt_sha256": receipt.sha256,
        "defect_path": receipt.defect_path,
        "staging_root": receipt.staging_root,
        "reason": str(reason).strip(),
        "measured": dict(measured),
        "boards": rows,
        "deleted": [],
    }
    _write_exclusive(out, doc)
    return out


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _withdrawn_attempts(marker_path: Path, repo_root: Path, defect_id: str) -> list:
    """The consumed marker's attempts, every one withdrawn, or refuse."""
    marker = _read_json(marker_path, "consumed marker")
    if marker.get("schema") != CONSUMED_SCHEMA or marker.get("defect_id") != defect_id:
        raise IterationError(f"{marker_path} is not this defect's consumed marker")
    consumer = _abs(repo_root, marker.get("consumed_by_receipt") or "")
    if not consumer.is_file():
        raise IterationError(
            f"defect {defect_id} was already consumed by an iteration; a "
            f"defect is corrected once, and a reused packet is refused")
    withdrawal = _withdrawal_path(consumer)
    if not withdrawal.is_file():
        raise IterationError(
            f"defect {defect_id} was already consumed by an iteration; a "
            f"defect is corrected once, and a reused packet is refused")
    wdoc = _read_json(withdrawal, "withdrawal")
    consumed_doc = _read_json(consumer, "consuming receipt")
    candidate_sha = str(consumed_doc.get("candidate_sha256"))
    if wdoc.get("schema") != WITHDRAWN_SCHEMA \
            or wdoc.get("iteration_receipt_sha256") != _sha256_file(consumer) \
            or wdoc.get("candidate_sha256") != candidate_sha \
            or marker.get("candidate_sha256", candidate_sha) != candidate_sha \
            or wdoc.get("iteration_receipt_path") != marker.get("consumed_by_receipt"):
        raise IterationError(
            f"defect {defect_id} was already consumed, and {withdrawal} does not "
            f"withdraw that consuming receipt; the packet stays consumed")
    if _requests_naming(candidate_sha, repo_root):
        raise IterationError(
            f"defect {defect_id} was consumed by a candidate Gary has been asked "
            f"about; the packet stays consumed")
    attempts = list(marker.get("withdrawn_attempts") or [])
    attempts.append({
        "iteration_receipt_path": marker["consumed_by_receipt"],
        "iteration_receipt_sha256": wdoc["iteration_receipt_sha256"],
        "candidate_id": consumed_doc.get("candidate_id"),
        "candidate_sha256": candidate_sha,
        "withdrawal_path": _rel(repo_root, withdrawal),
        "withdrawal_sha256": _sha256_file(withdrawal),
        "reason": wdoc.get("reason"),
    })
    return attempts


def production_producer(job: dict) -> dict:
    """Launch the closed dispatcher inside the held capacity-1 lease.

    Refuses -- BEFORE the job file is written -- without a live Lord Z
    `writer` iteration whose OPEN plan still binds this job's product,
    lineage, the live final target and (if the job has one) its subject,
    and whose lesson set is still current
    (factory/chronicle/iteration.py).

    The job file carries the canonical WORK the project package derives for
    its action (region, derivation, construction source with its path,
    objects and appearance sources, acceptance), stamped here and never
    overwritten; the gate then requires it to equal what the plan bound.
    `lb_qa.run_stage` runs the source postflight on the child's artifacts,
    so a zero exit code without consumption proof comes back `ok: False`."""
    from factory.qa import packet_guard as _PG
    _PG.assert_mapping_inputs(job, repo_root=job.get("repo_root"), what="production_producer job")
    import sys
    repo_root = Path(job["repo_root"])
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from factory.chronicle import iteration as lessons_iteration
    job = lessons_iteration.stamp_work(repo_root, job)
    lessons_iteration.require_open(
        repo_root, "lord-z", kind="writer",
        expect=lessons_iteration.job_expectations(repo_root, job))
    from tools import lb_qa
    job_path = Path(job["staging"]).parent / f"{Path(job['staging']).name}.job.json"
    _write_exclusive(job_path, job)
    result = lb_qa.run_stage("lord_z_component_stage", ["--job", str(job_path)],
                             timeout=int(job.get("timeout", 7200)), quiet=False)
    # the derivation the package stamped into the job the boundary judged;
    # the runner needs it to know whether NOT_APPLICABLE can ever be
    # acceptable (READ_ONLY only) and whether a stage receipt is owed
    return {**result, "derivation": job.get("derivation"),
            "job_path": str(job_path)}


def _bind_stage_receipt(result, stage_receipt_path: Path, receipt_path: Path, *,
                        staging: Path, repo_root) -> dict:
    """The final receipt's binding of the STAGE's receipt, or refuse.

    Adoptable only when the launch boundary's source postflight says PASS;
    NOT_APPLICABLE only for READ_ONLY work (which consumes no source). A
    derivation the producer did not report is treated as geometry: a stage
    receipt is then owed, and it is bound by path and sha256."""
    postflight = result.get("source_postflight")
    verdict = postflight.get("verdict") if isinstance(postflight, dict) else None
    derivation = result.get("derivation")
    if not (verdict == "PASS"
            or (verdict == "NOT_APPLICABLE" and derivation == "READ_ONLY")):
        raise IterationError(
            f"the stage's source postflight is {verdict!r} for derivation "
            f"{derivation!r}; only PASS (or NOT_APPLICABLE for READ_ONLY work) "
            f"is adoptable. Its output is preserved at {staging} and no "
            f"receipt is written")
    if receipt_path.exists():
        raise IterationError(
            f"receipt {receipt_path} appeared while the producer ran; "
            f"something other than this runner wrote the final receipt path "
            f"(the stage's receipt is {stage_receipt_path}). It is left as "
            f"found and nothing is adopted")
    if stage_receipt_path.is_file():
        stage = {"path": _rel(repo_root, stage_receipt_path),
                 "sha256": _sha256_file(stage_receipt_path)}
    elif derivation == "READ_ONLY":
        stage = None
    else:
        raise IterationError(
            f"no stage receipt at {stage_receipt_path} for derivation "
            f"{derivation!r}; a geometry stage's receipt is what the "
            f"postflight judged, and a final receipt that cannot bind it "
            f"adopts nothing. Its output is preserved at {staging}")
    return {"stage_receipt": stage,
            "stage_derivation": derivation,
            "source_postflight": {
                "verdict": verdict,
                "problems": list(postflight.get("problems") or [])}}


def run_iteration(plan, iteration: str, source_import, *, staging, receipt_out,
                  repo_root, parent_receipt=None, defect=None,
                  producer: Callable[[dict], dict] = production_producer,
                  git=None, timeout: int = 7200) -> IterationReceipt:
    """Produce one candidate into a fresh staging namespace, or refuse."""
    repo_root = Path(repo_root)
    git = git or RepoGit(repo_root)
    match = _ITERATION_RE.match(str(iteration))
    if not match:
        raise IterationError(f"iteration must be iNNN, not {iteration!r}")
    sequence = int(match.group(1))
    if sequence == 0 and (parent_receipt or defect):
        raise IterationError(
            "iteration i000 forbids --parent-receipt and --defect; it starts "
            "from the source import and nothing else")
    if sequence > 0 and not (parent_receipt and defect):
        raise IterationError(
            f"iteration {iteration} requires both --parent-receipt (the "
            f"immediately preceding receipt) and --defect (the frozen packet)")

    plan_path = _abs(repo_root, plan)
    plan_doc = _read_json(plan_path, "component plan")
    component_id = plan_doc.get("component_id")
    try:
        foundation = load_foundation(repo_root)
        component = load_component_plan(component_id, repo_root, foundation)
    except ComponentContractError as exc:
        raise IterationError(f"plan cannot be loaded: {exc}") from exc
    plan_sha = _sha256_file(plan_path)

    source_path = _abs(repo_root, source_import)
    source_doc = _read_json(source_path, "source import pin")
    if not source_doc.get("package_digest"):
        raise IterationError("the source import pin names no package_digest")
    source_sha = _sha256_file(source_path)

    parent = None
    packet = None
    module_sha = test_sha = None
    withdrawn_attempts = []
    if sequence > 0:
        parent = load_receipt(parent_receipt, repo_root=repo_root)
        if parent.component_id != component_id:
            raise IterationError("the parent receipt is for another component")
        if parent.sequence != sequence - 1:
            raise IterationError(
                f"the parent receipt is sequence {parent.sequence}; {iteration} "
                f"requires the immediately preceding sequence {sequence - 1}")
        if parent.plan_sha256 != plan_sha:
            raise IterationError(
                "the component plan changed since the parent iteration; a "
                "correction may not run against a different plan")
        if parent.foundation_sha256 != foundation.sha256:
            raise IterationError("the foundation changed since the parent")
        packet = load_defect(defect, repo_root=repo_root)
        if packet.target_component_id != component_id:
            raise IterationError("the defect packet targets another component")
        if packet.parent_candidate_sha256 != parent.candidate_sha256:
            raise IterationError(
                "the defect packet binds a different parent candidate")
        if packet.next_sequence != sequence:
            raise IterationError(
                f"the defect packet binds sequence {packet.next_sequence}, "
                f"not {sequence}")
        withdrawn_attempts = []
        if _consumed_marker(packet.path).exists():
            withdrawn_attempts = _withdrawn_attempts(
                _consumed_marker(packet.path), repo_root, packet.defect_id)
        for label, rel in (("module", packet.iteration_module_path),
                           ("test", packet.iteration_test_path)):
            path = repo_root / Path(*rel.split("/"))
            if not path.is_file():
                raise IterationError(f"the correction {label} {rel} is absent")
            if not git.is_tracked(rel):
                raise IterationError(
                    f"the correction {label} {rel} is not tracked in HEAD; "
                    f"a correction runs only from committed code")
        module_path = repo_root / Path(*packet.iteration_module_path.split("/"))
        declared = _MASK_DECL_RE.search(module_path.read_text(encoding="utf-8"))
        if not declared or declared.group(1) != packet.mutable_mask_sha256:
            raise IterationError(
                f"the correction module must declare MUTABLE_MASK_SHA256 = "
                f"\"{packet.mutable_mask_sha256}\" exactly; it declares "
                f"{declared.group(1) if declared else None!r}. A module "
                f"whose mask differs from the packet is not the correction "
                f"the packet authorised")
        module_sha = _sha256_file(module_path)
        test_sha = _sha256_file(repo_root / Path(*packet.iteration_test_path.split("/")))

    # predecessor pins: every dependency must resolve and rehash
    predecessors = {}
    for dep in component.depends_on:
        sel = store.selector_path(repo_root, dep)
        try:
            frozen = store.resolve_component(sel, repo_root=repo_root)
        except StoreError as exc:
            raise IterationError(
                f"predecessor {dep} has no verified frozen package "
                f"({sel}): {exc}; {component_id} cannot run before it") from exc
        predecessors[dep] = {"candidate_id": frozen.candidate_id,
                             "candidate_sha256": frozen.candidate_sha256,
                             "package_digest": frozen.package_digest,
                             "version_pin_sha256": frozen.version_pin_sha256}

    if git.tracked_tree_dirty():
        raise IterationError(
            "the tracked tree must be clean before a producer runs; the "
            "receipt binds HEAD and a dirty tree is not HEAD")
    head = git.head_sha()

    staging = _abs(repo_root, staging)
    receipt_path = _abs(repo_root, receipt_out)
    if receipt_path.exists():
        raise IterationError(f"receipt {receipt_path} already exists; a retry "
                             f"uses a fresh namespace")
    if staging.exists():
        raise IterationError(f"staging {staging} already exists; a retry uses "
                             f"a fresh namespace")
    # TWO RECEIPTS, TWO FILES (record_not_live
    # `stage_receipt_is_not_the_final_receipt`). The stage writes ITS
    # receipt inside the staging, where the launch boundary's postflight
    # reads it; the runner's final receipt lives outside the staging, so no
    # stage can be told to write it and no member walk can swallow it.
    stage_receipt_path = staging / STAGE_RECEIPT_NAME
    try:
        receipt_path.resolve().relative_to(staging.resolve())
    except ValueError:
        pass
    else:
        raise IterationError(
            f"receipt {receipt_path} is inside the staging {staging}; the "
            f"staging is the stage's namespace (its receipt is "
            f"{stage_receipt_path}), and the runner's final receipt must be "
            f"a different file outside it")
    staging.mkdir(parents=True, exist_ok=False)

    input_sha = parent.candidate_sha256 if parent else source_doc["package_digest"]
    job = {
        "schema": "af-lord-z-blender-job/1",
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "action": "author-component",
        "component": component_id,
        "iteration": iteration,
        "sequence": sequence,
        "repo_root": str(repo_root),
        "plan_path": _rel(repo_root, plan_path),
        "plan_sha256": plan_sha,
        "foundation_sha256": foundation.sha256,
        "source_import_path": _rel(repo_root, source_path),
        "source_import_sha256": source_sha,
        "source_import": source_doc,
        "input_sha256": input_sha,
        "parent_receipt_path": (_rel(repo_root, parent.path) if parent else None),
        "parent_staging_root": (parent.staging_root if parent else None),
        "defect_path": (_rel(repo_root, packet.path) if packet else None),
        "defect_id": (packet.defect_id if packet else None),
        "predecessors": predecessors,
        "staging": str(staging),
        # the STAGE's receipt, never the runner's final one
        "receipt": str(stage_receipt_path),
        # ties the stage's receipt and proof to THIS launch (sourcegate)
        "operation_id": f"lord-z-{component_id}-{iteration}-{staging.name}",
        "snapshots": [],
        "timeout": timeout,
    }
    result = producer(job)
    postflight = (result or {}).get("source_postflight")
    if isinstance(postflight, dict) and postflight.get("verdict") == "FAIL":
        raise IterationError(
            f"the stage's source postflight is 'FAIL': "
            + "; ".join(str(p) for p in (postflight.get("problems") or []))
            + f"; its output is preserved at {staging} and no receipt is written")
    if not result or not result.get("ok"):
        raise IterationError(
            f"the producer failed (returncode {result.get('returncode') if result else None}); "
            f"its partial output is preserved at {staging} and no receipt is "
            f"written")
    if result.get("transaction_attestation") != "PASS":
        raise IterationError(
            f"the producer's transaction attestation is "
            f"{result.get('transaction_attestation')!r}, not PASS; an "
            f"unattested candidate gets no receipt")
    stage_binding = _bind_stage_receipt(result, stage_receipt_path, receipt_path,
                                        staging=staging, repo_root=repo_root)

    members = store._walk_members(staging)
    if "candidate.blend" not in members:
        raise IterationError(f"the producer wrote no candidate.blend into {staging}")
    technical_path = staging / "technical.json"
    technical = (_read_json(technical_path, "technical results")
                 if technical_path.is_file() else {})
    # every row PRESENT must be evidence-bound (spec 9): the evidence file
    # exists under the staging, is sealed, rehashes to the row's digest and
    # supports PASS. A bare status string is refused and NO receipt is
    # written; the staging stays as a failed attempt, as today.
    from factory.preserve import receipts as _receipts
    from factory.preserve.refusals import Refused as _Refused
    try:
        _receipts.validate_rows(technical, staging)
    except _Refused as exc:
        raise IterationError(
            f"the producer's technical rows are not evidence-bound ({exc.code}: {exc.why}); "
            f"its output is preserved at {staging} and no receipt is written") from exc
    projection = {"schema": store.MANIFEST_SCHEMA, "component_id": component_id,
                  "sequence": sequence, "input_sha256": input_sha,
                  "foundation_sha256": foundation.sha256, "members": members}
    candidate_id = store.candidate_id_for(component_id, sequence, projection)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "component_id": component_id,
        "sequence": sequence,
        "iteration_id": iteration,
        "candidate_id": candidate_id,
        "candidate_sha256": members["candidate.blend"]["sha256"],
        "input_sha256": input_sha,
        "plan_path": _rel(repo_root, plan_path),
        "plan_sha256": plan_sha,
        "foundation_sha256": foundation.sha256,
        "source_import_path": _rel(repo_root, source_path),
        "source_import_sha256": source_sha,
        "parent_receipt_path": (_rel(repo_root, parent.path) if parent else None),
        "parent_receipt_sha256": (parent.sha256 if parent else None),
        "parent_candidate_sha256": (parent.candidate_sha256 if parent else None),
        "defect_path": (_rel(repo_root, packet.path) if packet else None),
        "defect_sha256": (_sha256_file(packet.path) if packet else None),
        "defect_id": (packet.defect_id if packet else None),
        "correction_module_path": (packet.iteration_module_path if packet else None),
        "correction_module_sha256": module_sha,
        "correction_test_path": (packet.iteration_test_path if packet else None),
        "correction_test_sha256": test_sha,
        "predecessors": predecessors,
        "staging_root": str(staging),
        "producer": {"dispatcher": DISPATCHER_PATH, "action": "author-component",
                     "launcher": "tools/lb_qa.py",
                     "run_id": result.get("run_id"),
                     "returncode": result.get("returncode")},
        "producer_git_sha": head,
        "transaction_attestation": result.get("transaction_attestation"),
        **stage_binding,
        "members": members,
        "technical": technical,
        "withdrawn_attempts": withdrawn_attempts,
    }
    _write_exclusive(receipt_path, receipt)
    if packet is not None:
        marker = {
            "schema": CONSUMED_SCHEMA,
            "defect_id": packet.defect_id,
            "consumed_by_receipt": _rel(repo_root, receipt_path),
            "candidate_id": candidate_id,
            "candidate_sha256": receipt["candidate_sha256"],
            "withdrawn_attempts": withdrawn_attempts}
        if withdrawn_attempts:
            _write_replacing(_consumed_marker(packet.path), marker)
        else:
            _write_exclusive(_consumed_marker(packet.path), marker)
    return load_receipt(receipt_path, repo_root=repo_root)
