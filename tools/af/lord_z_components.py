"""Host-side orchestration of the Lord Z component pipeline.

    python -m tools.af.lord_z_components measure-foundation --census ... --evidence-root ... --staging ... --receipt ...
    python -m tools.af.lord_z_components write-foundation  --measurement-receipt ... --foundation ... --plans-dir ... --assembly ...
    python -m tools.af.lord_z_components verify-foundation --foundation ... --plans-dir ... --assembly ...
    python -m tools.af.lord_z_components import-sources    --census ... --evidence-root ... --staging ... --receipt ... --pin-out ...
    python -m tools.af.lord_z_components verify-source-pin --pin contracts/components/lord-z/source-import.json
    python -m tools.af.lord_z_components record-handmap-adoption --intake-checkpoint ... --accept-path ... --review-note PATH=NOTE ... --out ...
    python -m tools.af.lord_z_components verify-handmap-adoption --receipt ... [--require-staged-dependency-closure]

THIS FILE READS CONTRACTS AND LAUNCHES EXISTING GUARDED PATHS. It never
opens Blender itself: every Blender mutation or measurement goes through
`tools.lb_qa.run_stage("lord_z_component_stage", ...)`, whose outer
process holds the capacity-1 WriterLease across the child's whole
lifetime and records parent/child attestation. Sources reach Blender
only as digest-addressed snapshots the source census materialized,
leased deny-write/delete for the child's lifetime.

Every verb advances only by re-reading the exact committed contract or
immutable artifact it names and rehashing it. No verb reads a lane's
prose or a raw outcome string as permission.

Exit codes: 0 done, 1 refused or failed, 2 usage.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.components import sourcecensus as SC  # noqa: E402
from factory.components import catalog  # noqa: E402
from factory.components import contracts as C  # noqa: E402
from factory.components import foundation as F  # noqa: E402
from factory.components import mission as M  # noqa: E402
from factory.components import review as RV  # noqa: E402
from factory.components import runner as RN  # noqa: E402
from factory.components import store as ST  # noqa: E402
from factory.components import visual as VS  # noqa: E402
from factory.motion.contracts import ContractError  # noqa: E402

#: Seams a test replaces. Production uses the guarded Blender producer,
#: the real repository, and the real console.
_producer = RN.production_producer


def _git(root):
    return RN.RepoGit(root)


def _ceremony_git(root):
    return VS.RepoGit(root)


def _ancestry():
    return VS._process_ancestry()


def _challenge() -> str:
    import os
    return os.urandom(6).hex()


def _stdout_tty() -> bool:
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def _env():
    import os
    return os.environ


def writer_expectations(repo_root=None, *, source_sha256=None,
                        action=None) -> dict:
    """What a Lord Z launch KNOWS, stated to the gate: the product and
    lineage this CLI writes, the live rank-1 final target, -- for a
    whole-character stage run with --subject -- the subject's sha256, and
    the WORK of the action it runs, derived from the project package
    (region, derivation, construction source, objects). A launch that names
    no action refuses: a plan authorises the actions it names."""
    from factory.chronicle import iteration as LI
    root = repo_root or REPO_ROOT
    target = LI.reference_target(root, catalog.AVATAR_ID)
    if not action:
        raise LI.IterationError("the launch names no action; a Lord Z "
                                "launch must state the work it asks for")
    return {"product": catalog.AVATAR_ID, "lineage_id": catalog.LINEAGE_ID,
            "target_sha256": (target or {}).get("sha256"),
            "source_sha256": source_sha256,
            "work": LI.project_work(root, catalog.AVATAR_ID, action,
                                    subject_sha256=source_sha256)}


def require_writer_iteration(repo_root=None, *, source_sha256=None,
                             action=None) -> dict:
    """The live Lord Z `writer` iteration, or IterationError.

    Lessons are retrieved BEFORE a writer runs -- product-scoped, so the
    Lord Zyvrax history is read too -- and the writer's OPEN plan must
    still bind this product, lineage, final target and (when the launch
    has a subject) this source. See factory/chronicle/iteration.py.
    """
    from factory.chronicle import iteration as LI
    root = repo_root or REPO_ROOT
    return LI.require_open(
        root, catalog.AVATAR_ID, kind="writer",
        expect=writer_expectations(root, source_sha256=source_sha256,
                                   action=action))


def _writer_gate(source_sha256=None, action=None):
    """(iteration summary, None) or (None, refusal text). Called FIRST, so a
    refusal leaves no staging or receipt behind."""
    from factory.chronicle import iteration as LI
    from factory.chronicle import lessons as LL
    try:
        doc = require_writer_iteration(source_sha256=source_sha256,
                                       action=action)
    except (LI.IterationError, LL.LessonError) as exc:
        return None, str(exc)
    return {"iteration_id": doc["iteration_id"],
            "parent": doc.get("parent"),
            **{k: doc.get(k) for k in LI.AUTHORITY_FIELDS}}, None


def _job_subject_sha(passthrough):
    """The subject sha256 the staged job declares, or None."""
    values = list(passthrough)
    if "--job" not in values or values.index("--job") + 1 >= len(values):
        return None
    job = json.loads(Path(values[values.index("--job") + 1])
                     .read_text(encoding="utf-8"))
    subject = job.get("subject")
    return subject.get("sha256") if isinstance(subject, dict) else None


def _job_action(passthrough):
    """The action the staged job declares, or None (which refuses)."""
    values = list(passthrough)
    if "--job" not in values or values.index("--job") + 1 >= len(values):
        return None
    job = json.loads(Path(values[values.index("--job") + 1])
                     .read_text(encoding="utf-8"))
    return job.get("action")


def _run_stage(stage, passthrough, *, timeout):
    """The ONE way this file reaches Blender: the launcher that holds the
    capacity-1 lease for the child's lifetime and attests both halves.
    The writer-iteration gate is re-asserted here, the choke point, with
    the subject the staged job actually names; `lb_qa.run_stage` asserts
    it a third time from the job file itself."""
    require_writer_iteration(source_sha256=_job_subject_sha(passthrough),
                             action=_job_action(passthrough))
    from tools import lb_qa
    return lb_qa.run_stage(stage, list(passthrough), timeout=timeout,
                           quiet=False)

JOB_SCHEMA = "af-lord-z-blender-job/1"
STAGE = "lord_z_component_stage"

#: The four sources the foundation measurement consumes, by census
#: package/member, with the role the probe knows them by.
FOUNDATION_SOURCES = (
    ("full_body", "meshy-full-body", "model.glb"),
    ("hand4a_right", "meshy-hand4a-right", "model.glb"),
    ("p8k_left", "p1-ladder-v4-p-8k", "left/candidate.blend"),
    ("p8k_right", "p1-ladder-v4-p-8k", "right/candidate.blend"),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _abs(text: str) -> Path:
    path = Path(text)
    return path if path.is_absolute() else (REPO_ROOT / path)


def _print(doc) -> None:
    print(json.dumps(doc, indent=2, default=str))


def _iteration_error():
    from factory.chronicle import iteration as LI
    return LI.IterationError


def _stamp_work(job: dict) -> dict:
    """The job with the canonical WORK the project package derives for its
    action (region, derivation, construction source -- path, sha256,
    objects, appearance sources -- and acceptance), set by
    `iteration.stamp_work`, which never overwrites a differing value. Every
    Lord Z job builder stamps before the job file is written; the launch
    gate refuses a job that does not carry it or differs from the plan."""
    from factory.chronicle import iteration as LI
    return LI.stamp_work(REPO_ROOT, job)


def _write_exclusive(path: Path, doc) -> Path:
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_BINARY", 0), 0o644)
    with os.fdopen(fd, "wb") as handle:
        handle.write((json.dumps(doc, indent=2, sort_keys=True) + "\n")
                     .encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    return path


# --- measure-foundation ----------------------------------------------------------

def build_foundation_job(census: SC.Census, evidence_root: Path,
                         staging: Path, receipt: Path, *,
                         action: str = "measure-foundation",
                         component: str = "foundation",
                         sources=FOUNDATION_SOURCES, foundation=None) -> tuple[dict, list]:
    """Resolve the sources, snapshot them, and write the job. A later
    measurement carries the frozen foundation's stations and digest."""
    snapshots = []
    for role, package_id, member in sources:
        found = SC.resolve_input(census, evidence_root, package_id, member,
                                 purpose=SC.SourceUse.GEOMETRY)
        snap = found.materialize_snapshot(staging / "snapshots", reuse_family=True)
        snapshots.append((role, found, snap))
    job = {
        "schema": JOB_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "action": action,
        "component": component,
        "repo_root": str(REPO_ROOT),
        "census_path": str(census.source),
        "evidence_root": str(evidence_root),
        "staging": str(staging),
        "receipt": str(receipt),
        "snapshots": [
            {"role": role, "source_id": found.source_id,
             "path": str(snap.snapshot_path), "sha256": snap.sha256,
             "bytes": snap.bytes, "snapshot_status": snap.status}
            for role, found, snap in snapshots],
    }
    if foundation is not None:
        doc = _thaw(foundation.document)
        job["foundation_sha256"] = foundation.sha256
        job["foundation"] = {"interfaces": doc.get("interfaces", {}),
                             "review_cameras": doc.get("review_cameras", {}),
                             "scale": doc.get("scale", {})}
    return _stamp_work(job), [snap for _, _, snap in snapshots]


def cmd_measure_foundation(args) -> int:
    return _measure(args, action="measure-foundation", component="foundation",
                    sources=FOUNDATION_SOURCES, result="MEASURED")


HAND_SOURCES = tuple(row for row in FOUNDATION_SOURCES
                     if row[0] in ("hand4a_right", "p8k_left", "p8k_right"))


def cmd_measure_hands(args) -> int:
    """`measure-hands`: the P-8k candidates measured on their own
    surfaces; mutates and saves nothing."""
    return _measure(args, action="measure-hands", component="hands-digits",
                    sources=HAND_SOURCES, result="MEASURED", with_foundation=True)


HEAD_SOURCES = tuple(row for row in FOUNDATION_SOURCES if row[0] == "full_body")


def cmd_measure_head(args) -> int:
    """`measure-head`: the master's head region above the measured neck
    seam -- frame, ear roots, iris-colour eyes, boards; saves nothing."""
    return _measure(args, action="measure-head", component="head-face-ears",
                    sources=HEAD_SOURCES, result="MEASURED", with_foundation=True)


def _measure(args, *, action, component, sources, result,
             with_foundation: bool = False) -> int:
    evidence_root = _abs(args.evidence_root)
    staging = _abs(args.staging)
    receipt = _abs(args.receipt)
    if receipt.exists():
        _print({"result": "REFUSED",
                "why": f"receipt already exists at {receipt}; a retry uses a "
                       f"fresh namespace"})
        return 1
    iteration, refused = _writer_gate(action=action)
    if refused:
        _print({"result": "REFUSED", "why": refused})
        return 1
    try:
        census = SC.load_census(_abs(args.census))
        foundation = C.load_foundation(REPO_ROOT) if with_foundation else None
        job, snapshots = build_foundation_job(census, evidence_root, staging,
                                              receipt, action=action,
                                              component=component, sources=sources,
                                              foundation=foundation)
    except (SC.SourceCensusError, ContractError, _iteration_error()) as exc:
        _print({"result": "REFUSED", "why": str(exc),
                "problems": getattr(exc, "problems", None)})
        return 1
    job_path = _write_exclusive(staging / "job.json", job)
    with contextlib.ExitStack() as stack:
        leases = [stack.enter_context(SC.snapshot_lease(s)) for s in snapshots]
        stage = _run_stage(STAGE, ["--job", str(job_path)],
                           timeout=args.timeout)
    launch = {
        "schema": "af-lord-z-stage-launch/1",
        "stage": STAGE, "job_path": str(job_path),
        "job_sha256": _sha256(job_path),
        "leases": [{"path": str(l.snapshot_path), "sha256": l.sha256,
                    "enforced": l.enforced} for l in leases],
        "run_stage": stage,
        "iteration": iteration,
    }
    outcome = 1
    why = None
    if not stage.get("ok"):
        why = f"the stage exited {stage.get('returncode')}"
    elif stage.get("transaction_attestation") != "PASS":
        why = (f"transaction attestation is "
               f"{stage.get('transaction_attestation')!r}, not PASS")
    elif not receipt.is_file():
        why = "the stage exited 0 and wrote no receipt"
    else:
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        bound = {(s["role"], s["sha256"]) for s in doc.get("snapshots", [])}
        expected = {(s["role"], s["sha256"]) for s in job["snapshots"]}
        if bound != expected:
            why = "the receipt binds different snapshot digests than the job"
        else:
            outcome = 0
    launch["result"] = result if outcome == 0 else "FAILED"
    launch["why"] = why
    launch["receipt_path"] = str(receipt)
    launch["receipt_sha256"] = _sha256(receipt) if receipt.is_file() else None
    _write_exclusive(receipt.with_name(receipt.name + ".launch.json"), launch)
    _print({k: v for k, v in launch.items() if k != "run_stage"}
           | {"stage_returncode": stage.get("returncode"),
              "attestation": stage.get("transaction_attestation")})
    return outcome


# --- import-sources ---------------------------------------------------------------

def _thaw(frozen):
    """A frozen contract mapping, as plain JSON types for a job file."""
    from collections.abc import Mapping
    return json.loads(json.dumps(
        frozen, default=lambda o: dict(o) if isinstance(o, Mapping) else list(o)))


def build_source_job(census: SC.Census, evidence_root: Path, staging: Path,
                     receipt: Path, foundation) -> tuple[dict, list]:
    """The four sources, snapshotted and bound; the foundation the scene
    must agree with; the per-component source lists the coverage report
    answers for. No path in the job is anything but a snapshot."""
    snapshots = []
    for role, package_id, member in FOUNDATION_SOURCES:
        found = SC.resolve_input(census, evidence_root, package_id, member,
                                 purpose=SC.SourceUse.GEOMETRY)
        snap = found.materialize_snapshot(staging / "snapshots", reuse_family=True)
        snapshots.append((role, found, snap))
    doc = _thaw(foundation.document)
    job = {
        "schema": JOB_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "action": "import-sources",
        "component": ST.SOURCE_COMPONENT_ID,
        "census_path": str(census.source),
        "evidence_root": str(evidence_root),
        "staging": str(staging),
        "package_staging": str(staging / "package"),
        "receipt": str(receipt),
        "foundation_sha256": foundation.sha256,
        "scale_factor": float(doc["scale"]["scale_factor"]),
        "foundation": {"interfaces": doc.get("interfaces", {}),
                       "review_cameras": doc.get("review_cameras", {}),
                       "scale": doc.get("scale", {})},
        "component_sources": {cid: list(catalog.SOURCE_IDS[cid])
                              for cid in catalog.COMPONENT_IDS},
        "snapshots": [
            {"role": role, "source_id": found.source_id,
             "path": str(snap.snapshot_path), "sha256": snap.sha256,
             "bytes": snap.bytes, "snapshot_status": snap.status}
            for role, found, snap in snapshots],
    }
    return _stamp_work(job), [snap for _, _, snap in snapshots]


def cmd_import_sources(args) -> int:
    from factory.components import sourceimport as SI
    from factory.supervisor.lease import LeaseError
    evidence_root = _abs(args.evidence_root)
    staging = _abs(args.staging)
    receipt = _abs(args.receipt)
    pin_out = _abs(args.pin_out)
    for what, path in (("receipt", receipt), ("staging", staging),
                       ("pin", pin_out)):
        if path.exists():
            _print({"result": "REFUSED",
                    "why": f"{what} already exists at {path}; a retry uses a "
                           f"fresh namespace and a pin is never replaced"})
            return 1
    iteration, refused = _writer_gate(action="import-sources")
    if refused:
        _print({"result": "REFUSED", "why": refused})
        return 1
    try:
        census = SC.load_census(_abs(args.census))
        foundation = C.load_foundation(REPO_ROOT)
        job, snapshots = build_source_job(census, evidence_root, staging,
                                          receipt, foundation)
    except (SC.SourceCensusError, ContractError, _iteration_error()) as exc:
        _print({"result": "REFUSED", "why": str(exc),
                "problems": getattr(exc, "problems", None)})
        return 1
    bound = {row["source_id"]: row["sha256"] for row in job["snapshots"]}
    if bound != SI.REQUIRED_SOURCES:
        _print({"result": "REFUSED",
                "why": "the census resolved digests that are not the four "
                       "production anchors; nothing is launched",
                "resolved": bound, "required": SI.REQUIRED_SOURCES})
        return 1
    job_path = _write_exclusive(staging / "job.json", job)
    try:
        with contextlib.ExitStack() as stack:
            leases = [stack.enter_context(SC.snapshot_lease(s))
                      for s in snapshots]
            result = _run_stage(STAGE, ["--job", str(job_path)],
                                timeout=args.timeout)
    except LeaseError as exc:
        _print({"result": "REFUSED", "why": f"the Blender writer lease is "
                                             f"not available: {exc}"})
        return 1
    launch = {
        "schema": "af-lord-z-stage-launch/1",
        "stage": STAGE, "job_path": str(job_path),
        "job_sha256": _sha256(job_path),
        "leases": [{"path": str(l.snapshot_path), "sha256": l.sha256,
                    "enforced": l.enforced} for l in leases],
        "run_stage": result,
        "iteration": iteration,
    }
    package_staging = Path(job["package_staging"])
    outcome, why, published, pin = 1, None, None, None
    if not result.get("ok"):
        why = f"the stage exited {result.get('returncode')}"
    elif result.get("transaction_attestation") != "PASS":
        why = (f"transaction attestation is "
               f"{result.get('transaction_attestation')!r}, not PASS")
    elif not receipt.is_file():
        why = "the stage exited 0 and wrote no receipt"
    else:
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        got = {(s["role"], s["sha256"]) for s in doc.get("snapshots", [])}
        expected = {(s["role"], s["sha256"]) for s in job["snapshots"]}
        if got != expected:
            why = "the receipt binds different snapshot digests than the job"
        elif doc.get("foundation_sha256") != foundation.sha256:
            why = "the receipt binds a different foundation digest"
        elif not (package_staging / "source-scene.blend").is_file():
            why = "the stage wrote no source-scene.blend"
        else:
            (package_staging / "source-receipt.json").write_bytes(
                receipt.read_bytes())
            try:
                published = ST.publish_component(
                    package_staging, repo_root=REPO_ROOT, package={
                        "component_id": ST.SOURCE_COMPONENT_ID,
                        "sequence": 0, "action": "import-sources",
                        "foundation_sha256": foundation.sha256,
                        "receipt_sha256": _sha256(receipt),
                        "sources": [{"source_id": s["source_id"],
                                     "role": s["role"], "sha256": s["sha256"],
                                     "bytes": s["bytes"]}
                                    for s in job["snapshots"]],
                        "run_id": result.get("run_id"),
                    })
            except ST.StoreError as exc:
                why = f"publication refused: {exc}"
            else:
                pin = {
                    "schema": SI.PIN_SCHEMA,
                    "avatar_id": catalog.AVATAR_ID,
                    "lineage_id": catalog.LINEAGE_ID,
                    "candidate_id": published.candidate_id,
                    "candidate_sha256": published.candidate_sha256,
                    "package_path": _rel(published.path),
                    "package_digest": published.package_digest,
                    "receipt_sha256": _sha256(published.path / "source-receipt.json"),
                    "foundation_sha256": foundation.sha256,
                    "sources": [{"source_id": s["source_id"], "role": s["role"],
                                 "sha256": s["sha256"], "bytes": s["bytes"]}
                                for s in job["snapshots"]],
                    "census_path": _rel(_abs(args.census)),
                    "run_id": result.get("run_id"),
                    "generated_by": "tools.af.lord_z_components import-sources",
                }
                _write_exclusive(pin_out, pin)
                outcome = 0
    launch["result"] = "IMPORTED" if outcome == 0 else "FAILED"
    launch["why"] = why
    launch["receipt_path"] = str(receipt)
    launch["receipt_sha256"] = _sha256(receipt) if receipt.is_file() else None
    launch["package_path"] = str(published.path) if published else None
    launch["package_digest"] = published.package_digest if published else None
    launch["pin_path"] = str(pin_out) if pin else None
    _write_exclusive(receipt.with_name(receipt.name + ".launch.json"), launch)
    _print({k: v for k, v in launch.items() if k != "run_stage"}
           | {"stage_returncode": result.get("returncode"),
              "attestation": result.get("transaction_attestation")})
    return outcome


# --- handmap adoption --------------------------------------------------------------------

def cmd_record_handmap_adoption(args) -> int:
    from factory.components import handmap_adoption as HA
    notes = {}
    for item in args.review_note or ():
        if "=" not in item:
            print(f"--review-note must be PATH=NOTE, not {item!r}", file=sys.stderr)
            return 2
        rel, note = item.split("=", 1)
        notes[rel.replace("\\", "/")] = note
    accepted = [p.replace("\\", "/") for p in args.accept_path or ()]
    for rel in notes:
        if rel not in accepted:
            _print({"result": "REFUSED",
                    "why": f"a review note names {rel}, which is not an "
                           f"accepted path; notes belong to accepted paths only"})
            return 1
    try:
        receipt = HA.record_adoption(
            repo_root=REPO_ROOT, checkpoint_path=args.intake_checkpoint,
            accept_paths=accepted, out=_abs(args.out),
            reviewed_by=args.reviewed_by, review_notes=notes,
            run_tests=HA.default_test_runner)
    except ContractError as exc:
        return _refused(exc)
    _print({"result": "RECORDED", "out": str(_abs(args.out)),
            "accepted_count": receipt["accepted_count"],
            "accepted_paths": receipt["accepted_paths"],
            "not_accepted": [r["path"] for r in receipt["not_accepted"]],
            "test_evidence": receipt["test_evidence"]})
    return 0


def cmd_verify_handmap_adoption(args) -> int:
    from factory.components import handmap_adoption as HA
    try:
        report = HA.verify_adoption(
            _abs(args.receipt), repo_root=REPO_ROOT,
            require_staged_closure=bool(args.require_staged_dependency_closure))
    except ContractError as exc:
        return _refused(exc)
    _print(report)
    return 0


# --- write-foundation / verify-foundation ---------------------------------------

def cmd_write_foundation(args) -> int:
    receipt_path = _abs(args.measurement_receipt)
    if not receipt_path.is_file():
        _print({"result": "REFUSED", "why": f"no receipt at {receipt_path}"})
        return 1
    launch_path = receipt_path.with_name(receipt_path.name + ".launch.json")
    if not launch_path.is_file():
        _print({"result": "REFUSED",
                "why": f"no launch record beside the receipt: {launch_path}"})
        return 1
    launch = json.loads(launch_path.read_text(encoding="utf-8"))
    sha = _sha256(receipt_path)
    if launch.get("result") != "MEASURED" or launch.get("receipt_sha256") != sha:
        _print({"result": "REFUSED",
                "why": "the launch record does not certify this receipt as "
                       "MEASURED inside an attested transaction"})
        return 1
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    try:
        rel = receipt_path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = str(receipt_path)
    try:
        doc = F.derive_foundation(receipt, receipt_path=rel, receipt_sha256=sha)
        C.require_foundation(doc, repo_root=REPO_ROOT)
    except ContractError as exc:
        _print({"result": "REFUSED", "why": str(exc), "problems": exc.problems})
        return 1
    foundation_out = _abs(args.foundation)
    plans_dir = _abs(args.plans_dir)
    assembly_out = _abs(args.assembly)
    digest = catalog.foundation_digest_of(doc)
    F.write_json(foundation_out, doc)
    for cid, plan in catalog.derive_plans(doc, digest).items():
        F.write_json(plans_dir / f"{cid}.json", plan)
    F.write_json(assembly_out, catalog.derive_assembly(doc, digest))
    _print({"result": "WRITTEN", "foundation": str(foundation_out),
            "foundation_sha256": digest, "plans": len(catalog.COMPONENT_IDS),
            "assembly": str(assembly_out), "unmeasured": doc["unmeasured"],
            "stations": {iid: row["station"].get("z_m")
                         for iid, row in doc["interfaces"].items()
                         if row["kind"] == "seam"}})
    return 0



# --- whole-character (Gary's 2026-09-17 unified direction) ------------------------

#: The APPROVED visual authority. GATE-LB-VR1-VISUAL binds these bytes,
#: and only these. The derived .blend is NOT independently approved and
#: is never upgraded for being derived from them (Gary, 2026-09-18).
APPROVED_GLB = ("meshy-full-body", "model.glb")
DERIVED_BLEND = ("builds/_work/lord-beeruz/0.1.0-meshy-master/"
                 "lord-beeruz-0.1.0-meshy-master.blend")
PROXY_CLASS = "DERIVED_WORKING_PROXY_FOR_APPROVED_GLB"
WHOLE_CHARACTER = "whole-character"


def _operation_id() -> str:
    """The current run. A fact measured in another run is stale."""
    import time as _time
    return "lord-z-phase1-" + _time.strftime("%Y%m%dT%H%M%SZ", _time.gmtime())


def _whole_character_job(census, evidence_root, staging, receipt, *,
                         action, foundation, operation_id, extra=None):
    """One job for a whole-character action. Binds the APPROVED GLB."""
    package, member = APPROVED_GLB
    found = SC.resolve_input(census, evidence_root, package, member,
                             purpose=SC.SourceUse.GEOMETRY)
    snap = found.materialize_snapshot(staging / "snapshots", reuse_family=True)
    doc = _thaw(foundation.document)
    job = {
        "schema": JOB_SCHEMA,
        "avatar_id": catalog.AVATAR_ID,
        "lineage_id": catalog.LINEAGE_ID,
        "action": action,
        "component": WHOLE_CHARACTER,
        "operation_id": operation_id,
        "repo_root": str(REPO_ROOT),
        "census_path": str(census.source),
        "evidence_root": str(evidence_root),
        "staging": str(staging),
        "receipt": str(receipt),
        "foundation_sha256": foundation.sha256,
        "foundation": {"skeleton_roots": doc.get("skeleton_roots", {}),
                       "scale": doc.get("scale", {}),
                       "surface_ownership": doc.get("surface_ownership", {}),
                       "landmarks": doc.get("landmarks", {})},
        "review_cameras": doc.get("review_cameras", {}),
        "approved_visual_authority": {
            "path": str(snap.snapshot_path), "sha256": snap.sha256,
            "bytes": snap.bytes, "gate": "GATE-LB-VR1-VISUAL",
            "source": f"{package}/{member}",
            "note": "the approved bytes; a derived .blend is never "
                    "upgraded to APPROVED_VISUAL for being derived",
        },
        "snapshots": [{"role": "approved_glb", "source_id": found.source_id,
                       "path": str(snap.snapshot_path),
                       "sha256": snap.sha256, "bytes": snap.bytes,
                       "snapshot_status": snap.status}],
    }
    job.update(extra or {})
    return _stamp_work(job), (snap,)


def cmd_verify_master_equivalence(args) -> int:
    """Read-only: may the derived .blend stand in for the approved GLB?

    Blender renders and measures; the PIXEL comparison runs here, on the
    host, because Blender's bundled Python has no Pillow and because a
    comparison belongs where it can be tested without a 200 MB scene.
    """
    from factory.qa import equivalence as EQ

    blend = _abs(args.derived_blend or DERIVED_BLEND)
    if not blend.is_file():
        _print({"result": "REFUSED", "why": f"no .blend at {blend}"})
        return 1
    receipt = _abs(args.receipt)
    outcome = _whole_character(
        args, action="verify-master-equivalence", result="RENDERED",
        extra={"derived_blend": {"path": str(blend),
                                 "sha256": _sha256(blend)}})
    if outcome != 0 or not receipt.is_file():
        return outcome
    doc = json.loads(receipt.read_text(encoding="utf-8"))
    visual = EQ.compare_renders(doc["boards"]["approved_glb"],
                                doc["boards"]["derived_blend"])
    verdict = EQ.classify(doc["structural"], visual)
    doc["visual"] = visual
    doc.update(verdict)
    out = receipt.with_name(receipt.stem + "-verdict.json")
    _write_exclusive(out, doc)
    _print({"result": ("VERIFIED" if verdict["equivalent"] else "REFUSED"),
            "classification": verdict["classification"],
            "is_not": verdict["is_not"],
            "approved_visual_authority":
                doc["approved_visual_authority"]["sha256"],
            "derived_blend": doc["derived_blend"]["sha256"],
            "structural_differences": [
                d for d in doc["structural"]["differences"]
                if not d["within_tolerance"]],
            "views_compared": visual["compared"],
            "mismatched_views": visual["mismatched_views"],
            "verdict_path": str(out)})
    return 0 if verdict["equivalent"] else 1


def cmd_verify_candidate_provenance(args) -> int:
    """Tasks 9 and 10: measure the shipped candidate's head and hands."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    cameras = [c.strip() for c in (args.cameras or "front,face").split(",")
               if c.strip()]
    return _whole_character(
        args, action="verify-candidate-provenance", result="MEASURED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "render_diagnostic": bool(args.render_diagnostic),
               "cameras": cameras})


def cmd_review_head_and_hands(args) -> int:
    """Task 9 redone: isolate the head, align it, measure the deviation."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="review-head-and-hands", result="MEASURED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "render_closeups": bool(args.render_closeups)})


def cmd_audit_hand_isolation(args) -> int:
    """Diagnose the contaminated hand board. Repairs nothing."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="audit-hand-isolation", result="AUDITED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "frame_offset_m": [0.000426, 0.134623, 0.950155]})


def cmd_refit_head(args) -> int:
    """T4: re-author the scaffold onto the approved surface."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED",
                "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="refit-head", result="REFIT",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)}})


def cmd_export_t4(args) -> int:
    """Dump mesh, cameras and overlays for the independent verifier."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED",
                "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="export-t4", result="EXPORTED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               # WHICH MASK IS PAINTED IS EXPLICIT, END TO END. An
               # overlay that does not say which mask it shows is an
               # image that can silently show the wrong one.
               "mask_version": args.mask_version})


def cmd_donor_board2(args) -> int:
    """The corrected donor boards, with guards."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="donor-board2", result="BOARDED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)}})


def cmd_donor_board(args) -> int:
    """Matched whole-character boards for each donor proposal."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="donor-board", result="BOARDED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)}})


def cmd_donor_sweep(args) -> int:
    """Read-only donor-budget sweep. Measures; applies nothing."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="donor-sweep", result="SWEPT",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)}})


def cmd_ear_ledger_adaptive(args) -> int:
    """Count a TARGET-ADAPTIVE ear topology before building it."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="ear-ledger-adaptive", result="COUNTED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_ear_ledger(args) -> int:
    """Count every triangle the ear build would change, before it does."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="ear-ledger", result="COUNTED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_author_blade(args) -> int:
    """Stage 1 of direct ear retopology: the blade and rounded tip."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="author-blade", result="AUTHORED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_author_rim(args) -> int:
    """Stage 2 of direct ear retopology: the rolled rim and the beads."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="author-rim", result="AUTHORED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_rim_overlay(args) -> int:
    """Draw the rim measurement over the approved target. Builds nothing."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="rim-overlay", result="DRAWN",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_retopo_identity(args) -> int:
    """Stage B of HYBRID_GAME_ASSET_RETOPO: identity-priority topology."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="retopo-identity", result="BUILT",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_pendant_patch(args) -> int:
    """One manual micro-retopology patch on a named candidate."""
    candidate = _abs(args.candidate)
    repair_input = _abs(args.repair_input)
    if not candidate.is_file() or not repair_input.is_file():
        _print({"result": "REFUSED", "why": "candidate rig or repair input missing"})
        return 1
    return _whole_character(
        args, action="pendant-patch", result="BUILT",
        extra={"candidate": {"path": str(candidate), "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "repair_input_blend": str(repair_input),
               "repair_input_sha256": _sha256(repair_input),
               "expected_input_sha256": args.expected_sha,
               "target_faces": [int(x) for x in args.target_faces.split(",")],
               "structured": bool(args.structured), "rings": int(args.rings), "min_rings": int(args.rings) if args.structured else 1,
               "expected_patch_faces": int(args.expected_faces), "expected_boundary_edges": int(args.expected_boundary)})


def cmd_pendant_untangle(args) -> int:
    """AUTONOMOUS_PENDANT_UNTANGLE: bounded deterministic repair of the pendant fold, routes A then B."""
    candidate = _abs(args.candidate)
    repair_input = _abs(args.repair_input)
    if not candidate.is_file() or not repair_input.is_file():
        _print({"result": "REFUSED", "why": "candidate rig or repair input missing"})
        return 1
    return _whole_character(
        args, action="pendant-untangle", result="BUILT",
        extra={"candidate": {"path": str(candidate), "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "repair_input_blend": str(repair_input),
               "repair_input_sha256": _sha256(repair_input),
               "expected_input_sha256": args.expected_sha,
               "target_faces": [int(x) for x in args.target_faces.split(",")],
               "max_rings_a": int(args.max_rings_a), "max_rings_b": int(args.max_rings_b),
               "allow_route_b": not bool(args.route_a_only)})


def cmd_pendant_reconstruct(args) -> int:
    """TARGET_CONSTRAINED_DROP_RECONSTRUCTION: the lower drop rebuilt from the master, bounded."""
    candidate = _abs(args.candidate); repair_input = _abs(args.repair_input)
    if not candidate.is_file() or not repair_input.is_file():
        _print({"result": "REFUSED", "why": "candidate rig or repair input missing"})
        return 1
    return _whole_character(
        args, action="pendant-reconstruct", result="BUILT",
        extra={"candidate": {"path": str(candidate), "sha256": _sha256(candidate)}, "mask_version": args.mask_version,
               "repair_input_blend": str(repair_input), "repair_input_sha256": _sha256(repair_input),
               "expected_input_sha256": args.expected_sha,
               "spacings_m": [float(x) for x in args.spacings.split(",")] if args.spacings else None,
               "route": args.route, "diagnostic_only_param": float(args.diagnostic_only) if args.diagnostic_only else None})


def cmd_medallion_verify(args) -> int:
    """READ-ONLY medallion verification: the adopted subject against the ruled reference."""
    subject = _abs(args.subject); reference = _abs(args.reference); candidate = _abs(args.candidate); receipt = _abs(args.subject_receipt)
    for p in (subject, reference, candidate, receipt):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    return _whole_character(
        args, action="medallion-verify", result="VERIFIED",
        extra={"candidate": {"path": str(candidate), "sha256": _sha256(candidate)},
               "subject": {"path": str(subject), "sha256": _sha256(subject)}, "subject_receipt": str(receipt),
               "reference": {"path": str(reference), "sha256": _sha256(reference)}})


def cmd_forearm_connector(args) -> int:
    """READ-ONLY: emit the two af-lord-z-forearm-connector/1 records from the candidate."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    return _whole_character(
        args, action="forearm-connector", result="EXTRACTED",
        extra={"subject": {"path": str(subject), "sha256": _sha256(subject)},
               "repo_root": str(_abs("."))})


def cmd_wrist_silhouette_sweep(args) -> int:
    """Three geometry-only silhouette diagnostics. Not candidates."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "repo_root": str(_abs("."))}
    if getattr(args, "boards_dir", None):
        extra["boards_dir"] = str(_abs(args.boards_dir))
    return _whole_character(
        args, action="wrist-silhouette-sweep", result="SWEEP_COMPLETE",
        extra=extra)


def cmd_wrist_corrected_candidate(args) -> int:
    """STEP 4: one corrected candidate, Route A -- the wrap is a garment."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "repo_root": str(_abs("."))}
    if getattr(args, "boards_dir", None):
        extra["boards_dir"] = str(_abs(args.boards_dir))
    return _whole_character(
        args, action="wrist-corrected-candidate",
        result="CORRECTED_CANDIDATE_BUILT", extra=extra)


def cmd_wrist_geometry_diagnostic(args) -> int:
    """STEP 2: geometry only, neutral materials, from the same source."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "repo_root": str(_abs("."))}
    if getattr(args, "boards_dir", None):
        extra["boards_dir"] = str(_abs(args.boards_dir))
    return _whole_character(
        args, action="wrist-geometry-diagnostic",
        result="GEOMETRY_DIAGNOSTIC_COMPLETE", extra=extra)


def cmd_wrist_clay_silhouette(args) -> int:
    """ONE clay wrist/cuff candidate from the refused d45: geometry only.

    Refuses first without a live writer iteration whose OPEN plan binds
    this exact subject (the gate inside `_whole_character`)."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "repo_root": str(_abs("."))}
    if getattr(args, "boards_dir", None):
        extra["boards_dir"] = str(_abs(args.boards_dir))
    return _whole_character(
        args, action="wrist-clay-silhouette",
        result="CLAY_CANDIDATE_BUILT", extra=extra)


def cmd_wrist_cuff_rebuild(args) -> int:
    """Both cuffs rebuilt as ring topology from the refused d45."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "repo_root": str(_abs("."))}
    if getattr(args, "boards_dir", None):
        extra["boards_dir"] = str(_abs(args.boards_dir))
    return _whole_character(
        args, action="wrist-cuff-rebuild",
        result="CUFF_REBUILD_CANDIDATE_BUILT", extra=extra)


def cmd_wrist_separate_cuff(args) -> int:
    """Each cuff as a SEPARATE closed garment over the preserved d45 arm."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "repo_root": str(_abs("."))}
    if getattr(args, "compare", None):
        extra["compare"] = str(_abs(args.compare))
    if getattr(args, "boards_dir", None):
        extra["boards_dir"] = str(_abs(args.boards_dir))
    return _whole_character(
        args, action="wrist-separate-cuff",
        result="SEPARATE_CUFF_PROTOTYPE_BUILT", extra=extra)


def cmd_meshy_cuff_survey(args) -> int:
    """READ-ONLY: the Meshy master's cuff beside the current parent, hash-bound, measured and rendered."""
    subject = _abs(args.subject)
    paths = {"master": _abs(args.master), "glb": _abs(args.glb), "arm_source": _abs(args.arm_source),
             "camera_plan": _abs(args.camera_plan)}
    for p in [subject] + list(paths.values()):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    extra = {"candidate": {"path": str(subject), "sha256": _sha256(subject)},
             "subject": {"path": str(subject), "sha256": _sha256(subject)},
             "camera_plan": str(paths["camera_plan"]), "repo_root": str(_abs(".")),
             "registration_offset_mm": [float(x) for x in args.registration_offset_mm.split(",")]}
    for key in ("master", "glb", "arm_source"):
        extra[key] = {"path": str(paths[key]), "sha256": _sha256(paths[key])}
    return _whole_character(args, action="meshy-cuff-survey", result="SURVEYED", extra=extra)


def cmd_meshy_cuff_transfer(args) -> int:
    """The Meshy master's own cuff carried onto the parent at its source position (geometry + baked appearance)."""
    subject = _abs(args.subject)
    paths = {"master": _abs(args.master), "glb": _abs(args.glb), "camera_plan": _abs(args.camera_plan)}
    for p in [subject] + list(paths.values()):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "camera_plan": str(paths["camera_plan"]), "repo_root": str(_abs(".")),
             "registration_offset_mm": [float(x) for x in args.registration_offset_mm.split(",")]}
    for key in ("master", "glb"):
        extra[key] = {"path": str(paths[key]), "sha256": _sha256(paths[key])}
    return _whole_character(args, action="meshy-cuff-transfer", result="MESHY_CUFF_CANDIDATE_BUILT", extra=extra)


def cmd_cuff_source_pilot(args) -> int:
    """ISOLATED pilot: the actual Meshy cuff surface retopologised (sources come ONLY from the project binding)."""
    subject = _abs(args.subject)
    plan = _abs(args.camera_plan)
    for p in (subject, plan):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "camera_plan": str(plan), "repo_root": str(_abs("."))}
    return _whole_character(args, action="cuff-source-pilot", result="PILOT_BUILT", extra=extra)


def cmd_cuff_target_diagnostic(args) -> int:
    """TARGET_AUTHORING: the refused cuffs assembled on the parent as a SEPARATE
    candidate, plus at most one declared correction (--correction JSON); the
    component, its objects and the governing target come ONLY from the binding."""
    subject = _abs(args.subject)
    plan = _abs(args.camera_plan)
    for p in (subject, plan):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "camera_plan": str(plan), "repo_root": str(_abs("."))}
    if args.component_receipt:
        extra["component_receipt"] = str(_abs(args.component_receipt))
    if args.correction:
        cpath = _abs(args.correction)
        extra["correction"] = json.loads(cpath.read_text(encoding="utf-8"))
        extra["correction_file"] = {"path": str(cpath), "sha256": _sha256(cpath)}
    return _whole_character(args, action="cuff-target-diagnostic", result="DIAGNOSTIC_RENDERED", extra=extra)


def cmd_wrist_material_diagnostic(args) -> int:
    """STEP 1 of the wrist correction order: material only, no geometry.

    It produces a DIAGNOSTIC, never a candidate. The stage hashes every
    vertex coordinate before and after and refuses if one moved.
    """
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    extra = {"subject": {"path": str(subject), "sha256": _sha256(subject)},
             "repo_root": str(_abs("."))}
    if getattr(args, "boards_dir", None):
        extra["boards_dir"] = str(_abs(args.boards_dir))
    return _whole_character(
        args, action="wrist-material-diagnostic",
        result="MATERIAL_DIAGNOSTIC_COMPLETE", extra=extra)


def cmd_hand_integration(args) -> int:
    """One bounded integration candidate: accepted hands in, two authorised donors."""
    subject = _abs(args.subject)
    hands = _abs(args.accepted_hands_dir)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    if not hands.is_dir():
        _print({"result": "REFUSED", "why": f"missing {hands}"})
        return 1
    return _whole_character(
        args, action="hand-integration", result="INTEGRATED",
        extra={"subject": {"path": str(subject), "sha256": _sha256(subject)},
               "accepted_hands_dir": str(hands),
               "repo_root": str(_abs("."))})


def cmd_rig_bind(args) -> int:
    """Bind the accepted candidate to the working armature and measure it under the library poses."""
    subject = _abs(args.subject); receipt = _abs(args.subject_receipt); rig = _abs(args.rig)
    for p in (subject, receipt, rig):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    return _whole_character(
        args, action="rig-bind", result="BOUND",
        extra={"candidate": {"path": str(rig), "sha256": _sha256(rig)},
               "subject": {"path": str(subject), "sha256": _sha256(subject)}, "subject_receipt": str(receipt),
               "expected_source_sha256": args.expected_source_sha,
               "rig": {"path": str(rig), "sha256": _sha256(rig)}})


def cmd_uv_material_verify(args) -> int:
    """READ-ONLY UV/material verification of a bound candidate against the accepted one."""
    subject = _abs(args.subject); reference = _abs(args.reference)
    for p in (subject, reference):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    return _whole_character(
        args, action="uv-material-verify", result="VERIFIED",
        extra={"candidate": {"path": str(subject), "sha256": _sha256(subject)},
               "subject": {"path": str(subject), "sha256": _sha256(subject)}, "reference": {"path": str(reference), "sha256": _sha256(reference)}})


def cmd_unity_export(args) -> int:
    """Export the bound candidate to the FBX Unity reads; round-trip measured."""
    subject = _abs(args.subject); receipt = _abs(args.bind_receipt)
    for p in (subject, receipt):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    return _whole_character(
        args, action="unity-export", result="EXPORTED",
        extra={"candidate": {"path": str(subject), "sha256": _sha256(subject)},
               "subject": {"path": str(subject), "sha256": _sha256(subject)}, "bind_receipt": str(receipt)})


def cmd_rig_correct_hands(args) -> int:
    """Bounded hand/wrist rig correction on a bound candidate (finger retarget + hand weights)."""
    subject = _abs(args.subject); receipt = _abs(args.bind_receipt)
    for p in (subject, receipt):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    return _whole_character(
        args, action="rig-correct-hands", result="CORRECTED",
        extra={"candidate": {"path": str(subject), "sha256": _sha256(subject)},
               "subject": {"path": str(subject), "sha256": _sha256(subject)}, "bind_receipt": str(receipt)})


def cmd_pose_crossing_audit(args) -> int:
    """READ-ONLY: locate, cluster and render every crossing each library pose adds."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    return _whole_character(
        args, action="pose-crossing-audit", result="AUDITED",
        extra={"candidate": {"path": str(subject), "sha256": _sha256(subject)}, "subject": {"path": str(subject), "sha256": _sha256(subject)}})


def cmd_rig_correct_body(args) -> int:
    """Region weighting corrections on a bound candidate, driven by a pose-crossing-audit receipt."""
    subject = _abs(args.subject); audit = _abs(args.audit_receipt)
    for p in (subject, audit):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    return _whole_character(
        args, action="rig-correct-body", result="CORRECTED",
        extra={"candidate": {"path": str(subject), "sha256": _sha256(subject)}, "subject": {"path": str(subject), "sha256": _sha256(subject)}, "audit_receipt": str(audit)})


def cmd_hand_sculpt(args) -> int:
    """Rigid finger fan + thumb abduction on a bound candidate (geometry only)."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    return _whole_character(
        args, action="hand-sculpt", result="SCULPTED",
        extra={"candidate": {"path": str(subject), "sha256": _sha256(subject)}, "subject": {"path": str(subject), "sha256": _sha256(subject)}})


def cmd_hand_correctives(args) -> int:
    """Author corrective shape keys for the declared hand/wrist envelopes."""
    subject = _abs(args.subject)
    if not subject.is_file():
        _print({"result": "REFUSED", "why": f"missing {subject}"})
        return 1
    return _whole_character(
        args, action="hand-correctives", result="AUTHORED",
        extra={"candidate": {"path": str(subject), "sha256": _sha256(subject)}, "subject": {"path": str(subject), "sha256": _sha256(subject)}})


def cmd_pose_boards(args) -> int:
    """READ-ONLY matched before/after pose boards from a JSON pose/view plan."""
    plan = json.loads(_abs(args.plan).read_text(encoding="utf-8"))
    extra = {"candidate": {"path": str(_abs(args.after)), "sha256": _sha256(_abs(args.after))},
             "after": {"path": str(_abs(args.after)), "sha256": _sha256(_abs(args.after))},
             "poses": plan["poses"], "views": plan.get("views")}
    if args.before:
        extra["before"] = {"path": str(_abs(args.before)), "sha256": _sha256(_abs(args.before))}
    return _whole_character(args, action="pose-boards", result="BOARDS", extra=extra)


def cmd_adopt_diagnostic(args) -> int:
    """AUDITED DETERMINISTIC ADOPTION (Gary 2026-09-22): a DIAGNOSTIC_ONLY candidate enters the
    repaired-candidate lineage by RESOLUTION, never by regeneration -- the exact bytes on disk,
    the attested receipt, and Gary's scoped exception bound to this operation/sha/target are
    re-read and re-hashed; the record written is a function of those inputs and nothing else.
    The diagnostic receipt and boards are not touched."""
    import subprocess
    from datetime import datetime, timezone
    from factory.qa import repaireligibility as RE
    rp = _abs(args.repair_receipt)
    try:
        eligible = RE.resolve_repaired_candidate(REPO_ROOT, rp, expected_source_sha256=args.expected_source_sha)
        visual = RE.visual_acceptance(REPO_ROOT, eligible["candidate_sha256"])
    except RE.EligibilityError as exc:
        _print({"result": "REFUSED", "code": exc.code, "why": exc.why})
        return 1
    if not eligible.get("adopted_diagnostic"):
        _print({"result": "REFUSED", "why": "the receipt is not a diagnostic; a passing repair needs no adoption"})
        return 1
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()
    out_dir = REPO_ROOT / "docs" / "r14" / "evidence" / "phase-2" / "adoptions"; out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{eligible['candidate_sha256'][:16]}.json"
    if out.exists():
        prev = json.loads(out.read_text(encoding="utf-8"))
        if prev.get("resolution") == eligible:
            _print({"result": "ALREADY_ADOPTED", "record": str(out)})
            return 0
        _print({"result": "REFUSED", "why": f"an adoption record already exists at {out} and resolves differently; not overwritten"})
        return 1
    rec = {"schema": "af-lord-z-diagnostic-adoption/1", "kind": "AUDITED_DETERMINISTIC_ADOPTION", "recorded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "repo_head_at_adoption": head, "candidate_sha256": eligible["candidate_sha256"], "candidate_path": eligible["candidate_path"],
           "repair_receipt": {"path": eligible["repair_receipt_path"], "sha256": eligible["repair_receipt_sha256"], "operation_id": eligible["repair_operation_id"],
                              "verdict_preserved": RE.DIAGNOSTIC_VERDICT},
           "garys_records": {"scoped_exception": eligible["adopted_diagnostic"], "visual": visual},
           "resolution": eligible,
           "what_this_is_not": ["not a regeneration: no Blender ran, no byte of the candidate changed", "not promotion", "not publish", "not a headset request"]}
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print({"result": "ADOPTED", "record": str(out), "candidate_sha256": eligible["candidate_sha256"], "covered": eligible["adopted_diagnostic"]["covered"]})
    return 0


def cmd_prepare_handoff(args) -> int:
    """INTERACTIVE_RETOPOLOGY_HANDOFF: prepare the operator's .blend (no geometry change)."""
    candidate = _abs(args.candidate)
    source = _abs(args.source)
    if not candidate.is_file() or not source.is_file():
        _print({"result": "REFUSED", "why": "candidate rig or source candidate missing"})
        return 1
    return _whole_character(
        args, action="prepare-handoff", result="BUILT",
        extra={"candidate": {"path": str(candidate), "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "source_blend": str(source), "expected_source_sha256": args.source_sha,
               "target_faces": [int(x) for x in args.target_faces.split(",")],
               "named_vertices": [int(x) for x in args.named_vertices.split(",")]})


def cmd_verify_handoff(args) -> int:
    """INTERACTIVE_RETOPOLOGY_HANDOFF: verify the RETURNED .blend against the prepared one and the source."""
    candidate = _abs(args.candidate)
    prepared, returned, source = _abs(args.prepared), _abs(args.returned), _abs(args.source)
    for p in (candidate, prepared, returned, source):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    return _whole_character(
        args, action="verify-handoff", result="BUILT",
        extra={"candidate": {"path": str(candidate), "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "prepared_blend": str(prepared), "prepared_sha256": args.prepared_sha,
               "returned_blend": str(returned), "returned_sha256": _sha256(returned),
               "source_blend": str(source), "source_sha256": args.source_sha,
               "source_inherited": int(args.source_inherited)})


def cmd_designate_repaired_candidate(args) -> int:
    """Gary's local console ceremony: designate ONE verified repaired candidate.

    Never run by an agent session (console_refusals). Writes an exclusive
    response receipt and a VERIFIED gary chronicle event; the writer's
    resolver reads nothing else.
    """
    from factory.qa import repairdesignation as RD
    try:
        journal = RD.record_repaired_candidate_designation(
            args.verify_receipt, interactive=bool(args.interactive), result=args.result,
            repo_root=REPO_ROOT, avatar_id=catalog.AVATAR_ID, lineage_id=catalog.LINEAGE_ID)
    except RD.DesignationError as exc:
        _print({"result": "REFUSED", "code": exc.code, "why": exc.why})
        return 1
    _print({"result": "RECORDED", **journal})
    return 0


def cmd_medallion_field_replace(args) -> int:
    """EXACT_ARTWORK_FIELD_REPLACE on an AUTOMATICALLY ELIGIBLE repaired candidate only.

    Gary D15: no ceremony, no Lead discretion. Refuses here, before any
    lease, unless (1) the pendant-untangle receipt is attested and every
    technical gate in it passes (factory.qa.repaireligibility), (2) Gary's
    AUTHORISE_MEDALLION_ARTWORK decision for that exact candidate is on record, (3) the
    artwork hashes to the approved Source A, (4) the camera receipt is an
    attested V2 diagnostic made on THIS candidate.
    """
    from factory.qa import camerareceipt as CR
    from factory.qa import fieldreplace as FR
    from factory.qa import repaireligibility as RE

    repair_receipt = _abs(args.repair_receipt); artwork = _abs(args.artwork); spec_receipt = _abs(args.camera_specs_from)
    for p in (repair_receipt, artwork, spec_receipt):
        if not p.is_file():
            _print({"result": "REFUSED", "why": f"missing {p}"})
            return 1
    try:
        eligible = RE.resolve_repaired_candidate(REPO_ROOT, repair_receipt, expected_source_sha256=args.expected_source_sha)
        acceptance = RE.gary_decision(REPO_ROOT, eligible["candidate_sha256"], RE.MEDALLION_DECISION)
    except RE.EligibilityError as exc:
        _print({"result": "REFUSED", "code": exc.code, "why": exc.why})
        return 1
    art_sha = _sha256(artwork)
    try:
        FR.require_approved_artwork(art_sha, FR.APPROVED_ARTWORK_SHA256)
    except FR.FieldReplaceError as exc:
        _print({"result": "REFUSED", "why": str(exc)})
        return 1
    package, member = APPROVED_GLB
    try:
        target_sha = SC.load_census(_abs(args.census)).packages[package].members[member].sha256
    except (SC.SourceCensusError, KeyError) as exc:
        _print({"result": "REFUSED", "why": f"the census does not bind the approved GLB: {exc}"})
        return 1
    try:
        cam = CR.validate_diagnostic_receipt(spec_receipt, candidate_sha256=eligible["candidate_sha256"],
                                            target_sha256=target_sha, candidate_object=eligible["candidate_object"])
    except CR.CameraReceiptError as exc:
        _print({"result": "REFUSED", "why": f"camera receipt refused: {exc}"})
        return 1
    return _whole_character(
        args, action="medallion-field-replace", result="BUILT",
        extra={"candidate": {"path": eligible["candidate_path"], "sha256": eligible["candidate_sha256"]},
               "eligibility": eligible, "visual_acceptance": acceptance,
               "repair_receipt": {"path": str(repair_receipt), "sha256": _sha256(repair_receipt)},
               "expected_source_sha256": args.expected_source_sha,
               "artwork": {"path": str(artwork), "sha256": art_sha},
               "filter": "LANCZOS",
               "cameras": ["front", "three-quarter-front-left"],
               "camera_specs_receipt": {"path": str(spec_receipt), "sha256": cam["receipt_sha256"]}})


def cmd_local_repair(args) -> int:
    """LOCAL_INTERSECTION_REPAIR on a materialized candidate.blend."""
    candidate = _abs(args.candidate)
    repair_input = _abs(args.repair_input)
    if not candidate.is_file() or not repair_input.is_file():
        _print({"result": "REFUSED", "why": "candidate rig or repair input missing"})
        return 1
    return _whole_character(
        args, action="local-repair", result="BUILT",
        extra={"candidate": {"path": str(candidate), "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "repair_input_blend": str(repair_input),
               "repair_input_sha256": _sha256(repair_input),
               "reconstruction_of": args.reconstruction_of,
               "materialization_operation": repair_input.parent.name})


def cmd_feature_replace(args) -> int:
    """SURFACE_REPLACEMENT: connectors v2 + replacement features."""
    candidate = _abs(args.candidate)
    prepared = _abs(args.prepared)
    if not candidate.is_file() or not prepared.is_file():
        _print({"result": "REFUSED", "why": "candidate or prepared.blend missing"})
        return 1
    return _whole_character(
        args, action="feature-replace", result="BUILT",
        extra={"candidate": {"path": str(candidate), "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "prepared_blend": str(prepared), "prepared_sha256": _sha256(prepared),
               "prepared_operation": prepared.parent.name})


def cmd_feature_clean(args) -> int:
    """ROUTE C: canonical interfaces + structured feature shells."""
    candidate = _abs(args.candidate)
    prepared = _abs(args.prepared)
    if not candidate.is_file() or not prepared.is_file():
        _print({"result": "REFUSED", "why": "candidate or prepared.blend missing"})
        return 1
    return _whole_character(
        args, action="feature-clean", result="BUILT",
        extra={"candidate": {"path": str(candidate), "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "prepared_blend": str(prepared), "prepared_sha256": _sha256(prepared),
               "prepared_operation": prepared.parent.name})


def cmd_feature_assemble_2(args) -> int:
    """HYBRID_FEATURE_LAYER steps 6-7 from a feature-prepare operation."""
    candidate = _abs(args.candidate)
    prepared = _abs(args.prepared)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    if not prepared.is_file():
        _print({"result": "REFUSED", "why": f"no prepared.blend at {prepared}"})
        return 1
    return _whole_character(
        args, action="feature-assemble-2", result="BUILT",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "prepared_blend": str(prepared),
               "prepared_sha256": _sha256(prepared),
               "prepared_operation": prepared.parent.name})


def cmd_feature_prepare(args) -> int:
    """HYBRID_FEATURE_LAYER steps 1-5: B body, local cleanup, interface
    reprojection, projection-cap comparison, corrected mask boards."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="feature-prepare", result="PREPARED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_body_density_compare(args) -> int:
    """READ-ONLY: two reclaims of the Stage A body to one count, matched
    boards and silhouette difference. Chooses nothing."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="body-density-compare", result="COMPARED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "body_target": int(args.body_target)})


def cmd_feature_masks(args) -> int:
    """HYBRID_FEATURE_LAYER: authored feature masks rendered over the
    target and nothing else -- the stage stops for Gary's review."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="feature-masks", result="MASKS_RENDERED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_feature_assemble(args) -> int:
    """HYBRID_FEATURE_LAYER: Stage A body reproduced, head/hands at the
    contract rings, separate feature components, one assembled candidate."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="feature-assemble", result="BUILT",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_retopo_identity_2(args) -> int:
    """Stage B attempt 2 of HYBRID_GAME_ASSET_RETOPO: trim, relax-and-wrap,
    bridge, gate, save. One bounded whole-character pass."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="retopo-identity-2", result="BUILT",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_retopo_blockout(args) -> int:
    """Stage A of HYBRID_GAME_ASSET_RETOPO: the clean blockout."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="retopo-blockout", result="BUILT",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_fast_preview(args) -> int:
    """The whole character, reduced under the ceiling, rendered."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    extra = {"candidate": {"path": str(candidate),
                           "sha256": _sha256(candidate)},
             "mask_version": args.mask_version}
    if getattr(args, "save_blend", False):
        extra["save_blend"] = True
        extra["reconstruction_of"] = args.reconstruction_of
    return _whole_character(
        args, action="fast-preview", result="BUILT", extra=extra)


def cmd_bead_select(args) -> int:
    """Colour every selected lobe on the approved target."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="bead-select", result="SELECTED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_bead_ruler(args) -> int:
    """Rule the rim so its lobes can be selected by eye."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="bead-ruler", result="DRAWN",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_bead_landmarks(args) -> int:
    """Stage 2b: bind and draw the bead landmarks. Builds nothing."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="bead-landmarks", result="DRAWN",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_guide_overlay(args) -> int:
    """Draw the guide curve and every u=0 on the approved target."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="guide-overlay", result="DRAWN",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_build_ears(args) -> int:
    """The single bounded T4 ear build."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="build-ears", result="BUILT",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "projection_tail": args.projection_tail,
               "region_a_only": bool(args.region_a_only)})


def cmd_ab_bind(args) -> int:
    """Bind A / B1 / B2 per side and prove their ownership."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="ab-bind", result="BOUND",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_ab_overlay(args) -> int:
    """Draw Region A and Region B on the approved target surface."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="ab-overlay", result="OVERLAID",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_root_overlay(args) -> int:
    """Draw the proposed ear root boundary on the approved surface."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="root-overlay", result="OVERLAID",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_author_ears(args) -> int:
    """Exchange each old ear blade for a loft of the approved sections."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="author-ears", result="AUTHORED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "projection_tail": args.projection_tail})


def cmd_measure_ears(args) -> int:
    """Isolate the APPROVED ears, dump them, and render what was cut."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="measure-ears", result="MEASURED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)}})


def cmd_refit_t4(args) -> int:
    """T4 refit: remove the frozen mask, then re-author the exterior
    onto the approved GLB. Disposable copy; writes no .blend."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="refit-t4", result="REFIT",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version,
               "projection_tail": args.projection_tail,
               "rebuild_ornaments": bool(args.rebuild_ornaments)})


def cmd_remove_t4(args) -> int:
    """T4 removal, on a DISPOSABLE mesh copy. Writes no .blend.

    The verdict is not reached here. This produces the before and after
    mesh dumps; factory/qa/facemultiset.py compares them exactly,
    host-side, and renders nothing.
    """
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED",
                "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="remove-t4", result="REMOVED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mask_version": args.mask_version})


def cmd_author_ear_mask(args) -> int:
    """EXPLORE reports the ear's patches; FREEZE writes the mask."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED",
                "why": f"no candidate at {candidate}"})
        return 1
    chosen = (json.loads(args.chosen_patches)
              if args.chosen_patches else {})
    return _whole_character(
        args, action="author-ear-mask", result="AUTHORED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               "mode": args.mode, "chosen_patches": chosen,
               "pinch_relief": (json.loads(args.pinch_relief)
                                if args.pinch_relief else {})})


def cmd_audit_scaffold(args) -> int:
    """T4 step 1: audit the candidate head as a topology scaffold."""
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="audit-scaffold", result="AUDITED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)}})


def cmd_diagnose_quadriflow(args) -> int:
    """One bounded fault-localisation pass. Authors no geometry."""
    return _whole_character(
        args, action="diagnose-quadriflow", result="DIAGNOSED", extra={})


def cmd_author_head(args) -> int:
    """T4: rebuild the visible head and ears, against the approved GLB."""
    return _whole_character(
        args, action="author-head", result="AUTHORED",
        extra={"candidate": {"path": str(_abs(args.candidate)),
                             "sha256": _sha256(_abs(args.candidate))}}
        if getattr(args, "candidate", None) else {})


def cmd_measure_interfaces(args) -> int:
    """T3: the ten interfaces the head, hands and body must all hit.

    Read-only on both sources. The GLB is the appearance authority; the
    candidate is functional/topological authority and nothing more.
    """
    candidate = _abs(args.candidate)
    if not candidate.is_file():
        _print({"result": "REFUSED", "why": f"no candidate at {candidate}"})
        return 1
    return _whole_character(
        args, action="measure-interfaces", result="MEASURED",
        extra={"candidate": {"path": str(candidate),
                             "sha256": _sha256(candidate)},
               **_proxy_extra(args)})


def cmd_measure_master_regions(args) -> int:
    return _whole_character(
        args, action="measure-master-regions", result="MEASURED",
        extra={"render_diagnostic": bool(args.render_diagnostic),
               **_proxy_extra(args)})


def _csv(text) -> list:
    return [t.strip() for t in (text or "").split(",") if t.strip()]


def cmd_render_diagnostic(args) -> int:
    """Render-only. A WORK-FILE candidate must name its objects.

    `--candidate-objects` is the allow-list derived from the candidate's
    provenance (for the phase-2 work files: `af_candidate`). Without it
    the stage accepts only a file that holds one subject and nothing
    else, and refuses a default Cube, a rollback or the master.
    `--diagnostic-only-views` are bone-aimed close-ups (`jewellery`, ...)
    rendered beside the canonical rows and labelled as never canonical.
    """
    cameras = _csv(args.cameras)
    treatments = _csv(args.treatments or "textured")
    extra = {"cameras": cameras or ["front", "three-quarter-front-left"],
             "treatments": treatments,
             "candidate_sha256": args.candidate_sha256,
             "candidate_source": {"path": str(_abs(args.candidate))},
             "target_source": {"path": str(_abs(args.target))},
             **_proxy_extra(args)}
    if args.candidate_objects:
        extra["candidate_objects"] = _csv(args.candidate_objects)
    if args.diagnostic_only_views:
        extra["diagnostic_only_views"] = _csv(args.diagnostic_only_views)
    return _whole_character(
        args, action="render-diagnostic", result="RENDERED", extra=extra)


def cmd_render_checkpoint(args) -> int:
    return _whole_character(
        args, action="render-checkpoint", result="RENDERED",
        extra={"candidate_sha256": args.candidate_sha256,
               "candidate_source": {"path": str(_abs(args.candidate))},
               "target_source": {"path": str(_abs(args.target))},
               **_proxy_extra(args)})


def _proxy_extra(args) -> dict:
    """Name the proxy on every board, with both hashes, or name none."""
    equivalence = getattr(args, "equivalence_receipt", None)
    if not equivalence:
        return {}
    doc = json.loads(_abs(equivalence).read_text(encoding="utf-8"))
    if doc.get("classification") != PROXY_CLASS:
        raise SystemExit(
            f"{equivalence} classifies the .blend "
            f"{doc.get('classification')!r}, not {PROXY_CLASS}. A .blend "
            f"that has not passed equivalence is not a measurement source.")
    return {"derived_working_proxy": {
        "path": doc["derived_blend"]["path"],
        "sha256": doc["derived_blend"]["sha256"],
        "equivalence_receipt": str(equivalence)}}


def _whole_character(args, *, action, result, extra=None) -> int:
    evidence_root = _abs(args.evidence_root)
    staging = _abs(args.staging)
    receipt = _abs(args.receipt)
    if receipt.exists():
        _print({"result": "REFUSED",
                "why": f"receipt already exists at {receipt}; a retry uses "
                       f"a fresh namespace"})
        return 1
    subject = (extra or {}).get("subject")
    iteration, refused = _writer_gate(
        source_sha256=subject.get("sha256") if isinstance(subject, dict)
        else None, action=action)
    if refused:
        _print({"result": "REFUSED", "why": refused})
        return 1
    # the WORK the project package binds for this action travels in the job,
    # stamped by `_whole_character_job` (never hand-copied here); the stage
    # consumes the bound paths, and the shared boundary's postflight proves it
    extra = dict(extra or {})
    operation_id = args.operation_id or _operation_id()
    try:
        census = SC.load_census(_abs(args.census))
        foundation = C.load_foundation(REPO_ROOT)
        job, snapshots = _whole_character_job(
            census, evidence_root, staging, receipt, action=action,
            foundation=foundation, operation_id=operation_id, extra=extra)
    except (SC.SourceCensusError, ContractError, _iteration_error()) as exc:
        _print({"result": "REFUSED", "why": str(exc),
                "problems": getattr(exc, "problems", None)})
        return 1
    job_path = _write_exclusive(staging / "job.json", job)
    with contextlib.ExitStack() as stack:
        leases = [stack.enter_context(SC.snapshot_lease(s))
                  for s in snapshots]
        stage = _run_stage(STAGE, ["--job", str(job_path)],
                           timeout=args.timeout)
    launch = {
        "schema": "af-lord-z-stage-launch/1",
        "stage": STAGE, "job_path": str(job_path),
        "job_sha256": _sha256(job_path),
        "operation_id": operation_id,
        "leases": [{"path": str(l.snapshot_path), "sha256": l.sha256,
                    "enforced": l.enforced} for l in leases],
        "run_stage": stage,
        "iteration": iteration,
    }
    outcome, why = 1, None
    # THE SOURCE POSTFLIGHT RUNS AT THE SHARED BOUNDARY (tools/lb_qa.py
    # run_stage), from the artifacts, for every Lord Z caller. This wrapper
    # only reads its verdict -- and fails closed when it is absent.
    postflight = stage.get("source_postflight")
    if isinstance(postflight, dict):
        launch["source_consumption_problems"] = list(
            postflight.get("problems") or [])
    returncode = stage.get("stage_returncode", stage.get("returncode"))
    if not isinstance(postflight, dict):
        why = ("the shared launch boundary did not run the source "
               "postflight; nothing is adopted without it")
    elif returncode != 0:
        why = f"the stage exited {returncode}"
    elif stage.get("transaction_attestation") != "PASS":
        why = (f"transaction attestation is "
               f"{stage.get('transaction_attestation')!r}, not PASS")
    elif postflight.get("verdict") != "PASS":
        why = ("source consumption not proved: "
               + "; ".join(postflight.get("problems") or
                           [f"verdict {postflight.get('verdict')!r}"]))
    elif not stage.get("ok"):
        why = "the launch boundary reported the stage not ok"
    elif not receipt.is_file():
        why = "the stage exited 0 and wrote no receipt"
    else:
        outcome = 0
    launch["result"] = result if outcome == 0 else "FAILED"
    launch["why"] = why
    launch["receipt_path"] = str(receipt)
    launch["receipt_sha256"] = _sha256(receipt) if receipt.is_file() else None
    _write_exclusive(receipt.with_name(receipt.name + ".launch.json"), launch)
    _print({k: v for k, v in launch.items() if k != "run_stage"}
           | {"stage_returncode": stage.get("returncode"),
              "attestation": stage.get("transaction_attestation")})
    return outcome


def _verify_tree(foundation_path: Path, plans_dir: Path, assembly_path: Path
                 ) -> dict:
    """Everything the committed tree must satisfy, as one report."""
    report = {"result": "REFUSED", "problems": []}
    expected_base = REPO_ROOT / Path(*catalog.CONTRACTS_DIR.split("/"))
    for label, path, want in (("foundation", foundation_path,
                               expected_base / "foundation.json"),
                              ("plans", plans_dir, expected_base / "plans"),
                              ("assembly", assembly_path,
                               expected_base / "assembly.json")):
        if path.resolve() != want.resolve():
            report["problems"].append(
                f"{label} must be at {want}; the loaders read only the "
                f"canonical tree")
    if report["problems"]:
        return report
    try:
        foundation = C.load_foundation(REPO_ROOT)
        plans = C.load_component_plans(REPO_ROOT, foundation)
        assembly = C.load_assembly(REPO_ROOT, foundation)
    except ContractError as exc:
        report["problems"].append(str(exc))
        report["problems"].extend(exc.problems or [])
        return report
    mismatches = C.interface_mismatches(plans)
    report["problems"].extend(mismatches)
    order = C.topological_order(foundation)
    measurement = foundation.document["measurement"]
    receipt_path = _abs(measurement["receipt_path"])
    if receipt_path.is_file():
        actual = _sha256(receipt_path)
        if actual != measurement["receipt_sha256"]:
            report["problems"].append(
                f"measurement receipt {receipt_path} hashes {actual}, the "
                f"foundation binds {measurement['receipt_sha256']}")
        report["receipt"] = "REHASHED"
    else:
        report["receipt"] = "ABSENT_IN_THIS_CHECKOUT"
    report["foundation_sha256"] = foundation.sha256
    report["order"] = list(order)
    report["plans"] = len(plans)
    report["assembly_inputs"] = len(assembly["inputs"])
    if not report["problems"]:
        report["result"] = "VERIFIED"
    return report


def cmd_verify_foundation(args) -> int:
    report = _verify_tree(_abs(args.foundation), _abs(args.plans_dir),
                          _abs(args.assembly))
    _print(report)
    return 0 if report["result"] == "VERIFIED" else 1


# --- iteration verbs -------------------------------------------------------------------

def _refused(exc, extra=None) -> int:
    doc = {"result": "REFUSED", "why": str(exc),
           "problems": list(getattr(exc, "problems", None) or [])}
    if extra:
        doc.update(extra)
    _print(doc)
    return 1


def cmd_plan_status(args) -> int:
    try:
        plan = M.load_direct_plan(_abs(args.plan), repo_root=REPO_ROOT)
        intake = M.resolve_intake(REPO_ROOT, args.intake_checkpoint)
    except M.DirectMissionError as exc:
        return _refused(exc)
    _print({
        "result": "RESOLVED", "milestone": plan.milestone,
        "avatar_id": plan.avatar_id, "lineage_id": plan.lineage_id,
        "execution_mode": plan.execution_mode,
        "scheduler_authority": plan.scheduler_authority,
        "broker_launch": plan.broker_launch,
        "automatic_refill": plan.automatic_refill,
        "task_count": len(plan.task_ids),
        "intake_selection_path": str(intake.selection_path),
        "intake_selection_sha256": intake.selection_sha256,
        "intake_record_path": str(intake.intake_record_path),
        "intake_record_sha256": intake.intake_record_sha256,
        "intake_git_sha": intake.git_sha, "intake_branch": intake.branch,
        "untracked_count": len(intake.untracked),
        "untracked": [{"path": p, "sha256": h} for p, h in intake.untracked],
    })
    return 0


def cmd_status(args) -> int:
    pipeline = _abs(args.pipeline)
    try:
        plan = M.load_direct_plan(pipeline, repo_root=REPO_ROOT)
    except M.DirectMissionError as exc:
        return _refused(exc)
    rows = {}
    for tid in plan.task_ids:
        cid = plan.component_of.get(tid)
        if cid:
            sel = ST.selector_path(REPO_ROOT, cid)
            rows[tid] = ST.verify_pin(sel, repo_root=REPO_ROOT) if sel.exists() \
                else {"result": "ABSENT"}
    try:
        review = VS.review_status(pipeline, repo_root=REPO_ROOT)
        correction = VS.correction_status(pipeline, repo_root=REPO_ROOT)
    except ContractError as exc:
        return _refused(exc)
    _print({"result": "STATUS", "components": rows, "open_review": review,
            "open_correction": correction})
    return 0


def cmd_verify_pin(args) -> int:
    report = ST.verify_pin(_abs(args.pin), repo_root=REPO_ROOT)
    _print(report)
    return 0 if report["result"] == "VERIFIED" else 1


def cmd_verify_source_pin(args) -> int:
    from factory.components import sourceimport as SI
    try:
        pin = SI.verify_pin(_abs(args.pin), repo_root=REPO_ROOT)
    except ContractError as exc:
        return _refused(exc)
    _print({"result": "VERIFIED", **pin})
    return 0


def cmd_run(args) -> int:
    try:
        receipt = RN.run_iteration(
            _abs(args.plan), args.iteration, _abs(args.source_import),
            staging=_abs(args.staging), receipt_out=_abs(args.receipt),
            repo_root=REPO_ROOT,
            parent_receipt=_abs(args.parent_receipt) if args.parent_receipt else None,
            defect=_abs(args.defect) if args.defect else None,
            producer=_producer, git=_git(REPO_ROOT), timeout=args.timeout)
    except ContractError as exc:
        return _refused(exc)
    _print({"result": "PRODUCED", "receipt_path": str(receipt.path),
            "receipt_sha256": receipt.sha256, "candidate_id": receipt.candidate_id,
            "candidate_sha256": receipt.candidate_sha256,
            "staging_root": receipt.staging_root,
            "technical": {k: v.get("status") for k, v in receipt.technical.items()}})
    return 0


def cmd_verify(args) -> int:
    try:
        receipt = RN.load_receipt(_abs(args.iteration_receipt), repo_root=REPO_ROOT,
                                  require_staging=True)
    except ContractError as exc:
        return _refused(exc)
    _print({"result": "VERIFIED", "candidate_id": receipt.candidate_id,
            "candidate_sha256": receipt.candidate_sha256,
            "receipt_sha256": receipt.sha256, "staging_root": receipt.staging_root})
    return 0


def cmd_inspect(args) -> int:
    try:
        out = RV.inspect(_abs(args.plan), _abs(args.iteration_receipt),
                         _abs(args.staging), _abs(args.out), _abs(args.result),
                         repo_root=REPO_ROOT)
    except ContractError as exc:
        return _refused(exc)
    _print(json.loads(out.result_path.read_text(encoding="utf-8")))
    return 0


def cmd_review_status(args) -> int:
    try:
        status = VS.review_status(_abs(args.pipeline), repo_root=REPO_ROOT,
                                  component=args.component,
                                  require_resolution=args.require_resolution)
    except ContractError as exc:
        return _refused(exc)
    _print(status)
    return 0


def cmd_correction_status(args) -> int:
    try:
        status = VS.correction_status(_abs(args.pipeline), repo_root=REPO_ROOT,
                                      require_phase=args.require_phase)
    except ContractError as exc:
        return _refused(exc)
    _print(status)
    return 0


def _two_lines(request: Path, result: Path) -> None:
    """Exactly the two copy-ready lines for an ordinary local PowerShell."""
    command = VS._interactive_command(REPO_ROOT, request, result)
    print("Set-Location -LiteralPath 'C:\\Projects\\vrchat-avatar-factory'")
    print(command)


class _ConsoleOut:
    """sys.stdout as the ceremony sees it: the seam decides `isatty`."""

    def isatty(self) -> bool:
        return _stdout_tty()

    def write(self, text):
        return sys.stdout.write(text)

    def flush(self):
        return sys.stdout.flush()


def cmd_record_visual_decision(args) -> int:
    request = _abs(args.request)
    result = _abs(args.result)
    console = _ConsoleOut()
    ancestry = _ancestry()
    refusals = VS.console_refusals(stdin=sys.stdin, stdout=console,
                                   env=_env(), ancestry=ancestry)
    if refusals:
        _two_lines(request, result)
        return 1
    try:
        doc = VS.record_visual_decision(
            request, interactive=args.interactive, result=result, repo_root=REPO_ROOT,
            stdin=sys.stdin, stdout=console, env=_env(), ancestry=ancestry,
            git=_ceremony_git(REPO_ROOT), challenge=_challenge())
    except ContractError as exc:
        return _refused(exc)
    _print(doc)
    return 0


def cmd_freeze(args) -> int:
    try:
        doc = VS.freeze(_abs(args.plan), _abs(args.iteration_receipt),
                        _abs(args.visual_request), _abs(args.candidate_location),
                        _abs(args.result), repo_root=REPO_ROOT)
    except ContractError as exc:
        return _refused(exc)
    _print(doc)
    return 0


def cmd_record_defect(args) -> int:
    try:
        plan_doc = json.loads(_abs(args.plan).read_text(encoding="utf-8"))
        parent = RN.load_receipt(_abs(args.parent_receipt), repo_root=REPO_ROOT)
        if parent.component_id != plan_doc.get("component_id"):
            raise RN.IterationError("the parent receipt is not for the plan's component")
        request_path = _abs(args.visual_request)
        pair = RV.verify_request_pair(request_path,
                                      request_path.with_name("request-receipt.json"),
                                      repo_root=REPO_ROOT)
        response_path = _abs(args.visual_response)
        response = json.loads(response_path.read_text(encoding="utf-8"))
        VS._schema(response, VS.RESPONSE_SCHEMA_FILE, "visual response")
        if response.get("request_id") != pair["request"]["request_id"] or \
                response.get("request_sha256") != pair["request_sha256"]:
            raise RN.IterationError("the response does not answer this request")
        rejected = RN.RejectedVisual(
            request_id=pair["request"]["request_id"], gate=pair["request"]["gate"],
            candidate_id=pair["request"]["candidate_id"],
            candidate_sha256=pair["request"]["candidate_sha256"],
            verdict=response["response"],
            request_path=_rel(request_path), request_sha256=pair["request_sha256"],
            response_path=_rel(response_path), response_sha256=_sha256(response_path),
            input_component_sha256s=tuple(pair["request"].get("input_component_sha256s") or ()),
            camera_ids=tuple(b["camera_id"] for b in pair["request"]["boards"]))
        spec = RN.load_correction_spec(_abs(args.correction_spec))
        packet = RN.record_defect(rejected, parent, spec, repo_root=REPO_ROOT,
                                  out=_abs(args.out))
        VS.open_correction_selector(packet, repo_root=REPO_ROOT)
    except (ContractError, OSError, ValueError) as exc:
        return _refused(exc)
    _print(json.loads(packet.path.read_text(encoding="utf-8")))
    return 0


def cmd_withdraw_defect(args) -> int:
    try:
        out = VS.withdraw_defect(_abs(args.defect), repo_root=REPO_ROOT, reason=args.reason)
    except (ContractError, OSError, ValueError) as exc:
        return _refused(exc)
    _print({"result": "DEFECT_WITHDRAWN", "withdrawal_path": str(out)})
    return 0


def cmd_record_correction_red(args) -> int:
    try:
        sel = VS.record_correction_red(_abs(args.defect), _abs(args.test),
                                       _abs(args.junit), args.exit_code,
                                       repo_root=REPO_ROOT)
    except ContractError as exc:
        return _refused(exc)
    _print({"result": "RED_PROVEN", **sel})
    return 0


def cmd_withdraw(args) -> int:
    try:
        measured = json.loads(_abs(args.measured).read_text(encoding="utf-8"))
        out = RN.withdraw_candidate(
            _abs(args.iteration_receipt), repo_root=REPO_ROOT, reason=args.reason,
            measured=measured, boards=[_abs(b) for b in args.board])
    except (ContractError, OSError, ValueError) as exc:
        return _refused(exc)
    _print({"result": "WITHDRAWN", "withdrawal_path": str(out),
            "withdrawal_sha256": RN._sha256_file(out)})
    return 0


def _rel(path: Path) -> str:
    from pathlib import PurePosixPath
    try:
        return PurePosixPath(Path(path).resolve().relative_to(
            REPO_ROOT.resolve())).as_posix()
    except ValueError:
        return str(path)


# --- main ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="af-lord-z-components")
    sub = parser.add_subparsers(dest="verb", required=True)

    m = sub.add_parser("measure-foundation")
    m.add_argument("--census", required=True)
    m.add_argument("--evidence-root", required=True)
    m.add_argument("--staging", required=True)
    m.add_argument("--receipt", required=True)
    m.add_argument("--timeout", type=int, default=3600)
    m.set_defaults(func=cmd_measure_foundation)

    mhd = sub.add_parser("measure-head")
    mhd.add_argument("--census", required=True)
    mhd.add_argument("--evidence-root", required=True)
    mhd.add_argument("--staging", required=True)
    mhd.add_argument("--receipt", required=True)
    mhd.add_argument("--timeout", type=int, default=3600)
    mhd.set_defaults(func=cmd_measure_head)

    def _wc(parser):
        parser.add_argument("--census", required=True)
        parser.add_argument("--evidence-root", required=True)
        parser.add_argument("--staging", required=True)
        parser.add_argument("--receipt", required=True)
        parser.add_argument("--operation-id", default=None)
        parser.add_argument("--timeout", type=int, default=7200)
        return parser

    # The gate the derived .blend must pass before it is a measurement
    # source at all. Read-only; neither source is modified.
    eq = _wc(sub.add_parser("verify-master-equivalence"))
    eq.add_argument("--derived-blend", default=None)
    eq.set_defaults(func=cmd_verify_master_equivalence)

    rf = _wc(sub.add_parser("refit-head"))
    rf.add_argument("--candidate", required=True)
    rf.set_defaults(func=cmd_refit_head)

    ex = _wc(sub.add_parser("export-t4"))
    ex.add_argument("--candidate", required=True)
    ex.add_argument("--mask-version", required=True,
                    choices=("v1", "v2"),
                    help="which frozen ear mask to paint red; required, "
                         "because an overlay must say what it shows")
    ex.set_defaults(func=cmd_export_t4)

    d2 = _wc(sub.add_parser("donor-board2"))
    d2.add_argument("--candidate", required=True)
    d2.set_defaults(func=cmd_donor_board2)

    db = _wc(sub.add_parser("donor-board"))
    db.add_argument("--candidate", required=True)
    db.set_defaults(func=cmd_donor_board)

    ds = _wc(sub.add_parser("donor-sweep"))
    ds.add_argument("--candidate", required=True)
    ds.set_defaults(func=cmd_donor_sweep)

    ea = _wc(sub.add_parser("ear-ledger-adaptive"))
    ea.add_argument("--candidate", required=True)
    ea.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    ea.set_defaults(func=cmd_ear_ledger_adaptive)

    el = _wc(sub.add_parser("ear-ledger"))
    el.add_argument("--candidate", required=True)
    el.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    el.set_defaults(func=cmd_ear_ledger)

    bl = _wc(sub.add_parser("author-blade"))
    bl.add_argument("--candidate", required=True)
    bl.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    bl.set_defaults(func=cmd_author_blade)

    rm = _wc(sub.add_parser("author-rim"))
    rm.add_argument("--candidate", required=True)
    rm.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    rm.set_defaults(func=cmd_author_rim)

    ro2 = _wc(sub.add_parser("rim-overlay"))
    ro2.add_argument("--candidate", required=True)
    ro2.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    ro2.set_defaults(func=cmd_rim_overlay)

    ri = _wc(sub.add_parser("retopo-identity"))
    ri.add_argument("--candidate", required=True)
    ri.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    ri.set_defaults(func=cmd_retopo_identity)

    pp = _wc(sub.add_parser("pendant-patch"))
    pp.add_argument("--candidate", required=True)
    pp.add_argument("--repair-input", required=True)
    pp.add_argument("--expected-sha", required=True)
    pp.add_argument("--target-faces", required=True, help="comma-separated face indices of the crossing")
    pp.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    pp.add_argument("--structured", action="store_true", help="constrained local Delaunay over master-sampled points instead of a fan")
    pp.add_argument("--rings", type=int, default=2)
    pp.add_argument("--expected-faces", type=int, default=0)
    pp.add_argument("--expected-boundary", type=int, default=0)
    pp.set_defaults(func=cmd_pendant_patch)

    pu = _wc(sub.add_parser("pendant-untangle"))
    pu.add_argument("--candidate", required=True, help="the rigged working avatar (cameras/bones)")
    pu.add_argument("--repair-input", required=True, help="the candidate.blend holding af_candidate + af_master")
    pu.add_argument("--expected-sha", required=True)
    pu.add_argument("--target-faces", required=True, help="comma-separated face indices of the crossing")
    pu.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    pu.add_argument("--max-rings-a", type=int, default=3)
    pu.add_argument("--max-rings-b", type=int, default=4)
    pu.add_argument("--route-a-only", action="store_true")
    pu.set_defaults(func=cmd_pendant_untangle)

    pr = _wc(sub.add_parser("pendant-reconstruct"))
    pr.add_argument("--candidate", required=True, help="the rigged working avatar (cameras/bones)")
    pr.add_argument("--repair-input", required=True, help="the candidate.blend holding af_candidate + af_master")
    pr.add_argument("--expected-sha", required=True)
    pr.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    pr.add_argument("--spacings", default=None, help="comma-separated parameters in metres (refine: edge targets fine to coarse; structured: sampling spacings)")
    pr.add_argument("--diagnostic-only", default=None, help="materialise exactly this one attempt (metres) for Gary's eyes even when a fit gate refuses it; never repaired, never eligible")
    pr.add_argument("--route", default="refine", choices=("refine", "structured"), help="refine = subdivide long edges + project to the master (default); structured = height-field rebuild")
    pr.set_defaults(func=cmd_pendant_reconstruct)

    mv = _wc(sub.add_parser("medallion-verify"))
    mv.add_argument("--candidate", required=True, help="the rigged working avatar (cameras/bones)")
    mv.add_argument("--subject", required=True, help="the adopted candidate .blend")
    mv.add_argument("--subject-receipt", required=True, help="the subject's repair/diagnostic receipt (eligibility is re-derived)")
    mv.add_argument("--reference", required=True, help="the candidate Gary's MEDALLION_VISUAL_ACCEPTED_FOR_V1 was ruled on")
    mv.set_defaults(func=cmd_medallion_verify)

    wss = _wc(sub.add_parser("wrist-silhouette-sweep"))
    wss.add_argument("--subject", required=True, help="the d45 base")
    wss.add_argument("--boards-dir", default=None)
    wss.set_defaults(func=cmd_wrist_silhouette_sweep)

    wcc = _wc(sub.add_parser("wrist-corrected-candidate"))
    wcc.add_argument("--subject", required=True, help="the refused candidate")
    wcc.add_argument("--boards-dir", default=None)
    wcc.set_defaults(func=cmd_wrist_corrected_candidate)

    wcr = _wc(sub.add_parser("wrist-cuff-rebuild"))
    wcr.add_argument("--subject", required=True, help="the refused d45 candidate")
    wcr.add_argument("--boards-dir", default=None)
    wcr.set_defaults(func=cmd_wrist_cuff_rebuild)

    wsc = _wc(sub.add_parser("wrist-separate-cuff"))
    wsc.add_argument("--subject", required=True, help="the preserved d45 candidate")
    wsc.add_argument("--compare", default=None, help="a refused candidate rendered beside it")
    wsc.add_argument("--boards-dir", default=None)
    wsc.set_defaults(func=cmd_wrist_separate_cuff)

    mcs = _wc(sub.add_parser("meshy-cuff-survey"))
    mcs.add_argument("--subject", required=True, help="the current parent (d45)")
    mcs.add_argument("--master", required=True)
    mcs.add_argument("--glb", required=True)
    mcs.add_argument("--arm-source", required=True, help="arm-extract output holding MeshyCuff_*")
    mcs.add_argument("--camera-plan", required=True, help="JSON camera plan shared by every board")
    mcs.add_argument("--registration-offset-mm", required=True,
                     help="x,y,z: the master-to-candidate offset the arm extract recorded")
    mcs.set_defaults(func=cmd_meshy_cuff_survey)

    mct = _wc(sub.add_parser("meshy-cuff-transfer"))
    mct.add_argument("--subject", required=True, help="the preserved parent (d45)")
    mct.add_argument("--master", required=True)
    mct.add_argument("--glb", required=True)
    mct.add_argument("--camera-plan", required=True)
    mct.add_argument("--registration-offset-mm", required=True)
    mct.set_defaults(func=cmd_meshy_cuff_transfer)

    csp = _wc(sub.add_parser("cuff-source-pilot"))
    csp.add_argument("--subject", required=True, help="the parent, compared only (d45)")
    csp.add_argument("--camera-plan", required=True)
    csp.set_defaults(func=cmd_cuff_source_pilot)

    ctd = _wc(sub.add_parser("cuff-target-diagnostic"))
    ctd.add_argument("--subject", required=True, help="the parent (d45); never written")
    ctd.add_argument("--camera-plan", required=True)
    ctd.add_argument("--component-receipt", help="the refused component's run receipt (for its fit figures)")
    ctd.add_argument("--correction", help="JSON: ONE declared, scoped correction")
    ctd.set_defaults(func=cmd_cuff_target_diagnostic)

    wcs = _wc(sub.add_parser("wrist-clay-silhouette"))
    wcs.add_argument("--subject", required=True, help="the refused d45 candidate")
    wcs.add_argument("--boards-dir", default=None)
    wcs.set_defaults(func=cmd_wrist_clay_silhouette)

    wgd = _wc(sub.add_parser("wrist-geometry-diagnostic"))
    wgd.add_argument("--subject", required=True, help="the refused candidate")
    wgd.add_argument("--boards-dir", default=None)
    wgd.set_defaults(func=cmd_wrist_geometry_diagnostic)

    wmd = _wc(sub.add_parser("wrist-material-diagnostic"))
    wmd.add_argument("--subject", required=True, help="the refused candidate")
    wmd.add_argument("--boards-dir", default=None)
    wmd.set_defaults(func=cmd_wrist_material_diagnostic)

    hi = _wc(sub.add_parser("hand-integration"))
    hi.add_argument("--subject", required=True, help="the candidate whose hands are replaced")
    hi.add_argument("--accepted-hands-dir", required=True, help="dir holding laneA-left.blend / laneA-right.blend")
    hi.set_defaults(func=cmd_hand_integration)

    fcx = _wc(sub.add_parser("forearm-connector"))
    fcx.add_argument("--subject", required=True, help="the candidate whose forearms define the wrist seam")
    fcx.set_defaults(func=cmd_forearm_connector)

    rb = _wc(sub.add_parser("rig-bind"))
    rb.add_argument("--subject", required=True, help="the accepted candidate .blend")
    rb.add_argument("--subject-receipt", required=True)
    rb.add_argument("--expected-source-sha", required=True, help="the ruled source the subject's receipt must have started from")
    rb.add_argument("--rig", required=True, help="the working avatar rigged.blend (armature + weight source)")
    rb.set_defaults(func=cmd_rig_bind)

    uv = _wc(sub.add_parser("uv-material-verify"))
    uv.add_argument("--subject", required=True, help="the bound candidate .blend")
    uv.add_argument("--reference", required=True, help="the accepted candidate .blend it was bound from")
    uv.set_defaults(func=cmd_uv_material_verify)

    ue = _wc(sub.add_parser("unity-export"))
    ue.add_argument("--subject", required=True, help="the bound candidate .blend (rig-bind output)")
    ue.add_argument("--bind-receipt", required=True)
    ue.set_defaults(func=cmd_unity_export)

    rh = _wc(sub.add_parser("rig-correct-hands"))
    rh.add_argument("--subject", required=True, help="the bound candidate .blend (rig-bind output)")
    rh.add_argument("--bind-receipt", required=True)
    rh.set_defaults(func=cmd_rig_correct_hands)

    pa = _wc(sub.add_parser("pose-crossing-audit"))
    pa.add_argument("--subject", required=True, help="a bound candidate .blend")
    pa.set_defaults(func=cmd_pose_crossing_audit)

    rcb = _wc(sub.add_parser("rig-correct-body"))
    rcb.add_argument("--subject", required=True, help="the bound candidate .blend (hands-corrected)")
    rcb.add_argument("--audit-receipt", required=True, help="the pose-crossing-audit receipt made on it")
    rcb.set_defaults(func=cmd_rig_correct_body)

    hs = _wc(sub.add_parser("hand-sculpt"))
    hs.add_argument("--subject", required=True, help="the bound candidate .blend")
    hs.set_defaults(func=cmd_hand_sculpt)

    hc = _wc(sub.add_parser("hand-correctives"))
    hc.add_argument("--subject", required=True, help="the bound candidate .blend")
    hc.set_defaults(func=cmd_hand_correctives)

    pb = _wc(sub.add_parser("pose-boards"))
    pb.add_argument("--after", required=True, help="the candidate .blend to show")
    pb.add_argument("--before", default=None, help="the candidate .blend to compare against")
    pb.add_argument("--plan", required=True, help="JSON: {poses: {name: {rot: {bone: [axis, deg]}, keys: {shape: value}}}, views: [...]}")
    pb.set_defaults(func=cmd_pose_boards)

    ad = sub.add_parser("adopt-diagnostic", help="audited deterministic adoption of a DIAGNOSTIC_ONLY candidate under Gary's bound scoped exception (host-side, no Blender)")
    ad.add_argument("--repair-receipt", required=True)
    ad.add_argument("--expected-source-sha", required=True)
    ad.set_defaults(func=cmd_adopt_diagnostic)

    ph = _wc(sub.add_parser("prepare-handoff"))
    ph.add_argument("--candidate", required=True, help="the rigged working avatar (camera framing authority)")
    ph.add_argument("--source", required=True, help="the exact candidate .blend to hand off")
    ph.add_argument("--source-sha", required=True)
    ph.add_argument("--target-faces", default="31948,32186")
    ph.add_argument("--named-vertices", default="16021,16189,16316,16542")
    ph.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    ph.set_defaults(func=cmd_prepare_handoff)

    dr = sub.add_parser("designate-repaired-candidate",
                        help="Gary's local console ceremony: designate one verified repaired candidate by its verify-handoff receipt")
    dr.add_argument("--verify-receipt", required=True, help="the verify-handoff receipt.json (VERIFIED_AWAITING_GARY)")
    dr.add_argument("--interactive", action="store_true", help="required; there is no non-interactive form")
    dr.add_argument("--result", default="builds/_work/lord-z-phase2/designation-result.json")
    dr.set_defaults(func=cmd_designate_repaired_candidate)

    mf = _wc(sub.add_parser("medallion-field-replace"))
    mf.add_argument("--repair-receipt", required=True, help="the attested pendant-untangle receipt.json; the candidate is its output blend")
    mf.add_argument("--expected-source-sha", required=True, help="the ruled source candidate sha256 the repair must have started from")
    mf.add_argument("--artwork", required=True, help="Source A: exact-A-sheet-accessories-pendant-field-rgba-native.png")
    mf.add_argument("--camera-specs-from", required=True, help="the render-diagnostic receipt.json made on THIS candidate (attested, V2, jewellery)")
    mf.set_defaults(func=cmd_medallion_field_replace)

    vh = _wc(sub.add_parser("verify-handoff"))
    vh.add_argument("--candidate", required=True)
    vh.add_argument("--prepared", required=True)
    vh.add_argument("--prepared-sha", required=True)
    vh.add_argument("--returned", required=True)
    vh.add_argument("--source", required=True)
    vh.add_argument("--source-sha", required=True)
    vh.add_argument("--source-inherited", type=int, default=1, help="inherited crossings on the source (must not increase)")
    vh.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    vh.set_defaults(func=cmd_verify_handoff)

    lr = _wc(sub.add_parser("local-repair"))
    lr.add_argument("--candidate", required=True)
    lr.add_argument("--repair-input", required=True)
    lr.add_argument("--reconstruction-of", default=None)
    lr.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    lr.set_defaults(func=cmd_local_repair)

    fr = _wc(sub.add_parser("feature-replace"))
    fr.add_argument("--candidate", required=True)
    fr.add_argument("--prepared", required=True)
    fr.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    fr.set_defaults(func=cmd_feature_replace)

    fc = _wc(sub.add_parser("feature-clean"))
    fc.add_argument("--candidate", required=True)
    fc.add_argument("--prepared", required=True)
    fc.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    fc.set_defaults(func=cmd_feature_clean)

    fa2 = _wc(sub.add_parser("feature-assemble-2"))
    fa2.add_argument("--candidate", required=True)
    fa2.add_argument("--prepared", required=True)
    fa2.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    fa2.set_defaults(func=cmd_feature_assemble_2)

    fp = _wc(sub.add_parser("feature-prepare"))
    fp.add_argument("--candidate", required=True)
    fp.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    fp.set_defaults(func=cmd_feature_prepare)

    bd = _wc(sub.add_parser("body-density-compare"))
    bd.add_argument("--candidate", required=True)
    bd.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    bd.add_argument("--body-target", required=True, type=int)
    bd.set_defaults(func=cmd_body_density_compare)

    fm = _wc(sub.add_parser("feature-masks"))
    fm.add_argument("--candidate", required=True)
    fm.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    fm.set_defaults(func=cmd_feature_masks)

    fa = _wc(sub.add_parser("feature-assemble"))
    fa.add_argument("--candidate", required=True)
    fa.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    fa.set_defaults(func=cmd_feature_assemble)

    ri2 = _wc(sub.add_parser("retopo-identity-2"))
    ri2.add_argument("--candidate", required=True)
    ri2.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    ri2.set_defaults(func=cmd_retopo_identity_2)

    rb = _wc(sub.add_parser("retopo-blockout"))
    rb.add_argument("--candidate", required=True)
    rb.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    rb.set_defaults(func=cmd_retopo_blockout)

    fp = _wc(sub.add_parser("fast-preview"))
    fp.add_argument("--candidate", required=True)
    fp.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    fp.add_argument("--save-blend", action="store_true",
                    help="recipe-exact materialization: save candidate.blend right after the collapse pass")
    fp.add_argument("--reconstruction-of", default=None,
                    help="the unsaved operation this run reconstructs (recorded, never claimed identical)")
    fp.set_defaults(func=cmd_fast_preview)

    bs = _wc(sub.add_parser("bead-select"))
    bs.add_argument("--candidate", required=True)
    bs.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    bs.set_defaults(func=cmd_bead_select)

    br = _wc(sub.add_parser("bead-ruler"))
    br.add_argument("--candidate", required=True)
    br.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    br.set_defaults(func=cmd_bead_ruler)

    bm = _wc(sub.add_parser("bead-landmarks"))
    bm.add_argument("--candidate", required=True)
    bm.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    bm.set_defaults(func=cmd_bead_landmarks)

    go = _wc(sub.add_parser("guide-overlay"))
    go.add_argument("--candidate", required=True)
    go.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    go.set_defaults(func=cmd_guide_overlay)

    be = _wc(sub.add_parser("build-ears"))
    be.add_argument("--candidate", required=True)
    be.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    be.add_argument("--projection-tail", type=int, default=6)
    be.add_argument("--region-a-only", action="store_true",
                    help="build Region A and stop, so the loft can be "
                         "judged on its own")
    be.set_defaults(func=cmd_build_ears)

    bd = _wc(sub.add_parser("ab-bind"))
    bd.add_argument("--candidate", required=True)
    bd.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    bd.set_defaults(func=cmd_ab_bind)

    ab = _wc(sub.add_parser("ab-overlay"))
    ab.add_argument("--candidate", required=True)
    ab.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    ab.set_defaults(func=cmd_ab_overlay)

    ro = _wc(sub.add_parser("root-overlay"))
    ro.add_argument("--candidate", required=True)
    ro.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    ro.set_defaults(func=cmd_root_overlay)

    ae = _wc(sub.add_parser("author-ears"))
    ae.add_argument("--candidate", required=True)
    ae.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    ae.add_argument("--projection-tail", type=int, default=6)
    ae.set_defaults(func=cmd_author_ears)

    me = _wc(sub.add_parser("measure-ears"))
    me.add_argument("--candidate", required=True)
    me.set_defaults(func=cmd_measure_ears)

    rt = _wc(sub.add_parser("refit-t4"))
    rt.add_argument("--candidate", required=True)
    rt.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    rt.add_argument("--projection-tail", type=int, default=6,
                    help="how much displacement smoothing remains at the "
                         "end; 0 lands exactly on the approved surface "
                         "and aliases against its 222,994 faces")
    rt.add_argument("--rebuild-ornaments", action="store_true",
                    help="after the refit, span the ear holes and push "
                         "the patches onto the approved surface")
    rt.set_defaults(func=cmd_refit_t4)

    rm = _wc(sub.add_parser("remove-t4"))
    rm.add_argument("--candidate", required=True)
    rm.add_argument("--mask-version", required=True, choices=("v1", "v2"))
    rm.set_defaults(func=cmd_remove_t4)

    em = _wc(sub.add_parser("author-ear-mask"))
    em.add_argument("--candidate", required=True)
    em.add_argument("--mode", default="explore",
                    choices=("explore", "freeze", "remove", "overlay"))
    em.add_argument("--chosen-patches", default=None)
    em.add_argument("--pinch-relief", default=None)
    em.set_defaults(func=cmd_author_ear_mask)

    asf = _wc(sub.add_parser("audit-scaffold"))
    asf.add_argument("--candidate", required=True)
    asf.set_defaults(func=cmd_audit_scaffold)

    dq = _wc(sub.add_parser("diagnose-quadriflow"))
    dq.set_defaults(func=cmd_diagnose_quadriflow)

    ah = _wc(sub.add_parser("author-head"))
    ah.add_argument("--candidate", default=None)
    ah.set_defaults(func=cmd_author_head)

    mi = _wc(sub.add_parser("measure-interfaces"))
    mi.add_argument("--candidate", required=True)
    mi.add_argument("--equivalence-receipt", default=None)
    mi.set_defaults(func=cmd_measure_interfaces)

    mr = _wc(sub.add_parser("measure-master-regions"))
    mr.add_argument("--equivalence-receipt", default=None)
    mr.add_argument("--render-diagnostic", action="store_true")
    mr.set_defaults(func=cmd_measure_master_regions)

    ha = _wc(sub.add_parser("audit-hand-isolation"))
    ha.add_argument("--candidate", required=True)
    ha.set_defaults(func=cmd_audit_hand_isolation)

    hh = _wc(sub.add_parser("review-head-and-hands"))
    hh.add_argument("--candidate", required=True)
    hh.add_argument("--render-closeups", action="store_true")
    hh.set_defaults(func=cmd_review_head_and_hands)

    cp = _wc(sub.add_parser("verify-candidate-provenance"))
    cp.add_argument("--candidate", required=True)
    cp.add_argument("--cameras", default="front,face")
    cp.add_argument("--render-diagnostic", action="store_true")
    cp.set_defaults(func=cmd_verify_candidate_provenance)

    rd = _wc(sub.add_parser("render-diagnostic"))
    rd.add_argument("--target", required=True)
    rd.add_argument("--candidate", required=True)
    rd.add_argument("--candidate-sha256", required=True)
    rd.add_argument("--cameras", default=None)
    rd.add_argument("--treatments", default="textured")
    rd.add_argument("--equivalence-receipt", default=None)
    rd.add_argument("--candidate-objects", default=None,
                    help="comma-separated mesh names that ARE the candidate in a work file")
    rd.add_argument("--diagnostic-only-views", default=None,
                    help="comma-separated bone-aimed close-ups (e.g. jewellery); labelled, never canonical")
    rd.set_defaults(func=cmd_render_diagnostic)

    rc = _wc(sub.add_parser("render-checkpoint"))
    rc.add_argument("--target", required=True)
    rc.add_argument("--candidate", required=True)
    rc.add_argument("--candidate-sha256", required=True)
    rc.add_argument("--equivalence-receipt", default=None)
    rc.set_defaults(func=cmd_render_checkpoint)

    mh = sub.add_parser("measure-hands")
    mh.add_argument("--census", required=True)
    mh.add_argument("--evidence-root", required=True)
    mh.add_argument("--staging", required=True)
    mh.add_argument("--receipt", required=True)
    mh.add_argument("--timeout", type=int, default=3600)
    mh.set_defaults(func=cmd_measure_hands)

    im = sub.add_parser("import-sources")
    im.add_argument("--census", required=True)
    im.add_argument("--evidence-root", required=True)
    im.add_argument("--staging", required=True)
    im.add_argument("--receipt", required=True)
    im.add_argument("--pin-out", required=True)
    im.add_argument("--timeout", type=int, default=7200)
    im.set_defaults(func=cmd_import_sources)

    rha = sub.add_parser("record-handmap-adoption")
    rha.add_argument("--intake-checkpoint", required=True)
    rha.add_argument("--accept-path", action="append", default=[])
    rha.add_argument("--review-note", action="append", default=[],
                     metavar="PATH=NOTE")
    rha.add_argument("--reviewed-by", default="canonical Lead")
    rha.add_argument("--out", required=True)
    rha.set_defaults(func=cmd_record_handmap_adoption)

    vha = sub.add_parser("verify-handmap-adoption")
    vha.add_argument("--receipt", required=True)
    vha.add_argument("--json", action="store_true")
    vha.add_argument("--require-staged-dependency-closure", action="store_true")
    vha.set_defaults(func=cmd_verify_handmap_adoption)

    w = sub.add_parser("write-foundation")
    w.add_argument("--measurement-receipt", required=True)
    w.add_argument("--foundation", required=True)
    w.add_argument("--plans-dir", required=True)
    w.add_argument("--assembly", required=True)
    w.set_defaults(func=cmd_write_foundation)

    v = sub.add_parser("verify-foundation")
    v.add_argument("--foundation", required=True)
    v.add_argument("--plans-dir", required=True)
    v.add_argument("--assembly", required=True)
    v.set_defaults(func=cmd_verify_foundation)

    ps = sub.add_parser("plan-status")
    ps.add_argument("--plan", required=True)
    ps.add_argument("--intake-checkpoint", required=True)
    ps.add_argument("--json", action="store_true")
    ps.set_defaults(func=cmd_plan_status)

    st = sub.add_parser("status")
    st.add_argument("--pipeline", default="contracts/pipeline/lord-z-components.json")
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=cmd_status)

    vp = sub.add_parser("verify-pin")
    vp.add_argument("--pin", required=True)
    vp.add_argument("--json", action="store_true")
    vp.set_defaults(func=cmd_verify_pin)

    vsp = sub.add_parser("verify-source-pin")
    vsp.add_argument("--pin", required=True)
    vsp.add_argument("--json", action="store_true")
    vsp.set_defaults(func=cmd_verify_source_pin)

    r = sub.add_parser("run")
    r.add_argument("--plan", required=True)
    r.add_argument("--iteration", required=True)
    r.add_argument("--source-import", required=True)
    r.add_argument("--staging", required=True)
    r.add_argument("--receipt", required=True)
    r.add_argument("--parent-receipt", default=None)
    r.add_argument("--defect", default=None)
    r.add_argument("--timeout", type=int, default=7200)
    r.set_defaults(func=cmd_run)

    vf = sub.add_parser("verify")
    vf.add_argument("--iteration-receipt", required=True)
    vf.set_defaults(func=cmd_verify)

    i = sub.add_parser("inspect")
    i.add_argument("--plan", required=True)
    i.add_argument("--iteration-receipt", required=True)
    i.add_argument("--staging", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--result", required=True)
    i.set_defaults(func=cmd_inspect)

    rs = sub.add_parser("review-status")
    rs.add_argument("--pipeline", required=True)
    rs.add_argument("--component", default=None)
    rs.add_argument("--require-resolution", default=None)
    rs.add_argument("--json", action="store_true")
    rs.set_defaults(func=cmd_review_status)

    cs = sub.add_parser("correction-status")
    cs.add_argument("--pipeline", required=True)
    cs.add_argument("--require-phase", default=None)
    cs.add_argument("--json", action="store_true")
    cs.set_defaults(func=cmd_correction_status)

    # NO --actor, --by, --verdict, --candidate, --gate, --evidence-source:
    # every subject field is derived from the tracked request pair.
    rvd = sub.add_parser("record-visual-decision")
    rvd.add_argument("--request", required=True)
    rvd.add_argument("--interactive", action="store_true")
    rvd.add_argument("--result", required=True)
    rvd.set_defaults(func=cmd_record_visual_decision)

    fz = sub.add_parser("freeze")
    fz.add_argument("--plan", required=True)
    fz.add_argument("--iteration-receipt", required=True)
    fz.add_argument("--visual-request", required=True)
    fz.add_argument("--candidate-location", required=True)
    fz.add_argument("--result", required=True)
    fz.set_defaults(func=cmd_freeze)

    rd = sub.add_parser("record-defect")
    rd.add_argument("--plan", required=True)
    rd.add_argument("--parent-receipt", required=True)
    rd.add_argument("--visual-request", required=True)
    rd.add_argument("--visual-response", required=True)
    rd.add_argument("--correction-spec", required=True)
    rd.add_argument("--out", required=True)
    rd.set_defaults(func=cmd_record_defect)

    wd = sub.add_parser("withdraw")
    wd.add_argument("--iteration-receipt", required=True)
    wd.add_argument("--reason", required=True)
    wd.add_argument("--measured", required=True, help="JSON file of the measurements")
    wd.add_argument("--board", action="append", default=[], required=True)
    wd.set_defaults(func=cmd_withdraw)

    wdf = sub.add_parser("withdraw-defect")
    wdf.add_argument("--defect", required=True)
    wdf.add_argument("--reason", required=True)
    wdf.set_defaults(func=cmd_withdraw_defect)

    rcr = sub.add_parser("record-correction-red")
    rcr.add_argument("--defect", required=True)
    rcr.add_argument("--test", required=True)
    rcr.add_argument("--junit", required=True)
    rcr.add_argument("--exit-code", type=int, required=True)
    rcr.set_defaults(func=cmd_record_correction_red)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
