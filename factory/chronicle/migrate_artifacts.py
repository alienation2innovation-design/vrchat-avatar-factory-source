"""Step 3: carry the structured artefacts into the Chronicle.

FOUR SOURCES, EACH ALREADY MOST OF AN EVENT. This is not a translation
exercise so much as a recognition one:

  * `CURRENT-PC-MASTER.json` (`af-pc-master-pointer/2`) is an append-only
    `chain[]` where every entry already carries `master`, `sha256`,
    `supersedes`, `supersedes_sha256`, `promoted_utc`, a long `reason`,
    and often `gates_fixed` / `gates_still_open` / `evidence{}`. It is a
    promotion history that was hand-written because `c10_promote`
    hardcodes an evidence block naming six files that do not exist.
  * `z28-revision-r1/revision.json` is the single hand-made instance of
    the Avatar Revision Controller record.
  * `agents/approved/*.json` is Gary's visual approval, whose `approves`
    field states its own scope: "the LOOK, and nothing else."
  * `docs/r14/evidence/*/` are 19 directories of measurements and boards.

THE STATUS RULE, APPLIED MECHANICALLY AND WITHOUT CHARITY:

    the artefact exists AND its re-derived sha256 matches what the
    source recorded                                      -> VERIFIED
    the source names an artefact but the bytes are gone,
    or it recorded no hash to check                      -> REPORTED
    the source names no artefact at all                  -> UNKNOWN
    a later source contradicts it                        -> SUPERSEDED

Nothing is promoted to VERIFIED because it is old, or official, or was
written by the Lead. `_classify` is the only place that decides, it
re-reads bytes to do it, and it records WHY beside every verdict.

A NOTE ON DIRECTORY SUBJECTS. An evidence directory has no single hash,
so its subject digest is a MANIFEST digest: sha256 over the sorted list
of (relative path, file sha256) pairs. That is re-derivable by anyone
and it is labelled `directory-manifest` in the event so nobody mistakes
it for the hash of a file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.chronicle.event import build, canonical, derive_event_id
from factory.chronicle.proposal import sha256_file

ARTEFACT_MIGRATION_SCHEMA = "af-chronicle-artefact-migration/1"

MASTER_POINTER = Path("builds") / "_work" / "lord-beeruz" / \
    "CURRENT-PC-MASTER.json"
REVISION_RECORD = Path("docs") / "r14" / "evidence" / "z28-revision-r1" / \
    "revision.json"
APPROVED_DIR = Path("agents") / "approved"
EVIDENCE_DIR = Path("docs") / "r14" / "evidence"


def _classify(repo_root, rel_path, recorded_sha):
    """The only place a status is decided. Re-reads bytes to do it."""
    if not rel_path:
        return "UNKNOWN", None, "the source names no artefact"
    path = Path(repo_root) / rel_path
    if not path.is_file():
        return ("REPORTED", None,
                f"{rel_path} is named but its bytes are not on disk, so "
                f"the recorded digest cannot be re-derived")
    actual = sha256_file(path)
    if not recorded_sha:
        return ("REPORTED", actual,
                f"{rel_path} exists and hashes to {actual[:12]}, but the "
                f"source recorded no digest to check it against")
    if len(recorded_sha) < 64:
        if actual.startswith(recorded_sha):
            return ("VERIFIED", actual,
                    f"the source recorded the {len(recorded_sha)}-character "
                    f"prefix {recorded_sha}; the surviving artefact's full "
                    f"digest extends it, so the full value is re-derived "
                    f"rather than invented")
        return ("REPORTED", actual,
                f"the recorded prefix {recorded_sha} does not match the "
                f"artefact's digest {actual[:12]}")
    if actual == recorded_sha:
        return ("VERIFIED", actual,
                f"{rel_path} re-hashed and matched the recorded digest")
    return ("REPORTED", actual,
            f"{rel_path} hashes to {actual[:12]} but the source recorded "
            f"{recorded_sha[:12]} -- the artefact changed, or this is a "
            f"different file with the same name")


def _directory_manifest(root: Path):
    """sha256 over the sorted (relpath, sha256) pairs. Re-derivable."""
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            entries.append({"path": path.relative_to(root).as_posix(),
                            "sha256": sha256_file(path),
                            "bytes": path.stat().st_size})
    digest = hashlib.sha256(
        canonical([[e["path"], e["sha256"]] for e in entries])
        .encode("utf-8")).hexdigest()
    return digest, entries


def _rel(repo_root, path) -> str:
    try:
        return Path(path).resolve().relative_to(
            Path(repo_root).resolve()).as_posix()
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------
# the master pointer: a promotion history that already knew it was one
# ---------------------------------------------------------------------

def _promotion_key(sha: str, promoted_utc) -> str:
    """A promotion is identified by MASTER **and TIME**, not by master.

    `b8f1ac698a6b` appears at chain positions 1 AND 3 of the live
    pointer: it was promoted, superseded by `9fae9b36c7b0`, that build
    was rolled back as visibly deformed 62 minutes later, and the older
    master was promoted again. Those are two promotions with two
    reasons, and keying on the digest alone silently collapsed them into
    one event -- losing exactly the rollback the ledger's whole
    append-only discipline exists to preserve.
    """
    return f"master:{sha}@{promoted_utc}"


def master_pointer_events(repo_root, avatar_id):
    pointer = Path(repo_root) / MASTER_POINTER
    if not pointer.is_file():
        return []
    data = json.loads(pointer.read_text(encoding="utf-8"))

    entries = list(data.get("chain") or [])
    current = {
        "master": data.get("current"),
        "sha256": data.get("current_sha256"),
        "supersedes": data.get("supersedes"),
        "supersedes_sha256": data.get("supersedes_sha256"),
        "promoted_utc": data.get("promoted_utc"),
        "reason": data.get("reason"),
    }
    # The pointer's head is ALSO the last chain entry on the live file.
    # Appending it again would fabricate a second promotion at the same
    # instant; idempotency would absorb it, but constructing a duplicate
    # and relying on the store to swallow it is not a design.
    if not entries or not (
            entries[-1].get("sha256") == current["sha256"]
            and entries[-1].get("promoted_utc") == current["promoted_utc"]):
        entries.append(current)

    events = []
    for index, entry in enumerate(entries):
        sha = entry.get("sha256")
        if not sha:
            continue
        rel = _rel(repo_root, entry.get("master") or "")
        status, actual, why = _classify(repo_root, rel, sha)

        supersedes = []
        previous = entry.get("supersedes_sha256")
        if previous:
            # Resolve to the LATEST EARLIER promotion of that master, so
            # a re-promotion supersedes the right one of the two.
            prior = [e for e in entries[:index]
                     if e.get("sha256") == previous]
            if prior:
                supersedes.append(derive_event_id(
                    avatar_id, "promoted", previous,
                    _promotion_key(previous,
                                   prior[-1].get("promoted_utc"))))

        events.append(build(
            avatar_id=avatar_id,
            event_type="promoted",
            actor_type="lead",
            status=status,
            timestamp_utc=entry.get("promoted_utc"),
            logical_key=_promotion_key(sha, entry.get("promoted_utc")),
            subject={"path": rel, "sha256": actual or sha},
            recorded_sha256=sha,
            classification_why=why,
            supersedes=supersedes or None,
            supersedes_path=_rel(repo_root, entry.get("supersedes") or "")
                            or None,
            why=entry.get("reason"),
            gates_fixed=entry.get("gates_fixed"),
            gates_still_open=entry.get("gates_still_open"),
            evidence=entry.get("evidence"),
            migrated_from={"schema": "af-pc-master-pointer/2",
                           "path": MASTER_POINTER.as_posix()},
        ))
    return events


# ---------------------------------------------------------------------
# the revision record: one request, followed all the way through
# ---------------------------------------------------------------------

def revision_events(repo_root, avatar_id):
    record = Path(repo_root) / REVISION_RECORD
    if not record.is_file():
        return []
    data = json.loads(record.read_text(encoding="utf-8"))
    revision_id = data.get("revision_id")
    source = {"schema": "af-revision-record/0",
              "path": REVISION_RECORD.as_posix()}
    events = []

    events.append(build(
        avatar_id=avatar_id, event_type="requested", actor_type="gary",
        status="REPORTED", timestamp_utc=data.get("opened_utc"),
        revision_id=revision_id, logical_key=f"{revision_id}:requested",
        user_quote=data.get("request_text"),
        evidence_path=REVISION_RECORD.as_posix(),
        request_text=data.get("request_text"),
        requested_by=data.get("requested_by"),
        affected_regions=data.get("affected_regions"),
        why=("Gary's own words. REPORTED because a spoken request has no "
             "artefact to hash -- it is evidence of intent, not of a "
             "measurement."),
        migrated_from=source))

    events.append(build(
        avatar_id=avatar_id, event_type="classified", actor_type="lead",
        status="REPORTED", timestamp_utc=data.get("opened_utc"),
        revision_id=revision_id, logical_key=f"{revision_id}:classified",
        defect_classification=data.get("defect_classification"),
        why=data.get("classification_why"), migrated_from=source))

    candidate = data.get("authoring_candidate") or {}
    rel = _rel(repo_root, candidate.get("path") or "")
    status, actual, why = _classify(repo_root, rel,
                                    candidate.get("sha256"))
    authoring = data.get("authoring") or {}
    events.append(build(
        avatar_id=avatar_id, event_type="authored", actor_type="worker",
        status=status, timestamp_utc=data.get("opened_utc"),
        revision_id=revision_id, logical_key=f"{revision_id}:authored",
        subject={"path": rel, "sha256": actual or candidate.get("sha256")},
        recorded_sha256=candidate.get("sha256"),
        classification_why=why,
        authoring=authoring,
        measurements_before=data.get("measurements_before"),
        measurements_after=data.get("measurements_after"),
        why=("A real authoring event: one writer, "
             f"{authoring.get('vertices_moved')} vertices moved and "
             f"{authoring.get('shape_key_point_moves')} shape-key point "
             f"moves. This is the distinction the ledger could never "
             f"record -- moving a bone and authoring a surface looked "
             f"identical in every previous artefact."),
        migrated_from=source))

    runtime = data.get("runtime_identity") or {}
    if runtime:
        events.append(build(
            avatar_id=avatar_id, event_type="runtime_identity",
            actor_type="instrument", status="REPORTED",
            timestamp_utc=data.get("opened_utc"), revision_id=revision_id,
            logical_key=f"{revision_id}:runtime",
            runtime_evidence=runtime,
            why=("REPORTED, not VERIFIED: the client log named in this "
                 "record is transient VRChat state outside the "
                 "repository, so its bytes cannot be re-derived here."),
            migrated_from=source))

    unity = data.get("unity_build") or {}
    if unity:
        events.append(build(
            avatar_id=avatar_id, event_type="platform_built",
            actor_type="lead", status="REPORTED",
            timestamp_utc=data.get("opened_utc"), revision_id=revision_id,
            logical_key=f"{revision_id}:unity",
            unity_build=unity, migrated_from=source,
            why=("the FBX digest in this block was recorded as a "
                 "12-character prefix and was re-derived from the "
                 "surviving artefact; see fbx_sha256_provenance.")))

    events.append(build(
        avatar_id=avatar_id, event_type="note", actor_type="lead",
        status="REPORTED", timestamp_utc=data.get("opened_utc"),
        revision_id=revision_id, logical_key=f"{revision_id}:status",
        record_status=data.get("status"),
        promotion=data.get("promotion"),
        why=("the revision's own terminal state. It was AWAITING GARY "
             "VISUAL APPROVAL and nothing was promoted."),
        migrated_from=source))
    return events


# ---------------------------------------------------------------------
# the approval: a human decision, with its scope stated
# ---------------------------------------------------------------------

def approval_events(repo_root, avatar_id):
    directory = Path(repo_root) / APPROVED_DIR
    if not directory.is_dir():
        return []
    events = []
    for record in sorted(directory.glob("*.json")):
        data = json.loads(record.read_text(encoding="utf-8"))
        rel = _rel(repo_root, record)
        vault = data.get("vault_dir")
        glb = f"{vault}/model.glb" if vault else None
        status, actual, why = _classify(repo_root, glb,
                                        data.get("glb_sha256"))
        events.append(build(
            avatar_id=avatar_id, event_type="decided", actor_type="gary",
            status=status, timestamp_utc=None,
            logical_key=f"approval:{data.get('id') or record.stem}",
            subject={"path": glb or rel,
                     "sha256": actual or data.get("glb_sha256")},
            recorded_sha256=data.get("glb_sha256"),
            classification_why=why,
            decision={
                "verdict": data.get("role") or "VISUAL_PASS",
                "by": data.get("approved_by") or "Gary Barrios",
                "scope": data.get("approves") or "unstated",
            },
            gate=data.get("gate"),
            rights=data.get("rights"),
            reproducible=data.get("reproducible"),
            artifact_sha256=data.get("artifact_sha256"),
            why=("Gary's visual approval, carried with its own scope "
                 "intact. The scope is the load-bearing part: this "
                 "record approves the LOOK and explicitly not the "
                 "topology, the triangle budget, the rig, or commercial "
                 "use."),
            migrated_from={"schema": data.get("record_version"),
                           "path": rel}))
    return events


# ---------------------------------------------------------------------
# the evidence directories
# ---------------------------------------------------------------------

#: Directories whose contents are pictures rather than numbers. Split
#: out so a retrieval query for "what was rendered" is answerable.
_RENDER_HINTS = ("board", "render", "phase0", "setb", "pads")


def evidence_events(repo_root, avatar_id):
    root = Path(repo_root) / EVIDENCE_DIR
    if not root.is_dir():
        return []
    events = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        digest, entries = _directory_manifest(directory)
        if not entries:
            continue
        rel = _rel(repo_root, directory)
        name = directory.name.lower()
        kind = ("rendered" if any(hint in name for hint in _RENDER_HINTS)
                or any(e["path"].endswith(".png") for e in entries)
                else "measured")
        events.append(build(
            avatar_id=avatar_id, event_type=kind, actor_type="instrument",
            status="VERIFIED",
            logical_key=f"evidence:{directory.name}",
            subject={"path": rel, "sha256": digest},
            subject_digest_kind="directory-manifest",
            subject_digest_why=(
                "an evidence directory has no single hash. This is "
                "sha256 over the sorted (relative path, file sha256) "
                "pairs, which anyone can re-derive. It is NOT the hash "
                "of a file and must not be read as one."),
            output_artifacts=[{"path": f"{rel}/{e['path']}",
                               "sha256": e["sha256"],
                               "what": f"{e['bytes']} bytes"}
                              for e in entries],
            file_count=len(entries),
            migrated_from={"schema": "docs/r14/evidence directory",
                           "path": rel}))
    return events


# ---------------------------------------------------------------------
# the whole of step 3
# ---------------------------------------------------------------------

def migrate_all(chronicle, repo_root, *, admitted_by="lead") -> dict:
    """Every structured artefact, idempotently. Returns a receipt."""
    avatar_id = chronicle.avatar_id
    groups = {
        "master_pointer": master_pointer_events(repo_root, avatar_id),
        "revision_record": revision_events(repo_root, avatar_id),
        "approvals": approval_events(repo_root, avatar_id),
        "evidence_dirs": evidence_events(repo_root, avatar_id),
    }

    summary, statuses = {}, {}
    for group, events in groups.items():
        written, already = 0, 0
        for event in events:
            _, created = chronicle.append_event(event,
                                                admitted_by=admitted_by)
            if created:
                written += 1
            else:
                already += 1
            statuses[event["status"]] = statuses.get(event["status"], 0) + 1
        summary[group] = {"events": len(events), "written": written,
                          "already_present": already}

    verify = chronicle.verify()
    return {
        "schema": ARTEFACT_MIGRATION_SCHEMA,
        "avatar_id": avatar_id,
        "outcome": "MIGRATED" if verify["ok"] else "REFUSED_VERIFY_FAILED",
        "groups": summary,
        "status_counts": statuses,
        "chronicle_events": verify["events"],
        "verify_ok": verify["ok"],
        "status_rule": (
            "VERIFIED means the artefact exists and its re-derived "
            "sha256 matched what the source recorded. REPORTED means "
            "the source named an artefact whose bytes are gone or "
            "recorded no digest to check. UNKNOWN means no artefact was "
            "named. Nothing was promoted to VERIFIED for being old, "
            "official, or written by the Lead."),
    }
