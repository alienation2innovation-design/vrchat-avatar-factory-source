"""The three legs of a matched row, loaded and validated from data.

ORIGINAL, REJECTED, NEW — plus the drawn AUTHORITY panel, which is not a
leg because it has no camera and can never be matched to one.

THE REJECTED LEG IS PLURAL, DELIBERATELY

There is no single "the rejected build". Three artefacts were rejected,
for three different defects, in three different regions, and each one is
the right thing to show beside a candidate for its own region:

    low_shoulder     the CURRENT promoted master. Its shoulder is the
                     defect this campaign exists to remove, so the
                     shoulder rows show "what is shipping now".
    collapsed_hand   the build Gary wore. Digits interpenetrating at the
                     pinch pose while 18 gates read PASS and 0 FAIL.
    tube_arm         the arm redesign that still read as one mass.

Picking one of them as "the" rejected leg would put a hand defect beside
a shoulder candidate, or a shoulder defect beside a finger candidate,
and a human comparing those panels would be comparing nothing.
`rejected_for_region()` chooses by region, from data, and refuses rather
than guessing when a region has no recorded rejection.

WHAT IS NOT PINNED, AND WHY THAT IS THE CORRECT ANSWER

The NEW leg carries `sha256: null`. Z3 holds the Blender lease and is
authoring those candidates while this lane runs; its namespace is
forbidden to this lane. Pinning a hash now would pin a file a sibling is
actively writing — a false pin, the same failure class as a stale
artifact satisfying a newer generation. `resolve_new()` hashes at render
time, and `assert_unmoved()` refuses if a hash changed between plan and
render.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from factory.limbref import sourcelock
from factory.visualqa.contracts import (
    Leg,
    PoseId,
    PoseSubject,
    PoseSupply,
    PoseSupplyVerdict,
    VisualQAError,
    digest,
    pose_subject,
)

LEGS_VERSION = "af-visualqa-legs-0.1.0"
LEGS_SUPPLY_VERSION = "af-visualqa-pose-supply-0.2.0"

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
LEGS_PATH = DATA_DIR / "legs.json"
REPO_ROOT = PACKAGE_DIR.parents[1]

__all__ = [
    "LEGS_VERSION", "LEGS_SUPPLY_VERSION", "LEGS_PATH", "document",
    "legs_for", "by_id", "authority_panel", "poses_of",
    "records_pose_subjects_of", "can_supply", "rejected_for_region",
    "resolve_path", "resolve_new", "assert_unmoved", "sha256_of_file",
    "legs_block", "legs_digest",
]

_DOC_CACHE: dict | None = None

#: Every key a leg record must carry. Validated on load rather than
#: trusted, because this file is hand-authored and a leg missing
#: `supplies_poses` would silently produce an empty plan.
_REQUIRED = ("leg", "id", "rigged", "supplies_poses",
             "records_pose_subjects")


def document() -> dict:
    global _DOC_CACHE
    if _DOC_CACHE is None:
        if not LEGS_PATH.exists():
            raise VisualQAError(f"the legs registry is missing: {LEGS_PATH}")
        doc = json.loads(LEGS_PATH.read_text(encoding="utf-8"))
        _validate(doc)
        _DOC_CACHE = doc
    return _DOC_CACHE


def _validate(doc: dict) -> None:
    seen: set[str] = set()
    for record in doc.get("legs", []):
        missing = [k for k in _REQUIRED if k not in record]
        if missing:
            raise VisualQAError(
                f"leg record {record.get('id')!r} is missing {missing}")
        try:
            Leg(record["leg"])
        except ValueError as exc:
            raise VisualQAError(
                f"{record['id']!r} declares leg {record['leg']!r}, which "
                f"is not one of {[m.value for m in Leg]}") from exc
        for pose in record["supplies_poses"]:
            try:
                pose_id = PoseId(pose)
            except ValueError as exc:
                raise VisualQAError(
                    f"{record['id']!r} claims pose {pose!r}") from exc
            subject = pose_subject(pose_id)
            if subject is not PoseSubject.UNPOSED and \
                    subject.value not in record["records_pose_subjects"]:
                raise VisualQAError(
                    f"{record['id']!r} claims pose {pose!r} outside the "
                    "scope it declares in records_pose_subjects")
        try:
            scopes = tuple(PoseSubject(value)
                           for value in record["records_pose_subjects"])
        except ValueError as exc:
            raise VisualQAError(
                f"{record['id']!r} has invalid records_pose_subjects") from exc
        if PoseSubject.UNPOSED in scopes:
            raise VisualQAError("records_pose_subjects may not include unposed")
        if record["id"] in seen:
            raise VisualQAError(f"duplicate leg id {record['id']!r}")
        seen.add(record["id"])

        # The one invariant that is not bookkeeping: an unrigged
        # artefact may not claim a pose it cannot be put into.
        if not record["rigged"] and \
                set(record["supplies_poses"]) != {PoseId.AS_AUTHORED.value}:
            raise VisualQAError(
                f"{record['id']!r} is unrigged but claims poses "
                f"{record['supplies_poses']}. An artefact with no "
                "armature supplies exactly one pose: the one it was "
                "generated in.")
        if not record["rigged"] and set(scopes) != {
                PoseSubject.BODY, PoseSubject.HAND}:
            raise VisualQAError(
                f"{record['id']!r} is unrigged and answers every subject; "
                "records_pose_subjects must declare body and hand")
        if record["rigged"] and \
                PoseId.AS_AUTHORED.value in record["supplies_poses"]:
            raise VisualQAError(
                f"{record['id']!r} is rigged and claims 'as_authored'. "
                "That pose is the approved original's unposable rest "
                "state; a rigged artefact posed to look like it is a "
                "pose match nobody measured.")

    if not doc.get("authority_panel"):
        raise VisualQAError(
            "the legs registry carries no authority_panel. The concept "
            "sheet is PRIMARY for muscular arm silhouette and a packet "
            "that omits the governing authority is not a QA packet.")


def legs_for(leg: Leg | str) -> tuple[dict, ...]:
    value = leg.value if isinstance(leg, Leg) else str(leg)
    return tuple(r for r in document()["legs"] if r["leg"] == value)


def by_id(leg_id: str) -> dict:
    for record in document()["legs"]:
        if record["id"] == leg_id:
            return record
    raise VisualQAError(f"no such leg: {leg_id!r}")


def authority_panel() -> dict:
    return document()["authority_panel"]


def poses_of(leg_id: str) -> tuple[PoseId, ...]:
    return tuple(PoseId(p) for p in by_id(leg_id)["supplies_poses"])


def records_pose_subjects_of(leg_id: str) -> tuple[PoseSubject, ...]:
    return tuple(PoseSubject(value)
                 for value in by_id(leg_id)["records_pose_subjects"])


def can_supply(leg_id: str, pose: PoseId | str) -> PoseSupply:
    record = by_id(leg_id)
    recorded = records_pose_subjects_of(leg_id)
    try:
        want = pose if isinstance(pose, PoseId) else PoseId(str(pose))
    except ValueError:
        return PoseSupply(
            PoseSupplyVerdict.NOT_IN_VOCABULARY, None, None,
            f"{pose!r} is not in the pose vocabulary", recorded)

    subject = pose_subject(want)
    if not record["rigged"]:
        supplied = want is PoseId.AS_AUTHORED
        return PoseSupply(
            PoseSupplyVerdict.SUPPLIES if supplied else
            PoseSupplyVerdict.DOES_NOT_SUPPLY,
            subject, supplied,
            "the unrigged approved original supplies only as_authored",
            recorded)

    if subject is not PoseSubject.UNPOSED and subject not in recorded:
        return PoseSupply(
            PoseSupplyVerdict.UNRECORDED_SUBJECT, subject, None,
            "the registry has no claim for this subject; use reachability "
            "for armature-and-contract-axis evidence",
            recorded)

    supplied = want.value in record["supplies_poses"]
    return PoseSupply(
        PoseSupplyVerdict.SUPPLIES if supplied else
        PoseSupplyVerdict.DOES_NOT_SUPPLY,
        subject, supplied,
        ("the leg registry records this pose" if supplied else
         "a rigged artefact may not be posed to imitate the approved "
         "original's unposable rest state"),
        recorded)


def rejected_for_region(region: str) -> dict:
    """Which rejected artefact belongs beside a candidate for this region.

    Refuses rather than falling back. A region with no recorded
    rejection is a region where the packet cannot show "the defect went
    away", and saying so is more useful than showing an unrelated
    defect and letting the reader assume it is the relevant one.
    """
    matches = [r for r in legs_for(Leg.REJECTED)
               if region in r.get("shows_regions", ())]
    if not matches:
        raise VisualQAError(
            f"no rejected artefact is recorded for region {region!r}. "
            "The packet cannot show a defect going away in a region "
            "where no defect was ever recorded, and it will not "
            "substitute an unrelated one.")
    if len(matches) > 1:
        raise VisualQAError(
            f"region {region!r} names {len(matches)} rejected artefacts "
            f"({[m['id'] for m in matches]}). Two defects in one row is "
            "a four-panel row, not a three-panel one; the Lead decides "
            "which, this package will not.")
    return matches[0]


def resolve_path(record: dict, repo_root=None) -> Path:
    """The absolute path of a leg's artefact.

    Absolute, always. `rc1g_challenger_render` writes a board with
    `out.parent.parent` and indexes it with `out.parent`, and the board
    is written and then the manifest indexing it raises. Every path this
    package hands anywhere is absolute.
    """
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    if record.get("source_lock_id"):
        return (root / sourcelock.path_of(record["source_lock_id"])).resolve()
    if record.get("path"):
        return (root / record["path"]).resolve()
    raise VisualQAError(
        f"leg {record['id']!r} has no resolvable artefact; it is "
        f"resolved at {record.get('resolve_at', 'an unstated time')}")


def sha256_of_file(path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def resolve_new(directory, *, pattern: str = "*.blend") -> dict:
    """Hash the NEW leg's candidates, at the moment of asking.

    `directory` is required and must be absolute. There is no default:
    a default would encode a sibling lane's output path into this
    package, and that path is forbidden to this lane precisely because
    the lane that owns it is still writing into it.
    """
    path = Path(directory)
    if not path.is_absolute():
        raise VisualQAError(f"pass an ABSOLUTE directory; got {path!r}")
    if not path.is_dir():
        raise VisualQAError(
            f"the NEW leg's directory does not exist yet: {path}. That is "
            "the expected state while the authoring lane still holds the "
            "Blender lease.")
    candidates = []
    for blend in sorted(path.glob(pattern)):
        candidates.append({
            "candidate_id": blend.stem,
            "path": str(blend),
            "sha256": sha256_of_file(blend),
            "bytes": blend.stat().st_size,
        })
    if not candidates:
        raise VisualQAError(f"no {pattern} candidates in {path}")
    return {
        "leg": Leg.NEW.value,
        "id": "z3_candidates",
        "directory": str(path),
        "resolved_count": len(candidates),
        "candidates": candidates,
        "resolved_digest": digest(candidates),
        "pinned_when": "RENDER_TIME",
        "why_not_earlier": (
            "hashing a file another lane is actively writing pins "
            "nothing. This hash is only meaningful between the moment it "
            "was taken and the moment the render reads the same bytes, "
            "which is what assert_unmoved() checks."),
    }


def assert_unmoved(resolved: dict, directory=None) -> dict:
    """Re-hash and refuse if anything moved since `resolve_new()`."""
    path = Path(directory) if directory else Path(resolved["directory"])
    now = resolve_new(path)
    before = {c["candidate_id"]: c["sha256"] for c in resolved["candidates"]}
    after = {c["candidate_id"]: c["sha256"] for c in now["candidates"]}
    moved = sorted(k for k in before if before[k] != after.get(k))
    vanished = sorted(k for k in before if k not in after)
    appeared = sorted(k for k in after if k not in before)
    if moved or vanished:
        raise VisualQAError(
            f"the NEW leg moved under the plan: changed={moved}, "
            f"vanished={vanished}. Rendering now would produce a packet "
            "whose panels are not the artefacts the plan describes — "
            "which is a stale artefact satisfying a newer generation, "
            "and this project has already paid for that one.")
    return {"unmoved": sorted(before), "appeared_since_plan": appeared,
            "verdict": "UNMOVED"}


def legs_block() -> dict:
    doc = document()
    return {
        "schema": doc["schema"],
        "version": doc["version"],
        "legs": doc["legs"],
        "authority_panel": doc["authority_panel"],
        "numbers_no_panel_may_be_authored_against":
            doc["numbers_no_panel_may_be_authored_against"],
    }


def legs_digest() -> str:
    return digest(legs_block())
