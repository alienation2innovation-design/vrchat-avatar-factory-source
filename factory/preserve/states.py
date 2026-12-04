# factory/preserve/states.py
"""Product states decide occlusion; inspection states only expose (spec 2.1).
A product declaration is usable by the pipeline only when Gary reviewed the
exact digest at the local console (`statesreview`)."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from factory.chronicle.writer import Chronicle
from factory.fidelity import sealed
from factory.motion.contracts import validate_against
from factory.preserve.refusals import refuse

PRODUCT_SCHEMA = "af-preserve-product-states/1"
INSPECTION_SCHEMA = "af-preserve-inspection-states/1"
RESPONSE_SCHEMA_FILE = "af-preserve-states-response-1.schema.json"
INSPECTION_KINDS = ("body_alone", "garment_alone", "exploded", "diagnostic")
VIEW_KINDS = ("first_person", "external")
REVIEW_EVENT = "product_states_reviewed"
APPROVE = "APPROVE_STATES"

#: where the schema files live: THIS repository, never the `repo_root` a
#: declaration is verified under (a test's temporary root has no schema/)
SCHEMA_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class ReviewBinding:
    event_id: str
    response_receipt_path: str
    response_receipt_sha256: str


@dataclass(frozen=True, slots=True)
class ProductStates:
    avatar_id: str
    document: dict
    digest: str
    review: ReviewBinding | None


@dataclass(frozen=True, slots=True)
class InspectionStates:
    avatar_id: str
    document: dict
    digest: str


def declaration_digest(document: dict) -> str:
    return sealed.digest_of({k: v for k, v in document.items() if k != "review"})


def _read(path: Path, schema: str) -> dict:
    path = Path(path)
    if not path.is_file():
        refuse("STATE_DECLARATION_INVALID", f"{path} is absent")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != schema:
        refuse("STATE_DECLARATION_INVALID",
               f"{path} schema is {doc.get('schema') if isinstance(doc, dict) else None!r}, not {schema!r}")
    return doc


def _walk_kinds(node, found: set):
    if isinstance(node, dict):
        if node.get("kind") in INSPECTION_KINDS:
            found.add(node["kind"])
        for v in node.values():
            _walk_kinds(v, found)
    elif isinstance(node, list):
        for v in node:
            _walk_kinds(v, found)


def _finite(xs, n: int) -> bool:
    return isinstance(xs, (list, tuple)) and len(xs) == n and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in xs)


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _evaluable(doc: dict) -> None:
    """Every declared state can be posed, or the declaration is refused."""
    from factory.motion import poseproof
    for pose in doc["poses"]:
        if not isinstance(pose, dict):
            refuse("PRODUCT_STATE_UNEVALUABLE", f"pose {pose!r} is not an object")
        pid = pose.get("id")
        rots = pose.get("bone_rotations")
        chans = pose.get("channels") or []
        if not isinstance(rots, dict):
            refuse("PRODUCT_STATE_UNEVALUABLE", f"pose {pid!r} has no bone_rotations mapping", state=pid)
        for bone, rot in rots.items():
            if not _finite(rot, 4):
                refuse("PRODUCT_STATE_UNEVALUABLE", f"pose {pid!r} bone {bone!r} is not [ax, ay, az, deg]", state=pid)
        if not isinstance(chans, list):
            refuse("PRODUCT_STATE_UNEVALUABLE", f"pose {pid!r} channels is not a list", state=pid)
        for ch in chans:
            if not isinstance(ch, dict) or ch.get("axis_ref") not in poseproof.CONTRACT_AXES \
                    or not _number(ch.get("degrees")):
                ref = ch.get("axis_ref") if isinstance(ch, dict) else ch
                refuse("PRODUCT_STATE_UNEVALUABLE", f"pose {pid!r} channel names an unknown contract axis "
                       f"{ref!r} or a non-numeric degree", state=pid)
        if pid != "rest" and not rots and not chans:
            refuse("PRODUCT_STATE_UNEVALUABLE", f"pose {pid!r} declares no rotation and no channel; a state "
                   f"nobody can pose is not declared, it is refused", state=pid)
        if not pose.get("applies_to"):
            refuse("PRODUCT_STATE_UNEVALUABLE", f"pose {pid!r} names no component it applies to", state=pid)
    for pb in doc["physbones"]:
        if not isinstance(pb, dict):
            refuse("PRODUCT_STATE_UNEVALUABLE", f"physbone {pb!r} is not an object")
        if not (pb.get("chain") and _number(pb.get("max_swing_deg")) and _number(pb.get("max_stretch"))
                and pb.get("applies_to")):
            refuse("PRODUCT_STATE_UNEVALUABLE", f"physbone {pb.get('id')!r} lacks a chain, a numeric limit "
                   f"or its components", state=pb.get("id"))
    for v in doc["views"]:
        if v.get("kind") == "first_person" and not _finite(v.get("origin"), 3):
            refuse("PRODUCT_STATE_UNEVALUABLE", f"view {v.get('id')!r} (first_person) has no origin", state=v.get("id"))
        if v.get("kind") == "external" and not _finite(v.get("direction"), 3):
            refuse("PRODUCT_STATE_UNEVALUABLE", f"view {v.get('id')!r} (external) has no direction", state=v.get("id"))


def load_product_states(avatar_id: str, path: Path) -> ProductStates:
    """Structure + evaluability only. The return carries `review=None`;
    the pipeline consumes `declare_product_states` (the review binding)."""
    doc = _read(path, PRODUCT_SCHEMA)
    if doc.get("avatar_id") != avatar_id:
        refuse("STATE_DECLARATION_INVALID", f"declaration is for {doc.get('avatar_id')!r}, not {avatar_id!r}")
    for key in ("poses", "deformations", "physbones", "garment_toggles", "views"):
        if not isinstance(doc.get(key), list):
            refuse("STATE_DECLARATION_INVALID", f"product states lack the list {key!r}")
    found: set = set()
    _walk_kinds(doc, found)
    if found:
        refuse("STATE_KIND_MISMATCH", f"product declaration contains inspection kinds {sorted(found)}",
               kinds=sorted(found))
    if not any(isinstance(p, dict) and p.get("id") == "rest" for p in doc["poses"]):
        refuse("STATE_DECLARATION_INVALID", "product states declare no 'rest' pose")
    for v in doc["views"]:
        if not isinstance(v, dict) or v.get("kind") not in VIEW_KINDS:
            refuse("STATE_DECLARATION_INVALID",
                   f"view {v.get('id') if isinstance(v, dict) else v!r} kind "
                   f"{v.get('kind') if isinstance(v, dict) else None!r}")
    if not any(v.get("kind") == "first_person" for v in doc["views"]):
        refuse("STATE_DECLARATION_INVALID", "product states declare no first_person view")
    for t in doc["garment_toggles"]:
        if not isinstance(t, dict) or not t.get("garment") or "off" not in (t.get("states") or []):
            refuse("STATE_DECLARATION_INVALID",
                   f"toggle {t.get('id') if isinstance(t, dict) else t!r} must name a garment and an 'off' state")
    review = doc.get("review")
    if not isinstance(review, dict) or review.get("status") not in ("PROPOSED", "REVIEWED"):
        refuse("STATE_DECLARATION_INVALID", "product states carry no review block (PROPOSED or REVIEWED)")
    _evaluable(doc)
    return ProductStates(avatar_id, doc, declaration_digest(doc), None)


def _verify_review(avatar_id: str, doc: dict, digest: str, repo_root: Path) -> ReviewBinding:
    review = doc["review"]
    if review.get("status") != "REVIEWED":
        refuse("PRODUCT_STATE_UNEVALUABLE", f"the declaration is {review.get('status')}; Gary has not reviewed "
               f"digest {digest[:16]} at the local console", digest=digest)
    event_id = review.get("chronicle_event_id")
    chronicle = Chronicle(repo_root, avatar_id)
    rows = chronicle.read() if chronicle.path.is_file() else []
    event = next((r for r in rows if r.get("event_id") == event_id), None)
    if event is None:
        refuse("PRODUCT_STATE_UNEVALUABLE", f"the chronicle carries no event {event_id!r}; a review block "
               f"that names no event grants nothing", digest=digest)
    if event_id in chronicle.superseded_ids():
        refuse("PRODUCT_STATE_UNEVALUABLE", f"event {event_id} is superseded", digest=digest)
    if (event.get("event_type"), event.get("actor_type"), event.get("status"), event.get("evidence_source")) != \
            (REVIEW_EVENT, "gary", "VERIFIED", "RUNTIME_LOG"):
        refuse("PRODUCT_STATE_UNEVALUABLE", f"event {event_id} is not a VERIFIED gary {REVIEW_EVENT} from the "
               f"runtime log", digest=digest)
    if (event.get("subject") or {}).get("sha256") != digest:
        refuse("PRODUCT_STATE_UNEVALUABLE", f"event {event_id} reviews digest "
               f"{str((event.get('subject') or {}).get('sha256'))[:16]}, not this document's digest {digest[:16]}",
               digest=digest)
    if (event.get("decision") or {}).get("verdict") != APPROVE:
        refuse("PRODUCT_STATE_UNEVALUABLE", f"event {event_id} is not an {APPROVE}", digest=digest)
    rel = event.get("response_receipt_path") or ""
    root = Path(repo_root).resolve()
    receipt = (root / Path(*rel.split("/"))).resolve() if rel else root
    if not rel or ".." in rel.split("/") or root not in (receipt, *receipt.parents) or not receipt.is_file():
        refuse("PRODUCT_STATE_UNEVALUABLE", f"the response receipt {rel!r} does not reopen under the repository",
               digest=digest)
    sha = hashlib.sha256(receipt.read_bytes()).hexdigest()
    if sha != event.get("response_receipt_sha256"):
        refuse("PRODUCT_STATE_UNEVALUABLE", "the response receipt does not rehash to the event", digest=digest)
    response = json.loads(receipt.read_text(encoding="utf-8"))
    validate_against(response, RESPONSE_SCHEMA_FILE, SCHEMA_ROOT, path=rel)
    if response.get("declaration_sha256") != digest or response.get("response") != APPROVE:
        refuse("PRODUCT_STATE_UNEVALUABLE", "the response receipt answers another digest or is not an approval",
               digest=digest)
    return ReviewBinding(event_id, rel, sha)


def declare_product_states(avatar_id: str, path: Path, *, repo_root: Path) -> ProductStates:
    """`load_product_states` PLUS the review binding. The ONLY entry the
    pipeline uses: finalize and publish refuse a `ProductStates` whose
    `review is None`."""
    ps = load_product_states(avatar_id, path)
    binding = _verify_review(avatar_id, ps.document, ps.digest, Path(repo_root))
    return ProductStates(avatar_id, ps.document, ps.digest, binding)


def declare_inspection_states(avatar_id: str, path: Path) -> InspectionStates:
    """Inspection states expose and never reclassify; they have no review
    binding because they decide nothing."""
    doc = _read(path, INSPECTION_SCHEMA)
    if doc.get("avatar_id") != avatar_id:
        refuse("STATE_DECLARATION_INVALID", f"declaration is for {doc.get('avatar_id')!r}, not {avatar_id!r}")
    for key in ("poses", "physbones", "garment_toggles"):
        if key in doc:
            refuse("STATE_KIND_MISMATCH", f"inspection declaration carries product key {key!r}")
    if not isinstance(doc.get("states"), list) or not doc["states"]:
        refuse("STATE_DECLARATION_INVALID", "inspection states declare no states")
    for s in doc["states"]:
        if not isinstance(s, dict) or s.get("kind") not in INSPECTION_KINDS:
            refuse("STATE_KIND_MISMATCH",
                   f"inspection state {s.get('id') if isinstance(s, dict) else s!r} kind "
                   f"{s.get('kind') if isinstance(s, dict) else None!r}")
    return InspectionStates(avatar_id, doc, sealed.digest_of(doc))
