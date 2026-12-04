"""Lessons are PRODUCT-scoped. Verdicts stay LINEAGE-scoped.

THE DISCONNECTION THIS CLOSES, measured 2026-09-24. The character was
renamed twice -- Lord Beeruz -> Lord Zyvrax -> Lord Z -- and
`Chronicle(repo_root, avatar_id)` keys its file on the literal id. So
the history split along the renames:

    chronicle/lord-zyvrax/events.jsonl   443 rows, 20 lesson_retained
    chronicle/lord-z/events.jsonl         19 rows,  0 lesson_retained

Nothing in `factory/` or `tools/` ever READ `lesson_retained`. The only
retrieval was a sentence in ~25 lane briefs -- "retrieve
`Chronicle.by_type('lesson_retained')` first" -- and once work moved to
`lord-z` that sentence returned an empty list. An empty list of lessons
looks exactly like "there are no lessons", so nothing noticed. That is
the `record_not_live` class `lineage_split_hides_lessons`.

WHAT CROSSES THE LINEAGE LINE AND WHAT DOES NOT. The identity contract
already says the three names are one character and that aliases "join
records, they never select a current contract and they never
reinterpret historical evidence". So this module joins exactly ONE
event type across the aliases -- `lesson_retained`, a statement about
METHOD -- and nothing else. A `decided` row is Gary's verdict on one
candidate of one lineage; a Zyvrax verdict on a four-digit hand says
nothing about a five-digit Lord Z candidate, and a reader that surfaced
it here would be handing a machine the ability to move authority
between lineages. Every verdict/authority reader (`verdict.state_of`,
`visualapproval`, `refill`, `board`) keeps reading one chronicle.

SUPERSESSION STAYS INSIDE ONE LOG. A lesson is excluded only by its own
chronicle's honored `superseded_ids()`. A `lord-z` row naming a Zyvrax
event id in `supersedes` does not remove the Zyvrax lesson: the edge
crosses a lineage line, and `may_supersede` was never asked about
cross-log edges.

NOTHING HERE WRITES. Retrieval is read-only; admission goes through
`admit_lesson`, which refuses anything but a Lead-admitted
`lesson_retained` row. There is no network in this module and no
transcript capture -- see tests/unit/chronicle/test_lesson_lineage.py.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from factory.avatar import identity as I
from factory.chronicle import enforcement as EN
from factory.chronicle.event import ChronicleError, build, canonical
from factory.chronicle.proposal import sha256_file
from factory.chronicle.writer import CHRONICLE_DIR, EVENTS_NAME, Chronicle

SCHEMA = "af-lesson-retrieval/1"
LESSON_EVENT = "lesson_retained"

#: The ONLY event type that crosses a lineage line.
CROSS_LINEAGE_EVENT_TYPES = (LESSON_EVENT,)

CURRENT = "CURRENT"
PREDECESSOR = "PREDECESSOR"
PRESENT = "PRESENT"
ABSENT = "ABSENT"

#: How far a predecessor lesson binds current work. A CURRENT-lineage
#: lesson always binds and is not classified.
PRODUCT_TRANSFERABLE = "PRODUCT_TRANSFERABLE"
METHOD_ONLY = "METHOD_ONLY"
LINEAGE_ONLY = "LINEAGE_ONLY"
UNCLASSIFIED = "UNCLASSIFIED"
TRANSFERS = (PRODUCT_TRANSFERABLE, METHOD_ONLY, LINEAGE_ONLY)

TRANSFER_DIR = Path("contracts") / "lessons"
TRANSFER_SCHEMA = "af-lesson-transfer/1"

#: The kinds of lesson an iteration must account for. Also the
#: `lesson_kind` vocabulary on newly admitted rows.
LESSON_KINDS = ("GARY_CORRECTION", "RETRACTION", "FALSE_GREEN",
                "REJECTED_APPROACH", "METHOD")

#: The Lead's lesson verification (factory/chronicle/enforcement.py): one
#: lesson's checks bound to one exact candidate, run and junit file. It
#: is a `note` row with `note_kind: lesson_verification` -- NOT a new
#: event type, because widening EVENT_TYPES is release authority. It is
#: not in CROSS_LINEAGE_EVENT_TYPES and `retrieve()` never returns it, so
#: -- exactly like `decided` and every other non-lesson row -- appending
#: one never moves a `lesson_set_digest`.
LESSON_VERIFICATION_KIND = EN.VERIFICATION_EVENT

#: How far a NEW lesson reaches (`applies_to.kind`). `mixed` rows must
#: also state the `reusable_principle` that is not avatar-specific.
APPLIES_TO_KINDS = ("general", "avatar_specific", "mixed")


class LessonError(ChronicleError):
    """A scope that cannot be resolved honestly, or a refused admission."""


# --- scope -----------------------------------------------------------

def product_scope(repo_root, avatar_id: str) -> dict:
    """Which chronicles hold lessons for this product, and in what role.

    Resolution is `identity.resolve_product`: every identity contract
    whose CLOSED alias list -- or whose `product_resolution` block (a
    release variant such as `lord-z-v1`, a recorded misspelling such as
    `lord-zythrax`) -- claims the token; drop any claimant another
    claimant `supersedes`; exactly one head must remain. `find_contract`
    is NOT used, on purpose: it answers "which contract governs this id"
    and so refuses `lord-beeruz` as ambiguous -- correct for its
    question and wrong for this one.

    The chronicle MEMBERS are the head's `aliases.slugs` and nothing
    else. A misspelling has no log and is not a predecessor; a release
    variant is not a lineage. Both only find the product.

    An avatar no contract claims (kairo, gumbo-gator) is its own
    product with one chronicle. A token listed under `not_an_avatar_id`
    (a lineage id, a campaign id) is REFUSED rather than falling
    through to that case.
    """
    repo_root = Path(repo_root)
    try:
        found = I.resolve_product(repo_root, avatar_id)
    except I.IdentityError as exc:
        raise LessonError(str(exc)) from exc
    resolution = {k: found[k] for k in (
        "product_id", "requested_as", "matched_as", "lineage_id",
        "current_lineage_id", "release_variant",
        "historical_contract_path")}
    if found["contract_path"] is None:
        return {
            "schema": SCHEMA, "requested": avatar_id,
            "product": found["product_id"], "contract_path": None,
            **resolution,
            "chronicles": [_member(repo_root, found["product_id"], CURRENT)],
            "why": "no identity contract claims this id; it is its own "
                   "product with one chronicle",
        }
    head = I.load_contract(None, repo_root,
                           path=repo_root / found["contract_path"])
    aliases = head.get("aliases") or {}
    canonical_slug = found["product_id"]
    members = [_member(repo_root, canonical_slug, CURRENT)]
    for slug in aliases.get("slugs") or []:
        if slug != canonical_slug:
            members.append(_member(repo_root, slug, PREDECESSOR))
    return {
        "schema": SCHEMA, "requested": avatar_id,
        "product": canonical_slug, "contract_path": found["contract_path"],
        "contract_sha256": found["contract_sha256"],
        **resolution,
        "chronicles": members,
        "why": "the head identity contract's alias slugs; aliases and "
               "product_resolution variants join LESSONS only and never "
               "select a verdict, a contract or a lineage",
    }


def _member(repo_root, slug, role):
    rel = (CHRONICLE_DIR / slug / EVENTS_NAME).as_posix()
    present = (Path(repo_root) / rel).is_file()
    return {"avatar_id": slug, "role": role, "path": rel,
            "state": PRESENT if present else ABSENT}


# --- the transfer overlay --------------------------------------------

def transfer_overlay(repo_root, product: str):
    """The Lead's classification of predecessor lessons, or None.

    A classification, not a verdict: it says how far a historical
    lesson binds current work. An unlisted lesson is UNCLASSIFIED and
    is still returned -- dropping it would recreate the exact failure
    this module exists to end.
    """
    path = Path(repo_root) / TRANSFER_DIR / f"{product}-lesson-transfer.json"
    if not path.is_file():
        return None, None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != TRANSFER_SCHEMA:
        raise LessonError(f"{path} is not {TRANSFER_SCHEMA}")
    by_id = {}
    for row in data.get("lessons") or []:
        if row.get("transfer") not in TRANSFERS:
            raise LessonError(
                f"{path}: {row.get('event_id')} has transfer "
                f"{row.get('transfer')!r}; allowed {list(TRANSFERS)}")
        by_id[row["event_id"]] = row
    return by_id, sha256_file(path)


# --- retrieval -------------------------------------------------------

#: Where an older row keeps its prevention, in the order a reader should
#: prefer it. Rows before 2026-09-24 had no required rule field, so the
#: same idea lives under several names; the READ VIEW names which field
#: it took, and the row itself is never rewritten.
RULE_FIELDS = ("the_general_rule", "rule", "fix", "how_to_avoid",
               "why_it_is_refuted", "what_survives", "claim")

#: Where a lesson names the check that enforces it.
ENFORCEMENT_FIELDS = ("enforcement", "regression", "enforced_by")


def rule_of(row) -> tuple:
    """(rule text, field it came from) or (None, None). View only."""
    for key in RULE_FIELDS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip(), key
    return None, None


def enforcement_of(row) -> list:
    out = []
    for key in ENFORCEMENT_FIELDS:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            out.append(value.strip())
        elif isinstance(value, list):
            out.extend(str(v).strip() for v in value if str(v).strip())
    return out


def is_empty_lesson(row) -> bool:
    """A lesson row with no headline or no prevention teaches nothing."""
    return not _headline(row).strip() or rule_of(row)[0] is None


def _headline(row) -> str:
    for key in ("headline", "claim"):
        if row.get(key):
            return str(row[key])
    why = str(row.get("why") or "")
    return why.split(". ")[0] if why else (row.get("logical_key") or "")


def retrieve(repo_root, avatar_id: str) -> dict:
    """Every live lesson for the product, tagged with where it came from.

    Returns ONLY `lesson_retained` rows. The original row is carried
    untouched under `event`; the fields beside it are a read-only view.
    """
    repo_root = Path(repo_root)
    scope = product_scope(repo_root, avatar_id)
    overlay, overlay_sha = transfer_overlay(repo_root, scope["product"])
    lessons, excluded, warnings = [], [], []
    verified = []
    for member in scope["chronicles"]:
        if member["state"] == ABSENT:
            continue
        # EVERY contributing log is verified BEFORE a lesson from it is
        # returned. A lesson set read from an edited log would carry a
        # digest that looks current and means nothing.
        log = Chronicle(repo_root, member["avatar_id"])
        check = log.verify()
        if not check.get("ok"):
            raise LessonError(
                f"chronicle {member['path']} ({member['avatar_id']}) fails "
                f"verify(): tampered digests "
                f"{check.get('tampered_digests')}, duplicate ids "
                f"{check.get('duplicate_ids')}, sequence faults "
                f"{check.get('sequence_faults')}. No lessons are returned "
                f"from a log that is no longer append-only.")
        verified.append({"avatar_id": member["avatar_id"],
                         "events": check.get("events")})
        superseded = log.superseded_ids()
        for row in log.read():
            if row.get("event_type") not in CROSS_LINEAGE_EVENT_TYPES:
                continue
            if (row.get("event_id") in superseded
                    or row.get("status") == "SUPERSEDED"):
                excluded.append({"avatar_id": member["avatar_id"],
                                 "event_id": row.get("event_id"),
                                 "why": "superseded within its own log"})
                continue
            if member["role"] == CURRENT:
                transfer, transfer_why = CURRENT, "current lineage"
            else:
                entry = (overlay or {}).get(row.get("event_id"))
                if entry:
                    transfer = entry["transfer"]
                    transfer_why = entry.get("why")
                else:
                    transfer, transfer_why = UNCLASSIFIED, None
                    warnings.append(
                        f"{member['avatar_id']} seq {row.get('seq')} "
                        f"({row.get('logical_key')}) has no transfer "
                        f"classification; read it as binding until one "
                        f"is recorded")
            rule, rule_field = rule_of(row)
            enforcement = enforcement_of(row)
            lessons.append({
                "origin_avatar_id": member["avatar_id"],
                "origin_role": member["role"],
                "origin_seq": row.get("seq"),
                "event_id": row.get("event_id"),
                "status": row.get("status"),
                "logical_key": row.get("logical_key"),
                "lesson_kind": row.get("lesson_kind"),
                "headline": _headline(row),
                "rule": rule,
                "rule_field": rule_field,
                "enforcement": enforcement,
                "enforcement_missing": not enforcement,
                "transfer": transfer,
                "transfer_why": transfer_why,
                "event": row,
            })
    digest = lesson_set_digest(lessons, overlay_sha)
    return {
        "schema": SCHEMA,
        "requested": avatar_id,
        "product": scope["product"],
        "scope": scope,
        "verified_chronicles": verified,
        "lessons": lessons,
        "excluded": excluded,
        "warnings": warnings,
        "transfer_overlay_sha256": overlay_sha,
        "lesson_set_digest": digest,
        "counts": _counts(lessons),
        "what_this_is_not": (
            "not a verdict reader. No decided, promoted, certified, "
            "review-request or human-test row is ever returned here, "
            "and no lineage's authority reaches another through it."),
    }


def lesson_set_digest(lessons, overlay_sha=None) -> str:
    """Changes when a lesson is admitted, superseded or re-classified."""
    rows = sorted((l["origin_avatar_id"], l["event_id"],
                   l["event"].get("provenance_digest") or "",
                   l["transfer"]) for l in lessons)
    body = canonical({"lessons": rows, "overlay": overlay_sha or ""})
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _counts(lessons):
    out = {}
    for lesson in lessons:
        key = f"{lesson['origin_avatar_id']}:{lesson['transfer']}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def brief(result: dict, *, width=160) -> str:
    """The text a session reads first. Short, ordered by how hard it binds."""
    def clip(text):
        text = " ".join(str(text or "").split())
        return text if len(text) <= width else text[:width - 3] + "..."

    scope = result["scope"]
    lines = [f"LESSONS for product {result['product']} "
             f"(digest {result['lesson_set_digest'][:12]}; "
             f"asked as {result['requested']!r}"
             + (f", release variant {scope['release_variant']}"
                if scope.get("release_variant") else "")
             + (f", matched as {scope['matched_as']}"
                if scope.get("matched_as") not in (None, "canonical")
                else "")
             + ")"]
    for member in result["scope"]["chronicles"]:
        lines.append(f"  chronicle {member['path']}: {member['role']}, "
                     f"{member['state']}")
    order = ((CURRENT, "CURRENT LINEAGE -- binding"),
             (PRODUCT_TRANSFERABLE, "PREDECESSOR, transfers to this "
                                    "product -- binding"),
             (UNCLASSIFIED, "PREDECESSOR, unclassified -- treat as "
                            "binding"),
             (METHOD_ONLY, "PREDECESSOR, the METHOD transfers; its numbers "
                           "describe the historical four-digit rig"))
    for key, title in order:
        group = [l for l in result["lessons"] if l["transfer"] == key]
        if not group:
            continue
        lines.append(f"-- {title} ({len(group)})")
        for lesson in group:
            lines.append(f"  [{lesson['origin_avatar_id']}#"
                         f"{lesson['origin_seq']}] {clip(lesson['headline'])}")
            if lesson["rule"]:
                source = ("" if lesson["rule_field"] == "the_general_rule"
                          else f" [from {lesson['rule_field']}]")
                lines.append(f"      rule{source}: {clip(lesson['rule'])}")
    lineage_only = [l for l in result["lessons"]
                    if l["transfer"] == LINEAGE_ONLY]
    if lineage_only:
        lines.append(
            f"-- PREDECESSOR, lineage-only ({len(lineage_only)}): "
            f"historical four-digit-rig parameters; they do not bind "
            f"five-digit work -- "
            + ", ".join(str(l["logical_key"]) for l in lineage_only))
    missing = [l for l in result["lessons"] if l.get("enforcement_missing")]
    if missing:
        lines.append(
            f"  {len(missing)} of {len(result['lessons'])} lessons carry "
            f"no enforcement or regression reference (older rows are "
            f"history and are flagged here, never rewritten): "
            + ", ".join(f"{l['origin_avatar_id']}#{l['origin_seq']}"
                        for l in missing))
    for warning in result["warnings"]:
        lines.append(f"  WARNING: {warning}")
    if not result["lessons"]:
        lines.append("  NO LESSONS FOUND in any chronicle of this product. "
                     "That is a statement about the records, not proof "
                     "that nothing was learned.")
    return "\n".join(lines)


# --- admission -------------------------------------------------------

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _require_content(repo_root: Path, body: dict) -> None:
    subject = body.get("subject")
    evidence = body.get("evidence_path")
    if subject is not None:
        if not (isinstance(subject, dict)
                and str(subject.get("path") or "").strip()
                and _SHA256.match(str(subject.get("sha256") or ""))):
            raise LessonError("subject evidence needs a path and a full "
                              "64-hex sha256")
    elif evidence:
        if not (repo_root / str(evidence)).is_file():
            raise LessonError(f"evidence_path {evidence!r} is not a file in "
                              f"the repository")
    else:
        raise LessonError("a lesson needs evidence: subject {path, sha256} "
                          "or an evidence_path")
    if not str(body.get("scope") or "").strip():
        raise LessonError("a lesson needs a scope: the work it binds")
    if not str(body.get("the_general_rule") or "").strip():
        raise LessonError("a lesson needs the_general_rule: the actionable "
                          "prevention")
    body["applies_to"] = _require_applies_to(body)
    refs = body.get("enforcement")
    refs = [refs] if isinstance(refs, (str, dict)) else list(refs or [])
    if not refs:
        raise LessonError("a lesson needs enforcement: one or more "
                          "{check, negative_regression} entries naming the "
                          "check that holds it and the pytest node that "
                          "reproduces the failure it prevents")
    try:
        body["enforcement"] = [EN.validate_entry(repo_root, r) for r in refs]
    except EN.EnforcementError as exc:
        raise LessonError(str(exc)) from exc
    if evidence is None:
        body.pop("evidence_path", None)


def _require_applies_to(body: dict) -> dict:
    """`applies_to: {kind, regions[], stages[]}` -- required on NEW rows.
    Historical rows without it are never rewritten."""
    value = body.get("applies_to")
    if not isinstance(value, dict):
        raise LessonError(
            "a lesson needs applies_to: {kind: general|avatar_specific|"
            "mixed, regions: [...], stages: [...]}")
    extra = sorted(set(value) - {"kind", "regions", "stages"})
    if extra:
        raise LessonError(f"applies_to keys {extra} refused")
    kind = value.get("kind")
    if kind not in APPLIES_TO_KINDS:
        raise LessonError(f"applies_to.kind {kind!r}; allowed "
                          f"{list(APPLIES_TO_KINDS)}")
    out = {"kind": kind}
    for key in ("regions", "stages"):
        items = value.get(key)
        if not (isinstance(items, list)
                and all(isinstance(i, str) and i.strip() for i in items)):
            raise LessonError(f"applies_to.{key} must be a list of "
                              f"non-empty strings")
        out[key] = [i.strip() for i in items]
    if kind == "mixed" and not str(body.get("reusable_principle")
                                   or "").strip():
        raise LessonError(
            "a mixed lesson must carry reusable_principle: the part that "
            "is not specific to this avatar, stated without its numbers")
    return out


_REFUSED_PAYLOAD = ("decision", "verdict", "gate", "candidate_verdict")


def admit_lesson(repo_root, avatar_id: str, proposal: dict, *,
                 admitted_by="lead") -> tuple:
    """Admit ONE lesson to the CURRENT chronicle of its product.

    A lesson must be USABLE, not merely recorded (2026-09-24 audit):
      * EVIDENCE -- `subject` {path, sha256} or an `evidence_path` that
        exists in the repository;
      * SCOPE -- `scope`, the work it binds, in words;
      * PREVENTION -- `the_general_rule`, non-empty and actionable;
      * APPLIES_TO -- `{kind: general|avatar_specific|mixed, regions,
        stages}`; a `mixed` row also carries `reusable_principle`;
      * ENFORCEMENT -- one or more `{check: "<code path>[::symbol]",
        negative_regression: "<tests/...py::test node id>"}` entries.
        The check must be code (never docs/ or builds/ evidence), its
        symbol must resolve, the regression must be a node id in an
        existing test file, and `check_revision` (the check file's git
        blob sha) is COMPUTED here. Admission claims nothing about
        whether the protection works: that is the derived ladder in
        `factory.chronicle.enforcement` (RECORDED / IMPLEMENTED /
        VERIFIED_ON_PRODUCTION_PATH), never a field on the row.
    Older rows that predate this -- string enforcement, no applies_to --
    are history: the read view normalises them and they are never
    rewritten.

    Refuses, rather than coerces:
      * any event type but `lesson_retained`;
      * `actor_type` other than `lead` -- a lesson is the Lead's
        synthesis, and Gary's words inside it are quoted evidence, not
        his verdict;
      * payload keys that carry verdict shape;
      * a predecessor id -- new lessons land in the current lineage;
      * `VERIFIED` whose subject does not re-hash on disk right now.
    `gary_verdict_effect` is stamped `NONE` whatever the caller says.
    """
    repo_root = Path(repo_root)
    body = dict(proposal)
    event_type = body.pop("event_type", LESSON_EVENT)
    if event_type != LESSON_EVENT:
        raise LessonError(f"only {LESSON_EVENT} may be admitted here, "
                          f"not {event_type!r}")
    actor = body.pop("actor_type", "lead")
    if actor != "lead":
        raise LessonError(
            f"actor_type {actor!r} refused: a lesson is admitted as the "
            f"Lead's synthesis. A human verdict is recorded only through "
            f"its own ceremony, never through a lesson.")
    for key in _REFUSED_PAYLOAD:
        if key in body:
            raise LessonError(f"payload key {key!r} carries verdict shape "
                              f"and is refused in a lesson")
    kind = body.get("lesson_kind")
    if kind not in LESSON_KINDS:
        raise LessonError(f"lesson_kind {kind!r}; allowed {list(LESSON_KINDS)}")
    scope = product_scope(repo_root, avatar_id)
    if scope["product"] != avatar_id:
        raise LessonError(
            f"{avatar_id!r} is not the current lineage of product "
            f"{scope['product']!r}; new lessons are admitted to the "
            f"current chronicle only")
    if not body.get("logical_key"):
        raise LessonError("a lesson needs a logical_key")
    if not str(body.get("headline") or "").strip():
        raise LessonError("a lesson needs a headline")
    _require_content(repo_root, body)

    status = body.pop("status", "REPORTED")
    subject = body.pop("subject", None)
    if status == "VERIFIED":
        rel = (subject or {}).get("path")
        want = (subject or {}).get("sha256")
        path = repo_root / rel if rel else None
        if not (path and path.is_file() and want
                and sha256_file(path) == want):
            raise LessonError(
                f"VERIFIED refused: the subject {rel!r} does not re-hash "
                f"to {want!r} on disk. Admit it REPORTED, or fix the "
                f"subject.")
    body["gary_verdict_effect"] = "NONE"
    body["retrieve_with"] = "factory.chronicle.lessons.retrieve"
    logical_key = body.pop("logical_key")
    event = build(avatar_id=avatar_id, event_type=LESSON_EVENT,
                  actor_type="lead", status=status, subject=subject,
                  logical_key=logical_key, **body)
    return Chronicle(repo_root, avatar_id).append_event(
        event, admitted_by=admitted_by)
