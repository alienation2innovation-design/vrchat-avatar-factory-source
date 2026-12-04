"""Task-scoped lesson retrieval: general lessons from every product, plus the
active product's own history, filtered by region and production stage.

Gary's rule, 2026-09-28: "Make retrieval useful for the active task. Return
applicable general lessons plus the active avatar's history, filtered by
region and production stage." And: "Ambiguous or unclassified lessons remain
local." Verdict-shaped rows and avatar-specific rows never cross products.

WHAT CROSSES. A `lesson_retained` row of ANOTHER product crosses only when the
classification overlay (`contracts/lessons/lesson-classification.json`,
schema `af-lesson-classification/1`) lists its event_id with
  * kind `general` or `mixed`,
  * confidence `clear`,
  * a non-empty `reusable_principle`,
  * the same product and seq as the row it names,
  * an `applies_to` that matches the requested region / stage (or "any").
What crosses is the overlay's PRINCIPLE and a LINK (product, chronicle, seq,
event_id). Never the row's rule text, headline, subject sha256, evidence
path or measurements -- those describe the origin avatar. For a `mixed` row
that is the whole point: its general half is the principle, its numbers stay
home.

WHAT NEVER CROSSES: any row that is not `lesson_retained`; a lesson with
verdict shape (a human actor, a decision/verdict/gate payload, a
gary_verdict_effect other than NONE); `avatar_specific`, `unclassified`,
`ambiguous` and unlisted rows; rows superseded in their own log. A missing
overlay means ZERO general lessons, and the result says so.

OWN HISTORY. Every lesson of the active product (all its alias chronicles,
through `lessons.retrieve`) is returned, each with its own overlay class and
whether it matches the requested region/stage. Nothing of its own is hidden.

Read-only; every chronicle a row is taken from is `verify()`d first. No
product literal lives in this module.
"""
from __future__ import annotations

import json
from pathlib import Path

from factory.chronicle import lessons as L
from factory.chronicle.writer import CHRONICLE_DIR, Chronicle, avatars

SCHEMA = "af-task-lesson-retrieval/1"
OVERLAY_PATH = Path("contracts") / "lessons" / "lesson-classification.json"
OVERLAY_SCHEMA = "af-lesson-classification/1"

KINDS = ("general", "mixed", "avatar_specific", "unclassified")
CROSSING_KINDS = ("general", "mixed")
CLEAR = "clear"
ANY = "any"

#: Payload keys that make a row a verdict, not a method statement.
VERDICT_KEYS = ("decision", "verdict", "gate", "candidate_verdict")

# filtered_out reasons
R_NO_OVERLAY = "overlay_missing"
R_UNLISTED = "not_in_overlay"
R_AVATAR_SPECIFIC = "avatar_specific"
R_UNCLASSIFIED = "unclassified"
R_AMBIGUOUS = "ambiguous"
R_VERDICT = "verdict_shaped"
R_NO_PRINCIPLE = "no_reusable_principle"
R_MISMATCH = "overlay_names_another_row"
R_REGION = "region_mismatch"
R_STAGE = "stage_mismatch"
R_SUPERSEDED = "superseded_in_own_log"
R_BAD_KIND = "unknown_kind"


class RetrievalError(L.LessonError):
    """A retrieval that cannot be answered honestly."""


# --- the classification overlay --------------------------------------

def load_overlay(repo_root):
    """(entries by event_id, sha256, why) -- entries None when absent."""
    path = Path(repo_root) / OVERLAY_PATH
    if not path.is_file():
        return None, None, (f"{OVERLAY_PATH.as_posix()} is absent: no lesson "
                            f"has been classified general, so none crosses "
                            f"a product line")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise RetrievalError(f"{path} is not JSON: {exc}") from exc
    if data.get("schema") != OVERLAY_SCHEMA:
        raise RetrievalError(f"{path} is {data.get('schema')!r}, not "
                             f"{OVERLAY_SCHEMA}")
    return normalise_overlay(data), L.sha256_file(path), None


def normalise_overlay(data) -> dict:
    """{event_id: entry}. Accepts a mapping keyed by event_id, or a list of
    entries carrying `event_id`, at top level or under
    lessons / entries / classifications."""
    body = data
    if isinstance(data, dict):
        for key in ("lessons", "entries", "classifications"):
            if key in data:
                body = data[key]
                break
        else:
            body = {k: v for k, v in data.items()
                    if isinstance(v, dict) and k != "vocabulary"}
    out = {}
    if isinstance(body, dict):
        for event_id, entry in body.items():
            if isinstance(entry, dict):
                out[str(entry.get("event_id") or event_id)] = entry
    elif isinstance(body, list):
        for entry in body:
            if isinstance(entry, dict) and entry.get("event_id"):
                out[str(entry["event_id"])] = entry
    return out


def _self_classified(row):
    """A new row's own classification (factory.chronicle.overlay), or None."""
    try:
        from factory.chronicle import overlay as O  # noqa: PLC0415
    except ImportError:
        return None
    return O.self_classified(row)


def _overlay_general_ids(overlay_entries, rows):
    """Cross-check with factory.chronicle.overlay.general_rows when that
    module exists. Its answer can only NARROW this module's; never widen."""
    try:
        from factory.chronicle import overlay as O  # noqa: PLC0415
    except ImportError:
        return None
    fn = getattr(O, "general_rows", None)
    if fn is None:
        return None
    ids = set()
    # overlay.general_rows takes a LOADED overlay ({"by_id": ...}, as
    # overlay.load returns); this module holds the bare {event_id: entry} map
    for item in fn({"by_id": overlay_entries}, rows) or []:
        row = item[0] if isinstance(item, (tuple, list)) and item else item
        if isinstance(row, dict):
            ids.add(row.get("event_id") or (row.get("row") or {}).get("event_id"))
    return ids


# --- shape tests -----------------------------------------------------

def is_verdict_shaped(row) -> bool:
    if row.get("event_type") != L.LESSON_EVENT:
        return True
    if row.get("actor_type") not in (None, "lead", "supervisor", "instrument"):
        return True
    if any(key in row for key in VERDICT_KEYS):
        return True
    return row.get("gary_verdict_effect") not in (None, "NONE")


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _norm(token):
    return str(token or "").strip().lower().replace("_", "-")


def applies(entry, *, region=None, stage=None):
    """(True, None) or (False, reason). No request on an axis = no filter;
    `any` in the entry matches every request; an entry that names nothing on
    a requested axis does NOT match (it was never said to apply)."""
    applies_to = (entry or {}).get("applies_to") or {}
    for want, key, reason in ((region, "regions", R_REGION),
                              (stage, "stages", R_STAGE)):
        if want is None:
            continue
        have = {_norm(v) for v in _as_list(applies_to.get(key))}
        if ANY in have or _norm(want) in have:
            continue
        return False, reason
    return True, None


# --- retrieval -------------------------------------------------------

def _product_of(repo_root, slug, cache):
    if slug not in cache:
        try:
            cache[slug] = L.product_scope(repo_root, slug)["product"]
        except L.LessonError:
            cache[slug] = None
    return cache[slug]


def _link(product, slug, row):
    return {"product": product, "chronicle": slug, "seq": row.get("seq"),
            "event_id": row.get("event_id")}


def retrieve_for(repo_root, product, *, region=None, stage=None,
                 overlay=None) -> dict:
    """Own history of `product` plus the general lessons that apply to it.

    `overlay` may be passed as an already-loaded mapping/document (tests,
    integration); otherwise the contract file is read.
    """
    repo_root = Path(repo_root)
    own_result = L.retrieve(repo_root, product)
    active = own_result["product"]
    if overlay is None:
        entries, overlay_sha, overlay_why = load_overlay(repo_root)
    else:
        entries, overlay_sha, overlay_why = normalise_overlay(overlay), None, None

    filtered = {"counts": {}, "rows": []}

    def drop(link, reason):
        filtered["counts"][reason] = filtered["counts"].get(reason, 0) + 1
        filtered["rows"].append({**link, "reason": reason})

    own = []
    for lesson in own_result["lessons"]:
        entry = (entries or {}).get(lesson["event_id"])
        ok, why = applies(entry, region=region, stage=stage) if entry else (
            (None, "unclassified") if (region or stage) else (True, None))
        own.append({**{k: v for k, v in lesson.items() if k != "event"},
                    "product": active,
                    "overlay_kind": (entry or {}).get("kind", "unclassified"),
                    "overlay_confidence": (entry or {}).get("confidence"),
                    "matches_task": ok, "match_why": why,
                    "event": lesson["event"]})

    general, sources, cache = [], [], {}
    for slug in avatars(repo_root):
        origin = _product_of(repo_root, slug, cache)
        if origin is None:
            sources.append({"chronicle": slug, "used": False,
                            "why": "the chronicle id resolves to no product"})
            continue
        if origin == active:
            continue
        log = Chronicle(repo_root, slug)
        check = log.verify()
        if not check.get("ok"):
            raise RetrievalError(
                f"chronicle {CHRONICLE_DIR.as_posix()}/{slug} fails verify(); "
                f"no lesson is taken from a log that is no longer "
                f"append-only")
        rows = log.read()
        superseded = log.superseded_ids()
        sources.append({"chronicle": slug, "product": origin, "used": True,
                        "events": check.get("events")})
        narrowed = (_overlay_general_ids(entries, rows)
                    if entries is not None else None)
        for row in rows:
            link = _link(origin, slug, row)
            entry = (entries or {}).get(row.get("event_id"))
            if entry is None and entries is not None and row.get("event_type") == L.LESSON_EVENT:
                entry = _self_classified(row)
            if row.get("event_type") != L.LESSON_EVENT:
                if entry is not None:
                    drop(link, R_VERDICT)     # classified, but not a lesson
                continue
            if entries is None:
                drop(link, R_NO_OVERLAY)
                continue
            if is_verdict_shaped(row):
                drop(link, R_VERDICT)
                continue
            if (row.get("event_id") in superseded
                    or row.get("status") == "SUPERSEDED"):
                drop(link, R_SUPERSEDED)
                continue
            if entry is None:
                drop(link, R_UNLISTED)
                continue
            kind = entry.get("kind")
            if kind not in KINDS:
                drop(link, R_BAD_KIND)
                continue
            if kind == "avatar_specific":
                drop(link, R_AVATAR_SPECIFIC)
                continue
            if kind == "unclassified":
                drop(link, R_UNCLASSIFIED)
                continue
            if entry.get("confidence") != CLEAR:
                drop(link, R_AMBIGUOUS)
                continue
            if ((entry.get("product") is not None
                 and _product_of(repo_root, str(entry["product"]),
                                 cache) != origin)
                    or (entry.get("seq") is not None
                        and entry.get("seq") != row.get("seq"))):
                drop(link, R_MISMATCH)
                continue
            principle = " ".join(str(entry.get("reusable_principle")
                                     or "").split())
            if not principle:
                drop(link, R_NO_PRINCIPLE)
                continue
            if narrowed is not None and row.get("event_id") not in narrowed:
                drop(link, R_UNLISTED)
                continue
            ok, why = applies(entry, region=region, stage=stage)
            if not ok:
                drop(link, why)
                continue
            applies_to = entry.get("applies_to") or {}
            general.append({
                "row": link,
                "principle": principle,
                "from_product": origin,
                "kind": kind,
                "applies_to": {"regions": _as_list(applies_to.get("regions")),
                               "stages": _as_list(applies_to.get("stages"))},
            })

    return {
        "schema": SCHEMA,
        "product": active,
        "requested": product,
        "region": region,
        "stage": stage,
        "own": own,
        "general": general,
        "filtered_out": filtered,
        "provenance": {
            "own_lesson_set_digest": own_result["lesson_set_digest"],
            "own_scope": [m["path"] for m in own_result["scope"]["chronicles"]],
            "own_warnings": own_result["warnings"],
            "overlay_path": OVERLAY_PATH.as_posix(),
            "overlay_sha256": overlay_sha,
            "overlay_state": ("passed in" if overlay is not None else
                              "absent" if entries is None else "present"),
            "overlay_why": overlay_why,
            "general_sources": sources,
            "rule": ("general|mixed + clear + principle + applies_to match "
                     "cross; verdict-shaped, avatar_specific, unclassified, "
                     "ambiguous and unlisted rows stay local"),
        },
    }


def task_digest(result) -> str:
    """Moves when the own lesson set, the overlay, or the crossing set
    changes -- what a plan binds so a new general lesson makes it stale."""
    import hashlib  # noqa: PLC0415
    body = L.canonical({
        "own": result["provenance"]["own_lesson_set_digest"],
        "overlay": result["provenance"].get("overlay_sha256") or "",
        "general": sorted((g["row"]["product"], g["row"]["event_id"],
                           g["principle"]) for g in result["general"]),
        "task": [result.get("region") or "", result.get("stage") or ""]})
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


# --- the brief -------------------------------------------------------

def _clip(text, width):
    text = " ".join(str(text or "").split())
    return text if len(text) <= width else text[:width - 3] + "..."


def brief_lines(result, *, width=160) -> list:
    """General principles first (with origin), then own history. Generic:
    every product-specific word comes from the data, none from here."""
    task = ", ".join(f"{k}={result[k]}" for k in ("region", "stage")
                     if result.get(k)) or "no region/stage filter"
    lines = [f"LESSONS for active product {result['product']} ({task})"]
    general = result["general"]
    lines.append(f"-- GENERAL principles from other products ({len(general)}): "
                 f"the method transfers; the origin's numbers and verdicts "
                 f"do not")
    for item in general:
        link = item["row"]
        lines.append(f"  [{link['product']}#{link['seq']}] "
                     f"{_clip(item['principle'], width)}")
    if not general:
        why = result["provenance"].get("overlay_why")
        lines.append("  none" + (f" -- {why}" if why else ""))
    own = result["own"]
    matching = [o for o in own if o["matches_task"] is not False]
    lines.append(f"-- OWN history of {result['product']} ({len(own)} lessons; "
                 f"{len(matching)} not excluded by the task filter; all "
                 f"remain binding for this product)")
    for lesson in sorted(own, key=lambda o: o["matches_task"] is False):
        mark = "" if lesson["matches_task"] is not False else " (other region/stage)"
        lines.append(f"  [{lesson['origin_avatar_id']}#{lesson['origin_seq']}]"
                     f"{mark} {_clip(lesson['headline'], width)}")
        if lesson.get("rule"):
            lines.append(f"      rule: {_clip(lesson['rule'], width)}")
    if not own:
        lines.append("  NO LESSONS FOUND in this product's chronicles. That is "
                     "a statement about the records, not proof that nothing "
                     "was learned.")
    counts = result["filtered_out"]["counts"]
    if counts:
        lines.append("-- stayed local: " + ", ".join(
            f"{k}={v}" for k, v in sorted(counts.items())))
    for warning in result["provenance"].get("own_warnings") or []:
        lines.append(f"  WARNING: {warning}")
    return lines
