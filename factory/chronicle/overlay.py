"""The lesson CLASSIFICATION overlay: general principles vs avatar evidence.

Gary's rule (2026-09-28): "Separate transferable principles from
avatar-specific evidence. Classify the 78 historical lessons through a
read-view overlay. Mixed lessons need an explicit reusable principle
linked to the original event -- not merely a GENERAL tag on text
containing Lord Z measurements. Keep dimensions, tolerances, asset
references, design decisions and human verdicts scoped to their original
avatar/candidate. Ambiguous or unclassified lessons remain local." And:
"do not rewrite historical events".

So this module is a READ VIEW. It loads the Lead's classification from
`contracts/lessons/lesson-classification.json`, validates it against the
chronicle rows it names, and answers three questions:

  * `classification_for(event_id)` -- the entry, or None;
  * `general_rows(overlay, rows)` -- (row, principle) pairs that may
    cross to another avatar: kind general|mixed AND confidence clear.
    The principle is the Lead's rewrite in general terms; the row's own
    text (which carries its avatar's numbers) never crosses;
  * `coverage_report(rows)` -- which rows are unclassified or missing.

A missing, ambiguous or unclassified lesson stays LOCAL: `general_rows`
never returns it. That is the conservative direction -- nothing crosses
by default.

`leaks_specifics(principle, row)` is the guard that makes a principle
"general" in fact rather than by tag. It extracts the SPECIFIC tokens of
the row it came from -- numbers with units and bare measurements, hashes
and hash prefixes, repository paths, identity/lineage/candidate ids, named
datablocks, the person whose verdict the row records -- and refuses a
principle that repeats any of them. It does NOT ban 'mm' or 'PASS' as
words: a principle may talk about millimetres; it may not carry this
avatar's millimetres.

NOTHING HERE WRITES. No chronicle log is opened for append, and no row is
rewritten; the classification lives beside the logs, keyed by event_id.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from factory.chronicle.event import ChronicleError
from factory.chronicle.writer import Chronicle

SCHEMA = "af-lesson-classification/1"
CLASSIFICATION_PATH = Path("contracts") / "lessons" / "lesson-classification.json"
LESSON_EVENT = "lesson_retained"

GENERAL = "general"
AVATAR_SPECIFIC = "avatar_specific"
MIXED = "mixed"
UNCLASSIFIED = "unclassified"
KINDS = (GENERAL, AVATAR_SPECIFIC, MIXED, UNCLASSIFIED)
CROSSING_KINDS = (GENERAL, MIXED)

CLEAR = "clear"
AMBIGUOUS = "ambiguous"
CONFIDENCES = (CLEAR, AMBIGUOUS)

ANY = "any"

ENTRY_FIELDS = ("product", "seq", "kind", "reusable_principle",
                "specifics_retained_locally", "applies_to", "links",
                "classified_by", "classified_utc", "confidence")


class OverlayError(ChronicleError):
    """A classification that cannot be trusted as a read view."""


# --- specifics -------------------------------------------------------

#: Fields of a row whose text may carry its avatar's specifics.
TEXT_FIELDS = ("headline", "the_general_rule", "rule", "fix", "how_to_avoid",
               "why_it_is_refuted", "what_survives", "claim", "scope", "why",
               "logical_key")

_UNITS = (r"mm2|mm|cm|m|deg|degrees|degree|%|px|tris|triangles|texels|texel|"
          r"faces|vertices|verts|frames|keys|x")
_NUM_UNIT = re.compile(
    r"(?<![\w.])(\d+(?:,\d{3})*(?:\.\d+)?)\s?(?:" + _UNITS + r")(?![A-Za-z])")
_DECIMAL = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\d])")
_THOUSANDS = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+)(?![\d])")
_LONGINT = re.compile(r"(?<![\w.,])(\d{3,})(?![\d.,])")
_SCI = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?e-?\d+)(?![\w])", re.I)
_HEX = re.compile(r"(?<![0-9a-fA-F])([0-9a-f]{7,64})(?![0-9a-fA-F])")
_SHA256 = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{64}(?![0-9a-fA-F])")
#: A repository path: rooted at a top-level directory, or ending in a
#: file name with an extension. Prose such as "garment/body" is not one.
_ROOTS = ("builds", "docs", "blender_scripts", "factory", "tools", "tests",
          "contracts", "chronicle", "unity", "briefs", "agents", "schema",
          "avatar-projects", "assets", "manifests", "config", "audit")
_PATH = re.compile(r"(?:(?:" + "|".join(_ROOTS) + r")/[\w./-]+"
                   r"|[\w.-]+(?:/[\w.-]+)*/[\w-]+\.[A-Za-z]{1,5})")
_FILE = re.compile(r"\b[\w-]+\.(?:py|json|jsonl|md|cs|blend|fbx|glb|png|toml|log)\b")
_LINEAGE = re.compile(
    r"(?<![\w-])(?:[zcdv]\d{1,3}[a-z]?|replay-r\d+|P-\d+k|hand-\d+|"
    r"NT-[LR]\d+|LB-[A-Z0-9]+|lb-[a-z0-9]+|af-r\d+|S\d)(?![\w-])")
_DATABLOCK = re.compile(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b")
#: A named human whose verdict or correction a row records. The rule is
#: about VERDICTS: a principle speaks of "the human owner", never quotes
#: one person's ruling as if it transferred.
_PEOPLE = ("Gary",)


def _row_text(row) -> str:
    parts = []
    for key in TEXT_FIELDS:
        value = row.get(key)
        if isinstance(value, str):
            parts.append(value)
    return "\n".join(parts)


def _norm_num(token: str) -> str:
    return token.replace(",", "")


def _identity_tokens(repo_root, product) -> set:
    """Every name the row's product is known by, from its identity
    contract; the product id itself when no contract claims it."""
    out = {product} if product else set()
    if repo_root is None:
        return out
    root = Path(repo_root) / "contracts" / "identity"
    if not root.is_dir():
        return out
    for path in sorted(root.glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        aliases = doc.get("aliases") or {}
        slugs = set(aliases.get("slugs") or [])
        if product in slugs or doc.get("avatar_id") == product:
            for key in ("slugs", "bare_stems", "display_names"):
                out.update(str(v) for v in aliases.get(key) or [])
    return out


def row_specifics(row, *, product=None, repo_root=None) -> dict:
    """The row's SPECIFIC tokens by class. View only."""
    text = _row_text(row)
    numbers = set()
    for rx in (_NUM_UNIT, _DECIMAL, _THOUSANDS, _LONGINT, _SCI):
        numbers.update(_norm_num(m.group(1)) for m in rx.finditer(text))
    hashes = {h for h in _HEX.findall(text)
              if re.search(r"\d", h) and re.search(r"[a-f]", h)}
    paths = set(_PATH.findall(text)) | set(_FILE.findall(text))
    for ref in (row.get("subject") or {}, {"path": row.get("evidence_path")}):
        if not isinstance(ref, dict):
            continue
        sha = str(ref.get("sha256") or "")
        if _SHA256.fullmatch(sha):
            hashes.add(sha)
        rel = str(ref.get("path") or "")
        if rel:
            paths.add(rel)
            paths.add(Path(rel).name)
            stem = Path(rel).stem
            # a distinctive stem (wrist_clay_silhouette, web-ring) names
            # the asset; a plain word (registration, census) does not
            if len(stem) >= 6 and re.search(r"[_-]", stem):
                paths.add(stem)
    lineage = set(_LINEAGE.findall(text))
    datablocks = set(_DATABLOCK.findall(text))
    identity = _identity_tokens(repo_root, product or row.get("avatar_id"))
    people = {p for p in _PEOPLE if re.search(rf"\b{p}\b", text)}
    return {"numbers": sorted(numbers), "hashes": sorted(hashes),
            "paths": sorted(paths), "lineage": sorted(lineage),
            "datablocks": sorted(datablocks), "identity": sorted(identity),
            "people": sorted(people)}


def _contains_word(text, token, *, case=False) -> bool:
    flags = 0 if case else re.I
    return re.search(rf"(?<![\w-]){re.escape(token)}(?![\w-])", text,
                     flags) is not None


def leaks_specifics(principle, row, *, product=None, repo_root=None) -> list:
    """Which of the row's own specifics the principle repeats. [] is clean.

    Always refused, whatever the row: a full 64-hex digest and a
    `builds/` path. Otherwise only tokens the ROW carries are checked --
    a principle may say "millimetre", it may not say this row's "63.7 mm".
    """
    if not isinstance(principle, str):
        return []
    found = []
    for sha in _SHA256.findall(principle):
        found.append(("hash", sha))
    if "builds/" in principle.replace("\\", "/"):
        found.append(("path", "builds/"))
    spec = row_specifics(row, product=product, repo_root=repo_root)
    principle_numbers = set()
    for rx in (_NUM_UNIT, _DECIMAL, _THOUSANDS, _LONGINT, _SCI):
        principle_numbers.update(_norm_num(m.group(1))
                                 for m in rx.finditer(principle))
    for num in spec["numbers"]:
        if num in principle_numbers:
            found.append(("number", num))
    lowered = principle.lower()
    for token in spec["hashes"]:
        # the token, or any 7+ char prefix of a full digest the row cites
        probes = {token} | ({token[:n] for n in range(7, 13)}
                            if len(token) == 64 else set())
        for probe in probes:
            if probe in lowered:
                found.append(("hash", probe))
                break
    for token in spec["paths"]:
        if token and token.lower() in lowered:
            found.append(("path", token))
    for token in spec["lineage"]:
        if _contains_word(principle, token, case=True):
            found.append(("lineage", token))
    for token in spec["datablocks"]:
        if _contains_word(principle, token, case=True):
            found.append(("datablock", token))
    for token in spec["identity"]:
        if _contains_word(principle, token):
            found.append(("identity", token))
    for token in spec["people"]:
        if _contains_word(principle, token, case=True):
            found.append(("person", token))
    seen, out = set(), []
    for item in found:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# --- load + validate -------------------------------------------------

def self_classified(row) -> dict | None:
    """A NEW lesson row classifies itself; the overlay is for HISTORY.

    Since 2026-09-28 `admit_lesson` refuses a row without a validated
    `applies_to: {kind, regions, stages}` (and a `reusable_principle` when
    mixed), so a new row carries, at admission, exactly what an overlay
    entry would say about it. Its principle is its `reusable_principle`
    (mixed) or its `the_general_rule` (general); an avatar_specific row
    has none and stays local. Rows without `applies_to` are historical and
    are classified only by the overlay. None when the row declares nothing.
    """
    a = row.get("applies_to")
    if not isinstance(a, dict) or a.get("kind") not in KINDS:
        return None
    kind = a["kind"]
    principle = (row.get("reusable_principle") if kind == MIXED
                 else row.get("the_general_rule") if kind == GENERAL else None)
    if isinstance(principle, list):
        principle = " ".join(str(x) for x in principle)
    return {"event_id": row.get("event_id"), "seq": row.get("seq"), "kind": kind,
            "confidence": CLEAR, "reusable_principle": principle,
            "applies_to": {"regions": list(a.get("regions") or []),
                           "stages": list(a.get("stages") or [])},
            "source": "row: applies_to declared and validated at admission"}


def historical_rows(repo_root, products) -> dict:
    """event_id -> (product, row) for every HISTORICAL lesson_retained row
    of the named chronicles (a row that carries its own `applies_to`
    classifies itself and is not the overlay's), each log verify()d first."""
    out = {}
    for product in products:
        log = Chronicle(repo_root, product)
        check = log.verify()
        if not check.get("ok"):
            raise OverlayError(f"chronicle {product} fails verify(); no "
                               f"classification is read against it")
        for row in log.by_type(LESSON_EVENT):
            if self_classified(row) is not None:
                continue
            out[row["event_id"]] = (product, row)
    return out


def load(repo_root, *, path=None, rows=None) -> dict:
    """Load and validate the classification. Refuses rather than coerces.

    `rows` (event_id -> (product, row)) defaults to every lesson_retained
    row of the products the file names.
    """
    repo_root = Path(repo_root)
    path = Path(path) if path else repo_root / CLASSIFICATION_PATH
    if not path.is_file():
        raise OverlayError(f"{path} is missing")
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("schema") != SCHEMA:
        raise OverlayError(f"{path} is not {SCHEMA}")
    entries = doc.get("lessons")
    if not isinstance(entries, list):
        raise OverlayError(f"{path}: lessons must be a list")
    if rows is None:
        rows = historical_rows(repo_root, doc.get("products") or [])
    vocab = doc.get("vocabulary") or {}
    regions = set(vocab.get("regions") or []) | {ANY}
    stages = set(vocab.get("stages") or []) | {ANY}
    by_id, problems = {}, []
    for entry in entries:
        eid = entry.get("event_id")
        if eid in by_id:
            problems.append(f"{eid}: duplicate event_id")
            continue
        if eid not in rows:
            problems.append(f"{eid}: not a lesson_retained row of "
                            f"{sorted(doc.get('products') or [])}")
            continue
        product, row = rows[eid]
        problems.extend(_entry_problems(entry, product, row, regions,
                                        stages, repo_root))
        by_id[eid] = entry
    if problems:
        raise OverlayError(f"{path}: {len(problems)} problem(s): "
                           + "; ".join(problems))
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
            "products": list(doc.get("products") or []),
            "by_id": by_id, "rows": rows}


def _entry_problems(entry, product, row, regions, stages, repo_root) -> list:
    eid = entry.get("event_id")
    out = []
    missing = [k for k in ENTRY_FIELDS if k not in entry]
    if missing:
        return [f"{eid}: missing {missing}"]
    if entry["product"] != product or entry["seq"] != row.get("seq"):
        out.append(f"{eid}: product/seq {entry['product']}/{entry['seq']} "
                   f"!= row {product}/{row.get('seq')}")
    links = entry["links"] or {}
    if (links.get("event_id") != eid or links.get("product") != product
            or links.get("seq") != row.get("seq")):
        out.append(f"{eid}: links do not point at the original event")
    kind, conf = entry["kind"], entry["confidence"]
    if kind not in KINDS:
        out.append(f"{eid}: kind {kind!r}")
    if conf not in CONFIDENCES:
        out.append(f"{eid}: confidence {conf!r}")
    if conf == AMBIGUOUS and kind != UNCLASSIFIED:
        out.append(f"{eid}: an ambiguous lesson must be {UNCLASSIFIED} "
                   f"(it stays local), not {kind!r}")
    if entry["classified_by"] != "lead":
        out.append(f"{eid}: classified_by must be 'lead'")
    principle = entry["reusable_principle"]
    if kind in CROSSING_KINDS:
        if not (isinstance(principle, str) and principle.strip()):
            out.append(f"{eid}: a {kind} lesson needs a reusable_principle")
        else:
            leaks = leaks_specifics(principle, row, product=product,
                                    repo_root=repo_root)
            if leaks:
                out.append(f"{eid}: principle leaks its row's specifics "
                           f"{leaks}")
    elif principle is not None:
        out.append(f"{eid}: a {kind} lesson carries no reusable_principle")
    if not isinstance(entry["specifics_retained_locally"], list):
        out.append(f"{eid}: specifics_retained_locally must be a list")
    applies = entry["applies_to"] or {}
    for key, allowed in (("regions", regions), ("stages", stages)):
        values = applies.get(key)
        if not values or not isinstance(values, list):
            out.append(f"{eid}: applies_to.{key} is empty")
        elif set(values) - allowed:
            out.append(f"{eid}: applies_to.{key} {sorted(set(values) - allowed)} "
                       f"not in the vocabulary")
    return out


# --- the read view ---------------------------------------------------

_DEFAULT = {}


def _default(repo_root=None):
    root = Path(repo_root) if repo_root else Path(__file__).resolve().parents[2]
    key = str(root)
    if key not in _DEFAULT:
        _DEFAULT[key] = load(root)
    return _DEFAULT[key]


def classification_for(event_id, overlay=None, *, repo_root=None):
    """The Lead's entry for one historical lesson, or None (stays local)."""
    overlay = overlay or _default(repo_root)
    return overlay["by_id"].get(event_id)


def general_rows(overlay, rows) -> list:
    """(row, principle) for rows whose classification may cross avatars.

    Only kind general|mixed with confidence clear. The principle, never
    the row's own rule text, is what another avatar reads; the row is
    returned as the link back to its evidence.
    """
    out = []
    for row in rows:
        entry = overlay["by_id"].get(row.get("event_id"))
        if not entry:
            entry = self_classified(row)
            # a row's own principle is held to the overlay's leak rule
            if entry and (not entry["reusable_principle"]
                          or leaks_specifics(entry["reusable_principle"], row)):
                entry = None
        if not entry:
            continue
        if entry["kind"] in CROSSING_KINDS and entry["confidence"] == CLEAR:
            out.append((row, entry["reusable_principle"]))
    return out


def coverage_report(rows, overlay=None, *, repo_root=None) -> dict:
    """Which lesson rows have no entry, or an entry that keeps them local."""
    overlay = overlay or _default(repo_root)
    missing, unclassified, counts = [], [], {k: 0 for k in KINDS}
    self_rows = []
    for row in rows:
        if row.get("event_type", LESSON_EVENT) != LESSON_EVENT:
            continue
        eid = row.get("event_id")
        entry = overlay["by_id"].get(eid)
        if entry is None:
            sc = self_classified(row)
            if sc is not None:
                counts[sc["kind"]] += 1
                self_rows.append({"event_id": eid, "seq": row.get("seq"), "kind": sc["kind"]})
                continue
            missing.append({"event_id": eid, "seq": row.get("seq")})
            continue
        counts[entry["kind"]] += 1
        if entry["kind"] == UNCLASSIFIED:
            unclassified.append({"event_id": eid, "seq": row.get("seq")})
    return {"schema": SCHEMA, "rows": len(rows), "counts": counts,
            "missing": missing, "unclassified": unclassified,
            "self_classified": self_rows,
            "local_by_default": (
                "a missing or unclassified lesson never crosses to another "
                "avatar; it stays with its original product")}
