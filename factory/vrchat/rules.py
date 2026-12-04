"""The official VRChat rules as a versioned, hashed, CITED artifact.

WHY THIS EXISTS. Right now the published VRChat limits live in this
repo as folklore: `factory/motion/gates.py` carries a bare `10000`,
`docs/architecture.md` says "Poor (20k)", `docs/LB-QUEST1-ANDROID.md`
prints a whole ladder, and `docs/afgen/LB-VR1-PRERIG-AUDIT.md` reasons
against "Quest Poor is 20,000 triangles". Four places, no citation
anywhere, and no way for a release certificate to say WHICH published
rules it was issued against. "We were compliant" is therefore
unfalsifiable, and the day VRChat changes a number nothing in this tree
goes red.

WHAT CHANGES. A snapshot is an authored file under `contracts/vrchat/`
carrying, per rule, the value AND its citation: the page, the page's
own last-updated date, when a human retrieved it, the words that
support the value, and how much that citation is worth. The snapshot
is hashed with `factory.motion.contracts.digest` -- the SAME canonical
JSON a motion certificate already binds to -- so a certificate embeds
`{id, version, sha256}` and re-reading an old certificate means
re-reading the rules it was actually issued against. Edit one
character of the snapshot and every certificate that cited it is
provably stale, by comparison rather than by memory.

WHY THE DIGEST IS IMPORTED AND NOT WRITTEN AGAIN. This repo already
carries fifteen canonical-JSON implementations and they do not all
agree on `ensure_ascii`, on separators, or on float handling. A
sixteenth would not be a hash, it would be a second opinion. So this
module imports `contracts.digest` and adds nothing to it.

WHY THE VALUES ARE NOT IN THIS FILE. A rule is a CITATION, not a
generated artifact, so the data is authored and reviewed under
`contracts/` and this module only validates and binds it. A constant
here would be exactly the folklore this replaces, one indirection
further away from the page it came from.

WHAT THIS MODULE DOES NOT DO. It does not check that a
`verbatim_quote` actually supports its `value`. That is a reading
comprehension task and pretending to automate it would manufacture
confidence rather than measure it -- so `quote_review()` puts the pair
side by side for a human and CLAIMS NOTHING. It also never fetches:
the value on disk is the value, and a stale citation is caught by the
staleness comparison, not by a network call this module is not allowed
to make.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from factory.motion.contracts import (
    ContractError, canonical_json, digest, validate_against,
)

#: The `schema` value an authored snapshot declares.
SNAPSHOT_SCHEMA = "af-vrchat-rules/1"

#: The JSON Schema file, when the Lead has landed one. Its ABSENCE is
#: reported rather than fatal: this module's own semantic pass is the
#: floor, and the schema is an additional gate that switches itself on
#: the moment the file appears -- no code change, no flag.
SNAPSHOT_SCHEMA_FILE = "af-vrchat-rules-1.schema.json"

#: Where authored snapshots live. Committed, reviewed, IMMUTABLE: a
#: rules change is a new dated file, never an edit to an old one,
#: because an edited snapshot silently re-points every certificate that
#: cited it.
RULES_DIR = Path("contracts") / "vrchat"

#: `rules-YYYY-MM-DD`, with an optional `-suffix` for a second reading
#: taken the same day. The date is in the identity because the identity
#: of a citation is WHEN IT WAS TAKEN -- but the suffix is why `latest`
#: has to refuse a tie rather than assume the date is unique.
SNAPSHOT_ID_RE = re.compile(
    r"^rules-(\d{4})-(\d{2})-(\d{2})(?:-[a-z0-9][a-z0-9-]*)?$")

RULE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,78}$")

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UTC_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")

#: How much a row's citation is worth.
#:
#:   OFFICIAL    read on a VRChat-published page, quoted verbatim.
#:   DERIVED     computed from OFFICIAL rows; the derivation is stated.
#:   COMMUNITY   widely held, not published by VRChat.
#:   UNVERIFIED  written down, citation NOT confirmed. Readable, never
#:               citable.
#:   ENGINEERING_POLICY
#:               THIS PROJECT'S OWN product target. Not a VRChat rule at
#:               all, and never reportable as a published limit.
CONFIDENCE = ("OFFICIAL", "DERIVED", "COMMUNITY", "UNVERIFIED",
              "ENGINEERING_POLICY")

#: The only confidence a certificate may cite. DERIVED is deliberately
#: excluded: a derivation is this repo's reasoning about VRChat's
#: words, and a compliance claim must rest on the words.
#: ENGINEERING_POLICY is excluded for a stronger reason -- it is not
#: VRChat's claim in any form, it is ours.
CITABLE = ("OFFICIAL",)

#: The three classes the factory must keep apart, and the reason this
#: enum grew. An OFFICIAL fact ("Mobile Medium is 15,000 triangles"), a
#: DERIVED conclusion ("15,000 is the most a default mobile viewer will
#: render"), and an ENGINEERING_POLICY target ("we ship Quest avatars at
#: Good, <= 10,000") are three different kinds of statement. Reporting
#: any of the last two as a published VRChat limit is a lie about what
#: VRChat requires, and reporting the first as our target is a lie about
#: what we build to.
QUOTE_OPTIONAL = ("UNVERIFIED", "DERIVED", "ENGINEERING_POLICY")

#: How a row's `value` is shaped.
#:
#:   scalar  a single string, number or boolean. The rule is a FACT.
#:   bound   {"max": number|null, "unbounded": bool, "unit": str}.
#:           The rule is a BUDGET.
VALUE_KINDS = ("scalar", "bound")
DEFAULT_VALUE_KIND = "scalar"
BOUND_KEYS = ("max", "unbounded", "unit")

#: VRChat's own word for the top rank is "unbounded" -- "Since this rank
#: is unbounded, it is very possible that your performance is suffering
#: as a result of this avatar being visible." The CONCEPT is real and
#: must be representable. Putting that word in as the VALUE of a numeric
#: threshold is what must not happen: a consumer computing a triangle
#: budget would get an int for four ranks and a str for the fifth, out
#: of the same field, with nothing declaring the difference. Refused by
#: name, with the typed form in the message.
_UNBOUNDED_WORD = "unbounded"

REQUIRED_ROW_KEYS = (
    "rule_id", "value", "source_url", "doc_last_updated",
    "retrieved_utc", "verbatim_quote", "confidence",
)

REQUIRED_TOP_KEYS = ("schema", "snapshot_id", "version", "rules")


class RulesError(ContractError):
    """A rules snapshot that cannot be trusted. Carries `problems` so
    every violation is reported at once -- the same all-errors-at-once
    discipline `factory validate` and `motion.contracts` already use.
    A loader that stopped at the first fault would hand a human one
    error per round trip, and a snapshot has dozens of rows."""


@dataclass(frozen=True)
class Rule:
    """A value WITH the citation behind it.

    Deliberately not a number. `int(rule)` and `rule + 1` do not work,
    and that is the design: the bare `10000` in
    `factory/motion/gates.py` is unfalsifiable precisely because it is
    a number with nothing attached. A caller that wants the triangle
    budget gets the URL and the retrieval date with it, or it does not
    get the budget.
    """
    rule_id: str
    value: Any
    source_url: str
    doc_last_updated: str
    retrieved_utc: str
    verbatim_quote: str | None
    confidence: str
    snapshot_id: str
    snapshot_sha256: str
    note: str | None = None

    @property
    def citable(self) -> bool:
        return self.confidence in CITABLE

    @property
    def is_bound(self) -> bool:
        """True when `value` is a budget rather than a fact."""
        return isinstance(self.value, dict) and "unbounded" in self.value

    @property
    def unbounded(self) -> bool:
        """The BOOLEAN a consumer branches on. Never a string.

        Raises on a scalar rule rather than answering False, because
        "this fact has no ceiling" is not a meaningful thing to ask
        about a Unity version, and silently answering would hide the
        caller's mistake.
        """
        if not self.is_bound:
            raise RulesError(
                f"{self.rule_id} is not a bound; it carries a "
                f"{type(self.value).__name__} and has no ceiling to ask "
                f"about", None)
        return bool(self.value["unbounded"])

    @property
    def maximum(self):
        """The inclusive ceiling as a number, or None when unbounded."""
        if not self.is_bound:
            raise RulesError(
                f"{self.rule_id} is not a bound; read .value instead",
                None)
        return self.value["max"]

    def provenance(self) -> dict[str, Any]:
        """Everything except the value: what a report prints under a
        number so a reader can go and check it."""
        return {
            "rule_id": self.rule_id,
            "source_url": self.source_url,
            "doc_last_updated": self.doc_last_updated,
            "retrieved_utc": self.retrieved_utc,
            "verbatim_quote": self.verbatim_quote,
            "confidence": self.confidence,
            "snapshot_id": self.snapshot_id,
            "snapshot_sha256": self.snapshot_sha256,
        }


class RulesSnapshot:
    """One dated, hashed set of published VRChat rules."""

    def __init__(self, data: dict, path=None, schema_checked: bool = False):
        self.data = data
        self.path = str(path) if path else None
        self.digest = digest(data)
        #: False means this module's semantic pass ran and the JSON
        #: Schema did not, because the Lead has not landed the file
        #: yet. A report says which it got rather than implying both.
        self.schema_checked = bool(schema_checked)

    @property
    def snapshot_id(self) -> str:
        return self.data["snapshot_id"]

    @property
    def version(self) -> str:
        return self.data["version"]

    @property
    def date(self) -> str:
        """`YYYY-MM-DD`, taken from the id -- one source, not two."""
        match = SNAPSHOT_ID_RE.match(self.snapshot_id)
        return "-".join(match.group(1, 2, 3)) if match else ""

    @property
    def rows(self) -> tuple:
        return tuple(self.data.get("rules") or ())

    def rule_ids(self) -> tuple:
        return tuple(row["rule_id"] for row in self.rows)

    def __repr__(self) -> str:                    # pragma: no cover
        return (f"<RulesSnapshot {self.snapshot_id} "
                f"{len(self.rows)} rules {self.digest[:8]}>")


# -- loading ----------------------------------------------------------

def _load_json(path: Path):
    import json
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise RulesError(f"cannot read {path}: {exc}", path) from exc
    except ValueError as exc:
        raise RulesError(f"{path} is not JSON: {exc}", path) from exc


def snapshot_path(snapshot_id: str, repo_root) -> Path:
    return Path(repo_root) / RULES_DIR / f"{snapshot_id}.json"


def check_snapshot(data: Any, snapshot_id: str | None = None) -> list:
    """Every semantic violation in the document, at once.

    Pure: no filesystem, no schema file, no network. `[]` is the only
    pass. Split out from `load_snapshot` so a test can drive one broken
    row without writing a file, and so each rule below can be shown
    FIRING rather than merely not-complaining.
    """
    problems: list[str] = []
    if not isinstance(data, dict):
        return ["the snapshot must be a JSON object"]

    for key in REQUIRED_TOP_KEYS:
        if key not in data:
            problems.append(f"<root>: missing required key: {key}")

    schema_value = data.get("schema")
    if "schema" in data and schema_value != SNAPSHOT_SCHEMA:
        problems.append(
            f"<root>/schema: declares {schema_value!r}, expected "
            f"{SNAPSHOT_SCHEMA!r}")

    declared_id = data.get("snapshot_id")
    if "snapshot_id" in data:
        if not isinstance(declared_id, str) or \
                not SNAPSHOT_ID_RE.match(declared_id):
            problems.append(
                f"<root>/snapshot_id: {declared_id!r} is not "
                f"rules-YYYY-MM-DD[-suffix]; a citation's identity is "
                f"the date it was taken")
        elif snapshot_id is not None and declared_id != snapshot_id:
            problems.append(
                f"<root>/snapshot_id: declares {declared_id!r} but the "
                f"file is {snapshot_id!r}; a snapshot that does not "
                f"know its own name cannot be cited")

    rows = data.get("rules")
    if "rules" in data:
        if not isinstance(rows, list) or not rows:
            problems.append(
                "<root>/rules: must be a non-empty array; an empty "
                "snapshot would bind a certificate to nothing while "
                "looking exactly like one that bound it to something")
            rows = []
    else:
        rows = []

    seen: dict[str, int] = {}
    for i, row in enumerate(rows):
        where = f"rules/{i}"
        if not isinstance(row, dict):
            problems.append(f"{where}: each rule must be an object")
            continue
        for key in REQUIRED_ROW_KEYS:
            if key not in row:
                problems.append(f"{where}: missing required key: {key}")

        rule_id = row.get("rule_id")
        if "rule_id" in row:
            if not isinstance(rule_id, str) or not RULE_ID_RE.match(rule_id):
                problems.append(
                    f"{where}/rule_id: {rule_id!r} is not a rule id "
                    f"({RULE_ID_RE.pattern})")
            elif rule_id in seen:
                problems.append(
                    f"{where}/rule_id: {rule_id!r} is already defined at "
                    f"rules/{seen[rule_id]}; a duplicate id means "
                    f"`rule()` silently answers with whichever row won")
            else:
                seen[rule_id] = i

        if "value" in row and row["value"] is None:
            problems.append(
                f"{where}/value: is null; a rule with no value is a "
                f"note, and a note must not be readable as a limit")

        problems.extend(_check_value_shape(where, row))

        url = row.get("source_url")
        if "source_url" in row and (
                not isinstance(url, str)
                or not url.startswith(("http://", "https://"))):
            problems.append(
                f"{where}/source_url: {url!r} is not an http(s) URL; a "
                f"citation a reader cannot open is not a citation")

        updated = row.get("doc_last_updated")
        if "doc_last_updated" in row and (
                not isinstance(updated, str) or not _DATE_RE.match(updated)):
            problems.append(
                f"{where}/doc_last_updated: {updated!r} is not "
                f"YYYY-MM-DD")
            updated = None

        retrieved = row.get("retrieved_utc")
        if "retrieved_utc" in row and (
                not isinstance(retrieved, str)
                or not _UTC_RE.match(retrieved)):
            problems.append(
                f"{where}/retrieved_utc: {retrieved!r} is not an ISO-8601 "
                f"UTC instant ending in Z")
            retrieved = None

        # A page cannot have been last updated AFTER the moment a human
        # read it. Either the retrieval date is wrong or -- the case
        # that matters -- the page changed since and the row is stale.
        # Both are refusals, and neither is visible without this check.
        if isinstance(updated, str) and isinstance(retrieved, str) \
                and _DATE_RE.match(updated) and _UTC_RE.match(retrieved):
            if updated > retrieved[:10]:
                problems.append(
                    f"{where}: doc_last_updated {updated} is AFTER "
                    f"retrieved_utc {retrieved}; the page changed after "
                    f"it was read, so this row cites words that may no "
                    f"longer be on it")

        confidence = row.get("confidence")
        if "confidence" in row and confidence not in CONFIDENCE:
            problems.append(
                f"{where}/confidence: {confidence!r} is not one of "
                f"{list(CONFIDENCE)}")

        # THE FAIL-CLOSED RULE. A quote is what makes a row citable, so
        # a missing quote may not sit under a confidence that claims
        # somebody read it. `null` is legal ONLY under UNVERIFIED --
        # which is exactly the label that keeps the row out of
        # `official_only()`.
        if "verbatim_quote" in row:
            quote = row["verbatim_quote"]
            if quote is None:
                if confidence not in QUOTE_OPTIONAL:
                    problems.append(
                        f"{where}/verbatim_quote: is null under "
                        f"confidence {confidence!r}; only "
                        f"{', '.join(QUOTE_OPTIONAL)} may omit the "
                        f"quote, because the quote is the whole "
                        f"difference between a citation and a number "
                        f"somebody remembered")
            elif not isinstance(quote, str) or not quote.strip():
                problems.append(
                    f"{where}/verbatim_quote: must be a non-empty "
                    f"string or null")

        problems.extend(_check_class_obligations(where, row, confidence))

    problems.extend(_check_derivations(rows))
    problems.extend(_check_family_value_kinds(rows))
    return problems


def _value_kind(row: dict) -> str:
    """A row's declared kind, defaulting to `scalar`.

    Optional rather than required so that the 26-row candidate written
    before this contract existed still loads. A row whose `value` is an
    object must declare `bound` explicitly -- silence is only allowed
    to mean the simple case.
    """
    return row.get("value_kind", DEFAULT_VALUE_KIND)


def _check_value_shape(where: str, row: dict) -> list:
    """`value` matches `value_kind`, and no threshold is a word.

    THE CONSUMER RULE: a caller must never receive a surprise
    numeric/string union out of the same field. It gets that guarantee
    from a DECLARED kind that is checked, not from guessing at the JSON
    type it happens to find.
    """
    problems: list[str] = []
    if "value" not in row:
        return problems

    kind = _value_kind(row)
    if kind not in VALUE_KINDS:
        problems.append(
            f"{where}/value_kind: {kind!r} is not one of "
            f"{list(VALUE_KINDS)}")
        return problems

    value = row["value"]

    if isinstance(value, str) and value.strip().lower() == _UNBOUNDED_WORD:
        problems.append(
            f"{where}/value: is the string {value!r}. A threshold may "
            f"not be a word: a consumer doing arithmetic on this field "
            f"would get a number for every other rank and a string for "
            f"this one. Use the typed form instead -- "
            f'"value_kind": "bound", '
            f'"value": {{"max": null, "unbounded": true, "unit": ...}}')
        return problems

    if kind == "bound":
        if not isinstance(value, dict):
            problems.append(
                f"{where}/value: declares value_kind 'bound' but is "
                f"{type(value).__name__}; a bound is "
                f"{{max, unbounded, unit}}")
            return problems
        for key in BOUND_KEYS:
            if key not in value:
                problems.append(f"{where}/value: bound is missing {key!r}")
        unbounded = value.get("unbounded")
        maximum = value.get("max")
        if "unbounded" in value and not isinstance(unbounded, bool):
            problems.append(
                f"{where}/value/unbounded: {unbounded!r} is not a "
                f"boolean; this is the field a consumer branches on")
        if "max" in value and maximum is not None and (
                isinstance(maximum, bool) or
                not isinstance(maximum, (int, float))):
            problems.append(
                f"{where}/value/max: {maximum!r} is not a number or null")
        if isinstance(unbounded, bool):
            if unbounded and maximum is not None:
                problems.append(
                    f"{where}/value: unbounded is true but max is "
                    f"{maximum!r}; a rank with no ceiling has no maximum")
            if not unbounded and maximum is None:
                problems.append(
                    f"{where}/value: unbounded is false but max is null; "
                    f"a bounded rank must say what its ceiling is")
        unit = value.get("unit")
        if "unit" in value and (not isinstance(unit, str) or not unit.strip()):
            problems.append(
                f"{where}/value/unit: must be a non-empty string; a "
                f"budget whose unit is unstated is two budgets")
    elif isinstance(value, dict):
        problems.append(
            f"{where}/value: is an object but value_kind is {kind!r}; an "
            f"object value must declare 'bound' so a consumer knows to "
            f"read .max and .unbounded rather than the value itself")
    return problems


def _check_class_obligations(where: str, row: dict, confidence) -> list:
    """What each confidence class owes beyond a value.

    A class is only worth having if belonging to it costs something. An
    ENGINEERING_POLICY row that did not have to name its owner and its
    reasoning would be indistinguishable, in a report, from a published
    limit -- which is the exact confusion these classes exist to end.
    """
    problems: list[str] = []
    if confidence == "ENGINEERING_POLICY":
        for key in ("policy_owner", "policy_rationale"):
            if not str(row.get(key) or "").strip():
                problems.append(
                    f"{where}/{key}: an ENGINEERING_POLICY row must name "
                    f"{key}; it is this project's decision, not VRChat's "
                    f"rule, and a target with no owner and no reason "
                    f"reads exactly like a published limit")
        if row.get("verbatim_quote"):
            problems.append(
                f"{where}/verbatim_quote: an ENGINEERING_POLICY row "
                f"carries a quote, but VRChat did not publish this "
                f"target -- we chose it. A quote here would attribute "
                f"our decision to them")
    if confidence == "DERIVED":
        if not str(row.get("derivation") or "").strip():
            problems.append(
                f"{where}/derivation: a DERIVED row must state the "
                f"derivation in words; otherwise it is a number with no "
                f"published source and no stated reasoning, which is "
                f"the very thing this snapshot replaces")
    return problems


def _check_derivations(rows) -> list:
    """A DERIVED row names the OFFICIAL rows it was computed from, and
    they must exist and actually be OFFICIAL.

    Without this, `derived_from` is decoration. With it, deleting or
    downgrading a cited row breaks the conclusion that rests on it --
    which is what makes the derivation falsifiable.
    """
    problems: list[str] = []
    by_id = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("rule_id"), str):
            by_id.setdefault(row["rule_id"], row)

    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.get("confidence") != "DERIVED":
            continue
        where = f"rules/{i}"
        sources = row.get("derived_from")
        if not isinstance(sources, list) or not sources:
            problems.append(
                f"{where}/derived_from: a DERIVED row must name the "
                f"rule_ids it was computed from, as a non-empty array")
            continue
        for name in sources:
            source = by_id.get(name)
            if source is None:
                problems.append(
                    f"{where}/derived_from: names {name!r}, which is not "
                    f"a rule in this snapshot")
            elif source.get("confidence") != "OFFICIAL":
                problems.append(
                    f"{where}/derived_from: names {name!r}, whose "
                    f"confidence is {source.get('confidence')!r}; a "
                    f"conclusion may only be derived from OFFICIAL rows, "
                    f"or it is a guess resting on a guess")
    return problems


def _check_family_value_kinds(rows) -> list:
    """Every rule in one family shares one value_kind and one unit.

    A family is the rule_id up to its last dot: `mobile.triangles` for
    `mobile.triangles.good`. This is the check that actually protects a
    consumer -- iterating a ladder and getting four bounds and one
    scalar is the union the typed value was introduced to prevent, and
    it cannot be caught one row at a time.
    """
    problems: list[str] = []
    families: dict[str, list[tuple[int, dict]]] = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        rule_id = row.get("rule_id")
        if not isinstance(rule_id, str) or "." not in rule_id:
            continue
        families.setdefault(rule_id.rsplit(".", 1)[0], []).append((i, row))

    for family, members in sorted(families.items()):
        kinds = {_value_kind(row) for _, row in members}
        if len(kinds) > 1:
            problems.append(
                f"rules: family {family!r} mixes value_kinds "
                f"{sorted(kinds)}; every rule in one family must be read "
                f"the same way or a consumer iterating the family gets a "
                f"different shape per row")
            continue
        if kinds != {"bound"}:
            continue
        units = {row["value"].get("unit")
                 for _, row in members
                 if isinstance(row.get("value"), dict)}
        if len(units) > 1:
            problems.append(
                f"rules: family {family!r} mixes units {sorted(
                    str(u) for u in units)}; a ladder measured in two "
                f"units is two ladders")
    return problems


def load_snapshot(snapshot_id: str, repo_root) -> RulesSnapshot:
    """Read, validate and hash one authored snapshot.

    Reports EVERY violation at once. Runs the JSON Schema too when the
    Lead has landed `schema/af-vrchat-rules-1.schema.json`, and records
    on the snapshot which checks actually ran -- so a report can say
    "semantic pass only" instead of implying a validation that did not
    happen.
    """
    path = snapshot_path(snapshot_id, repo_root)
    if not path.is_file():
        raise RulesError(
            f"no rules snapshot {snapshot_id!r} at {path}; snapshots "
            f"are authored under {RULES_DIR.as_posix()}/ and are never "
            f"generated", path)
    data = _load_json(path)

    problems = check_snapshot(data, snapshot_id)

    schema_checked = False
    schema_file = Path(repo_root) / "schema" / SNAPSHOT_SCHEMA_FILE
    if schema_file.is_file():
        try:
            validate_against(data, SNAPSHOT_SCHEMA_FILE, repo_root, path)
            schema_checked = True
        except ContractError as exc:
            problems.extend(exc.problems or [str(exc)])

    if problems:
        raise RulesError(
            f"{path} is not a valid {SNAPSHOT_SCHEMA} snapshot",
            path, problems)
    return RulesSnapshot(data, path=path, schema_checked=schema_checked)


def available(repo_root) -> tuple:
    """Every snapshot id on disk, oldest first. Empty is legitimate and
    means no rules have been cited yet -- which callers must read as
    "cannot certify", never as "no limits"."""
    directory = Path(repo_root) / RULES_DIR
    if not directory.is_dir():
        return ()
    ids = [p.stem for p in directory.glob("*.json")
           if SNAPSHOT_ID_RE.match(p.stem)]
    return tuple(sorted(ids))


def latest(repo_root) -> RulesSnapshot:
    """The newest snapshot by date.

    REFUSES two snapshots claiming the same date. Two files dated the
    same day have no defined order, so "the latest rules" would depend
    on filesystem listing order -- and a compliance question whose
    answer depends on listing order has no answer.
    """
    ids = available(repo_root)
    if not ids:
        raise RulesError(
            f"no rules snapshot under "
            f"{(Path(repo_root) / RULES_DIR).as_posix()}; nothing can "
            f"cite the published rules until one is authored")
    by_date: dict[str, list] = {}
    for snapshot_id in ids:
        match = SNAPSHOT_ID_RE.match(snapshot_id)
        by_date.setdefault("-".join(match.group(1, 2, 3)),
                           []).append(snapshot_id)
    clashes = {d: v for d, v in by_date.items() if len(v) > 1}
    if clashes:
        raise RulesError(
            "two rules snapshots claim the same date, so 'the latest "
            "rules' has no defined answer",
            None,
            [f"{date}: {sorted(names)}" for date, names in
             sorted(clashes.items())])
    newest = max(by_date)
    return load_snapshot(by_date[newest][0], repo_root)


# -- reading ----------------------------------------------------------

def _row_to_rule(row: dict, snapshot: RulesSnapshot) -> Rule:
    return Rule(
        rule_id=row["rule_id"],
        value=row["value"],
        source_url=row["source_url"],
        doc_last_updated=row["doc_last_updated"],
        retrieved_utc=row["retrieved_utc"],
        verbatim_quote=row["verbatim_quote"],
        confidence=row["confidence"],
        snapshot_id=snapshot.snapshot_id,
        snapshot_sha256=snapshot.digest,
        note=row.get("note"),
    )


def rule(snapshot: RulesSnapshot, rule_id: str) -> Rule:
    """One rule, value AND provenance. Never a bare number.

    Raises rather than returning a default: a missing rule that read as
    zero, or as None, would be a limit nobody set being enforced as a
    limit somebody set.
    """
    for row in snapshot.rows:
        if row.get("rule_id") == rule_id:
            return _row_to_rule(row, snapshot)
    raise RulesError(
        f"{snapshot.snapshot_id} defines no rule {rule_id!r}; it "
        f"defines {list(snapshot.rule_ids())}", snapshot.path)


def rules(snapshot: RulesSnapshot) -> tuple:
    """Every rule, in file order, each with its provenance."""
    return tuple(_row_to_rule(row, snapshot) for row in snapshot.rows)


def official_only(snapshot: RulesSnapshot) -> tuple:
    """The rules a certificate may cite: quoted from a VRChat page."""
    return tuple(r for r in rules(snapshot) if r.citable)


def unverified(snapshot: RulesSnapshot) -> tuple:
    """The rules that are written down but NOT confirmed.

    Readable on purpose -- a value nobody has re-checked is still
    better than a value nobody wrote down -- but flagged, so it can
    never be quietly counted as compliance evidence.
    """
    return tuple(r for r in rules(snapshot) if r.confidence == "UNVERIFIED")


def by_confidence(snapshot: RulesSnapshot) -> dict:
    """`{confidence: [rule_id, ...]}` over every declared class, so a
    class with no rules shows as an empty list rather than vanishing
    from the report."""
    out = {name: [] for name in CONFIDENCE}
    for r in rules(snapshot):
        out[r.confidence].append(r.rule_id)
    return out


def quote_review(snapshot: RulesSnapshot) -> tuple:
    """Value and quote side by side, FOR A HUMAN.

    This checks nothing and must not be described as a check. Whether
    "Medium: 15,000 triangles" supports `value: 15000` is reading, and
    a regex that pretended to decide it would turn an unread citation
    into a green one -- the precise failure mode this whole snapshot
    exists to remove.
    """
    return tuple({
        "rule_id": r.rule_id,
        "value": r.value,
        "verbatim_quote": r.verbatim_quote,
        "source_url": r.source_url,
        "confidence": r.confidence,
        "human_must_read": True,
    } for r in rules(snapshot))


# -- binding ----------------------------------------------------------

def binding(snapshot: RulesSnapshot) -> dict:
    """What a certificate records so it can be re-read later.

    Same shape `factory.motion.contracts.binding` already produces for
    the anatomy and motion contracts, so a certificate gains a third
    entry rather than a third convention.
    """
    return {
        "id": snapshot.snapshot_id,
        "version": snapshot.version,
        "sha256": snapshot.digest,
        "path": snapshot.path,
    }


def certificate_block(snapshot: RulesSnapshot) -> dict:
    """The binding plus the counts that make it readable at a glance.

    `official` is the number that matters: a snapshot with zero
    OFFICIAL rows binds a certificate to a document that cites nothing,
    and that must be visible in the block itself rather than only to
    someone who opens the file.
    """
    official = official_only(snapshot)
    unconfirmed = unverified(snapshot)
    return {
        "vrchat_rules": binding(snapshot),
        "snapshot_date": snapshot.date,
        "rule_count": len(snapshot.rows),
        "official_count": len(official),
        "unverified_count": len(unconfirmed),
        "official_only": [r.rule_id for r in official],
        "unverified": [r.rule_id for r in unconfirmed],
        "by_confidence": by_confidence(snapshot),
        "schema_checked": snapshot.schema_checked,
        "citable": bool(official),
    }


def staleness(cited: dict, current: RulesSnapshot) -> dict:
    """Is a certificate's cited snapshot still the current one?

    THIS IS THE POINT OF THE HASH. A certificate that recorded only an
    id would still look right after the file it named was edited. Here
    a differing sha256 under the SAME id is reported separately and
    loudly, because that is not a rules change -- that is an
    immutability violation, and it means an old certificate's cited
    text no longer exists anywhere.
    """
    cited_id = (cited or {}).get("id")
    cited_sha = (cited or {}).get("sha256")
    same_id = cited_id == current.snapshot_id
    same_sha = cited_sha == current.digest
    if same_id and same_sha:
        verdict, reason = "CURRENT", "cites the current snapshot"
    elif same_id and not same_sha:
        verdict, reason = (
            "MUTATED",
            f"cites {cited_id} at sha256 {cited_sha} but that id now "
            f"hashes to {current.digest}; a snapshot was EDITED in "
            f"place, which it never may be -- a rules change is a new "
            f"dated file")
    else:
        verdict, reason = (
            "STALE",
            f"cites {cited_id}, and the current snapshot is "
            f"{current.snapshot_id}")
    return {
        "verdict": verdict,
        "reason": reason,
        "cited": {"id": cited_id, "sha256": cited_sha},
        "current": {"id": current.snapshot_id, "sha256": current.digest},
    }


__all__ = [
    "CITABLE", "CONFIDENCE", "REQUIRED_ROW_KEYS", "RULES_DIR",
    "RulesError", "Rule", "RulesSnapshot",
    "SNAPSHOT_ID_RE", "SNAPSHOT_SCHEMA", "SNAPSHOT_SCHEMA_FILE",
    "available", "binding", "by_confidence", "canonical_json",
    "certificate_block", "check_snapshot", "digest", "latest",
    "load_snapshot", "official_only", "quote_review", "rule", "rules",
    "snapshot_path", "staleness", "unverified",
]
