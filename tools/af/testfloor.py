"""The build-mode test floor, made machine-checkable.

Lane ``z14-test-floor``.

WHY THIS EXISTS. The build-mode floor of this repository is a list of
tests that are red on purpose, or red by construction, or red because
something upstream is stale. Every lane brief says "account for
failures BY NAME", and every integration gate means a human reading a
forty-item list and deciding, from memory, whether item forty-one is
new. That is the exact condition under which a genuine regression is
absorbed into the noise. It nearly happened once already: a repo-wide
guard went red because a lane added a data file whose note cited the
guard's own vendor-named path, and it was caught only because somebody
happened to widen the gate's scope by hand.

So the floor stops being a paragraph and becomes data. This module
reads a pytest run and the committed floor and prints exactly three
numbers:

    EXPECTED_AND_PRESENT       a floor entry that is still red
    EXPECTED_AND_NOW_PASSING   a floor entry that ran and passed
    UNEXPECTED                 a red that the floor does not name

The third is the whole point, and it is the exit code.

WHAT THIS MODULE WILL NOT DO. It never edits, skips, xfails or marks a
test. A red that is inconvenient stays red and gets classified. The
floor is a *description* of the failures, and describing a failure is
not forgiving it -- every entry carries a classification and a reason,
and a ``FIXABLE`` entry is an admission of debt, not a waiver.

TWO FALSE-GREEN VECTORS THIS GUARDS. A run that collapses -- collection
interrupted, wrong working directory, a plugin that died -- produces
FEW observations and therefore few unexpected reds, which is the most
flattering possible shape for a broken run. So a run whose observed
test count falls below the floor's recorded ``min_observed_tests`` is
REFUSED (exit 2), never reported as clean. And an ``--environment`` the
floor does not describe is refused rather than silently matching
nothing.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

SCHEMA_VERSION = "af-test-floor-0.1.0"

#: The only classifications a floor entry may carry. A guess is not one
#: of them -- ``UNKNOWN`` is the honest answer when the cause was not
#: determined, and it is deliberately as acceptable as any other.
CLASSIFICATIONS = (
    "STRUCTURAL",      # red in every worktree by construction
    "V2_LINEAGE",      # belongs to the superseded v2 five-digit lineage
    "STALE_ARTEFACT",  # an artefact upstream of the test is out of date
    "INTENTIONAL",     # asserts a state the campaign deliberately holds
    "FIXABLE",         # a real defect nobody has fixed
    "UNKNOWN",         # cause not determined; NOT a guess
)

#: Outcomes that count as "red" for floor purposes.
RED = ("failure", "error")

_DEFAULT_FLOOR = (Path(__file__).resolve().parents[2]
                  / "tests" / "floor" / "zyvrax-test-floor.json")


# --------------------------------------------------------------------
# canonical ids
# --------------------------------------------------------------------

def canonical_id(nodeid: str) -> str:
    """A comparable key for a pytest node id.

    The two input formats this module reads disagree about how they
    spell the same test. JUnit XML says ``classname="tests.unit.a.test_b"
    name="test_c"``; the short summary says
    ``tests/unit/a/test_b.py::test_c``; and a *collection* error in JUnit
    XML has an empty classname and a dotted module path in ``name``. All
    three are folded onto ``tests/unit/a/test_b/test_c`` so the floor can
    be written in the readable node-id form and still match a JUnit run.

    A parametrisation suffix is preserved VERBATIM, because ``[a.b/c]``
    contains the very separators this function rewrites.
    """
    head, bracket, params = nodeid.partition("[")
    head = head.replace("\\", "/").strip()
    parts = [p for p in head.split("::") if p]
    if parts and parts[0].endswith(".py"):
        parts[0] = parts[0][:-3]
    key = "/".join(parts)
    return key + (bracket + params if bracket else "")


def canonical_from_junit(classname: str, name: str) -> str:
    """Canonical key for one JUnit ``<testcase>``.

    An empty ``classname`` means pytest is reporting a whole file that
    failed to COLLECT, and it puts the dotted module path in ``name``.
    """
    head, bracket, params = name.partition("[")
    if classname:
        parts = [p for p in classname.split(".") if p] + [head]
    else:
        parts = [p for p in head.split(".") if p]
    return "/".join(parts) + (bracket + params if bracket else "")


# --------------------------------------------------------------------
# observations
# --------------------------------------------------------------------

@dataclass(frozen=True)
class Observation:
    """One test, as a pytest run reported it."""

    key: str
    nodeid: str
    outcome: str      # failure | error | passed | skipped
    message: str = ""

    @property
    def is_red(self) -> bool:
        return self.outcome in RED


def parse_junit(path: Path) -> list[Observation]:
    """Read a ``--junit-xml`` report. Exact, and the preferred input."""
    root = ET.parse(path).getroot()
    seen: list[Observation] = []
    for case in root.iter("testcase"):
        classname = case.get("classname") or ""
        name = case.get("name") or ""
        key = canonical_from_junit(classname, name)
        nodeid = f"{classname}::{name}" if classname else name
        outcome, message = "passed", ""
        for child in case:
            if child.tag in ("failure", "error", "skipped"):
                outcome = {"failure": "failure", "error": "error",
                           "skipped": "skipped"}[child.tag]
                message = child.get("message") or ""
                break
        seen.append(Observation(key, nodeid, outcome, message))
    return seen


_SUMMARY = re.compile(r"^(FAILED|ERROR)\s+(\S+?)(?:\s+-\s+(.*))?$")


def parse_short_summary(path: Path) -> list[Observation]:
    """Read the ``-rfE`` short summary block of a saved pytest run.

    Lossy on purpose: it can only see the reds, so it cannot tell an
    ``EXPECTED_AND_NOW_PASSING`` from a test that never ran. Callers who
    need that distinction pass JUnit XML instead, and the comparison
    records which input it was given.
    """
    seen: list[Observation] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        match = _SUMMARY.match(line.strip())
        if not match:
            continue
        kind, nodeid, message = match.groups()
        outcome = "failure" if kind == "FAILED" else "error"
        seen.append(Observation(canonical_id(nodeid), nodeid, outcome,
                                message or ""))
    return seen


# --------------------------------------------------------------------
# the floor
# --------------------------------------------------------------------

@dataclass(frozen=True)
class FloorEntry:
    id: str
    outcome: str
    classification: str
    reason: str
    environments: tuple[str, ...]

    @property
    def key(self) -> str:
        return canonical_id(self.id)


@dataclass
class Floor:
    schema_version: str
    base_sha: str
    invocation: dict
    min_observed_tests: int
    declared_environments: tuple[str, ...] = ()
    entries: list[FloorEntry] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "Floor":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(
                f"{path}: schema_version is {raw.get('schema_version')!r}, "
                f"expected {SCHEMA_VERSION!r}")
        # DECLARED at the top level, not inferred from the entries. A
        # floor with ZERO entries is the goal state of this whole lane,
        # and inferring the environment list from the entries would make
        # the fully-repaired tree the one case the checker refuses to
        # look at. Measured: the live injection demonstration hit exactly
        # that on a subset with no reds.
        declared = tuple(raw.get("environments") or ())
        if not declared:
            raise ValueError(
                f"{path}: no top-level 'environments'; a floor must say which "
                f"environments it was measured in, even when it names no "
                f"failures at all")
        entries = []
        for item in raw["entries"]:
            classification = item["classification"]
            if classification not in CLASSIFICATIONS:
                raise ValueError(
                    f"{path}: {item['id']} carries classification "
                    f"{classification!r}, which is not one of "
                    f"{', '.join(CLASSIFICATIONS)}")
            if not str(item.get("reason", "")).strip():
                raise ValueError(
                    f"{path}: {item['id']} has no reason; an entry without a "
                    f"reason is the eyeballed list this file replaces")
            if item["outcome"] not in RED:
                raise ValueError(
                    f"{path}: {item['id']} has outcome {item['outcome']!r}; a "
                    f"floor entry describes a RED, one of {RED}")
            environments = tuple(item.get("environments") or ())
            if not environments:
                raise ValueError(
                    f"{path}: {item['id']} names no environments; an entry "
                    f"that applies everywhere must say so explicitly")
            undeclared = sorted(set(environments) - set(declared))
            if undeclared:
                raise ValueError(
                    f"{path}: {item['id']} claims environments {undeclared} "
                    f"the floor never declared; an entry scoped to an "
                    f"environment nobody measured excuses a red forever")
            entries.append(FloorEntry(item["id"], item["outcome"],
                                      classification, item["reason"],
                                      environments))
        keys = [e.key for e in entries]
        duplicates = {k for k in keys if keys.count(k) > 1}
        if duplicates:
            raise ValueError(f"{path}: duplicate entries {sorted(duplicates)}")
        return cls(raw["schema_version"], raw["base_sha"], raw["invocation"],
                   int(raw["min_observed_tests"]), declared, entries)

    def environments(self) -> set[str]:
        return set(self.declared_environments)

    def for_environment(self, environment: str) -> list[FloorEntry]:
        return [e for e in self.entries if environment in e.environments]


# --------------------------------------------------------------------
# comparison
# --------------------------------------------------------------------

class RunRefused(Exception):
    """The run cannot be compared, so it is not reported as clean."""


@dataclass
class Comparison:
    environment: str
    source: str
    observed_tests: int
    expected_and_present: list[str]
    expected_and_now_passing: list[str]
    unexpected: list[Observation]
    not_observed: list[str]

    @property
    def ok(self) -> bool:
        return not self.unexpected

    def as_dict(self) -> dict:
        return {
            "environment": self.environment,
            "source": self.source,
            "observed_tests": self.observed_tests,
            "expected_and_present": len(self.expected_and_present),
            "expected_and_now_passing": len(self.expected_and_now_passing),
            "unexpected": len(self.unexpected),
            "detail": {
                "expected_and_present": sorted(self.expected_and_present),
                "expected_and_now_passing":
                    sorted(self.expected_and_now_passing),
                "unexpected": [
                    {"id": o.nodeid, "outcome": o.outcome,
                     "message": o.message[:400]}
                    for o in sorted(self.unexpected, key=lambda o: o.nodeid)],
                "floor_entries_not_observed": sorted(self.not_observed),
            },
        }


def compare(floor: Floor, observations: Iterable[Observation],
            environment: str, source: str) -> Comparison:
    """Compare one run against the floor.

    Refuses -- rather than reporting a suspiciously clean result -- when
    the run observed fewer tests than the floor's
    ``min_observed_tests``.
    """
    observations = list(observations)
    known = floor.environments()
    if environment not in known:
        raise RunRefused(
            f"environment {environment!r} is not described by this floor; "
            f"it knows {sorted(known)}")

    if len(observations) < floor.min_observed_tests:
        raise RunRefused(
            f"the run reported {len(observations)} tests but the floor was "
            f"measured over at least {floor.min_observed_tests}; a run this "
            f"short did not finish, and a short run is not a clean run")

    by_key: dict[str, Observation] = {}
    for obs in observations:
        # A duplicate key can only come from a rerun. The red wins,
        # because a test that failed once is not passing.
        previous = by_key.get(obs.key)
        if previous is None or (obs.is_red and not previous.is_red):
            by_key[obs.key] = obs

    floor_keys = {e.key: e for e in floor.for_environment(environment)}

    present: list[str] = []
    now_passing: list[str] = []
    not_observed: list[str] = []
    for key, entry in floor_keys.items():
        obs = by_key.get(key)
        if obs is None:
            not_observed.append(entry.id)
        elif obs.is_red:
            present.append(entry.id)
        elif obs.outcome == "passed":
            now_passing.append(entry.id)
        else:                                    # skipped
            not_observed.append(entry.id)

    # Compared against EVERY floor key, not just this environment's: an
    # entry that is STRUCTURAL somewhere else is still a *described*
    # red, and calling it UNEXPECTED here would train the reader to
    # ignore the number that matters.
    all_keys = {e.key for e in floor.entries}
    unexpected = [o for o in by_key.values()
                  if o.is_red and o.key not in all_keys]

    return Comparison(environment, source, len(observations), present,
                      now_passing, unexpected, not_observed)


# --------------------------------------------------------------------
# report
# --------------------------------------------------------------------

_BANNER = "=" * 72


def render(comparison: Comparison) -> str:
    out = [
        _BANNER,
        f"AF TEST FLOOR  environment={comparison.environment}  "
        f"source={comparison.source}  observed={comparison.observed_tests}",
        _BANNER,
        f"  EXPECTED_AND_PRESENT:     {len(comparison.expected_and_present)}",
        f"  EXPECTED_AND_NOW_PASSING: "
        f"{len(comparison.expected_and_now_passing)}",
        f"  UNEXPECTED:               {len(comparison.unexpected)}",
        _BANNER,
    ]
    if comparison.unexpected:
        out += ["", "!!! UNEXPECTED REDS -- THE FLOOR DOES NOT NAME THESE !!!"]
        for obs in sorted(comparison.unexpected, key=lambda o: o.nodeid):
            out.append(f"  [{obs.outcome.upper()}] {obs.nodeid}")
            if obs.message:
                out.append(f"      {obs.message.splitlines()[0][:200]}")
        out += ["", "!!! A NEW RED IS A REGRESSION UNTIL SOMEBODY PROVES "
                    "OTHERWISE !!!"]
    if comparison.expected_and_now_passing:
        out += ["", "Floor entries that now PASS (the floor is stale here, "
                    "and shrinking it is a good day):"]
        out += [f"  {n}" for n in sorted(comparison.expected_and_now_passing)]
    if comparison.not_observed:
        out += ["", "Floor entries NOT OBSERVED in this run (deselected, "
                    "skipped, or gone):"]
        out += [f"  {n}" for n in sorted(comparison.not_observed)]
    return "\n".join(out)


# --------------------------------------------------------------------
# cli
# --------------------------------------------------------------------

def _load_observations(args) -> tuple[list[Observation], str]:
    if args.junit_xml:
        path = Path(args.junit_xml)
        return parse_junit(path), f"junit-xml:{path.name}"
    path = Path(args.pytest_output)
    return parse_short_summary(path), f"short-summary:{path.name}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="testfloor",
        description="Compare a pytest run against the committed build-mode "
                    "test floor.")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="compare a run against the floor")
    source = check.add_mutually_exclusive_group(required=True)
    source.add_argument("--junit-xml", help="a pytest --junit-xml report")
    source.add_argument("--pytest-output",
                        help="a saved pytest run containing an -rfE summary")
    check.add_argument("--floor", default=str(_DEFAULT_FLOOR))
    check.add_argument("--environment", default="worktree")
    check.add_argument("--json", dest="json_out",
                       help="also write the comparison as JSON here")

    show = sub.add_parser("show", help="summarise the committed floor")
    show.add_argument("--floor", default=str(_DEFAULT_FLOOR))

    args = parser.parse_args(argv)
    floor = Floor.load(Path(args.floor))

    if args.command == "show":
        counts: dict[str, int] = {}
        for entry in floor.entries:
            counts[entry.classification] = counts.get(
                entry.classification, 0) + 1
        print(f"floor {floor.schema_version} at base {floor.base_sha}")
        print(f"invocation: {json.dumps(floor.invocation, indent=2)}")
        print(f"entries: {len(floor.entries)}")
        for name in CLASSIFICATIONS:
            print(f"  {name:<16} {counts.get(name, 0)}")
        return 0

    observations, source = _load_observations(args)
    try:
        comparison = compare(floor, observations, args.environment, source)
    except RunRefused as exc:
        print(_BANNER)
        print("AF TEST FLOOR: RUN REFUSED -- NOT COMPARED, NOT CLEAN")
        print(f"  {exc}")
        print(_BANNER)
        return 2

    print(render(comparison))
    if args.json_out:
        payload = comparison.as_dict()
        payload["generated_at"] = _dt.datetime.now(
            _dt.timezone.utc).isoformat()
        Path(args.json_out).write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8",
            newline="\n")
    return 1 if comparison.unexpected else 0


if __name__ == "__main__":
    sys.exit(main())
