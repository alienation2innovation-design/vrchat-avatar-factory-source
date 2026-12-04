"""What a lesson's enforcement claim is actually worth, derived now.

THE CLAIM THIS REPLACES. Until 2026-09-28 a lesson was "enforced" when
the path before `::` in one of its references was a file
(`lessons._require_content`), and `status: VERIFIED` meant only that the
lesson's evidence SUBJECT re-hashed. The lessons-transfer audit
(docs/r14/audits/lessons-transfer-2026-09-28/AUDIT.md §3c-d) sampled 24
citations: 15 exercised the rule, 7 partly, 2 not at all -- and all 24
had been admitted identically. A docs JSON was accepted as a "check".

Gary's rule: a file existing, a symbol appearing, or a test naming a
rule is not proof that the protection works. So the status is a LADDER,
derived at read time and never written onto the lesson row:

  RECORDED                     the row exists. Nothing more is claimed.
  IMPLEMENTED                  every enforcement entry resolves NOW: the
                               check file exists and is code, its
                               `::symbol` resolves, and the entry's
                               negative regression is a node id that
                               pytest COLLECTS. Collection, not a pass.
  VERIFIED_ON_PRODUCTION_PATH  a lesson-verification note binds THIS
                               candidate sha256 and a run, each check's
                               revision at verification equals the
                               current blob, the run's receipt recorded
                               the check's result as PASS, and a junit
                               file shows each negative regression was
                               EXECUTED and passed. A skipped or absent
                               testcase is not a pass.

VERIFICATION IS CANDIDATE-SCOPED. A verification of another candidate
-- even one in the same lineage -- is reported as HISTORICAL with the
sha it bound; for the queried candidate the state is STALE_OR_MISSING.
Nothing here ever reports VERIFIED without a queried candidate.

HISTORY IS NEVER REWRITTEN. Legacy rows (string enforcement) are read
through `legacy_entries`, a view; verification rows are appended, never
edited, and a stale one stays in the log as history.

A VERIFICATION IS A `note`, NOT A NEW EVENT TYPE. `EVENT_TYPES` is a
closed vocabulary and widening it is a schema change, which this repo
treats as release authority (factory/supervisor/proofworker.py,
tools/af/lead.py, tools/af/run_execution_proof.py all record new kinds
as `note` rows keyed by a payload field). So the row is
`event_type: note` with `note_kind: lesson_verification` and
`verification_schema: af-lesson-verification/1`; readers key on those
two fields. `lessons.retrieve()` reads `lesson_retained` only, so a
verification -- like every other non-lesson row -- never moves a
`lesson_set_digest` and never makes an open plan stale.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SCHEMA = "af-lesson-enforcement/1"
VERIFICATION_SCHEMA = "af-lesson-verification/1"
#: The kind of record, carried as `note_kind` on a `note` row.
VERIFICATION_EVENT = "lesson_verification"
VERIFICATION_ROW_TYPE = "note"

RECORDED = "RECORDED"
IMPLEMENTED = "IMPLEMENTED"
VERIFIED_ON_PRODUCTION_PATH = "VERIFIED_ON_PRODUCTION_PATH"
LADDER = (RECORDED, IMPLEMENTED, VERIFIED_ON_PRODUCTION_PATH)

#: The state of production verification FOR THE QUERIED CANDIDATE.
V_CURRENT = "VERIFIED"
V_STALE = "STALE"
V_MISSING = "STALE_OR_MISSING"
V_NOT_QUERIED = "NOT_QUERIED"
HISTORICAL = "HISTORICAL"

#: A check is code. Evidence documents, logs and JSON reports describe
#: a run; they do not refuse anything (seq 40 cited a docs JSON).
CODE_SUFFIXES = (".py", ".cs", ".ps1", ".cmd", ".sh", ".js", ".ts")
NOT_A_CHECK_PREFIXES = ("docs/", "builds/", "chronicle/", "audit/")
ENTRY_KEYS = ("check", "negative_regression", "check_revision", "note")

PASSED, SKIPPED, FAILED, ERROR, ABSENT = (
    "PASSED", "SKIPPED", "FAILED", "ERROR", "ABSENT")

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class EnforcementError(Exception):
    """A refused enforcement entry or a refused verification."""


# --- revisions ---------------------------------------------------------

def blob_sha(path) -> str:
    """The git blob sha1 of a file's content.

    Text (no NUL byte) is hashed with CRLF normalised to LF, which is
    what `git hash-object` stores for a text file under this repo's
    `.gitattributes`/autocrlf, so the value is the same on a Windows
    checkout and in git. It is a REVISION, not a signature: equal means
    the check's source is byte-for-byte what it was.
    """
    data = Path(path).read_bytes()
    if b"\0" not in data:
        data = data.replace(b"\r\n", b"\n")
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --- references ----------------------------------------------------------

def split_ref(ref: str):
    path, _, symbol = str(ref).strip().partition("::")
    return path.strip().replace("\\", "/"), (symbol.strip() or None)


def is_test_path(path: str) -> bool:
    return path.startswith("tests/") and path.endswith(".py")


def check_kind_problem(path: str):
    """Why this path cannot be a CHECK, or None."""
    if any(path.startswith(p) for p in NOT_A_CHECK_PREFIXES):
        return (f"{path} is evidence or output, not a check: a document "
                f"describes a run, it refuses nothing")
    if not path.endswith(CODE_SUFFIXES):
        return f"{path} is not code ({', '.join(CODE_SUFFIXES)})"
    return None


def resolve_symbol(repo_root, path: str, symbol: str) -> dict:
    """Does `symbol` name a definition in `path`?

    Python is parsed (def / class / module or class assignment, dotted
    `Class.method` allowed) -- a word in a comment does not count. Other
    languages fall back to a word-boundary regex, and say so: `method`
    records which proof was used.
    """
    file = Path(repo_root) / path
    if not _IDENT.match(symbol or ""):
        return {"ok": False, "method": None,
                "why": f"{symbol!r} is prose, not a symbol"}
    text = file.read_text(encoding="utf-8", errors="replace")
    if path.endswith(".py"):
        try:
            tree = ast.parse(text)
        except SyntaxError as exc:
            return {"ok": False, "method": "ast",
                    "why": f"{path} does not parse: {exc}"}
        scope = tree.body
        for part in symbol.split("."):
            found = None
            for node in scope:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                     ast.ClassDef)) and node.name == part:
                    found = node
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = (node.targets if isinstance(node, ast.Assign)
                               else [node.target])
                    if any(isinstance(t, ast.Name) and t.id == part
                           for t in targets):
                        found = node
                if found is not None:
                    break
            if found is None:
                return {"ok": False, "method": "ast",
                        "why": f"{symbol} is not defined in {path}"}
            scope = getattr(found, "body", [])
        return {"ok": True, "method": "ast", "why": None}
    last = symbol.split(".")[-1]
    if re.search(rf"\b{re.escape(last)}\b", text):
        return {"ok": True, "method": "regex",
                "why": "word-boundary match only (not a parsed definition)"}
    return {"ok": False, "method": "regex",
            "why": f"{symbol} does not appear in {path}"}


# --- collection -----------------------------------------------------------

class Collector:
    """`pytest --collect-only` over test FILES, cached per repo.

    A node id is collected when pytest lists it, or lists a
    parametrisation of it (`node[...]`). A file that fails to import
    collects nothing, which is the truthful answer.
    """

    def __init__(self, repo_root, *, python=None, timeout=600):
        self.repo_root = Path(repo_root)
        self.python = python or sys.executable
        self.timeout = timeout
        self._files = {}          # file -> set(node ids) | None (error)
        self._errors = {}

    def prefetch(self, files) -> None:
        todo = sorted({f for f in files
                       if f not in self._files
                       and (self.repo_root / f).is_file()})
        if not todo:
            return
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [self.python, "-m", "pytest", "--collect-only", "-q",
             "-p", "no:cacheprovider", "--continue-on-collection-errors",
             "--rootdir", str(self.repo_root), *todo],
            cwd=str(self.repo_root), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=self.timeout, env=env)
        seen = {f: set() for f in todo}
        for line in proc.stdout.splitlines():
            line = line.strip()
            if "::" not in line:
                continue
            node = line.replace("\\", "/")
            file = node.split("::", 1)[0]
            if file in seen:
                seen[file].add(node)
        for file in todo:
            self._files[file] = seen[file]
            if not seen[file]:
                self._errors[file] = (proc.stdout[-600:] + proc.stderr[-600:])

    def collected(self, node_id: str) -> bool:
        file = node_id.split("::", 1)[0]
        self.prefetch([file])
        nodes = self._files.get(file) or set()
        return node_id in nodes or any(n.startswith(node_id + "[")
                                       for n in nodes)


# --- entries ------------------------------------------------------------

def validate_entry(repo_root, entry) -> dict:
    """A structured enforcement entry for a NEW row, with its computed
    `check_revision`. Raises EnforcementError on anything unprovable."""
    repo_root = Path(repo_root)
    if not isinstance(entry, dict):
        raise EnforcementError(
            f"enforcement entry {entry!r} is a bare string: new lessons "
            f"carry {{check, negative_regression}} objects (legacy string "
            f"enforcement stays valid on historical rows only)")
    extra = sorted(set(entry) - set(ENTRY_KEYS))
    if extra:
        raise EnforcementError(
            f"enforcement entry keys {extra} refused; a status such as "
            f"IMPLEMENTED or VERIFIED is DERIVED by the ladder, never "
            f"declared (allowed: {list(ENTRY_KEYS)})")
    path, symbol = split_ref(entry.get("check") or "")
    if not path:
        raise EnforcementError("enforcement entry needs `check`: "
                               "<path>[::symbol]")
    problem = check_kind_problem(path)
    if problem:
        raise EnforcementError(f"enforcement check refused: {problem}")
    if not (repo_root / path).is_file():
        raise EnforcementError(f"enforcement check {path} is not a file")
    if symbol:
        found = resolve_symbol(repo_root, path, symbol)
        if not found["ok"]:
            raise EnforcementError(f"enforcement check symbol refused: "
                                   f"{found['why']}")
    node = str(entry.get("negative_regression") or "").strip()
    npath, nname = split_ref(node)
    if not (is_test_path(npath) and nname):
        raise EnforcementError(
            f"enforcement negative_regression {node!r} must be a pytest "
            f"node id tests/...py::test_name -- a test FILE names a "
            f"subject, not the regression that reproduces the failure")
    if not (repo_root / npath).is_file():
        raise EnforcementError(f"enforcement negative_regression file "
                               f"{npath} is not a file")
    revision = blob_sha(repo_root / path)
    given = entry.get("check_revision")
    if given is not None and given != revision:
        raise EnforcementError(
            f"check_revision {given!r} for {path} is not the file's "
            f"current blob {revision}; it is computed at admission")
    out = {"check": f"{path}::{symbol}" if symbol else path,
           "negative_regression": f"{npath}::{nname}",
           "check_revision": revision}
    if entry.get("note"):
        out["note"] = str(entry["note"])
    return out


def legacy_entries(row) -> list:
    """READ VIEW of a historical row's string enforcement. The row is
    never rewritten. A `tests/...py::name` reference is read as a
    negative regression; every other reference as a check."""
    from factory.chronicle.lessons import enforcement_of
    out = []
    for ref in enforcement_of(row):
        path, symbol = split_ref(ref)
        role = ("negative_regression" if is_test_path(path) and symbol
                else "check")
        out.append({"ref": ref, "role": role, "path": path,
                    "symbol": symbol})
    return out


LINKS_PATH = Path("contracts/lessons/enforcement-links.json")


def linked_entries(repo_root, row):
    """A READ-VIEW link for a HISTORICAL row: structured {check,
    negative_regression} entries from contracts/lessons/enforcement-links.json,
    or None. The row itself is never rewritten; the ladder holds a link to
    exactly the proof a structured entry gets (the check resolves, the
    regression is COLLECTED), so a link names nothing into IMPLEMENTED."""
    path = Path(repo_root) / LINKS_PATH
    if not path.is_file():
        return None
    import json as _json
    doc = _json.loads(path.read_text(encoding="utf-8"))
    link = (doc.get("links") or {}).get(row.get("event_id"))
    if not link:
        return None
    if link.get("seq") is not None and link["seq"] != row.get("seq"):
        return None          # a link naming another row links nothing
    entries = link.get("enforcement") or []
    return [dict(e) for e in entries if isinstance(e, dict)] or None


def structured_entries(row):
    """The row's structured entries, or None for a legacy row."""
    refs = row.get("enforcement")
    if isinstance(refs, list) and refs and all(isinstance(r, dict)
                                               for r in refs):
        return refs
    return None


def _check_problems(repo_root, path, symbol):
    problem = check_kind_problem(path)
    if problem:
        return [problem]
    if not (Path(repo_root) / path).is_file():
        return [f"check {path} does not exist"]
    if symbol:
        found = resolve_symbol(repo_root, path, symbol)
        if not found["ok"]:
            return [found["why"]]
    return []


def implementation(row, repo_root, collector: Collector) -> dict:
    """Is every enforcement entry implemented NOW? {ok, legacy, reasons,
    entries}. Collection is asked of pytest; nothing is taken from the
    row's own words."""
    repo_root = Path(repo_root)
    structured = structured_entries(row)
    source = "row"
    if structured is None:
        structured = linked_entries(repo_root, row)
        source = "link overlay" if structured is not None else "row"
    reasons, entries = [], []
    if structured is not None:
        collector.prefetch({split_ref(e.get("negative_regression")
                                      or "")[0] for e in structured})
        for entry in structured:
            path, symbol = split_ref(entry.get("check") or "")
            node = str(entry.get("negative_regression") or "")
            problems = _check_problems(repo_root, path, symbol)
            if entry.get("integration") == "helper_only":
                # a check nothing on the production path calls protects
                # nothing there: it stays RECORDED until a caller is shown
                problems.append(
                    f"HELPER-ONLY: {entry.get('check')} has no demonstrated "
                    f"production caller ({entry.get('integration_note') or 'integration not shown'})")
            current = (blob_sha(repo_root / path)
                       if (repo_root / path).is_file() else None)
            collected = bool(node) and collector.collected(node)
            if not collected:
                problems.append(f"negative regression {node} is not "
                                f"collected by pytest")
            entries.append({"check": entry.get("check"),
                            "negative_regression": node,
                            "check_revision_admitted":
                                entry.get("check_revision"),
                            "check_revision_now": current,
                            "collected": collected, "problems": problems})
            reasons.extend(problems)
        return {"ok": not reasons, "legacy": source != "row", "source": source,
                "reasons": reasons, "entries": entries}
    view = legacy_entries(row)
    if not view:
        return {"ok": False, "legacy": True, "entries": [],
                "reasons": ["no enforcement reference at all"]}
    collector.prefetch({e["path"] for e in view
                        if e["role"] == "negative_regression"})
    regressions = 0
    for entry in view:
        if entry["role"] == "negative_regression":
            ok = (entry["path"] and (repo_root / entry["path"]).is_file()
                  and collector.collected(entry["ref"]))
            problems = ([] if ok else
                        [f"negative regression {entry['ref']} is not "
                         f"collected by pytest"])
            regressions += bool(ok)
        elif is_test_path(entry["path"]):
            problems = [f"{entry['ref']} is a whole test file: it names a "
                        f"subject, not the negative regression"]
        else:
            problems = _check_problems(repo_root, entry["path"],
                                       entry["symbol"])
        entries.append(dict(entry, problems=problems))
        reasons.extend(problems)
    # A whole-test-file reference beside a collected node id is noise,
    # not a missing protection; every other reference must resolve.
    blocking = [r for r in reasons if "is a whole test file" not in r]
    if not regressions:
        reasons.insert(0, "legacy enforcement names no collected negative "
                          "regression node id")
        blocking.append(reasons[0])
    return {"ok": not blocking, "legacy": True, "reasons": reasons,
            "entries": entries}


# --- junit -------------------------------------------------------------

def _node_parts(node_id):
    path, _, rest = node_id.partition("::")
    parts = rest.split("::")
    module = path[:-3].replace("/", ".") if path.endswith(".py") else path
    classname = ".".join([module] + parts[:-1])
    return classname, parts[-1]


def junit_outcome(junit_path, node_id) -> dict:
    """What junit says HAPPENED to a node id: PASSED only when every
    matching testcase ran with no failure, error or skip."""
    root = ET.parse(str(junit_path)).getroot()
    classname, name = _node_parts(node_id)
    outcomes = []
    for case in root.iter("testcase"):
        cname, cn = case.get("classname") or "", case.get("name") or ""
        if cname != classname:
            continue
        if not (cn == name or ("[" not in name and cn.startswith(name + "["))):
            continue
        tags = {child.tag for child in case}
        if "error" in tags:
            outcomes.append(ERROR)
        elif "failure" in tags:
            outcomes.append(FAILED)
        elif "skipped" in tags:
            outcomes.append(SKIPPED)
        else:
            outcomes.append(PASSED)
    if not outcomes:
        return {"outcome": ABSENT, "testcases": 0}
    for bad in (ERROR, FAILED, SKIPPED):
        if bad in outcomes:
            return {"outcome": bad, "testcases": len(outcomes)}
    return {"outcome": PASSED, "testcases": len(outcomes)}


# --- the receipt --------------------------------------------------------

def _walk_stages(obj):
    if isinstance(obj, dict):
        if "stage" in obj and "stage_outcome" in obj:
            yield obj
        for value in obj.values():
            yield from _walk_stages(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk_stages(value)


def _field(doc, dotted):
    cur = doc
    for part in dotted.split("."):
        if isinstance(cur, list) and part.lstrip("-").isdigit():
            index = int(part)
            if not -len(cur) <= index < len(cur):
                raise KeyError(dotted)
            cur = cur[index]
        elif isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(dotted)
    return cur


CHECK_RESULTS_KEY = "check_results"
_REV = re.compile(r"^[0-9a-f]{40}$")


def check_result(receipt: dict, check: str, *, candidate_sha256: str,
                 operation_id: str, junit_sha256: str) -> dict:
    """The CHECK's result as the RUN recorded it -- and nothing else.

    Accepted only from an explicit check-level record the run itself
    wrote into its receipt: `receipt["check_results"]` holding exactly one
    entry whose `check` equals this check, with `executed: true`,
    `outcome: "PASS"`, the run's own `candidate_sha256` and
    `operation_id`, the 40-hex git blob `check_revision` of the check the
    run EXECUTED, the `negative_regression_revision` it executed, and the
    `junit_sha256` of the regression results it produced.

    What is NOT accepted, because each was reproduced as a false PASS
    (2026-09-28): an arbitrary receipt field equal to a literal (an
    unrelated empty `problems` list read as the check's PASS), and a
    stage whose record or job file merely MENTIONS the check's filename
    (a PASS stage whose note said the check "was not executed").
    Where a receipt carries no such record, production verification is
    unavailable -- no field or stage-level PASS is substituted."""
    records = receipt.get(CHECK_RESULTS_KEY)
    if not isinstance(records, list):
        raise EnforcementError(
            f"the receipt carries no `{CHECK_RESULTS_KEY}`: this run did not "
            f"record check-level results, so production verification is "
            f"UNAVAILABLE for it (no stage PASS or receipt field is "
            f"substituted)")
    mine = [r for r in records if isinstance(r, dict) and r.get("check") == check]
    if len(mine) != 1:
        raise EnforcementError(
            f"the receipt records {len(mine)} check-level results for "
            f"{check}; exactly one is required")
    rec = mine[0]
    if rec.get("executed") is not True:
        raise EnforcementError(f"{check} is not recorded as EXECUTED in this run")
    if rec.get("outcome") != "PASS":
        raise EnforcementError(f"{check} recorded outcome "
                               f"{rec.get('outcome')!r}, not PASS")
    if rec.get("candidate_sha256") != candidate_sha256:
        raise EnforcementError(
            f"{check}'s result names candidate "
            f"{str(rec.get('candidate_sha256'))[:12]}, not "
            f"{candidate_sha256[:12]}")
    if rec.get("operation_id") != operation_id:
        raise EnforcementError(
            f"{check}'s result names operation {rec.get('operation_id')!r}, "
            f"not this run's {operation_id!r}")
    for key in ("check_revision", "negative_regression_revision"):
        if not _REV.match(str(rec.get(key) or "")):
            raise EnforcementError(
                f"{check}'s result carries no executed `{key}` (40-hex git "
                f"blob): today's revision is never stamped onto an older "
                f"run's evidence")
    if rec.get("junit_sha256") != junit_sha256:
        raise EnforcementError(
            f"{check}'s result names regression results "
            f"{str(rec.get('junit_sha256'))[:12]}, not the junit given "
            f"({junit_sha256[:12]}): the regression results must be the "
            f"ones this run produced")
    return {"source": CHECK_RESULTS_KEY, "outcome": "PASS", "executed": True,
            "candidate_sha256": candidate_sha256, "operation_id": operation_id,
            "check_revision": rec["check_revision"],
            "negative_regression_revision": rec["negative_regression_revision"],
            "junit_sha256": junit_sha256}


def receipt_candidate(receipt: dict):
    cand = receipt.get("candidate")
    if isinstance(cand, dict) and cand.get("sha256"):
        return cand["sha256"]
    return receipt.get("candidate_sha256")


# --- the ladder --------------------------------------------------------

def _entry_key(entry):
    return (str(entry.get("check")), str(entry.get("negative_regression")))


def _verification_problems(ver, row, repo_root) -> list:
    """Why this verification row does not verify the row as it is NOW."""
    problems = []
    current = {_entry_key(e): e for e in
               (structured_entries(row) or linked_entries(repo_root, row) or [])}
    bound = {_entry_key(e): e for e in ver.get("entries") or []}
    if set(current) != set(bound):
        problems.append("the verification covers a different set of "
                        "enforcement entries than the lesson carries")
    for key, entry in bound.items():
        path = split_ref(key[0])[0]
        file = Path(repo_root) / path
        now = blob_sha(file) if file.is_file() else None
        if entry.get("check_revision") != now:
            problems.append(
                f"check {path} revision at verification "
                f"{str(entry.get('check_revision'))[:12]} != current "
                f"{str(now)[:12]} (STALE)")
        npath = split_ref(key[1])[0]
        nfile = Path(repo_root) / npath
        nnow = blob_sha(nfile) if nfile.is_file() else None
        if entry.get("regression_revision") != nnow:
            problems.append(
                f"negative regression file {npath} revision at "
                f"verification {str(entry.get('regression_revision'))[:12]} "
                f"!= current {str(nnow)[:12]} (STALE)")
        if (entry.get("check_result") or {}).get("outcome") != "PASS":
            problems.append(f"check {path} result was not PASS")
        if (entry.get("regression_result") or {}).get("outcome") != PASSED:
            problems.append(f"negative regression {key[1]} was not "
                            f"EXECUTED and passed")
    return problems


def is_verification_row(row) -> bool:
    return (row.get("event_type") == VERIFICATION_ROW_TYPE
            and row.get("note_kind") == VERIFICATION_EVENT
            and row.get("verification_schema") == VERIFICATION_SCHEMA)


def ladder(row, repo_root, verification_events, *, candidate_sha256=None,
           collector=None) -> dict:
    """{status, why, evidence, verification} for one lesson row."""
    repo_root = Path(repo_root)
    collector = collector or Collector(repo_root)
    impl = implementation(row, repo_root, collector)
    mine = [v for v in verification_events or []
            if is_verification_row(v)
            and v.get("lesson_event_id") == row.get("event_id")]
    historical = []
    for ver in mine:
        verifiable = (structured_entries(row) is not None
                      or linked_entries(repo_root, row) is not None)
        problems = (_verification_problems(ver, row, repo_root)
                    if verifiable else
                    ["the lesson carries legacy enforcement and no link"])
        historical.append({
            "event_id": ver.get("event_id"), "seq": ver.get("seq"),
            "candidate_sha256": ver.get("candidate_sha256"),
            "operation_id": ver.get("operation_id"),
            "timestamp_utc": ver.get("timestamp_utc"),
            "current_now": not problems, "problems": problems})
    evidence = {"implementation": impl, "verifications": historical}
    if not impl["ok"]:
        state = V_NOT_QUERIED if candidate_sha256 is None else V_MISSING
        return {"status": RECORDED, "why": impl["reasons"],
                "legacy": impl["legacy"], "evidence": evidence,
                "verification": {"state": state, "candidate_sha256":
                                 candidate_sha256,
                                 "historical": historical}}
    if candidate_sha256 is None:
        return {"status": IMPLEMENTED,
                "why": ["no candidate queried: VERIFIED_ON_PRODUCTION_PATH "
                        "is only ever reported for a named candidate"],
                "legacy": impl["legacy"], "evidence": evidence,
                "verification": {"state": V_NOT_QUERIED,
                                 "candidate_sha256": None,
                                 "historical": historical}}
    for_me = [h for h in historical
              if h["candidate_sha256"] == candidate_sha256]
    others = [dict(h, role=HISTORICAL) for h in historical
              if h["candidate_sha256"] != candidate_sha256]
    good = [h for h in for_me if h["current_now"]]
    if good:
        best = good[-1]
        return {"status": VERIFIED_ON_PRODUCTION_PATH,
                "why": [f"verification {best['event_id']} binds candidate "
                        f"{candidate_sha256[:12]}, run "
                        f"{best['operation_id']}, current check revisions, "
                        f"PASS check results and executed regressions"],
                "legacy": impl["legacy"], "evidence": evidence,
                "verification": {"state": V_CURRENT,
                                 "candidate_sha256": candidate_sha256,
                                 "current": best, "historical": others}}
    if for_me:
        why = [p for h in for_me for p in h["problems"]]
        state = V_STALE
    else:
        why = [f"no verification binds candidate {candidate_sha256[:12]}"
               + (f"; {len(others)} verification(s) of other candidates "
                  f"are HISTORICAL and never count"
                  if others else "")]
        state = V_MISSING
    return {"status": IMPLEMENTED, "why": why, "legacy": impl["legacy"],
            "evidence": evidence,
            "verification": {"state": state,
                             "candidate_sha256": candidate_sha256,
                             "stale": for_me, "historical": others}}


# --- recording a verification ------------------------------------------

def _rel(repo_root, path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(Path(repo_root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def record_verification(repo_root, avatar_id, lesson_event_id, *,
                        receipt_path, candidate_sha256, junit_path,
                        collector=None, admitted_by="lead") -> tuple:
    """Append ONE verification `note` to the CURRENT chronicle.

    Refuses -- writing nothing -- unless the lesson is IMPLEMENTED now,
    the receipt binds this exact candidate and an operation id, every
    check's result is in the receipt and PASS, and junit shows every
    negative regression EXECUTED and passed."""
    from factory.chronicle import lessons as L
    from factory.chronicle.event import build, canonical
    from factory.chronicle.writer import Chronicle

    repo_root = Path(repo_root)
    if not _SHA256.match(str(candidate_sha256 or "")):
        raise EnforcementError("candidate sha256 must be 64 lowercase hex")
    scope = L.product_scope(repo_root, avatar_id)
    product = scope["product"]
    if product != avatar_id:
        raise EnforcementError(
            f"{avatar_id!r} is not the current lineage of {product!r}; "
            f"verifications are appended to the current chronicle only")
    log = Chronicle(repo_root, product)
    rows = log.read()
    row = next((r for r in rows if r.get("event_id") == lesson_event_id),
               None)
    if row is None or row.get("event_type") != L.LESSON_EVENT:
        raise EnforcementError(f"{lesson_event_id} is not a "
                               f"lesson_retained row of {product}")
    # the SAME validated read view the ladder uses: a structured row, or a
    # historical row's link in contracts/lessons/enforcement-links.json.
    # A historical row is never duplicated or rewritten to be verified.
    entries = structured_entries(row)
    via = "row"
    if entries is None:
        entries = linked_entries(repo_root, row)
        via = "link overlay"
    if entries is None:
        raise EnforcementError(
            "this lesson carries legacy string enforcement and no link in "
            f"{LINKS_PATH.as_posix()}: it names no check/negative-regression "
            "pairs to verify, so it cannot be production-verified yet")
    collector = collector or Collector(repo_root)
    impl = implementation(row, repo_root, collector)
    if not impl["ok"]:
        raise EnforcementError(f"the lesson is not IMPLEMENTED now: "
                               f"{impl['reasons']}")
    receipt_path = Path(receipt_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    bound = receipt_candidate(receipt)
    if bound != candidate_sha256:
        raise EnforcementError(
            f"the receipt binds candidate {str(bound)[:12]}, not "
            f"{candidate_sha256[:12]}: another candidate's run never "
            f"verifies this one")
    operation = receipt.get("operation_id")
    if not operation:
        raise EnforcementError("the receipt names no operation_id")
    junit_path = Path(junit_path)
    junit_sha_given = sha256_file(junit_path)
    bound_entries = []
    for entry in entries:
        result = check_result(receipt, entry["check"],
                              candidate_sha256=candidate_sha256,
                              operation_id=operation,
                              junit_sha256=junit_sha_given)
        regression = junit_outcome(junit_path, entry["negative_regression"])
        if regression["outcome"] != PASSED:
            raise EnforcementError(
                f"negative regression {entry['negative_regression']} is "
                f"{regression['outcome']} in {junit_path.name}: a test that "
                f"was skipped, absent or red is not PASS")
        # the revisions the RUN executed, never today's blobs
        bound_entries.append({
            "check": entry["check"],
            "negative_regression": entry["negative_regression"],
            "check_revision_admitted": entry.get("check_revision"),
            "check_revision": result["check_revision"],
            "regression_revision": result["negative_regression_revision"],
            "entries_via": via,
            "check_result": result, "regression_result": regression})
    junit_sha = sha256_file(junit_path)
    receipt_sha = sha256_file(receipt_path)
    tag = hashlib.sha256(canonical(
        {"entries": bound_entries, "junit": junit_sha}).encode()).hexdigest()
    event = build(
        avatar_id=product, event_type=VERIFICATION_ROW_TYPE,
        actor_type="lead", status="VERIFIED",
        subject={"path": _rel(repo_root, receipt_path),
                 "sha256": receipt_sha},
        logical_key=(f"lesson-verification:{lesson_event_id}:{operation}:"
                     f"{tag[:16]}"),
        note_kind=VERIFICATION_EVENT,
        verification_schema=VERIFICATION_SCHEMA,
        lesson_event_id=lesson_event_id, lesson_seq=row.get("seq"),
        lesson_logical_key=row.get("logical_key"),
        candidate_sha256=candidate_sha256, operation_id=operation,
        receipt={"path": _rel(repo_root, receipt_path),
                 "sha256": receipt_sha},
        junit={"path": _rel(repo_root, junit_path), "sha256": junit_sha},
        entries=bound_entries,
        gary_verdict_effect="NONE",
        what_this_is_not=(
            "not a verdict and not an approval: it records that this "
            "lesson's checks ran on this exact candidate in this run and "
            "that its negative regressions executed and passed. It says "
            "nothing about any other candidate, and it goes STALE when a "
            "check or regression file changes."))
    return log.append_event(event, admitted_by=admitted_by)


def verification_rows(repo_root, avatar_id) -> list:
    """Every verification row in the product's chronicles."""
    from factory.chronicle import lessons as L
    from factory.chronicle.writer import Chronicle
    out = []
    for member in L.product_scope(repo_root, avatar_id)["chronicles"]:
        if member["state"] != L.PRESENT:
            continue
        out.extend(r for r in Chronicle(repo_root, member["avatar_id"])
                   .by_type(VERIFICATION_ROW_TYPE) if is_verification_row(r))
    return out


def status_table(repo_root, avatar_id, *, candidate_sha256=None,
                 collector=None) -> dict:
    """The ladder over every lesson the product retrieves."""
    from factory.chronicle import lessons as L
    repo_root = Path(repo_root)
    collector = collector or Collector(repo_root)
    result = L.retrieve(repo_root, avatar_id)
    verifications = verification_rows(repo_root, avatar_id)
    files = set()
    for lesson in result["lessons"]:
        row = lesson["event"]
        for e in (structured_entries(row) or linked_entries(repo_root, row)
                  or []):
            files.add(split_ref(e.get("negative_regression") or "")[0])
        for e in legacy_entries(row) if structured_entries(row) is None \
                else []:
            if e["role"] == "negative_regression":
                files.add(e["path"])
    collector.prefetch(files)
    rows, counts = [], {}
    for lesson in result["lessons"]:
        got = ladder(lesson["event"], repo_root, verifications,
                     candidate_sha256=candidate_sha256, collector=collector)
        key = got["status"]
        counts[key] = counts.get(key, 0) + 1
        rows.append({"origin": f"{lesson['origin_avatar_id']}#"
                               f"{lesson['origin_seq']}",
                     "event_id": lesson["event_id"],
                     "logical_key": lesson["logical_key"],
                     "status": got["status"], "legacy": got["legacy"],
                     "verification": got["verification"]["state"],
                     "historical": [
                         {"candidate_sha256": h["candidate_sha256"],
                          "operation_id": h["operation_id"],
                          "current_now": h["current_now"]}
                         for h in got["evidence"]["verifications"]],
                     "why": got["why"]})
    return {"schema": SCHEMA, "product": result["product"],
            "candidate_sha256": candidate_sha256,
            "counts": dict(sorted(counts.items())),
            "verification_rows": len(verifications),
            "lessons": rows}
