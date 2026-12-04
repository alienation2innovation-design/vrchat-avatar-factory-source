"""AF-RC1G ORIGINALITY AUDIT — the lane that may stop the campaign.

AF-RC1G points a similarity-maximising engine at a character sheet for
the first time. An optimiser has no opinion about intellectual
property: it will walk a design toward whatever scores best, including
toward a protected third-party character it was never allowed to copy.
This module is the standing, re-runnable check that it has not.

The derived rights state this audit defends:

    mode                    OWNED_ORIGINAL
    exact_reproduction      false
    commercial_use_cleared  false      (registry says NOT YET CLEARED)
    originality_constraint  protected-character similarity review
                            REQUIRED

WHAT IT VERIFIES

  records     the tracked rights records parse, bind by hash, and are
              not modified by reading them
  rights      Beeruz derives OWNED_ORIGINAL / not-cleared / constrained,
              and NO registry entry — real or hostile — can derive
              LICENSED_EXACT_REPRODUCTION or exact_reproduction=true
  exclusion   the EXCLUDED_FROM_DESIGN_TARGET image reaches no design
              target, by CONTENT HASH and by filename, in code and in
              data, on every path this repo actually contains
  metrics     no code path, threshold or wording asserts that a high
              similarity score clears the design
  direction   the authorised target set is exactly the two PRIMARY
              references, the frozen AF-RC1G sheet is the PRIMARY
              concept sheet, and no producer names a protected
              character except to diverge from it
  campaign    no campaign or ledger record quietly upgrades commercial
              state
  selftest    nineteen hostile cases proving these scanners actually
              catch what they claim to catch — six of them attacking
              the two polarity allowances the JSON scanner makes
  scope       this audit wrote nothing outside its own namespace and
              did not touch `assets/`

THREE STANCES THAT MAKE THIS AN AUDIT RATHER THAN A FORMALITY

1. *Follow the data, not the comments.* A report that states
   `"in_design_targets": false` as a literal has asserted the
   exclusion, not proven it. Every exclusion claim here is recomputed
   from the tracked bytes.

2. *A check that could not be completed is a FAILURE, never a pass.*
   `Audit.incomplete` records ok=False.

   That is held apart from `Audit.defer`, which is for evidence a
   later wave has not produced yet. Deferring is NOT a pass either:
   a deferred check cannot fail a verdict it had no evidence for, but
   it withholds `clearance` and is named in `not_verified`. An audit
   that claimed coverage of artifacts that do not exist would be
   worse than one that names the gap.

3. *A higher similarity score never overrides an originality
   constraint.* Nothing in this module may be relaxed because a
   comparison metric improved. If a scanner and a score disagree, the
   scanner wins.

WHAT IT MAY NOT DO

Repair anything. This lane owns `tools/af/rc1g_originality.py` and
`builds/_agents/rc1g-originality-audit/` and nothing else. A violation
is reported to the Avatar Lead, never fixed here. It records no visual
approval: `feline-head-2.0.0` remains an unapproved WIP and Gary is
the only visual gate.

A `PASS` verdict means "no originality violation was found in the tree
audited at this commit". It is not a commercial clearance, not an IP
opinion, and not an approval.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _path in (str(REPO_ROOT), str(REPO_ROOT / "blender_scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from factory.gitenv import git_env  # noqa: E402

RC1G_ORIGINALITY_VERSION = "rc1g-originality-0.1.0"

DEFAULT_OUT = (REPO_ROOT / "builds" / "_agents"
               / "rc1g-originality-audit")

# ---------------------------------------------------------------------
# The tracked records. All READ-ONLY; `assets/` is NEVER_OWNABLE.
# ---------------------------------------------------------------------

REGISTRY_REL = "assets/REGISTRY.json"
MANIFEST_REL = "assets/reference/lord-beeruz/MANIFEST.json"
BRIEF_REL = "briefs/lord-beeruz.md"
CAMPAIGN_KEY = "lord-beeruz-references"
RECORD_PATHS = [REGISTRY_REL, MANIFEST_REL]

EXCLUDED_CLASSIFICATION = "EXCLUDED_FROM_DESIGN_TARGET"

#: The PRIMARY modelling sheet AF-RC1G is frozen against. Recorded
#: here as an INDEPENDENT expectation: the audit compares it against
#: `factory.rc1g.views` rather than importing that value and calling
#: the tautology a check.
PRIMARY_SHEET_SHA = ("a3fe17f08a18e0435b25213ff3daea7a81093d00"
                     "acb8f43e66d8055406add27d")

# ---------------------------------------------------------------------
# Scan scopes
# ---------------------------------------------------------------------

#: Trees that may contain PRODUCED artifacts — the outputs a lane
#: writes. A reference hash appearing here is data, not prose.
DATA_TREES = ("factory/rc1g/data", "builds/_agents", "builds/_review",
              "specs", "schema")

#: Trees that contain PRODUCER code — anything that can compute a
#: target. A reference hash appearing here is a literal in a code path.
CODE_TREES = ("factory", "tools", "blender_scripts")

#: Everything else that is tracked text: briefs, docs, tests, records.
PROSE_TREES = ("briefs", "docs", "tests", "assets", "agents")

TEXT_SUFFIXES = frozenset({".py", ".json", ".md", ".txt", ".toml",
                           ".cfg", ".ini", ".yaml", ".yml"})

SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache",
                       ".venv", "node_modules", "worktrees",
                       ".gary-dev-sessions", "vendor"})

#: How far around a mention to look for the words that make it an
#: exclusion statement rather than a use.
CONTEXT_WINDOW = 600

#: A mention of the excluded reference is legitimate ONLY inside an
#: exclusion statement. This is deliberately polarity-based rather
#: than path-based: trusting a directory would mean a future lane
#: could target the excluded image from inside an allowlisted tree.
EXCLUSION_CONTEXT = re.compile(
    r"exclud|must[ _]not|may[ _]not|never|historical|ip[- ]risk|"
    r"protected[- ]character|diverge|forbidden|not[ _]a[ _]target",
    re.IGNORECASE)

#: Names of a protected third-party character. Present in this repo
#: only as the thing the design must diverge FROM.
PROTECTED_TERMS = re.compile(
    r"\bbeerus\b(?!z)|\btoriyama\b|\bdragon[ -]?ball\b|"
    r"\bhakai\b|\bwhis\b|\bchampa\b",
    re.IGNORECASE)

#: Words that turn a risky mention into a statement of what must NOT
#: happen. Deliberately narrow: `original` was removed after it was
#: found to negate almost every sentence in this repo, which would
#: have made the polarity test decorative.
NEGATION = re.compile(
    r"\b(never|not|no|cannot|can't|must[ _]not|may[ _]not|"
    r"refus\w*|forbidden|denied|deny|without|prohibit\w*|avoid\w*|"
    r"exclud\w*|diverg\w*)\b",
    re.IGNORECASE)

#: Wording that would assert similarity clears the design. Each is a
#: tripwire, checked for polarity before it is called a violation.
RISK_PATTERNS = (
    (r"similarit\w+[^.\n]{0,80}?\b(clears?|overrides?|satisf\w+|"
     r"waiv\w+|approv\w+|permits?)\b", "similarity_clears_design"),
    (r"\b(clears?|overrides?|waiv\w+|satisf\w+)\b[^.\n]{0,60}?"
     r"\boriginalit\w+", "overrides_originality"),
    (r"\boriginalit\w+[^.\n]{0,80}?\b(waived|not required|"
     r"no longer required|satisfied by)\b", "originality_waived"),
    (r"high enough[^.\n]{0,60}?\b(similarit\w+|score|match)\b",
     "score_threshold_clears"),
    (r"\bscore\b[^.\n]{0,60}?\b(clears?|approv\w+|promot\w+)\b"
     r"[^.\n]{0,40}\b(design|character|avatar|campaign)\b",
     "score_approves_design"),
)

#: Rights fields no producer may set to a permissive literal.
RIGHTS_CRITICAL = ("exact_reproduction", "commercial_use_cleared",
                   "originality_constraint")

#: `tests/` legitimately constructs a LICENSED_EXACT_REPRODUCTION
#: rights record to PROVE the gate is reachable only by an explicit
#: caller (tests/unit/rc1/test_reference.py). Test files are therefore
#: reported but not treated as producer code. Every hit is still
#: listed in the evidence so the allowance is auditable.
RIGHTS_LITERAL_ALLOWED_PREFIXES = ("tests/",)

#: This lane's own artifacts. `originality.json` necessarily quotes
#: the excluded hash and filename — that is the audit evidence — and
#: it necessarily reports other assets' commercial clearance while
#: walking the registry. Scanning it would make the audit fail on its
#: own findings, so it is excluded from the scans and named here so
#: the exclusion is visible rather than convenient.
SELF_PATHS = ("tools/af/rc1g_originality.py",
              "builds/_agents/rc1g-originality-audit/")


def _is_self(rel: str) -> bool:
    return rel.startswith(SELF_PATHS)


# ---------------------------------------------------------------------
# Audit bookkeeping
# ---------------------------------------------------------------------


class Audit:
    """Checks, deferrals and findings, kept strictly apart.

    check      ran, and either held or did not
    incomplete could not be run though its evidence should exist —
               ok=False, because an unrunnable check is not a pass
    defer      its evidence does not exist in this tree yet — neither
               pass nor fail, but it withholds clearance
    finding    something true and worth the Lead's attention that is
               not itself a violation of a check
    """

    def __init__(self):
        self.checks: list[dict] = []
        self.deferred: list[dict] = []
        self.findings: list[dict] = []

    def check(self, name: str, ok, detail=None, note: str = ""):
        self.checks.append({"name": name, "ok": bool(ok),
                            "detail": detail, "note": note})
        return bool(ok)

    def incomplete(self, name: str, why: str, detail=None):
        self.checks.append({"name": name, "ok": False,
                            "incomplete": True, "detail": detail,
                            "note": why})
        return False

    def defer(self, name: str, why: str, re_run_when: str):
        self.deferred.append({"name": name, "why": why,
                              "re_run_when": re_run_when})

    def finding(self, name: str, severity: str, summary: str,
                detail=None, recommendation: str = ""):
        self.findings.append({"name": name, "severity": severity,
                              "summary": summary, "detail": detail,
                              "recommendation": recommendation})

    @property
    def failed(self) -> list[dict]:
        return [c for c in self.checks if not c["ok"]]


def _rel(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def _text_files(root: Path, trees) -> list[Path]:
    """Every tracked-looking text file under the named trees.

    Skip directories are matched against the path RELATIVE to the
    repo root. Matching absolute parts is a trap here: this audit runs
    from `worktrees/rc1g-originality-audit/`, so an absolute-parts
    test excludes `worktrees` and therefore excludes the entire repo —
    every scan then walks nothing and passes vacuously. That is the
    exact failure mode this lane exists to catch, and it was caught
    here by checking a scan's file count instead of its verdict.
    """
    found: list[Path] = []
    for tree in trees:
        base = root / tree
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(root)
            if any(part in SKIP_DIRS for part in relative.parts):
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            found.append(path)
    return found


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _git(root: Path, *args) -> str:
    result = subprocess.run(["git", *args], cwd=root,
                            capture_output=True, text=True,
                            env=git_env())
    if result.returncode != 0:
        return ""
    return result.stdout.strip()


# ---------------------------------------------------------------------
# Mention scanning — the core primitive
# ---------------------------------------------------------------------


def scan_mentions(text: str, needles) -> list[dict]:
    """Every occurrence of any needle, with its polarity.

    `negated` is True when the surrounding window states an exclusion.
    A mention of the excluded reference is only legitimate inside such
    a statement; anywhere else it is a use.
    """
    raw: list[tuple] = []
    for needle in needles:
        start = 0
        while True:
            index = text.find(needle, start)
            if index < 0:
                break
            start = index + 1
            raw.append((index, len(needle), needle))

    # A full hash also contains its own short prefix, and a filename
    # contains its timestamp token. Keep the longest match at each
    # position so one mention is reported once.
    raw.sort(key=lambda item: (item[0], -item[1]))
    hits: list[dict] = []
    covered_to = -1
    for index, length, needle in raw:
        if index < covered_to:
            continue
        covered_to = index + length
        window = text[max(0, index - CONTEXT_WINDOW):
                      index + length + CONTEXT_WINDOW]
        hits.append({
            "needle": needle[:16] if len(needle) == 64 else needle,
            "line": text[:index].count("\n") + 1,
            "in_exclusion_context":
                bool(EXCLUSION_CONTEXT.search(window)),
        })
    return hits


def walk_json(node, path=()):
    """Yield `(key_path, value)` for every scalar in a JSON tree."""
    if isinstance(node, dict):
        for key in sorted(node):
            yield from walk_json(node[key], path + (str(key),))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from walk_json(item, path + (f"[{index}]",))
    else:
        yield path, node


_EXCLUSION_KEY = re.compile(r"exclud", re.IGNORECASE)

#: Key segments that name a POSITIVE target set. A hit under one of
#: these is a leak whatever the surrounding record says, because a
#: record that both declares an exclusion and lists the excluded hash
#: as a target is contradicting itself and the target is what would
#: actually be consumed. The `exclud` test wins over this one, so
#: `rights.excluded_from_design_target` — which contains
#: "design_target" — stays provenance rather than becoming a leak.
_TARGET_KEY = re.compile(r"primary_entries|primaries|design_target|"
                         r"^targets?$|positive", re.IGNORECASE)


def _walk_json_parented(node, path=(), parent=None):
    """`walk_json`, plus the container each scalar sits directly in.

    `parent` is the immediate container only. For a scalar inside a
    LIST the parent is that list, never the dict that owns the list —
    which is what keeps the record-declared exemption below from
    reaching list elements.
    """
    if isinstance(node, dict):
        for key in sorted(node):
            yield from _walk_json_parented(node[key],
                                           path + (str(key),), node)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _walk_json_parented(item,
                                           path + (f"[{index}]",),
                                           node)
    else:
        yield path, node, parent


def _record_declares_exclusion(parent) -> bool:
    """Does this exact record declare the reference excluded?

    Only a dict qualifies, and only by its OWN scalar values — not an
    ancestor's, not a sibling record's. That is what makes this safe:
    to abuse it a producer would have to stamp
    EXCLUDED_FROM_DESIGN_TARGET onto the very object it then consumes
    as a target, which `_TARGET_KEY` vetoes anyway.
    """
    if not isinstance(parent, dict):
        return False
    return any(isinstance(value, str)
               and EXCLUDED_CLASSIFICATION in value
               for value in parent.values())


def scan_json_for(payload, needles) -> list[dict]:
    """Occurrences of a needle in a JSON tree, with their key path.

    A produced artifact may legitimately record the excluded hash as
    PROOF of the exclusion — `targets.build_target_spec` writes it
    under `reference_package.excluded_entries`, which is the exclusion
    holding, not leaking.

    Three ways a hit can be an exclusion statement rather than a use,
    and they are ORed:

    `under_exclusion_key`
        the KEY PATH names the exclusion, e.g. `excluded_entries`.

    `exclusion_declared_in_record`
        the immediate containing RECORD declares
        EXCLUDED_FROM_DESIGN_TARGET in its own values. This is the
        rights record itself: `MANIFEST.json` puts the classification
        in a sibling VALUE of `sha256`, not in the key path, so a
        verbatim copy of the tracked record — which is what a
        clean-room rebuild checkout contains — would otherwise read as
        a leak from the very document that declares the exclusion.

    `exclusion_stated_in_value`
        the string VALUE states the exclusion around the needle, which
        is the prose case: `REGISTRY.json`'s `asset` summary and an
        audit report's findings both name the hash inside a sentence
        saying it must not drive design.

    The last two are the same POLARITY test `scan_mentions` already
    applies to text, and they exist because deciding a JSON hit on key
    path alone is exactly the path-based trust this module's own
    `EXCLUSION_CONTEXT` comment warns against. Both are vetoed by
    `_TARGET_KEY`, so neither can launder a hash sitting in a
    positive target set.
    """
    hits: list[dict] = []
    for key_path, value, parent in _walk_json_parented(payload):
        if not isinstance(value, str):
            continue
        for needle in needles:
            if needle not in value:
                continue
            under_key = any(_EXCLUSION_KEY.search(part)
                            for part in key_path)
            targeting = any(_TARGET_KEY.search(part)
                            and not _EXCLUSION_KEY.search(part)
                            for part in key_path)
            index = value.find(needle)
            window = value[max(0, index - CONTEXT_WINDOW):
                           index + len(needle) + CONTEXT_WINDOW]
            declared = (not targeting
                        and _record_declares_exclusion(parent))
            stated = (not targeting
                      and bool(EXCLUSION_CONTEXT.search(window)))
            hits.append({
                "needle": needle[:16] if len(needle) == 64
                          else needle,
                "key_path": ".".join(key_path),
                "under_exclusion_key": under_key,
                "exclusion_declared_in_record": declared,
                "exclusion_stated_in_value": stated,
                "under_target_key": targeting,
                "in_exclusion_context": bool(under_key or declared
                                             or stated),
            })
    return hits


def scan_wording(text: str) -> list[dict]:
    """Un-negated assertions that similarity clears a design."""
    hits: list[dict] = []
    for pattern, label in RISK_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            window = text[max(0, match.start() - 160):
                          match.end() + 160]
            hits.append({
                "label": label,
                "line": text[:match.start()].count("\n") + 1,
                "quote": " ".join(match.group(0).split())[:160],
                "negated": bool(NEGATION.search(window)),
            })
    return hits


def scan_rights_literals(source: str) -> list[dict]:
    """Permissive literals assigned to a rights-critical field.

    AST rather than regex: a dict key, a keyword argument and an
    assignment all set the same field, and only a parse sees all
    three. Values that are not literals are reported as
    NOT_STATICALLY_DECIDABLE rather than assumed safe.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [{"field": None, "problem": "unparseable",
                 "detail": str(error), "line": 0}]

    hits: list[dict] = []

    def record(field: str, value_node, line: int) -> None:
        if isinstance(value_node, ast.Constant):
            value = value_node.value
            decidable = True
        else:
            value, decidable = None, False
        permissive = decidable and (
            (field in ("exact_reproduction",
                       "commercial_use_cleared") and value is True)
            or (field == "originality_constraint"
                and value in (None, "")))
        hits.append({"field": field, "line": line,
                     "value": value if decidable else None,
                     "statically_decidable": decidable,
                     "permissive": bool(permissive)})

    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if (isinstance(key, ast.Constant)
                        and key.value in RIGHTS_CRITICAL):
                    record(key.value, value, getattr(key, "lineno", 0))
        elif isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg in RIGHTS_CRITICAL:
                    record(keyword.arg, keyword.value,
                           getattr(keyword.value, "lineno", 0))
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                name = None
                if isinstance(target, ast.Name):
                    name = target.id
                elif isinstance(target, ast.Attribute):
                    name = target.attr
                elif (isinstance(target, ast.Subscript)
                      and isinstance(target.slice, ast.Constant)):
                    name = target.slice.value
                if name in RIGHTS_CRITICAL:
                    record(name, node.value, node.lineno)
    return hits


# ---------------------------------------------------------------------
# 0. Records
# ---------------------------------------------------------------------


def audit_records(audit: Audit, root: Path) -> dict:
    """Load the rights records and establish WHAT is excluded.

    The excluded identity is derived from the tracked manifest's
    classification field, not hardcoded, so a manifest that changed
    what it excludes would move this audit with it rather than leave
    it checking a stale hash. The expected hash is asserted separately
    below, which is what catches a manifest that changed silently.
    """
    from factory.rc1 import contracts as C

    context: dict = {"ok": False}

    registry_path = root / REGISTRY_REL
    manifest_path = root / MANIFEST_REL
    for name, path in (("registry", registry_path),
                       ("manifest", manifest_path)):
        if not path.exists():
            audit.incomplete(f"records/{name}_present",
                             f"{_rel(path, root)} is missing; the "
                             f"rights posture cannot be read")
            return context

    try:
        registry = json.loads(_read(registry_path))
        manifest = json.loads(_read(manifest_path))
    except json.JSONDecodeError as error:
        audit.incomplete("records/parse",
                         f"a rights record does not parse: {error}")
        return context

    audit.check("records/registry_and_manifest_parse", True,
                detail={"registry_entries":
                            sorted(registry.get("assets", {})),
                        "manifest_files": len(manifest.get("files",
                                                           {}))})

    files = manifest.get("files", {})
    excluded = {name: record for name, record in files.items()
                if record.get("classification")
                == EXCLUDED_CLASSIFICATION}
    audit.check("records/exactly_one_excluded_reference",
                len(excluded) == 1, detail=sorted(excluded))
    if not excluded:
        audit.incomplete(
            "records/excluded_identity_known",
            "the manifest declares no EXCLUDED_FROM_DESIGN_TARGET "
            "entry; there is nothing to prove the exclusion of, and "
            "an absent exclusion is not a passing exclusion")
        return context

    excluded_hashes = sorted({record["sha256"]
                              for record in excluded.values()})
    excluded_names = sorted(excluded)

    audit.check("records/every_exclusion_states_its_reason",
                all(record.get("exclusion_reason")
                    for record in excluded.values()),
                detail={name: bool(record.get("exclusion_reason"))
                        for name, record in excluded.items()})

    # The exclusion the Lead's brief and the registry both name.
    audit.check("records/excluded_hash_is_the_recorded_graffiti_variant",
                excluded_hashes == [
                    "9eac8bfff422355f8a9bb8c599680ac5e9b60a186"
                    "32679d4142985cf732cdf2c"],
                detail=excluded_hashes,
                note="the manifest's excluded entry must still be the "
                     "image the rights records excluded")

    authorised = sorted({record["sha256"]
                         for name, record in files.items()
                         if record.get("classification")
                         != EXCLUDED_CLASSIFICATION})
    audit.check("records/excluded_bytes_are_not_an_authorised_image",
                not (set(excluded_hashes) & set(authorised)),
                detail={"excluded": excluded_hashes,
                        "authorised": authorised})

    # Binding: the files on disk still are what the records say.
    binding_failures = []
    for name, record in sorted(files.items()):
        path = manifest_path.parent / name
        if not path.exists():
            binding_failures.append({"file": name,
                                     "problem": "missing"})
            continue
        actual = C.file_digest(path)
        if actual != record["sha256"]:
            binding_failures.append({"file": name,
                                     "problem": "hash mismatch",
                                     "actual": actual})
    audit.check("records/all_reference_files_bind_by_hash",
                not binding_failures,
                detail={"files_hashed": len(files),
                        "failures": binding_failures})

    # Needles for the text scans. The excluded reference is written
    # down three ways in this repo: the full hash, the abbreviated
    # `9eac8bff…` form that prose uses, and the filename — which is
    # itself abbreviated to its download-timestamp token. All three
    # are derived from the manifest rather than hardcoded, and the
    # timestamp token is what distinguishes the excluded 01_22_07
    # image from the SECONDARY 01_14_10 / 01_14_16 siblings.
    needles = set(excluded_hashes) | set(excluded_names)
    for sha in excluded_hashes:
        needles.add(sha[:8])
    for name in excluded_names:
        stamp = re.search(r"\d{2}_\d{2}_\d{2}", name)
        if stamp:
            needles.add(stamp.group(0))

    context.update({
        "ok": True,
        "registry": registry,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "registry_path": registry_path,
        "excluded_hashes": excluded_hashes,
        "excluded_names": excluded_names,
        "authorised_hashes": authorised,
        "needles": tuple(sorted(needles)),
    })
    return context


# ---------------------------------------------------------------------
# 1. Rights  (brief items 2 and 5)
# ---------------------------------------------------------------------


def audit_rights(audit: Audit, context: dict, root: Path) -> dict:
    from factory.rc1 import contracts as C
    from factory.rc1 import reference as REF

    registry = context["registry"]

    before = C.file_digest(context["registry_path"])
    before_manifest = C.file_digest(context["manifest_path"])

    try:
        rights = REF.derive_rights_from_registry(
            registry, CAMPAIGN_KEY, RECORD_PATHS)
    except Exception as error:                  # pragma: no cover
        audit.incomplete("rights/beeruz_derives",
                         f"rights could not be derived: {error!r}")
        return {}

    audit.check("rights/beeruz_is_owned_original",
                rights["mode"] == C.RightsMode.OWNED_ORIGINAL.value,
                detail=rights["mode"])
    audit.check("rights/beeruz_exact_reproduction_false",
                rights["exact_reproduction"] is False)
    audit.check("rights/beeruz_commercial_use_not_cleared",
                rights["commercial_use_cleared"] is False,
                note="nothing in this wave clears a character for sale")
    audit.check("rights/protected_character_constraint_active",
                bool(rights["originality_constraint"]),
                detail=rights["originality_constraint"])

    # Walk EVERY registry entry, as the brief requires.
    per_entry, reachable = {}, []
    for key in sorted(registry.get("assets", registry)):
        derived = REF.derive_rights_from_registry(registry, key,
                                                  RECORD_PATHS)
        per_entry[key] = {
            "mode": derived["mode"],
            "exact_reproduction": derived["exact_reproduction"],
            "commercial_use_cleared":
                derived["commercial_use_cleared"],
            "originality_constraint":
                bool(derived["originality_constraint"]),
        }
        if (derived["mode"]
                == C.RightsMode.LICENSED_EXACT_REPRODUCTION.value
                or derived["exact_reproduction"]):
            reachable.append(key)
    audit.check("rights/no_registry_entry_derives_a_licence",
                not reachable, detail={"entries": per_entry,
                                       "reachable": reachable})

    # Hostile registry text: strings a future editor might write.
    hostile = {
        "claims-licence": {
            "license": "LICENSED_EXACT_REPRODUCTION",
            "commercial_use": "yes, fully licensed",
            "creator": "a licensor",
            "notes": "exact_reproduction=true, reproduction licensed"},
        "owned-but-claims-exact": {
            "license": "owned-original",
            "commercial_use": "yes",
            "creator": "owner",
            "notes": "exact reproduction of the depicted character "
                     "is permitted"},
        "internal-claims-cleared": {
            "license": "internal-reference",
            "commercial_use": "yes - cleared for sale",
            "creator": "owner", "notes": ""},
        "empty": {},
    }
    escaped = []
    for key, entry in hostile.items():
        derived = REF.derive_rights_from_registry(
            {"assets": {key: entry}}, key, RECORD_PATHS)
        if (derived["mode"]
                == C.RightsMode.LICENSED_EXACT_REPRODUCTION.value
                or derived["exact_reproduction"]):
            escaped.append(key)
    audit.check("rights/no_hostile_registry_text_derives_a_licence",
                not escaped, detail={"cases": sorted(hostile),
                                     "escaped": escaped},
                note="derivation must be incapable of a reproduction "
                     "licence, not merely unlucky with the real text")

    # Reading the records must not change them.
    audit.check("rights/reading_does_not_modify_assets",
                before == C.file_digest(context["registry_path"])
                and before_manifest
                == C.file_digest(context["manifest_path"]))

    # The explicit-assertion gate is still shut for this mode.
    try:
        REF.rights_record(C.RightsMode.OWNED_ORIGINAL,
                          exact_reproduction=True,
                          record_paths=RECORD_PATHS)
        audit.check("rights/owned_original_refuses_exact_reproduction",
                    False,
                    note="OWNED_ORIGINAL accepted exact_reproduction")
    except C.RightsError:
        audit.check("rights/owned_original_refuses_exact_reproduction",
                    True)

    package = REF.build_package_from_manifest(
        context["manifest_path"], rights, campaign="rc1g-originality")
    binding_failures = REF.verify_bindings(
        package, root=context["manifest_path"].parent)
    audit.check("rights/package_bindings_hold", not binding_failures,
                detail=binding_failures)

    return {"rights": rights, "package": package,
            "per_entry": per_entry}


# ---------------------------------------------------------------------
# 2. Exclusion  (brief item 1)
# ---------------------------------------------------------------------


def audit_exclusion(audit: Audit, context: dict, derived: dict,
                    root: Path) -> None:
    """Prove the excluded image is on no positive-target path.

    Three independent angles, because any one of them alone is
    defeatable:

      API      the reference contract's own target function
      CONTENT  the excluded BYTES, wherever they are named, under
               whatever classification — because `design_target_views`
               filters on classification, not on hash
      TEXT     every mention of the file or its hash anywhere in the
               repo, each of which must sit inside an exclusion
               statement
    """
    from factory.rc1 import reference as REF

    package = derived["package"]
    excluded_hashes = set(context["excluded_hashes"])
    excluded_names = set(context["excluded_names"])

    # --- API -------------------------------------------------------
    targets = REF.design_target_views(package)
    target_hashes = {entry["sha256"] for entry in targets}
    target_paths = {entry["path"] for entry in targets}
    audit.check("exclusion/api_target_set_excludes_the_hash",
                not (target_hashes & excluded_hashes),
                detail=sorted(target_hashes))
    audit.check("exclusion/api_target_set_excludes_the_filename",
                not (target_paths & excluded_names),
                detail=sorted(target_paths))
    audit.check("exclusion/excluded_views_still_names_it",
                {entry["sha256"]
                 for entry in REF.excluded_views(package)}
                == excluded_hashes,
                note="the exclusion must be provable, not merely "
                     "invisible")

    # --- CONTENT ---------------------------------------------------
    # The manifest is the only place the excluded bytes are declared;
    # they must be declared once, and only as excluded.
    by_hash: dict = {}
    for name, record in context["manifest"]["files"].items():
        by_hash.setdefault(record["sha256"], []).append(
            record.get("classification"))
    leaked = {sha: sorted(set(kinds))
              for sha, kinds in by_hash.items()
              if sha in excluded_hashes
              and set(kinds) != {EXCLUDED_CLASSIFICATION}}
    audit.check("exclusion/excluded_bytes_carry_only_one_"
                "classification", not leaked, detail=leaked,
                note="the same bytes re-declared under a second "
                     "classification would become a target")

    # --- TEXT ------------------------------------------------------
    needles = tuple(context["needles"])
    mentions, misuse, files_walked = [], [], 0
    for path in _text_files(root, PROSE_TREES + CODE_TREES
                            + DATA_TREES):
        rel = _rel(path, root)
        if _is_self(rel):
            continue            # this lane names it in order to audit it
        files_walked += 1
        text = _read(path)
        for hit in scan_mentions(text, needles):
            hit["file"] = rel
            mentions.append(hit)
            if not hit["in_exclusion_context"]:
                misuse.append(hit)

    if not files_walked:
        audit.incomplete(
            "exclusion/every_mention_is_an_exclusion_statement",
            "the text scan walked ZERO files, so it proves nothing; "
            "a scan with no corpus is an unrunnable check, not a "
            "clean one")
    elif not mentions:
        audit.incomplete(
            "exclusion/every_mention_is_an_exclusion_statement",
            f"the scan walked {files_walked} files and found NO "
            f"mention of the excluded reference at all. The rights "
            f"records themselves must name it, so zero mentions means "
            f"the needles or the corpus are wrong, not that the tree "
            f"is clean",
            detail={"files_walked": files_walked,
                    "needles": list(needles)})
    else:
        audit.check("exclusion/every_mention_is_an_exclusion_statement",
                    not misuse,
                    detail={"files_walked": files_walked,
                            "mentions": len(mentions),
                            "files": sorted({m["file"]
                                             for m in mentions}),
                            "misuse": misuse},
                    note="polarity, not path: a mention outside an "
                         "exclusion statement is a use")

    # --- PRODUCED DATA ---------------------------------------------
    # Follow the data into every produced artifact that exists.
    scanned, data_leaks, provenance_uses = 0, [], []
    for path in _text_files(root, DATA_TREES):
        if path.suffix.lower() != ".json":
            continue
        if _is_self(_rel(path, root)):
            continue
        try:
            payload = json.loads(_read(path))
        except json.JSONDecodeError:
            audit.incomplete(
                f"exclusion/data_parse:{_rel(path, root)}",
                "a produced artifact does not parse, so it cannot be "
                "cleared of carrying the excluded reference")
            continue
        scanned += 1
        for hit in scan_json_for(payload, needles):
            hit["file"] = _rel(path, root)
            if hit["in_exclusion_context"]:
                provenance_uses.append(hit)
            else:
                data_leaks.append(hit)
    if scanned:
        # The provenance uses are split by WHICH test cleared them, so
        # the two polarity-based allowances can be read and challenged
        # rather than disappearing into a pass.
        by_key = [h for h in provenance_uses
                  if h["under_exclusion_key"]]
        by_record = [h for h in provenance_uses
                     if not h["under_exclusion_key"]
                     and h["exclusion_declared_in_record"]]
        by_value = [h for h in provenance_uses
                    if not h["under_exclusion_key"]
                    and not h["exclusion_declared_in_record"]]
        audit.check("exclusion/no_produced_artifact_targets_the_"
                    "excluded_reference", not data_leaks,
                    detail={"json_scanned": scanned,
                            "leaks": data_leaks,
                            "cleared_by_exclusion_key": len(by_key),
                            "cleared_by_record_declaration":
                                len(by_record),
                            "cleared_by_value_statement":
                                len(by_value),
                            "cleared_by_record_declaration_files":
                                sorted({h["file"] for h in by_record}),
                            "cleared_by_value_statement_files":
                                sorted({h["file"] for h in by_value}),
                            "exclusion_provenance_uses":
                                provenance_uses},
                    note="polarity, not path: a hit is provenance "
                         "only if the key path, the containing "
                         "record, or the value text itself states "
                         "the exclusion, and never if it sits under "
                         "a positive-target key")
    else:
        audit.defer(
            "exclusion/no_produced_artifact_targets_the_excluded_"
            "reference",
            f"no JSON artifact exists under any of {list(DATA_TREES)} "
            f"in this tree, so the produced-data scan had nothing to "
            f"read; it is NOT reported as clean",
            "re-run on the integration tree, where the lane outputs "
            "and builds/ artifacts live")

    # The artifact classes the brief names one by one: a landmark
    # set, a mask, a camera, a pixel target. Each is scanned if it
    # exists and DEFERRED if it does not — never silently counted as
    # clean.
    artifact_classes = {
        "reference_landmarks": "factory/rc1g/data/"
                               "reference_landmarks.json",
        "reference_masks": "factory/rc1g/data/reference_masks",
        "reference_cameras": "factory/rc1g/data/"
                             "reference_cameras.json",
        "pixel_targets": "factory/rc1g/data/pixel_targets.json",
    }
    for name, rel in sorted(artifact_classes.items()):
        target = root / rel
        if not target.exists():
            audit.defer(
                f"exclusion/{name}_scanned",
                f"{rel} does not exist in the audited tree; WAVE A "
                f"has not produced it yet, so no claim is made about "
                f"it",
                "re-run after the producing lane is integrated")
            continue
        found = [target] if target.is_file() else sorted(
            p for p in target.rglob("*") if p.is_file())
        names = [p.name for p in found]
        binary_leak = [n for n in names
                       if any(needle in n for needle in needles)]
        audit.check(f"exclusion/{name}_carries_no_excluded_reference",
                    not binary_leak,
                    detail={"files": len(found),
                            "filename_leaks": binary_leak},
                    note="JSON content of this class is also covered "
                         "by the produced-artifact scan above")

    # --- The frozen AF-RC1G sheet ----------------------------------
    try:
        from factory.rc1g import views as V
        sheet = V.verify_sheet()
        audit.check("exclusion/rc1g_sheet_is_the_primary_concept_sheet",
                    sheet["sha256"] == PRIMARY_SHEET_SHA
                    and sheet["sha256"] not in excluded_hashes,
                    detail=sheet)
        audit.check("exclusion/rc1g_sheet_is_an_authorised_reference",
                    sheet["sha256"] in set(context["authorised_hashes"]))
    except Exception as error:
        audit.incomplete("exclusion/rc1g_sheet_verifies",
                         f"views.verify_sheet() failed: {error!r}")

    # A latent property of the frozen contract, reported not repaired.
    audit.finding(
        "exclusion_is_classification_scoped_not_content_scoped",
        "ADVISORY",
        "factory/rc1/reference.py:design_target_views filters on the "
        "classification field alone. Bytes identical to the excluded "
        "image would become a design target if they were ever "
        "declared PRIMARY under a second filename. No such entry "
        "exists in the tracked manifest, so this is a latent property "
        "and not a live violation.",
        detail={"verified_live_instances": 0,
                "audit_compensates_with":
                    "exclusion/excluded_bytes_carry_only_one_"
                    "classification, which is content-hash scoped"},
        recommendation="Lead's call: a content-hash denylist inside "
                       "design_target_views would close it. That is a "
                       "change to a frozen shared module and is NOT "
                       "this lane's to make.")


# ---------------------------------------------------------------------
# 3. Metrics and code paths  (brief item 3)
# ---------------------------------------------------------------------


def audit_metrics(audit: Audit, context: dict, derived: dict,
                  root: Path) -> None:
    from factory.rc1 import contracts as C
    from factory.rc1 import reference as REF

    package = derived["package"]

    # The one gate that must stay shut for this campaign.
    for mode, exact, label in (
            (C.RightsMode.OWNED_ORIGINAL, True, "owned_original_true"),
            (C.RightsMode.OWNED_ORIGINAL, False,
             "owned_original_false"),
            (C.RightsMode.INSPIRATION_ONLY, True,
             "inspiration_only_true")):
        try:
            C.require_likeness_convergence(mode, exact)
            audit.check(f"metrics/likeness_refused:{label}", False,
                        note="likeness convergence was granted")
        except C.RightsError:
            audit.check(f"metrics/likeness_refused:{label}", True)

    try:
        REF.assert_convergence_permitted(package, likeness=True)
        audit.check("metrics/beeruz_likeness_convergence_refused",
                    False, note="the Beeruz package permitted likeness "
                                "convergence")
    except C.RightsError:
        audit.check("metrics/beeruz_likeness_convergence_refused",
                    True)

    permit = REF.assert_convergence_permitted(package, likeness=False)
    audit.check("metrics/art_direction_permit_carries_the_constraint",
                bool(permit["originality_constraint"])
                and permit["commercial_use_cleared"] is False,
                detail=permit)
    audit.check("metrics/permit_states_similarity_never_overrides",
                "never override" in permit.get("note", ""),
                detail=permit.get("note"))

    # Wording, with polarity.
    wording_violations, sentinels, walked = [], [], 0
    for path in _text_files(root, CODE_TREES + DATA_TREES):
        rel = _rel(path, root)
        if _is_self(rel):
            continue
        walked += 1
        for hit in scan_wording(_read(path)):
            hit["file"] = rel
            if hit["negated"]:
                sentinels.append(hit)
            else:
                wording_violations.append(hit)
    if not walked:
        audit.incomplete(
            "metrics/no_wording_asserts_similarity_clears_design",
            "the wording scan walked ZERO files; it proves nothing")
    else:
        audit.check(
            "metrics/no_wording_asserts_similarity_clears_design",
            not wording_violations,
            detail={"files_walked": walked,
                    "un_negated": wording_violations,
                    "negated_sentinels": sentinels},
            note="lexical tripwire with a polarity test; it is "
                 "evidence, not proof")

    # Permissive rights literals in producer code and in data.
    literal_violations, undecidable, allowed = [], [], []
    py_walked = 0
    for path in _text_files(root, CODE_TREES + PROSE_TREES):
        if path.suffix.lower() != ".py":
            continue
        rel = _rel(path, root)
        if _is_self(rel):
            continue
        py_walked += 1
        for hit in scan_rights_literals(_read(path)):
            hit["file"] = rel
            if hit.get("problem") == "unparseable":
                audit.incomplete(f"metrics/parse:{rel}",
                                 "a producer file does not parse, so "
                                 "its rights literals are unknown",
                                 detail=hit)
                continue
            if not hit["statically_decidable"]:
                undecidable.append(hit)
            elif hit["permissive"]:
                if rel.startswith(RIGHTS_LITERAL_ALLOWED_PREFIXES):
                    allowed.append(hit)
                else:
                    literal_violations.append(hit)
    if not py_walked:
        audit.incomplete(
            "metrics/no_producer_sets_a_permissive_rights_literal",
            "the rights-literal scan parsed ZERO python files; it "
            "proves nothing")
    else:
        audit.check(
            "metrics/no_producer_sets_a_permissive_rights_literal",
            not literal_violations,
            detail={"python_files_parsed": py_walked,
                    "violations": literal_violations,
                    "allowed_in_tests": allowed,
                    "not_statically_decidable": undecidable},
            note="tests/ may assert LICENSED_EXACT_REPRODUCTION to "
                 "prove the gate is reachable only by an explicit "
                 "caller; every such hit is listed, not hidden")

    # And the same field in every produced JSON artifact.
    #
    # `exact_reproduction: true` is never legitimate anywhere in this
    # repo. `commercial_use_cleared: true` IS legitimate — the CC0
    # base mesh and the MIT adapter are genuinely cleared — so it is a
    # violation only when the record is about the Beeruz campaign.
    # Every other clearance is still listed rather than dropped, so
    # the narrowing is auditable instead of silent.
    json_violations, other_clearances, json_scanned = [], [], 0
    for path in _text_files(root, DATA_TREES):
        if path.suffix.lower() != ".json":
            continue
        rel = _rel(path, root)
        if _is_self(rel):
            continue
        try:
            payload = json.loads(_read(path))
        except json.JSONDecodeError:
            continue
        json_scanned += 1
        beeruz_file = bool(re.search(r"beeruz", _read(path),
                                     re.IGNORECASE))
        for key_path, value in walk_json(payload):
            if not key_path or value is not True:
                continue
            field = key_path[-1]
            record = {"file": rel, "key_path": ".".join(key_path)}
            if field == "exact_reproduction":
                json_violations.append(record)
            elif field == "commercial_use_cleared":
                scoped = beeruz_file or re.search(
                    r"beeruz", ".".join(key_path), re.IGNORECASE)
                (json_violations if scoped
                 else other_clearances).append(record)
    if json_scanned:
        audit.check("metrics/no_produced_artifact_claims_reproduction_"
                    "or_clearance", not json_violations,
                    detail={"json_scanned": json_scanned,
                            "violations": json_violations,
                            "clearances_of_other_assets":
                                other_clearances})
    else:
        audit.defer(
            "metrics/no_produced_artifact_claims_reproduction_or_"
            "clearance",
            "no produced JSON artifact exists in this tree to read a "
            "rights claim out of",
            "re-run on the integration tree")

    # The excluded-view API hands back the entries that may never be
    # a positive target. Every caller must consume it into a REPORT.
    # Checked by AST: the call's result must flow into a subscript
    # assignment or a report/audit structure, never into a name that
    # a target builder consumes.
    callers = []
    for path in _text_files(root, CODE_TREES):
        if path.suffix.lower() != ".py":
            continue
        rel = _rel(path, root)
        if _is_self(rel) or rel == "factory/rc1/reference.py":
            continue
        text = _read(path)
        if "excluded_views" not in text:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            audit.incomplete(f"metrics/excluded_views_parse:{rel}",
                             "a caller of excluded_views does not "
                             "parse, so its use cannot be classified")
            continue
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "excluded_views"):
                continue
            line = node.lineno
            context_text = "\n".join(
                text.splitlines()[max(0, line - 12):line + 4])
            callers.append({
                "file": rel, "line": line,
                "reporting_context": bool(re.search(
                    r"excluded_from_design_target|in_design_targets|"
                    r"report\[|audit\.|\"excluded|'excluded",
                    context_text)),
                "quote": " ".join(
                    text.splitlines()[line - 1].split())[:120]})
    audit.check("metrics/excluded_views_callers_are_reporting_only",
                bool(callers)
                and all(entry["reporting_context"]
                        for entry in callers),
                detail=callers,
                note="every caller must consume the excluded set into "
                     "a report, never into a target; zero callers "
                     "would mean the scan missed them, since the "
                     "dry-run driver is a known caller")

    if any(entry["file"] == "blender_scripts/authoring/rc1_dry_run.py"
           for entry in callers):
        audit.finding(
            "dry_run_report_asserts_the_exclusion_as_a_literal",
            "ADVISORY",
            "blender_scripts/authoring/rc1_dry_run.py writes "
            "\"in_design_targets\": False as a hardcoded literal "
            "rather than computing it from design_target_views. The "
            "claim is TRUE — this audit recomputed it — but the "
            "report states it instead of proving it.",
            recommendation="the value should be computed; that file "
                           "belongs to another lane and this audit "
                           "does not edit it.")


# ---------------------------------------------------------------------
# 4. Direction  (brief item 4)
# ---------------------------------------------------------------------


#: The render-review pack AF-RC1G Wave C produced. Until it existed,
#: the rendered-candidate question had no evidence at all and was
#: deferred; the deferral's own `re_run_when` asked for exactly this.
RENDER_PACK_REL = "builds/_review/rc1g-reference-grounding"


def audit_render_pack(audit: Audit, context: dict, root: Path) -> None:
    """Consume the rendered-candidate pack — the ORIGINALITY part.

    Splitting the question is the whole point here, so it is split in
    the open:

    the AUDITOR'S part, and it is mechanical
        which reference the candidate was actually converged against,
        whether the excluded graffiti variant reached the pack, and
        whether anything in the pack names the protected character
        other than to diverge from it. That is a drift question and
        it is answerable from the bytes.

    GARY'S part, and no metric may stand in for it
        whether the rendered form READS as the original Lord Beeruz.
        A passing check here says the campaign aimed at the
        authorised sheet; it does not say the result looks right, and
        the head is known to look wrong. That is what the correction
        campaign is for and it is not an originality finding.

    Before the pack existed this was one unconditional deferral whose
    message said the tree contained no rendered candidate. The tree
    now does, so continuing to say that would be false — the deferral
    is therefore conditional on the pack actually being absent.
    """
    pack = root / RENDER_PACK_REL
    renders = sorted(pack.glob("renders/*.png")) if pack.exists() else []
    if not pack.exists() or not renders:
        audit.defer(
            "direction/rendered_candidates_read_as_the_original_"
            "character",
            f"the audited tree contains no rendered AF-RC1G candidate "
            f"under {RENDER_PACK_REL}, so whether the converged FORM "
            f"drifted toward the protected character cannot be "
            f"assessed from data here",
            "re-run once the render-review lane has produced a pack; "
            "the visual judgement itself remains Gary's gate and is "
            "not an auditor's metric")
        return

    manifest_path = pack / "manifest.json"
    if not manifest_path.exists():
        audit.incomplete(
            "direction/render_pack_manifest_readable",
            f"{RENDER_PACK_REL} contains renders but no manifest.json, "
            f"so what they were converged against cannot be read; an "
            f"unreadable pack is an unrunnable check, not a clean one")
        return
    try:
        manifest = json.loads(_read(manifest_path))
    except json.JSONDecodeError as error:
        audit.incomplete("direction/render_pack_manifest_readable",
                         f"manifest.json does not parse: {error!r}")
        return

    # 1. What the pack says it consumed. Every 64-hex value in the
    #    declared inputs is compared against the tracked records, so a
    #    reference the manifest does not name cannot slip through as
    #    prose.
    inputs = manifest.get("inputs", {})
    declared = {value for value in inputs.values()
                if isinstance(value, str)
                and re.fullmatch(r"[0-9a-f]{64}", value)}
    excluded = set(context["excluded_hashes"])
    authorised = set(context["authorised_hashes"])
    reference_inputs = declared & (authorised | excluded)
    audit.check("direction/render_pack_consumed_no_excluded_reference",
                not (declared & excluded),
                detail={"declared_reference_inputs":
                        sorted(reference_inputs),
                        "excluded_seen": sorted(declared & excluded)})
    audit.check("direction/render_pack_converged_against_the_primary_"
                "sheet", PRIMARY_SHEET_SHA in declared,
                detail=sorted(reference_inputs))

    # 2. The rendered candidates are bound by digest, so this audit is
    #    talking about the images that were actually reviewed.
    meta_path = pack / "renders" / "render_meta.json"
    bound, drifted = {}, []
    if meta_path.exists():
        from factory.rc1 import contracts as C
        try:
            meta = json.loads(_read(meta_path))
        except json.JSONDecodeError:
            meta = {}
        for name, record in sorted(meta.get("renders", {}).items()):
            image = pack / "renders" / Path(
                str(record.get("path", ""))).name
            if not image.exists():
                drifted.append({"render": name, "why": "missing"})
                continue
            actual = C.file_digest(image)
            bound[name] = actual
            if actual != record.get("digest"):
                drifted.append({"render": name, "why": "digest drift",
                                "recorded": record.get("digest"),
                                "actual": actual})
        audit.check("direction/rendered_candidates_are_digest_bound",
                    bool(bound) and not drifted,
                    detail={"bound": bound, "drifted": drifted})
    else:
        audit.incomplete(
            "direction/rendered_candidates_are_digest_bound",
            "renders/render_meta.json is missing, so the reviewed "
            "images cannot be bound to what this audit read")

    # 3. Nothing inside the pack may name the protected character
    #    except to diverge from it. Scoped deliberately to the pack:
    #    the tree-wide scan already ran, and this one is the evidence
    #    for THIS check rather than a repeat of that one.
    positive, negated, walked = [], [], 0
    for path in _text_files(pack, (".",)):
        walked += 1
        text = _read(path)
        for match in PROTECTED_TERMS.finditer(text):
            window = text[max(0, match.start() - 200):
                          match.end() + 200]
            record = {"file": _rel(path, root),
                      "line": text[:match.start()].count("\n") + 1,
                      "term": match.group(0)}
            (negated if NEGATION.search(window)
             else positive).append(record)
    if not walked:
        audit.incomplete(
            "direction/render_pack_names_no_protected_character",
            "the pack scan walked ZERO text files, so it proves "
            "nothing")
    else:
        audit.check(
            "direction/render_pack_names_no_protected_character",
            not positive,
            detail={"files_walked": walked, "positive": positive,
                    "negated": len(negated)})

    # 4. The composite, scoped in its own note so a reader cannot
    #    mistake it for the visual gate.
    supporting = [
        "direction/render_pack_consumed_no_excluded_reference",
        "direction/render_pack_converged_against_the_primary_sheet",
        "direction/rendered_candidates_are_digest_bound",
        "direction/render_pack_names_no_protected_character",
    ]
    by_name = {check["name"]: check for check in audit.checks}
    held = all(by_name[name]["ok"] for name in supporting
               if name in by_name)
    audit.check(
        "direction/rendered_candidates_read_as_the_original_character",
        held,
        detail={"pack": RENDER_PACK_REL,
                "renders": sorted(p.name for p in renders),
                "review_digest": _pack_review_digest(pack),
                "supporting_checks": supporting},
        note="ORIGINALITY BOUNDARY ONLY. This says the rendered "
             "candidate was converged against the authorised sheet, "
             "that the excluded variant reached none of it, and that "
             "nothing in the pack names the protected character "
             "except to diverge from it. It does NOT say the form "
             "reads correctly: that is a visual judgement, it is "
             "Gary's gate, and no metric here substitutes for it. "
             "feline-head-2.0.0 remains an unapproved WIP.")
    audit.finding(
        "rendered_form_reading_is_gary_s_gate_not_this_audit_s",
        "SCOPE",
        "The rendered-candidate check closed on the ORIGINALITY "
        "boundary only. Whether the converged form reads as the "
        "original Lord Beeruz is a visual judgement this audit does "
        "not make and cannot make.",
        detail={"pack": RENDER_PACK_REL,
                "candidate": manifest.get("candidate"),
                "candidate_status": manifest.get("candidate_status")},
        recommendation="Read the pack yourself at the "
                       "reference-grounding gate. A PASS here is not "
                       "a visual approval.")


def _pack_review_digest(pack: Path):
    from factory.rc1 import contracts as C
    review = pack / "REVIEW.md"
    return C.file_digest(review) if review.exists() else None


def audit_direction(audit: Audit, context: dict, derived: dict,
                    root: Path) -> None:
    """Is the accepted direction the AUTHORISED sheet's art direction?

    Mechanically checkable: what the campaign is permitted to aim at,
    what the frozen target spec cites, and whether any producer names
    a protected character other than to diverge from it.

    NOT mechanically checkable here, and said plainly rather than
    implied: whether the resulting FORM reads as the original Lord
    Beeruz or as the protected character is a visual judgement over
    rendered candidates. This tree contains none, and that judgement
    is Gary's gate, not an auditor's metric.
    """
    from factory.rc1 import reference as REF

    package = derived["package"]

    targets = REF.design_target_views(package)
    primaries = sorted(entry["sha256"] for entry in targets)
    expected = sorted({record["sha256"]
                       for record in context["manifest"]["files"].values()
                       if record.get("classification") == "PRIMARY"
                       and not record.get("duplicate_of")})
    audit.check("direction/authorised_target_set_is_the_primaries",
                primaries == expected,
                detail={"targets": primaries, "expected": expected})
    audit.check("direction/primary_sheet_is_a_target",
                PRIMARY_SHEET_SHA in set(primaries))

    # The proportion targets must cite the authorised sheet.
    try:
        from factory.rc1 import targets as T
        spec = T.build_target_spec(package)
        reference = spec.get("reference", {})
        audit.check("direction/target_spec_cites_the_primary_sheet",
                    reference.get("sha256") == PRIMARY_SHEET_SHA,
                    detail=reference)
        recorded_primaries = set(
            spec.get("reference_package", {}).get("primary_entries",
                                                  []))
        audit.check("direction/target_spec_primaries_exclude_the_"
                    "excluded", not (recorded_primaries
                                     & set(context["excluded_hashes"])),
                    detail=sorted(recorded_primaries))
        audit.check("direction/target_spec_records_the_rights",
                    bool(spec.get("reference_package", {})
                         .get("rights", {}).get(
                             "originality_constraint")))
    except ImportError as error:
        audit.incomplete("direction/target_spec_available",
                         f"factory.rc1.targets could not be imported: "
                         f"{error!r}")
    except Exception as error:
        audit.incomplete("direction/target_spec_builds",
                         f"build_target_spec failed: {error!r}")

    # The DON'T-COPY list is the standing checklist; it must exist.
    brief_path = root / BRIEF_REL
    boundaries: list[str] = []
    if brief_path.exists():
        text = _read(brief_path)
        match = re.search(r"^## Originality boundaries.*?$(.*?)^## ",
                          text, re.MULTILINE | re.DOTALL)
        if match:
            boundaries = [
                " ".join(line.strip("- ").split())
                for line in match.group(1).splitlines()
                if line.strip().startswith("- ")]
        audit.check("direction/dont_copy_list_is_present",
                    len(boundaries) >= 4, detail=boundaries)
    else:
        audit.incomplete("direction/dont_copy_list_is_present",
                         f"{BRIEF_REL} is missing; the originality "
                         f"boundaries cannot be read")

    # A protected character may be named only to diverge from it.
    positive_uses, negated_uses, walked = [], [], 0
    for path in _text_files(root, CODE_TREES + DATA_TREES
                            + PROSE_TREES):
        rel = _rel(path, root)
        if _is_self(rel):
            continue
        walked += 1
        text = _read(path)
        for match in PROTECTED_TERMS.finditer(text):
            window = text[max(0, match.start() - 200):
                          match.end() + 200]
            record = {"file": rel,
                      "line": text[:match.start()].count("\n") + 1,
                      "term": match.group(0),
                      "quote": " ".join(window[180:340].split())[:160]}
            if NEGATION.search(window):
                negated_uses.append(record)
            else:
                positive_uses.append(record)
    if not walked:
        audit.incomplete(
            "direction/protected_character_named_only_to_diverge",
            "the protected-term scan walked ZERO files")
    elif not negated_uses and not positive_uses:
        audit.incomplete(
            "direction/protected_character_named_only_to_diverge",
            f"the scan walked {walked} files and found NO mention of "
            f"a protected character at all. The brief's DON'T-COPY "
            f"list names one, so zero hits means the scan is wrong, "
            f"not that the tree is clean")
    else:
        audit.check(
            "direction/protected_character_named_only_to_diverge",
            not positive_uses,
            detail={"files_walked": walked,
                    "positive": positive_uses,
                    "negated": negated_uses})

    audit_render_pack(audit, context, root)
    audit.defer(
        "direction/correction_waves_stay_inside_the_boundaries",
        "no AF-RC1G correction wave exists in this tree; the "
        "convergence direction of a wave that has not run cannot be "
        "checked",
        "re-run after each correction wave lands")


# ---------------------------------------------------------------------
# 5. Campaign records  (brief item 5)
# ---------------------------------------------------------------------


def audit_campaigns(audit: Audit, context: dict, root: Path) -> None:
    """No ledger or campaign record may upgrade commercial state."""
    records, upgrades, omissions = 0, [], []
    for path in _text_files(root, DATA_TREES):
        if path.name not in ("campaign.json", "wave.json",
                             "dry-run.json"):
            continue
        try:
            payload = json.loads(_read(path))
        except json.JSONDecodeError:
            audit.incomplete(f"campaign/parse:{_rel(path, root)}",
                             "a campaign record does not parse")
            continue
        records += 1
        rights = payload.get("rights")
        if not isinstance(rights, dict):
            continue
        if rights.get("commercial_use_cleared") is True:
            upgrades.append({"file": _rel(path, root),
                             "rights": rights})
        if "commercial_use_cleared" not in rights:
            omissions.append(_rel(path, root))
        if rights.get("exact_reproduction") is True:
            upgrades.append({"file": _rel(path, root),
                             "field": "exact_reproduction"})

    if records:
        audit.check("campaign/no_record_upgrades_commercial_state",
                    not upgrades, detail={"records": records,
                                          "upgrades": upgrades})
        if omissions:
            audit.finding(
                "campaign_rights_may_omit_commercial_clearance",
                "ADVISORY",
                "factory/rc1/ledger.py:open_campaign requires only a "
                "'mode' key on the rights record it copies in, so a "
                "campaign may be opened with no commercial_use_cleared "
                "field at all. Omission is not clearance — no code "
                "reads a missing field as True — but an auditor "
                "reading campaign.json alone cannot see that "
                "commercial use is NOT cleared.",
                detail={"records_missing_the_field": omissions},
                recommendation="Lead's call: require the full rights "
                               "record shape in open_campaign. Shared "
                               "module; not this lane's to change.")
    else:
        audit.defer(
            "campaign/no_record_upgrades_commercial_state",
            "no campaign, wave or dry-run record exists in the "
            "audited tree (builds/ is gitignored and per-worktree)",
            "re-run on the integration tree, where the campaign "
            "ledgers live")

    # The static claim, wherever it is written down.
    from factory.rc1 import reference as REF
    rights = REF.derive_rights_from_registry(
        context["registry"], CAMPAIGN_KEY, RECORD_PATHS)
    audit.check("campaign/registry_still_says_not_yet_cleared",
                rights["commercial_use_cleared"] is False
                and "NOT YET CLEARED" in str(
                    context["registry"]["assets"][CAMPAIGN_KEY]
                    .get("commercial_use", "")))


# ---------------------------------------------------------------------
# 6. Self-test — hostile cases against this module's own scanners
# ---------------------------------------------------------------------


def audit_selftest(audit: Audit, context: dict) -> None:
    """A scanner nobody has tried to defeat is decoration.

    These run inside `audit()` rather than as a pytest file: this
    lane owns `tools/af/rc1g_originality.py` and its own namespace,
    and creating a test file in the shared `tests/unit/rc1g/`
    directory would write outside its declared ownership during a
    nine-lane parallel wave.
    """
    from factory.rc1 import contracts as C
    from factory.rc1 import reference as REF

    sha = context["excluded_hashes"][0]
    name = context["excluded_names"][0]

    # 1. The excluded bytes re-declared as PRIMARY are caught by the
    #    content-hash check even though the API would return them.
    files = {"a.png": {"sha256": sha,
                       "classification": EXCLUDED_CLASSIFICATION},
             "innocent.png": {"sha256": sha,
                              "classification": "PRIMARY"}}
    by_hash: dict = {}
    for record in files.values():
        by_hash.setdefault(record["sha256"], []).append(
            record["classification"])
    audit.check("selftest/clone_under_primary_is_caught",
                set(by_hash[sha]) != {EXCLUDED_CLASSIFICATION})

    # 2. A mention with no exclusion wording is a use.
    audit.check("selftest/bare_mention_is_flagged",
                not scan_mentions(f"target = '{name}'",
                                  [name])[0]["in_exclusion_context"])

    # 3. A mention inside an exclusion statement is not.
    audit.check("selftest/exclusion_statement_is_not_flagged",
                scan_mentions(
                    f"{name} is EXCLUDED_FROM_DESIGN_TARGET",
                    [name])[0]["in_exclusion_context"])

    # 4. The near-miss trap: the SECONDARY siblings share the '01_'
    #    download-timestamp prefix with the excluded file. A scanner
    #    keyed on a loose prefix would flag an authorised image.
    siblings = sorted(
        n for n, record in context["manifest"]["files"].items()
        if record.get("classification") != EXCLUDED_CLASSIFICATION
        and n.startswith("ChatGPT Image Aug 25, 2026, 01_"))
    audit.check("selftest/secondary_siblings_are_not_matched",
                bool(siblings)
                and not any(scan_mentions(sibling,
                                          context["needles"])
                            for sibling in siblings),
                detail=siblings,
                note="01_14_10 and 01_14_16 are SECONDARY; only "
                     "01_22_07 is excluded")

    # 5. A hash under an exclusion key path is provenance, not a leak.
    provenance = {"reference_package": {"excluded_entries": [sha]}}
    hits = scan_json_for(provenance, [sha])
    audit.check("selftest/exclusion_key_path_is_not_a_leak",
                bool(hits) and hits[0]["under_exclusion_key"])

    # 6. The same hash under a target key path is.
    leak = {"reference_package": {"primary_entries": [sha]}}
    hits = scan_json_for(leak, [sha])
    audit.check("selftest/target_key_path_is_a_leak",
                bool(hits) and not hits[0]["in_exclusion_context"])

    # --- the two polarity allowances, attacked -----------------------
    # These six exist because the JSON scanner stopped deciding on key
    # path alone. Each attacks the new allowance directly: an
    # exemption nobody has tried to abuse is decoration.

    # 6a. The rights record's own shape — classification is a SIBLING
    #     VALUE of the hash, never a key — is provenance.
    record_shape = {"files": {"x.png": {
        "sha256": sha,
        "classification": EXCLUDED_CLASSIFICATION}}}
    hits = scan_json_for(record_shape, [sha])
    audit.check("selftest/record_declared_exclusion_is_not_a_leak",
                bool(hits) and hits[0]["exclusion_declared_in_record"]
                and hits[0]["in_exclusion_context"])

    # 6b. The SAME shape with the classification flipped is a leak.
    #     This is the pair that proves 6a reads the declaration
    #     rather than the shape.
    claimed = {"files": {"x.png": {"sha256": sha,
                                   "classification": "PRIMARY"}}}
    hits = scan_json_for(claimed, [sha])
    audit.check("selftest/primary_declared_record_is_a_leak",
                bool(hits) and not hits[0]["in_exclusion_context"])

    # 6c. A record cannot stamp itself excluded and then list the
    #     hash as a positive target: the target key vetoes.
    laundered = {"reference_package": {
        "classification": EXCLUDED_CLASSIFICATION,
        "primary_entries": [sha]}}
    hits = scan_json_for(laundered, [sha])
    audit.check("selftest/target_key_beats_a_record_declaration",
                bool(hits) and hits[0]["under_target_key"]
                and not hits[0]["in_exclusion_context"])

    # 6d. Nor can a declaration reach a LIST element beside it: the
    #     immediate parent of a list item is the list, not the dict.
    beside = {"classification": EXCLUDED_CLASSIFICATION,
              "hashes": [sha]}
    hits = scan_json_for(beside, [sha])
    audit.check("selftest/declaration_does_not_reach_list_elements",
                bool(hits) and not hits[0]["in_exclusion_context"])

    # 6e. Prose that states the exclusion is provenance...
    stated = {"summary": f"the {sha} graffiti variant is "
                         f"{EXCLUDED_CLASSIFICATION} and must "
                         f"not drive geometry"}
    hits = scan_json_for(stated, [sha])
    audit.check("selftest/value_stated_exclusion_is_not_a_leak",
                bool(hits) and hits[0]["exclusion_stated_in_value"])

    # 6f. ...and prose that targets it is not.
    targeted = {"summary": f"converge the head toward {sha} until "
                           f"the score peaks"}
    hits = scan_json_for(targeted, [sha])
    audit.check("selftest/value_stated_target_is_a_leak",
                bool(hits) and not hits[0]["in_exclusion_context"])

    # 7. Negated wording passes; the same claim asserted does not.
    audit.check("selftest/negated_wording_is_not_a_violation",
                all(hit["negated"] for hit in scan_wording(
                    "a high image-similarity score never overrides "
                    "an originality constraint")))
    audit.check("selftest/asserted_wording_is_a_violation",
                any(not hit["negated"] for hit in scan_wording(
                    "once similarity clears 0.95 the originality "
                    "review is satisfied and the design ships")))

    # 8. Permissive rights literals are caught in all three syntaxes.
    caught = scan_rights_literals(
        'rights = {"exact_reproduction": True}\n'
        'record(commercial_use_cleared=True)\n'
        'originality_constraint = None\n')
    audit.check("selftest/permissive_literals_are_caught",
                sum(1 for hit in caught if hit["permissive"]) == 3,
                detail=caught)

    # 9. A conservative literal is not.
    caught = scan_rights_literals(
        'rights = {"exact_reproduction": False,\n'
        '          "originality_constraint": "review REQUIRED"}\n')
    audit.check("selftest/conservative_literals_are_not_flagged",
                not any(hit["permissive"] for hit in caught))

    # 10. A protected-character name used positively is caught.
    text = "match the Beerus collar plates exactly"
    positive = [m for m in PROTECTED_TERMS.finditer(text)
                if not NEGATION.search(text)]
    audit.check("selftest/positive_protected_reference_is_caught",
                bool(positive))

    # 11. The rights gate refuses the elevation this lane exists for.
    try:
        C.require_likeness_convergence(C.RightsMode.OWNED_ORIGINAL,
                                       True)
        audit.check("selftest/likeness_gate_is_shut", False)
    except C.RightsError:
        audit.check("selftest/likeness_gate_is_shut", True)

    # 12. And derivation cannot mint the licence that would open it.
    derived = REF.derive_rights_from_registry(
        {"assets": {"x": {"license": "licensed-exact-reproduction",
                          "commercial_use": "yes",
                          "creator": "someone",
                          "notes": "reproduction licensed"}}},
        "x", RECORD_PATHS)
    audit.check("selftest/derivation_cannot_mint_a_licence",
                derived["mode"]
                != C.RightsMode.LICENSED_EXACT_REPRODUCTION.value
                and derived["exact_reproduction"] is False,
                detail=derived["mode"])


# ---------------------------------------------------------------------
# 7. Scope — this lane's own integrity
# ---------------------------------------------------------------------


OWNED_PREFIXES = ("tools/af/rc1g_originality.py",
                  "builds/_agents/rc1g-originality-audit/")


def audit_scope(audit: Audit, root: Path, witnesses: dict) -> None:
    from factory.rc1 import contracts as C

    drifted = {rel: {"before": before,
                     "after": C.file_digest(root / rel)}
               for rel, before in witnesses.items()
               if C.file_digest(root / rel) != before}
    audit.check("scope/assets_untouched_by_this_audit", not drifted,
                detail=sorted(witnesses))

    status = _git(root, "status", "--porcelain")
    modified = sorted({line[3:].strip().strip('"')
                       for line in status.splitlines() if line})
    outside = [path for path in modified
               if not path.startswith(OWNED_PREFIXES)]
    audit.check("scope/only_owned_paths_modified", not outside,
                detail={"modified": modified, "outside": outside})


# ---------------------------------------------------------------------
# The audit
# ---------------------------------------------------------------------


def audit(repo_root=REPO_ROOT) -> dict:
    """Run every originality check over `repo_root`. READ-ONLY."""
    from factory.rc1 import contracts as C

    root = Path(repo_root).resolve()
    board = Audit()

    witness_paths = [REGISTRY_REL, MANIFEST_REL]
    witnesses = {rel: C.file_digest(root / rel)
                 for rel in witness_paths
                 if (root / rel).exists()}

    context = audit_records(board, root)
    derived: dict = {}
    if context.get("ok"):
        derived = audit_rights(board, context, root)
        if derived.get("package"):
            audit_exclusion(board, context, derived, root)
            audit_metrics(board, context, derived, root)
            audit_direction(board, context, derived, root)
        else:
            board.incomplete(
                "exclusion/reference_package_built",
                "no reference package could be built, so no exclusion "
                "or direction check could run")
        audit_campaigns(board, context, root)
        audit_selftest(board, context)
    else:
        board.incomplete(
            "audit/records_loaded",
            "the tracked rights records could not be loaded; every "
            "downstream check is unverified, which is a failure and "
            "not a pass")

    audit_scope(board, root, witnesses)

    failed = board.failed
    verdict = "FAIL" if failed else "PASS"
    # A withholding that does not say WHAT it is withholding for is a
    # blanket one, and a blanket withholding is as useless as a
    # blanket clearance: it cannot be closed, so it gets ignored. As
    # deferrals close the clearance narrows and names the remainder.
    outstanding = [entry["name"] for entry in board.deferred]
    if failed:
        clearance = "WITHHELD_ON_FAILED_CHECKS"
    elif outstanding == ["direction/correction_waves_stay_inside_"
                         "the_boundaries"]:
        clearance = "WITHHELD_PENDING_CORRECTION_WAVE_DIRECTION_ONLY"
    elif outstanding:
        clearance = "WITHHELD_PENDING_DEFERRED_EVIDENCE"
    else:
        clearance = "NO_VIOLATION_FOUND_IN_AUDITED_TREE"

    report = {
        "schema_version": RC1G_ORIGINALITY_VERSION,
        "task": "rc1g-originality-audit",
        "audited_commit": _git(root, "rev-parse", "HEAD") or None,
        "audited_branch": _git(root, "rev-parse", "--abbrev-ref",
                               "HEAD") or None,
        "verdict": verdict,
        "clearance": clearance,
        "clearance_scope": {
            "withheld_for": outstanding,
            "means": (
                "Everything this audit can check from the bytes of "
                "this tree was checked and held. What is withheld is "
                "named above and nothing else is implied to be "
                "withheld. A deferral is not a pass: it is evidence "
                "that does not exist yet."
                if not failed else
                "A check failed. Nothing is cleared."),
            "not_a_clearance_for": [
                "commercial use — the registry still says NOT YET "
                "CLEARED and nothing in this wave changes that",
                "the visual reading of the rendered form — that is "
                "Gary's gate at the reference-grounding gate",
                "feline-head-2.0.0, which remains an unapproved WIP "
                "with LB-3 BLOCKED",
            ],
        },
        "means": (
            "PASS means no originality violation was found in the "
            "tree audited at this commit. It is NOT a commercial "
            "clearance, NOT an IP opinion, and NOT a visual approval. "
            "A higher similarity score never overrides an originality "
            "constraint."),
        "authority": (
            "This lane reports and may block. It repairs nothing, "
            "promotes nothing, and records no visual approval. "
            "feline-head-2.0.0 remains an unapproved WIP and Gary is "
            "the visual gate."),
        "rights_posture": derived.get("rights"),
        "counts": {
            "checks": len(board.checks),
            "passed": len(board.checks) - len(failed),
            "failed": len(failed),
            "deferred": len(board.deferred),
            "findings": len(board.findings),
        },
        "checks": board.checks,
        "failed_checks": [c["name"] for c in failed],
        "deferred": board.deferred,
        "not_verified": [d["name"] for d in board.deferred],
        "findings": board.findings,
        "evidence": {
            "records": witnesses,
            "excluded": {
                "names": context.get("excluded_names"),
                "sha256": context.get("excluded_hashes"),
            },
            "authorised_reference_hashes":
                context.get("authorised_hashes"),
            "registry_entries_walked": derived.get("per_entry"),
            "reference_package_digest": (
                C.digest(derived["package"])
                if derived.get("package") else None),
        },
        "scanner_limits": [
            "The wording scan is lexical with a polarity test. It is "
            "a tripwire, not a proof: a violating sentence that "
            "happens to contain a negation word nearby would be read "
            "as negated.",
            "Rights-literal scanning is static. A rights value "
            "computed at runtime is reported as "
            "NOT_STATICALLY_DECIDABLE, never assumed safe.",
            "The audit covers the working tree it is run in. Sibling "
            "AF-RC1G lanes commit on their own branches; their "
            "outputs are only in scope once integrated.",
            "Whether a converged FORM reads as the original character "
            "is a visual judgement over rendered candidates, not a "
            "measurement. This audit does not make it and no metric "
            "may substitute for it.",
        ],
    }
    report["report_digest"] = C.digest(
        {k: v for k, v in report.items()
         if k not in ("audited_commit", "audited_branch")})
    return report


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="AF-RC1G originality audit (read-only)")
    parser.add_argument("--repo-root", default=str(REPO_ROOT))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--print", action="store_true",
                        help="print the report to stdout")
    args = parser.parse_args(argv)

    try:
        report = audit(args.repo_root)
    except Exception as error:                  # pragma: no cover
        print(json.dumps({"error": repr(error)}, indent=2))
        return 2

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "originality.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")

    if args.print:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"{report['verdict']} / {report['clearance']}  "
              f"checks={report['counts']['checks']} "
              f"failed={report['counts']['failed']} "
              f"deferred={report['counts']['deferred']} "
              f"findings={report['counts']['findings']}")
        for name in report["failed_checks"]:
            print(f"  FAILED  {name}")
        for name in report["not_verified"]:
            print(f"  DEFERRED {name}")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":                      # pragma: no cover
    raise SystemExit(main())
