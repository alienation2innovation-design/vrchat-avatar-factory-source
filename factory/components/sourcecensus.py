"""The bounded source census, and the only way a source reaches Blender.

WHY. The Lord Z rebuild is allowed to "use everything" -- every Lord
Beeruz / Lord Zyvrax / Lord Z asset -- and that sentence has two
failure modes. Read loosely it adopts every old defect along with the
assets; read lazily it lets a pathname stand in for the bytes it names.
Both have already cost this repository: a Windows package seven hours
older than the fix it was supposed to carry was worn in a headset while
every local report was green, because nothing compared the thing under
test with the thing being certified.

So every asset appears here with exactly one of FOUR dispositions --

    APPEARANCE_SOURCE              what Lord Z looks like
    PRODUCTION_OR_TECHNIQUE_DONOR  methods and measurements to port
    NEGATIVE_CONTROL               explains or prevents a defect
    HISTORICAL_ONLY                preserved, never consulted

-- and NOTHING is adopted merely because it exists. A package
disposition never grants rights to a member: each member separately
says whether it is `production_selectable` and for which `SourceUse`.
The two rejected hand generations, the old four-digit collars and the
excluded reference are all in here, inspectable through `audit_input`,
and none of them can ever resolve for geometry, style, proportion,
costume, symbol, marking, material or rig authoring.

A PATHNAME IS NEVER THE VERIFIED PAYLOAD. `resolve_input` is given an
explicit evidence root (never an environment variable, never the
checkout it happens to run in -- `builds/` is gitignored and absent
from every worker worktree), proves the member is a regular file
beneath that root with no reparse point on the way, and rehashes it
against the census before returning. `materialize_snapshot` then opens
the original ONCE and streams those same bytes into a fresh
digest-addressed snapshot while hashing them, so the file Blender
opens is the file that was verified and not whatever sits at the path
a moment later. A caller whose staging root is `<family>/<run>/snapshots`
may pass `reuse_family=True`: when a sibling run of that family already
holds a verified read-only snapshot of that digest, the new snapshot
path is a HARD LINK to it (candidate and source both rehashed first)
instead of another copy: same path, same digest, same lease, one file
on disk. The source in the vault is never linked. `snapshot_lease` holds a Windows deny-write/delete
handle on that snapshot for the child's lifetime.

BOUNDED, NOT A SCAN OF EVERY RENDER. `EXPECTED_PACKAGE_ROOTS` is a
closed tuple. `discover_expected_packages` expands only those roots,
deterministically, and `verify_census` recomputes the population in
both directions: an omitted expected package, an invented package, a
duplicate path or a drifted root all refuse. Scratch and cache members
are counted in an excluded summary and can never be selected.

NO bpy. Host-side only; the Blender child receives snapshot paths and
rehashes them itself before any `bpy` import.
"""
from __future__ import annotations

import contextlib
import ctypes
import fnmatch
import hashlib
import json
import os
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Mapping

from factory.motion.contracts import ContractError, canonical_json, digest, validate_against

SCHEMA = "af-source-census/1"
SCHEMA_FILE = "af-source-census-1.schema.json"

AVATAR_ID = "lord-z"
LINEAGE_ID = "lord-z-full-rebuild-v1"
CENSUS_ID = "lord-z-full-rebuild-v1"

#: Where the generated canonical census is committed.
CENSUS_PATH = PurePosixPath("contracts/source/lord-z-full-rebuild-v1.json")

# --- finding codes ---------------------------------------------------

PACKAGE_OMITTED = "PACKAGE_OMITTED"
PACKAGE_INVENTED = "PACKAGE_INVENTED"
PACKAGE_PATH_DRIFT = "PACKAGE_PATH_DRIFT"
PACKAGE_DIGEST_MISMATCH = "PACKAGE_DIGEST_MISMATCH"
MEMBER_MISSING = "MEMBER_MISSING"
MEMBER_UNLISTED = "MEMBER_UNLISTED"
MEMBER_DIGEST_MISMATCH = "MEMBER_DIGEST_MISMATCH"
MANDATORY_MISSING = "MANDATORY_MISSING"
MANDATORY_MISMATCH = "MANDATORY_MISMATCH"
ROOT_DRIFT = "ROOT_DRIFT"
#: Reported, never refused: a tracked code family whose bytes moved
#: since the census was generated. Git is that family's authority.
MUTABLE_DRIFT = "MUTABLE_DRIFT"

REFUSALS = frozenset({
    PACKAGE_OMITTED, PACKAGE_INVENTED, PACKAGE_PATH_DRIFT,
    PACKAGE_DIGEST_MISMATCH, MEMBER_MISSING, MEMBER_UNLISTED,
    MEMBER_DIGEST_MISMATCH, MANDATORY_MISSING, MANDATORY_MISMATCH,
    ROOT_DRIFT,
})


class SourceCensusError(ContractError):
    """A source that cannot be trusted. Nothing downstream may open it."""


class SourceDisposition(StrEnum):
    APPEARANCE_SOURCE = "APPEARANCE_SOURCE"
    PRODUCTION_OR_TECHNIQUE_DONOR = "PRODUCTION_OR_TECHNIQUE_DONOR"
    NEGATIVE_CONTROL = "NEGATIVE_CONTROL"
    HISTORICAL_ONLY = "HISTORICAL_ONLY"


class SourceUse(StrEnum):
    AUDIT = "AUDIT"
    GEOMETRY = "GEOMETRY"
    STYLE = "STYLE"
    PROPORTION = "PROPORTION"
    COSTUME = "COSTUME"
    SYMBOL = "SYMBOL"
    MARKING = "MARKING"
    MATERIAL = "MATERIAL"
    RIG = "RIG"
    TECHNIQUE = "TECHNIQUE"


#: Dispositions a production input may carry. The other two are
#: evidence, and evidence opens only through `audit_input`.
PRODUCTION_DISPOSITIONS = frozenset({
    SourceDisposition.APPEARANCE_SOURCE,
    SourceDisposition.PRODUCTION_OR_TECHNIQUE_DONOR,
})

#: Members matching these are scratch or cache: counted, never listed,
#: never selectable. fnmatch against the member's package-relative
#: POSIX path and against each path component.
EXCLUDED_PATTERNS = (
    "__pycache__", "*.pyc", "*.pyo",
    "*.blend1", "*.blend2", "*.blend@",
    "*.tmp", "*.part", "*.swp",
    "Thumbs.db", ".DS_Store", "desktop.ini",
    ".incoming",
)


@dataclass(frozen=True, slots=True)
class SourceFinding:
    code: str
    source_id: str | None
    message: str


@dataclass(frozen=True, slots=True)
class MemberRule:
    """A closed per-member policy. `pattern` is fnmatch'd against the
    package-relative POSIX path; the LAST matching rule wins so a
    specific rule can follow a wildcard."""
    pattern: str
    disposition: SourceDisposition
    production_selectable: bool
    allowed_uses: tuple[SourceUse, ...]
    why: str


@dataclass(frozen=True, slots=True)
class PackageSpec:
    package_id: str
    path: str
    disposition: SourceDisposition
    immutable: bool
    why: str
    member_rules: tuple[MemberRule, ...] = ()
    recursive: bool = True


@dataclass(frozen=True, slots=True)
class ExpectedRoot:
    """One bounded root. SELF: the root is one package. CHILDREN: each
    immediate child directory is a package and the loose files at the
    root form `<id_prefix>-root`. FILES: the root's direct files only."""
    root: str
    expansion: str
    id_prefix: str
    disposition: SourceDisposition
    immutable: bool
    why: str
    member_rules: tuple[MemberRule, ...] = ()


@dataclass(frozen=True, slots=True)
class MandatoryMember:
    """A member the census must name with exactly this digest, or the
    build refuses. `registry` names the tracked JSON file and pointer
    the digest was READ from, when it was not typed here."""
    role: str
    package_id: str
    path: str
    sha256: str | None = None
    registry: tuple[str, str] | None = None


@dataclass(frozen=True, slots=True)
class Member:
    path: str
    sha256: str
    bytes: int
    disposition: SourceDisposition
    production_selectable: bool
    allowed_uses: tuple[SourceUse, ...]
    why: str | None


@dataclass(frozen=True, slots=True)
class Package:
    package_id: str
    path: str
    recursive: bool
    disposition: SourceDisposition
    immutable: bool
    why: str
    digest: str
    excluded: Mapping[str, int]
    members: Mapping[str, Member]


@dataclass(frozen=True, slots=True)
class Census:
    source: str
    data: Mapping[str, object]
    packages: Mapping[str, Package]

    @property
    def mandatory(self) -> tuple[dict, ...]:
        return tuple(self.data["mandatory_members"])


@dataclass(frozen=True, slots=True)
class SourceSnapshot:
    source_id: str
    snapshot_path: Path
    sha256: str
    bytes: int
    source_stat: Mapping[str, int]
    status: str


@dataclass(frozen=True, slots=True)
class EvidenceInput:
    package_id: str
    package_root: str
    relative_path: str
    absolute_path: Path
    sha256: str
    bytes: int
    disposition: SourceDisposition
    production_selectable: bool

    @property
    def source_id(self) -> str:
        return f"{self.package_id}/{self.relative_path}"

    def materialize_snapshot(self, staging_root: Path, *,
                             reuse_family: bool = False) -> SourceSnapshot:
        """`reuse_family=True` (the caller's staging root is
        `<family>/<run>/snapshots`): when a sibling run of that family
        already holds a verified read-only snapshot of this digest, the
        new snapshot path is a hard link to it instead of another copy.
        The source is still read once and must still hash to the digest."""
        return _materialize(self, Path(staging_root), reuse_family=reuse_family)


# --- the closed root list ---------------------------------------------
#
# SORTED BY ROOT and kept that way: the test pins the order so an
# insertion is a visible edit, never a reordering nobody reviews.

def _rule(pattern, disposition, selectable, uses, why) -> MemberRule:
    return MemberRule(pattern, disposition, selectable, tuple(uses), why)


_APP = SourceDisposition.APPEARANCE_SOURCE
_DONOR = SourceDisposition.PRODUCTION_OR_TECHNIQUE_DONOR
_CONTROL = SourceDisposition.NEGATIVE_CONTROL
_HIST = SourceDisposition.HISTORICAL_ONLY
_U = SourceUse

_FULL_BODY_USES = (_U.GEOMETRY, _U.STYLE, _U.PROPORTION, _U.COSTUME,
                   _U.SYMBOL, _U.MARKING, _U.MATERIAL)

EXPECTED_PACKAGE_ROOTS: tuple[ExpectedRoot, ...] = (
    ExpectedRoot(
        "agents/approved", "SELF", "approved-master-pointer", _DONOR, False,
        "the approval record binding the full-body master's look; a "
        "pointer to read, not a source to open"),
    ExpectedRoot(
        "assets/reference/lord-beeruz", "SELF", "reference-pack", _APP, True,
        "the retained reference pack; the concept sheet is the identity "
        "source, the rest is provenance", (
            _rule("*", _HIST, False, (),
                  "a reference image not named below is provenance only"),
            _rule("ChatGPT Image Aug 25, 2026, 09_58_36 PM.png", _APP, True,
                  (_U.STYLE, _U.PROPORTION, _U.COSTUME, _U.SYMBOL,
                   _U.MARKING, _U.MATERIAL),
                  "the PRIMARY character sheet; Lord Z's approved look"),
            _rule("ChatGPT Image Aug 25, 2026, 09_54_44 PM.png", _APP, True,
                  (_U.STYLE,),
                  "head-portrait variant; supporting detail only, the "
                  "sheet remains the modeling authority"),
            _rule("ChatGPT Image Aug 25, 2026, 01_22_07 PM.png", _HIST, False,
                  (), "the excluded high-similarity reference; may not "
                      "drive geometry, styling, markings or branding"),
            _rule("MANIFEST.json", _DONOR, False, (),
                  "the ingestion manifest; read for provenance"),
        )),
    ExpectedRoot(
        "blender_scripts/authoring", "SELF", "authoring-scripts", _DONOR,
        False, "the shipped head lineage and every limb/hand technique "
               "module; methods are ported by reading, old constants are "
               "not; git is this family's authority"),
    ExpectedRoot(
        "briefs/lord-beeruz.md", "SELF", "brief-lord-beeruz", _HIST, True,
        "the predecessor brief, retained byte-identical and superseded "
        "by briefs/lord-z.md for new work"),
    ExpectedRoot(
        "builds/_lead/p1-ladder-v4", "CHILDREN", "p1-ladder-v4", _DONOR,
        True, "the P1 hand-fidelity ladder; P-8k is the approved rung", (
            _rule("left/candidate.blend", _DONOR, True,
                  (_U.GEOMETRY, _U.TECHNIQUE),
                  "the selected five-digit topology candidate"),
            _rule("right/candidate.blend", _DONOR, True,
                  (_U.GEOMETRY, _U.TECHNIQUE),
                  "the selected five-digit topology candidate"),
        )),
    ExpectedRoot(
        "builds/_lead/p1-v5", "CHILDREN", "p1-v5", _DONOR, True,
        "the completed P1-v5 hand assemblies: measured donor evidence, "
        "never a canonical component package", (
            _rule("left/attached.blend", _DONOR, True,
                  (_U.PROPORTION, _U.TECHNIQUE),
                  "donor assembly; interface measurements only"),
            _rule("right/attached.blend", _DONOR, True,
                  (_U.PROPORTION, _U.TECHNIQUE),
                  "donor assembly; interface measurements only"),
        )),
    ExpectedRoot(
        "builds/_vault/generation/meshy/01a051c4-38f2-7539-a87d-8887d2bd5ded",
        "SELF", "meshy-full-body", _APP, True,
        "the approved full-figure generation, campaign "
        "beeruz-meshy-7-live2/live2-a; LOOK only", (
            _rule("model.glb", _APP, True, _FULL_BODY_USES,
                  "the whole-character appearance source"),
            _rule("textures/*", _APP, True, (_U.MATERIAL,),
                  "the four PBR maps bound by the vault provenance"),
        )),
    ExpectedRoot(
        "builds/_vault/generation/meshy/01a080eb-7578-7531-ae01-babd280a171b",
        "SELF", "meshy-negative-01a080eb", _CONTROL, True,
        "a rejected hand generation; preserved as a regression fixture "
        "and never a source of geometry"),
    ExpectedRoot(
        "builds/_vault/generation/meshy/01a082de-c925-72ed-bc0d-1a590b5feda4",
        "SELF", "meshy-negative-01a082de", _CONTROL, True,
        "a rejected hand generation; preserved as a regression fixture "
        "and never a source of geometry"),
    ExpectedRoot(
        "builds/_vault/generation/meshy/01a08351-4993-74aa-a001-507c767c2df9",
        "SELF", "meshy-hand4a-right", _APP, True,
        "the accepted five-digit RIGHT hand generation, campaign "
        "zyvrax-hand-4/hand4-a; the left is a reflected derivative", (
            _rule("model.glb", _APP, True,
                  (_U.GEOMETRY, _U.STYLE, _U.PROPORTION, _U.MATERIAL),
                  "the right-hand rest-form appearance source"),
            _rule("textures/*", _APP, True, (_U.MATERIAL,),
                  "the hand PBR maps"),
        )),
    ExpectedRoot(
        "builds/_work/lord-beeruz", "CHILDREN", "lb-work", _DONOR, True,
        "every frozen production candidate of the predecessor lineage; "
        "measurement, interface and rollback donors, never the clean "
        "final body", (
            _rule("c15_solved.blend", _DONOR, True,
                  (_U.PROPORTION, _U.RIG, _U.TECHNIQUE),
                  "the promoted PC master c15_solved: measurement and "
                  "rollback donor"),
        )),
    ExpectedRoot(
        "chronicle/lord-zyvrax", "SELF", "chronicle-lord-zyvrax", _HIST,
        False, "the predecessor chronicle; append-only history, never "
               "rewritten and never a source"),
    ExpectedRoot(
        "contracts/anatomy", "SELF", "anatomy-contracts", _DONOR, False,
        "the four-digit anatomy contracts; technique donors for the "
        "five-digit contract"),
    ExpectedRoot(
        "contracts/attachment", "SELF", "attachment-hand4a-collars",
        _CONTROL, False,
        "the old-body wrist collars; the new hand author refuses them"),
    ExpectedRoot(
        "contracts/hands", "SELF", "hand-contracts", _DONOR, False,
        "the four-digit hand contracts; version 1 stays byte-compatible"),
    ExpectedRoot(
        "contracts/identity/lord-zyvrax.json", "SELF",
        "identity-lord-zyvrax", _HIST, True,
        "the version-1 four-digit identity; true of the historical rig "
        "only and preserved byte-identical"),
    ExpectedRoot(
        "contracts/motion", "SELF", "motion-contracts", _DONOR, False,
        "the four-digit motion archetypes; never renamed into the "
        "five-digit one"),
    ExpectedRoot(
        "contracts/reference", "SELF", "reference-authority", _DONOR,
        False, "the AF-R14 limb authority, coverage, source-lock and "
               "master-binding records"),
    ExpectedRoot(
        "contracts/reference-upgrade", "SELF", "reference-upgrade", _DONOR,
        False, "the registered hand-rebuild reference pack; the anchor "
               "digest is read from here, never guessed from a filename"),
    ExpectedRoot(
        "docs/r14/audits/lord-z-workflow-2026-09-08", "SELF",
        "workflow-audit-2026-09-08", _DONOR, True,
        "the workflow audit that established the head's authored "
        "functional surface as the differentiator"),
    ExpectedRoot(
        "docs/r14/reference-proposals/hand-rebuild-pack-v1", "SELF",
        "hand-rebuild-pack-v1", _APP, True,
        "the approved five-digit hand anchor (chronicle 432/433) and "
        "its panels", (
            _rule("00-approved-visual-anchor.png", _APP, True,
                  (_U.STYLE, _U.PROPORTION),
                  "the approved hand design anchor; a labelled composite "
                  "whose panels are the inputs"),
        )),
    ExpectedRoot(
        "factory/avatar", "SELF", "factory-avatar", _DONOR, False,
        "identity, manifest, bridge, human-test and provenance machinery"),
    ExpectedRoot(
        "factory/motion", "SELF", "factory-motion", _DONOR, False,
        "the motion gates, contracts and certificate machinery"),
    ExpectedRoot(
        "manifests/lord-zyvrax.json", "SELF", "manifest-lord-zyvrax", _HIST,
        True, "the predecessor Unity manifest with its blueprint id; "
              "never copied"),
    ExpectedRoot(
        "tests/unit/avatar", "SELF", "tests-avatar", _DONOR, False,
        "the avatar regression family"),
    ExpectedRoot(
        "tests/unit/motion", "SELF", "tests-motion", _DONOR, False,
        "the motion regression family"),
    ExpectedRoot(
        "tools", "FILES", "host-launchers", _DONOR, False,
        "the lb_* host launchers and the leased Blender runner"),
    ExpectedRoot(
        "unity/bridge", "SELF", "unity-bridge", _DONOR, False,
        "the Unity batch-mode bridge and motion probe"),
)

_HAND_ANCHOR_REGISTRY = (
    "contracts/reference-upgrade/zyvrax-hand-rebuild-v1.json",
    "/pack_sha256/00-approved-visual-anchor.png")

MANDATORY_MEMBERS: tuple[MandatoryMember, ...] = (
    MandatoryMember(
        "appearance sheet", "reference-pack",
        "ChatGPT Image Aug 25, 2026, 09_58_36 PM.png",
        "a3fe17f08a18e0435b25213ff3daea7a81093d00acb8f43e66d8055406add27d"),
    MandatoryMember(
        "full-body Meshy source", "meshy-full-body", "model.glb",
        "54cde75e28d6ab5ca6116fc0e8d8dde123c6f491811701a081790c75e4258037"),
    MandatoryMember(
        "measurement/rollback body donor", "lb-work-5.0.0-pc-chainrepair",
        "c15_solved.blend",
        "7fb2dbdbed076747ad6e50d527b18a27dd95f3ad06aae725c4ec9b3d648d9f5c"),
    MandatoryMember(
        "hand4-a right source", "meshy-hand4a-right", "model.glb",
        "4dfb9985181c00bc8fd10c04b56407b0a777f6167ad9fd283d261e9765805aa0"),
    MandatoryMember(
        "P-8k left topology candidate", "p1-ladder-v4-p-8k",
        "left/candidate.blend",
        "7f17bd6a49b5c01be8762153a3f473b3e8c8166f28cc5ca167138a5ee95d27f9"),
    MandatoryMember(
        "P-8k right topology candidate", "p1-ladder-v4-p-8k",
        "right/candidate.blend",
        "d2b008d50254111be3a74e97e0253407933a1dbc1ba4ab427529b994955296c7"),
    MandatoryMember(
        "P1-v5 left donor assembly", "p1-v5-assembly",
        "left/attached.blend",
        "3f155bbdbc5bf6279d7b28b7ebc398b9e87e4ac8ecaa46ae48a86909ac5ea2a3"),
    MandatoryMember(
        "P1-v5 right donor assembly", "p1-v5-assembly",
        "right/attached.blend",
        "b8bd363c329f41e9a7aeda31b1b43de4515324d258f9db4118f3d99c084bb739"),
    MandatoryMember(
        "approved hand visual anchor", "hand-rebuild-pack-v1",
        "00-approved-visual-anchor.png", registry=_HAND_ANCHOR_REGISTRY),
)


# --- small helpers -----------------------------------------------------

def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


def _is_sha256(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _safe_relative(text) -> str | None:
    """A census path: relative, `/`-separated, no `.`/`..` components,
    no drive, no empty component. Returns the problem or None."""
    if not isinstance(text, str) or not text:
        return "path is empty"
    if "\\" in text:
        return "path uses a backslash; census paths use '/'"
    if text.startswith("/") or (len(text) > 1 and text[1] == ":"):
        return "path is absolute"
    parts = text.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return "path carries an empty, '.' or '..' component"
    return None


def _is_reparse(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if stat.S_ISLNK(st.st_mode):
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0))


def _refuse_reparse(root: Path, target: Path, what: str) -> None:
    """No component between `root` (exclusive) and `target` (inclusive)
    may be a symlink, junction or other reparse point."""
    try:
        rel = target.relative_to(root)
    except ValueError:
        raise SourceCensusError(
            f"{what}: {target} is not beneath the evidence root {root}")
    cur = root
    for part in rel.parts:
        cur = cur / part
        if _is_reparse(cur):
            raise SourceCensusError(
                f"{what}: {cur} is a reparse point (symlink or junction); "
                f"a source must be an ordinary file beneath the root")


def _excluded(rel_posix: str, patterns=EXCLUDED_PATTERNS) -> bool:
    parts = rel_posix.split("/")
    for pat in patterns:
        if fnmatch.fnmatch(rel_posix, pat):
            return True
        if any(fnmatch.fnmatch(p, pat) for p in parts):
            return True
    return False


def _slug(text: str) -> str:
    out = "".join(c if c.isalnum() or c in "._-" else "-"
                  for c in text.lower())
    return out.strip("._-") or "x"


def _git_head(root: Path) -> str:
    try:
        from factory.gitenv import git_env
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root),
                              capture_output=True, text=True, timeout=30,
                              env=git_env())
    except (OSError, subprocess.SubprocessError):
        return "UNKNOWN"
    sha = done.stdout.strip()
    return sha if done.returncode == 0 and len(sha) == 40 else "UNKNOWN"


# --- discovery ----------------------------------------------------------

def discover_expected_packages(evidence_root, expected=None
                               ) -> tuple[PackageSpec, ...]:
    """Expand the closed root list into deterministic package specs.

    A missing root REFUSES: the census is a claim about what exists,
    and an absent root would make it a claim about nothing.
    """
    root = Path(evidence_root)
    expected = EXPECTED_PACKAGE_ROOTS if expected is None else tuple(expected)
    specs: list[PackageSpec] = []
    for row in expected:
        problem = _safe_relative(row.root)
        if problem:
            raise SourceCensusError(f"expected root {row.root!r}: {problem}")
        target = root / Path(*row.root.split("/"))
        if not target.exists():
            raise SourceCensusError(
                f"expected root {row.root!r} is missing beneath "
                f"{root}; the census cannot be built without it")
        if row.expansion == "SELF":
            specs.append(PackageSpec(row.id_prefix, row.root, row.disposition,
                                     row.immutable, row.why, row.member_rules))
        elif row.expansion == "FILES":
            specs.append(PackageSpec(row.id_prefix, row.root, row.disposition,
                                     row.immutable, row.why, row.member_rules,
                                     recursive=False))
        elif row.expansion == "CHILDREN":
            if not target.is_dir():
                raise SourceCensusError(
                    f"expected root {row.root!r} expands CHILDREN but is "
                    f"not a directory")
            children = sorted(
                (c for c in target.iterdir()
                 if c.is_dir() and not _excluded(c.name)),
                key=lambda c: (_slug(c.name), c.name))
            seen: set[str] = set()
            for child in children:
                pid = f"{row.id_prefix}-{_slug(child.name)}"
                if pid in seen:
                    raise SourceCensusError(
                        f"two children of {row.root!r} slug to {pid!r}")
                seen.add(pid)
                specs.append(PackageSpec(
                    pid, f"{row.root}/{child.name}", row.disposition,
                    row.immutable,
                    f"{row.why} [child {child.name} of {row.root}]",
                    row.member_rules))
            if any(c.is_file() for c in target.iterdir()):
                specs.append(PackageSpec(
                    f"{row.id_prefix}-root", row.root, row.disposition,
                    row.immutable, f"{row.why} [loose files at {row.root}]",
                    row.member_rules, recursive=False))
        else:
            raise SourceCensusError(
                f"expected root {row.root!r}: unknown expansion "
                f"{row.expansion!r}")
    ids = [s.package_id for s in specs]
    if len(ids) != len(set(ids)):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise SourceCensusError(f"duplicate package ids: {dupes}")
    return tuple(specs)


# --- freezing a package ------------------------------------------------

def _policy_for(rel_posix: str, spec: PackageSpec) -> MemberRule:
    chosen = MemberRule("*", spec.disposition, False, (),
                        "package default: not production_selectable")
    for rule in spec.member_rules:
        if fnmatch.fnmatchcase(rel_posix, rule.pattern):
            chosen = rule
    return chosen


def _walk(root: Path, spec: PackageSpec):
    base = root / Path(*spec.path.split("/"))
    if not base.exists():
        raise SourceCensusError(
            f"package {spec.package_id!r}: {spec.path} is missing beneath "
            f"{root}")
    _refuse_reparse(root, base, f"package {spec.package_id!r}")
    if base.is_file():
        yield base, base.name
        return
    if spec.recursive:
        for dirpath, dirnames, filenames in os.walk(base):
            dirpath = Path(dirpath)
            for d in list(dirnames):
                if _is_reparse(dirpath / d):
                    raise SourceCensusError(
                        f"package {spec.package_id!r}: {dirpath / d} is a "
                        f"reparse point (symlink or junction)")
            dirnames.sort()
            for name in sorted(filenames):
                full = dirpath / name
                yield full, full.relative_to(base).as_posix()
    else:
        for entry in sorted(base.iterdir(), key=lambda p: p.name):
            if entry.is_file():
                yield entry, entry.name


def freeze_package(evidence_root, spec: PackageSpec) -> dict:
    """Recursive member manifest, member policy and package digest."""
    root = Path(evidence_root)
    members: dict[str, dict] = {}
    folded: dict[str, str] = {}
    excluded_count = 0
    excluded_bytes = 0
    for full, rel in _walk(root, spec):
        if _is_reparse(full):
            raise SourceCensusError(
                f"package {spec.package_id!r}: {full} is a reparse point")
        if _excluded(rel):
            excluded_count += 1
            try:
                excluded_bytes += full.stat().st_size
            except OSError:
                pass
            continue
        key = rel.casefold()
        if key in folded:
            raise SourceCensusError(
                f"package {spec.package_id!r}: members {folded[key]!r} and "
                f"{rel!r} differ only by case")
        folded[key] = rel
        sha, size = _sha256_file(full)
        rule = _policy_for(rel, spec)
        if (rule.disposition not in PRODUCTION_DISPOSITIONS
                and rule.production_selectable):
            raise SourceCensusError(
                f"package {spec.package_id!r}: rule {rule.pattern!r} makes a "
                f"{rule.disposition} member production_selectable")
        members[rel] = {
            "path": rel,
            "sha256": sha,
            "bytes": size,
            "disposition": str(rule.disposition),
            "production_selectable": bool(rule.production_selectable),
            "allowed_uses": [str(u) for u in rule.allowed_uses],
            "why": rule.why,
        }
    ordered = {k: members[k] for k in sorted(members)}
    return {
        "package_id": spec.package_id,
        "path": spec.path,
        "recursive": bool(spec.recursive),
        "disposition": str(spec.disposition),
        "immutable": bool(spec.immutable),
        "why": spec.why,
        "member_count": len(ordered),
        "package_digest": package_digest(ordered),
        "excluded": {"count": excluded_count, "bytes": excluded_bytes},
        "members": ordered,
    }


def package_digest(members: Mapping[str, Mapping]) -> str:
    """Over (path, sha256, bytes) only. Policy is not identity."""
    rows = [[k, members[k]["sha256"], members[k]["bytes"]]
            for k in sorted(members)]
    return digest(rows)


# --- building ---------------------------------------------------------------

def _registry_digest(root: Path, registry: tuple[str, str]) -> str:
    rel, pointer = registry
    path = root / Path(*rel.split("/"))
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SourceCensusError(
            f"registry {rel} cannot be read: {exc}") from exc
    node = doc
    for part in pointer.strip("/").split("/"):
        if not isinstance(node, dict) or part not in node:
            raise SourceCensusError(
                f"registry {rel} has no pointer {pointer}")
        node = node[part]
    if not _is_sha256(node):
        raise SourceCensusError(
            f"registry {rel}{pointer} is not a full sha256: {node!r}")
    return node


def _roots_of(specs) -> list[dict]:
    """The recorded root rows for an explicitly supplied spec list, so a
    synthetic census can still be verified against its own population."""
    return [{"root": s.path,
             "expansion": "SELF" if s.recursive else "FILES",
             "id_prefix": s.package_id, "disposition": str(s.disposition),
             "immutable": bool(s.immutable)} for s in specs]


def _root_rows(expected) -> list[dict]:
    return [{"root": r.root, "expansion": r.expansion,
             "id_prefix": r.id_prefix, "disposition": str(r.disposition),
             "immutable": bool(r.immutable)} for r in expected]


#: The census_id of a census built from explicit specs rather than the
#: closed root list. It is verifiable against its own recorded roots
#: and is never mistaken for the canonical Lord Z census.
EXPLICIT_CENSUS_ID = "explicit-specs"


def build_census(evidence_root, *, expected=None, specs=None,
                 mandatory=None, census_id=None) -> dict:
    """Freeze every package and bind the mandatory members, or refuse.

    Production callers pass nothing: the closed root list is expanded
    and recorded under `CENSUS_ID`. A caller supplying `specs` gets
    those packages, a root list derived from them and the id
    `EXPLICIT_CENSUS_ID`, so the census stays self-verifying without
    claiming to be the canonical one.
    """
    root = Path(evidence_root)
    if not root.is_absolute():
        raise SourceCensusError(
            f"the evidence root must be absolute, not {root}")
    if specs is None:
        expected = (EXPECTED_PACKAGE_ROOTS if expected is None
                    else tuple(expected))
        specs = discover_expected_packages(root, expected)
        recorded_roots = _root_rows(expected)
        census_id = CENSUS_ID if census_id is None else census_id
    else:
        specs = tuple(specs)
        recorded_roots = (_root_rows(expected) if expected is not None
                          else _roots_of(specs))
        census_id = EXPLICIT_CENSUS_ID if census_id is None else census_id
    mandatory = MANDATORY_MEMBERS if mandatory is None else tuple(mandatory)
    packages: dict[str, dict] = {}
    seen_paths: dict[tuple[str, bool], str] = {}
    for spec in specs:
        if spec.package_id in packages:
            raise SourceCensusError(f"duplicate package id {spec.package_id!r}")
        key = (spec.path, spec.recursive)
        if key in seen_paths:
            raise SourceCensusError(
                f"packages {seen_paths[key]!r} and {spec.package_id!r} share "
                f"path {spec.path!r}")
        seen_paths[key] = spec.package_id
        packages[spec.package_id] = freeze_package(root, spec)

    rows = []
    problems = []
    for m in mandatory:
        expected = m.sha256
        resolved_through = None
        if m.registry is not None:
            expected = _registry_digest(root, m.registry)
            resolved_through = f"{m.registry[0]}#{m.registry[1]}"
        if not _is_sha256(expected):
            problems.append(f"{m.role}: no full sha256 declared")
            continue
        pkg = packages.get(m.package_id)
        member = (pkg or {}).get("members", {}).get(m.path)
        if member is None:
            problems.append(
                f"mandatory member {m.role!r} is absent: "
                f"{m.package_id}/{m.path}")
            continue
        if member["sha256"] != expected:
            problems.append(
                f"mandatory member {m.role!r} {m.package_id}/{m.path} "
                f"hashes {member['sha256']}, census requires {expected}")
            continue
        row = {"role": m.role, "package_id": m.package_id, "path": m.path,
               "sha256": expected}
        if resolved_through:
            row["resolved_through"] = resolved_through
        rows.append(row)
    if problems:
        raise SourceCensusError(
            "the census cannot be built: a mandatory member is absent or "
            "differs, and nothing nearby is substituted", None, problems)

    return {
        "schema": SCHEMA,
        "census_id": census_id,
        "avatar_id": AVATAR_ID,
        "lineage_id": LINEAGE_ID,
        "generated_utc": _utc(),
        "generated_at_commit": _git_head(root),
        "expected_package_roots": recorded_roots,
        "excluded_patterns": list(EXCLUDED_PATTERNS),
        "packages": {k: packages[k] for k in sorted(packages)},
        "mandatory_members": rows,
    }


def write_census(census: Mapping, out) -> Path:
    """LF, sorted keys, two-space indent. Never `Path.write_text`, which
    emits CRLF on Windows."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(census, indent=2, sort_keys=True, ensure_ascii=False)
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    return out


# --- loading -------------------------------------------------------------

def _no_duplicate_keys(pairs):
    seen = set()
    out = {}
    for key, value in pairs:
        if key in seen:
            raise SourceCensusError(f"duplicate key {key!r} in census JSON")
        seen.add(key)
        out[key] = value
    return out


def load_census(path) -> Census:
    path = Path(path)
    if not path.is_file():
        raise SourceCensusError(f"no census at {path}", path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SourceCensusError(f"cannot read {path}: {exc}", path) from exc
    try:
        data = json.loads(raw, object_pairs_hook=_no_duplicate_keys)
    except ValueError as exc:
        raise SourceCensusError(f"{path} is not JSON: {exc}", path) from exc
    return parse_census(data, source=str(path))


def _repo_root_for_schema() -> Path:
    return Path(__file__).resolve().parents[2]


def _as_mapping(value) -> dict:
    return value if isinstance(value, dict) else {}


def parse_census(data, *, source: str) -> Census:
    """Total validation. The semantic pass runs FIRST and tolerates a
    malformed document, so a refusal names the rule that was broken
    ("64 lowercase hex", "differ only by case") rather than a schema
    pattern; the schema then closes everything the pass did not say."""
    problems: list[str] = []
    packages: dict[str, Package] = {}
    path_keys: dict[tuple[str, bool], str] = {}
    if not isinstance(data, dict):
        raise SourceCensusError(f"{source} is not a JSON object", source)
    for pid, pkg in _as_mapping(data.get("packages")).items():
        pkg = _as_mapping(pkg)
        if pkg.get("package_id") != pid:
            problems.append(f"package key {pid!r} names "
                            f"{pkg.get('package_id')!r}")
        problem = _safe_relative(pkg.get("path"))
        if problem:
            problems.append(f"package {pid!r}: {problem}")
        if not str(pkg.get("why") or "").strip():
            problems.append(f"package {pid!r}: why is empty")
        key = (pkg.get("path"), bool(pkg.get("recursive", True)))
        if key in path_keys:
            problems.append(
                f"packages {path_keys[key]!r} and {pid!r} share a path")
        path_keys[key] = pid
        try:
            disposition = SourceDisposition(pkg.get("disposition"))
        except ValueError:
            problems.append(f"package {pid!r}: unknown disposition "
                            f"{pkg.get('disposition')!r}")
            continue
        members: dict[str, Member] = {}
        folded: dict[str, str] = {}
        for mkey, m in _as_mapping(pkg.get("members")).items():
            m = _as_mapping(m)
            if m.get("path") != mkey:
                problems.append(
                    f"package {pid!r}: member key {mkey!r} names path "
                    f"{m.get('path')!r}")
            problem = _safe_relative(mkey)
            if problem:
                problems.append(f"package {pid!r} member {mkey!r}: {problem}")
            if not _is_sha256(m.get("sha256")):
                problems.append(
                    f"package {pid!r} member {mkey!r}: sha256 must be 64 "
                    f"lowercase hex characters, not {m.get('sha256')!r}")
            cf = mkey.casefold()
            if cf in folded:
                problems.append(
                    f"package {pid!r}: members {folded[cf]!r} and {mkey!r} "
                    f"differ only by case")
            folded[cf] = mkey
            try:
                mdisp = SourceDisposition(m.get("disposition"))
                uses = tuple(SourceUse(u) for u in m.get("allowed_uses") or ())
            except (ValueError, TypeError) as exc:
                problems.append(f"package {pid!r} member {mkey!r}: {exc}")
                continue
            selectable = bool(m.get("production_selectable"))
            if selectable and mdisp not in PRODUCTION_DISPOSITIONS:
                problems.append(
                    f"package {pid!r} member {mkey!r}: a {mdisp} member "
                    f"cannot be production_selectable")
            if SourceUse.AUDIT in uses:
                problems.append(
                    f"package {pid!r} member {mkey!r}: AUDIT is never an "
                    f"allowed production use")
            members[mkey] = Member(mkey, str(m.get("sha256")),
                                   int(m.get("bytes") or 0), mdisp,
                                   selectable, uses, m.get("why"))
        if pkg.get("member_count") != len(members):
            problems.append(
                f"package {pid!r}: member_count {pkg.get('member_count')} "
                f"but {len(members)} members listed")
        packages[pid] = Package(
            pid, str(pkg.get("path")), bool(pkg.get("recursive", True)),
            disposition, bool(pkg.get("immutable")), str(pkg.get("why")),
            str(pkg.get("package_digest")),
            MappingProxyType(dict(_as_mapping(pkg.get("excluded")))),
            MappingProxyType(members))
    for row in data.get("mandatory_members") or ():
        row = _as_mapping(row)
        pkg = packages.get(row.get("package_id"))
        member = pkg.members.get(row.get("path")) if pkg else None
        if member is None:
            problems.append(
                f"mandatory member {row.get('role')!r} names "
                f"{row.get('package_id')}/{row.get('path')}, which is not "
                f"listed")
        elif member.sha256 != row.get("sha256"):
            problems.append(
                f"mandatory member {row.get('role')!r} disagrees with its "
                f"package entry on sha256")
    if problems:
        raise SourceCensusError(
            f"{source} is not a coherent source census: "
            + "; ".join(problems[:6]), source, problems)
    try:
        validate_against(data, SCHEMA_FILE, _repo_root_for_schema(),
                         path=source)
    except ContractError as exc:
        raise SourceCensusError(
            f"{source} violates {SCHEMA_FILE}: " + "; ".join(exc.problems),
            source, exc.problems) from exc
    return Census(source, MappingProxyType(data), MappingProxyType(packages))


# --- verification -------------------------------------------------------

def verify_census(census: Census, evidence_root, *, rehash: bool = True
                  ) -> tuple[SourceFinding, ...]:
    """Recompute the population both ways and, for immutable packages,
    every member's bytes. Returns findings; empty means verified."""
    root = Path(evidence_root)
    findings: list[SourceFinding] = []
    declared_roots = list(census.data["expected_package_roots"])
    if (census.data["census_id"] == CENSUS_ID
            and declared_roots != _root_rows(EXPECTED_PACKAGE_ROOTS)):
        findings.append(SourceFinding(
            ROOT_DRIFT, None,
            "the census's expected_package_roots differ from the closed "
            "EXPECTED_PACKAGE_ROOTS of this module"))
    if declared_roots:
        recorded = tuple(
            ExpectedRoot(r["root"], r["expansion"], r["id_prefix"],
                         SourceDisposition(r["disposition"]),
                         bool(r["immutable"]), "recorded")
            for r in declared_roots)
        try:
            specs = discover_expected_packages(root, recorded)
        except SourceCensusError as exc:
            findings.append(SourceFinding(ROOT_DRIFT, None, str(exc)))
            specs = ()
        expected_ids = {s.package_id: s for s in specs}
        for pid, spec in expected_ids.items():
            if pid not in census.packages:
                findings.append(SourceFinding(
                    PACKAGE_OMITTED, pid,
                    f"expected package {pid!r} ({spec.path}) is not in "
                    f"the census"))
            elif census.packages[pid].path != spec.path:
                findings.append(SourceFinding(
                    PACKAGE_PATH_DRIFT, pid,
                    f"package {pid!r} is {census.packages[pid].path} in the "
                    f"census and {spec.path} on disk"))
        for pid in census.packages:
            if pid not in expected_ids:
                findings.append(SourceFinding(
                    PACKAGE_INVENTED, pid,
                    f"census package {pid!r} is not produced by the closed "
                    f"root list"))
    for pid, pkg in census.packages.items():
        spec = PackageSpec(pid, pkg.path, pkg.disposition, pkg.immutable,
                           pkg.why, (), pkg.recursive)
        try:
            live = {rel: full for full, rel in _walk(root, spec)
                    if not _excluded(rel)}
        except SourceCensusError as exc:
            findings.append(SourceFinding(
                MEMBER_MISSING if pkg.immutable else MUTABLE_DRIFT,
                pid, str(exc)))
            continue
        drift_code = MEMBER_UNLISTED if pkg.immutable else MUTABLE_DRIFT
        for rel in sorted(set(live) - set(pkg.members)):
            findings.append(SourceFinding(
                drift_code, f"{pid}/{rel}",
                f"{pid}/{rel} exists on disk and is not listed"))
        missing_code = MEMBER_MISSING if pkg.immutable else MUTABLE_DRIFT
        for rel in sorted(set(pkg.members) - set(live)):
            findings.append(SourceFinding(
                missing_code, f"{pid}/{rel}",
                f"{pid}/{rel} is listed and missing on disk"))
        if not rehash:
            continue
        mismatch_code = (MEMBER_DIGEST_MISMATCH if pkg.immutable
                         else MUTABLE_DRIFT)
        for rel, member in pkg.members.items():
            full = live.get(rel)
            if full is None:
                continue
            sha, size = _sha256_file(full)
            if sha != member.sha256 or size != member.bytes:
                findings.append(SourceFinding(
                    mismatch_code, f"{pid}/{rel}",
                    f"{pid}/{rel} hashes {sha} ({size} bytes); census "
                    f"records {member.sha256} ({member.bytes} bytes)"))
        if pkg.immutable:
            live_members = {rel: {"sha256": m.sha256, "bytes": m.bytes}
                            for rel, m in pkg.members.items()}
            if package_digest(live_members) != pkg.digest:
                findings.append(SourceFinding(
                    PACKAGE_DIGEST_MISMATCH, pid,
                    f"package {pid!r} digest does not cover its members"))
    for row in census.mandatory:
        pkg = census.packages.get(row["package_id"])
        member = pkg.members.get(row["path"]) if pkg else None
        if member is None:
            findings.append(SourceFinding(
                MANDATORY_MISSING, f"{row['package_id']}/{row['path']}",
                f"mandatory member {row['role']!r} is not listed"))
            continue
        full = root / Path(*pkg.path.split("/"))
        if full.is_dir():
            full = full / Path(*row["path"].split("/"))
        if not full.is_file():
            findings.append(SourceFinding(
                MANDATORY_MISSING, f"{row['package_id']}/{row['path']}",
                f"mandatory member {row['role']!r} is missing on disk"))
            continue
        if rehash:
            sha, _ = _sha256_file(full)
            if sha != row["sha256"]:
                findings.append(SourceFinding(
                    MANDATORY_MISMATCH, f"{row['package_id']}/{row['path']}",
                    f"mandatory member {row['role']!r} hashes {sha}, census "
                    f"requires {row['sha256']}"))
    return tuple(findings)


def refusals(findings) -> tuple[SourceFinding, ...]:
    return tuple(f for f in findings if f.code in REFUSALS)


# --- resolution ------------------------------------------------------------

def _locate(census: Census, evidence_root, package_id: str, member: str):
    if evidence_root is None or not isinstance(evidence_root, (str, Path)):
        raise TypeError("resolve_input needs an explicit evidence root; "
                        "there is no environment fallback")
    root = Path(evidence_root)
    if not root.is_absolute():
        raise SourceCensusError(
            f"the evidence root must be absolute, not {root!r}")
    pkg = census.packages.get(package_id)
    if pkg is None:
        raise SourceCensusError(
            f"{package_id!r} is not a census package")
    row = pkg.members.get(member)
    if row is None:
        raise SourceCensusError(
            f"{package_id}/{member} is not a census member; a file that "
            f"exists but is not listed cannot resolve")
    base = root / Path(*pkg.path.split("/"))
    if base.is_file():
        # a single-file package lists exactly one member: its own name
        full = base if member == base.name else base / member
    else:
        full = base / Path(*member.split("/"))
    if not full.exists():
        raise SourceCensusError(
            f"{package_id}/{member} is missing beneath {root}; nothing "
            f"nearby is substituted")
    _refuse_reparse(root, full, f"{package_id}/{member}")
    if not full.is_file():
        raise SourceCensusError(f"{package_id}/{member} is not a regular file")
    resolved = full.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        raise SourceCensusError(
            f"{package_id}/{member} resolves outside the evidence root")
    sha, size = _sha256_file(full)
    if sha != row.sha256 or size != row.bytes:
        raise SourceCensusError(
            f"{package_id}/{member}: digest mismatch -- on disk {sha} "
            f"({size} bytes), census {row.sha256} ({row.bytes} bytes)")
    return pkg, row, full


def resolve_input(census: Census, evidence_root, package_id: str,
                  member: str, *, purpose: SourceUse) -> EvidenceInput:
    """A PRODUCTION input. `purpose` is keyword-only, has no default, and
    may not be AUDIT -- evidence opens through `audit_input`."""
    purpose = SourceUse(purpose)
    if purpose is SourceUse.AUDIT:
        raise SourceCensusError(
            f"{package_id}/{member}: AUDIT is not a production purpose; "
            f"use audit_input")
    pkg, row, full = _locate(census, evidence_root, package_id, member)
    if pkg.disposition not in PRODUCTION_DISPOSITIONS:
        raise SourceCensusError(
            f"{package_id}/{member}: package is {pkg.disposition}; a "
            f"{pkg.disposition} package never resolves for {purpose}")
    if row.disposition not in PRODUCTION_DISPOSITIONS:
        raise SourceCensusError(
            f"{package_id}/{member}: member is {row.disposition}; a "
            f"{row.disposition} member never resolves for {purpose}")
    if not row.production_selectable:
        raise SourceCensusError(
            f"{package_id}/{member} is not production_selectable; its "
            f"package's disposition grants it nothing")
    if purpose not in row.allowed_uses:
        raise SourceCensusError(
            f"{package_id}/{member} is not allowed for {purpose}; allowed: "
            f"{[str(u) for u in row.allowed_uses]}")
    return EvidenceInput(package_id, pkg.path, member, full, row.sha256,
                         row.bytes, row.disposition, True)


def audit_input(census: Census, evidence_root, package_id: str,
                member: str, *, purpose: SourceUse) -> EvidenceInput:
    """Open ANY listed member for inspection. Never for production."""
    if SourceUse(purpose) is not SourceUse.AUDIT:
        raise SourceCensusError(
            f"{package_id}/{member}: audit_input accepts only AUDIT, not "
            f"{purpose}")
    pkg, row, full = _locate(census, evidence_root, package_id, member)
    return EvidenceInput(package_id, pkg.path, member, full, row.sha256,
                         row.bytes, row.disposition, False)


# --- snapshots ---------------------------------------------------------------

def _materialize(found: EvidenceInput, staging_root: Path, *,
                 reuse_family: bool = False) -> SourceSnapshot:
    """Open the original once; hash while copying into an exclusive
    staging file; publish under the digest without replacement."""
    if not staging_root.is_absolute():
        raise SourceCensusError(
            f"the snapshot root must be absolute, not {staging_root}")
    source = found.absolute_path
    st = os.stat(source)
    published_dir = staging_root / found.sha256
    published = published_dir / Path(found.relative_path).name

    if published.exists():
        sha, size = _sha256_file(published)
        if sha == found.sha256 and size == found.bytes:
            return SourceSnapshot(
                found.source_id, published, sha, size,
                MappingProxyType({"st_size": st.st_size,
                                  "st_mtime_ns": st.st_mtime_ns}),
                "ALREADY_PUBLISHED")
        raise SourceCensusError(
            f"a divergent file already sits at {published}: it hashes "
            f"{sha}, the snapshot must hash {found.sha256}; neither is "
            f"touched")

    incoming = staging_root / ".incoming"
    incoming.mkdir(parents=True, exist_ok=True)
    part = incoming / f"{found.sha256}.{os.getpid()}.{os.urandom(4).hex()}.part"
    linked = (_link_existing_snapshot(found, staging_root, published, part)
              if reuse_family else None)
    if linked is not None:
        return SourceSnapshot(
            found.source_id, published, linked[0], linked[1],
            MappingProxyType({"st_size": st.st_size,
                              "st_mtime_ns": st.st_mtime_ns}),
            linked[2])
    h = hashlib.sha256()
    size = 0
    fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                 | getattr(os, "O_BINARY", 0), 0o644)
    try:
        with open(source, "rb") as src, os.fdopen(fd, "wb") as dst:
            for block in iter(lambda: src.read(1024 * 1024), b""):
                h.update(block)
                size += len(block)
                dst.write(block)
            dst.flush()
            os.fsync(dst.fileno())
        sha = h.hexdigest()
        if sha != found.sha256 or size != found.bytes:
            raise SourceCensusError(
                f"{found.source_id}: digest mismatch while copying -- the "
                f"bytes read hash {sha} ({size} bytes), the verified input "
                f"was {found.sha256} ({found.bytes} bytes)")
        published_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(part, 0o444)
        try:
            os.rename(part, published)
        except FileExistsError:
            sha2, size2 = _sha256_file(published)
            if sha2 == sha and size2 == size:
                os.chmod(part, 0o644)
                os.remove(part)
                return SourceSnapshot(
                    found.source_id, published, sha, size,
                    MappingProxyType({"st_size": st.st_size,
                                      "st_mtime_ns": st.st_mtime_ns}),
                    "ALREADY_PUBLISHED")
            raise SourceCensusError(
                f"a divergent file appeared at {published} during publish")
    finally:
        if part.exists():
            with contextlib.suppress(OSError):
                os.chmod(part, 0o644)
                os.remove(part)
    sha_after, size_after = _sha256_file(published)
    if sha_after != found.sha256 or size_after != found.bytes:
        raise SourceCensusError(
            f"{published} does not rehash to {found.sha256} after publish")
    return SourceSnapshot(
        found.source_id, published, sha_after, size_after,
        MappingProxyType({"st_size": st.st_size,
                          "st_mtime_ns": st.st_mtime_ns}),
        "PUBLISHED")


SNAPSHOT_DIR = "snapshots"
REUSE_SCAN_LIMIT = 4096          # sibling run folders looked at; beyond it, copy


def _link_existing_snapshot(found: EvidenceInput, staging_root: Path,
                            published: Path, part: Path):
    """Publish by HARD LINK to a verified snapshot of the same input that
    a sibling trial of the same family already holds, instead of copying
    the source again (2026-11-23: one 80 MB source had been copied into
    262 run folders, 19.6 GiB).

    Layout this applies to, and no other: `<family>/<run>/snapshots` is
    the staging root, and a candidate is
    `<family>/<other run>/snapshots/<sha256>/<name>`. Returns
    (sha256, bytes, status) when the snapshot is published, or None, in
    which case the caller copies exactly as before. It never raises for
    a candidate it will not use, and it never touches a candidate.

    A candidate is used only when ALL hold: it is not the source itself
    (the vault keeps its own independent bytes); it and every folder
    from the family down to it are ordinary, with no reparse point; it is
    a regular READ-ONLY file of the expected size on the staging root's
    volume; and it REHASHES to the expected digest now. The new path is
    then a link to those verified bytes: the public path, the digest and
    the read lease are what they were; what changes is that the paths
    share one file, so the snapshot stays read-only and is never written
    in place.
    """
    if staging_root.name != SNAPSHOT_DIR:
        return None
    family = staging_root.parent.parent
    name = published.name
    try:
        own_dev = os.stat(staging_root).st_dev
        runs = sorted(e.path for e in os.scandir(family)
                      if e.is_dir(follow_symlinks=False))[:REUSE_SCAN_LIMIT]
    except OSError:
        return None
    for run in runs:
        if os.path.normcase(run) == os.path.normcase(str(staging_root.parent)):
            continue
        cand = Path(run) / SNAPSHOT_DIR / found.sha256 / name
        chain = (Path(run), Path(run) / SNAPSHOT_DIR, cand.parent, cand)

        def immutable_now():
            """(volume, file id) of the candidate when it is, at this moment,
            an ordinary read-only regular file of the expected size on the
            staging volume; else None. Read from the disk every time: a
            reading taken before the hash says nothing about now."""
            try:
                cst = os.lstat(cand)
            except OSError:
                return None
            if (not stat.S_ISREG(cst.st_mode) or cst.st_size != found.bytes
                    or cst.st_dev != own_dev or cst.st_mode & 0o222
                    or _is_reparse(family)
                    or any(_is_reparse(c) for c in chain)):
                return None
            return (cst.st_dev, cst.st_ino, cst.st_mtime_ns)

        before = immutable_now()
        if before is None:
            continue
        try:
            if os.path.samefile(cand, found.absolute_path):
                continue
            guard = _deny_write(cand)
        except OSError:
            continue
        with guard:                       # no writer can open the candidate
            try:                          # from here through publication
                sha, size = _sha256_file(cand)
            except OSError:
                continue
            if sha != found.sha256 or size != found.bytes \
                    or immutable_now() != before:
                continue
            # The SOURCE is read once here too, exactly as the copy would
            # have read it: a source that no longer hashes to the verified
            # digest is refused, linked snapshot or not.
            src_sha, src_size = _sha256_file(found.absolute_path)
            if src_sha != found.sha256 or src_size != found.bytes:
                raise SourceCensusError(
                    f"{found.source_id}: digest mismatch while copying -- "
                    f"the bytes read hash {src_sha} ({src_size} bytes), the "
                    f"verified input was {found.sha256} ({found.bytes} "
                    f"bytes)")
            try:
                os.link(cand, part)
            except OSError:
                continue
            try:
                if immutable_now() != before:
                    continue              # changed since the hash: not used
                published.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.rename(part, published)
                except FileExistsError:
                    # another publisher won. Its file is judged on its own
                    # bytes; ours was never published and its name goes.
                    sha2, size2 = _sha256_file(published)
                    if sha2 == found.sha256 and size2 == found.bytes:
                        return sha2, size2, "ALREADY_PUBLISHED"
                    raise SourceCensusError(
                        f"a divergent file appeared at {published} during "
                        f"publish: it hashes {sha2}, the snapshot must hash "
                        f"{found.sha256}; neither is touched")
                # published: it must be the candidate's file, still read-only
                try:
                    pst = os.lstat(published)
                    ok = ((pst.st_dev, pst.st_ino) == before[:2]
                          and not pst.st_mode & 0o222
                          and immutable_now() == before)
                except OSError:
                    ok = False
                if not ok:
                    # the sibling was made writable (or replaced) while we
                    # published: a writable shared snapshot is not a
                    # snapshot. Withdraw OUR name only and copy instead.
                    _remove_name(published)
                    return None
                sha2, size2 = _sha256_file(published)
                if sha2 != found.sha256 or size2 != found.bytes:
                    _remove_name(published)
                    return None
                return sha2, size2, "LINKED_EXISTING"
            finally:
                _remove_name(part)        # only the extra NAME; never chmod
    return None


def _remove_name(path: Path) -> None:
    """Remove one NAME of a file without touching the file's attributes.
    A hard link to a read-only snapshot shares its read-only attribute, so
    clearing it to delete the name would make every sharer writable; on
    Windows the name is removed by handle with the ignore-read-only
    disposition instead. Missing is fine; anything else is left in place."""
    if not os.path.lexists(path):
        return
    try:
        os.remove(path)
        return
    except FileNotFoundError:
        return
    except OSError:
        if sys.platform != "win32":
            return
    kernel32 = ctypes.windll.kernel32
    kernel32.CreateFileW.restype = ctypes.c_void_p
    handle = kernel32.CreateFileW(
        str(path), 0x00010000,                       # DELETE
        0x00000001 | 0x00000002 | 0x00000004,        # share read/write/delete
        None, _OPEN_EXISTING, 0x00200000, None)      # open the name itself
    if handle is None or handle == _INVALID_HANDLE:
        return
    try:
        flags = ctypes.c_ulong(0x1 | 0x2 | 0x10)     # delete, POSIX, ignore RO
        kernel32.SetFileInformationByHandle(
            ctypes.c_void_p(handle), 21,             # FileDispositionInfoEx
            ctypes.byref(flags), ctypes.sizeof(flags))
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


@contextlib.contextmanager
def _deny_write(path: Path):
    """Hold `path` open for reading so that no process can open it for
    WRITING until this closes (delete and rename of a name stay possible:
    publishing renames one). Windows only; elsewhere an ordinary read
    handle, which denies nothing, and the attribute checks carry it."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateFileW.restype = ctypes.c_void_p
        handle = kernel32.CreateFileW(
            str(path), _GENERIC_READ, _FILE_SHARE_READ | 0x00000004,
            None, _OPEN_EXISTING, 0, None)
        if handle is None or handle == _INVALID_HANDLE:
            raise OSError(f"cannot guard {path}")
        try:
            yield
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    else:
        with open(path, "rb"):
            yield


@dataclass(frozen=True, slots=True)
class SnapshotLease:
    snapshot_path: Path
    sha256: str
    enforced: bool
    handle: int = field(default=-1, repr=False)


_GENERIC_READ = 0x80000000
_FILE_SHARE_READ = 0x00000001
_OPEN_EXISTING = 3
_INVALID_HANDLE = ctypes.c_void_p(-1).value


@contextlib.contextmanager
def snapshot_lease(snapshot: SourceSnapshot):
    """Hold the snapshot open with FILE_SHARE_READ only, so no other
    process can open it for writing or delete it while the child runs.
    Rehashes first: a lease on the wrong bytes is worse than none.

    Enforced on Windows through CreateFileW. Elsewhere the handle is an
    ordinary read handle and `enforced` says so rather than pretending.
    """
    sha, size = _sha256_file(snapshot.snapshot_path)
    if sha != snapshot.sha256 or size != snapshot.bytes:
        raise SourceCensusError(
            f"{snapshot.snapshot_path}: digest mismatch before lease -- "
            f"{sha} ({size} bytes) against {snapshot.sha256}")
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateFileW.restype = ctypes.c_void_p
        handle = kernel32.CreateFileW(
            str(snapshot.snapshot_path), _GENERIC_READ, _FILE_SHARE_READ,
            None, _OPEN_EXISTING, 0, None)
        if handle is None or handle == _INVALID_HANDLE:
            raise SourceCensusError(
                f"cannot lease {snapshot.snapshot_path}: CreateFileW error "
                f"{ctypes.get_last_error()}")
        try:
            yield SnapshotLease(snapshot.snapshot_path, sha, True, handle)
        finally:
            kernel32.CloseHandle(ctypes.c_void_p(handle))
    else:
        with open(snapshot.snapshot_path, "rb") as handle:
            yield SnapshotLease(snapshot.snapshot_path, sha, False,
                                handle.fileno())
