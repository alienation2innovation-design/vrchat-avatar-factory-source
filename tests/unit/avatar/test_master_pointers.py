"""No master pointer may cite a worker's scratch namespace for evidence.

`builds/_work/lord-beeruz/CURRENT-PC-MASTER.json` carried **8 evidence
pointers** at **4 files** inside `builds/_agents/z-a-zyvrax-master/` --
a RETIRED lane's output namespace. All 8 resolved on the day this was
written. The defect is not that they were broken; it is that nothing
keeps them there, and a pointer reads like a citation right up until
somebody follows it.

`z6-export-durability` fixed exactly this shape for
`manifests/lord-zyvrax.json` and did not reach the master pointer.
`tests/unit/avatar/test_manifest_durability.py` is that lane's guard and
this is its sibling: same property, the other file.

WHAT THE PROPERTY IS NOT
------------------------
"No file under `builds/_work/` may contain the string
`builds/_agents/`" is the obvious rule and it is WRONG. Measured on the
live tree, five files match it and only one is a defect:

    CURRENT-PC-MASTER.json          8 live evidence pointers   DEFECT
    2.1.0-pc-unity-export/u0_export.json
                                    4 refs, all under /relocation
    u0_export.original.json         the pre-relocation snapshot, kept
    _jobs/u0_export.job.json        out_dir: where the job really ran
    _logs/u0_export.log             a log line

The last four are HISTORY. `/relocation` is provenance
`z6-export-durability` deliberately kept -- its own test asserts that
only `/relocation` may name the namespace -- and a job record and a log
are accounts of what happened. A guard that flagged them would have
been red on z6's correct work, and the only way to make it green would
have been to falsify a run log. So this guard separates a POINTER
somebody dereferences from a RECORD of the past, and the separation is
asserted, not assumed: `test_the_history_exclusion_is_load_bearing`
fails if `/relocation` ever stops carrying a reference, which would mean
the exclusion had quietly become decorative.

THE CARVE-OUT
-------------
The lane that found this may not write `CURRENT-PC-MASTER.json` -- it is
forbidden to every lane, and the repair ships as a proposal the Lead
applies. So, exactly as z6 did, this is a two-state guard: while the
file still hashes to the unrepaired bytes it is excused, and the excuse
is pinned to that sha256 AND to the exact 8 JSON pointers, so it cannot
stretch to cover a different defect or a different file. The moment the
Lead applies the proposal the hash changes, the excuse evaporates, and
the file is held to the same rule as everything else.
"""
import hashlib
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
WORK = REPO / "builds" / "_work"
POINTER_REL = "builds/_work/lord-beeruz/CURRENT-PC-MASTER.json"
POINTER = REPO / POINTER_REL

FRAGILE_ROOT = "builds/_agents/"
SOURCE_ROOT = "builds/_agents/z-a-zyvrax-master"
DURABLE_ROOT = "builds/_work/lord-beeruz/9.0.0-pc-master-evidence"

#: The bytes as z14-master-pointers found them. The excuse below is
#: pinned to this and dies with it.
UNREPAIRED_POINTER_SHA256 = (
    "e65d016a666235a21be2bc2c1f210be0280812a456f86a930f33470c4fd2cb80")

#: Exactly the 8 leaves that were fragile. The carve-out asserts this
#: set, so an excused file cannot smuggle a ninth.
KNOWN_FRAGILE_POINTERS = (
    "/chain/4/evidence/c9_verify",
    "/chain/4/evidence/geometry_identity",
    "/chain/4/evidence/measurements_four_builds",
    "/chain/4/evidence/promotion_dry_run",
    "/evidence/c9_verify",
    "/evidence/geometry_identity",
    "/evidence/measurements_four_builds",
    "/evidence/promotion_dry_run",
)

#: durable name -> (path in the retired lane, sha256 measured on BOTH
#: sides at relocation time)
ARTEFACTS = {
    "c9_verify.json": (
        "c9/c9_verify.json",
        "0be9f1e510df902da9e6c08d55dd45c304d89627f994216fabd627b5d7e6ee09"),
    "za_measure.json": (
        "measure/za_measure.json",
        "5178ce95580fd67796e93ab13807a3e9d46fbf191c266e7e843fa48fc89b1e1e"),
    "promotion-dry-run.json": (
        "promotion-dry-run.json",
        "c9e551ca2d98a4c52e95dbc9a4a99675f5417df5370982cd7de735d20ed01e06"),
    "zyvrax-candidate-master.json": (
        "zyvrax-candidate-master.json",
        "b03c79953620a7ff533632684bf1ed135d89e1da0cbcc2e0141cd86f2ab59a3f"),
}

#: A JSON pointer under one of these is a record of the past, not a
#: citation to follow.
HISTORY_PREFIXES = ("/relocation",)

#: Directories and suffixes that hold accounts of runs rather than
#: pointers. A log is never rewritten to make a guard green.
EXCLUDED_DIRS = ("_jobs", "_logs")
EXCLUDED_SUFFIX = ".original.json"

#: A directory holding this file is a VERBATIM relocated evidence set:
#: byte-for-byte copies of records that were written somewhere else.
#: Such a copy may legitimately contain prose naming where it came from
#: -- `promotion-dry-run.json` does, in a `READ_BEFORE_APPLYING` note --
#: and it must not be edited, because byte-identity with the source is
#: the entire point of relocating it.
#:
#: This is not a hole. The pointer scan is REPLACED by a stricter
#: obligation, asserted below: every file in such a directory must be
#: declared in the marker and must match its declared sha256. You
#: cannot park an unverified file here to dodge the scan.
RELOCATION_MARKER = "relocation.json"
RELOCATION_SCHEMA = "af-evidence-relocation/1"


# --- the checker -----------------------------------------------------

def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def agent_namespace_references(node, pointer=""):
    """Every JSON pointer whose value names an agent output namespace.

    Walks the whole document: the two blocks that were wrong here sat at
    `/evidence` and at `/chain/4/evidence`, four levels apart.
    """
    hits = []
    if isinstance(node, dict):
        for key, value in node.items():
            hits += agent_namespace_references(value, pointer + "/" + key)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            hits += agent_namespace_references(
                value, pointer + "/" + str(index))
    elif isinstance(node, str) and FRAGILE_ROOT in node.replace("\\", "/"):
        hits.append((pointer, node))
    return sorted(hits)


def live_references(node):
    """The references that are citations, with history filtered out."""
    return [(pointer, value)
            for pointer, value in agent_namespace_references(node)
            if not pointer.startswith(HISTORY_PREFIXES)]


def relocated_sets():
    """Every directory under `builds/_work/**` that declares itself a
    verbatim relocated evidence set."""
    if not WORK.is_dir():
        return []
    found = []
    for marker in sorted(WORK.rglob(RELOCATION_MARKER)):
        try:
            document = load(marker)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue
        if document.get("schema") == RELOCATION_SCHEMA:
            found.append(marker.parent)
    return found


def pointer_files():
    """Every JSON under `builds/_work/**` that is a pointer, not a
    record."""
    if not WORK.is_dir():
        return []
    relocated = relocated_sets()
    found = []
    for path in sorted(WORK.rglob("*.json")):
        parts = path.relative_to(WORK).parts
        if any(part in EXCLUDED_DIRS for part in parts):
            continue
        if path.name.endswith(EXCLUDED_SUFFIX):
            continue
        if any(directory == path.parent for directory in relocated):
            continue
        found.append(path)
    return found


# --- the scanner, shown firing ---------------------------------------
# These need no builds/ tree and run in every environment. A guard that
# has never been observed to fail proves nothing about the tree it
# passes on.

def test_the_scanner_catches_a_planted_agent_pointer():
    planted = {"evidence": {"c9_verify":
                            "builds/_agents/z-some-lane/c9/c9_verify.json"}}
    assert live_references(planted) == [
        ("/evidence/c9_verify",
         "builds/_agents/z-some-lane/c9/c9_verify.json")]


def test_the_scanner_catches_one_buried_in_a_list():
    planted = {"chain": [{"ok": 1},
                         {"evidence": {"x": "builds/_agents/z/y.json"}}]}
    assert [p for p, _ in live_references(planted)] == [
        "/chain/1/evidence/x"]


def test_the_scanner_catches_a_windows_separator():
    planted = {"e": r"builds\_agents\z-a-zyvrax-master\c9\c9_verify.json"}
    assert len(live_references(planted)) == 1


def test_the_scanner_passes_a_durable_pointer():
    clean = {"evidence": {"c9_verify": f"{DURABLE_ROOT}/c9_verify.json"}}
    assert live_references(clean) == []


def test_history_is_not_a_pointer():
    """The distinction the whole guard turns on."""
    doc = {"relocation": {"original_location": SOURCE_ROOT},
           "evidence": {"c9_verify": f"{DURABLE_ROOT}/c9_verify.json"}}
    assert len(agent_namespace_references(doc)) == 1
    assert live_references(doc) == []


def test_a_job_record_and_a_log_are_out_of_scope_by_path():
    names = [p.name for p in pointer_files()]
    assert not any(n.endswith(EXCLUDED_SUFFIX) for n in names)


# --- the live tree ---------------------------------------------------

def _evidence_present() -> bool:
    """Ask whether the evidence is readable, NOT whether `builds/`
    exists.

    Every AF lane creates `builds/_agents/<its own id>/` in its own
    worktree because the deliverable binding tells it to. A guard keyed
    on `builds/`existing therefore flips from skip to run halfway
    through a lane's own session and fails it on evidence that only ever
    lived in the main repo. `test_manifest_durability` was bitten by
    exactly this and fixed it the same way.
    """
    return (REPO / DURABLE_ROOT).is_dir()


needs_builds = pytest.mark.skipif(
    not _evidence_present(),
    reason="the relocated PC master evidence is not in this tree -- "
           "builds/ is gitignored, so a worker worktree has none of it")


@needs_builds
def test_no_work_pointer_file_cites_an_agent_namespace():
    """The property. One file is excused, by hash, until the Lead
    applies the repair -- and the excuse names every pointer it
    covers."""
    offenders = {}
    for path in pointer_files():
        try:
            document = load(path)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        live = live_references(document)
        if live:
            offenders[path.relative_to(REPO).as_posix()] = [
                p for p, _ in live]

    excused = set()
    if POINTER.is_file() and sha256_of(POINTER) == UNREPAIRED_POINTER_SHA256:
        # Still the bytes z14 found. The excuse is exact: these 8 and
        # nothing else.
        assert offenders.get(POINTER_REL) == list(KNOWN_FRAGILE_POINTERS), (
            "the unrepaired master pointer no longer carries exactly the 8 "
            "known-fragile pointers; the carve-out does not cover this")
        excused.add(POINTER_REL)

    remaining = {k: v for k, v in offenders.items() if k not in excused}
    assert remaining == {}, (
        "these builds/_work pointer files cite a worker scratch namespace "
        f"for evidence: {remaining}")


@needs_builds
def test_the_history_exclusion_is_load_bearing():
    """If nothing under `/relocation` names the fragile root any more,
    the exclusion has become decorative and this guard is quietly
    weaker than it reads."""
    record = REPO / "builds/_work/lord-beeruz/2.1.0-pc-unity-export/u0_export.json"
    if not record.is_file():
        pytest.skip("z6's relocated export record is not in this tree")
    document = load(record)
    history = [p for p, _ in agent_namespace_references(document)
               if p.startswith(HISTORY_PREFIXES)]
    assert history, "the exclusion is exercising nothing"
    assert live_references(document) == [], (
        "z6's own record grew a live agent-namespace pointer")


@needs_builds
def test_a_relocated_set_declares_and_hashes_every_file_it_holds():
    """The obligation that pays for the exclusion above.

    A relocated evidence set is skipped by the pointer scan because its
    files are verbatim copies that must not be edited. In exchange it
    owes a stronger guarantee: every file it holds is named in the
    marker and matches its declared digest. An undeclared file sitting
    in one of these directories would otherwise be unscanned AND
    unverified, which is worse than either alone.
    """
    directories = relocated_sets()
    assert directories, "no relocated evidence set found to verify"
    for directory in directories:
        marker = load(directory / RELOCATION_MARKER)
        declared = {row["artefact"]: row
                    for row in marker["relocation"]["artefacts"]}
        present = sorted(p.name for p in directory.iterdir()
                         if p.is_file() and p.name != RELOCATION_MARKER)
        assert present == sorted(declared), (
            f"{directory.relative_to(REPO).as_posix()}: files present "
            f"{present} do not match files declared {sorted(declared)}")
        assert len(present) == marker["relocation"]["files_in_set"]
        for name, row in declared.items():
            assert sha256_of(directory / name) == row["sha256"], name
            assert row["byte_identical"] is True, name


@needs_builds
def test_the_durable_copies_are_byte_identical_to_the_originals():
    """Identity by hash on both sides. Size and mtime have each been
    believed in this repo and neither is identity."""
    for name, (source_rel, expected) in ARTEFACTS.items():
        durable = REPO / DURABLE_ROOT / name
        assert durable.is_file(), name
        assert sha256_of(durable) == expected, name
        original = REPO / SOURCE_ROOT / source_rel
        if not original.is_file():
            pytest.skip("the retired lane's namespace has been swept -- "
                        "which is the event this relocation survives")
        assert sha256_of(original) == sha256_of(durable), name


@needs_builds
def test_the_originals_were_copied_and_not_moved():
    """A retired lane's namespace is another lane's record and not this
    one's to empty. If the copy were ever wrong, the original is the
    only way back."""
    root = REPO / SOURCE_ROOT
    if not root.is_dir():
        pytest.skip("the retired lane's namespace has been swept")
    for _, (source_rel, _) in ARTEFACTS.items():
        assert (root / source_rel).is_file(), source_rel


@needs_builds
def test_every_durable_artefact_is_named_by_the_repaired_pointer():
    """A copy nothing cites is not evidence, it is a spare file.

    Skipped while the pointer is still unrepaired, because the naming is
    exactly what the Lead has not applied yet.
    """
    if not POINTER.is_file():
        pytest.skip("no master pointer in this tree")
    if sha256_of(POINTER) == UNREPAIRED_POINTER_SHA256:
        pytest.skip("the repair is proposed and not yet applied")
    text = POINTER.read_text(encoding="utf-8")
    for name in ARTEFACTS:
        assert f"{DURABLE_ROOT}/{name}" in text, name


@needs_builds
def test_every_builds_path_the_pointer_names_resolves():
    if not POINTER.is_file():
        pytest.skip("no master pointer in this tree")
    document = load(POINTER)
    missing = [(pointer, value)
               for pointer, value in _builds_paths(document)
               if not (REPO / value).exists()]
    assert missing == []


def _builds_paths(node, pointer=""):
    hits = []
    if isinstance(node, dict):
        for key, value in node.items():
            hits += _builds_paths(value, pointer + "/" + key)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            hits += _builds_paths(value, pointer + "/" + str(index))
    elif (isinstance(node, str) and node.startswith("builds/")
          and not node.endswith("/")):
        hits.append((pointer, node))
    return sorted(hits)
