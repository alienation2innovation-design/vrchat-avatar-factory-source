"""Z8 -- no platform's FBX may name a master that is not the promoted one.

THE DEFECT THIS EXISTS FOR. `manifests/lord-zyvrax.json` points Android
at `3.1.0-quest-rollback/lord-zyvrax-0.7.0-quest-good.fbx`. That FBX's
own export record, `q8_good_export.json`, records

    source_blend  0.9.0-pc-corrected/lord-zyvrax-1.0.0-pc-repaired.blend
    source_sha256 b8f1ac698a6b...

and the promoted master has been `5.0.0-pc-chainrepair/c15_solved.blend`
(`7fb2dbdbed07...`) since 2026-09-03T11:05:36Z. The Android half of a
two-platform product was exported from a master that predates the chain
repair, and it stayed shippable because nothing ever asked the question
this module asks.

WHY IT IS A SEPARATE CHECK AND NOT A LINE IN `parity`. `parity.check_fbx`
already computes this comparison and already reports `STALE` -- it has
since it was written. What it does NOT do is stop the answer there:
`check_unity_import` and `check_build` compare the import and the build
against *the FBX they were handed*, so both report `CURRENT` underneath
a `STALE` FBX. Each link is locally honest and the chain is globally
misleading, and `chain_current` is the only place the contradiction
surfaces -- one boolean, at the end, after four green rows.

So this module asks ONE question over the whole product at once, before
any per-link status exists to be read charitably:

    for every advertised platform, is the FBX this platform ships bound
    to the promoted master?

It is deliberately INDEPENDENT of `factory.avatar.parity`. It re-reads
the pointer, re-hashes the master and re-resolves the export record with
its own JSON-pointer walk, so it is a second measurement rather than a
restatement of parity's own verdict. If parity's shape changes, this
still fires.

ABSENCE IS FAILURE, NOT SILENCE. An export record that names no master
at all is `UNBOUND_ABSENT`, and that is a failure exactly like naming
the wrong one. Eight of the thirteen Quest export records on this
tree record no `source_sha256` whatsoever; under a rule that treated a
missing binding as "not applicable", every one of them would ship
unchallenged. `test_a_record_that_names_no_master_fails_rather_than_
skipping` is that rule shown firing.

WHAT THIS MODULE DOES NOT DO. It does not refuse a build, gate a
publish, or add a condition to any shared gate -- a lane may not do
that (WORKER-PROTOCOL-P0 section 5). It reports. Promoting
`audit_source_binding` into `parity.chain` as a refusal is a Lead
decision, and the argument for it is in
`docs/r14/ZYVRAX-QUEST-STALENESS.md`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from factory.avatar import manifest as manifest_mod
from factory.avatar import parity

REPO = Path(__file__).resolve().parents[3]

#: The two masters this campaign has been arguing about, as literals, so
#: the historical defect stays pinned in checkouts that have no
#: `builds/` at all. Both were read off the live tree on 2026-09-04:
#: `CURRENT-PC-MASTER.json.current_sha256` and
#: `3.1.0-quest-rollback/q8_good_export.json.source_sha256`.
PROMOTED_MASTER_SHA = (
    "7fb2dbdbed076747ad6e50d527b18a27dd95f3ad06aae725c4ec9b3d648d9f5c")
ROLLBACK_MASTER_SHA = (
    "b8f1ac698a6b5299d65fd3ce29259d2d4a2f421a8daad7505148cf2b45bc4042")

# --- verdicts --------------------------------------------------------

BOUND = "BOUND"                    # the record names the promoted master
UNBOUND_STALE = "UNBOUND_STALE"    # it names a DIFFERENT master
UNBOUND_ABSENT = "UNBOUND_ABSENT"  # it names no master at all
NO_MASTER = "NO_MASTER"            # nothing establishes a promoted master

#: Only one of them ships.
SATISFIED = (BOUND,)


# --- the checker -----------------------------------------------------

def _sha256(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _walk(document, pointer: str):
    """RFC 6901, enough of it for a provenance pointer.

    Written here rather than imported from `parity._pointer` on purpose:
    an independent check that borrows the thing it is checking is not
    independent.
    """
    if document is None or not pointer:
        return None
    node = document
    for raw in pointer.lstrip("/").split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, list):
            try:
                node = node[int(token)]
            except (ValueError, IndexError):
                return None
        elif isinstance(node, dict):
            if token not in node:
                return None
            node = node[token]
        else:
            return None
    return node


def promoted_master_sha(repo_root, provenance: dict) -> tuple:
    """`(sha256, why)` for the master the pointer promotes.

    The sha is MEASURED off the file, never taken from the pointer's
    own `current_sha256` claim -- a pointer that lies about its own
    master is exactly the case `parity.check_source` calls BROKEN.
    """
    repo_root = Path(repo_root)
    pointer_path = (provenance or {}).get("master_pointer")
    if not pointer_path:
        return None, "the manifest declares no provenance.master_pointer"
    record = _read_json(repo_root / pointer_path)
    if record is None:
        return None, f"no master pointer at {pointer_path}"
    declared = record.get("current")
    if not declared:
        return None, f"{pointer_path} names no current master"
    measured = _sha256(repo_root / declared)
    if measured is None:
        return None, f"the declared master is not on disk: {declared}"
    return measured, f"{declared} measured at {measured[:12]}"


def audit_source_binding(repo_root, manifest: dict) -> dict:
    """Is every advertised platform's FBX bound to the promoted master?

    One row per advertised platform. `unbound` names every platform
    whose row is not `BOUND`, so a caller cannot read four green fields
    and miss the fifth.
    """
    repo_root = Path(repo_root)
    rows = {}
    for advertised in parity.advertised_platforms(manifest):
        platform = parity.build_platform(advertised)
        resolved = manifest_mod.for_platform(manifest, platform)
        provenance = dict(resolved.get("provenance") or {})
        master, master_why = promoted_master_sha(repo_root, provenance)

        row = {
            "advertised_platform": advertised,
            "build_platform": platform,
            "fbx": (resolved.get("source_assets") or {}).get("fbx"),
            "export_record": provenance.get("export_record"),
            "promoted_master_sha256": master,
            "recorded_source_sha256": None,
        }

        if master is None:
            row.update(status=NO_MASTER, why=master_why)
            rows[advertised] = row
            continue

        record = _read_json(repo_root / (provenance.get("export_record")
                                        or "/nonexistent"))
        source_pointer = provenance.get("export_source_sha_pointer")
        recorded = _walk(record, source_pointer) if source_pointer else None
        row["recorded_source_sha256"] = recorded

        if not recorded:
            row.update(
                status=UNBOUND_ABSENT,
                why=("this platform's export record records no master, so "
                     "the FBX it ships cannot be bound to a generation. A "
                     "missing binding is a failure, not a pass"))
        elif recorded != master:
            row.update(
                status=UNBOUND_STALE,
                why=(f"this FBX was exported from {recorded[:12]} and the "
                     f"promoted master is {master[:12]}"))
        else:
            row.update(status=BOUND,
                       why="the FBX names the promoted master")
        rows[advertised] = row

    return {
        "schema": "af-platform-source-binding/1",
        "avatar_id": manifest["avatar"]["id"],
        "platforms": rows,
        "unbound": [name for name, row in rows.items()
                    if row["status"] not in SATISFIED],
        "every_platform_bound": all(row["status"] in SATISFIED
                                    for row in rows.values()),
    }


# --- a synthetic tree ------------------------------------------------

#: Ask `_tree` for an Android record that names whatever master the tree
#: ended up with. The master's sha is only known after it is written, so
#: the green case cannot pass a literal.
FROM_THE_MASTER = "<the promoted master>"

#: Leave `export_source_sha_pointer` out of the Android override
#: entirely, as opposed to setting it to an explicit JSON `null`. The
#: two are NOT the same thing and the difference is a real trap; see
#: `test_omitting_the_pointer_inherits_the_pc_one_it_does_not_unset_it`.
OMIT_POINTER = "<omit the key>"


def _tree(tmp_path: Path, android_source_sha, *,
          android_pointer="/source_sha256") -> dict:
    """A two-platform manifest whose PC half is always bound.

    `android_source_sha=None` writes an export record with no
    `source_sha256` key at all, which is the shape eight of the
    thirteen real Quest records have. `FROM_THE_MASTER` writes the green case.
    """
    work = tmp_path / "builds" / "_work" / "av"
    work.mkdir(parents=True)

    master = work / "master.blend"
    master.write_bytes(b"the promoted master")
    master_sha = _sha256(master)

    (work / "pc.fbx").write_bytes(b"pc")
    (work / "quest.fbx").write_bytes(b"quest")

    (work / "CURRENT-MASTER.json").write_text(json.dumps({
        "current": "builds/_work/av/master.blend",
        "current_sha256": master_sha,
    }), encoding="utf-8")

    (work / "u0_export.json").write_text(json.dumps({
        "source_blend": "builds/_work/av/master.blend",
        "source_sha256": master_sha,
        "export": {"sha256": _sha256(work / "pc.fbx")},
    }), encoding="utf-8")

    quest_record = {"sha256": _sha256(work / "quest.fbx")}
    if android_source_sha is FROM_THE_MASTER:
        quest_record["source_sha256"] = master_sha
    elif android_source_sha is not None:
        quest_record["source_sha256"] = android_source_sha
    (work / "q8_export.json").write_text(json.dumps(quest_record),
                                         encoding="utf-8")

    android_provenance = {
        "export_record": "builds/_work/av/q8_export.json",
        "export_fbx_sha_pointer": "/sha256",
    }
    if android_pointer is not OMIT_POINTER:
        android_provenance["export_source_sha_pointer"] = android_pointer

    manifest = {
        "avatar": {"id": "av"},
        "platforms": ["Windows", "Android"],
        "source_assets": {"fbx": "builds/_work/av/pc.fbx"},
        "provenance": {
            "master_pointer": "builds/_work/av/CURRENT-MASTER.json",
            "export_record": "builds/_work/av/u0_export.json",
            "export_fbx_sha_pointer": "/export/sha256",
            "export_source_sha_pointer": "/source_sha256",
        },
        "platform_builds": {
            "android": {
                "source_assets": {"fbx": "builds/_work/av/quest.fbx"},
                "provenance": android_provenance,
            },
        },
    }
    return {"manifest": manifest, "master_sha256": master_sha}


# --- WHAT GREEN LOOKS LIKE -------------------------------------------

def test_both_platforms_exported_from_the_promoted_master_are_bound(
        tmp_path):
    """The shape the tree must reach: a Quest FBX from THIS master.

    This is the only configuration the rule accepts, and writing it out
    is what makes the live failure below actionable rather than merely
    true -- it names the target state.
    """
    built = _tree(tmp_path, FROM_THE_MASTER)
    report = audit_source_binding(tmp_path, built["manifest"])

    assert report["every_platform_bound"] is True, report
    assert report["unbound"] == []
    for advertised in ("Windows", "Android"):
        assert report["platforms"][advertised]["status"] == BOUND


# --- WHAT RED LOOKS LIKE, three ways ---------------------------------

def test_an_fbx_from_a_superseded_master_is_named_and_refused(tmp_path):
    """THE LIVE DEFECT, as a unit test, on the real two shas.

    Pinned as literals so this keeps firing in a checkout that has no
    `builds/` -- which is every worktree git creates.
    """
    built = _tree(tmp_path, ROLLBACK_MASTER_SHA)
    report = audit_source_binding(tmp_path, built["manifest"])

    assert report["every_platform_bound"] is False
    assert report["unbound"] == ["Android"]

    android = report["platforms"]["Android"]
    assert android["status"] == UNBOUND_STALE
    assert android["recorded_source_sha256"] == ROLLBACK_MASTER_SHA
    assert android["recorded_source_sha256"] != android[
        "promoted_master_sha256"]
    assert ROLLBACK_MASTER_SHA[:12] in android["why"]

    # The PC half stays green, which is the whole point: the failure is
    # per platform and a green PC row must not mask a red Android one.
    assert report["platforms"]["Windows"]["status"] == BOUND


def test_a_record_that_names_no_master_fails_rather_than_skipping(
        tmp_path):
    """ABSENCE OF EVIDENCE IS FAILURE.

    Eight of the thirteen Quest export records on the live tree carry
    no `source_sha256` at all. If an unrecorded binding read as "nothing to
    compare", every one of them would pass this rule while being exactly
    as unbindable as the stale one.
    """
    built = _tree(tmp_path, None)
    report = audit_source_binding(tmp_path, built["manifest"])

    android = report["platforms"]["Android"]
    assert android["status"] == UNBOUND_ABSENT
    assert android["recorded_source_sha256"] is None
    assert report["unbound"] == ["Android"]
    assert "failure, not a pass" in android["why"]


def test_a_manifest_that_declares_a_null_source_pointer_is_unbound(
        tmp_path):
    """The other way to have no binding: decline to name one.

    `parity.check_fbx` treats a DECLARED absence more gently than an
    accidental one -- it says "(declared absent by the manifest)" and
    still returns UNPROVEN. For this rule the distinction earns nothing:
    a platform that declines to name its master is not thereby excused
    from having one.
    """
    built = _tree(tmp_path, ROLLBACK_MASTER_SHA, android_pointer=None)
    report = audit_source_binding(tmp_path, built["manifest"])

    assert report["platforms"]["Android"]["status"] == UNBOUND_ABSENT
    assert report["unbound"] == ["Android"]


def test_omitting_the_pointer_inherits_the_pc_one_it_does_not_unset_it(
        tmp_path):
    """A TRAP, asserted because it is counter-intuitive and load-bearing.

    `manifest.for_platform` DEEP MERGES the platform override onto the
    manifest, so a key left OUT of `platform_builds.android.provenance`
    is not absent -- it is inherited from the PC block. Android silently
    acquires the PC record's `/source_sha256` pointer and the Quest
    export record is read after all.

    Here that is harmless (the record has the key, and the answer is
    STALE rather than ABSENT). It would not be harmless if the two
    records had different internal shapes: the PC pointer would be
    walked against a Quest document and return nothing, and an empty
    result would read as "this stage records no master" when the truth
    is "the manifest asked the wrong question". `parity.check_fbx`
    documents exactly this, which is why the live manifest sets the
    pointer EXPLICITLY on the Android side instead of relying on
    inheritance.
    """
    built = _tree(tmp_path, ROLLBACK_MASTER_SHA,
                  android_pointer=OMIT_POINTER)
    android_block = built["manifest"]["platform_builds"]["android"]
    assert "export_source_sha_pointer" not in android_block["provenance"]

    resolved = manifest_mod.for_platform(built["manifest"], "android")
    assert resolved["provenance"]["export_source_sha_pointer"] == \
        "/source_sha256"

    report = audit_source_binding(tmp_path, built["manifest"])
    assert report["platforms"]["Android"]["status"] == UNBOUND_STALE
    assert report["unbound"] == ["Android"]


def test_a_missing_master_pointer_does_not_read_as_bound(tmp_path):
    """No master means no answer, and no answer is not a pass."""
    built = _tree(tmp_path, ROLLBACK_MASTER_SHA)
    built["manifest"]["provenance"].pop("master_pointer")
    report = audit_source_binding(tmp_path, built["manifest"])

    assert sorted(report["unbound"]) == ["Android", "Windows"]
    for advertised in ("Windows", "Android"):
        assert report["platforms"][advertised]["status"] == NO_MASTER


def test_the_rule_reads_every_advertised_platform_not_a_fixed_pair(
        tmp_path):
    """A hardcoded ('Windows', 'Android') is how a third platform ships
    uncertified. The list comes from the manifest."""
    built = _tree(tmp_path, ROLLBACK_MASTER_SHA)
    built["manifest"]["platforms"] = ["Windows"]
    report = audit_source_binding(tmp_path, built["manifest"])

    assert list(report["platforms"]) == ["Windows"]
    assert report["every_platform_bound"] is True


# --- the live tree ---------------------------------------------------

# A PERMANENT SKIP IS A TEST NOBODY EVER RUNS, so the tree is
# overridable, exactly as `test_depgraph.py` does it:
#
#     AF_PROVENANCE_LIVE_REPO=C:\Projects\vrchat-avatar-factory
#         python -m pytest tests/unit/avatar/test_platform_provenance.py
#
# That is how the RED result recorded in
# `docs/r14/ZYVRAX-QUEST-STALENESS.md` was produced.

LIVE_REPO = Path(os.environ.get("AF_PROVENANCE_LIVE_REPO") or REPO)
_LIVE = (LIVE_REPO / "builds" / "_work").is_dir()
live_only = pytest.mark.skipif(
    not _LIVE, reason="builds/_work is gitignored and absent from this "
                      "worktree; set AF_PROVENANCE_LIVE_REPO to a tree "
                      "that has the artefacts")


@pytest.mark.live_evidence
@live_only
def test_every_shipped_platform_is_bound_to_the_promoted_master():
    """RED ON THE LIVE TREE TODAY, and that is the finding.

    Android reports UNBOUND_STALE: exported from b8f1ac698a6b, promoted
    master 7fb2dbdbed07. It goes green when, and only when, the Quest
    chain is re-run from the current master -- not when the manifest is
    repointed at some other FBX already on disk: a census of all thirteen
    Quest export records found that NONE names 7fb2dbdbed07, and the five
    that name any master name b8f1ac698a6b, 9fae9b36c7b0 or 09c8f0d25775.
    """
    manifest = manifest_mod.load(
        LIVE_REPO / "manifests" / "lord-zyvrax.json", LIVE_REPO)
    report = audit_source_binding(LIVE_REPO, manifest)
    assert report["unbound"] == [], json.dumps(
        {name: report["platforms"][name]
         for name in report["unbound"]}, indent=2)


@pytest.mark.live_evidence
@live_only
def test_the_live_windows_half_is_the_control():
    """The negative control for the test above.

    If BOTH platforms were unbound the rule would be indistinguishable
    from one that never passes. Windows is bound on this tree, so the
    Android failure is a real per-platform difference and not the rule
    misfiring.
    """
    manifest = manifest_mod.load(
        LIVE_REPO / "manifests" / "lord-zyvrax.json", LIVE_REPO)
    report = audit_source_binding(LIVE_REPO, manifest)
    windows = report["platforms"]["Windows"]
    assert windows["status"] == BOUND, windows
    assert windows["recorded_source_sha256"] == PROMOTED_MASTER_SHA
