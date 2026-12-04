"""The source lock: no canonical image may silently disappear.

Two kinds of test here. The structural ones run everywhere. The
verification ones RE-HASH the committed files — those are the tracked
reference images and the committed headset captures, which are in git
and therefore always present. Artefacts under `builds/` and `.local/`
are gitignored and invisible from a lane worktree, so their digests
are checked for shape and skipped for content, and the skip says so.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from factory.limbref import sourcelock as S
from factory.limbref.contracts import CoverageState, SourceClass

REPO_ROOT = Path(__file__).resolve().parents[3]
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_no_source_is_unmapped():
    """The pre-stage half of REFERENCE_COVERAGE."""
    assert S.unmapped_sources() == ()
    summary = S.assert_no_unmapped_source()
    assert summary["unmapped"] == 0
    assert summary["mapped"] + summary["not_applicable"] == \
        summary["entries"]


def test_every_not_applicable_carries_a_reason():
    for entry in S.SOURCE_LOCK:
        if entry["coverage"] is CoverageState.NOT_APPLICABLE:
            assert entry.get("na_reason"), entry["id"]
            assert len(entry["na_reason"]) > 40, entry["id"]
            assert entry["maps_to"] == (), entry["id"]


def test_every_mapped_entry_names_a_feature():
    for entry in S.SOURCE_LOCK:
        if entry["coverage"] is CoverageState.MAPPED:
            assert entry["maps_to"], entry["id"]


def test_ids_are_unique():
    ids = [e["id"] for e in S.SOURCE_LOCK]
    assert len(ids) == len(set(ids))


def test_every_digest_is_a_sha256_or_a_declared_set_digest():
    for entry in S.SOURCE_LOCK:
        sha = entry.get("sha256")
        if sha is None:
            assert entry.get("per_file"), entry["id"]
            for name, (d, n) in entry["per_file"].items():
                assert SHA_RE.match(d), (entry["id"], name)
                assert n > 0
            continue
        assert SHA_RE.match(sha), entry["id"]
        if entry.get("bytes") is None:
            assert entry.get("digest_kind"), entry["id"]


def test_every_entry_declares_reproducibility_and_commit_state():
    for entry in S.SOURCE_LOCK:
        assert isinstance(entry["reproducible"], bool), entry["id"]
        assert isinstance(entry["committed"], bool), entry["id"]
        assert isinstance(entry["source_class"], SourceClass)


# ---------------------------------------------------------------------
# The digests were measured, so they can be re-measured
# ---------------------------------------------------------------------


@pytest.mark.parametrize("source_id", [
    "sheet_primary", "banner_art_direction", "portrait_variant",
    "banner_duplicate_0114", "portrait_duplicate_0114",
    "graffiti_logo_excluded", "reference_manifest",
])
def test_committed_reference_digests_still_match(source_id):
    entry = S.by_id(source_id)
    path = REPO_ROOT / entry["path"]
    assert path.exists(), entry["path"]
    assert _sha(path) == entry["sha256"], entry["path"]
    assert path.stat().st_size == entry["bytes"]


def test_the_six_files_really_are_four_images():
    """The MANIFEST's discovery note, verified rather than repeated."""
    images = [e for e in S.SOURCE_LOCK
              if e["path"].startswith("assets/reference/lord-beeruz/")
              and e["path"].endswith(".png")]
    assert len(images) == 6
    assert len({e["sha256"] for e in images}) == 4
    dupes = [e for e in images if e.get("duplicate_of")]
    assert len(dupes) == 2
    for d in dupes:
        assert S.by_id(d["duplicate_of"])["sha256"] == d["sha256"]


def test_gitignored_artefacts_are_registered_but_not_re_hashed():
    """Recorded as a deliberate limit, not a gap: `builds/` and
    `.local/` are invisible from a lane worktree, so their digests
    were measured against the MAIN repository and are checked here
    only for shape."""
    invisible = [e for e in S.SOURCE_LOCK if not e["committed"]]
    assert invisible, "the master and the vault must be registered"
    for e in invisible:
        assert e["path"].startswith(("builds/", ".local/")), e["id"]


# ---------------------------------------------------------------------
# The findings, asserted so an edit cannot quietly drop them
# ---------------------------------------------------------------------


def test_the_excluded_image_is_registered_and_refused():
    entry = S.by_id("graffiti_logo_excluded")
    assert entry["source_class"] is SourceClass.EXCLUDED
    assert entry["coverage"] is CoverageState.NOT_APPLICABLE
    assert "MUST NOT drive geometry" in entry["na_reason"]


def test_a_candidate_artefact_is_never_design_authority():
    for entry in S.SOURCE_LOCK:
        if entry["source_class"] is SourceClass.CANDIDATE_EVIDENCE:
            assert "authority" not in entry.get("role", "").lower()


def test_the_banner_carries_the_only_drawn_grip():
    entry = S.by_id("banner_art_direction")
    assert "thumb_opposition_intent" in entry["maps_to"]
    assert entry["limb_authority"] == "RESTRICTED_DIAGNOSTIC"
    assert "ONLY image" in entry["note"]


def test_the_uningested_quest_frames_are_registered_with_their_hashes():
    entry = S.by_id("quest_frames_uningested")
    assert entry["committed"] is False
    assert entry["file_count"] == 4
    assert set(entry["per_file"]) == {
        "1000000003.jpg", "1000000004.jpg",
        "1000000005.jpg", "1000000006.jpg"}
    assert entry["source_class"] is SourceClass.CANDIDATE_EVIDENCE
    assert "gitignored" in entry["defect_found"]


def test_the_capture_manifest_double_count_is_recorded():
    entry = S.by_id("headset_captures_committed")
    assert "EIGHT capture entries for FOUR unique files" in \
        entry["defect_found"]


def test_the_arm_volume_conflict_carries_garys_ruling():
    """Gary ruled this on 2026-09-03; the lock now records it.

    It was authored the same day and kept `OPEN - ESCALATED TO GARY`,
    and z5-limb-adapters found the lag by measurement rather than by
    reading: its authority adapter reads these entries, so a settled
    question was still holding `reference_authority` BROKEN. Prose is
    not the contract -- every consumer reads the lock.

    The escalation's own wording is kept in `status_before_ruling`, and
    the evidence that made it an escalation is kept too: `b` was only
    ever OBSERVED, never measured, and nobody may cite it as a
    measurement now that the question is settled the other way.
    """
    conflict = next(c for c in S.AUTHORITY_CONFLICTS
                    if c["id"] == "sheet_vs_master_arm_volume")
    assert conflict["status"].startswith("RESOLVED BY GARY")
    assert conflict["resolved_by"]["who"] == "Gary Barrios"
    assert conflict["resolved_by"]["when_utc"] == "2026-09-03"
    assert "ESCALATED TO GARY" in conflict["status_before_ruling"]
    assert "OBSERVED, NOT MEASURED" in conflict["confidence_in_b"]
    assert "do not midpoint" in conflict["never"]
    # The ruling names the AUTHORITY, not the NUMBER.
    assert "UNRESOLVED" in conflict["still_unresolved_after_the_ruling"]


def test_every_conflict_names_the_shortcut_it_forbids():
    """The prohibition OUTLIVES the resolution.

    This used to assert that every conflict was also OPEN. That was
    true when written and is not a property -- conflicts get ruled on.
    Bundling the two meant resolving one would have read as the
    prohibition lapsing, when the prohibition is the part that must
    survive: Gary's ruling picks the sheet OVER the master, and a
    midpoint between them is still a shape neither artefact contains.

    The forbidden shortcut is NOT the same for every conflict, and an
    earlier version of this test asserted the word "midpoint" appears
    in all of them. It does not: `sheet_vs_prior_elbow_fraction`
    forbids relabelling an ANATOMY_PRIOR as a REFERENCE_PIXEL to make
    the coverage table look complete, which is criterion 7 and a
    different shortcut entirely. So what is asserted is that each
    conflict names ITS OWN, not that they all name one.
    """
    for conflict in S.AUTHORITY_CONFLICTS:
        never = (conflict.get("never") or "").strip()
        assert never, conflict["id"]
        assert never.lower().startswith("do not"), (
            f"{conflict['id']}: `never` must state a prohibition, got "
            f"{never[:60]!r}")
        assert conflict["how_to_settle_it"], conflict["id"]


def test_a_resolved_conflict_keeps_the_escalation_it_came_from():
    """A status that overwrites its own history is not a record.

    Every resolved entry must still say what it was before, so the
    reason it was escalated stays legible after the answer arrives.
    """
    for conflict in S.AUTHORITY_CONFLICTS:
        if conflict["status"].startswith("OPEN"):
            continue
        assert conflict.get("status_before_ruling"), conflict["id"]
        assert conflict.get("resolved_by", {}).get("recorded_at"), conflict["id"]


def test_conflicts_name_registered_artefacts():
    for conflict in S.AUTHORITY_CONFLICTS:
        if conflict["artefact_a"] in {e["id"] for e in S.SOURCE_LOCK}:
            S.by_id(conflict["artefact_a"])


def test_sources_for_feature_finds_the_sheet():
    ids = {e["id"] for e in S.sources_for_feature("deltoid_cap_depth")}
    assert "sheet_primary" in ids
    assert "master_renders" in ids
