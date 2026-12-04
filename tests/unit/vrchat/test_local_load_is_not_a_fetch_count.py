"""A LOCAL LOAD FETCHES TOO, so a fetch count cannot say what was worn.

`record_not_live`, and one of the plainest instances of it in the tree.
The correction was WRITTEN on 2026-09-05 -- `local_load_observed` went
into `tools/lb_vrclog.py` with a comment naming `classify_session` as
the thing it corrected, and saying in as many words that the classifier
"called this very session PUBLISHED_AVATAR_WORN while the wearer was in
the local build". Nothing was rewired. `factory/avatar/cli.py` kept
calling `classify_session`, and `factory/readiness.py` checked only that
the STRING "def local_load_observed" appeared in the file -- a check a
dead function passes, and it passed, green, for eight days.

On 2026-09-13 22:22 Gary wore the Lord Z local Build & Test bundle,
photographed it in the headset on Quest 3 through PCVR, and the factory
refused to record his verdict: `TEST_INVALID_WRONG_AVATAR`, reason "5
avatar bundle fetch line(s) and no local load marker".

Both halves of that reason were wrong.

  * THE FETCHES WERE REAL AND MEANT NOTHING. VRChat routes a local
    bundle through the same AssetBundleDownloadManager as a published
    one. Four of the five belonged to the default avatar the wearer
    spawned in, before any switch; the fifth was the local bundle
    itself, printing "Starting download of Avatar @ unknown MB" for a
    file that was already on the disk.
  * THE "LOCAL LOAD MARKERS" WERE GUESSES AND MATCHED NOTHING. The
    module said so: "no verified positive sample of a local test load
    has been captured on this machine yet". Zero of them fire against a
    real local load. A count of zero guesses is not evidence of
    absence.

The discriminator is the avatar ID SHAPE at the LAST SWITCH:
`avtr_<uuid>` is published, `local:sdk_<slug>` is a local Build & Test
avatar. It needs no threshold, and it names the avatar, which is what
binds a physical result to a candidate.

The fixture beside this file is the real session, redacted. It is a
NEGATIVE fixture: a log that WOULD have fooled the code, asserted to no
longer fool it.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.record_not_live

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = Path(__file__).parent / "fixtures" / (
    "local-build-test-worn-2026-09-13.log")

_spec = importlib.util.spec_from_file_location(
    "lb_vrclog", REPO_ROOT / "tools" / "lb_vrclog.py")
vrclog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vrclog)

from factory.avatar import localtest  # noqa: E402


def test_the_session_gary_wore_is_never_read_as_published_and_never_certifies():
    """THE HEADLINE, corrected. This redacted 2026-09-13 log has NO actor evidence (no Initialize / PlayerAPI lines), so a switch in it
    cannot be attributed to the local player. It must never read as PUBLISHED again, and it must not certify: it is a diagnostic."""
    got = vrclog.classify_session(FIXTURE)
    assert got["verdict"] == vrclog.NOT_OBSERVED, got["why"]
    assert got["verdict"] != vrclog.PUBLISHED_WORN and got["episode"] is None and not got["worn_slug"]
    assert "diagnostic" in got["why"]


def test_the_diagnostic_still_names_the_avatar_it_saw_but_binds_nothing():
    """The legacy reading is kept as information only: it names what the last switch said, and binds no result."""
    got = vrclog.classify_session(FIXTURE)
    assert got["evidence"]["legacy_diagnostic"]["last_switch_slug"] == "lord-z"
    assert not got["worn_slug"]


def test_the_fetch_count_that_produced_the_false_refusal_is_still_there():
    """The evidence is unchanged; only the DECISION moved off it.

    If this count ever drops to zero the fixture has been trimmed, and
    the test would then pass for the wrong reason -- against a log that
    no longer contains the thing it was built to defeat.
    """
    evidence = vrclog.classify_session(FIXTURE)["evidence"]
    assert evidence["avatar_bundle_fetches"] == 5


def test_not_one_guessed_local_marker_matches_a_real_local_load():
    """Zero. Every one of `_LOCAL_MARKERS` was a guess, and all four
    miss. The old classifier required at least one of them to be
    present before it would concede a local load."""
    evidence = vrclog.classify_session(FIXTURE)["evidence"]
    assert evidence["local_marker_hits"] == 0


def test_the_wearer_spawned_in_a_published_avatar_first():
    """The first switch is into the default avatar, and it is why a
    session-wide count cannot answer a question about one moment."""
    switches = vrclog.classify_session(FIXTURE)["evidence"]["switches"]
    assert [row["to"] for row in switches] == ["Robot", "SDK: lord-z"]


def test_a_published_session_is_still_refused(tmp_path):
    """The gate has to keep its teeth. A classifier that answered
    LOCAL_BUILD_TEST_WORN for everything would pass every test above
    and certify a published avatar as a local test."""
    log = FIXTURE.read_text(encoding="utf-8").replace(
        "to avatar SDK: lord-z", "to avatar Some Published Avatar")
    scratch = tmp_path / "published_variant.log"
    scratch.write_text(log, encoding="utf-8", newline="")
    got = vrclog.classify_session(scratch)
    assert got["verdict"] == vrclog.PUBLISHED_WORN
    assert not got["worn_slug"]


def test_certify_refuses_a_log_with_no_actor_evidence_even_with_an_older_bundle(tmp_path):
    """NOT backwards compatibility we keep: the legacy reading used to certify on one unverified switching name plus a later
    local:sdk substring. Any remote player's switch could satisfy that. It is a diagnostic now; certify refuses it end to end."""
    import os
    bundle = tmp_path / "lord-z.vrca"
    bundle.write_bytes(b"not a real bundle, but a real digest")
    written = vrclog.parse_log_time("2026.09.13 22:00:00")
    os.utime(bundle, (written, written))
    classification = vrclog.classify_session(FIXTURE)
    record = localtest.certify(
        "lord-z",
        expected_sha256=localtest.sha256_file(bundle),
        expected_bytes=bundle.stat().st_size,
        directory=tmp_path,
        log_classification=classification)
    assert record["verdict"] == localtest.LOCAL_TEST_NOT_OBSERVED
    assert record["verdict"] not in localtest.PASSING


def test_the_cli_calls_the_classifier_that_delegates():
    """THE MIS-WIRE ITSELF. `classify_session` is the name every caller
    reaches, so it is `classify_session` that must not decide from its
    own census. Asserting the delegation here means a future edit that
    restores the fetch-count logic fails a test rather than silently
    refusing the next person's headset verdict."""
    source = (REPO_ROOT / "tools" / "lb_vrclog.py").read_text(
        encoding="utf-8")
    body = source[source.index("def classify_session("):]
    body = body[:body.index("def decisive(")]
    assert "_observed_from_lines(lines)" in body, (
        "classify_session no longer reaches the avatar-ID-shape decision")
    assert "_observed_from_lines(" in source[source.index("def local_load_observed("):source.index("def _observed_from_lines(")], (
        "local_load_observed no longer delegates to the shared decision")
    assert "if fetches and not locals_:" not in body, (
        "the fetch-count decision is back in classify_session")


def test_readiness_measures_the_behaviour_not_the_text():
    """`factory.readiness` used to grep for the function's DEFINITION,
    which is the record-not-live error in its purest form."""
    from factory import readiness

    ok, why = readiness._identity_discriminates()
    assert ok, why
    source = (REPO_ROOT / "factory" / "readiness.py").read_text(
        encoding="utf-8")
    assert '"def local_load_observed" in vrclog.read_text' not in source


def test_the_avatar_id_pattern_can_actually_match():
    """A regex that matches nothing reports a reassuring zero.

    `_AVATAR_ID` held two literal backspace bytes where a word boundary
    was meant -- written out through a string that interpreted the
    escape before it reached the file -- so `published_ids_seen` was 0
    in every session ever classified. That zero is not a discriminator
    and never was, but a reader looking for one would have found it.
    """
    assert vrclog._AVATAR_ID.findall(
        "Loading Avatar Data:avtr_00000000-0000-4000-8000-000000000002")
    for path in (REPO_ROOT / "tools" / "lb_vrclog.py",
                 REPO_ROOT / "factory" / "readiness.py",
                 REPO_ROOT / "factory" / "avatar" / "localtest.py"):
        assert chr(8) not in path.read_text(encoding="utf-8"), path
