"""The gate that would have caught three false HUMAN_TEST_READY reports.

Every one of these controls is a state that was TRUE while the wrong
avatar was being worn. None of them is hypothetical: the factory wrote a
current bundle, re-hashed it, matched it, watched the directory, and
reported READY, while Gary put on a published avatar and saw a build from
two days earlier. Three times.

So the tests are written as refusals first. A gate that only proves the
happy path would have passed on all three occasions.
"""

from __future__ import annotations

import hashlib

import pytest

from factory.avatar import localtest as lt


AVATAR = "lord-zyvrax"


def _write(directory, name, body=b"bundle-bytes", mtime=None):
    path = directory / (name + lt.SUFFIX)
    path.write_bytes(body)
    if mtime is not None:
        import os
        os.utime(path, (mtime, mtime))
    return path


def _sha(body):
    return hashlib.sha256(body).hexdigest()


def _worn(verdict, why="synthetic"):
    # A LOCAL verdict must now name the slug it saw and when the switch happened (after any bundle these tests write);
    # a classification without them is refused by `certify` -- see test_observed_test_episode.py.
    row = {"verdict": verdict, "why": why}
    if verdict == "LOCAL_BUILD_TEST_WORN":
        digest = "d" * 64
        row.update(worn_slug=AVATAR, worn_since_epoch=4_000_000_000.0, log_sha256=digest,
                   evidence={"log": {"sha256": digest, "growing": False, "changed_during_read": False}},
                   episode={"id": "L10", "start_line": 10, "missing_evidence": [],
                            "evidence": {"init_line": 14, "unpack_line": 9, "descriptor_line": 12, "ready_line": 13, "local_id_line": 8}})
    return row


# ------------------------------------------------------------------
# A. the incident itself
# ------------------------------------------------------------------

def test_a_published_avatar_worn_refuses_even_with_a_perfect_bundle(
        tmp_path):
    """THE ONE THAT MATTERS. Everything about the file is right and the
    wrong avatar was worn anyway."""
    body = b"current-bundle"
    _write(tmp_path, AVATAR, body, mtime=2000.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     expected_bytes=len(body), run_started_utc=1000.0,
                     directory=tmp_path,
                     log_classification=_worn("PUBLISHED_AVATAR_WORN"))
    assert got["verdict"] == lt.PUBLISHED_AVATAR_WORN
    assert got["verdict"] not in lt.PASSING
    assert "PUBLISHED" in got["why"]


# ------------------------------------------------------------------
# B. an older file than the run that claims it
# ------------------------------------------------------------------

def test_b_a_bundle_older_than_the_run_is_stale(tmp_path):
    body = b"yesterdays-bundle"
    _write(tmp_path, AVATAR, body, mtime=500.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     run_started_utc=1000.0, directory=tmp_path,
                     log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert got["verdict"] == lt.LOCAL_TEST_STALE


# ------------------------------------------------------------------
# C. the only passing shape
# ------------------------------------------------------------------

def test_c_a_current_bundle_actually_worn_is_the_only_pass(tmp_path):
    body = b"the-real-thing"
    _write(tmp_path, AVATAR, body, mtime=2000.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     expected_bytes=len(body), run_started_utc=1000.0,
                     directory=tmp_path,
                     log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert got["verdict"] == lt.LOCAL_TEST_CURRENT
    assert got["verdict"] in lt.PASSING
    assert "session: local actor proven" in got["binding_strength"]


# ------------------------------------------------------------------
# D. uncertainty is never a pass
# ------------------------------------------------------------------

def test_d_an_ambiguous_session_is_not_a_pass(tmp_path):
    body = b"cannot-tell"
    _write(tmp_path, AVATAR, body, mtime=2000.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     run_started_utc=1000.0, directory=tmp_path,
                     log_classification=_worn("AMBIGUOUS"))
    assert got["verdict"] == lt.AMBIGUOUS
    assert got["verdict"] not in lt.PASSING


def test_d2_no_session_examined_is_not_a_pass(tmp_path):
    """A perfect file and nobody looked at the client. This is precisely
    the state the old gate called READY."""
    body = b"unobserved"
    _write(tmp_path, AVATAR, body, mtime=2000.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     run_started_utc=1000.0, directory=tmp_path,
                     log_classification=None)
    assert got["verdict"] == lt.LOCAL_TEST_NOT_OBSERVED
    assert got["verdict"] not in lt.PASSING


# ------------------------------------------------------------------
# the report is never trusted about its own bytes
# ------------------------------------------------------------------

def test_a_receipt_that_lies_about_its_sha_is_caught(tmp_path):
    """The bundle sha was the one link copied from a report and never
    re-computed. It is re-computed here."""
    _write(tmp_path, AVATAR, b"what-is-actually-on-disk", mtime=2000.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(b"what-the-report-claims"),
                     run_started_utc=1000.0, directory=tmp_path,
                     log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert got["verdict"] == lt.WRONG_GENERATION


def test_a_file_edited_after_the_report_is_caught(tmp_path):
    body = b"as-built"
    path = _write(tmp_path, AVATAR, body, mtime=2000.0)
    expected = _sha(body)
    path.write_bytes(b"edited-afterwards")
    import os
    os.utime(path, (2000.0, 2000.0))
    got = lt.certify(AVATAR, expected_sha256=expected,
                     run_started_utc=1000.0, directory=tmp_path,
                     log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert got["verdict"] == lt.WRONG_GENERATION


def test_an_empty_directory_is_no_local_test(tmp_path):
    got = lt.certify(AVATAR, expected_sha256="0" * 64,
                     directory=tmp_path)
    assert got["verdict"] == lt.NO_LOCAL_TEST


def test_a_missing_expected_sha_is_unmeasured_not_a_pass(tmp_path):
    _write(tmp_path, AVATAR, b"x", mtime=2000.0)
    got = lt.certify(AVATAR, expected_sha256=None, directory=tmp_path,
                     log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert got["verdict"] == lt.UNMEASURED


# ------------------------------------------------------------------
# the sibling count -- two entries in the list is what caused this
# ------------------------------------------------------------------

def test_other_factory_artifacts_are_reported(tmp_path):
    """Gary had two entries to choose between and chose wrong. The gate
    says how many alternatives exist rather than assuming one."""
    body = b"current"
    _write(tmp_path, AVATAR, body, mtime=2000.0)
    _write(tmp_path, "lord-beeruz", b"stale", mtime=100.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     run_started_utc=1000.0, directory=tmp_path,
                     log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert got["verdict"] == lt.LOCAL_TEST_CURRENT
    assert got["other_factory_artifacts"] == ["lord-beeruz.vrca"]
    assert got["artifacts_present"] == 2


# ------------------------------------------------------------------
# E / F. evidence is candidate-bound and environment-bound
# ------------------------------------------------------------------

def test_e_published_qa_cannot_satisfy_a_local_candidate(tmp_path):
    """A session that wore the published avatar says nothing good about
    the local candidate, however current the local file is."""
    body = b"local-candidate"
    _write(tmp_path, AVATAR, body, mtime=2000.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     run_started_utc=1000.0, directory=tmp_path,
                     log_classification=_worn("PUBLISHED_AVATAR_WORN"))
    assert got["verdict"] not in lt.PASSING


def test_f_a_local_pass_is_bound_to_the_bytes_it_measured(tmp_path):
    """A later build invalidates an earlier pass: the same directory
    with new bytes must not inherit the old verdict."""
    first = b"build-one"
    _write(tmp_path, AVATAR, first, mtime=2000.0)
    ok = lt.certify(AVATAR, expected_sha256=_sha(first),
                    run_started_utc=1000.0, directory=tmp_path,
                    log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert ok["verdict"] == lt.LOCAL_TEST_CURRENT

    _write(tmp_path, AVATAR, b"build-two", mtime=3000.0)
    stale = lt.certify(AVATAR, expected_sha256=_sha(first),
                       run_started_utc=1000.0, directory=tmp_path,
                       log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert stale["verdict"] == lt.WRONG_GENERATION


def test_a_generation_mismatch_is_refused(tmp_path):
    body = b"right-bytes-wrong-lineage"
    _write(tmp_path, AVATAR, body, mtime=2000.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     run_started_utc=1000.0, directory=tmp_path,
                     generation="9fae9b36c7b0",
                     candidate_generation="b8f1ac698a6b",
                     log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert got["verdict"] == lt.WRONG_GENERATION


# ------------------------------------------------------------------
# the limitation is stated, never implied away
# ------------------------------------------------------------------

def test_the_verdict_states_what_it_cannot_prove(tmp_path):
    """VRChat never prints a content hash. A pass must say so rather
    than let a reader assume the client vouched for bytes."""
    body = b"honest"
    _write(tmp_path, AVATAR, body, mtime=2000.0)
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     run_started_utc=1000.0, directory=tmp_path,
                     log_classification=_worn("LOCAL_BUILD_TEST_WORN"))
    assert "does not log a content hash" in got["limits"]
    assert got["binding_strength"]


@pytest.mark.parametrize("verdict", [
    lt.PUBLISHED_AVATAR_WORN, lt.LOCAL_TEST_STALE, lt.AMBIGUOUS,
    lt.LOCAL_TEST_NOT_OBSERVED, lt.WRONG_GENERATION, lt.NO_LOCAL_TEST,
    lt.UNMEASURED,
])
def test_only_one_verdict_passes(verdict):
    """Stated as a rule so a future verdict cannot be added to PASSING
    without somebody deciding to."""
    assert verdict not in lt.PASSING


# ------------------------------------------------------------------
# --watch-avatars is convenience and never a prerequisite
# ------------------------------------------------------------------

def test_watch_avatars_is_never_a_certification_prerequisite():
    """VRChat's own documentation: it switches a wearer who is ALREADY
    in a test avatar that gets rebuilt. It cannot pull somebody out of a
    published avatar, so enabling it would not have prevented the
    incident and must never gate certification."""
    for arg in (None, [], ["VRChat.exe --watch-avatars"], ["VRChat.exe"]):
        state = lt.watch_avatars_state(arg)
        assert state["is_certification_prerequisite"] is False
        assert "cannot move somebody out of a published avatar" \
            in state["meaning"]


def test_watch_avatars_states_are_distinguishable():
    assert lt.watch_avatars_state(
        ["x/VRChat.exe --watch-avatars"])["state"] == lt.WATCH_ENABLED
    assert lt.watch_avatars_state(
        ["x/VRChat.exe"])["state"] == lt.WATCH_DISABLED
    assert lt.watch_avatars_state(None)["state"] == lt.WATCH_UNKNOWN
    assert lt.watch_avatars_state([])["state"] == lt.WATCH_UNKNOWN


def test_an_enabled_watch_does_not_make_a_session_pass(tmp_path):
    """THE POINT. Watch enabled, bundle current, published avatar worn.
    Still refused."""
    body = b"current"
    _write(tmp_path, AVATAR, body, mtime=2000.0)
    assert lt.watch_avatars_state(
        ["VRChat.exe --watch-avatars"])["state"] == lt.WATCH_ENABLED
    got = lt.certify(AVATAR, expected_sha256=_sha(body),
                     run_started_utc=1000.0, directory=tmp_path,
                     log_classification=_worn("PUBLISHED_AVATAR_WORN"))
    assert got["verdict"] == lt.PUBLISHED_AVATAR_WORN
