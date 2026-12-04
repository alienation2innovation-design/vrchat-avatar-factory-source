"""The client log is the only place the RUNTIME answers anything.

TWO THINGS THIS FILE PROTECTS, both of which are one character of
regex away from being lost:

  1. THE FILE VERSION. VRChat's asset URLs are shaped
     `.../file/file_<id>/<VERSION>/file`, and that VERSION is the only
     thing in the log that says WHICH generation of a package was
     served. Redaction must remove the id and keep the version. A
     pattern widened to swallow the trailing path would delete the
     strongest evidence available for link 5 and nothing would notice,
     because the output would still look correctly redacted.

  2. WHICH AVATAR WAS WORN. NOT from the fetch: the sentence that
     used to stand here -- "a live package is DOWNLOADED; a Build
     & Test bundle is read off this machine's disk and never
     fetched" -- is FALSE, and believing it cost Gary a headset
     session. VRChat routes a local bundle through the same
     AssetBundleDownloadManager and prints the same download and
     unpack lines. The answer comes from the avatar ID SHAPE at
     the last switch; see
     `test_local_load_is_not_a_fetch_count.py`.

And the privacy rule itself, which is not negotiable: user, world,
file and other-avatar ids, emails and tokens never reach the
repository.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

_spec = importlib.util.spec_from_file_location(
    "lb_vrclog", REPO_ROOT / "tools" / "lb_vrclog.py")
vrclog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vrclog)

KEEP = "avtr_00000000-0000-4000-8000-000000000001"

#: The shape VRChat actually logs, with the version in it.
ASSET_URL_LINE = (
    "2026.09.02 01:25:03 Log        -  [AssetBundleDownloadManager] "
    "Downloading avatar from https://api.vrchat.cloud/api/1/file/"
    "file_1a2b3c4d-5e6f-7a8b-9c0d-1e2f3a4b5c6d/17/file for "
    "avtr_00000000-0000-4000-8000-000000000001")


def test_the_package_version_survives_redaction():
    """The id goes, the version stays. This is the whole point."""
    out = vrclog.redact(ASSET_URL_LINE, keep=KEEP)
    assert "file_1a2b3c4d" not in out
    assert "file_<redacted>/17/file" in out, out


def test_the_avatar_under_diagnosis_survives_and_others_do_not():
    line = (f"Loading Avatar Data:{KEEP} then "
            "avtr_99999999-0000-0000-0000-000000000000")
    out = vrclog.redact(line, keep=KEEP)
    assert KEEP in out
    assert "avtr_99999999" not in out
    assert "avtr_<other>" in out


def test_personal_identifiers_never_survive():
    line = ("usr_11111111-2222-3333-4444-555555555555 in "
            "wrld_66666666-7777-8888-9999-000000000000 "
            "someone@example.com authToken=abcdef Bearer zzzz")
    out = vrclog.redact(line, keep=KEEP)
    for leaked in ("usr_11111111", "wrld_66666666",
                   "someone@example.com", "abcdef", "zzzz"):
        assert leaked not in out, leaked


# --------------------------------------------------------------------
# which avatar was worn
# --------------------------------------------------------------------

def _counts(*markers):
    return {marker: 1 for marker in markers}


def test_a_downloaded_package_reads_as_the_live_server():
    verdict = vrclog.decisive(_counts("Starting download of Avatar",
                                      "AssetBundleDownloadManager"))
    assert verdict["which_avatar_was_worn"] == "LIVE_SERVER"
    assert verdict["live_package_downloaded"] is True
    assert verdict["local_test_avatar_loaded"] is False


def test_a_local_bundle_reads_as_build_and_test():
    verdict = vrclog.decisive(_counts("Test Avatar", ".vrca"))
    assert verdict["which_avatar_was_worn"] == "LOCAL_BUILD_TEST"
    assert verdict["local_test_avatar_loaded"] is True


def test_both_in_one_session_is_AMBIGUOUS_and_says_so():
    """A session that wore both in turn is a real thing. Resolving it
    by preference would be the same species of mistake as reading
    presence as parity."""
    verdict = vrclog.decisive(
        _counts("Starting download of Avatar", "Test Avatar"))
    assert verdict["which_avatar_was_worn"] == "AMBIGUOUS"


def test_neither_is_UNKNOWN_not_a_guess():
    verdict = vrclog.decisive(_counts("Unity Version"))
    assert verdict["which_avatar_was_worn"] == "UNKNOWN"


def test_the_marker_set_version_moved_with_the_markers():
    """The marker list travels in every manifest this tool writes, so
    a changed list with an unchanged version makes old evidence
    unreadable against the new one."""
    assert vrclog.MARKER_SET_VERSION != "1.0.0"
    assert any("Build & Test" in group for group in vrclog.MARKERS)


def test_scan_writes_nothing(tmp_path):
    """`scan` exists so 'is the evidence even in there' can be asked
    without copying anything at all."""
    log = tmp_path / "output_log_2026-09-02_01-24-21.txt"
    log.write_text(ASSET_URL_LINE + "\n", encoding="utf-8")
    before = sorted(p.name for p in tmp_path.iterdir())
    result = vrclog.scan(tmp_path, "lord-zyvrax")
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert result["logs"][0]["selected_lines"] >= 1
