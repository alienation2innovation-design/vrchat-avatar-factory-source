"""WHO switched, and what the LOCAL player's last avatar switch proves.

`record_not_live` instance. The client log prints `Switching <name> to avatar <x>` for EVERY player in
the instance, local or remote, and `classify_session` took the last one of anyone. On 2026-10-01 a session in
which the local player wore the candidate was refused because other players' avatar switches came later in the
file. Fixing the actor exposed the adjacent holes the independent QA named: a final SDK display name accepted
without a local id / load / initialize, a missing worn slug read as a match, and no comparison between the time of
the switch and the time the bundle was written (an older same-slug session could bless a rebuilt bundle).

The fixtures are synthetic but shaped exactly like the real client lines (names are invented). Every refusal
is a NEGATIVE fixture: a log that would have fooled the code, asserted not to.
"""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.record_not_live

REPO_ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("lb_vrclog", REPO_ROOT / "tools" / "lb_vrclog.py")
vrclog = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vrclog)

from factory.avatar import localtest  # noqa: E402

SLUG = "lord-z-face"
ME = "Wearer One"
SPOOF = ME                                   # a REMOTE player with the same display name


def ts(sec):
    s = 11 * 3600 + 12 * 60 + sec
    return "2026.10.01 %02d:%02d:%02d" % (s // 3600, (s // 60) % 60, s % 60)


def line(sec, text, level="Debug"):
    return "%s %-10s -  %s" % (ts(sec), level, text)


def header():
    return [line(0, "[Behaviour] Entering Room: Home"),
            line(1, '[Behaviour] Initialized PlayerAPI "%s" is local' % ME)]


def local_switch(sec, to, name=ME):
    sdk = to.startswith("SDK: ")
    out = []
    if sdk:
        out.append(line(sec, "[AssetBundleDownloadManager] [103] Unpacking Avatar (%s by )" % to))
    out += [line(sec, "[Behaviour] Switching %s to avatar %s" % (name, to)),
            line(sec, "[Behaviour] CacheComponents: ParticleSystems 1, AudioSources 0")]
    if sdk:
        out.append(line(sec, "Saving Avatar Data:avtr_00000000-0000-0000-0000-000000000000"))
    out += [line(sec, "Found SDK3 avatar descriptor."),
            line(sec, "[Behaviour] Avatar is Ready, Initializing"),
            line(sec, "[Behaviour] Initialize Limb Avatar VRCPlayer[Local] 1 True 1")]
    if sdk:
        out.append(line(sec + 1, "Loading Avatar Data:local:sdk_%s" % to[5:]))
    return out


def remote_switch(sec, name, to="Some Published Avatar"):
    return [line(sec, "[Behaviour] Switching %s to avatar %s" % (name, to)),
            line(sec, "[Behaviour] Avatar is Ready, Initializing"),
            line(sec, "[Behaviour] Initialize ThreePoint Avatar VRCPlayer[Remote] 266 False 8")]


def api_probe(sec, slug=SLUG):
    return [line(sec, "[API] [1, 404, Get, -1 https://api.vrchat.cloud/api/1/avatars/local:sdk_%s] Abandoning request, because - Avatar Not Found" % slug, "Error")]


def write(tmp_path, blocks, name="output_log.txt", age=3600):
    lines = []
    for b in blocks:
        lines += b
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    old = os.path.getmtime(p) - age
    os.utime(p, (old, old))
    return p


def episodes(tmp_path, blocks, **kw):
    return vrclog.classify_session(write(tmp_path, blocks), slug=SLUG, **kw)


# ------------------------------------------------------------------ the actor
def test_other_players_later_switches_do_not_overwrite_the_local_players_avatar(tmp_path):
    """THE HEADLINE (wrong actor). Remote switches after the local candidate switch must not decide."""
    got = episodes(tmp_path, [header(), local_switch(10, "Home Avatar"), local_switch(20, "SDK: " + SLUG),
                              remote_switch(30, "Rune"), remote_switch(31, "Mage")])
    assert got["verdict"] == vrclog.LOCAL_WORN, got["why"]
    assert got["worn_slug"] == SLUG
    assert got["episode"]["start_line"] and got["episode"]["end_reason"] == "LOG_END"
    assert got["evidence"]["remote_switch_count"] == 2


def test_remote_only_sdk_switch_is_never_the_local_players_avatar(tmp_path):
    got = episodes(tmp_path, [header(), local_switch(10, "Home Avatar"), remote_switch(20, "Somebody", "SDK: " + SLUG)])
    assert got["verdict"] == vrclog.PUBLISHED_WORN and got["episode"] is None


def test_a_remote_player_with_the_local_display_name_is_not_the_local_actor(tmp_path):
    """Spoofed display name: a REMOTE `Switching <same name> to avatar SDK: <slug>` is never the local actor."""
    got = episodes(tmp_path, [header(), local_switch(10, "Home Avatar"), remote_switch(20, SPOOF, "SDK: " + SLUG)])
    assert got["verdict"] != vrclog.LOCAL_WORN and got["episode"] is None
    assert got["evidence"]["remote_switch_count"] == 1


def test_quoted_or_spoofed_sdk_text_is_not_a_switch(tmp_path):
    """A switch line quoted inside another log line, an avatar called `SDK: <slug>` that HAS an author, and a display
    name that itself contains ' to avatar SDK: <slug>' (a remote)."""
    quoted = [line(15, '[UdonBehaviour] chat: "[Behaviour] Switching %s to avatar SDK: %s"' % (ME, SLUG))]
    fake_unpack = [line(16, "[AssetBundleDownloadManager] [103] Unpacking Avatar (SDK: %s by Someone)" % SLUG)]
    spoof_name = [line(17, "[Behaviour] Switching Remote to avatar SDK: %s Switching Q to avatar Other" % SLUG),
                  line(17, "[Behaviour] Initialize ThreePoint Avatar VRCPlayer[Remote] 266 False 8")]
    got = episodes(tmp_path, [header(), local_switch(10, "Home Avatar"), quoted, fake_unpack, spoof_name])
    assert got["verdict"] == vrclog.PUBLISHED_WORN and got["episode"] is None
    only_fake = [header(), [line(20, "[Behaviour] Switching %s to avatar SDK: %s" % (ME, SLUG)), line(20, "Found SDK3 avatar descriptor."),
                            line(20, "[Behaviour] Avatar is Ready, Initializing"), line(20, "[Behaviour] Initialize Limb Avatar VRCPlayer[Local] 1 True 1")],
                 fake_unpack]
    assert episodes(tmp_path, only_fake)["verdict"] != vrclog.LOCAL_WORN, "an unpack line with an author is not a local test avatar"


def test_a_same_name_switch_with_no_actor_evidence_after_the_candidate_fails_closed(tmp_path):
    unproven = [line(25, "[Behaviour] Switching %s to avatar Something" % ME)]            # no Initialize line before the next switch
    got = episodes(tmp_path, [header(), local_switch(10, "SDK: " + SLUG), unproven, remote_switch(40, "Rune")])
    assert got["verdict"] == vrclog.AMBIGUOUS, got["why"]
    assert got["evidence"]["same_name_unproven"]


def test_the_local_display_name_must_match_the_name_the_client_called_local(tmp_path):
    got = episodes(tmp_path, [header(), local_switch(10, "SDK: " + SLUG, name="Somebody Else")])
    assert got["verdict"] != vrclog.LOCAL_WORN


def test_remote_initializes_without_any_local_player_evidence_mean_nothing_is_local(tmp_path):
    blocks = [[line(0, "[Behaviour] Entering Room: Home")], remote_switch(10, ME, "SDK: " + SLUG)]
    assert episodes(tmp_path, blocks)["verdict"] != vrclog.LOCAL_WORN


# ------------------------------------------------------------------ the switch
def test_the_candidate_switch_needs_unpack_ready_descriptor_local_initialize_and_the_exact_local_id(tmp_path):
    complete = episodes(tmp_path, [header(), local_switch(10, "SDK: " + SLUG)])
    ev = complete["episode"]["evidence"]
    assert complete["verdict"] == vrclog.LOCAL_WORN and all(ev[k] for k in (
        "unpack_line", "descriptor_line", "ready_line", "init_line", "local_id_line", "saving_line", "loading_data_line"))
    base = local_switch(10, "SDK: " + SLUG)
    for drop in ("VRCPlayer[Local]", "Unpacking Avatar", "Avatar is Ready", "local:sdk_"):
        broken = [item for item in base if drop not in item]
        assert episodes(tmp_path, [header(), broken])["verdict"] != vrclog.LOCAL_WORN, drop
    wrong_id = [item.replace("local:sdk_" + SLUG, "local:sdk_" + SLUG + "-old") for item in base]
    assert episodes(tmp_path, [header(), wrong_id])["verdict"] != vrclog.LOCAL_WORN, "the id must be exact, not a prefix"
    no_loading = [item for item in base if "Loading Avatar Data" not in item]
    assert episodes(tmp_path, [header(), api_probe(8), no_loading])["verdict"] == vrclog.LOCAL_WORN, "the API probe for the exact local id counts, as on 2026-10-01"


def test_a_mismatched_slug_is_reported_as_the_other_avatar(tmp_path):
    got = episodes(tmp_path, [header(), local_switch(10, "SDK: some-other-avatar")])
    assert got["verdict"] == vrclog.LOCAL_WORN and got["worn_slug"] == "some-other-avatar"


def test_a_genuine_later_local_switch_to_a_published_avatar_still_rejects(tmp_path):
    got = episodes(tmp_path, [header(), local_switch(10, "SDK: " + SLUG), remote_switch(20, "Rune"), local_switch(30, "Published Wear"), remote_switch(40, "Mage")])
    assert got["verdict"] == vrclog.PUBLISHED_WORN and got["episode"] is None


def test_two_candidate_episodes_are_both_recorded_and_the_last_local_one_decides(tmp_path):
    got = episodes(tmp_path, [header(), local_switch(10, "SDK: " + SLUG), local_switch(30, "Published Wear"), local_switch(50, "SDK: " + SLUG), remote_switch(70, "Rune")])
    assert got["verdict"] == vrclog.LOCAL_WORN
    eps = got["evidence"]["candidate_episodes"]
    assert len(eps) == 2 and got["episode"]["start_line"] == eps[1]["start_line"] and eps[0]["end_reason"] == "LATER_LOCAL_SWITCH"
    assert got["episode"]["before"]["to_kind"] == "other"


# ------------------------------------------------------------------ the snapshot
def test_the_raw_log_is_hashed_and_never_touched(tmp_path):
    p = write(tmp_path, [header(), local_switch(10, "SDK: " + SLUG)])
    before = p.read_bytes()
    got = vrclog.classify_session(p, slug=SLUG)
    assert p.read_bytes() == before
    log = got["evidence"]["log"]
    assert log["sha256"] == hashlib.sha256(before).hexdigest() == got["log_sha256"]
    assert log["bytes"] == len(before) and log["total_lines"] == len(before.splitlines())


def test_the_record_retains_provenance_context_and_no_display_names(tmp_path):
    got = episodes(tmp_path, [header(), local_switch(10, "Home Avatar"), local_switch(20, "SDK: " + SLUG), remote_switch(30, "Rune")])
    ep, ev = got["episode"], got["evidence"]
    assert {"start_line", "start_time", "start_epoch", "end_line", "end_time", "end_reason", "evidence", "before", "after"} <= set(ep)
    assert ep["before"]["line"] and ep["after"] is None and got["worn_since_epoch"] == ep["start_epoch"]
    assert ev["local_actor"]["init_line"] and ev["local_actor"]["name_sha256_12"]
    assert ev["remote_switch_count"] == 1 and ev["local_switch_count"] == 2 and ev["log"]["first_time"] and ev["log"]["last_time"]
    record = str(got)
    assert ME not in record and "Rune" not in record and "Home Avatar" not in record, "no player's display name or other avatar's name is kept"


def test_a_log_still_being_written_is_not_a_final_session(tmp_path):
    live = write(tmp_path, [header(), local_switch(10, "SDK: " + SLUG)], "live.txt", age=5)
    got = vrclog.classify_session(live, slug=SLUG)
    assert got["verdict"] != vrclog.LOCAL_WORN and "still being written" in got["why"]
    assert vrclog.classify_session(live, slug=SLUG, now=live.stat().st_mtime + 600)["verdict"] == vrclog.LOCAL_WORN


def test_a_log_that_changes_during_the_read_is_refused(tmp_path, monkeypatch):
    p = write(tmp_path, [header(), local_switch(10, "SDK: " + SLUG)])
    real = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: real(self)[:-5] if self == p else real(self))
    got = vrclog.classify_session(p, slug=SLUG)
    assert got["verdict"] == vrclog.UNMEASURED and "changed while it was being read" in got["why"]


# ------------------------------------------------------------------ the consumer (certify)
def _bundle(tmp_path, mtime=None):
    bundle = tmp_path / (SLUG + ".vrca")
    bundle.write_bytes(b"bundle bytes")
    if mtime is not None:
        os.utime(bundle, (mtime, mtime))
    return bundle


def _certify(tmp_path, cls, bundle, **kw):
    return localtest.certify(SLUG, expected_sha256=localtest.sha256_file(bundle), expected_bytes=bundle.stat().st_size,
                             directory=tmp_path, log_classification=cls, **kw)


def _cls(tmp_path):
    return vrclog.classify_session(write(tmp_path, [header(), local_switch(10, "SDK: " + SLUG)]), slug=SLUG)


def test_certify_binds_the_episode_and_keeps_every_existing_check(tmp_path):
    cls = _cls(tmp_path)
    bundle = _bundle(tmp_path, vrclog.parse_log_time(ts(5)))
    ok = _certify(tmp_path, cls, bundle)
    assert ok["verdict"] == localtest.LOCAL_TEST_CURRENT, ok["why"]
    assert "episode at line" in ok["binding_strength"] and ok["episode"]["start_line"] and ok["log_sha256"]
    assert localtest.certify(SLUG, expected_sha256="0" * 64, directory=tmp_path, log_classification=cls)["verdict"] == localtest.WRONG_GENERATION
    assert _certify(tmp_path, dict(cls, worn_slug="other"), bundle)["verdict"] == localtest.WRONG_AVATAR_WORN


def test_a_switch_before_the_bundle_was_rebuilt_is_stale(tmp_path):
    cls = _cls(tmp_path)
    rebuilt = _bundle(tmp_path, vrclog.parse_log_time(ts(10)) + 120)
    got = _certify(tmp_path, cls, rebuilt)
    assert got["verdict"] == localtest.LOCAL_TEST_STALE and got["verdict"] not in localtest.PASSING
    old_bundle = _bundle(tmp_path, vrclog.parse_log_time(ts(2)))
    assert _certify(tmp_path, cls, old_bundle, run_started_utc=vrclog.parse_log_time(ts(10)) + 30)["verdict"] == localtest.LOCAL_TEST_STALE


def test_a_missing_worn_slug_or_switch_time_or_expected_slug_never_reads_as_a_match(tmp_path):
    cls = _cls(tmp_path)
    bundle = _bundle(tmp_path, vrclog.parse_log_time(ts(5)))
    assert _certify(tmp_path, dict(cls, worn_slug=None), bundle)["verdict"] == localtest.LOCAL_TEST_NOT_OBSERVED
    assert _certify(tmp_path, dict(cls, worn_since_epoch=None), bundle)["verdict"] == localtest.LOCAL_TEST_NOT_OBSERVED
    for empty in (None, "", "  "):
        assert localtest.certify(empty, expected_sha256="x", directory=tmp_path, log_classification=cls)["verdict"] == localtest.UNMEASURED


def test_the_cli_binds_the_classifier_to_the_candidates_exact_slug():
    src = (REPO_ROOT / "factory" / "avatar" / "cli.py").read_text(encoding="utf-8")
    assert "classify_session(Path(log_path), slug=stem)" in src


# ------------------------------------------------------------------ end to end: classifier -> certify, MUST FAIL
def _end_to_end(tmp_path, blocks, bundle_at):
    """A log through the real classifier, a bundle written at `bundle_at` (a log clock string), through the real certify."""
    log = write(tmp_path, blocks)
    cls = vrclog.classify_session(log, slug=SLUG)
    bundle = _bundle(tmp_path, vrclog.parse_log_time(bundle_at))
    return cls, _certify(tmp_path, cls, bundle)


def quoted(sec, text):
    return line(sec, "[UdonBehaviour] quoted " + text)


def test_legacy_remote_only_log_with_no_actor_evidence_never_certifies(tmp_path):
    """No Initialize / PlayerAPI line anywhere: a switch to `SDK: <slug>` could be any player's, and a later `local:sdk_<slug>` text
    could be anyone's. Reported as a diagnostic, refused by certify."""
    blocks = [[line(30, "[Behaviour] Switching Remote Player to avatar SDK: " + SLUG), line(31, "Loading Avatar Data:local:sdk_" + SLUG)]]
    cls, cert = _end_to_end(tmp_path, blocks, ts(0))
    assert cls["verdict"] == vrclog.NOT_OBSERVED and cls["episode"] is None and not cls["worn_slug"]
    assert cert["verdict"] == localtest.LOCAL_TEST_NOT_OBSERVED and cert["verdict"] not in localtest.PASSING


def test_quoted_exact_id_text_in_a_legacy_log_never_certifies(tmp_path):
    blocks = [[quoted(30, "Switching Remote to avatar SDK: " + SLUG), quoted(31, "local:sdk_" + SLUG)]]
    cls, cert = _end_to_end(tmp_path, blocks, ts(0))
    assert cls["verdict"] != vrclog.LOCAL_WORN and cert["verdict"] not in localtest.PASSING


def test_missing_native_local_actor_evidence_never_certifies(tmp_path):
    no_player = [line(10, "[AssetBundleDownloadManager] [103] Unpacking Avatar (SDK: %s by )" % SLUG)] + [
        item for item in local_switch(10, "SDK: " + SLUG) if "Unpacking" not in item]
    cls, cert = _end_to_end(tmp_path, [no_player], ts(0))
    assert cert["verdict"] not in localtest.PASSING, "no 'Initialized PlayerAPI ... is local' line: the name is not the client's local name"
    no_init = [item for item in local_switch(10, "SDK: " + SLUG) if "VRCPlayer[Local]" not in item]
    cls, cert = _end_to_end(tmp_path, [header(), no_init, remote_switch(40, "Rune")], ts(0))
    assert cert["verdict"] not in localtest.PASSING


def test_a_later_episode_cannot_borrow_the_earlier_episodes_unpack_and_id(tmp_path):
    """QA repro: valid SDK at 10, published at 20, bundle rebuilt at 25, an SDK-looking local switch at 40 with NO unpack / id of its own."""
    own_less = [item for item in local_switch(40, "SDK: " + SLUG) if "Unpacking" not in item and "local:sdk_" not in item]
    blocks = [header(), local_switch(10, "SDK: " + SLUG), local_switch(20, "Published Wear"), own_less]
    cls, cert = _end_to_end(tmp_path, blocks, ts(25))
    assert cls["verdict"] != vrclog.LOCAL_WORN, cls["why"]
    assert cert["verdict"] not in localtest.PASSING
    # the same switch WITH its own unpack and id (after the rebuilt bundle) is the genuine case, and passes
    full = [header(), local_switch(10, "SDK: " + SLUG), local_switch(20, "Published Wear"), local_switch(40, "SDK: " + SLUG)]
    cls, cert = _end_to_end(tmp_path, full, ts(25))
    assert cls["verdict"] == vrclog.LOCAL_WORN and cert["verdict"] == localtest.LOCAL_TEST_CURRENT, cert["why"]
    assert cls["episode"]["evidence"]["unpack_line"] > cls["episode"]["before"]["line"], "the unpack line belongs to THIS load, after the previous local switch"


def test_quoted_script_text_cannot_stand_in_for_any_native_proof_marker(tmp_path):
    """QA repro: only the switch line is native; the PlayerAPI-local, Initialize Local, descriptor, ready, exact-id and empty-author
    unpack lines are all printed by a world script."""
    blocks = [[line(30, "[Behaviour] Switching %s to avatar SDK: %s" % (ME, SLUG)),
               quoted(30, '[Behaviour] Initialized PlayerAPI "%s" is local' % ME), quoted(30, "Found SDK3 avatar descriptor."),
               quoted(30, "[Behaviour] Avatar is Ready, Initializing"), quoted(30, "[Behaviour] Initialize Limb Avatar VRCPlayer[Local] 1 True 1"),
               quoted(30, "Unpacking Avatar (SDK: %s by )" % SLUG), quoted(31, "local:sdk_" + SLUG)]]
    cls, cert = _end_to_end(tmp_path, blocks, ts(0))
    assert cls["verdict"] != vrclog.LOCAL_WORN and cert["verdict"] not in localtest.PASSING
    # and with a REAL local player line, each quoted marker still fails to supply the missing proof
    native_player = [header(), blocks[0]]
    cls, cert = _end_to_end(tmp_path, native_player, ts(0))
    assert cert["verdict"] not in localtest.PASSING


def test_certify_refuses_a_hand_built_local_verdict_that_carries_no_proof(tmp_path):
    bundle = _bundle(tmp_path, vrclog.parse_log_time(ts(5)))
    bare = {"verdict": "LOCAL_BUILD_TEST_WORN", "why": "x", "worn_slug": SLUG, "worn_since_epoch": vrclog.parse_log_time(ts(10))}
    got = _certify(tmp_path, bare, bundle)
    assert got["verdict"] == localtest.LOCAL_TEST_NOT_OBSERVED and "PROVE" in got["why"]
    cls = _cls(tmp_path)
    for tamper in (lambda c: c.update(episode=None), lambda c: c["episode"]["evidence"].update(init_line=None), lambda c: c["episode"]["evidence"].update(local_id_line=None),
                   lambda c: c.update(log_sha256="0" * 64), lambda c: c["evidence"]["log"].update(growing=True), lambda c: c["evidence"]["log"].update(changed_during_read=True)):
        copy = __import__("copy").deepcopy(cls)
        tamper(copy)
        assert _certify(tmp_path, copy, bundle)["verdict"] == localtest.LOCAL_TEST_NOT_OBSERVED


# ------------------------------------------------------------------ the real session, if present
REAL = Path.home() / "AppData" / "LocalLow" / "VRChat" / "VRChat" / "output_log_2026-10-01_01-11-56.txt"
REAL_SHA = "5ec41d3e7d541f98d76f5f5699ffeba175920579be6f9a2978e26fca32ccebc4"


@pytest.mark.skipif(not REAL.is_file(), reason="the 2026-10-01 client log is not on this machine")
def test_the_real_2026_10_01_session_is_attributed_to_the_local_actor():
    """Machine-specific and informative: whatever the log's current length, the ACTOR scoping is what is asserted."""
    got = vrclog.classify_session(REAL, slug="lord-z-arm-v4-face-finish", now=REAL.stat().st_mtime + 3600)
    eps = got["evidence"]["candidate_episodes"]
    assert [e["start_line"] for e in eps][:2] == [734, 1867]
    assert got["evidence"]["other_actor_switch_count"] >= 20 and got["evidence"]["local_switch_count"] >= 4
    assert got["verdict"] in (vrclog.LOCAL_WORN, vrclog.PUBLISHED_WORN, vrclog.UNMEASURED), got["why"]
    assert "Rune" not in str(got)


@pytest.mark.skipif(not REAL.is_file() or hashlib.sha256(REAL.read_bytes()).hexdigest() != REAL_SHA,
                    reason="the final 2026-10-01 client log (sha256 5ec41d3e...) is not on this machine")
def test_the_final_real_log_still_certifies_end_to_end_after_the_hardening(tmp_path):
    """The genuine 317506-byte log: local candidate switch at line 1867, its own unpack (1885), exact id (API probe, 1854), descriptor,
    ready and native Local initialize. It must remain valid, and the borrowed-evidence / quoted-marker defences must not have broken it."""
    slug = "lord-z-arm-v4-face-finish"
    cls = vrclog.classify_session(REAL, slug=slug, now=REAL.stat().st_mtime + 3600)
    assert cls["verdict"] == vrclog.LOCAL_WORN, cls["why"]
    ep = cls["episode"]
    assert ep["start_line"] == 1867 and not ep["missing_evidence"]
    assert ep["evidence"] == {"init_line": 1876, "init_player": "Local", "unpack_line": 1885, "local_id_line": 1854, "descriptor_line": 1870,
                              "ready_line": 1873, "saving_line": 1869, "loading_data_line": None}
    assert cls["log_sha256"] == REAL_SHA and cls["evidence"]["log"]["changed_during_read"] is False
    bundle = tmp_path / (slug + ".vrca")
    bundle.write_bytes(b"stand-in bundle")
    written = vrclog.parse_log_time("2026.10.01 00:45:14")             # the tested bundle was written at 00:45:14 local, before the switch
    os.utime(bundle, (written, written))
    got = localtest.certify(slug, expected_sha256=localtest.sha256_file(bundle), expected_bytes=bundle.stat().st_size, directory=tmp_path, log_classification=cls)
    assert got["verdict"] == localtest.LOCAL_TEST_CURRENT, got["why"]
    assert [e["start_line"] for e in cls["evidence"]["candidate_episodes"]] == [734, 1867]
