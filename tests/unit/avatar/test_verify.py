"""Reading the avatar back from VRChat, and what that exposed.

"It uploaded" is not "it is right". Fetching the live record found two
things a success message would never have shown.
"""
from pathlib import Path

import cshelpers

from factory.avatar import bridge as bridge_mod

REPO = Path(__file__).resolve().parents[3]
BRIDGE = REPO / "unity" / "bridge"


def verify() -> str:
    return cshelpers.code_only(BRIDGE / "Verify.cs")


# --- the verbs --------------------------------------------------------

def test_verify_and_apply_are_registered():
    for verb, entry in (
            ("verify", "AvatarFactory.Bridge.AvatarVerify"),
            ("apply-metadata", "AvatarFactory.Bridge.ApplyMetadata")):
        assert bridge_mod.ENTRY_POINTS[verb] == entry
        assert verb in bridge_mod.SELF_EXITING, verb


def test_verify_uploads_nothing():
    code = verify()
    assert "BuildAndUpload" not in code
    assert "UpdateAvatarInfo" not in code
    assert "VRCApi.GetAvatar" in code


# --- styles are lost by the SDK's own reservation --------------------

def test_styles_are_applied_after_creation():
    """`ReserveAvatarId` replaces the VRCAvatar with the server's
    response from `CreateAvatarRecord`, which never sends styles, so
    a first upload lands with none. Measured live: primary_style null.
    """
    code = cshelpers.code_only(BRIDGE / "ApplyMetadata.cs")
    assert "VRCApi.UpdateAvatarInfo" in code
    assert "ReserveAvatarId" in (
        (BRIDGE / "ApplyMetadata.cs").read_text(encoding="utf-8"))


def test_apply_metadata_only_ever_sends_private():
    code = cshelpers.code_only(BRIDGE / "ApplyMetadata.cs")
    assert 'ReleaseStatus = "private"' in code
    assert '"public"' not in code


def test_apply_metadata_needs_an_existing_avatar():
    code = cshelpers.code_only(BRIDGE / "ApplyMetadata.cs")
    assert "no blueprint id" in code


# --- VRChat rewrites the text it stores -------------------------------

def test_vrchats_punctuation_substitution_is_not_a_mismatch():
    """Measured on the live record: a full stop came back as U+2024
    ONE DOT LEADER and a comma as U+201A. It renders identically; it
    is VRChat's sanitisation, not a transmission fault."""
    code = verify()
    assert "u2024" in code.lower()
    assert "u201a" in code.lower()
    assert "Normalise" in code


def test_the_substitution_is_still_reported():
    """Normalised away for the verdict, but never hidden."""
    code = verify()
    assert '"exact"' in code
    assert "punctuation substitution" in code


# --- what must never pass ---------------------------------------------

def test_a_public_release_status_fails_verification():
    code = verify()
    assert 'a.ReleaseStatus != "private"' in code
    assert "must be private" in code


def test_a_pending_upload_fails_verification():
    """A record with no build attached is not a published avatar."""
    code = verify()
    assert "a.PendingUpload" in code
    assert "pending upload" in code


def test_the_author_id_is_never_recorded():
    """An account identifier is not evidence; ownership is."""
    code = verify()
    assert '.Set("author_id"' not in code
    assert "owned_by_current_user" in code


# --- the observed U+2044 slash (2026-10-01 private upload) --------------

def _normalise_from_source():
    """The C# `Normalise` replacements, READ FROM THE SOURCE and applied here, so the check
    exercises what Verify.cs actually does (no new C# harness)."""
    import re
    code = verify()
    body = code[code.index("private static string Normalise"):code.index("private static void Compare")]
    bs = re.escape(chr(92))                                  # a literal backslash in the regex
    pattern = r"\.Replace\('" + bs + r"u([0-9a-fA-F]{4})', '((?:" + bs + r"'|[^'])*)'\)"
    pairs = [(chr(int(a, 16)), b.replace(chr(92) + "'", "'")) for a, b in re.findall(pattern, body)]
    assert pairs, "no Replace pairs found in Normalise"

    def normalise(text):
        text = text or ""
        for old, new in pairs:
            text = text.replace(old, new)
        return text
    return normalise, dict(pairs)


def _compare(wanted, got):
    """Mirrors `Compare`: exact first, then equality after normalising; returns (match, exact)."""
    normalise, _ = _normalise_from_source()
    exact = (wanted or "") == (got or "")
    return exact or normalise(wanted) == normalise(got), exact


def test_the_fraction_slash_vrchat_stores_is_normalised_but_still_reported_as_not_exact():
    code = verify()
    assert "u2044" in code.lower()
    _, pairs = _normalise_from_source()
    assert pairs["⁄"] == "/", "FRACTION SLASH maps to the ASCII slash"
    wanted = "Lord Z. Private Windows/PCVR avatar."
    came_back = "Lord Z․ Private Windows⁄PCVR avatar․"
    assert _compare(wanted, came_back) == (True, False), "matches after VRChat's substitution, with exact:false preserved (the raw values stay in the row)"
    assert _compare(wanted, wanted) == (True, True)


def test_a_real_semantic_mismatch_is_still_rejected_even_with_the_slash_and_dot_substitutions():
    wanted = "Lord Z. Private Windows/PCVR avatar."
    for got in ("Lord Z․ Private Windows⁄Quest avatar․",       # a different word
                "Lord Z․ Private Windows⁄PCVR avatar!",             # different punctuation that is NOT a known substitution
                "Lord Z․ Private Windows PCVR avatar․",             # slash dropped, not substituted
                "Lord Z․ Public Windows⁄PCVR avatar․",         # visibility word changed
                "Lord Z․ Private Windows\\PCVR avatar․"):           # backslash is not a slash
        assert _compare(wanted, got)[0] is False, got
    assert _compare("a/b", "a∕b")[0] is False, "DIVISION SLASH is not on the observed list and is not silently accepted"


def test_only_observed_substitutions_are_normalised_and_the_comparison_stays_ordinal_and_reported():
    _, pairs = _normalise_from_source()
    assert set(pairs) == {"․", "⁄", "‚", "‘", "’"}
    code = verify()
    assert 'Set("exact", exact)' in code and 'StringComparison.Ordinal' in code and "Errors.Add(\"MISMATCH" in code
