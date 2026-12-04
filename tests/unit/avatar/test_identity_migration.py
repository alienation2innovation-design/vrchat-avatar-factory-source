"""The Beeruz -> Zyvrax migration, locked so it cannot drift back.

The migration had two halves, and only one of them is about names.

The visible half: nothing an operator types or reads should still say
Beeruz. That is asserted directly.

The half that actually bites: a rename can leave a pin pointing at a
path that no longer exists, and such a pin does not fail loudly -- the
Unity bootstrap would simply build a second, empty project beside the
real one. So every surviving old-name path in the tree is asserted to
STILL RESOLVE. A name that is retained on purpose is fine; a name that
is retained by accident is a stale pointer, and this is what tells the
two apart.
"""
import re
import subprocess
from pathlib import Path

import pytest

from factory.gitenv import git_env

REPO = Path(__file__).resolve().parents[3]

# Retained old-name paths include `builds/_work/lord-beeruz`, and
# builds/ is gitignored and absent from every worktree git creates. See
# the note in tests/unit/motion/test_certify_verbs.py.
_live_only = pytest.mark.skipif(
    not (REPO / "builds" / "_work").is_dir(),
    reason="builds/_work is gitignored and absent from this checkout; "
           "resolving retained build paths is a live integration check")

#: Capitalised `Beeruz` standing on its own -- the character, not an
#: identifier like `Beeruz_Body` or a slug like `lord-beeruz`.
BARE = re.compile(r"(?<![\w/\\.-])Beeruz(?![\w-])")

#: What an operator types or reads.
OPERATOR_SURFACE = [
    "af-avatar.cmd",
    "af-meshy.cmd",
    "docs/architecture.md",
    "docs/roadmap.md",
    "docs/LB-PC1-PC-RETOPOLOGY.md",
    "docs/LB-RIG1-PC-RIG.md",
    "docs/LB-FACE1-PC-FACE.md",
    "docs/LB-UNITY1-UNITY-INTEGRATION.md",
]


def _tracked() -> list:
    out = subprocess.run(["git", "ls-files"], cwd=REPO,
                         capture_output=True, text=True, check=True,
                         env=git_env())
    return out.stdout.splitlines()


# --- the visible half ------------------------------------------------

def test_the_operator_surface_never_says_the_old_character_name():
    offenders = {}
    for rel in OPERATOR_SURFACE:
        p = REPO / rel
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        hits = BARE.findall(text) + (
            ["Lord Beeruz"] * text.count("Lord Beeruz"))
        if hits:
            offenders[rel] = len(hits)
    assert not offenders, f"old character name still shown: {offenders}"


def test_the_publishing_identity_is_zyvrax():
    assert (REPO / "manifests" / "lord-zyvrax.json").is_file()
    assert not (REPO / "manifests" / "lord-beeruz.json").exists()


def test_the_operator_alias_resolves_the_new_name():
    """The campaign ID underneath keeps its original spelling: it is a
    key in the durable spend ledger and renaming it would orphan every
    slot already paid for. Only the typed alias moved."""
    import tools.af.campaign as campaign
    assert campaign.CAMPAIGN_ALIASES["lord-zyvrax"] == \
        "beeruz-meshy-7-live1"
    # The old alias still resolves so pre-rename records stay reachable.
    assert campaign.CAMPAIGN_ALIASES["lord-beeruz"] == \
        "beeruz-meshy-7-live1"


def test_the_unity_project_pin_follows_the_moved_project():
    """The defect this catches: `_project_name` derives the VPM project
    name from this pin, so a stale pin silently creates a second,
    empty project instead of finding the real one."""
    pin = (REPO / "config" / "vrchat-environment.toml").read_text(
        encoding="utf-8")
    assert 'path = "builds/_unity/lord-zyvrax-avatar"' in pin
    assert "lord-beeruz-avatar" not in pin


# --- the half that bites ---------------------------------------------

@pytest.mark.live_evidence
@_live_only
def test_every_retained_old_name_path_still_resolves():
    """A retained name must be a real path, not a stale pointer."""
    pattern = re.compile(
        r"(?:assets/reference/lord-beeruz|"
        r"builds/_work/lord-beeruz|"
        r"briefs/lord-beeruz\.md|"
        r"agents/campaigns/beeruz-meshy-7-live[12]\.json)")
    seen = set()
    for rel in _tracked():
        p = REPO / rel
        if not p.is_file() or p.suffix in (".png", ".fbx", ".blend"):
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        seen.update(pattern.findall(text))

    missing = [t for t in sorted(seen) if not (REPO / t).exists()]
    assert not missing, f"referenced but absent: {missing}"
    # Guard against the pattern silently matching nothing.
    assert len(seen) >= 3, f"expected the retained paths, saw {seen}"


def test_the_moved_paths_are_gone_from_disk():
    """Nothing should still be reachable under the pre-rename names."""
    for gone in ("builds/_unity/lord-beeruz-avatar",
                 "builds/_avatar/lord-beeruz"):
        assert not (REPO / gone).exists(), f"{gone} still on disk"
