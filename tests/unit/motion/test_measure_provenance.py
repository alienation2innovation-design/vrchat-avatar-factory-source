"""Evidence may not be filed under a build it did not measure.

`resolve_master` has always refused to measure one file and stamp it with
another build's generation -- it calls that "worse than not measuring at
all". The `--blend` override walked past that refusal: it measured
whatever it was handed and then wrote the numbers into the MASTER's
evidence directory, under the master's sha. The directory said `master`,
the record said the master's sha, and the geometry inside was a different
build's.

It was found the only way it could be: by hashing the file by hand and
noticing the numbers disagreed with the name on the door.

These tests pin the two halves of the fix -- the directory is chosen by
what was measured, and the artifact directory is reserved for the
artifact.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tools import lb_motion


REPO = Path(__file__).resolve().parents[3]
AVATAR = "lord-zyvrax"
MASTER_SHA = "b8f1ac698a6b5299d65fd3ce29259d2d4a2f421a8daad7505148cf2b45bc4042"
OTHER_SHA = "0c4db4849ff759860000000000000000000000000000000000000000deadbeef"


def _dir(target_sha: str, artifact: str = "master") -> Path:
    return lb_motion.evidence_dir_for(REPO, AVATAR, artifact,
                                      target_sha, MASTER_SHA)


def test_measuring_the_master_uses_the_artifact_directory():
    """The unchanged path stays exactly where it was."""
    assert _dir(MASTER_SHA) == lb_motion.certify_mod.motion_evidence_dir(
        REPO, AVATAR, "master")


def test_measuring_anything_else_never_lands_in_the_artifact_directory():
    """THE DEFECT ITSELF. A different blend must not be able to write
    into the directory that names the artifact."""
    master_dir = _dir(MASTER_SHA)
    other_dir = _dir(OTHER_SHA)
    assert other_dir != master_dir
    assert master_dir not in other_dir.parents
    assert other_dir.name != master_dir.name


def test_the_directory_is_named_for_what_it_measured():
    """So a reader can tell from the path alone which build it holds."""
    other_dir = _dir(OTHER_SHA)
    assert OTHER_SHA[:12] in other_dir.name


def test_two_different_blends_cannot_collide():
    """Content-addressed, so a second override cannot silently overwrite
    the first -- which is the same failure one directory further down."""
    a = _dir("a" * 64)
    b = _dir("b" * 64)
    assert a != b


@pytest.mark.parametrize("artifact", ["master", "Android"])
def test_every_artifact_reserves_its_own_name(artifact):
    """The rule is not special-cased to the master. A Quest artifact's
    directory is just as much a claim about identity."""
    art_dir = lb_motion.evidence_dir_for(
        REPO, AVATAR, artifact, MASTER_SHA, MASTER_SHA)
    override = lb_motion.evidence_dir_for(
        REPO, AVATAR, artifact, OTHER_SHA, MASTER_SHA)
    assert override != art_dir


def test_a_test_lineage_measures_against_the_anatomy_its_manifest_declares():
    """lord-z-arm-v4 is no product and no contract is named for it: the sweeps load the
    declared contract's own avatar id (as certify-motion joins it), and an undeclared
    unclaimed token is left alone so the sweeps refuse as before."""
    import json
    from pathlib import Path
    from tools import lb_motion
    root = Path(__file__).resolve().parents[3]
    m = json.loads((root / "manifests" / "lord-z-arm-v4.json").read_text(encoding="utf-8"))
    assert lb_motion._anatomy_avatar_id(root, m, "lord-z-arm-v4") == "lord-z"
    assert lb_motion._anatomy_avatar_id(root, {"rig": {}}, "lord-z-arm-v4") == "lord-z-arm-v4"
    assert lb_motion._anatomy_avatar_id(root, m, "lord-z") == "lord-z"
