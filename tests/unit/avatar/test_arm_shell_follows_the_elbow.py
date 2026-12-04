"""A correct elbow RATIO can sit on a shell whose elbow is elsewhere.

This is the lesson of revision R1 and the reason it is a regression
rather than a note.

Gary rejected the arm proportions on the SDK avatar he was wearing:
forearms too long, biceps too short, elbow too high. Every gate was
green. `elbow_fraction` measured **0.55** — dead on the contract target,
band [0.50, 0.60], status PASS — because that gate reads BONES.

The shell did not follow. Measured two ways that share no method:

  * by weight dominance, the UpperArm/LowerArm boundary sat ~70 mm
    proximal to the joint: a visible upper arm of 266.67 mm against a
    314.66 mm bone, and a visible forearm of 353.52 mm against 257.45;
  * by geometry alone — every arm vertex, no weights, which is what a
    REST silhouette is — the radius fell to ~44 mm by t=0.425 and then
    ran flat to the wrist, with no elbow narrowing at t=0.55 at all.

Both put the VISIBLE elbow near 0.43 while the bone sat at 0.55.

`c12` moved the elbow bone and `c13` lengthened the chain to 572.115 mm.
`c16_arm_silhouette` then adjusted only radii and, by its own
provenance, under-corrected on purpose. Nothing ever moved the elbow
FORM, and no instrument in the factory was looking at it.

**So a skeletal gate is not a proportion gate.** Any future avatar can
pass `elbow_fraction` while looking exactly as wrong as this one did,
and this file exists so that costs a test failure instead of a headset
session.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EVIDENCE = REPO_ROOT / "docs" / "r14" / "evidence"
REVISION = EVIDENCE / "z28-revision-r1" / "revision.json"
BEFORE = EVIDENCE / "z27-arm-proportion" / "promoted-master.json"

#: How far the visible elbow may sit from the skeletal one before the
#: arm reads wrong. CHOSEN, and the width is what the case measured:
#: 0.43 against 0.55 was rejected on sight, so the tolerance has to be
#: tighter than that 0.12 and loose enough for an unremarkable arm.
MAX_SHELL_VS_BONE_DRIFT = 0.06

SIDES = ("Left", "Right")


@pytest.fixture(scope="module")
def revision():
    return json.loads(REVISION.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def before():
    return json.loads(BEFORE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("side", SIDES)
def test_the_defect_is_recorded_as_it_was_measured(before, side):
    """The bone was RIGHT and the shell was WRONG. Both halves matter:
    without the first, a reader concludes the skeleton needed moving."""
    bones = before["sides"][side]["bones"]
    assert bones["elbow_fraction"] == pytest.approx(0.55, abs=1e-3)
    surface = before["summary"][f"{side}_surface_elbow_fraction"]
    assert surface < 0.45, surface
    assert bones["elbow_fraction"] - surface > 0.10


@pytest.mark.parametrize("side", SIDES)
def test_the_skeleton_was_not_touched_to_fix_a_shell_defect(revision, side):
    """Moving the elbow bone would have broken a passing gate to chase a
    surface problem. The bone numbers must be identical either side."""
    b = revision["measurements_before"][side]
    a = revision["measurements_after"][side]
    for key in ("bone_upper_mm", "bone_lower_mm", "bone_elbow_fraction"):
        assert a[key] == b[key], (side, key)


@pytest.mark.parametrize("side", SIDES)
def test_the_shell_now_follows_the_bone(revision, side):
    a = revision["measurements_after"][side]
    drift = abs(a["bone_elbow_fraction"] - a["surface_elbow_fraction"])
    assert drift <= MAX_SHELL_VS_BONE_DRIFT, (side, drift)


@pytest.mark.parametrize("side", SIDES)
def test_the_visible_proportion_actually_moved(revision, side):
    """A fix that changed nothing measurable is not a fix."""
    b = revision["measurements_before"][side]["surface_elbow_fraction"]
    a = revision["measurements_after"][side]["surface_elbow_fraction"]
    assert a - b > 0.08, (side, b, a)
    assert (revision["measurements_after"][side]["surface_upper_span_mm"]
            > revision["measurements_before"][side]["surface_upper_span_mm"])
    assert (revision["measurements_after"][side]["surface_forearm_span_mm"]
            < revision["measurements_before"][side]["surface_forearm_span_mm"])


def test_the_fix_was_geometry_and_says_which_routes_it_refused(revision):
    """Gary barred three shortcuts; the record has to show they were not
    taken, or the next reader will take them."""
    assert revision["defect_classification"] == "REST_FORM_GEOMETRY"
    refused = " ".join(revision["authoring"]["deliberately_not_done"])
    assert "no bone is moved" in refused
    assert "no vertex weights are edited" in refused
    assert "not shortened" in refused
    assert revision["authoring"]["writers_used"] == 1


def test_shape_keys_travelled_with_the_mesh(revision):
    """62 blocks store absolute positions. Moving the base without them
    would snap the arm back the moment any expression fired."""
    assert revision["authoring"]["shape_key_blocks"] == 62
    assert revision["authoring"]["shape_key_point_moves"] > 100000


def test_ready_requires_runtime_identity_not_a_file_on_disk(revision):
    """The rule the whole night produced: a candidate is not ready
    because a .vrca exists. It is ready when the client says it loaded
    it."""
    runtime = revision["runtime_identity"]
    assert runtime["verdict"] == "RUNTIME_IDENTITY_CONFIRMED"
    assert runtime["local_id"] == "local:sdk_lord-zyvrax"
    assert runtime["last_switch"] == "SDK: lord-zyvrax"
    assert "PLAUSIBLE" in runtime["eye_to_neck"]
    assert "Robot" in runtime["safe_state_first"]


def test_nothing_was_promoted_or_published(revision):
    assert revision["status"] == "AWAITING_GARY_VISUAL_APPROVAL"
    assert "untouched" in revision["promotion"]
    assert revision["tests"]["new_failures"] == 0
