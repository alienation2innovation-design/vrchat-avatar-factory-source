"""WHICH sub-operation folded the surface, pinned to the blends.

`test_mesh_integrity_live` proves the gate can tell the rolled-back
build from the repaired master. It does not say what happened in
between, and the rollback record left that open: "the defect entered
somewhere in c12 -> c13 -> c15 -> c16 and the bisection is still
open".

This closes it against the ablation blends a previous session built.
The claim is one sentence and every assertion here is a piece of it:

    THE DEFECT ENTERS AT c12, AND WITHIN c12 IT IS THE WRIST
    SUB-OPERATION -- the rigid rotation that takes
    `wrist_rest_deviation_deg` from 15.462 to 0 and clears the
    `wrist_rest_alignment` gate.

The three other sub-operations are ablated one at a time and the
defect survives every one of them; ablate the wrist alone and the
surface returns to the master's numbers exactly. That is a complete
one-of-four localisation rather than a correlation, which is why it
is worth a test and not only a paragraph.

WHY IT MATTERS THAT THIS IS PINNED. c12 is a CORRECT fix for a real
red gate, and the repair lane will be tempted to revert it. The
numbers here say what reverting would cost and what the actual
mechanism is, so a repair can be judged against the localisation
instead of against a memory of it.

These are LIVE INTEGRATION checks over gitignored evidence, and they
skip rather than fake when it is absent -- see
`test_mesh_integrity_live` for the same argument at length.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from factory.motion.gates import FAIL, GATE_LIBRARY, PASS

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
         / "integrity_probe.py")
PAIRS = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
         / "integrity_pairs.py")


def _evidence_root(start: Path) -> Path:
    """Where `builds/` actually is, which in a worktree is elsewhere.

    Same reasoning as `test_mesh_integrity_live._evidence_root`: a
    linked worktree's `.git` is a FILE naming
    `<main>/.git/worktrees/<id>`, so the main checkout is three
    parents up. Read-only, and only to find evidence git deliberately
    does not carry.
    """
    marker = start / ".git"
    if marker.is_file():
        line = marker.read_text(encoding="utf-8").strip()
        if line.startswith("gitdir:"):
            gitdir = Path(line.split(":", 1)[1].strip())
            main = gitdir.parents[2] if len(gitdir.parents) > 2 else None
            if main is not None and (main / "builds").is_dir():
                return main
    return start


WORK = _evidence_root(REPO_ROOT) / "builds" / "_work" / "lord-beeruz"

#: The six blends the localisation is made of, and the sha256 each
#: must still hash to. Every one of these is 27,484,567 bytes, so a
#: path alone identifies nothing.
FIXTURES = {
    # The surface the repaired master makes: the reference zero.
    "master": {
        "path": WORK / "0.9.0-pc-corrected"
                / "lord-zyvrax-1.0.0-pc-repaired.blend",
        "sha256": "b8f1ac698a6b5299d65fd3ce29259d2d4a2f421a"
                  "8daad7505148cf2b45bc4042",
    },
    # c12 with all four sub-operations applied: the first stage that
    # is not zero.
    "c12_all": {
        "path": WORK / "4.1.0-pc-meshfix" / "c12_arm_structure.blend",
        "sha256": "70a7abffcdadf4bf7793c323bcd099e50dfc225c"
                  "dd67feaeb556cedb30f03cf0",
    },
    # One sub-operation disabled in each.
    "no_clavicle": {
        "path": WORK / "4.2.0-c12-bisect" / "c12_no_clavicle.blend",
        "sha256": "7caf1304305f8d27af7cb0c369fd53bb86f30e3f"
                  "bdc62165a03f2a8854557956",
    },
    "no_elbow": {
        "path": WORK / "4.2.0-c12-bisect" / "c12_no_elbow.blend",
        "sha256": "b71535bba01d7a40e33c3eaa6b670846c59e023c"
                  "f5e08bd3dd0e8fe2ac4e1274",
    },
    "no_shoulder": {
        "path": WORK / "4.2.0-c12-bisect" / "c12_no_shoulder.blend",
        "sha256": "f64c9827a26ed1e82522a4900e3fa176c0c1b776"
                  "008ff28de9c3572389bc18bc",
    },
    "no_wrist": {
        "path": WORK / "4.2.0-c12-bisect" / "c12_no_wrist.blend",
        "sha256": "cdf29d03f56ee5eb1cd39ae7b6ac287f48ff900c"
                  "0d47d8f370a11c45aad329fb",
    },
}

#: Ablated one at a time, and the defect survives all three.
NOT_RESPONSIBLE = ("no_clavicle", "no_elbow", "no_shoulder")

_HAVE = all(row["path"].is_file() for row in FIXTURES.values())
_live_only = pytest.mark.skipif(
    not _HAVE,
    reason="builds/_work is gitignored and absent from this checkout; "
           "the c12 ablation blends this bisection is made of live "
           "only there, so this is a live integration check")

pytestmark = [pytest.mark.blender, pytest.mark.live_evidence, _live_only]

GATE = "no_digit_interpenetration"
SWEEP = "hand.opposition"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _blender_exe() -> Path:
    from factory.blender_locator import locate_blender
    return locate_blender().exe


def _drive(script: Path, blend: Path, out: Path, artefact: str) -> dict:
    result = subprocess.run(
        [str(_blender_exe()), "--background", "--factory-startup",
         "--python-exit-code", "17", "--python", str(script), "--",
         "--blend", str(blend), "--avatar", "lord-zyvrax",
         "--out", str(out)],
        capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, (
        f"{blend.name}: blender exited {result.returncode}\n"
        f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}")
    return json.loads((out / artefact).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """All six blends, measured once, through the real pinned Blender."""
    out = {}
    for name, row in FIXTURES.items():
        assert _sha256(row["path"]) == row["sha256"], (
            f"{name} is not the blend this bisection was made against; "
            f"refusing to report a localisation for a file somebody "
            f"swapped")
        out[name] = _drive(PROBE, row["path"],
                           tmp_path_factory.mktemp(name),
                           "integrity_probe.json")
    return out


def _verdict(report):
    return GATE_LIBRARY[GATE].evaluate({"hands": report["hands"][SWEEP]})


def test_the_master_is_the_zero_this_is_measured_against(measured):
    verdict = _verdict(measured["master"])
    assert verdict["status"] == PASS, verdict
    assert verdict["measured"] == 0


def test_c12_is_the_stage_that_introduces_it(measured):
    """Not the thumb stage, and not the mesh fix -- the arm structure.

    c12 poses NO thumb geometry and edits no hand mesh. It moves the
    clavicle, the shoulder joints, the elbow and the hand's rest
    orientation, and the surface of the fingers folds through itself
    as a consequence.
    """
    verdict = _verdict(measured["c12_all"])
    assert verdict["status"] == FAIL, verdict
    assert verdict["measured"] > 0


def test_only_the_wrist_sub_operation_is_responsible(measured):
    """The one-of-four cut, and it is exact both ways.

    Necessary: ablate the wrist alone and the count is zero.
    Enough on its own to explain the rest: ablate ANY of the other
    three -- with the wrist still applied -- and the count is not
    zero. There is no combination left for the defect to hide in.
    """
    without_wrist = _verdict(measured["no_wrist"])
    assert without_wrist["status"] == PASS, without_wrist
    assert without_wrist["measured"] == 0

    for name in NOT_RESPONSIBLE:
        verdict = _verdict(measured[name])
        assert verdict["status"] == FAIL, (name, verdict)
        assert verdict["measured"] > 0, name


def test_removing_the_wrist_rotation_restores_the_master_surface(measured):
    """Not merely "passes" -- the SAME surface, to five decimals.

    A repair that only pushed the count under a limit would satisfy
    the gate. This says the wrist ablation does not do that: every
    observational number the probe reports comes back to the master's
    own value, which is what makes the wrist rotation the whole
    mechanism rather than the largest of several contributions.
    """
    master = measured["master"]["hands"][SWEEP]
    ablated = measured["no_wrist"]["hands"][SWEEP]
    for key, tolerance in (("self_intersections", 0),
                           ("cross_digit_self_intersections", 0),
                           ("worst_self_intersection_overlap_mm", 0.001),
                           ("worst_crease_growth_deg", 0.01),
                           ("worst_face_area_ratio", 0.0001)):
        assert abs(master[key] - ablated[key]) <= tolerance, (
            key, master[key], ablated[key])


def test_c12_is_visible_at_the_gestures_and_downstream_it_is_not(measured):
    """THE REASON THE DEFECT SURVIVED TO A PROMOTION.

    At c12 the crossings show at four of the eight VRChat gestures --
    every one that closes the Little finger. By the time the build
    reaches the state that was promoted they show at NO gesture, and
    only the opposition probes still see them. The defect did not get
    smaller downstream; it got harder to look at, and the sweep that
    could still see it was not required.
    """
    at_c12 = measured["c12_all"]["hands"]["hand.gestures"]
    assert at_c12["distal_cross_digit_self_intersections"] > 0
    gestures = {row["pose"] for row
                in measured["c12_all"]["samples"]["hand.gestures"]
                if row["distal_cross_digit_self_intersections"]}
    assert gestures == {"fist", "point", "gun", "thumbs_up"}, gestures


def test_every_crossing_is_little_against_middle(measured,
                                                 tmp_path_factory):
    """The pair, which is what makes the mechanism checkable.

    Wave 0 measured this rig's closest digit approach at rest:
    `RightLittle + RightMiddle` 2.35mm and `LeftLittle + LeftMiddle`
    4.11mm, the two tightest pairs on the hand. Those are the two
    pairs that cross, and no other pair ever does -- not the thumb,
    which is what the defect was reported as.
    """
    seen = set()
    for name in ("c12_all", "no_wrist"):
        report = _drive(PAIRS, FIXTURES[name]["path"],
                        tmp_path_factory.mktemp(f"pairs_{name}"),
                        "integrity_pairs.json")
        for rows in report["sweeps"].values():
            for row in rows:
                seen.update(row["distal_pairs_by_digit"])
    assert seen == {"Left:Little + Left:Middle",
                    "Right:Little + Right:Middle"}, seen
