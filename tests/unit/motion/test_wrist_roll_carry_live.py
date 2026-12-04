"""The wrist correction stays, and the closing axes stop moving.

`test_deformation_bisect_live` closes the localisation:
`c12_arm_structure`'s WRIST sub-operation is what folds Little into
Middle, and `c12_no_wrist` is a diagnostic rather than a candidate --
it scores zero interpenetration only by leaving
`wrist_rest_deviation_deg` at 15.462 against a 10 degree limit that
Unity bakes into every retargeted hand pose.

This pins the repair, and the repair is not a smaller rotation. It is
the SAME rotation, applied to the whole rest frame instead of to head
and tail alone.

WHY THAT IS THE WHOLE DEFECT. A Blender edit bone's rest frame is
(head, tail, ROLL), and `roll` is a scalar measured against a global
reference: Blender rebuilds the frame by swinging +Y onto the bone
vector along the shortest arc and then twisting by `roll`. That
construction is not equivariant --

    mat3(R @ v, roll)  !=  R @ mat3(v, roll)

-- so moving head and tail and leaving `roll` alone rotates the bone's
DIRECTION and does something else to its FRAME. Measured on this rig,
every carried bone landed with its own drift, worst 7.659 degrees on
Index Proximal. `hand_sweep` elects each digit's closing axis by
SEARCH over that local frame, so Little's was re-elected from Z to X
and the finger closed across the palm into Middle, which sits 2.35mm
away on the right hand.

Carrying the roll makes the subtree's frames rotate by exactly R. The
election reads a rigidly rotated frame and returns what it returned
before, while `wrist_rest_deviation_deg` -- computed from head and
tail alone -- is corrected exactly as it was.

THE ASSERTIONS ARE COMPARISONS, NOT THRESHOLDS. The axes must equal
the repaired master's, digit for digit and side for side; the control
must differ from them; the wrist deviation must reach the same 0.0 in
both representations. Nothing here picks a number to pass.

LIVE INTEGRATION. Builds c12 twice from the master through the real
pinned Blender, and skips rather than fakes when `builds/_work` -- which
is gitignored -- is absent. Same argument as `test_mesh_integrity_live`.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from factory.motion.gates import GATE_LIBRARY, PASS

REPO_ROOT = Path(__file__).resolve().parents[3]
C12 = (REPO_ROOT / "blender_scripts" / "authoring" / "lb_correct"
       / "c12_arm_structure.py")
AXES = (REPO_ROOT / "blender_scripts" / "authoring" / "lb_correct"
        / "c23_bend_axis_probe.py")
PROBE = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
         / "integrity_probe.py")


def _evidence_root(start: Path) -> Path:
    """Where `builds/` actually is, which in a worktree is elsewhere.

    A linked worktree's `.git` is a FILE naming
    `<main>/.git/worktrees/<id>`, so the main checkout is three parents
    up. Read-only, and only to find evidence git deliberately does not
    carry.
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

#: The repaired master, which is both the SOURCE c12 corrects and the
#: reference the axis election is compared against.
MASTER = WORK / "0.9.0-pc-corrected" / "lord-zyvrax-1.0.0-pc-repaired.blend"
MASTER_SHA = ("b8f1ac698a6b5299d65fd3ce29259d2d4a2f421a"
              "8daad7505148cf2b45bc4042")

_live_only = pytest.mark.skipif(
    not MASTER.is_file(),
    reason="builds/_work is gitignored and absent from this checkout; "
           "c12 can only be run against the master blend that lives "
           "there, so this is a live integration check")

pytestmark = [pytest.mark.blender, pytest.mark.live_evidence, _live_only]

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


def _run(script: Path, argv: list[str]) -> None:
    result = subprocess.run(
        [str(_blender_exe()), "--background", "--factory-startup",
         "--python-exit-code", "17", "--python", str(script), "--", *argv],
        # THIS TEST IS ABOUT THE SEARCH ELECTION'S FRAME DEPENDENCE, so it
        # is pinned to the legacy `distance_to_wrist` driver; the default
        # anatomical driver is frame-tolerant by design and may refuse.
        capture_output=True, text=True, timeout=1800,
        env=dict(os.environ, LB_HAND_CURL_DRIVER="distance_to_wrist"))
    assert result.returncode == 0, (
        f"{script.name}: blender exited {result.returncode}\n"
        f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}")


def _job(out_dir: Path, stem: str, **extra) -> Path:
    """A job file for one lb_correct stage, written beside its output."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"out_dir": str(out_dir).replace("\\", "/"),
               "out_stem": stem, **extra}
    path = out_dir / f"{stem}.job.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def _axes_of(blend: Path, out_dir: Path, stem: str) -> dict:
    """Each digit's elected closing axis and sign, as `(axis, sign)`.

    The probe's own `reading` field is the point: axis and sign are
    CHOSEN BY SEARCH, not declared, so two blends with identical
    geometry pose differently if the search lands differently.
    """
    job = _job(out_dir, stem, stage="c23_bend_axis_probe",
               source_blend=str(blend).replace("\\", "/"))
    _run(AXES, ["--job", str(job)])
    report = json.loads((out_dir / f"{stem}.json").read_text("utf-8"))
    return {side: {digit: (row["axis"], row["sign"])
                   for digit, row in digits.items()}
            for side, digits in report["sides"].items()}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """c12 run twice from the master: rigid carry, and head-and-tail.

    `wrist_carries_roll` selects HOW the wrist correction is
    represented, never whether it happens -- `do_wrist` stays True in
    both. False reproduces exactly what this stage shipped before the
    drift was measured, so the control is the shipped behaviour rather
    than a synthetic one.
    """
    assert _sha256(MASTER) == MASTER_SHA, (
        "the master blend is not the one this repair was measured "
        "against; refusing to report a verdict for a file somebody "
        "swapped")

    out = {}
    for name, carries in (("rigid", True), ("head_and_tail", False)):
        stage_dir = tmp_path_factory.mktemp(name)
        job = _job(stage_dir, name, stage="c12_arm_structure",
                   source_blend=str(MASTER).replace("\\", "/"),
                   wrist_carries_roll=carries)
        _run(C12, ["--job", str(job)])
        blend = stage_dir / f"{name}.blend"
        out[name] = {
            "blend": blend,
            "report": json.loads(
                (stage_dir / f"{name}.json").read_text("utf-8")),
            "axes": _axes_of(blend, stage_dir / "axes", f"axes_{name}"),
        }

    master_dir = tmp_path_factory.mktemp("master")
    out["master_axes"] = _axes_of(MASTER, master_dir, "axes_master")
    return out


def test_the_wrist_correction_survives_both_representations(built):
    """The gate this stage exists to clear is cleared either way.

    15.462 degrees off the forearm at rest, against a 10 degree limit,
    and Unity takes the supplied rest pose as its muscle reference. A
    repair that bought a clean hand by weakening this rotation would
    have reintroduced the defect c12 was written to remove, so the
    first thing to assert is that it did not.
    """
    gate = GATE_LIBRARY["wrist_rest_alignment"]
    for name, row in (("rigid", built["rigid"]),
                      ("head_and_tail", built["head_and_tail"])):
        report = row["report"]
        assert report["applied"]["wrist"] is True, name
        assert report["before"]["wrist_rest_deviation_deg"] == 15.462, name
        assert report["after"]["wrist_rest_deviation_deg"] == 0.0, name
        verdict = gate.evaluate(
            {"arms": {"wrist_rest_deviation_deg":
                      report["after"]["wrist_rest_deviation_deg"]}})
        assert verdict["status"] == PASS, (name, verdict)


def test_the_rotation_itself_is_unchanged(built):
    """Same quaternion, same pivot -- only the frame is carried too.

    If the two runs rotated the hand by different amounts then the
    repair would be a different correction wearing the same name, and
    every comparison below would be measuring that instead.
    """
    rigid = built["rigid"]["report"]["moves"]
    control = built["head_and_tail"]["report"]["moves"]
    for side in ("Left", "Right"):
        assert (rigid[side]["wrist_rotated_deg"]
                == control[side]["wrist_rotated_deg"]), side
    assert (built["rigid"]["report"]["after"]["shoulder_to_wrist_mm"]
            == built["head_and_tail"]["report"]["after"][
                "shoulder_to_wrist_mm"])


def test_the_carried_frames_rotate_rigidly(built):
    """Zero is a rigid carry; the shipped behaviour was not close to it.

    `wrist_frame_carry_error_deg` is the angle between each bone's rest
    frame after the move and where a rigid rotation would have put it.
    The assertion is a RATIO against the control, not a tolerance
    somebody chose: whatever residual float32 head and tail leave on a
    short digit bone, it must be orders of magnitude below the drift
    that re-elected the axis.
    """
    rigid = built["rigid"]["report"]["wrist_frame_carry_error_deg"]
    control = built["head_and_tail"]["report"][
        "wrist_frame_carry_error_deg"]
    for side in ("Left", "Right"):
        assert control[side]["worst_deg"] > 5.0, (side, control[side])
        assert rigid[side]["worst_deg"] * 100.0 < control[side]["worst_deg"], (
            side, rigid[side]["worst_deg"], control[side]["worst_deg"])


def test_the_closing_axes_are_the_masters_again(built):
    """The repair, stated as the thing it had to restore.

    Digit for digit and side for side, against the blend c12 reads.
    The control is asserted to DIFFER, because a test that only
    checked the fix would pass just as happily if the axis search had
    stopped depending on the frame for some unrelated reason.
    """
    master = built["master_axes"]
    assert built["rigid"]["axes"] == master, built["rigid"]["axes"]
    assert built["head_and_tail"]["axes"] != master

    # And the disagreement is the one the bisection named.
    for side in ("Left", "Right"):
        assert master[side]["Little"][0] == "Z", side
        assert built["head_and_tail"]["axes"][side]["Little"][0] == "X", side


def test_the_candidate_does_not_interpenetrate(built, tmp_path_factory):
    """The acceptance criterion, measured on the built candidate.

    `no_digit_interpenetration` is the gate the rolled-back build
    failed, at both hand sweeps, and it is evaluated here through the
    same library rather than by comparing a count by hand.
    """
    out = tmp_path_factory.mktemp("probe")
    _run(PROBE, ["--blend", str(built["rigid"]["blend"]),
                 "--avatar", "lord-zyvrax", "--out", str(out)])
    report = json.loads(
        (out / "integrity_probe.json").read_text("utf-8"))
    gate = GATE_LIBRARY["no_digit_interpenetration"]
    for sweep in ("hand.gestures", SWEEP):
        verdict = gate.evaluate({"hands": report["hands"][sweep]})
        assert verdict["status"] == PASS, (sweep, verdict)
        assert verdict["measured"] == 0, sweep

    # The four-digit contract is owner-permanent: four digits, and no
    # Ring. A repair that quietly stopped measuring one would score
    # zero crossings for the wrong reason.
    for sweep in ("hand.gestures", SWEEP):
        block = report["hands"][sweep]
        assert block["digits_measured"] == ["Index", "Little",
                                            "Middle", "Thumb"], sweep
        assert block["undeclared_digits_measured"] == [], sweep
        assert block["declared_digits_not_measured"] == [], sweep
