"""The gate against the two builds it exists to tell apart.

A gate that cannot refuse the build we already know is broken is not
evidence, it is decoration -- so this drives the real pinned Blender
over the real blends and compares the verdicts.

  KNOWN-BAD    builds/_work/lord-beeruz/1.7.0-pc-wave3/c15_solved.blend
               Promoted, then rolled back 62 minutes later: "rendered
               at the pinch pose the four digits collapse into one
               another, a hole opens mid-hand and the thumb reads as
               a stub". Its own c15_solved.json records
               thumb_opposition PASS 31.99994, thumb_opposition_margin
               PASS 7.189652, thumb_base_proximal PASS -0.282 and
               thumb_flexion_plane PASS 82.645679 for both hands.
               Every one of those is bone-frame arithmetic and no
               vertex was consulted by any of them.

  KNOWN-CLEAN  builds/_work/lord-beeruz/0.9.0-pc-corrected/
               lord-zyvrax-1.0.0-pc-repaired.blend
               It fails OTHER gates -- elbow_fraction and min_reach
               are known red on this lineage and are deliberately not
               waived -- and that is fine. The claim here is narrow
               and is the only claim a single gate can honestly make:
               it must not be refused BY THIS GATE.

WHY THE TOTAL CROSSING COUNT IS NOT THE GATE, measured rather than
asserted: the clean build makes 21 crossings with its own surface at a
full fist and 3 at the opposition probes. A limit of zero on the total
refuses both builds, which is a false red, and this repository holds a
false red to be exactly as serious as a false green. What separates
them is two DIFFERENT digits in the same space ABOVE the crotch --
2 on the rolled-back build, 2.79941mm deep, and 0 anywhere on the
repaired master.

These are LIVE INTEGRATION checks: `builds/` is gitignored, so a fresh
worktree has neither fixture and both are skipped rather than faked.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from factory.motion.gates import FAIL, GATE_LIBRARY, PASS

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE = (REPO_ROOT / "blender_scripts" / "authoring" / "motion"
         / "integrity_probe.py")


def _evidence_root(start: Path) -> Path:
    """Where `builds/` actually is, which in a worktree is elsewhere.

    `builds/` is gitignored, so a linked worktree does not have one --
    and a lane doing this work runs in exactly such a worktree. Left
    to `REPO_ROOT / "builds"` this whole module would skip in the
    place it was written, which is the same as not having it.

    A linked worktree's `.git` is a FILE naming
    `<main>/.git/worktrees/<id>`, so the main checkout is three
    parents up from there. Read-only, and only to find evidence git
    deliberately does not carry.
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

#: The two fixtures, and the sha256 each one must still hash to. A
#: gate demonstrated against a file somebody swapped is a gate
#: demonstrated against nothing, and both of these are the same
#: 27,484,567 bytes -- which is exactly the kind of coincidence that
#: makes a path alone insufficient identification.
FIXTURES = {
    "known_bad": {
        "path": WORK / "1.7.0-pc-wave3" / "c15_solved.blend",
        "sha256": "9fae9b36c7b008c80b96897f49ee20dee2313832"
                  "cd24c6c12f7671484dc2ffce",
    },
    "known_clean": {
        "path": WORK / "0.9.0-pc-corrected"
                / "lord-zyvrax-1.0.0-pc-repaired.blend",
        "sha256": "b8f1ac698a6b5299d65fd3ce29259d2d4a2f421a"
                  "8daad7505148cf2b45bc4042",
    },
}

_HAVE_FIXTURES = all(row["path"].is_file() for row in FIXTURES.values())
_live_only = pytest.mark.skipif(
    not _HAVE_FIXTURES,
    reason="builds/_work is gitignored and absent from this checkout; "
           "the two blends this gate is demonstrated against live "
           "only there, so this is a live integration check")

pytestmark = [pytest.mark.blender, pytest.mark.live_evidence,
              _live_only]

GATE = "no_digit_interpenetration"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _blender_exe() -> Path:
    from factory.blender_locator import locate_blender
    return locate_blender().exe


@pytest.fixture(scope="module")
def measured(tmp_path_factory):
    """Both blends, measured once, through the real pinned Blender."""
    out = {}
    for name, row in FIXTURES.items():
        assert _sha256(row["path"]) == row["sha256"], (
            f"{name} is not the build this gate was demonstrated "
            f"against; refusing to report a verdict for a file "
            f"somebody swapped")
        target = tmp_path_factory.mktemp(name)
        # LEGACY-DRIVER CONTROL. `known_bad` reads 2 distal crossings only
        # when the fingers are curled by the ORIGINAL distance-to-wrist
        # election (which curls Index/Little sideways); under the default
        # anatomical driver it reads 0 (measured 2026-09-30,
        # builds/_work/arm-v4-lanes/curl-driver/controls/). This control is
        # therefore pinned to the driver it was demonstrated with, and
        # `test_hand_curl_driver.py` records what the anatomical driver does.
        legacy = dict(os.environ, LB_HAND_CURL_DRIVER="distance_to_wrist")
        result = subprocess.run(
            [str(_blender_exe()), "--background", "--factory-startup",
             "--python-exit-code", "17", "--python", str(PROBE), "--",
             "--blend", str(row["path"]), "--avatar", "lord-zyvrax",
             "--out", str(target)],
            capture_output=True, text=True, timeout=1800, env=legacy)
        assert result.returncode == 0, (
            f"{name}: blender exited {result.returncode}\n"
            f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}")
        out[name] = json.loads(
            (target / "integrity_probe.json").read_text(
                encoding="utf-8"))
    return out


def _verdict(facts):
    return GATE_LIBRARY[GATE].evaluate({"hands": facts})


def test_the_known_bad_build_is_refused_at_the_opposition_probes(
        measured):
    """The sweep the contract did not require, at the pose nobody
    scored."""
    facts = measured["known_bad"]["hands"]["hand.opposition"]
    verdict = _verdict(facts)
    assert verdict["status"] == FAIL, verdict
    assert verdict["measured"] == 2
    assert facts["worst_distal_cross_digit_overlap_mm"] > 2.0


def test_the_known_clean_build_passes_this_gate_everywhere(measured):
    """Narrow on purpose. This build is red on reach and stays red;
    the claim is only that it is not refused for folding through
    itself."""
    for sweep, facts in measured["known_clean"]["hands"].items():
        verdict = _verdict(facts)
        assert verdict["status"] == PASS, (sweep, verdict)
        assert verdict["measured"] == 0
        assert facts["worst_distal_cross_digit_overlap_mm"] == 0.0


def test_the_total_crossing_count_would_have_refused_both(measured):
    """The measurement that says why the gate is not the total.

    Recorded as a test rather than as a comment because it is the
    reason a threshold was NOT tuned: if these two numbers were ever
    to separate at zero, the contract's own `self_intersections` limit
    could be promoted from observational to required, and this is
    where that would be noticed.
    """
    bad = measured["known_bad"]["hands"]["hand.gestures"]
    clean = measured["known_clean"]["hands"]["hand.gestures"]
    assert bad["self_intersections"] > 0
    assert clean["self_intersections"] > 0
    # The rolled-back build crosses itself far more, and "far more"
    # is not a pass mark anybody has justified. Recorded, not gated.
    assert bad["self_intersections"] > clean["self_intersections"]


def test_only_the_opposition_sweep_catches_it_and_that_is_the_point(
        measured):
    """WHY `hand.opposition` HAD TO BECOME A REQUIRED SWEEP.

    The defect does not show at VRChat's eight gestures. Every one of
    those closes digits along their own curl axes, and the two builds
    read 0 there. It shows at the grip and object-hold probes, where
    an opposed thumb is driven ACROSS the palm toward the fingers --
    the poses `pinch_boards/` rendered twenty-seven times and no
    required sweep ever scored.

    So a stricter gate on the sweeps the contract already required
    would not have caught this build. The missing sweep was half the
    hole, and it is the half a new gate alone does not close.
    """
    bad = measured["known_bad"]["hands"]
    assert bad["hand.gestures"][
        "distal_cross_digit_self_intersections"] == 0
    assert bad["hand.opposition"][
        "distal_cross_digit_self_intersections"] == 2


def test_the_defect_is_invisible_to_every_gate_that_preceded_it(
        measured):
    """The bone facts the rolled-back build passed on are on disk, and
    they are still green. That is the whole reason the surface had to
    be measured: nothing about a bone angle changes because the skin
    wrapped round it is inside the next finger."""
    recorded = (WORK / "1.7.0-pc-wave3" / "c15_solved.json")
    if not recorded.is_file():
        pytest.skip("c15_solved.json is not in this checkout")
    text = recorded.read_text(encoding="utf-8")
    for name in ("thumb_opposition", "thumb_flexion_plane",
                 "thumb_base_proximal"):
        assert name in text
    facts = measured["known_bad"]["hands"]["hand.opposition"]
    assert facts["distal_cross_digit_self_intersections"] > 0
