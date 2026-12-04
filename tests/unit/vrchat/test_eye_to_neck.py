"""The runtime signal that was in the log twice and read neither time.

VRChat prints `eyeToNeck` for every avatar it loads. It is the client
telling us, in its own words, what geometry it thinks it is wearing.

**IT HAS ALREADY DECIDED ONE INCIDENT.**
`tests/unit/avatar/test_floor_ankle_vs_sole.py` records that the real
cause of Gary standing in the floor was not the local build at all — he
was wearing a PUBLISHED avatar whose viewpoint carried the old
Blender-Z-up-read-as-Unity-Y-up bug, *"`eyeToNeck: (0.00, -1.65, 1.62)`
in the client log"*. That was diagnosed, written down, and the parser
was never written.

**SO IT HAPPENED AGAIN.** On 2026-09-05 the same vector appears at
01:36:57, 01:38:12 and 01:43:38, alongside VRChat's "Unsupported avatar
scale setting. UI and other systems will break." toast and a purple
screen Gary had to escape by hand. Same avatar, same bug, same silence.

**WHY THE SIGN MATTERS MORE THAN THE DISTANCE.** On any humanoid the eye
sits above the neck joint. `scaled[1] < 0` says the client measured the
eye BELOW the neck — a statement about geometry that needs no threshold,
no tolerance and no anatomy table to falsify. The distance bound is the
weaker, chosen half; the sign is the part that cannot be argued with.

**WHAT THIS DOES NOT CLAIM.** It does not say the rig is broken. Composed
from the factory's own `rest_local_trs`, Zyvrax's eye-to-neck is
0.186 m and its eye is at y=1.613 — matching the gate's own
`viewpoint_y=1.613712`. The rig is fine. What is broken is the avatar
that was PUBLISHED on 2026-08-31, before the viewpoint conversion was
fixed, and never re-uploaded.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import lb_vrclog  # noqa: E402

#: The published avatar's signature, quoted from the client log of
#: 2026-09-05 01:36:57 and from the floor-incident test's docstring.
BROKEN_SCALED = [0.0, -1.65, 1.62]

#: VRChat's own Robot, the same sessions. A working humanoid.
ROBOT_SCALED = [0.0, 0.07, 0.11]


def _log(tmp_path, *lines):
    path = tmp_path / "output_log_2026-09-05_01-36-23.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _line(raw, scaled):
    return ("2026.09.05 01:36:57 Debug      -  [Behaviour] eyeToNeck:"
            f"({raw[0]:.2f}, {raw[1]:.2f}, {raw[2]:.2f}) scaled:"
            f"({scaled[0]:.2f}, {scaled[1]:.2f}, {scaled[2]:.2f})")


def test_the_published_signature_is_refused(tmp_path):
    """The exact vector from both incidents must not pass."""
    result = lb_vrclog.eye_to_neck(
        _log(tmp_path, _line(BROKEN_SCALED, BROKEN_SCALED)))
    assert result["verdict"] == "IMPLAUSIBLE_AVATAR_MEASUREMENT"
    assert result["implausible"] == 1
    assert result["worst"]["eye_above_neck"] is False


def test_a_working_humanoid_passes(tmp_path):
    """Robot, measured in the same sessions. A gate that refused this
    would be useless, and it is the control that says so."""
    result = lb_vrclog.eye_to_neck(
        _log(tmp_path, _line([0.0, 0.08, 0.12], ROBOT_SCALED)))
    assert result["verdict"] == "PLAUSIBLE"
    assert result["implausible"] == 0


def test_the_sign_alone_refuses_even_at_a_plausible_distance(tmp_path):
    """THE POINT OF THE SIGN CHECK.

    An eye 10 cm BELOW the neck is well inside the distance bound and
    still anatomically impossible. A distance-only gate would pass it.
    """
    result = lb_vrclog.eye_to_neck(
        _log(tmp_path, _line([0.0, -0.1, 0.0], [0.0, -0.1, 0.0])))
    assert result["verdict"] == "IMPLAUSIBLE_AVATAR_MEASUREMENT"
    assert result["worst"]["scaled_distance_m"] < lb_vrclog.EYE_TO_NECK_MAX_M
    assert result["worst"]["eye_above_neck"] is False


def test_one_bad_measurement_condemns_the_session(tmp_path):
    """Sessions carry several measurements — Robot's and the avatar
    under test's. A session is only as good as its worst avatar, or a
    broken avatar hides behind the Robot that preceded it."""
    result = lb_vrclog.eye_to_neck(_log(
        tmp_path,
        _line(ROBOT_SCALED, ROBOT_SCALED),
        _line(BROKEN_SCALED, BROKEN_SCALED),
        _line(ROBOT_SCALED, ROBOT_SCALED)))
    assert result["measured"] == 3
    assert result["implausible"] == 1
    assert result["verdict"] == "IMPLAUSIBLE_AVATAR_MEASUREMENT"


def test_raw_and_scaled_are_kept_apart(tmp_path):
    """The client applies its own avatar scaling. Collapsing raw and
    scaled would hide whether the avatar or the scaling is at fault —
    and on 2026-09-04 the raw reached 28,654 while the scaled stayed
    at the same -1.45 seen on every other load."""
    result = lb_vrclog.eye_to_neck(
        _log(tmp_path, _line([25.44, -28654.33, 28228.38],
                             [0.0, -1.45, 1.43])))
    row = result["measurements"][0]
    assert row["raw"][1] == pytest.approx(-28654.33)
    assert row["scaled"][1] == pytest.approx(-1.45)
    assert row["scaled_distance_m"] == pytest.approx(2.0365, abs=1e-3)


def test_no_measurement_is_unmeasured_not_a_pass(tmp_path):
    """A log with no eyeToNeck line proves nothing, and must not be
    read as proving something good."""
    result = lb_vrclog.eye_to_neck(_log(tmp_path, "nothing to see here"))
    assert result["verdict"] == lb_vrclog.UNMEASURED
    assert result["measurements"] == []


def test_a_missing_log_is_unmeasured(tmp_path):
    assert (lb_vrclog.eye_to_neck(tmp_path / "absent.txt")["verdict"]
            == lb_vrclog.UNMEASURED)
