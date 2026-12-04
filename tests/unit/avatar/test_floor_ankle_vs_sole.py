"""An ankle is not a sole, and the floor gate must not confuse them.

MEASURED ON THE PROMOTED MASTER, in Blender, Z-up, avatar root at z=0:

    LeftFoot   head_z = 120.550 mm    <- the ANKLE joint
    LeftToes   tail_z =  18.000 mm
    mesh       min_z  =   0.000 mm    <- the sole, exactly on the floor

Unity's placement check reads `HumanBodyBones.LeftFoot`, which is the
ANKLE, and compares it to the avatar root. It therefore reports 120.55mm
for an avatar that is standing perfectly on the floor.

WHAT ALMOST HAPPENED. That 120.55mm was read as a placement defect --
Gary was standing in the floor, and here was a foot bone 12cm off the
ground with a tolerance (0.12 of height = 0.2499m) far too loose to have
caught it. `FootToleranceOfHeight` was tightened to 0.005f, which is
10.4mm at this avatar's height. It would have refused EVERY correctly
built humanoid, because every ankle sits about a tenth of body height
above the ground. Measuring the master is what stopped it.

The real cause of Gary standing in the floor was elsewhere entirely: he
was wearing a PUBLISHED avatar whose viewpoint carried the old
Blender-Z-up-read-as-Unity-Y-up bug (`eyeToNeck: (0.00, -1.65, 1.62)` in
the client log). Nothing about the local build's placement was wrong.

These tests exist so the next reader who sees "120mm foot offset" and
reaches for the tolerance finds this first.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
PLACEMENT = REPO_ROOT / "unity" / "bridge" / "Placement.cs"

#: Measured on lord-zyvrax-1.0.0-pc-repaired.blend by c22_floor_probe.
ANKLE_MM = 120.550
TOES_MM = 18.000
SOLE_MM = 0.000
RENDERER_HEIGHT_M = 2.08239675


def _constant(name):
    text = PLACEMENT.read_text(encoding="utf-8")
    found = re.search(
        r"private const float\s+" + name + r"\s*=\s*([0-9.]+)f", text)
    assert found, name + " not found in Placement.cs"
    return float(found.group(1))


def test_the_ankle_is_an_order_of_magnitude_above_the_sole():
    """The premise. If these ever converge the rig has changed and this
    whole file needs rereading."""
    assert ANKLE_MM > TOES_MM > SOLE_MM
    assert ANKLE_MM / max(TOES_MM, 1e-9) > 5


def test_the_foot_tolerance_still_admits_a_normal_ankle():
    """THE REGRESSION. A tolerance that refuses a 120mm ankle refuses
    every humanoid, including this correctly placed one."""
    tolerance = _constant("FootToleranceOfHeight")
    slack_mm = RENDERER_HEIGHT_M * tolerance * 1000.0
    assert slack_mm >= ANKLE_MM, (
        "FootToleranceOfHeight is {0}, giving {1:.1f}mm of slack, which "
        "would refuse this avatar's {2}mm ANKLE. An ankle is not a sole. "
        "If the intent is to gate on floor contact, measure the toes or "
        "the mesh sole -- do not tighten this number."
        .format(tolerance, slack_mm, ANKLE_MM))


def test_the_mesh_sole_is_the_thing_that_touches_the_floor():
    """Stated so the correct measurement is named, not just the wrong
    one forbidden."""
    assert SOLE_MM == 0.0


def test_the_file_records_why_it_was_not_tightened():
    """A constant that survives only because somebody remembered why is
    a constant that gets changed again."""
    text = PLACEMENT.read_text(encoding="utf-8")
    assert "ANKLE" in text
    assert "0.005f" in text, (
        "the rejected value should stay named in the comment so the next "
        "reader knows it was tried and why it was wrong")


def test_the_mesh_tolerance_stays_wide_on_purpose():
    """The renderer AABB is a padded culling volume, not a silhouette.
    Judging placement in centimetres from it produces false
    accusations, which the file already says."""
    assert _constant("MeshToleranceOfHeight") >= 0.20
