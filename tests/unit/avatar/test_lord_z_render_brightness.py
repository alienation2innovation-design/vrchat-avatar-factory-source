"""Presentation-brightness contract for Lord Z textured review boards.

The September 20 handoff boards proved that merely creating lights is not
enough: at exposure 0.0 the avatar foreground had median luminance 0.084 and
more than 80 percent of its pixels were below 0.18.  A board that dark cannot
serve colour review or portfolio presentation.
"""
from __future__ import annotations

from blender_scripts.authoring.lord_z import render_common as R


def test_bright_vivid_review_uses_positive_presentation_exposure():
    """The shared textured preset must lift dark materials without recolouring."""
    assert R.EXPOSURE >= 1.5


def test_lighting_receipt_records_the_presentation_exposure():
    """Every board receipt must make the brightness choice reproducible."""
    block = R.lighting_block(type("Scene", (), {"render": type(
        "Render", (), {"engine": "BLENDER_EEVEE_NEXT"})()})())
    assert block["exposure_ev"] == R.EXPOSURE
    assert block["profile"] == "BRIGHT_VIVID_REVIEW_V2"
