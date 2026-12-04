"""`factory.bodycam` — the whole-body camera recipe Z2-R never built.

Lane `z14-body-camera`, AF-R14. Host-side. No Blender is opened, no
geometry is authored, nothing is promoted, no visual sign-off is
recorded and no headset test is suggested. **Gary is the visual gate.**

FOUR OF GARY'S SIX REVIEW VIEWS — front, 3/4, side, back — had no
grounded camera, because Z2-R built thirteen LIMB cameras and no
whole-body one, and `factory.packet.cameras.recipe_for_view` correctly
refuses `UNGROUNDED_CAMERA_RECIPE` rather than aiming a body caption at
an arm camera. This package supplies the missing recipe and, more
importantly, the checks that can falsify it.

    from factory.bodycam import recipe
    recipe.verify_body_recipe()          # raises, or returns the working
    recipe.recipe_for_body_view("front")

`python -m factory.bodycam verify` prints the same thing.

WHAT THE MEASUREMENT SAID, AND IT CORRECTS THIS LANE'S OWN BRIEF

The brief states that the body half of the packet is blocked by the
missing camera and NOT by the rejected-artefact column, citing that
`--region deltoid` moves the certifiable count from 6 to 6. Measured
against the same driver, a grounded body camera on its own ALSO moves
the certifiable count from 6 to 6. The two blockers are CONJUNCTIVE:

    camera only            6 -> 6
    region only            6 -> 6
    camera AND region      6 -> 22

Each blocker looks innocent when the other is left standing, which is
exactly why the 6-to-6 result does not exonerate routing. Shipping this
recipe alone changes Gary's packet by zero cells.
"""

from __future__ import annotations

BODYCAM_VERSION = "af-bodycam-0.1.0"

__all__ = ["BODYCAM_VERSION"]
