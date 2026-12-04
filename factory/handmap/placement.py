"""The two decisions a replayed part placement must not get wrong.

Both live here rather than in the Blender stage because both were wrong
in the stage and neither could be tested there: `lord_z_digit_rig`
imports `bpy` at module scope, so nothing in the unit suite could ever
call them. They are pure functions over dictionaries that are already
on disk as evidence.

WHAT WENT WRONG, so that the next reader does not restore it.

CHIRALITY WAS COMPARED CASE-SENSITIVELY. The stage takes `--part-side
Right` -- capitalised, because the side loop is `("Left", "Right")` --
and the connector schema spells its own side `"right"`. `part_side !=
connector["side"]` is therefore TRUE for every side, so the right hand
was mirrored onto the right wrist and landed 53.878 mm from the hand
that is on the body. A guard that exists precisely because "the
part-side connector cannot check its own chirality" was defeated by a
capital letter, and it was defeated silently: a mirrored hand is still
a hand, and every seam check still passes.

THE EXCLUDED BAND WAS THE COLLAR, AND THE APPROVED CORRECTION IS WIDER.
`assemble_region` re-lofts the collar -- 46.0 mm here -- so the stage
excluded 46.0 + 2.0 mm from the placement probe and called everything
beyond it "the part as it arrived". But Gary's approved wrist
correction ("just a little wider. not much. then its perfect.") runs
from the seam to `parameters.end_mm` = 72.0 mm, peaking at 46.0, and
moved 964 vertices by up to 3.1225 mm. The probe then reported 3.0808
mm on the Left and refused the run -- measuring the approved widening
and calling it a bad placement. The band to exclude is the one the
correction actually edited, read from the correction's own record.

A correction is only allowed to widen the exclusion when it is bound to
the same seam: it names its connector, and that connector's
`content_digest` must be the digest of the connector this run is using.
A band taken from the other wrist would hide a real placement error on
this one.
"""
from __future__ import annotations

#: the connector schema's spelling of a side.
SIDES = ("left", "right")


def normalise_side(value, what):
    """`Right`, `right` and `RIGHT` are one side; `R` is not a side.

    Normalising rather than lowercasing at the comparison keeps the
    failure loud: a value that is not a side at all raises here instead
    of quietly comparing unequal and mirroring the part.
    """
    if not isinstance(value, str):
        raise ValueError("%s must be a side name, got %r" % (what, value))
    lowered = value.strip().lower()
    if lowered not in SIDES:
        raise ValueError("%s must be one of %s (in any case), got %r"
                         % (what, SIDES, value))
    return lowered


def reflection_required(part_side, connector_side):
    """Does the part have to be mirrored to land on this wrist?

    True exactly when the part is the other hand. hand4-a is a RIGHT
    hand, so it is reflected onto the left wrist and NOT onto the right.
    """
    return (normalise_side(part_side, "part side")
            != normalise_side(connector_side, "connector side"))


def correction_band_m(correction, connector, correction_connector):
    """How far past the seam the approved wrist correction edited.

    `correction` is a `af-wrist-correction/1` record;
    `correction_connector` is the connector IT names, loaded by the
    caller; `connector` is the one this run is measuring against. The
    two connectors must be the same object by digest, or the band is a
    measurement of the other wrist and excluding it here would hide a
    real placement error.
    """
    if correction.get("schema") != "af-wrist-correction/1":
        raise ValueError(
            "a placement exclusion may only be taken from an "
            "af-wrist-correction/1 record, got schema %r"
            % (correction.get("schema"),))
    mine = connector.get("content_digest")
    theirs = correction_connector.get("content_digest")
    if not mine or mine != theirs:
        raise ValueError(
            "the correction was applied against connector %s and this run "
            "measures against %s; a band read off one wrist is not a band "
            "on the other" % (theirs, mine))
    params = correction.get("parameters") or {}
    end_mm = params.get("end_mm")
    if not isinstance(end_mm, (int, float)) or isinstance(end_mm, bool):
        raise ValueError("the correction records no numeric parameters."
                         "end_mm, so the band it edited is unknown; got %r"
                         % (end_mm,))
    if end_mm <= 0.0:
        raise ValueError("parameters.end_mm must be a positive distance "
                         "from the seam, got %r" % (end_mm,))
    return float(end_mm) / 1000.0


def excluded_station_m(collar_m, margin_m, correction_end_m=None):
    """The station past which the part is the part, and nothing edited it.

    The collar is what the assembler re-lofted. The correction band is
    what Gary's approved widening moved. The probe has to clear BOTH,
    so it clears the further of the two and then the margin.
    """
    if collar_m < 0.0 or margin_m < 0.0:
        raise ValueError("a station exclusion cannot be negative "
                         "(collar %r, margin %r)" % (collar_m, margin_m))
    edited = float(collar_m)
    if correction_end_m is not None:
        if correction_end_m < 0.0:
            raise ValueError("a correction band cannot be negative, got %r"
                             % (correction_end_m,))
        edited = max(edited, float(correction_end_m))
    return edited + float(margin_m)
