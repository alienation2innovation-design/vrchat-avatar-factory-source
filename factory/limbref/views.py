"""AF-R14 LIMB VIEW REGISTRY — where the limb reference actually is.

Every crop here was DERIVED, not eyeballed. The method, which
`tests/unit/limbref/test_views.py` re-runs against the committed sheet
bytes:

  1. `docs/r10/ZYVRAX-ARM-ANATOMY-SPEC.md` section 2 fixes the front
     turnaround's datum: sole y=836, crown y=184, stature 652 px,
     2.67083 mm/px. Section 3 gives every arm landmark as a fraction
     of stature, so each one is a REPRODUCIBLE SHEET ROW:

         y = 836 - fraction * 652

     acromion 297, shoulder joint 337, mid-humerus armband 378,
     elbow 418, flexor belly 436, wrist 516, MCP 562, fingertip 599.

     Independently confirmed: section 3b's least-squares deltoid
     circle sits at (114.64, 337.44) px, and 337.44 is the joint row
     this formula produces. The datum and the circle fit agree.

  2. The limb band is therefore y in [285, 615) — acromion to
     fingertip with a 12 px margin at each end.

  3. In that band the four turnaround figures are SEPARATED BY EMPTY
     BACKDROP. Measured at luminance > 0.12: columns 300-319, 497-513
     and 760-769 contain zero subject pixels between y=285 and y=615.
     So a limb crop cannot pick up the neighbouring figure, and that
     is asserted rather than assumed — the profile figure's tail and
     cloak DO cross those columns lower down, outside the band.

  4. Each crop was then widened until the limb's LATERAL contour has
     backdrop beside it. The MEDIAL edge is deliberately allowed to
     run into the torso: on this sheet the medial arm contour is
     occluded by the vest in every view, which is the honest limit
     `docs/r10` section 3b already recorded.

WHAT THE CROPS TURNED OUT TO SHOW

Two of them answer a question that has been open in this repository
since the head lanes froze their registry:

  * `SHEET_CLOSEUP_SHOULDER` — the panel is captioned "HEAD & SHOULDER
    CLOSE-UP" and it contains NO SHOULDER ANATOMY AT ALL. Below the
    jaw there is a gold collar, a bead necklace, a pendant and a heavy
    draped robe over both shoulders. No acromion, no deltoid, no
    trapezius contour, not one pixel of shoulder skin. The caption is
    not evidence. It is pinned RESTRICTED_DIAGNOSTIC.

  * `SHEET_BACK_ARM_L` / `SHEET_BACK_ARM_R` — the turnaround BACK
    figure is recorded in `rc1g.views.NOT_USED` as carrying no facial
    landmark, which is true and was the right call for a head lane.
    Below the neck it is the ONLY view that shows the posterior arm.
    Triceps, the posterior deltoid head and the forearm extensor face
    exist nowhere else on the sheet. `docs/r11`'s TRICEPS row calls
    the reference SILENT and its FOREARM EXTENSOR row calls it SILENT
    too; both were read off front and profile views only. The sheet
    was never silent — nothing had opened the back view.

    Cross-check that the back figure shares the front's scale: the
    bideltoid span at the joint row y=337 measures 196 px on the front
    figure (541..738 -> 197 px on the back figure). Agreement 1 px,
    which is inside the +/-2 px `docs/r10` section 11 claims for the
    stature datum.
"""

from __future__ import annotations

from factory.rc1.contracts import ViewRole
from factory.rc1g.contracts import crop
from factory.rc1g.views import (
    SHEET_RELATIVE,
    SHEET_SHA256,
    SHEET_SIZE,
    sheet_path,
    verify_sheet,
)
from factory.limbref.contracts import (
    LIMB_VIEW_ROLE,
    LimbRegion,
    LimbViewError,
    LimbViewId,
    Side,
)

LIMB_VIEW_REGISTRY_VERSION = "af-limbref-view-registry-0.1.0"

__all__ = [
    "LIMB_VIEW_REGISTRY_VERSION", "SHEET_RELATIVE", "SHEET_SHA256",
    "SHEET_SIZE", "sheet_path", "verify_sheet", "LIMB_VIEWS",
    "SHEET_DATUM", "ANATOMICAL_ROWS", "LIMB_BAND",
    "FIGURE_SEPARATION_COLUMNS", "limb_view_crop", "limb_view_role",
    "limb_view_side",
]

# ---------------------------------------------------------------------
# The datum every crop is derived from
# ---------------------------------------------------------------------

#: `docs/r10/ZYVRAX-ARM-ANATOMY-SPEC.md` section 2, on the FRONT
#: turnaround figure. Reproduced here because the crops are arithmetic
#: on it, not because this package re-measured it.
SHEET_DATUM: dict = {
    "figure": "turnaround figure 1, front orthographic",
    "sole_y": 836,
    "crown_y": 184,
    "stature_px": 652,
    "mm_per_px": 2.67083,
    "stature_mm": 1741.38,
    "stature_source": "contracts/anatomy/lord-zyvrax.json#/stature "
                      "(crown, ears excluded) — a RIG quantity, which "
                      "is why every millimetre derived through this "
                      "scale is DERIVED and not REFERENCE_PIXEL",
    "cited_from": "docs/r10/ZYVRAX-ARM-ANATOMY-SPEC.md section 2",
}

#: fraction of stature above the sole -> the sheet row it lands on.
#: These are the rows a limb crop must contain to be usable at all.
ANATOMICAL_ROWS: dict = {
    "acromion": (0.8267, 297),
    "shoulder_joint": (0.7647, 337),
    "mid_humerus_band": (0.7025, 378),
    "elbow": (0.6411, 418),
    "flexor_belly": (0.6135, 436),
    "wrist": (0.4908, 516),
    "mcp": (0.4202, 562),
    "fingertip": (0.3635, 599),
}

#: acromion..fingertip with a 12 px margin at each end.
LIMB_BAND: tuple[int, int] = (285, 615)

#: Column ranges measured EMPTY of subject in `LIMB_BAND`, which is
#: what makes a per-figure limb crop safe. Asserted by the tests.
FIGURE_SEPARATION_COLUMNS: tuple[tuple[int, int], ...] = (
    (300, 320), (497, 514), (760, 770),
)

#: Measured figure midlines at the joint row, used to make the two
#: arms of a figure symmetric crops so their contours are directly
#: comparable. front: surfaces 75 and 271 -> 173. back: 541 and 738
#: -> 639.5.
FIGURE_MIDLINE_X: dict = {"front": 173.0, "back": 639.5}


# ---------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------

#: view -> crop, what it shows, and — the field the head registry did
#: not need — `cannot_supply`, the quantities a reader might expect
#: from this view and will not get. An occluder list says what is in
#: the way; `cannot_supply` says what that costs.
LIMB_VIEWS: dict = {
    LimbViewId.SHEET_FRONT_ARM_R: {
        "crop": crop(40, 285, 126, 615),
        "figure": "turnaround figure 1, front orthographic",
        "side": Side.RIGHT,
        "what": "the character's RIGHT arm, acromion to fingertip. "
                "Viewer-LEFT of the figure. The cleanest limb view on "
                "the sheet: pure backdrop beside the lateral contour "
                "for the whole band, and the arm docs/r10 section 3b "
                "circle-fitted (centre 114.64, 337.44 px, r 40.21 px, "
                "rms 0.62 px) — which lies inside this crop.",
        "occluders": [
            "gold armband across the mid-humerus, occluding stations "
            "s 0.15-0.30",
            "wide gold-and-enamel wrist cuff, occluding stations "
            "s 0.75-1.00 including the anatomical wrist itself",
            "the vest, which covers the entire MEDIAL arm contour and "
            "the axilla",
            "gold digit rings at the MCP row and mid-phalanx",
        ],
        "supplies": [
            LimbRegion.DELTOID, LimbRegion.UPPER_ARM, LimbRegion.ELBOW,
            LimbRegion.FOREARM, LimbRegion.SHOULDER,
        ],
        "cannot_supply": {
            "axilla": "the vest covers it completely",
            "wrist": "the cuff covers the narrowest point of the limb; "
                     "docs/r10 section 11 records the 36.5 mm wrist as "
                     "taken from the cuff's narrowest span less its "
                     "thickness, which is a measurement OF A "
                     "BRACELET corrected by an assumption",
            "triceps": "a frontal projection shows no posterior mass",
            "palm": "the hand is seen edge-on and dorsally; the "
                    "palmar surface, its arch and its depth are not "
                    "in this view",
            "digit_segments": "at 2.67083 mm/px a 104.6 mm digit is "
                              "39 px and one phalanx about 13 px; "
                              "segment ratios are below this view's "
                              "resolution",
        },
    },
    LimbViewId.SHEET_FRONT_ARM_L: {
        "crop": crop(220, 285, 306, 615),
        "figure": "turnaround figure 1, front orthographic",
        "side": Side.LEFT,
        "what": "the character's LEFT arm, the mirror pair of "
                "SHEET_FRONT_ARM_R. Viewer-RIGHT of the figure. The "
                "crop is the exact reflection of the right arm's "
                "about the measured figure midline x=173.0, so the "
                "two contours are directly comparable.",
        "occluders": [
            "gold armband across the mid-humerus",
            "wide gold-and-enamel wrist cuff",
            "the vest, covering the medial contour and the axilla",
            "gold digit rings",
        ],
        "supplies": [
            LimbRegion.DELTOID, LimbRegion.UPPER_ARM, LimbRegion.ELBOW,
            LimbRegion.FOREARM, LimbRegion.SHOULDER,
        ],
        "cannot_supply": {
            "axilla": "the vest covers it completely",
            "wrist": "the cuff covers it",
            "triceps": "a frontal projection shows no posterior mass",
            "palm": "dorsal aspect only",
            "digit_segments": "below the view's resolution",
        },
    },
    LimbViewId.SHEET_BACK_ARM_R: {
        "crop": crop(678, 285, 769, 615),
        "figure": "turnaround figure 3, BACK",
        "side": Side.RIGHT,
        "what": "the character's RIGHT arm from behind. In a back "
                "view the character's right is on the VIEWER'S RIGHT "
                "— the opposite of the front — which is why "
                "`limb_viewer_side_of` exists. Together with "
                "SHEET_BACK_ARM_L this is the ONLY posterior limb "
                "evidence on the sheet.",
        "occluders": [
            "gold armband across the mid-humerus",
            "wrist cuff",
            "the vest's shoulder strap, crossing the upper "
            "trapezius/posterior deltoid junction",
            "gold digit rings",
        ],
        "supplies": [
            LimbRegion.DELTOID, LimbRegion.UPPER_ARM, LimbRegion.ELBOW,
            LimbRegion.FOREARM, LimbRegion.SHOULDER,
        ],
        "cannot_supply": {
            "axilla": "hidden behind the arm at this hang angle",
            "wrist": "the cuff covers it",
            "palm": "the dorsum faces the viewer; the palm does not",
            "digit_segments": "below the view's resolution",
            "depth": "a back view is a coronal projection like the "
                     "front; it adds a FACE, not a DEPTH",
        },
    },
    LimbViewId.SHEET_BACK_ARM_L: {
        "crop": crop(510, 285, 601, 615),
        "figure": "turnaround figure 3, BACK",
        "side": Side.LEFT,
        "what": "the character's LEFT arm from behind, on the "
                "VIEWER'S LEFT. The reflection of SHEET_BACK_ARM_R "
                "about the measured back-figure midline x=639.5.",
        "occluders": [
            "gold armband across the mid-humerus",
            "wrist cuff",
            "the vest's shoulder strap",
            "gold digit rings",
        ],
        "supplies": [
            LimbRegion.DELTOID, LimbRegion.UPPER_ARM, LimbRegion.ELBOW,
            LimbRegion.FOREARM, LimbRegion.SHOULDER,
        ],
        "cannot_supply": {
            "axilla": "hidden behind the arm",
            "wrist": "the cuff covers it",
            "palm": "dorsal aspect only",
            "digit_segments": "below the view's resolution",
            "depth": "a coronal projection, like the front",
        },
    },
    LimbViewId.SHEET_PROFILE_ARM_L: {
        "crop": crop(320, 285, 460, 615),
        "figure": "turnaround figure 2, the character's LEFT profile",
        "side": Side.LEFT,
        "what": "the near (character's LEFT) arm seen from the side. "
                "The character faces the viewer's right, so the side "
                "presented is the character's LEFT. The ONLY view "
                "carrying arm DEPTH: anterior-versus-posterior "
                "contour, elbow projection, and whether the flexor "
                "mass is proximal.",
        "occluders": [
            "gold armband across the mid-humerus",
            "wrist cuff",
            "the skirt and sash, which the hand hangs in front of",
            "the far arm is entirely occluded by the torso",
        ],
        "supplies": [
            LimbRegion.DELTOID, LimbRegion.UPPER_ARM, LimbRegion.ELBOW,
            LimbRegion.FOREARM,
        ],
        "cannot_supply": {
            "lateral_width": "an x span in a profile is a DEPTH, not "
                             "a width — the trap rc1g.pixel_targets "
                             "names in its module docstring",
            "wrist": "the cuff covers it",
            "axilla": "behind the arm and inside the vest",
            "right_side": "the far arm is not visible at all",
            "digit_segments": "below the view's resolution",
        },
    },
    LimbViewId.SHEET_WRIST_HAND: {
        "crop": crop(950, 877, 1058, 1060),
        "figure": "DETAIL CALLOUTS strip, WRIST & HAND panel",
        "side": None,
        "what": "the sheet's one dedicated hand reference, and the "
                "highest-magnification hand image that exists: about "
                "2.2x the front turnaround. A DORSAL view of one "
                "hand. Panel bounds measured from the callout strip's "
                "own frame lines (vertical frame at x=943/944 and "
                "949/950 on the left, 1058/1059 and 1064/1065 on the "
                "right; horizontal at y=876/877 and y=1060/1061).",
        "occluders": [
            "a wide gold-and-enamel cuff covering the ENTIRE wrist",
            "a second banded cuff proximal to it",
            "gold rings at the digit roots",
            "the panel's own bottom frame, which CROPS THE DIGITS",
        ],
        "supplies": [LimbRegion.PALM],
        "cannot_supply": {
            "wrist": "the cuff covers the whole wrist. The sheet's "
                     "one dedicated wrist reference does not show a "
                     "wrist.",
            "digit_length": "the panel frame cuts the digits off "
                            "below the proximal phalanges; no "
                            "fingertip is in frame",
            "thumb": "the thumb is not in the panel at all",
            "palmar_surface": "a dorsal view. The palm arch and palm "
                              "depth are on the other side of the "
                              "hand and appear in no view on this "
                              "sheet.",
            "scale": "a callout has no scale datum of its own and no "
                     "shared landmark with the turnaround figures; "
                     "nothing converts a pixel here to a millimetre",
        },
        "what_it_does_supply": [
            "the dorsum carries extensor tendons running proximally "
            "from the knuckles — the shape requirement docs/r10 "
            "section 5.4 states, drawn",
            "an MCP knuckle row that is a visible convex ridge AT "
            "REST, per digit",
            "digit root separation and the height of the inter-digit "
            "web relative to the MCP row",
            "hand breadth as a fraction of the cuff's own width",
        ],
    },
    LimbViewId.SHEET_CLOSEUP_SHOULDER: {
        "crop": crop(1020, 330, 1445, 462),
        "figure": "HEAD & SHOULDER CLOSE-UP panel, lower half",
        "side": None,
        "what": "TAKEN SO THAT WHAT IT SUPPLIES IS A MEASUREMENT "
                "RATHER THAN AN ASSUMPTION. The panel is captioned "
                "'HEAD & SHOULDER CLOSE-UP' and contains no shoulder "
                "anatomy whatsoever: below the jaw there is a gold "
                "collar, a bead necklace, a leaf pendant and a heavy "
                "draped robe over both shoulders. No acromion, no "
                "deltoid, no trapezius contour, no shoulder skin. "
                "The caption is not evidence.",
        "occluders": [
            "gold collar",
            "bead necklace and leaf pendant",
            "the draped robe, covering both shoulders entirely",
            "the lit joint and its smoke plume across the upper right",
        ],
        "supplies": [],
        "cannot_supply": {
            "shoulder": "there is no shoulder skin in the panel",
            "deltoid": "covered by the robe",
            "everything_else": "the panel ends at the chest",
        },
        "what_it_does_supply": [
            "the extent of the collar/robe occluder at the highest "
            "resolution on the sheet, which is what a shoulder "
            "silhouette measured anywhere else must exclude",
        ],
    },
    LimbViewId.SHEET_TQ_ARM: {
        "crop": crop(768, 285, 990, 615),
        "figure": "turnaround figure 4, three-quarter",
        "side": None,
        "what": "both arms at an uncalibrated yaw. Reported in full, "
                "never authoritative — see "
                "contracts.TQ_RESTRICTION_REASON.",
        "occluders": [
            "gold armbands", "wrist cuffs", "the vest",
            "the near arm partially occludes the far one",
        ],
        "supplies": [],
        "cannot_supply": {
            "any_length": "both arms are foreshortened by an unknown "
                          "and unequal amount at this yaw",
        },
    },
}


def limb_view_crop(view: LimbViewId) -> dict:
    try:
        return LIMB_VIEWS[LimbViewId(view)]["crop"]
    except KeyError:
        raise LimbViewError(f"{view!r} is not a registered limb view") \
            from None


def limb_view_role(view: LimbViewId) -> ViewRole:
    return LIMB_VIEW_ROLE[LimbViewId(view)]


def limb_view_side(view: LimbViewId):
    return LIMB_VIEWS[LimbViewId(view)]["side"]


#: Turnaround figure 3 is the back view. `rc1g.views.NOT_USED` retired
#: it for the head. Recorded here so that its RE-ADMISSION below the
#: neck is a decision with a reason attached, and so nobody reads the
#: head's retirement as a statement about the whole sheet.
REINSTATED_FROM_RC1G_NOT_USED: dict = {
    "turnaround_back": {
        "rc1g_said": "the back view shows no facial landmark; cranial "
                     "rear extent is better read from SHEET_PROFILE",
        "still_true": "yes, for the head. Nothing here disputes it.",
        "why_limbs_reinstate_it": "it is the only view on the sheet "
                                  "that shows the posterior arm. "
                                  "Triceps, posterior deltoid and the "
                                  "forearm extensor face are visible "
                                  "in no other figure, and "
                                  "docs/r11's SILENT verdict on both "
                                  "was reached without opening it.",
        "scale_cross_check": "bideltoid at the joint row y=337 "
                             "measures 196 px on the front figure and "
                             "197 px on the back figure; 1 px, inside "
                             "the +/-2 px docs/r10 section 11 claims "
                             "for the datum",
    },
}
