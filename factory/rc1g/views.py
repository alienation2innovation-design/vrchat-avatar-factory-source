"""AF-RC1G FROZEN VIEW REGISTRY — where each reference view lives.

Every worker addresses reference pixels through this registry. If the
landmark worker and the silhouette worker used different crops,
nothing they produced would line up, so the crop rectangles are frozen
by the Avatar Lead rather than owned by any lane.

The crops are validated, not guessed: each was checked to contain the
whole head with no lateral clipping. They are deliberately open at the
BOTTOM, because where the head ends and the neck begins is a
measurement the silhouette lane makes, not a number the Lead should
pre-decide by choosing a crop.

WHAT THE RECONNAISSANCE FOUND

The Lead ran a segmentation probe over the sheet before freezing this,
to establish that the lanes are feasible at all. Those findings are
recorded in `RECON` below as INPUT EVIDENCE. They are a starting
point that each worker must verify against its own output — not
answers to be trusted. In particular one of them is a trap worth
knowing about in advance:

    the eyes, the tiara gems and the smoke are ALL saturated green and
    are NOT separable by colour.

Any lane that thresholds "green" to find eyes will also find the
forehead jewel and the smoke plume. They have to be told apart by
position, symmetry and being inside the head — not by hue.
"""

from __future__ import annotations

from pathlib import Path

from factory.rc1.contracts import RC1Error, ViewRole
from factory.rc1g.contracts import VIEW_ROLE, ViewId, crop

VIEW_REGISTRY_VERSION = "rc1g-view-registry-0.1.0"

#: The tracked PRIMARY concept sheet. `assets/` is NEVER_OWNABLE: this
#: is read-only provenance and no lane may write to it.
SHEET_RELATIVE = ("assets/reference/lord-beeruz/"
                  "ChatGPT Image Aug 25, 2026, 09_58_36 PM.png")
SHEET_SHA256 = ("a3fe17f08a18e0435b25213ff3daea7a81093d00"
                "acb8f43e66d8055406add27d")
SHEET_SIZE = (1448, 1086)

REPO_ROOT = Path(__file__).resolve().parents[2]


def sheet_path() -> Path:
    return REPO_ROOT / SHEET_RELATIVE


#: view -> its crop of the sheet, plus what the view actually shows.
VIEWS: dict = {
    ViewId.SHEET_FRONT: {
        "crop": crop(88, 118, 258, 300),
        "what": "turnaround figure 1, frontal. Small (head ~140 px "
                "wide) but the cleanest true frontal.",
        "shows_both_sides": True,
        "occluders": ["gold ear hoops on both ears", "forehead tiara",
                      "gold collar at the neck line"],
    },
    ViewId.SHEET_CLOSEUP: {
        "crop": crop(1020, 20, 1445, 480),
        "what": "HEAD & SHOULDER CLOSE-UP, near-frontal with a slight "
                "turn. By far the highest resolution (head ~370 px "
                "wide) and therefore the primary landmark source. It "
                "is NOT the same camera as SHEET_FRONT and must never "
                "be assumed to be.",
        "shows_both_sides": True,
        "occluders": ["large gold ear hoops both sides",
                      "forehead tiara and gem",
                      "a lit joint crossing the character's right "
                      "muzzle and mouth corner",
                      "a green smoke plume over the viewer's right",
                      "gold collar and necklace"],
    },
    ViewId.SHEET_THREE_QUARTER: {
        "crop": crop(775, 112, 985, 300),
        "what": "turnaround figure 4, three-quarter with the head "
                "turned toward the viewer's left. Only the "
                "character's RIGHT eye reads clearly; the far eye is "
                "largely lost.",
        "shows_both_sides": False,
        "occluders": ["gold ear hoops", "forehead tiara",
                      "collar"],
    },
    ViewId.SHEET_PROFILE: {
        "crop": crop(330, 118, 500, 300),
        "what": "turnaround figure 2, the character's LEFT profile, "
                "facing the viewer's right. The ONLY view that shows "
                "chin projection and front-to-back skull depth, which "
                "makes it the deciding evidence for the "
                "rear_front_ratio question.",
        "shows_both_sides": False,
        "occluders": ["a stack of gold ear hoops over the ear and "
                      "cheek", "collar"],
    },
}

#: Turnaround figure 3 is the BACK view. It carries no facial
#: landmark and is recorded here so its absence is a decision rather
#: than an oversight.
NOT_USED = {
    "turnaround_back": "the back view shows no facial landmark; "
                       "cranial rear extent is better read from "
                       "SHEET_PROFILE, which has a measurable "
                       "silhouette rather than a foreshortened one",
}


def view_crop(view: ViewId) -> dict:
    return VIEWS[ViewId(view)]["crop"]


def view_role(view: ViewId) -> ViewRole:
    return VIEW_ROLE[ViewId(view)]


def shows_both_sides(view: ViewId) -> bool:
    return VIEWS[ViewId(view)]["shows_both_sides"]


# ---------------------------------------------------------------------
# Reconnaissance — evidence to verify, not answers to trust
# ---------------------------------------------------------------------

RECON: dict = {
    "status": "INPUT EVIDENCE. Measured by the Avatar Lead before "
              "freezing this interface, to establish the lanes are "
              "feasible. Each worker must re-derive and verify these "
              "in its own module; nothing downstream may cite this "
              "dict as a measurement.",
    "backdrop": {
        "finding": "the sheet's backdrop is very dark and uniform: "
                   "median channel-max luma about 0.07, and a "
                   "threshold at 0.12 separates subject from backdrop "
                   "cleanly across all four views.",
        "caveat": "the head+shoulders continues past the bottom of "
                  "every turnaround crop, so a subject mask is not a "
                  "HEAD mask until the neck is cut.",
    },
    "materials": {
        "skin": "purple: blue and red both above green.",
        "gold": "red > green > blue and bright; 3-5% of each view.",
        "green": "eyes, tiara gems, necklace pendant and smoke are "
                 "ALL saturated green.",
    },
    "the_green_trap": {
        "finding": "eyes, gems and smoke are NOT separable by colour. "
                   "Measured mean channel differences: eye g-r +0.06 "
                   "to +0.10, tiara gem g-r +0.17, smoke g-r +0.13. "
                   "A 'find the green' threshold returns all three.",
        "consequence": "the eyes must be identified by POSITION and "
                       "SYMMETRY inside the head — e.g. the largest "
                       "mirror-symmetric pair of green blobs — never "
                       "by hue alone. The smoke is largely outside "
                       "the head body, so a largest-component step "
                       "removes most of it; the gems are not, and sit "
                       "near the midline.",
    },
    "measured_head_extents_in_sheet_pixels": {
        "sheet_front": {"x": [102, 241], "y": [128, ">=299 (runs "
                                                "past the crop)"]},
        "sheet_profile": {"x": [364, 476], "y": [128, ">=299"]},
        "sheet_three_quarter": {"x": [819, 947], "y": [120, ">=299"]},
        "sheet_closeup": {"x": [1043, 1415], "y": [30, 440]},
    },
    "occlusion_severity": {
        "sheet_closeup": "the joint crosses the character's RIGHT "
                         "mouth corner and lower muzzle. Landmarks "
                         "there are PARTIAL or OCCLUDED, and the "
                         "silhouette lane must exclude the joint and "
                         "the smoke rather than treat them as jaw.",
        "sheet_profile": "a stack of ear hoops overlaps the cheek and "
                         "the ear's own outline; excluding them is "
                         "the difference between measuring an ear and "
                         "measuring an earring.",
    },
}


def verify_sheet() -> dict:
    """Confirm the sheet is present and unmodified.

    Every lane should call this before reading a pixel: a campaign
    that starts against one image and finishes against another has
    measured nothing.
    """
    from factory.rc1.contracts import file_digest
    from factory.rc1.pngio import read_png_info

    path = sheet_path()
    if not path.exists():
        raise RC1Error(f"the PRIMARY concept sheet is missing at "
                       f"{path}")
    actual = file_digest(path)
    if actual != SHEET_SHA256:
        raise RC1Error(
            f"the PRIMARY concept sheet has changed: expected "
            f"{SHEET_SHA256}, found {actual}. Every AF-RC1G "
            f"measurement is bound to those bytes.")
    info = read_png_info(path)
    if (info["width"], info["height"]) != SHEET_SIZE:
        raise RC1Error(
            f"sheet is {info['width']}x{info['height']}, expected "
            f"{SHEET_SIZE}")
    return {"path": SHEET_RELATIVE, "sha256": actual,
            "size": [info["width"], info["height"]]}
