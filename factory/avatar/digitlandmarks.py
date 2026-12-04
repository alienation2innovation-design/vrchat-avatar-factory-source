"""The Lord Zyvrax DIGIT LANDMARK contract -- vocabulary, methods, loader.

WHY THIS EXISTS. `contracts/pipeline/lord-zyvrax-limb.json`'s
`rig_landmarks` node carries the stop criterion *"a digit landmark is
absent: STOP before the hand stages"*, and lists
`limb_landmark_contract.sha256` among its `identity_inputs`. No such
contract has ever existed. `palm`, `thumb`, `fingers`, `limb_topology`
and the `joint_zone_loops` gate all sit behind that stop. This module
and `contracts/landmarks/lord-zyvrax-digits.json` are the artefact the
node names, so a later lease-holder has something to measure AGAINST
rather than something to invent.

MODELLED ON `factory/rc1g/contracts.py`, DELIBERATELY. That module gave
the head's landmarks a closed vocabulary, an enforced id grammar, a
mandatory `method` per point, and an overlay that makes a reader able
to check the placement instead of trusting it. The limbs never got any
of that. This is the same mechanism pointed at the hand -- not a second
one. `Side`, the id-grammar shape, the "a method is always stated"
refusal and the overlay obligation are all taken from there; the four
digits come from `factory.limbref.contracts.DIGIT_REGIONS` rather than
being restated here.

WHAT IT DOES NOT DO. It authors no geometry, opens no Blender, and
measures nothing. Every number in the contract is quoted from a
committed artefact and carries the build it was measured on. A
landmark whose position cannot be defined without geometry that does
not exist yet is declared UNRESOLVED with a named blocker; it is never
given a plausible method to make the set look complete.

THE HEADLINE THE CONTRACT COMPUTES, rather than asserts:

    38 landmarks declared
     6 groundable today (the three finger tips, both sides)
     0 of those 6 satisfy their own precondition on any committed
       build

so the hand pipeline is blocked at the ROOT of the landmark graph, not
at its leaves. `unblocking_order()` returns that root-first.

THE CANON IS NOT A MEASUREMENT. `contracts/hands/lord-zyvrax.json`
fixes the canon at one opposable thumb plus three fingers, permanently.
`resolve_digit_count()` will not return it as an answer: it refuses
unless a caller supplies a number it measured and the subject it
measured on, because `MASTER_DIGIT_COUNT` reads 4 on the master and
3-or-2 on a build known to have four, and is therefore not validated.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from factory.limbref.contracts import DIGIT_REGIONS, LimbRegion
from factory.rc1.contracts import digest
from factory.rc1g.contracts import Side

SCHEMA = "af-digit-landmark-contract/1"
CONTRACT_VERSION = "1.0.0"
AVATAR_ID = "lord-zyvrax"

#: Where the generated artefact lives, relative to the repo root.
CONTRACT_PATH = "contracts/landmarks/lord-zyvrax-digits.json"


class DigitLandmarkError(RuntimeError):
    """A digit landmark contract violation."""


# ---------------------------------------------------------------------
# Id grammar
# ---------------------------------------------------------------------

#: Same shape as `rc1g.contracts._ID_RE`, minus the centreline. A hand
#: landmark is always on one hand: there is no midline point on a
#: digit, so admitting `.C` would only admit a typo.
_ID_RE = re.compile(r"^[a-z][a-z0-9_]{2,47}\.(L|R)$")

#: Anatomical sides -- the CHARACTER's own, matching `+X = character
#: left` as `blender_scripts/authoring/lb_rig/landmarks.py` uses it.
#: In a dorsal view of a hand held palm-away, the character's left hand
#: appears on the viewer's right.
SIDES: tuple[str, ...] = (Side.LEFT.value, Side.RIGHT.value)


def parse_id(landmark_id: str) -> tuple[str, Side]:
    """`"index_mcp.L"` -> `("index_mcp", Side.LEFT)`. Enforced."""
    if not isinstance(landmark_id, str) or not _ID_RE.match(landmark_id):
        raise DigitLandmarkError(
            f"{landmark_id!r} must be snake_case ending in .L or .R "
            f"(an ANATOMICAL side, the character's own). A hand "
            f"landmark has no centreline form")
    stem, side = landmark_id.rsplit(".", 1)
    return stem, Side(side)


def landmark_id(stem: str, side) -> str:
    side = Side(side)
    if side is Side.CENTRE:
        raise DigitLandmarkError(
            "a hand landmark is never centreline; .C names no point "
            "on a digit")
    out = f"{stem}.{side.value}"
    parse_id(out)
    return out


def mirror_of(lid: str) -> str:
    stem, side = parse_id(lid)
    return f"{stem}.{'R' if side is Side.LEFT else 'L'}"


# ---------------------------------------------------------------------
# The joint chains
# ---------------------------------------------------------------------
#
# THE THUMB HAS NO DIP. Unity gives a thumb three slots and a thumb has
# two phalanges, so `ThumbProximal` is the METACARPAL and the chain is
# CMC -> MCP -> IP -> tip (`contracts/hands/lord-zyvrax.json#/thumb`,
# and `contracts/hand-topology/lord-zyvrax.json#/features/thumb_base`).
#
# This matters for a port. The one per-digit landmark artefact in the
# repository -- `blender_scripts/builder/v2/data/production_base/
# landmarks.json`, 67 sets -- names the thumb's joints
# `thumb_mcp / thumb_pip / thumb_dip / thumb_tip`, i.e. it gives the
# thumb a finger's chain and a fourth joint it does not have. Copying
# those names across would mint an interphalangeal joint twice and lose
# the CMC, which is the ONE joint opposition happens at. The names
# below are the thumb's own.

FINGER_JOINTS: tuple[str, ...] = ("mcp", "pip", "dip", "tip")
THUMB_JOINTS: tuple[str, ...] = ("cmc", "mcp", "ip", "tip")

#: digit -> its joint chain, proximal to distal. Keys come from
#: `limbref.DIGIT_REGIONS`, which is asserted four-digit at its own
#: definition site, so the canon is stated once in this repository.
DIGIT_CHAINS: dict[str, tuple[str, ...]] = {
    region.value: (THUMB_JOINTS if region is LimbRegion.THUMB
                   else FINGER_JOINTS)
    for region in DIGIT_REGIONS
}

FINGERS: tuple[str, ...] = tuple(
    r.value for r in DIGIT_REGIONS if r is not LimbRegion.THUMB)

#: Hand-frame landmarks that are not on a digit but that every digit
#: METHOD below is expressed relative to. They are carried here because
#: a digit landmark set that cannot name its own origin is not usable.
FRAME_STEMS: tuple[str, ...] = ("wrist", "thenar", "web_thumb_index")


def _stems() -> tuple[str, ...]:
    out = []
    for digit, joints in DIGIT_CHAINS.items():
        out.extend(f"{digit}_{joint}" for joint in joints)
    out.extend(FRAME_STEMS)
    return tuple(out)


STEMS: tuple[str, ...] = _stems()

#: The whole namespace. An id outside it is a typo, not a new feature.
VOCABULARY: frozenset[str] = frozenset(
    f"{stem}.{side}" for stem in STEMS for side in SIDES)

#: Every digit joint the contract must carry. A set missing one of
#: these is refused: that absence IS the `rig_landmarks` stop
#: criterion, and a contract that could omit it would let the stage
#: pass while the hand stayed unbuildable.
REQUIRED_DIGIT_IDS: frozenset[str] = frozenset(
    f"{digit}_{joint}.{side}"
    for digit, joints in DIGIT_CHAINS.items()
    for joint in joints for side in SIDES)


# ---------------------------------------------------------------------
# Status vocabularies
# ---------------------------------------------------------------------

RESOLVED = "RESOLVED"
UNRESOLVED = "UNRESOLVED"
RESOLUTIONS = (RESOLVED, UNRESOLVED)

#: What it would take to put a NUMBER on a resolved landmark. Kept
#: separate from `resolution` on purpose: "the method is complete" and
#: "the surface exists to run it on" are different facts, and the
#: second is what orders the unblocking.
MEASURABLE_NOW = "MEASURABLE_NOW"
NEEDS_GEOMETRY_LEASE = "NEEDS_GEOMETRY_LEASE"
NEEDS_AUTHORED_GEOMETRY = "NEEDS_AUTHORED_GEOMETRY"
MEASUREMENT_CLASSES = (MEASURABLE_NOW, NEEDS_GEOMETRY_LEASE,
                       NEEDS_AUTHORED_GEOMETRY)

MET = "MET"
UNMET = "UNMET"
PRECONDITION_STATUSES = (MET, UNMET)

#: The three renders a hand landmark set must appear over, taken from
#: the head lane's `qa_face_landmarks.py` pattern by way of the hand
#: pipeline's H2 stage (dorsal + palmar + radial, both hands).
OVERLAY_VIEWS = ("hand_dorsal", "hand_palmar", "hand_radial")


# ---------------------------------------------------------------------
# The subject every measured precondition was read on
# ---------------------------------------------------------------------
#
# NOT the promoted master. Recorded in full because a verdict measured
# on the wrong subject is the failure that once put a headset on a
# package seven hours older than the fix it carried.

SHELL_EVIDENCE = "docs/r14/evidence/z-blender-1/p1_shell_current.json"
SHELL_SUBJECT = {
    "generation": "7fb2dbdbed07",
    "source_blend_recorded_in": f"{SHELL_EVIDENCE}#/source",
    "source_blend_not_repeated_here": "the .blend path names an "
        "avatar, and `factory/avatar/*.py` may not carry an "
        "avatar-specific string literal outside a docstring "
        "(tests/unit/avatar/test_avatar_manifest.py"
        "::test_nothing_avatar_specific_is_hardcoded_in_the_bridge). "
        "The evidence file records its own subject, so the citation "
        "is one hop and cannot drift from the numbers beside it.",
    "is_the_promoted_master": False,
    "promoted_master_at_authoring": "b8f1ac698a6b",
    "warning": "every precondition number below was read on "
               "7fb2dbdbed07. It is NOT the promoted master and it is "
               "not this campaign's candidate. Re-read them before "
               "any of them is allowed to clear a gate.",
    "probe_version_warning": "the committed records carry no "
                             "`present`, `palm_verts_selected`, "
                             "`rescued_dominance_control` or "
                             "`floor_sweep` key, so they were written "
                             "by an EARLIER `limb_shell_probe.measure` "
                             "than the one in this checkout. A re-run "
                             "will not be byte-comparable to them.",
}

#: `limb_shell_probe.digit_profile` sample count at the s = 1.00
#: station, per side, read out of SHELL_EVIDENCE. The tip landmark's
#: own precondition is measured against these.
TIP_SAMPLE_COUNTS = {
    "index": {"L": 6, "R": 2},
    "middle": {"L": 2, "R": 1},
    "little": {"L": 3, "R": 4},
}

#: The topology contract's MEASURABILITY floor for a fingertip:
#: ">= 8 shell vertices within +/-3.5 mm of the s = 1.00 station, per
#: digit per side". Quoted, not chosen here.
TIP_SAMPLE_FLOOR = 8

#: Shell vertices the thumb carries at every digit station PAST
#: s = 0.00, both sides, on all five committed builds. Zero.
THUMB_DISTAL_SAMPLE_COUNTS = {"L": 0, "R": 0}


# ---------------------------------------------------------------------
# Reusable blockers
# ---------------------------------------------------------------------

_MCP_BLOCK = (
    "no producer in this repository can find a knuckle. The only "
    "surface producer, `lb_rig/landmarks.py:173 digits()`, returns "
    "each digit's TUBE BASE -- the centroid of the plane-cut contour "
    "at whichever sweep fraction (0.45-0.95 of the hand axis, 34 "
    "steps) yields the most tubes persisting over two adjacent cuts. "
    "That fraction is chosen to separate digits, not to find a joint, "
    "so the point it returns sits in the webbing, not at the "
    "metacarpal head. AND THE RIG CANNOT CORROBORATE IT: "
    "`{side}{Digit}Proximal.head` was placed FROM that same tube base, "
    "so `limb_shell_probe`'s `index_little_mcp_spread_mm` (74.9426 mm "
    "Left / 74.9425 mm Right) re-measures the guess rather than "
    "checking it. Resolved by authoring the MCP crease loop that "
    "`contracts/hand-topology/lord-zyvrax.json#/features/mcp_topology` "
    "requires -- four convex dorsal knuckle heads with extensor "
    "gutters -- and naming that loop in the topology contract, so a "
    "centroid has a named ring to be the centroid OF."
)

_THUMB_BLOCK = (
    "THE THUMB SHELL IS NOT ON THE THUMB AXIS. On all five committed "
    "builds the thumb carries 47 (Left) / 64 (Right) shell vertices, "
    "of which 11 / 17 lie within +/-3.5 mm of the s = 0.00 station "
    "and NOT ONE lies at s = 0.20, 0.42, 0.58, 0.75, 0.92 or 1.00 of "
    "a declared 111.9999 mm chain. There is no surface out there to "
    "take a centroid of, so this landmark is not merely unmeasured, "
    "it has no subject. Resolved only by AUTHORING the thumb: "
    "`contracts/hand-topology/lord-zyvrax.json#/features/thumb_base` "
    "says so in as many words -- 'NEW GEOMETRY IS REQUIRED, not a "
    "re-weighting: a metacarpal crossing the palm cannot be skinned "
    "onto 47 vertices. A thenar column, a thumb web and palm surface "
    "have to exist.'"
)

_WRIST_BLOCK = (
    "the wrist crease is defined as the narrowest station of the whole "
    "limb (`hand-topology#/features/wrist_to_palm_seam`), and the same "
    "feature records the instrument constraint that defeats it: the "
    "wrist cuff jewellery sits PROUD of the anatomical wrist, so any "
    "station taken on the cuff outer edge measures an accessory. "
    "NOTHING IN THIS REPOSITORY SEGMENTS THE CUFF. The only committed "
    "producer, `lb_rig/g0_measure.py`, takes the 1st percentile of "
    "|x| over the whole unsegmented hand mask, cuff included. The "
    "9.4% Left/Right disagreement already recorded at that station "
    "(33.1467 vs 36.2618 mm half-extent, on a rig whose bones mirror "
    "to 1e-4 mm) is consistent with exactly that. Resolved by a "
    "material or region segmentation that separates cuff from skin."
)

_SOFT_TISSUE_BLOCK = (
    "the surface does not exist. `hand-topology#/features/thumb_base` "
    "requires a thenar column, a thumb web and palm surface to be "
    "AUTHORED before either can be found, and there is no digit-level "
    "or palm-level vertex-ownership attribute anywhere in the "
    "repository to bound the search with: `lb_retopo/common.py` "
    "REGIONS has fifteen ids and the hand is two of them "
    "(`hand_left`, `hand_right`), with no `palm`, no `thumb` and no "
    "per-digit id."
)


def _overlay(*views: str, must_show: str) -> dict:
    for view in views:
        if view not in OVERLAY_VIEWS:
            raise DigitLandmarkError(f"{view!r} is not an overlay view")
    return {"required": True, "views": list(views),
            "must_show": must_show,
            "pattern": "blender_scripts/authoring/qa_face_landmarks.py "
                       "-- a numbered marker per point and a legend "
                       "naming the landmark, its resolution and its "
                       "method, so placement can be CHECKED and not "
                       "merely trusted",
            "produced": False,
            "produced_why": "this lane holds no Blender lease; the "
                            "overlay is an obligation the measuring "
                            "lane discharges, recorded here so it "
                            "cannot be skipped silently"}


def _tip_precondition(digit: str) -> dict:
    return {
        "id": f"{digit}_tip_sample_count",
        "requires": ">= 8 shell vertices within +/-3.5 mm of the "
                    "s = 1.00 station, per digit per side",
        "kind": "min_count",
        "floor": TIP_SAMPLE_FLOOR,
        "measured": dict(TIP_SAMPLE_COUNTS[digit]),
        "source": "contracts/hand-topology/lord-zyvrax.json"
                  "#/features/fingertips -- a TOPOLOGY requirement, "
                  "not an instrument setting",
        "measured_from": SHELL_EVIDENCE,
        "measured_on": SHELL_SUBJECT["generation"],
        "why": "a tip centroid taken from one or two vertices is a "
               "vertex, not a landmark. The right Middle tip is ONE "
               "vertex and its 1.5032 mm radius is already recorded "
               "as CONFLICTED for that reason.",
    }


_THUMB_PRECONDITION = {
    "id": "thumb_shell_on_its_own_axis",
    "requires": ">= 1 shell vertex at any digit station past s = 0.00",
    "kind": "min_count",
    "floor": 1,
    "measured": dict(THUMB_DISTAL_SAMPLE_COUNTS),
    "source": "contracts/hand-topology/lord-zyvrax.json"
              "#/features/thumb_base"
              "#/numbers/thumb_shell_is_absent_from_its_own_axis",
    "measured_from": SHELL_EVIDENCE,
    "measured_on": SHELL_SUBJECT["generation"],
    "why": "identical on both sides of all five committed builds. "
           "Corroborated head-on by docs/REST-DIGIT-CLEARANCE.md, "
           "which measures thumb vertices 76.38-83.68 mm off the axis "
           "they are attributed to.",
}


# ---------------------------------------------------------------------
# The vocabulary, with a method per entry
# ---------------------------------------------------------------------


def _finger_specs(digit: str) -> dict:
    stations = ("contracts/hand-topology/lord-zyvrax.json"
                "#/features/{feature}/numbers/{key}")
    return {
        f"{digit}_mcp": {
            "region": digit,
            "digit": digit,
            "joint": "mcp",
            "means": "the metacarpophalangeal joint centre -- the "
                     "knuckle this finger bends at, and the head of "
                     f"{digit.capitalize()}Proximal",
            "method": "centroid of the MCP crease edge loop named by "
                      "the hand topology contract, taken on the "
                      "authored knuckle head rather than on a "
                      "separation cut.",
            "resolution": UNRESOLVED,
            "blocked_by": _MCP_BLOCK,
            "measurement": NEEDS_AUTHORED_GEOMETRY,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": f"sides.{{side}}.hand.digits."
                         f"{digit.capitalize()}.stations[s=0.0]",
                "insufficient_why": "the s = 0.00 station is the head "
                                    "of a bone that was placed from "
                                    "the tube base; reading it back "
                                    "confirms the arithmetic, not the "
                                    "anatomy",
            },
            "preconditions": [],
            "derived_from": [],
            "render_overlay": _overlay(
                "hand_dorsal", "hand_palmar",
                must_show="the knuckle head, its convexity above the "
                          "inter-knuckle valley, and the marker's "
                          "offset from the webbing cut the current "
                          "producer would have returned"),
            "unblocks": ["rig_landmarks", "palm", "fingers",
                         "limb_topology", "joint_zone_loops"],
        },
        f"{digit}_pip": {
            "region": digit,
            "digit": digit,
            "joint": "pip",
            "means": "the proximal interphalangeal joint centre",
            "method": "a CONSTRUCTION, not an observation: the point "
                      "at s = 0.42001 of the digit's own length along "
                      "the MCP->tip axis. The fraction is a LOCK in "
                      "the topology contract, derived from this "
                      "hand's own template ratios "
                      "(1 : 0.7857 : 0.5952 normalised), and it is "
                      "what `limb_shell_probe.DIGIT_STATIONS` already "
                      "samples at 0.42.",
            "resolution": RESOLVED,
            "blocked_by": None,
            "measurement": NEEDS_GEOMETRY_LEASE,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": f"sides.{{side}}.hand.digits."
                         f"{digit.capitalize()}.stations[s=0.42]",
            },
            "preconditions": [],
            "derived_from": [f"{digit}_mcp", f"{digit}_tip"],
            "station_s": 0.42001,
            "station_source": stations.format(feature="pip_topology",
                                              key="pip_station_s"),
            "do_not_port": {
                "what": "blender_scripts/builder/v2/skeleton_fit.py "
                        "FINGER_PIP_FRACTION = 0.493",
                "why": "same parameterisation (0 at MCP, 1 at tip), "
                       "different number, different character. 0.493 "
                       "is calibrated on the v2 production-base body; "
                       "0.42001 is derived from THIS hand's template "
                       "ratios. Porting the v2 engine wholesale would "
                       "move every finger's PIP 7.3 percentage points "
                       "distal and silently un-align "
                       "`DIGIT_STATIONS`, which the topology contract "
                       "states must stay joint-aligned or it stops "
                       "measuring the joints.",
                "resolve": "Lead. Two live fractions for one joint on "
                           "two characters is not a conflict to "
                           "average; it is a reason the port must "
                           "carry the fraction, not inherit it.",
            },
            "render_overlay": _overlay(
                "hand_dorsal", "hand_radial",
                must_show="the constructed station on the digit axis "
                          "beside the surface crease, so the reader "
                          "can see whether the construction lands on "
                          "the joint or merely near it"),
            "unblocks": ["fingers", "limb_topology", "joint_zone_loops"],
        },
        f"{digit}_dip": {
            "region": digit,
            "digit": digit,
            "joint": "dip",
            "means": "the distal interphalangeal joint centre",
            "method": "a CONSTRUCTION: the point at s = 0.75001 of "
                      "the digit's own length along the MCP->tip "
                      "axis, from the same locked segment fractions "
                      "as PIP (0.42001 + 0.33000). "
                      "`DIGIT_STATIONS` samples 0.75.",
            "resolution": RESOLVED,
            "blocked_by": None,
            "measurement": NEEDS_GEOMETRY_LEASE,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": f"sides.{{side}}.hand.digits."
                         f"{digit.capitalize()}.stations[s=0.75]",
            },
            "preconditions": [],
            "derived_from": [f"{digit}_mcp", f"{digit}_tip"],
            "station_s": 0.75001,
            "station_source": stations.format(feature="dip_topology",
                                              key="dip_station_s"),
            "do_not_port": {
                "what": "blender_scripts/builder/v2/skeleton_fit.py "
                        "FINGER_DIP_FRACTION = 0.803",
                "why": "5.3 percentage points distal of this hand's "
                       "locked 0.75001, for the same reason PIP "
                       "differs.",
                "resolve": "Lead, with PIP; they are one decision.",
            },
            "render_overlay": _overlay(
                "hand_dorsal", "hand_radial",
                must_show="the constructed station beside the surface "
                          "crease"),
            "unblocks": ["fingers", "limb_topology", "joint_zone_loops"],
        },
        f"{digit}_tip": {
            "region": digit,
            "digit": digit,
            "joint": "tip",
            "means": "the distal extremity of the digit -- the "
                     "claw-like point the character requires, not a "
                     "rounded pad",
            "method": "project the digit's own shell vertices onto "
                      "the digit axis and take the mean of those "
                      "within 4.0 mm of the maximum projection. This "
                      "is the tip slab `lb_rig/landmarks.py:173 "
                      "digits()` already computes, and unlike a joint "
                      "centre an extremum is what the NAME means, so "
                      "no interior structure has to be inferred.",
            "resolution": RESOLVED,
            "blocked_by": None,
            "measurement": NEEDS_GEOMETRY_LEASE,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": f"sides.{{side}}.hand.digits."
                         f"{digit.capitalize()}.stations[s=1.0].n "
                         f"and .p90_mm",
            },
            "preconditions": [_tip_precondition(digit)],
            "derived_from": [],
            "render_overlay": _overlay(
                "hand_dorsal", "hand_palmar",
                must_show="the marker on the claw point, and the "
                          "count of shell vertices it was averaged "
                          "over -- the count is the landmark's own "
                          "trustworthiness and must be legible"),
            "unblocks": ["fingers", "limb_topology", "thumb"],
        },
    }


def _thumb_specs() -> dict:
    return {
        "thumb_cmc": {
            "region": "thumb",
            "digit": "thumb",
            "joint": "cmc",
            "means": "the carpometacarpal joint centre -- THE JOINT "
                     "OPPOSITION HAPPENS AT, and the head of "
                     "ThumbProximal, which is the metacarpal",
            "method": "centroid of the CMC ring at the proximal end "
                      "of the authored thenar column, on the "
                      "wrist-to-thumb-MCP side of the palm.",
            "resolution": UNRESOLVED,
            "blocked_by": _THUMB_BLOCK + " A SECOND, INDEPENDENT "
                          "BLOCKER: the only construction on offer is "
                          "`skeleton_fit.THUMB_CMC_FRACTION = 0.45` "
                          "along wrist->MCP, which is calibrated on "
                          "the v2 production-base body, and the one "
                          "Zyvrax quantity that locates the thumb "
                          "base -- `base_f_fraction = -0.336` -- is a "
                          "fraction of `palm_length_P_mm`, which the "
                          "topology contract records as STALE. Two "
                          "unusable inputs, not one.",
            "measurement": NEEDS_AUTHORED_GEOMETRY,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": "sides.{side}.hand.digits.Thumb."
                         "stations[s=0.0]",
                "insufficient_why": "s = 0.00 is where all 47 / 64 "
                                    "thumb shell vertices already "
                                    "are; it cannot distinguish a "
                                    "CMC from the stub that is there "
                                    "now",
            },
            "preconditions": [_THUMB_PRECONDITION],
            "derived_from": ["wrist"],
            "render_overlay": _overlay(
                "hand_palmar", "hand_radial",
                must_show="the CMC marker PROXIMAL of the knuckle "
                          "row along F -- the requirement that "
                          "defeats 'rotate a finger and call it a "
                          "thumb', because rotating a bone does not "
                          "move its head"),
            "unblocks": ["thumb", "palm", "limb_topology",
                         "thumb_opposes"],
        },
        "thumb_mcp": {
            "region": "thumb",
            "digit": "thumb",
            "joint": "mcp",
            "means": "the thumb's metacarpophalangeal joint centre -- "
                     "the tail of the metacarpal and the head of the "
                     "proximal phalanx",
            "method": "centroid of the MCP crease loop on the "
                      "authored thumb, the same construction as a "
                      "finger's MCP but on the thumb's own chain.",
            "resolution": UNRESOLVED,
            "blocked_by": _THUMB_BLOCK,
            "measurement": NEEDS_AUTHORED_GEOMETRY,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": "sides.{side}.hand.digits.Thumb."
                         "stations[s=0.42]",
                "insufficient_why": "measures 0 vertices on every "
                                    "committed build",
            },
            "preconditions": [_THUMB_PRECONDITION],
            "derived_from": ["thumb_cmc"],
            "render_overlay": _overlay(
                "hand_palmar", "hand_radial",
                must_show="the thumb chain CMC -> MCP -> IP -> tip "
                          "with each marker on surface that actually "
                          "exists"),
            "unblocks": ["thumb", "limb_topology", "joint_zone_loops"],
        },
        "thumb_ip": {
            "region": "thumb",
            "digit": "thumb",
            "joint": "ip",
            "means": "the thumb's SINGLE interphalangeal joint "
                     "centre. A thumb has two phalanges, so it has "
                     "one IP and no DIP",
            "method": "centroid of the IP crease loop on the authored "
                      "thumb.",
            "resolution": UNRESOLVED,
            "blocked_by": _THUMB_BLOCK + " AND the only construction "
                          "on offer, `skeleton_fit.THUMB_IP_FRACTION "
                          "= 0.55` along MCP->tip, is a different "
                          "character's calibration, exactly as with "
                          "the finger PIP/DIP fractions.",
            "measurement": NEEDS_AUTHORED_GEOMETRY,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": "sides.{side}.hand.digits.Thumb."
                         "stations[s=0.75]",
                "insufficient_why": "measures 0 vertices on every "
                                    "committed build",
            },
            "preconditions": [_THUMB_PRECONDITION],
            "derived_from": ["thumb_mcp", "thumb_tip"],
            "naming_correction": {
                "not": ["thumb_pip", "thumb_dip"],
                "why": "those two names are what "
                       "blender_scripts/builder/v2/data/"
                       "production_base/landmarks.json carries. They "
                       "give the thumb a finger's four-joint chain. "
                       "Porting them would mint a joint the thumb "
                       "does not have and would leave the CMC -- the "
                       "only joint opposition happens at -- with no "
                       "name at all.",
            },
            "render_overlay": _overlay(
                "hand_palmar", "hand_radial",
                must_show="one interphalangeal marker, and no fourth "
                          "thumb joint"),
            "unblocks": ["thumb", "limb_topology", "joint_zone_loops"],
        },
        "thumb_tip": {
            "region": "thumb",
            "digit": "thumb",
            "joint": "tip",
            "means": "the distal extremity of the thumb -- the pad "
                     "that has to reach the finger pads for a pinch",
            "method": "the same distal-extremum slab as a finger tip: "
                      "mean of the thumb shell vertices within 4.0 mm "
                      "of the maximum projection on the thumb axis.",
            "resolution": UNRESOLVED,
            "blocked_by": _THUMB_BLOCK + " The method itself is sound "
                          "and identical to the finger tips'; what is "
                          "missing is any vertex for it to average. "
                          "This is why `distal_digit_gap` is "
                          "STRUCTURALLY BLIND TO THE THUMB: "
                          "`topology.distal_gap` returns None for "
                          "every thumb pair because the thumb has "
                          "zero vertices past DISTAL_FRACTION = 0.35.",
            "measurement": NEEDS_AUTHORED_GEOMETRY,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": "sides.{side}.hand.digits.Thumb."
                         "stations[s=1.0].n",
                "insufficient_why": "0 on both sides of all five "
                                    "committed builds",
            },
            "preconditions": [_THUMB_PRECONDITION],
            "derived_from": [],
            "render_overlay": _overlay(
                "hand_palmar", "hand_radial",
                must_show="the thumb pad marker and its distance to "
                          "each finger pad, so a pinch claim is "
                          "visible rather than asserted"),
            "unblocks": ["thumb", "thumb_opposes", "limb_topology"],
        },
    }


def _frame_specs() -> dict:
    return {
        "wrist": {
            "region": "wrist",
            "digit": None,
            "joint": "wrist",
            "means": "the wrist joint centre -- the head of "
                     "{side}Hand, and the origin every digit method "
                     "here is expressed relative to",
            "method": "centroid of the narrowest station of the limb "
                      "profile between forearm and palm, measured on "
                      "geometry with the wrist cuff material "
                      "segmented out.",
            "resolution": UNRESOLVED,
            "blocked_by": _WRIST_BLOCK,
            "measurement": NEEDS_GEOMETRY_LEASE,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": "sides.{side}.stations[s=1.0]",
                "insufficient_why": "s = 1.00 of the arm chain is "
                                    "exactly where the cuff sits; its "
                                    "lat_mm already disagrees "
                                    "Left/Right by 3.115 mm (9.4%) on "
                                    "a rig whose bones mirror to "
                                    "1e-4 mm",
            },
            "preconditions": [],
            "derived_from": [],
            "render_overlay": _overlay(
                "hand_dorsal", "hand_radial",
                must_show="the wrist marker and the cuff outline "
                          "drawn separately, so a reader can see "
                          "which surface was measured"),
            "unblocks": ["wrist", "palm", "thumb", "rig_landmarks"],
        },
        "thenar": {
            "region": "palm",
            "digit": None,
            "joint": None,
            "means": "the apex of the thenar eminence -- the muscle "
                     "mass the thumb metacarpal runs under",
            "method": "the point of maximum volar displacement from "
                      "the palm plane within the authored thenar "
                      "column.",
            "resolution": UNRESOLVED,
            "blocked_by": _SOFT_TISSUE_BLOCK,
            "measurement": NEEDS_AUTHORED_GEOMETRY,
            "probe": {
                "module": "blender_scripts/authoring/motion/"
                          "limb_shell_probe.py",
                "reads": "sides.{side}.hand.mcp_outer_depth_mm",
                "insufficient_why": "null on both sides of all five "
                                    "committed builds; the topology "
                                    "contract attributes that to a "
                                    "dominance-selector defect whose "
                                    "fix exists in limb_shell_probe "
                                    "and has never been run",
            },
            "preconditions": [],
            "derived_from": ["thumb_cmc"],
            "render_overlay": _overlay(
                "hand_palmar",
                must_show="a thenar volume, not a slab"),
            "unblocks": ["palm", "thumb", "thumb_web_deforms"],
        },
        "web_thumb_index": {
            "region": "palm",
            "digit": None,
            "joint": None,
            "means": "the deepest point of the first web space, "
                     "between thumb and index",
            "method": "the most proximal point of the crease between "
                      "the thumb and index tubes, on the authored web.",
            "resolution": UNRESOLVED,
            "blocked_by": _SOFT_TISSUE_BLOCK,
            "measurement": NEEDS_AUTHORED_GEOMETRY,
            "probe": {
                "module": "blender_scripts/authoring/lb_retopo/"
                          "s3_limbs.py",
                "reads": "finger_separation() max_separate_digits",
                "insufficient_why": "that instrument counts how many "
                                    "tubes a cut separates; it does "
                                    "not locate a web",
            },
            "preconditions": [],
            "derived_from": ["thumb_cmc", "index_mcp"],
            "render_overlay": _overlay(
                "hand_dorsal", "hand_palmar",
                must_show="the web marker and the worst edge stretch "
                          "across it under an opposed thumb"),
            "unblocks": ["palm", "thumb", "thumb_web_deforms"],
        },
    }


def _build_specs() -> dict:
    specs: dict = {}
    for digit in FINGERS:
        specs.update(_finger_specs(digit))
    specs.update(_thumb_specs())
    specs.update(_frame_specs())
    missing = set(STEMS) - set(specs)
    if missing:                                   # pragma: no cover
        raise DigitLandmarkError(
            f"the vocabulary declares {sorted(missing)} with no spec")
    return {stem: specs[stem] for stem in STEMS}


#: stem -> spec. Side-independent: a landmark and its mirror differ
#: only in the id, which is what makes `bilateral_requirements`
#: checkable rather than aspirational.
LANDMARK_SPECS: dict = _build_specs()


# ---------------------------------------------------------------------
# Precondition arithmetic -- DERIVED, never asserted
# ---------------------------------------------------------------------


def precondition_status(record: dict) -> str:
    """MET / UNMET, recomputed from the recorded measurement.

    The status is never read out of the record. A precondition that
    could carry its own verdict would let a stale MET outlive the
    number that earned it.
    """
    if record.get("kind") != "min_count":
        raise DigitLandmarkError(
            f"precondition {record.get('id')!r} has unknown kind "
            f"{record.get('kind')!r}")
    floor = record["floor"]
    measured = record["measured"]
    if not measured:
        raise DigitLandmarkError(
            f"precondition {record['id']!r} records no measurement; "
            f"an unmeasured precondition is UNMET, not absent")
    return MET if all(int(v) >= floor for v in measured.values()) else UNMET


def preconditions_met(spec: dict) -> bool:
    return all(precondition_status(p) == MET
               for p in spec.get("preconditions", ()))


# ---------------------------------------------------------------------
# The dependency closure -- what is groundable, and what blocks it
# ---------------------------------------------------------------------


def groundable(specs: dict | None = None) -> dict:
    """Which landmarks a lease-holder could actually put a number on.

    A landmark is groundable when its own method is RESOLVED **and**
    every landmark its method is expressed relative to is groundable.
    Stated as a closure rather than a claim because the interesting
    answer is structural: this hand's landmark graph is blocked at its
    ROOTS, and a per-landmark table hides that.
    """
    specs = LANDMARK_SPECS if specs is None else specs
    state: dict[str, bool] = {}
    reasons: dict[str, str] = {}
    visiting: set[str] = set()

    def resolve(stem: str) -> bool:
        if stem in state:
            return state[stem]
        if stem in visiting:
            raise DigitLandmarkError(
                f"the landmark dependency graph has a cycle at "
                f"{stem!r}; a landmark cannot be defined relative to "
                f"itself")
        visiting.add(stem)
        spec = specs[stem]
        ok = spec["resolution"] == RESOLVED
        if not ok:
            reasons[stem] = f"UNRESOLVED: {spec['blocked_by']}"
        else:
            blockers = [dep for dep in spec.get("derived_from", ())
                        if not resolve(dep)]
            if blockers:
                ok = False
                reasons[stem] = (
                    f"method is RESOLVED but it is expressed relative "
                    f"to {blockers}, which are not groundable")
        visiting.discard(stem)
        state[stem] = ok
        return ok

    for stem in specs:
        resolve(stem)

    ready, blocked_by_precondition = [], {}
    for stem in specs:
        if not state[stem]:
            continue
        unmet = [p["id"] for p in specs[stem].get("preconditions", ())
                 if precondition_status(p) == UNMET]
        if unmet:
            blocked_by_precondition[stem] = unmet
        else:
            ready.append(stem)

    return {
        "groundable": sorted(s for s in specs if state[s]),
        "not_groundable": dict(sorted(reasons.items())),
        "ready_to_measure": sorted(ready),
        "blocked_by_precondition": dict(
            sorted(blocked_by_precondition.items())),
    }


# ---------------------------------------------------------------------
# The unblocking order -- root-first, and it is a computation
# ---------------------------------------------------------------------

#: What each root landmark's blocker needs before it can be answered,
#: in the order a worker would have to do them. The ORDER is derived
#: from the dependency closure; the prose is the work.
UNBLOCKING_STEPS = (
    {
        "step": 1,
        "unblocks": ["wrist.L", "wrist.R"],
        "needs": "a cuff/skin material or region segmentation on the "
                 "hand, so a wrist station stops measuring jewellery",
        "class": NEEDS_GEOMETRY_LEASE,
        "probe_output": "limb_shell_probe sides.{side}.stations, "
                        "re-run over a cuff-excluded vertex set",
        "why_first": "every digit method here is expressed relative "
                     "to the wrist, and the thumb CMC construction "
                     "rides the wrist->MCP ray",
    },
    {
        "step": 2,
        "unblocks": ["index_mcp.L", "index_mcp.R", "middle_mcp.L",
                     "middle_mcp.R", "little_mcp.L", "little_mcp.R"],
        "needs": "the MCP crease loop authored per finger and NAMED "
                 "in contracts/hand-topology, so a knuckle centroid "
                 "has a ring to be the centroid of",
        "class": NEEDS_AUTHORED_GEOMETRY,
        "probe_output": "a loop census, which does not exist -- "
                        "`digit_joint_loop_density` is UNMEASURED and "
                        "the topology contract says NOTHING IN THE "
                        "REPOSITORY COUNTS EDGE LOOPS",
        "why_second": "the MCP row is the far end of the palm frame "
                      "(u = 1) and the head of every finger; PIP and "
                      "DIP are fractions of a segment that starts "
                      "here, so nothing downstream resolves until it "
                      "does",
    },
    {
        "step": 3,
        "unblocks": ["index_tip.L", "index_tip.R", "middle_tip.L",
                     "middle_tip.R", "little_tip.L", "little_tip.R"],
        "needs": "fingertip resolution raised to >= 8 shell vertices "
                 "within +/-3.5 mm of s = 1.00, per digit per side. "
                 "Measured now: 6/2/3 Left and 2/1/4 Right",
        "class": NEEDS_AUTHORED_GEOMETRY,
        "probe_output": "limb_shell_probe sides.{side}.hand.digits."
                        "{Digit}.stations[s=1.0].n",
        "note": "the METHOD here is already resolved; only the sample "
                "count blocks it. This is the cheapest step on the "
                "list and it is the one that makes six landmarks real.",
    },
    {
        "step": 4,
        "unblocks": ["index_pip.L", "index_pip.R", "index_dip.L",
                     "index_dip.R", "middle_pip.L", "middle_pip.R",
                     "middle_dip.L", "middle_dip.R", "little_pip.L",
                     "little_pip.R", "little_dip.L", "little_dip.R"],
        "needs": "nothing new to author -- steps 2 and 3 alone make "
                 "these computable, because they are constructions at "
                 "s = 0.42001 and s = 0.75001 of the MCP->tip segment",
        "class": NEEDS_GEOMETRY_LEASE,
        "probe_output": "limb_shell_probe DIGIT_STATIONS 0.42 and 0.75",
        "decision_required": "which fraction pair. 0.42001/0.75001 is "
                             "this hand's LOCK; 0.493/0.803 is what "
                             "the v2 fit engine would bring with it "
                             "if it is ported rather than adapted. "
                             "Lead.",
    },
    {
        "step": 5,
        "unblocks": ["thumb_cmc.L", "thumb_cmc.R", "thumb_mcp.L",
                     "thumb_mcp.R", "thumb_ip.L", "thumb_ip.R",
                     "thumb_tip.L", "thumb_tip.R", "thenar.L",
                     "thenar.R", "web_thumb_index.L",
                     "web_thumb_index.R"],
        "needs": "THE THUMB HAS TO BE BUILT. A thenar column, a thumb "
                 "web and palm surface, and a shell that lies along "
                 "the 112 mm chain instead of stubbing at its root",
        "class": NEEDS_AUTHORED_GEOMETRY,
        "probe_output": "limb_shell_probe sides.{side}.hand.digits."
                        "Thumb.stations -- every station past s = 0.00 "
                        "reads n = 0 today",
        "why_last": "it is the largest piece of authoring on the "
                    "list, it depends on the palm frame steps 1-2 "
                    "produce, and NOTHING ELSE IN THE SET DEPENDS ON "
                    "IT. Twelve of the thirty-eight landmarks are "
                    "behind this one step.",
        "not_this_lane": "thumb_trajectory has no authority in "
                         "existence and is Gary's to rule on. Nothing "
                         "here fills it.",
    },
)


def unblocking_order() -> tuple:
    return UNBLOCKING_STEPS


# ---------------------------------------------------------------------
# The canon is not a measurement
# ---------------------------------------------------------------------

CANON_DIGIT_COUNT = len(DIGIT_REGIONS)


def resolve_digit_count(measured=None, *, subject: str | None = None,
                        evidence: str | None = None) -> dict:
    """Compare a MEASURED digit count against the canon.

    Refuses to answer from the canon. `MASTER_DIGIT_COUNT` returns 4 on
    the master and 3-or-2 on a build known to have four, so the canon
    agreeing with one reading of an unvalidated probe is not evidence
    that the probe works. A caller that has not measured gets an
    exception, not a 4.
    """
    if measured is None:
        raise DigitLandmarkError(
            "the four-digit canon is permanent and the canon is NOT a "
            "measurement. `MASTER_DIGIT_COUNT` is UNRESOLVED -- it "
            "returns 4 on the master and 3-or-2 on a build known to "
            "have four digits -- so an adapter must report what it "
            "MEASURED and on which subject. Supply `measured` and "
            "`subject`.")
    if not subject:
        raise DigitLandmarkError(
            "a measured digit count with no subject cannot be "
            "attributed to a build, and an unattributed measurement "
            "is how a package seven hours older than its fix passed "
            "as certified")
    measured = int(measured)
    return {
        "canon": CANON_DIGIT_COUNT,
        "canon_source": "contracts/hands/lord-zyvrax.json"
                        "#/digit_count -- 1 opposable thumb + 3 "
                        "fingers, permanent",
        "measured": measured,
        "subject": subject,
        "evidence": evidence,
        "agrees": measured == CANON_DIGIT_COUNT,
        "note": "disagreement is a finding about the SUBJECT or about "
                "the INSTRUMENT, and this function does not decide "
                "which. It never rewrites the measurement to the "
                "canon.",
    }


# ---------------------------------------------------------------------
# The artefact
# ---------------------------------------------------------------------


def build_contract() -> dict:
    """The committed contract, generated from the vocabulary above.

    ONE canonical writer, as `propose_face_landmarks.py` is for the
    head. `contracts/landmarks/lord-zyvrax-digits.json` is this
    function's output and nothing else may hand-edit it; the test suite
    fails on byte drift between the two.
    """
    landmarks = []
    for stem in STEMS:
        spec = LANDMARK_SPECS[stem]
        for side in SIDES:
            record = {"id": f"{stem}.{side}", "stem": stem,
                      "side": side}
            record.update(json.loads(json.dumps(spec)))
            record["derived_from"] = [f"{dep}.{side}" for dep
                                      in spec.get("derived_from", ())]
            record["mirror_of"] = mirror_of(record["id"])
            landmarks.append(record)

    closure = groundable()
    body = {
        "schema": SCHEMA,
        "contract_id": "lord-zyvrax-digit-landmarks",
        "version": CONTRACT_VERSION,
        "avatar_id": AVATAR_ID,
        "title": "Lord Zyvrax -- digit landmark set, with a method per "
                 "entry and an honest UNRESOLVED where there is none",
        "authored_by": "lane z7-digit-landmarks, wave AF-R14",
        "generated_by": "factory.avatar.digitlandmarks.build_contract",
        "why": "contracts/pipeline/lord-zyvrax-limb.json's "
               "`rig_landmarks` node names "
               "`limb_landmark_contract.sha256` as an identity input "
               "and stops the pipeline on 'a digit landmark is "
               "absent'. Nothing in the repository supplied that "
               "artefact. This is it.",
        "modelled_on": "factory/rc1g/contracts.py -- closed "
                       "vocabulary, enforced id grammar, mandatory "
                       "method per landmark, overlay proof. The same "
                       "mechanism, not a second one.",
        "id_grammar": _ID_RE.pattern,
        "side_convention": "ids end in the CHARACTER's own side. "
                           "+X is character LEFT and -Y is forward, "
                           "per blender_scripts/authoring/lb_rig/"
                           "landmarks.py. A dorsal view of the left "
                           "hand shows it on the viewer's right; "
                           "getting this backwards mirrors every "
                           "correction and a mirrored correction "
                           "still improves a symmetric metric.",
        "digit_canon": {
            "count": CANON_DIGIT_COUNT,
            "digits": [r.value for r in DIGIT_REGIONS],
            "source": "factory/limbref/contracts.py DIGIT_REGIONS, "
                      "which reads contracts/hands/lord-zyvrax.json"
                      "#/digit_count",
            "permanent": True,
            "and_it_is_not_a_measurement": "MASTER_DIGIT_COUNT is "
                "UNRESOLVED: it returns 4 on the master and 3-or-2 on "
                "a build known to have four. Any adapter reading this "
                "contract must report what it MEASURED and on which "
                "subject; `resolve_digit_count()` refuses to answer "
                "from the canon.",
        },
        "chains": {digit: list(joints)
                   for digit, joints in DIGIT_CHAINS.items()},
        "chain_note": "the thumb chain is CMC -> MCP -> IP -> tip. A "
                      "thumb has two phalanges, so it has one "
                      "interphalangeal joint and no DIP, and "
                      "ThumbProximal is the METACARPAL. The one "
                      "per-digit landmark artefact in the repository "
                      "names the thumb's joints mcp/pip/dip/tip -- a "
                      "finger's chain -- so those names may not be "
                      "ported.",
        "overlay_views": list(OVERLAY_VIEWS),
        "resolutions": list(RESOLUTIONS),
        "measurement_classes": list(MEASUREMENT_CLASSES),
        "subject_of_measured_preconditions": dict(SHELL_SUBJECT),
        "landmarks": landmarks,
        "counts": {
            "declared": len(landmarks),
            "digit_joints": len(REQUIRED_DIGIT_IDS),
            "frame": len(FRAME_STEMS) * len(SIDES),
            "resolved_method": sum(
                1 for r in landmarks if r["resolution"] == RESOLVED),
            "groundable": len(closure["groundable"]) * len(SIDES),
            "ready_to_measure": len(closure["ready_to_measure"])
                                * len(SIDES),
        },
        "closure": closure,
        "unblocking_order": [dict(step) for step in UNBLOCKING_STEPS],
        "refusals": [
            "an id outside the closed vocabulary",
            "an id that is not snake_case ending in .L or .R",
            "a duplicate id",
            "ANY declared digit joint missing -- that absence is the "
            "`rig_landmarks` stop criterion itself",
            "a landmark whose `method` is absent, empty or whitespace",
            "a landmark that is not bilaterally complete",
            "an UNRESOLVED landmark with no `blocked_by`",
            "a RESOLVED landmark that still carries a `blocked_by`",
            "a resolution or measurement class outside the vocabulary",
            "a `derived_from` naming an id outside the vocabulary",
            "a landmark with no required render overlay",
            "a precondition whose recorded status disagrees with its "
            "own measurement",
            "a stored groundable closure that disagrees with the one "
            "derived from the records beside it",
            "a cycle in the dependency graph",
        ],
        "what_this_does_not_do": [
            "it authors no geometry and measures nothing",
            "it does not fill thumb_trajectory, which has no "
            "authority in existence and is Gary's to rule on",
            "it does not edit blender_scripts/authoring/lb_retopo/"
            "s3_limbs.py, which imports bpy at module scope",
            "it does not pick between 0.42001/0.75001 and "
            "0.493/0.803; both are live and the choice is the Lead's",
            "it does not resolve the transverse-arch or "
            "palm_length_P_mm conflicts it depends on",
        ],
    }
    body["digest"] = digest(body)
    return body


def contract_path(repo_root=None) -> Path:
    root = Path(repo_root) if repo_root else Path.cwd()
    return root / CONTRACT_PATH


def write_contract(repo_root=None) -> Path:
    path = contract_path(repo_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(build_contract(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------------
# The loader -- every refusal above, enforced
# ---------------------------------------------------------------------


def load_contract(repo_root=None, *, data: dict | None = None) -> dict:
    """Read and CHECK the digit landmark contract.

    Refuses rather than repairs. The two refusals the lane brief names
    as controls are `missing digit joint` and `method absent or
    empty`; both are driven to failure in
    `tests/unit/avatar/test_digit_landmarks.py`.
    """
    if data is None:
        path = contract_path(repo_root)
        if not path.is_file():
            raise DigitLandmarkError(
                f"{CONTRACT_PATH} is not in this checkout; the "
                f"`rig_landmarks` node names it as an identity input, "
                f"so its absence stops the hand stages")
        data = json.loads(path.read_text(encoding="utf-8"))

    if data.get("schema") != SCHEMA:
        raise DigitLandmarkError(
            f"schema {data.get('schema')!r} is not {SCHEMA!r}; a "
            f"landmark set from another mechanism is not this one")

    records = data.get("landmarks")
    if not isinstance(records, list) or not records:
        raise DigitLandmarkError(
            "the contract declares no landmarks at all")

    seen: dict[str, dict] = {}
    for record in records:
        lid = record.get("id")
        parse_id(lid)
        if lid not in VOCABULARY:
            raise DigitLandmarkError(
                f"{lid!r} is not in the Lord Zyvrax digit landmark "
                f"vocabulary; a landmark nothing measures is a typo, "
                f"not a new feature")
        if lid in seen:
            raise DigitLandmarkError(
                f"{lid!r} is declared twice; two records for one "
                f"point is two answers to one question")
        seen[lid] = record

        method = record.get("method")
        if not isinstance(method, str) or not method.strip():
            raise DigitLandmarkError(
                f"{lid!r} records no method; how a point is FOUND on "
                f"a real mesh is the difference between a landmark "
                f"and a name. A set that is complete because it "
                f"invented its hard half is worse than an honest "
                f"partial one")

        resolution = record.get("resolution")
        if resolution not in RESOLUTIONS:
            raise DigitLandmarkError(
                f"{lid!r} has resolution {resolution!r}, which is not "
                f"one of {RESOLUTIONS}")
        blocked = record.get("blocked_by")
        if resolution == UNRESOLVED and not (
                isinstance(blocked, str) and blocked.strip()):
            raise DigitLandmarkError(
                f"{lid!r} is UNRESOLVED and names no blocker; "
                f"'needs Blender' is a category, not a reason, and an "
                f"unnamed blocker cannot be worked on")
        if resolution == RESOLVED and blocked:
            raise DigitLandmarkError(
                f"{lid!r} is RESOLVED and still carries a blocker "
                f"({blocked!r}); one of the two is wrong")

        if record.get("measurement") not in MEASUREMENT_CLASSES:
            raise DigitLandmarkError(
                f"{lid!r} has measurement class "
                f"{record.get('measurement')!r}, which is not one of "
                f"{MEASUREMENT_CLASSES}")

        for dep in record.get("derived_from", ()):
            if dep not in VOCABULARY:
                raise DigitLandmarkError(
                    f"{lid!r} is derived from {dep!r}, which is not a "
                    f"landmark in this vocabulary")

        overlay = record.get("render_overlay") or {}
        if not overlay.get("required"):
            raise DigitLandmarkError(
                f"{lid!r} requires no render overlay; without one a "
                f"reader can only take the placement on trust, which "
                f"is the opposite of what a landmark contract is for")
        bad = [v for v in overlay.get("views", ())
               if v not in OVERLAY_VIEWS]
        if bad or not overlay.get("views"):
            raise DigitLandmarkError(
                f"{lid!r} names overlay views {bad or '[]'} outside "
                f"{OVERLAY_VIEWS}")

        for pre in record.get("preconditions", ()):
            derived = precondition_status(pre)
            declared = pre.get("status")
            if declared is not None and declared != derived:
                raise DigitLandmarkError(
                    f"{lid!r} precondition {pre.get('id')!r} declares "
                    f"{declared!r} but its own measurement "
                    f"{pre.get('measured')!r} against floor "
                    f"{pre.get('floor')!r} derives {derived!r}; a "
                    f"precondition may not carry a verdict that "
                    f"outlives the number that earned it")

    missing_digits = sorted(REQUIRED_DIGIT_IDS - set(seen))
    if missing_digits:
        raise DigitLandmarkError(
            f"the landmark set is missing {len(missing_digits)} digit "
            f"joint(s): {missing_digits}. `rig_landmarks` stops the "
            f"pipeline on exactly this -- 'a digit landmark is absent: "
            f"STOP before the hand stages' -- so a set that could omit "
            f"one would let the stage pass with the hand still "
            f"unbuildable")

    for lid in seen:
        partner = mirror_of(lid)
        if partner not in seen:
            raise DigitLandmarkError(
                f"{lid!r} has no mirror {partner!r}; this character's "
                f"hands are mirror images and a one-sided landmark "
                f"set cannot check a bilateral requirement")

    # Refuses on a cycle, and recomputes the closure rather than
    # trusting the one stored in the file. A DISAGREEMENT is refused
    # rather than silently overwritten: the file's own `digest` covers
    # the stored closure, so quietly replacing it would leave a
    # contract whose hash certifies a claim the loader had already
    # decided was wrong.
    specs = {rec["stem"]: {
        "resolution": rec["resolution"],
        "blocked_by": rec.get("blocked_by"),
        "derived_from": [d.rsplit(".", 1)[0]
                         for d in rec.get("derived_from", ())],
        "preconditions": rec.get("preconditions", []),
    } for rec in records}
    recomputed = groundable(specs)
    stored = data.get("closure")
    if stored is not None and stored != recomputed:
        raise DigitLandmarkError(
            f"the contract's stored closure disagrees with the one "
            f"derived from its own landmarks: it claims "
            f"ready_to_measure={stored.get('ready_to_measure')!r} and "
            f"groundable={stored.get('groundable')!r}, and the "
            f"records give {recomputed['ready_to_measure']!r} and "
            f"{recomputed['groundable']!r}. Regenerate with "
            f"write_contract(); a stored closure is a claim and this "
            f"one has outlived the records that earned it")
    data = dict(data)
    data["closure"] = recomputed
    return data


def contract_digest(repo_root=None) -> str:
    """sha256 of the contract's own bytes, for
    `identity_inputs.limb_landmark_contract.sha256`."""
    import hashlib
    return hashlib.sha256(
        contract_path(repo_root).read_bytes()).hexdigest()
