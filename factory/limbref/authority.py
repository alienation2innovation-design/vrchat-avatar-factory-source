"""AF-R14 LIMB AUTHORITY GRANT — which view is allowed to say what.

The head's grant (`rc1g.pixel_targets.AUTHORITY_GRANT`) transcribes a
human visual gate. There is no equivalent human gate below the neck
yet, so this grant is transcribed from something weaker and it says so:
WHAT EACH CROP CAN PHYSICALLY SEE, measured in `views.py`, with the
occluders named. It is a proposal for Gary to ratify, not a record that
he already did — and until he does, every PRIMARY here means "this view
is the best available source for this region", not "Gary said so".

That distinction is the whole reason `Authority` is separate from
`Confidence`. It is stated in `GRANT_PROVENANCE` so a later reader
cannot mistake one for the other.

WHAT THE GRANT ENDS UP SAYING — and it is mostly a refusal

Four of the twelve limb regions are granted to NO VIEW AT ALL:

  AXILLA   the vest covers it in the front and back figures and the
           arm covers it in the profile.
  WRIST    every wrist on the sheet is inside a cuff, including the
           one in the panel captioned WRIST & HAND.
  THUMB    absent from the hand callout, and below the resolution of
           every turnaround figure.
  the DIGITS as segment chains — INDEX, MIDDLE and LITTLE are drawn
           in three views and cropped in the fourth, and at 2.67083
           mm/px one phalanx is about 13 px.

`PRIOR_QUANTITIES_REFERENCE_CANNOT_SUPPLY` lists them with what would
settle each. That list is the honest counterpart to the `SILENT` token
in `docs/r11/ZYVRAX-REFERENCE-MATRIX.md`, which marks a quantity the
sheet does not carry but does not say what would.
"""

from __future__ import annotations

from factory.limbref.contracts import (
    TQ_RESTRICTION_REASON,
    Authority,
    LIMB_REGION_ORDER,
    LimbRegion,
    LimbViewError,
    LimbViewId,
)

LIMB_AUTHORITY_VERSION = "af-limbref-authority-0.1.0"

__all__ = [
    "LIMB_AUTHORITY_VERSION", "GRANT_PROVENANCE",
    "LIMB_AUTHORITY_GRANT", "RESTRICTED_LIMB_VIEWS",
    "LIMB_RESTRICTION_REASONS", "GRANT_NOTES", "authority_of",
    "grant_note", "regions_with_no_primary_view",
    "PRIOR_QUANTITIES_REFERENCE_CANNOT_SUPPLY",
]

GRANT_PROVENANCE: dict = {
    "status": "PROPOSED — not ratified by a human visual gate.",
    "head_equivalent": "rc1g.pixel_targets.AUTHORITY_GRANT transcribes "
                       "docs/rc1g/WAVE-B2-DESIGN.md section 2.1, which "
                       "transcribes Gary's visual gate "
                       "(docs/rc1g/WAVE-B-R1-GATE.md).",
    "this_grant": "transcribes what each crop can physically see, "
                  "measured in factory/limbref/views.py against the "
                  "committed sheet bytes, with occluders named.",
    "therefore": "PRIMARY here means 'the best available source for "
                 "this region on this sheet'. It does NOT mean a "
                 "human approved it, and no correction wave may cite "
                 "it as approval. Gary is the visual gate.",
    "what_would_ratify_it": "the same thing that ratified the head's: "
                            "annotated overlays of each crop reviewed "
                            "by Gary, plus the seven criteria of "
                            "docs/rc1g/REFERENCE-GROUNDING-GATE.md "
                            "re-run below the neck.",
}


#: view -> the regions it has PRIMARY authority over. A region absent
#: from a view's set is SUPPORTING there, exactly as in the head's
#: grant. The two RESTRICTED views appear with empty sets AND in
#: `RESTRICTED_LIMB_VIEWS`; the pin, not the empty set, is what
#: restricts them.
LIMB_AUTHORITY_GRANT: dict = {
    #: The coronal, anterior face. Owns every LATERAL span: bideltoid,
    #: the deltoid cap's lateral depth, the upper-arm and forearm
    #: half-widths, the supracondylar minimum and the epicondylar
    #: width. docs/r10 section 3 measured all of them here.
    LimbViewId.SHEET_FRONT_ARM_R: frozenset({
        LimbRegion.SHOULDER, LimbRegion.DELTOID, LimbRegion.UPPER_ARM,
        LimbRegion.ELBOW, LimbRegion.FOREARM,
    }),
    LimbViewId.SHEET_FRONT_ARM_L: frozenset({
        LimbRegion.SHOULDER, LimbRegion.DELTOID, LimbRegion.UPPER_ARM,
        LimbRegion.ELBOW, LimbRegion.FOREARM,
    }),
    #: The coronal, POSTERIOR face — the only one that exists. Owns
    #: the triceps belly, the posterior deltoid head, the olecranon
    #: and the forearm extensor face.
    LimbViewId.SHEET_BACK_ARM_R: frozenset({
        LimbRegion.SHOULDER, LimbRegion.DELTOID, LimbRegion.UPPER_ARM,
        LimbRegion.ELBOW, LimbRegion.FOREARM,
    }),
    LimbViewId.SHEET_BACK_ARM_L: frozenset({
        LimbRegion.SHOULDER, LimbRegion.DELTOID, LimbRegion.UPPER_ARM,
        LimbRegion.ELBOW, LimbRegion.FOREARM,
    }),
    #: The sagittal plane. Owns arm DEPTH and the anterior/posterior
    #: SEPARATION that decides whether biceps and triceps are two
    #: masses or one sausage. Deliberately NOT granted SHOULDER: a
    #: lateral span read in a profile is a depth, and bideltoid read
    #: there would be a category error.
    LimbViewId.SHEET_PROFILE_ARM_L: frozenset({
        LimbRegion.DELTOID, LimbRegion.UPPER_ARM, LimbRegion.ELBOW,
        LimbRegion.FOREARM,
    }),
    #: The sheet's one dedicated hand reference. Owns the DORSUM only.
    LimbViewId.SHEET_WRIST_HAND: frozenset({
        LimbRegion.PALM,
    }),
    LimbViewId.SHEET_CLOSEUP_SHOULDER: frozenset(),
    LimbViewId.SHEET_TQ_ARM: frozenset(),
}

#: Views whose authority is fixed by a decision rather than by what
#: they can see. Their own constant, so a restriction cannot be lost
#: inside a table edit — the same guard rc1g uses.
RESTRICTED_LIMB_VIEWS: frozenset = frozenset({
    LimbViewId.SHEET_TQ_ARM,
    LimbViewId.SHEET_CLOSEUP_SHOULDER,
})

LIMB_RESTRICTION_REASONS: dict = {
    LimbViewId.SHEET_TQ_ARM: TQ_RESTRICTION_REASON,
    LimbViewId.SHEET_CLOSEUP_SHOULDER: (
        "the panel captioned 'HEAD & SHOULDER CLOSE-UP' contains no "
        "shoulder anatomy. Measured on the crop (1020,330)-(1445,462): "
        "below the jaw there is a gold collar, a bead necklace, a leaf "
        "pendant and a draped robe over both shoulders, and no "
        "acromion, deltoid, trapezius contour or shoulder skin "
        "anywhere in it. It is registered so the caption cannot be "
        "mistaken for evidence, and it is restricted so nothing can "
        "cite it. What it DOES supply is the occluder extent at the "
        "sheet's highest resolution."),
}


#: Where the grant is finer than a region. (view, quantity) -> note.
#: Informs a reader; never used to silently resolve a disagreement —
#: the same rule the head's GRANT_NOTES carries.
GRANT_NOTES: dict = {
    (LimbViewId.SHEET_FRONT_ARM_R, "deltoid_cap_depth"):
        "the front owns the deltoid's LATERAL depth (joint axis to "
        "skin, horizontal); its ANTERIOR/POSTERIOR projection is "
        "granted to sheet_profile_arm_l",
    (LimbViewId.SHEET_FRONT_ARM_L, "deltoid_cap_depth"):
        "the front owns the deltoid's LATERAL depth; its "
        "anterior/posterior projection is granted to "
        "sheet_profile_arm_l",
    (LimbViewId.SHEET_BACK_ARM_R, "upper_arm_station_radius"):
        "the back owns the POSTERIOR mass at a station (the triceps "
        "belly); the ANTERIOR mass at the same station is granted to "
        "sheet_front_arm_r and the two must not be pooled — they are "
        "different muscles, and docs/r10 section 5.3 requires a "
        "groove between them",
    (LimbViewId.SHEET_BACK_ARM_L, "upper_arm_station_radius"):
        "the back owns the POSTERIOR mass; the anterior mass at the "
        "same station is granted to sheet_front_arm_l",
    (LimbViewId.SHEET_FRONT_ARM_R, "upper_arm_station_radius"):
        "the front owns the LATERAL half-width at a station, which is "
        "what docs/r10 section 5.3's table records; it cannot "
        "distinguish the anterior belly from the posterior one",
    (LimbViewId.SHEET_PROFILE_ARM_L, "upper_arm_station_radius"):
        "the profile owns the anterior-to-posterior DEPTH at a "
        "station and the groove between the two bellies; it owns no "
        "lateral width at all",
    (LimbViewId.SHEET_WRIST_HAND, "palm_dorsum"):
        "the callout owns the DORSUM only — the MCP ridge, the "
        "extensor tendons, the inter-digit web height and hand "
        "breadth as a fraction of the cuff. It owns no palmar "
        "surface, no arch, no depth and no scale: it shares no "
        "landmark with the turnaround figures, so nothing converts a "
        "pixel in it to a millimetre",
    (LimbViewId.SHEET_FRONT_ARM_R, "digit_count"):
        "digit COUNT is readable in this view at 6x magnification "
        "(one thumb plus three fingers, each ringed) and is the ONLY "
        "digit fact it carries. Digit LENGTHS and segment ratios are "
        "below its resolution and are granted to no view",
}


def authority_of(view: LimbViewId, region: LimbRegion) -> Authority:
    """The authority class of one (view, region) pair.

    Region-level, mirroring `rc1g.pixel_targets.authority_of` exactly:
    a pinned-restricted view is RESTRICTED_DIAGNOSTIC for everything,
    a granted region is PRIMARY, and anything else is SUPPORTING.
    Where the grant is finer than a region, both views come back
    PRIMARY and the distinction rides on the target as `grant_note`.
    """
    view = LimbViewId(view)
    region = LimbRegion(region)
    if view in RESTRICTED_LIMB_VIEWS:
        return Authority.RESTRICTED_DIAGNOSTIC
    try:
        granted = LIMB_AUTHORITY_GRANT[view]
    except KeyError:
        raise LimbViewError(
            f"{view.value} has no entry in LIMB_AUTHORITY_GRANT; a "
            f"view with no grant is a table edit that lost a row, "
            f"not a view with no authority") from None
    if region in granted:
        return Authority.PRIMARY
    return Authority.SUPPORTING


def grant_note(view: LimbViewId, quantity: str) -> str | None:
    return GRANT_NOTES.get((LimbViewId(view), quantity))


def restriction_reason(view: LimbViewId) -> str | None:
    return LIMB_RESTRICTION_REASONS.get(LimbViewId(view))


def regions_with_no_primary_view() -> tuple[LimbRegion, ...]:
    """The regions no view is PRIMARY for.

    Computed from the grant rather than listed, so it cannot go stale
    when the grant changes. This is the set the coverage gate refuses
    to let a stage claim it authored from reference.
    """
    covered = set()
    for view, regions in LIMB_AUTHORITY_GRANT.items():
        if LimbViewId(view) in RESTRICTED_LIMB_VIEWS:
            continue
        covered |= set(regions)
    return tuple(r for r in LIMB_REGION_ORDER if r not in covered)


#: The honest counterpart to `docs/r11`'s SILENT token: a quantity the
#: Factory currently authors from a prior, WHY the reference cannot
#: supply it, and WHAT WOULD. `SILENT` says the sheet is quiet;
#: this says what would make it speak.
PRIOR_QUANTITIES_REFERENCE_CANNOT_SUPPLY: dict = {
    "axilla_shape": {
        "region": LimbRegion.AXILLA,
        "authored_as": "not authored at all — no contract names it",
        "why_reference_cannot": "the vest covers the axilla in both "
                                "coronal figures and the arm covers "
                                "it in the profile. There is no "
                                "abducted pose on the sheet.",
        "what_would_settle_it": "NOTHING THAT EXISTS. The obvious "
                                "answer — render an abduction pose "
                                "from the 0.1.0 master — is refused "
                                "twice over. `raw_model_audit.json` "
                                "records `armatures: 0`, so the "
                                "master cannot be posed at all "
                                "without first rigging it; and the "
                                "brief forbids manufacturing "
                                "deformed-pose authority by posing an "
                                "original. The master's own A-pose "
                                "does abduct the arms about 45 deg, "
                                "which opens the axilla further than "
                                "the sheet does, so `axilla_apose` is "
                                "specified as a DIAGNOSTIC recipe "
                                "view — reported, never "
                                "authoritative. Real authority would "
                                "need new artwork.",
    },
    "anatomical_wrist_radius": {
        "region": LimbRegion.WRIST,
        "authored_as": "36.5 mm at station s=1.00, "
                       "docs/r10 section 5.3",
        "why_reference_cannot": "every wrist on the sheet is inside a "
                                "cuff, including the one in the panel "
                                "captioned WRIST & HAND. docs/r10 "
                                "section 11 records the value as "
                                "'taken from the cuff's narrowest "
                                "span less its thickness' — a "
                                "measurement of a bracelet corrected "
                                "by an assumption about how proud it "
                                "sits.",
        "what_would_settle_it": "NOTHING THAT EXISTS, and this "
                                "package's first draft got it wrong. "
                                "The plausible answer — hide the "
                                "master's cuff object and render the "
                                "wrist bare — is impossible: "
                                "`component_map.json` records the "
                                "master as a SINGLE object `Mesh_0`, "
                                "one closed manifold at 1 micron, "
                                "split into 383 shells only by its UV "
                                "atlas. The jewellery is not a "
                                "separable object; it is welded into "
                                "the same surface. Worse, a generated "
                                "skin has no reason to carry the arm "
                                "surface UNDERNEATH the cuff at all. "
                                "So the anatomical wrist is occluded "
                                "in the artwork AND absent from the "
                                "approved original. 36.5 mm must stay "
                                "ANATOMY_PRIOR permanently unless "
                                "somebody authors it as a design "
                                "decision.",
    },
    "thumb_trajectory": {
        "region": LimbRegion.THUMB,
        "authored_as": "ThumbProximal 36.0 / Intermediate 19.3 / "
                       "Distal 14.7 mm, base_f_fraction -0.336, "
                       "opposition 50 deg — "
                       "contracts/hands/lord-zyvrax.json, whose own "
                       "`anatomy_targets.justified_by` reads "
                       "'derived from this hand's own ratios; "
                       "opposition angle is a design choice'",
        "why_reference_cannot": "the thumb is not in the WRIST & HAND "
                                "callout at all, and in the "
                                "turnaround figures it is about 18 px "
                                "long. No view shows an opposed or "
                                "abducted thumb, and the brief "
                                "forbids manufacturing one by posing "
                                "an original that may be fused or "
                                "inadequately rigged.",
        "what_would_settle_it": "NOTHING ON THE SHEET. Thumb "
                                "opposition is a FUNCTIONAL "
                                "requirement, not a reference one: it "
                                "is settled by the deformation gates "
                                "in factory/motion/gates.py and by "
                                "VRChat grip requirements. It must be "
                                "declared ANATOMY_PRIOR permanently "
                                "and must never be dressed as a "
                                "reference pixel.",
    },
    "digit_segment_ratios": {
        "region": LimbRegion.INDEX,
        "also": [LimbRegion.MIDDLE, LimbRegion.LITTLE],
        "authored_as": "Index 77.2 / Middle 104.6 / Little 89.2 mm "
                       "via digit/palm 0.85, docs/r10 section 5.4",
        "why_reference_cannot": "the WRIST & HAND panel's own frame "
                                "crops the digits below the proximal "
                                "phalanges, so no fingertip is in the "
                                "sheet's only hand reference. In the "
                                "turnaround figures a 104.6 mm digit "
                                "is 39 px and one phalanx about 13 "
                                "px. docs/r10 section 11 rates digit "
                                "length 'moderate' and says the "
                                "digits are foreshortened in every "
                                "view.",
        "what_would_settle_it": "PARTIALLY: an arm-axis-aligned "
                                "orthographic dorsal and lateral hand "
                                "render from the 0.1.0 master, which "
                                "needs no posing and is therefore "
                                "admissible. Recipe views "
                                "`hand_dorsal_l` and "
                                "`hand_lateral_l`. That yields digit "
                                "LENGTHS and the MCP row. It does NOT "
                                "yield inter-digit separation: "
                                "`renders/hand_left.png` shows the "
                                "master's digits APPEARING partially "
                                "FUSED at their bases — OBSERVED in a "
                                "hash-pinned render, not measured — so "
                                "a web taken there may be measuring a "
                                "generation artefact.",
    },
    "palm_arch_and_depth": {
        "region": LimbRegion.PALM,
        "authored_as": "transverse_arch_mm 8.29 "
                       "(contracts/hands/lord-zyvrax.json "
                       "`preserve`), and a '+8-12 mm arch depth' "
                       "direction in docs/r11's PALM row",
        "why_reference_cannot": "the palmar surface appears in NO "
                                "view on this sheet. The callout is "
                                "dorsal, the turnaround hands hang "
                                "with the dorsum outward, and the "
                                "three-quarter is restricted. An arch "
                                "is a property of the surface nobody "
                                "drew.",
        "what_would_settle_it": "a PALMAR orthographic render from "
                                "the 0.1.0 master — camera placement "
                                "only, no posing, so it is "
                                "admissible, and the palmar surface "
                                "does exist in the mesh even though "
                                "no artwork shows it. Recipe view "
                                "`hand_palmar_l`. This is the ONE "
                                "entry in this table that an existing "
                                "artefact can actually settle. Until "
                                "it is run the 8.29 mm arch is an "
                                "ANATOMY_PRIOR that the hand contract "
                                "correctly marks `preserve` rather "
                                "than `target`.",
    },
    "elbow_fraction": {
        "region": LimbRegion.ELBOW,
        "authored_as": "0.55, band 0.50-0.60 "
                       "(docs/r10 section 5.2 and section 7)",
        "why_reference_cannot": "the sheet is not silent here — it "
                                "DISAGREES. docs/r10 section 5.2 "
                                "states plainly that 'the sheet reads "
                                "0.45-0.49' and keeps 0.55 anyway, "
                                "because the sheet reading moves "
                                "+/-0.05 with a +/-10 px change in "
                                "the joint height and 0.55 is the "
                                "declared target of both body "
                                "profiles. Section 11 rates elbow "
                                "position 'low' confidence.",
        "what_would_settle_it": "NOTHING ON THE REFERENCE SIDE. "
                                "`elbow_fraction` needs the "
                                "glenohumeral JOINT, which is an "
                                "interior point: no silhouette, no "
                                "render and no orthographic camera "
                                "recovers it, and the master's vest "
                                "cannot be hidden because it is "
                                "welded into the single `Mesh_0`. "
                                "This is a SKELETON quantity, so it "
                                "is settled by the rig and by the "
                                "body profiles, not by a picture. It "
                                "must be declared ANATOMY_PRIOR "
                                "permanently, with the sheet's "
                                "0.45-0.49 disagreement carried "
                                "beside it rather than dropped.",
        "note": "docs/r10 declared this contradiction openly and did "
                "not pretend 0.55 came from the sheet. The defect is "
                "NOT in docs/r10; it is that nothing downstream "
                "carries the declaration, so 0.55 is consumed as if "
                "it were reference-grounded.",
    },
    "forearm_cross_section_ellipticity": {
        "region": LimbRegion.FOREARM,
        "authored_as": "'reduced anterior-posterior depth, ~15-20% "
                       "below lateral width — conservative until "
                       "sheet extensor callout exists' "
                       "(docs/r11 FOREARM EXTENSOR MASS row)",
        "why_reference_cannot": "docs/r11 marked this SILENT on the "
                                "basis of the front and profile views "
                                "only. The BACK view does show the "
                                "extensor face and is newly admitted "
                                "here, so the SILENT verdict is "
                                "PARTIALLY OVERTURNED: an extensor "
                                "PROMINENCE is now measurable. The "
                                "ratio of depth to width still is "
                                "not, because that needs the profile "
                                "and the front to be one calibrated "
                                "camera and they are not.",
        "what_would_settle_it": "a matched-camera forearm pair from "
                                "the 0.1.0 master, aligned to the "
                                "arm's own axis. Recipe views "
                                "`forearm_dorsal_l` and "
                                "`forearm_lateral_l`. Admissible: "
                                "camera placement only.",
    },
    "deltoid_cap_depth": {
        "region": LimbRegion.DELTOID,
        "authored_as": "97.0 mm joint-axis-to-lateral-skin, crest "
                       "radius 88.4 mm at s=0.00 "
                       "(docs/r10 section 5.1 and 5.3)",
        "why_reference_cannot": "the sheet CAN and DOES supply it — "
                                "docs/r10 section 3b fits 24 contour "
                                "points to a circle at radius 40.21 "
                                "px, rms 0.62 px. This entry is here "
                                "for the opposite reason: the sheet "
                                "and the APPROVED ORIGINAL appear to "
                                "DISAGREE, and a conflict between two "
                                "design authorities is not this "
                                "package's to resolve. See "
                                "sourcelock.AUTHORITY_CONFLICTS.",
        "what_would_settle_it": "Gary. Only he can say which artefact "
                                "governs muscular volume when the "
                                "artwork and the mesh he approved "
                                "differ. The measurement that would "
                                "put a number on the disagreement is "
                                "recipe job `deltoid_circle_fit`, "
                                "which re-runs docs/r10 section 3b's "
                                "circle fit on the MASTER's own "
                                "coronal silhouette and reports it "
                                "beside the sheet's 107.4 mm.",
    },
}
