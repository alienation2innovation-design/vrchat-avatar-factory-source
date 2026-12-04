"""The eleven wrist gates, one per defect the refused candidate shipped.

Gary refused candidate 879702f1 on sight after it passed every technical
gate the integration writer ran. The audit found TWO INDEPENDENT ROOT
CAUSES and the ruling of 2026-09-24 is explicit that they must not be
collapsed into one:

  MATERIAL. `AF_EXTRA_BAND_Left` and `AF_EXTRA_BAND_Right` were debug
  materials a board-prep script created to colour-code a region map.
  They travelled from `laneA-*.blend` through the integration append
  into a shipped candidate and painted 440 and 346 faces flat orange
  over 61.7 mm and 58.3 mm of wrist. NO GATE IN THIS REPOSITORY READ
  `material_index`, so nothing refused them.

  GEOMETRY. With the debug colours gone the wrist is still wrong. The
  connector reaches 63.689 mm and 63.843 mm where the bound wrist
  authority's own loop maxes at 46.778 mm and 49.780 mm; the anatomical
  narrow point sits at s = +76.0 mm and +72.0 mm, which is DISTAL of the
  station, inside the hand; and 81 and 89 sliver or spike faces sit on
  the cuff border.

WHERE THE BOUNDS COME FROM. Gates 7 and 8 are the two that need a
number, and the ruling requires it to be REFERENCE-DERIVED. It is:
`contracts/components/lord-z/pre-authoring-geometry.json` carries
`interfaces.wrist-<side>.loop.radius_max_m`, measured from the approved
GLB (`shape_source: "approved_glb"`) by `whole_character_interfaces`,
receipted and hashed. A connector may not be wider than the widest ring
it joins, and it may not run past the bracer edge that is supposed to
hide it. Neither number is written here.

AND AN ABSENT REFERENCE IS NOT A PASS. Every gate that needs a bound
returns UNMEASURED without one. That is the whole point: the refused
candidate passed because nothing asked, and "nothing asked" must never
again read as "nothing wrong".

`register_all` is defined and NOT called -- a module-level register
makes `len(GATE_LIBRARY)` depend on import order. `factory/qa/
wholecharacter.py` carries the same note and the same reasoning.
"""
from __future__ import annotations

from factory.motion.gates import Gate
from factory.qa import wrist_measurement as _prov

#: A material name prefix that may never exist in a candidate. ONE
#: definition, shared with the Blender writers through
#: `factory.qa.wrist_measurement`, matched case-insensitively.
DEBUG_PREFIXES = _prov.DEBUG_PREFIXES

#: The four ownership roles the ruling requires to be explicit. Every
#: visible face belongs to exactly one of them.
OWNERSHIP_ROLES = _prov.OWNERSHIP_ROLES


def _is_debug(name) -> bool:
    return _prov.is_debug_material(name)


def _measured(check, keys, declarations=()):
    """PROVENANCE DECIDES WHAT A NUMBER MEANS.

    A gate that reads a measurement answers only when the measurement is
    tagged OBSERVED (with its source hash, frame, units and instrument)
    or INFERRED from tagged inputs. Untagged, UNMEASURED or malformed ->
    UNMEASURED. DECLARED -> may FAIL, never PASS. See
    `factory.qa.wrist_measurement` for the four tags.

    The wrist writer used to hand gate 5 the literal ``0`` for connector
    faces nothing had counted, and gate 5 read it as clean.
    """
    return _prov.guard(check, keys, declarations)


# -- 1 ----------------------------------------------------------------
def _no_af_extra_material(values):
    """Not "owns no faces" -- may not EXIST. A slot carrying nothing
    today is a slot a later append can fill.

    EVERY debug prefix, not only `AF_EXTRA_`: debug colouring is a
    render override and never a candidate material, and a board-prep
    `STATION_RED_*` colour is the same defect under another name."""
    names = list(values["material_names"])
    offenders = sorted(n for n in names if _is_debug(n))
    return not offenders, offenders, 0


# -- 2 ----------------------------------------------------------------
def _no_debug_material_owns_visible_faces(values):
    counts = dict(values["visible_faces_by_material"])
    owned = {n: int(c) for n, c in counts.items() if _is_debug(n) and int(c)}
    return not owned, owned, 0


# -- 3 ----------------------------------------------------------------
def _every_visible_face_has_an_owner(values):
    """The refused candidate carried EIGHT slots and slot 3 was empty.

    An empty slot is not harmless: Blender assigns it to any face whose
    `material_index` points there, and such a face renders with the
    viewport default, which is neither the body nor a declared debug
    colour and so survives a name-based census.
    """
    unowned = int(values["visible_faces_without_material"])
    empty = int(values["empty_material_slots"])
    return (unowned == 0 and empty == 0), {"unowned_faces": unowned,
                                           "empty_slots": empty}, 0


# -- 4 ----------------------------------------------------------------
def _ownership_is_explicit(values):
    """Every visible face maps to exactly one of the four roles.

    A face nobody claimed is the failure mode this gate exists for: the
    debug band was, by role, nothing at all, and a census that only
    counts what it recognises reports a clean wrist.
    """
    declared = dict(values["material_roles"])
    counts = dict(values["visible_faces_by_material"])
    missing_role = sorted(n for n, c in counts.items()
                          if int(c) and n not in declared)
    bad_role = sorted({str(r) for n, r in declared.items()
                       if str(r) not in OWNERSHIP_ROLES})
    offenders = {"materials_with_no_declared_role": missing_role,
                 "roles_outside_the_four": bad_role}
    return (not missing_role and not bad_role), offenders, 0


# -- 5 ----------------------------------------------------------------
def _no_connector_face_visible_outside_the_bracer(values):
    """The connector is STRUCTURE. It is allowed to exist and it is not
    allowed to be seen."""
    n = int(values["connector_faces_visible_outside_bracer"])
    return n == 0, n, 0


# -- 6 ----------------------------------------------------------------
def _wrist_is_the_local_narrow_point(values):
    """The narrow point must sit INSIDE the bracer window.

    On the refused candidate it sat at s = +76.0 mm (Left) and +72.0 mm
    (Right) -- distal of the station, inside the hand -- which is the
    measured form of Gary's "balloons outward instead of narrowing
    anatomically".
    """
    s = float(values["narrow_point_s_mm"])
    window = values["bracer_window_s_mm"]
    if not window or len(window) != 2:
        return None, {"narrow_point_s_mm": s,
                      "bracer_window_s_mm": None}, None
    lo, hi = float(window[0]), float(window[1])
    return (lo <= s <= hi), {"narrow_point_s_mm": round(s, 3),
                             "bracer_window_s_mm": [lo, hi]}, [lo, hi]


# -- 7 ----------------------------------------------------------------
def _connector_radius_within_reference(values):
    """The bound is the widest ring the connector joins, and it comes
    from the approved surface, not from this file."""
    r = float(values["connector_max_radius_mm"])
    ref = values.get("reference_max_radius_mm")
    if ref is None:
        return None, {"connector_max_radius_mm": round(r, 3),
                      "reference_max_radius_mm": None}, None
    ref = float(ref)
    return r <= ref, {"connector_max_radius_mm": round(r, 3),
                      "reference_max_radius_mm": round(ref, 3),
                      "excess_mm": round(r - ref, 3)}, ref


# -- 8 ----------------------------------------------------------------
def _connector_length_within_reference(values):
    """The connector may not run past the bracer edge meant to hide it."""
    length = float(values["connector_axial_length_mm"])
    ref = values.get("reference_axial_bound_mm")
    if ref is None:
        return None, {"connector_axial_length_mm": round(length, 3),
                      "reference_axial_bound_mm": None}, None
    ref = float(ref)
    return length <= ref, {"connector_axial_length_mm": round(length, 3),
                           "reference_axial_bound_mm": round(ref, 3),
                           "excess_mm": round(length - ref, 3)}, ref


# -- 9 ----------------------------------------------------------------
def _zero_cuff_border_slivers(values):
    n = int(values["cuff_border_sliver_faces"])
    return n == 0, n, 0


# -- 10 ---------------------------------------------------------------
def _matched_close_camera_comparison(values):
    """A comparison is FILES THAT WERE OPENED, not labels that were written.

    The refused review packet compared the candidate against the
    PREVIOUS candidate and against the approved GLB; Gary's designated
    final target was not in it at all. Its replacement then answered
    this gate from metadata -- a sheet whose name contained "target",
    the bound digest copied from a constant, and three equal camera ids
    the packet wrote itself -- and passed with a target file that did
    not exist.

    So `factory.qa.reviewevidence.verify_comparison` re-derives all of
    it: the target is opened and must hash to the bound rank-1 digest;
    the candidate close-up is opened, hashed, and bound through its
    render receipt to the sha256 of the candidate .blend under review;
    and the receipt's own camera must frame the contract-bound region
    as a close-up. The target is REFERENCE-ONLY appearance authority
    and has no camera: any camera claimed for it refuses.
    """
    from factory.qa import reviewevidence as RE
    ok, measured = RE.verify_comparison(values["close_camera_comparison"])
    return ok, measured, 0


# -- 12 ---------------------------------------------------------------
def _no_degenerate_uv_faces(values):
    """A face with zero UV area samples ONE TEXEL, however large it is.

    Found by STEP 1 on 2026-09-24, and NOT one of the eleven Gary named
    -- it was invisible until the debug material came off. 1,040 faces
    (560 Left, 480 Right) collapse to exactly UV (0, 0), spanning
    s = -9.33 mm to +74.5 mm and carrying 39,165 mm2 of surface. The
    texel they all land on reads base (0.0824, 0.0588, 0.1608) and
    METALLIC 0.9961, so that whole area renders as flat pale metal
    against the review world. That is the cream band in the STEP 1
    boards, and no material assignment can fix it.
    """
    n = int(values["degenerate_uv_faces"])
    return n == 0, n, 0


# -- 11 ---------------------------------------------------------------
def _distant_match_cannot_approve_a_failed_closeup(values):
    """RECORD != LIVE STATE, in its visual form.

    A full-character front render matching the target says nothing about
    a wrist two pixels wide in that frame. This gate refuses whenever
    ANY close-up verdict is FAIL, however good the distant match is, and
    it is UNMEASURED -- never PASS -- when no close-up was judged at all.

    A PASS close-up counts only when it is BOUND: its `evidence` must
    open, hash and bind to one candidate through the render receipt and
    frame its region as a close-up (`reviewevidence.verify_closeup`). A
    PASS whose image is distant, or of another candidate, or not the
    bytes its receipt rendered, REFUSES -- it is a distant match wearing
    a close-up's name. A PASS with no evidence at all is a record, not a
    close-up, and leaves the gate UNMEASURED.
    """
    from factory.qa import reviewevidence as RE
    distant = values["distant_match"]
    verdicts = list(values["closeup_verdicts"])
    if not verdicts:
        return None, {"distant_match": distant, "closeup_verdicts": [],
                      "why": "no close-up was judged; a distant match "
                             "cannot stand in for one"}, None
    failed = [v for v in verdicts if str(v.get("verdict")).upper() != "PASS"]
    unbound, refused, candidates = [], [], set()
    for v in verdicts:
        if v in failed:
            continue
        if not v.get("evidence"):
            unbound.append(v.get("region"))
            continue
        record, refusals = RE.verify_closeup(v["evidence"], v.get("region"))
        sha = (record.get("candidate_blend") or {}).get("sha256")
        if sha:
            candidates.add(sha)
        if refusals:
            refused.append({"region": v.get("region"),
                            "refusals": refusals})
    measured = {"distant_match": distant,
                "failed_closeups": [v.get("region") for v in failed],
                "refused_closeup_evidence": refused,
                "unbound_closeups": unbound,
                "candidates": sorted(candidates)}
    if len(candidates) > 1:
        refused.append({"region": None, "refusals": [
            "close-up verdicts are bound to %d different candidates"
            % len(candidates)]})
    if failed or refused:
        return False, measured, 0
    if unbound:
        measured["why"] = ("a PASS close-up with no opened evidence is a "
                           "record, not a close-up")
        return None, measured, None
    return True, measured, 0


def _build_gates():
    return (
        Gate("no_af_extra_material_in_a_candidate",
             "no material whose name begins AF_EXTRA_ -- or any other "
             "debug prefix -- may EXIST in a candidate; debug colouring "
             "is a render override only. AF_EXTRA_BAND_Left and "
             "AF_EXTRA_BAND_Right were "
             "created by a board-prep script to colour-code a region map "
             "and shipped inside candidate 879702f1.",
             ["material_names"], kind="custom",
             optional=("provenance",),
             check=_measured(_no_af_extra_material, ("material_names",)),
             fails_on={"879702f1 (the refused wrist candidate)": 2},
             unit="materials", absolute=True,
             absolute_why="zero is zero; a debug material is not a "
                          "fraction of a body",
             anatomy_scaled=False),
        Gate("no_debug_material_owns_visible_faces",
             "no material with a known debug prefix may own a visible "
             "face. 786 faces -- 440 Left, 346 Right -- rendered flat "
             "orange over 61.7 mm and 58.3 mm of wrist.",
             ["visible_faces_by_material"], kind="custom",
             optional=("provenance",),
             check=_measured(_no_debug_material_owns_visible_faces,
                             ("visible_faces_by_material",)),
             fails_on={"879702f1 Left 440 + Right 346": 786},
             unit="faces", absolute=True,
             absolute_why="zero is zero", anatomy_scaled=False),
        Gate("every_visible_face_has_a_declared_material_owner",
             "no visible face without a material and no empty material "
             "slot. The refused candidate carried eight slots and slot 3 "
             "was empty; a face pointing there renders as neither body "
             "nor a named debug colour, so a name census misses it.",
             ["visible_faces_without_material", "empty_material_slots"],
             kind="custom", optional=("provenance",),
             check=_measured(_every_visible_face_has_an_owner,
                             ("visible_faces_without_material",
                              "empty_material_slots")),
             fails_on={"879702f1 (one empty slot)": 1},
             unit="faces and slots", absolute=True,
             absolute_why="zero is zero", anatomy_scaled=False),
        Gate("body_connector_hand_and_bracer_ownership_is_explicit",
             "every visible face maps to exactly one declared role among "
             "body, connector, hand and bracer. The debug band had no "
             "role at all, and a census that counts only what it "
             "recognises reports a clean wrist.",
             ["material_roles", "visible_faces_by_material"],
             kind="custom", optional=("provenance",),
             check=_measured(_ownership_is_explicit,
                             ("visible_faces_by_material",),
                             declarations=("material_roles",)),
             fails_on={"879702f1 (AF_EXTRA_BAND_* have no role)": 2},
             unit="materials", absolute=True,
             absolute_why="an undeclared owner is undeclared at any "
                          "avatar size",
             anatomy_scaled=False),
        Gate("no_structural_connector_face_visible_outside_the_bracer",
             "the connector is structure. It may exist and it may not be "
             "seen: every connector face must lie under the bracer.",
             ["connector_faces_visible_outside_bracer"], kind="custom",
             optional=("provenance",),
             check=_measured(_no_connector_face_visible_outside_the_bracer,
                             ("connector_faces_visible_outside_bracer",)),
             fails_on={"879702f1 (the 58-62 mm exposed band)": 786},
             unit="faces", absolute=True,
             absolute_why="zero is zero", anatomy_scaled=False),
        Gate("wrist_is_the_local_narrow_point_beneath_the_cuff",
             "the anatomical narrow point must sit inside the bracer "
             "window. On 879702f1 it sat at s = +76.0 mm Left and "
             "+72.0 mm Right -- distal of the station, inside the hand.",
             ["narrow_point_s_mm", "bracer_window_s_mm"], kind="custom",
             optional=("provenance",),
             check=_measured(_wrist_is_the_local_narrow_point,
                             ("narrow_point_s_mm", "bracer_window_s_mm")),
             fails_on={"879702f1 Left": 76.0, "879702f1 Right": 72.0},
             unit="mm along the limb axis", absolute=True,
             absolute_why="a station is a position in millimetres on "
                          "this limb, already the avatar's own scale",
             anatomy_scaled=False),
        Gate("connector_max_radius_within_its_reference_bound",
             "the connector may not be wider than the widest ring it "
             "joins. The bound is radius_max_m on the bound wrist "
             "authority, measured from the approved GLB -- 46.778 mm "
             "Left and 49.780 mm Right. 879702f1 measured 63.689 and "
             "63.843. An absent reference is UNMEASURED, never a pass.",
             ["connector_max_radius_mm"], kind="custom",
             optional=("reference_max_radius_mm", "provenance"),
             check=_measured(_connector_radius_within_reference,
                             ("connector_max_radius_mm",
                              "reference_max_radius_mm")),
             fails_on={"879702f1 Left": 63.689, "879702f1 Right": 63.843},
             unit="mm", absolute=True,
             absolute_why="the bound is this avatar's own measured "
                          "loop, so the comparison is already scaled",
             anatomy_scaled=False),
        Gate("connector_axial_length_within_its_reference_bound",
             "the connector may not run past the bracer edge meant to "
             "conceal it. 879702f1 measured 28.113 mm Left and 28.166 mm "
             "Right, which is the construction constant 2 x COLLAR_M "
             "restated rather than a fit to anything.",
             ["connector_axial_length_mm"], kind="custom",
             optional=("reference_axial_bound_mm", "provenance"),
             check=_measured(_connector_length_within_reference,
                             ("connector_axial_length_mm",
                              "reference_axial_bound_mm")),
             fails_on={"879702f1 Left": 28.113, "879702f1 Right": 28.166},
             unit="mm", absolute=True,
             absolute_why="the bound is the measured bracer coverage on "
                          "this limb",
             anatomy_scaled=False),
        Gate("zero_cuff_border_sliver_or_spike_faces",
             "no face on the cuff border whose longest edge is eight "
             "times its shortest or whose area is under 0.02 mm2. "
             "879702f1 carried 81 Left and 89 Right.",
             ["cuff_border_sliver_faces"], kind="custom",
             optional=("provenance",),
             check=_measured(_zero_cuff_border_slivers,
                             ("cuff_border_sliver_faces",)),
             fails_on={"879702f1 Left": 81, "879702f1 Right": 89},
             unit="faces", absolute=True,
             absolute_why="zero is zero", anatomy_scaled=False),
        Gate("matched_close_camera_target_comparison_is_present",
             "the packet must carry the bound target and a candidate "
             "close-up as OPENED, HASHED files: the target hashing to the "
             "bound rank-1 digest and presented as reference-only "
             "appearance authority (it is one generated image and has no "
             "camera), the close-up bound through its render receipt to "
             "the candidate .blend under review and framing the "
             "contract-bound region. The refused packet compared "
             "candidate against previous candidate and the approved GLB; "
             "its replacement passed with a target file that did not "
             "exist.",
             ["close_camera_comparison"], kind="custom",
             check=_matched_close_camera_comparison,
             fails_on={"the 879702f1 review packet": 0,
                       "a packet naming a target file that does not "
                       "exist": 0},
             unit="unverified evidence", absolute=True,
             absolute_why="a missing view is missing at any scale",
             anatomy_scaled=False),
        Gate("a_distant_match_cannot_approve_a_failed_closeup",
             "a full-character front render matching the target says "
             "nothing about a wrist two pixels wide in that frame. Any "
             "FAIL close-up fails this gate whatever the distant match "
             "shows, a PASS close-up whose opened evidence is distant or "
             "of another candidate fails it, and no bound close-up at "
             "all is UNMEASURED, never PASS.",
             ["distant_match", "closeup_verdicts"], kind="custom",
             check=_distant_match_cannot_approve_a_failed_closeup,
             fails_on={"a green full-front beside a refused wrist": 1},
             unit="failed close-ups", absolute=True,
             absolute_why="a failed close-up is failed at any avatar "
                          "size",
             anatomy_scaled=False),
        # -- BEYOND THE ELEVEN -------------------------------------
        # Gary's ruling named eleven. STEP 1 found a twelfth defect
        # class that none of the eleven can see, because it is neither
        # a material nor a shape: the constructed band carries no UVs
        # at all. It is added here rather than reported and dropped,
        # and it is marked so the addition is legible.
        Gate("zero_degenerate_uv_faces_in_the_wrist_band",
             "no visible face may have zero UV area. 1,040 faces -- 560 "
             "Left, 480 Right, 39,165 mm2 -- collapse to exactly UV "
             "(0, 0) and all sample one texel whose metallic is 0.9961, "
             "which is why they render as flat pale metal. NOT one of "
             "the eleven the ruling named: it was hidden under the "
             "debug material and STEP 1 exposed it.",
             ["degenerate_uv_faces"], kind="custom",
             optional=("provenance",),
             check=_measured(_no_degenerate_uv_faces,
                             ("degenerate_uv_faces",)),
             fails_on={"879702f1 Left": 560, "879702f1 Right": 480,
                       "the material-only diagnostic (unchanged)": 1040},
             unit="faces", absolute=True,
             absolute_why="zero is zero", anatomy_scaled=False),
    )


GATES = _build_gates()

#: By name, for a contract to select from.
BY_NAME = {gate.name: gate for gate in GATES}

#: The names, so a pipeline node can require them as a set.
REGISTERED_GATE_NAMES = tuple(gate.name for gate in GATES)


def register_all(replace: bool = False):
    """Add every wrist gate to the live library. A CALL, never an
    import side effect -- see the module docstring."""
    from factory.motion import gates as library
    return [library.register(gate, replace=replace) for gate in GATES]


def evaluate(values, gates=None):
    """Every wrist gate's verdict against one values document."""
    return [gate.evaluate(values) for gate in (gates or GATES)]
