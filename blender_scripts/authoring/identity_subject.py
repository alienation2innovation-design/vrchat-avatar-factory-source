"""Which character is open in this .blend? — the Blender-side adopter.

`factory/avatar/identity.py` answers that question over plain mappings
and deliberately imports no bpy, so it is unit-testable without
launching anything. This module is the other half: the small bridge
that turns `bpy.data.objects` into those mappings, so a Blender stage
can name its subject without inverting the dependency.

WHY THIS IS A SEPARATE FILE. Four stages need the same bridge --
`lb_correct/common.py`, `motion/shoulder_width_probe.py`,
`motion/region_freeze.py` and `lb_correct/c16_arm_silhouette.py`. A
copy in each is four places for the answer to drift, and drift is the
whole failure this campaign is repairing: `KeyError: 'Ring1.R'` was
read as proof that Zyvrax had a fifth finger and nearly deleted 150
vertices per hand, because a red test named a defect without naming a
subject.

WHAT THIS ADDS OVER THE EVIDENCE CAPTURES. `docs/r14/evidence/*/
p0_inventory.json` records `vgroups` as an integer COUNT, so the
contract's forbidden-vertex-group check has nothing to look at there
and reports nothing -- honestly, but blindly. A live Blender object
carries `obj.vertex_groups` as real NAMES, so the Ring check actually
fires here. Measured against the rig that caused the incident: 6
FORBIDDEN_BONE plus 6 FORBIDDEN_VERTEX_GROUP findings, naming
Ring1/2/3.L/R individually.

THREE MODES, AND THE CHOICE IS THE ADOPTER'S.

  `identify()` never refuses. It returns the result so a general stage
  can record its subject in its own report without gaining a new way to
  die. `region_freeze.py` is that case: it must keep comparing every
  mesh object, so identity there is provenance, not a filter.

  `select()` refuses ONLY when the subject cannot be chosen -- no
  armature, or several and none recognised. Every other finding comes
  back in the result for the caller to record. This is the mode the
  correction stages take, and the reason is a real hazard: a stage such
  as `c5_hand_repair` exists to REMOVE forbidden geometry, so a blend
  that still carries `Ring` vertex groups is its normal input. A gate
  that refused there would block the repair it was written to protect
  -- the exact failure `contracts/identity/lord-zyvrax.json` warns
  about under `unmatched_extra_bones`. Whether the Zyvrax master
  carries Ring groups is UNMEASURED: the committed captures record
  `vgroups` as a count, not names.

  `require()` refuses on ANY finding -- SystemExit carrying all of them
  at once, in the idiom `armature_of` and `_armature` already use. For
  a stage that has no business touching another character at all.

NO MODULE-LEVEL bpy IMPORT. This file is imported by host-side unit
tests that never launch Blender; `bpy` is imported inside the two
functions that actually need a scene.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from factory.avatar import identity  # noqa: E402

#: The character this factory is currently building. The CANONICAL
#: slug: `contracts/`, `manifests/` and `docs/` say `lord-zyvrax` while
#: `assets/`, `builds/_work/` and every campaign record still say
#: `lord-beeruz`, and both resolve through the contract alias list --
#: so an adopter that passes either one is right.
AVATAR_ID = "lord-zyvrax"


def _bones(obj) -> dict:
    """{bone: {"parent": name|None}} for an armature OBJECT.

    Reads `edit_bones` while the armature is in EDIT mode. `data.bones`
    is not refreshed until edit mode is left, so a stage that inspects
    its own in-progress edit would otherwise be told about the skeleton
    as it was before the edit began -- precisely the kind of stale
    answer this module exists to stop.
    """
    data = getattr(obj, "data", None)
    if data is None:
        return {}
    if getattr(obj, "mode", "") == "EDIT":
        source = getattr(data, "edit_bones", None) or data.bones
    else:
        source = data.bones
    out = {}
    for bone in source:
        parent = getattr(bone, "parent", None)
        out[bone.name] = {"parent": parent.name if parent else None}
    return out


def scene_objects(objects=None) -> list:
    """`bpy.data.objects` in the shape `identity.assert_avatar` reads.

    Deliberately the same shape `identity.from_inventory` produces from
    the committed evidence captures, so the assertion run inside
    Blender and the assertion run in the unit suite are the SAME
    assertion over the same data -- not two implementations that agree
    by inspection.
    """
    if objects is None:
        import bpy
        objects = bpy.data.objects
    rows = []
    for obj in objects:
        kind = str(getattr(obj, "type", "")).upper()
        if kind == "ARMATURE":
            rows.append({"name": obj.name, "type": "ARMATURE",
                         "bones": _bones(obj)})
        elif kind == "MESH":
            rows.append({
                "name": obj.name,
                "type": "MESH",
                "vertices": len(obj.data.vertices) if obj.data else 0,
                # Real NAMES, not a count -- this is what makes the
                # forbidden-vertex-group check able to fire at all.
                "vertex_groups": [g.name for g in obj.vertex_groups],
            })
    return rows


def identify(avatar_id: str = AVATAR_ID, objects=None,
             repo_root=None) -> dict:
    """Who is this? Reported, never refused.

    The full `identity.assert_avatar` result: `ok`, every finding, the
    two IDENTITY-grade digests, and -- the part that matters for a
    report -- WHICH armature and WHICH mesh were inspected and HOW each
    was chosen. A result that cannot say what it looked at can always
    turn out to have been about something else.
    """
    return identity.assert_avatar(
        scene_objects(objects), avatar_id,
        repo_root=Path(repo_root or REPO_ROOT))


def require(avatar_id: str = AVATAR_ID, objects=None, repo_root=None,
            what: str = "this stage") -> dict:
    """Who is this? Refuse if it is not the named character.

    Raises SystemExit listing EVERY finding, because one refusal per
    round trip is how a five-minute Blender run becomes an afternoon.
    The refusal names the armature it inspected and how it chose it, so
    a wrong answer can be recognised as a wrong SUBJECT rather than
    debugged as a wrong measurement.
    """
    result = identify(avatar_id, objects, repo_root)
    if result["ok"]:
        return result
    seen = result["inspected"]
    lines = [
        "REFUSED: {0} is for {1!r} and this file is not it.".format(
            what, result["avatar_id"]),
        "  requested as   {0!r} -> {1!r}".format(
            result["requested_as"], result["resolved_to"]),
        "  armature       {0!r} ({1})".format(
            seen["armature"], seen["armature_chosen_by"]),
        "  body mesh      {0!r} ({1})".format(
            seen["body_mesh"], seen["body_mesh_chosen_by"]),
        "  objects seen   {0}".format(seen["objects_seen"]),
        "  {0} finding(s):".format(len(result["findings"])),
    ]
    lines += ["    {0}: {1}".format(f["code"], f["message"])
              for f in result["findings"]]
    raise SystemExit("\n".join(lines))


#: Findings that mean the SUBJECT COULD NOT BE CHOSEN, as opposed to
#: findings about a subject that was chosen perfectly well. Only these
#: two make `select()` refuse, because only these two leave a caller
#: with nothing to work on.
UNSELECTABLE = (identity.NO_ARMATURE, identity.AMBIGUOUS_ARMATURE)


def select(avatar_id: str = AVATAR_ID, objects=None, repo_root=None,
           what: str = "this stage"):
    """The armature, refusing only when it cannot be CHOSEN.

    Returns `(armature_object, result)`. `result["findings"]` may be
    non-empty and that is deliberate: see the module docstring for why
    a correction stage must be allowed to open a rig that still carries
    what it was written to remove. The caller is expected to RECORD
    those findings; `carried_findings()` renders them.

    What this does refuse is the case `armature_of` got wrong: several
    armatures and no way to tell which is the subject. Taking the first
    one there is a guess wearing the clothes of an answer.
    """
    if objects is None:
        import bpy
        objects = bpy.data.objects
    pool = list(objects)
    result = identify(avatar_id, pool, repo_root)
    codes = {f["code"] for f in result["findings"]}
    blocking = codes & set(UNSELECTABLE)
    if blocking:
        raise SystemExit(
            "REFUSED: {0} cannot name its subject in this file. "
            "{1}. objects seen: {2}".format(
                what,
                "; ".join(f["message"] for f in result["findings"]
                          if f["code"] in blocking),
                result["inspected"]["objects_seen"]))
    by_name = {obj.name: obj for obj in pool}
    return by_name.get(result["inspected"]["armature"]), result


def carried_findings(result: dict) -> list:
    """One line per finding a `select()` caller chose to carry.

    Formatted for a stage to print and to drop into its own JSON, so a
    rig that is only PROBABLY the right character says so on the record
    instead of passing silently. Empty when the subject is clean.
    """
    return ["{0}: {1}".format(f["code"], f["message"])
            for f in result.get("findings") or []]


def subject(avatar_id: str = AVATAR_ID, objects=None, repo_root=None,
            what: str = "this stage"):
    """The armature and body-mesh OBJECTS, after refusing a stranger.

    Returns `(armature, body_mesh, result)` as real Blender objects,
    resolved by NAME out of the identity result. Object names are
    unique within a blend, so the name is a safe key -- unlike a BONE
    name, which is not: `LeftEye` and `RightEye` are each both a bone
    under Head and a mesh object. This resolves only against objects,
    and only after the datablock type has already been decided.
    """
    if objects is None:
        import bpy
        objects = bpy.data.objects
    pool = list(objects)
    result = require(avatar_id, pool, repo_root, what)
    by_name = {obj.name: obj for obj in pool}
    return (by_name.get(result["inspected"]["armature"]),
            by_name.get(result["inspected"]["body_mesh"]),
            result)


def digits(avatar_id: str = AVATAR_ID, repo_root=None) -> tuple:
    """Digit bone-name suffixes for ONE named character.

    `c16_arm_silhouette._digit_suffixes` globs `contracts/anatomy/*.json`
    and unions the digits of EVERY character in the repo. Today that is
    measurably the same 16 suffixes as Zyvrax alone, because all three
    anatomy contracts happen to describe the same four digits -- so
    this changes no behaviour now and closes the leak the moment a
    character with different hands is added. A silent union is how the
    next avatar's anatomy starts protecting this one's vertices.
    """
    contract = identity.find_contract(
        Path(repo_root or REPO_ROOT), avatar_id)
    spec = contract.get("digits") or {}
    names = []
    for digit in spec.get("names") or []:
        for joint in spec.get("joints") or []:
            suffix = "{0}{1}".format(digit, joint)
            if suffix not in names:
                names.append(suffix)
        if digit not in names:
            names.append(digit)
    return tuple(names)
