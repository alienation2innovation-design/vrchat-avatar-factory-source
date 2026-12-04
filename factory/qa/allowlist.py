"""One logical subject per tile. Never two subjects in one scene.

WRITTEN AFTER I CONTAMINATED A BOARD AND SHOWED IT TO GARY. The hand
tiles I presented as evidence had the opposite arm and most of a torso in
them, because `frame_all_objects()` un-hides every mesh in the file and
nothing said which objects the tile was of. I had already written a gate
named `render_subjects_are_an_allow_list` and then rendered without one.

THE OBVIOUS REPAIR IS WRONG. "Exactly one object per tile" would refuse
the candidate character, which legitimately is a body, two eyes, two
tooth strips and a tongue. So the rule is two levels, and this module is
the first of them:

  A SUBJECT is a named set of objects that together are ONE thing to look
  at. A subject may hold many objects. What a tile may never hold is a
  SECOND SUBJECT.

  A BOARD (`factory/qa/boardevidence.py`) pairs two SEPARATELY RENDERED
  tiles and proves they went through the same camera. The target and the
  candidate are never in one scene, because a comparison whose two halves
  share a light, a shadow catcher or a depth buffer has stopped being a
  comparison.

MEMBERSHIP IS DECLARED, NEVER GUESSED. `subject_of` is supplied by the
caller and every object in frame must appear in it. This is not
fastidiousness: a deny-list-by-prefix selector is exactly what UN-HID two
surviving 1,959,522-face master instances and rendered four arms. An
object nobody claimed is a refusal, not a default.

This module has no `bpy` and no avatar name in it.
"""
from __future__ import annotations

#: The two things a Lord Z board ever looks at.
SUBJECTS = ("meshy-target", "candidate")

#: tile -> how many objects the subject may show there. None means "any",
#: which is the honest answer for a character: the count is whatever the
#: design needs, and pinning it would be a fake constraint. The counted
#: tiles are the ones where a second object is always contamination.
TILE_RULES = {
    "whole-character": None,
    "head": None,
    "body": None,
    "hand": 1,
    "ear": 1,
    # A cross-section is FRAMING, not a count. The neck section of the
    # candidate legitimately shows body + eyes + teeth + tongue, because
    # that is the one subject; what makes the tile a cross-section is the
    # camera and the curve on it. Tried `1` first and it refused the real
    # character, which is the same mistake "exactly one object per tile"
    # was.
    "cross-section": None,
}

#: AN ANNOTATION IS NOT A SECOND SUBJECT OBJECT. A cross-section
#: diagnostic draws the selected seam curve ON the surface it was cut
#: from; that is one hand with a line on it, not two hands. So a declared
#: annotation is exempt from the COUNT and from nothing else: it must
#: still be on the allow-list, it must still belong to this subject, and
#: an object that simply appears in frame is still a refusal.
#:
#: The exemption is narrow on purpose. The contaminated hand board was
#: real geometry from the same subject, and calling it an annotation
#: would have excused it -- which is why an annotation must be NAMED by
#: the caller rather than recognised by a prefix.


class AllowListError(ValueError):
    """A render that cannot name its subjects may not start."""


def _other(subject: str) -> str:
    return next(name for name in SUBJECTS if name != subject)


def refusals(allowed, visible, *, subject, tile, subject_of,
             annotations=()) -> list:
    """Every reason this tile is not a picture of one subject, or [].

    `allowed`  -- the object names the caller declared for this tile.
    `visible`  -- the object names actually visible when the shutter
                  opened, read back from the scene AFTER hiding.
    `subject_of` -- {object name: subject name}, declared by the caller.
    `annotations` -- objects the caller DECLARES as measurement overlays.
                  Exempt from the count and from nothing else.
    """
    problems: list = []
    if allowed is None:
        return ["no allow-list was supplied; a render that cannot name its "
                "subjects may not start"]
    if subject not in SUBJECTS:
        problems.append(f"{subject!r} is not a subject; the subjects are "
                        f"{list(SUBJECTS)}")
    if tile not in TILE_RULES:
        problems.append(f"{tile!r} is not a tile; the tiles are "
                        f"{sorted(TILE_RULES)}")
    if problems:
        return problems

    allowed = list(dict.fromkeys(str(name) for name in allowed))
    visible = list(dict.fromkeys(str(name) for name in visible))
    owners = dict(subject_of or {})
    other = _other(subject)

    # Membership first: an unclaimed object cannot be checked against
    # anything, and guessing its owner from its name is the defect.
    for name in allowed + visible:
        if name not in owners:
            problems.append(
                f"{name!r} has no declared owner; subject membership is "
                f"declared, never inferred from a name")

    intruders = sorted({name for name in allowed + visible
                        if owners.get(name) == other})
    if intruders:
        problems.append(
            f"two subjects in one scene: {intruders} belong to {other!r} "
            f"and this tile is of {subject!r}. Render them separately and "
            f"pair the tiles in a board manifest")

    for name in visible:
        if name not in allowed:
            problems.append(
                f"{name!r} was visible and is not on the allow-list")
    for name in allowed:
        if name not in visible:
            problems.append(
                f"{name!r} is on the allow-list and did not render")

    marks = {str(name) for name in annotations or ()}
    for name in sorted(marks - set(allowed)):
        problems.append(
            f"{name!r} is declared an annotation and is not on the "
            f"allow-list; the exemption is from the COUNT, not from the "
            f"list")

    limit = TILE_RULES.get(tile)
    counted = [name for name in visible if name not in marks]
    if limit is not None and len(counted) != limit:
        problems.append(
            f"a {tile!r} tile shows exactly one object; this one shows "
            f"{len(counted)}: {sorted(counted)}"
            + (f" (annotations {sorted(marks)} excluded)" if marks else ""))
    return problems


def require(allowed, visible, *, subject, tile, subject_of,
            annotations=()):
    """`refusals`, raising. Returns the visible set it accepted."""
    problems = refusals(allowed, visible, subject=subject, tile=tile,
                        subject_of=subject_of, annotations=annotations)
    if problems:
        raise AllowListError("; ".join(problems))
    return sorted(str(name) for name in visible)


# --- the logical subject of an OPENED FILE -------------------------------
#
# WRITTEN AFTER A WORK FILE RENDERED AS THE CANDIDATE. `scene_subject`
# used to return every mesh in the file and DECLARE it the subject, which
# made `subject_of` a fabrication: opening the local-repair work file
# (candidate + welded master + the shipped body + Blender's default Cube)
# produced a "candidate" tile of nine meshes, and the picture was the
# cube. The declaration below is explicit: the caller names the objects
# that ARE the subject, or the file must hold nothing but that subject.

#: Objects Blender's factory startup puts in a file. Never a subject.
FACTORY_DEFAULTS = ("Cube",)

#: The object that MARKS each subject's presence in a work file. Finding
#: the other subject's marker in a scene is two subjects in one scene.
SUBJECT_MARKERS = {"meshy-target": ("af_master",),
                   "candidate": ("af_candidate",)}

#: A locked rollback copy is preserved bytes, not something to look at.
ROLLBACK_SUFFIX = "_LOCKED"


def _foreign_reason(name: str, subject: str):
    if name in FACTORY_DEFAULTS:
        return "a Blender factory-default object"
    if name.endswith(ROLLBACK_SUFFIX):
        return "a locked rollback copy"
    other = _other(subject)
    if name in SUBJECT_MARKERS.get(other, ()):
        return f"the {other!r} subject's marker object"
    return None


def logical_subject(subject: str, mesh_names, declared=None) -> dict:
    """Which meshes of an opened file ARE `subject`, or a refusal.

    `mesh_names` -- every mesh object in the file, read from the scene.
    `declared`   -- the allow-list the caller derived from the subject's
                    provenance, or None for a file that holds ONE subject
                    and nothing else (a GLB imported into an empty scene).

    Returns {"allow_list", "subject_of", "excluded", "mode"}. Raises
    AllowListError when the file cannot honestly be read as one subject:
    a declared object that is not in the file, a declared object that is
    foreign, or -- with no declaration -- any foreign object at all.
    """
    if subject not in SUBJECTS:
        raise AllowListError(f"{subject!r} is not a subject; the subjects "
                             f"are {list(SUBJECTS)}")
    present = list(dict.fromkeys(str(n) for n in mesh_names))
    problems: list = []
    if declared is None:
        foreign = {n: _foreign_reason(n, subject) for n in present}
        foreign = {n: why for n, why in foreign.items() if why}
        if foreign:
            problems.append(
                f"the file is not one {subject!r}: "
                + "; ".join(f"{n!r} is {why}" for n, why in sorted(foreign.items()))
                + ". Name the subject's objects explicitly")
        if not present:
            problems.append("the file holds no mesh at all")
        if problems:
            raise AllowListError("; ".join(problems))
        return {"allow_list": sorted(present),
                "subject_of": {n: subject for n in present},
                "excluded": {}, "mode": "single-subject-file"}

    wanted = list(dict.fromkeys(str(n) for n in declared))
    if not wanted:
        problems.append("an empty allow-list names no subject")
    for name in wanted:
        if name not in present:
            problems.append(f"{name!r} is declared and is not a mesh in "
                            f"the file")
        why = _foreign_reason(name, subject)
        if why:
            problems.append(f"{name!r} is declared as {subject!r} and is "
                            f"{why}")
    if problems:
        raise AllowListError("; ".join(problems))
    excluded = {n: (_foreign_reason(n, subject) or "not declared as "
                    f"{subject!r}") for n in present if n not in wanted}
    return {"allow_list": sorted(wanted),
            "subject_of": {n: subject for n in wanted},
            "excluded": excluded, "mode": "declared"}
