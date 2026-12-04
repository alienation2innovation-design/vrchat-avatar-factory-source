"""Shared machinery for the source corrections.

Everything here is reused from the Quest package rather than
redeclared: one definition of what is frozen, one Blender-side JSON
writer, one job protocol.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring import identity_subject  # noqa: E402
from blender_scripts.authoring.lb_quest import common as quest  # noqa: E402
from blender_scripts.authoring.lb_unity import common as unity  # noqa: E402

WORK = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
OUT_DIR = WORK / "0.9.0-pc-corrected"

#: The FROZEN PC master, always -- never the current one.
#:
#: MEASURED THE HARD WAY. This first read `quest.FACE_BLEND`, which
#: follows the current-master pointer. That is right for every
#: downstream stage and WRONG here: once `c3_promote` had run, the
#: correction was reading its own output as its input, so a re-run
#: corrected an already-corrected file and the previous attempt was
#: baked in permanently. The tell was `c1_tpose` reporting every
#: "before" angle as 0.0.
#:
#: A correction derives from the original or it compounds. READ ONLY:
#: `guard_output` refuses any write that lands inside a frozen
#: directory, and the driver re-hashes all eight artefacts either side.
SOURCE_BLEND = unity.FROZEN_FACE_BLEND

ARMATURE = quest.ARMATURE
SHELL = quest.SHELL
MESH_ORDER = quest.MESH_ORDER

guard_output = quest.guard_output
job_from_argv = quest.job_from_argv
write_json = quest.write_json
announce = quest.announce
triangle_count = quest.triangle_count

def resolve_source(job, default, own_output=None):
    """Which blend a correction stage reads, declared and recorded.

    THE RULE THAT MADE THIS NECESSARY. `SOURCE_BLEND` is the frozen
    original and must stay the DEFAULT, because a stage that follows
    the current-master pointer reads its own output the moment a
    promotion happens, and corrects an already-corrected file
    silently. That was measured once already; the tell was `c1_tpose`
    reporting every "before" angle as 0.0.

    But the corrections have an ORDER. The stray-weight repair has to
    happen before the T-pose re-rest, not after, or it is patching a
    183mm displacement instead of preventing it. So a stage may be
    pointed at the previous link explicitly, with `--set
    source_blend=...`, and the resolved path and its sha256 go into
    the stage's own report. Explicit is fine; implicit is what
    compounds.

    Reading a stage's own output is refused outright.
    """
    named = job.get("source_blend")
    path = Path(named) if named else Path(default)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        raise SystemExit(f"source blend missing: {path}")
    if own_output is not None:
        own = Path(own_output).resolve()
        if own == path.resolve():
            raise SystemExit(
                f"REFUSED: {path.name} is this stage's own output; a "
                f"correction that reads its own result compounds")
    return path


def source_record(path) -> dict:
    """What a stage read, so the chain is auditable from the reports."""
    import hashlib

    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest(),
            "bytes": path.stat().st_size,
            "is_frozen_original": (path.resolve()
                                   == Path(SOURCE_BLEND).resolve())}


SIDES = ("Left", "Right")

#: FOUR digits, by design. `Ring` is absent from the rig and from this
#: list, and no correction here adds a fifth.
DIGITS = ("Thumb", "Index", "Middle", "Little")

JOINTS = ("Proximal", "Intermediate", "Distal")

#: The chain whose rest pose Unity's arm muscles are centred on.
ARM_CHAIN = ("UpperArm", "LowerArm", "Hand")


def digit_of(name: str):
    """('Left', 'Middle') for LeftMiddleProximal, else None."""
    for side in SIDES:
        if not name.startswith(side):
            continue
        rest = name[len(side):]
        for digit in DIGITS:
            if rest.startswith(digit) and rest[len(digit):] in JOINTS:
                return side, digit
    return None


def side_sign(side: str) -> float:
    """+X is character LEFT in this rig, measured: LeftUpperArm points
    (0.9135, -0.1082, -0.3921) and RightUpperArm mirrors it exactly."""
    return 1.0 if side == "Left" else -1.0


def from_horizontal(direction) -> float:
    """Signed degrees between a direction and the ground plane.

    0 is a T-pose arm; negative points downward.
    """
    import math

    from mathutils import Vector

    d = Vector(direction)
    if d.length == 0:
        return 0.0
    return math.degrees(math.asin(max(-1.0, min(1.0, d.z / d.length))))


def pose_bones_to(armature, targets: dict, order) -> dict:
    """Rotate each named bone until it points at its target direction.

    PARENT-FIRST, and the view layer is updated between bones: a
    child's world matrix is only correct once its parent's change has
    propagated, so the recorded "before" angle for a child is the one
    it has already INHERITED, not the one it started the stage with.

    Shared by the correction and by its verification, so the two cannot
    drift apart -- a check that poses differently from the thing it
    checks is not a check.
    """
    import bpy
    from mathutils import Matrix

    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="POSE")

    before, after = {}, {}
    for name in order:
        pose_bone = armature.pose.bones.get(name)
        if pose_bone is None:
            raise SystemExit(f"the rig has no bone {name}")
        target = targets.get(name)
        if target is None:
            continue
        current = pose_bone.tail - pose_bone.head
        if current.length == 0:
            continue
        current = current.normalized()
        before[name] = round(from_horizontal(current), 3)

        # Shortest-arc rotation, applied about the bone's HEAD in world
        # space so the chain keeps its joint positions.
        rotation = current.rotation_difference(target).to_matrix().to_4x4()
        head = pose_bone.head.copy()
        pose_bone.matrix = (Matrix.Translation(head) @ rotation
                            @ Matrix.Translation(-head)
                            @ pose_bone.matrix)
        bpy.context.view_layer.update()

        moved = pose_bone.tail - pose_bone.head
        after[name] = round(from_horizontal(moved.normalized()), 3)

    bpy.ops.object.mode_set(mode="OBJECT")
    return {"before_from_horizontal_deg": before,
            "after_from_horizontal_deg": after}


#: The character every stage in this package corrects. Both slugs
#: resolve; this is the canonical one.
AVATAR_ID = identity_subject.AVATAR_ID


def armature_of(objects, avatar_id=None, what=None):
    """The armature belonging to the character this stage corrects.

    WAS: the first `type == "ARMATURE"` in iteration order, whatever it
    was. Twenty call sites across sixteen correction stages inherited
    that, and not one of them could say WHICH character it had just
    corrected. `KeyError: 'Ring1.R'` is what that costs: a defect named
    without a subject, read as proof that Zyvrax had a fifth finger,
    within one step of deleting 150 vertices per hand.

    The signature is unchanged and the two new arguments are optional,
    so all twenty existing calls keep working untouched. What changes
    is that the answer is now NAMED.

    DELIBERATELY `select`, NOT `require`. This refuses when the subject
    cannot be chosen -- no armature, or several with no recognised name
    -- and CARRIES every other finding instead of refusing on it. The
    reason is a hazard that a stricter gate would have caused:
    `c5_hand_repair` exists to remove forbidden geometry, so a blend
    that still carries `Ring` vertex groups is its legitimate input. A
    gate that refused there would block the repair it was written to
    protect. Whether the Zyvrax master carries Ring groups is
    UNMEASURED -- the committed captures record `vgroups` as a count,
    not as names -- so this does not bet either way.

    Carried findings are ANNOUNCED rather than swallowed. A rig that is
    only probably the right character says so on the record.
    """
    armature, result = identity_subject.select(
        avatar_id or AVATAR_ID, objects,
        repo_root=REPO_ROOT, what=what or "this correction stage")
    for line in identity_subject.carried_findings(result):
        announce(f"IDENTITY (carried, not refused): {line}")
    return armature


def identity_of(objects, avatar_id=None) -> dict:
    """The identity block a correction stage should put in its JSON.

    Names the subject, how the armature and body mesh were chosen, and
    the two IDENTITY-grade digests -- `skeleton_topology_digest`, which
    is invariant across the whole arm redesign, and
    `core_bone_set_digest`, which survives the rebuild adding twist
    bones. NOT `armature_rest_digest`: the contract grades that
    PROVENANCE ONLY, because the two captures of this same character
    agree on zero of 118 head/tail triples and differ by up to
    113.024 mm.
    """
    result = identity_subject.identify(
        avatar_id or AVATAR_ID, objects, repo_root=REPO_ROOT)
    return {
        "avatar_id": result["avatar_id"],
        "ok": result["ok"],
        "inspected": result["inspected"],
        "digests": result["digests"],
        "findings": identity_subject.carried_findings(result),
        "observations": [o["message"] for o in result["observations"]],
    }


def vertex_digit_labels(obj):
    """Per vertex: the (side, digit) whose bone dominates it, or None.

    A vertex belongs to a digit only when a DIGIT bone -- not the Hand
    -- is its strongest influence. Without that rule the palm, where
    every finger's weights overlap, reads as a web on every avatar.
    """
    names = {g.index: g.name for g in obj.vertex_groups}
    labels = [None] * len(obj.data.vertices)
    for index, vertex in enumerate(obj.data.vertices):
        best = (0.0, None)
        for element in vertex.groups:
            name = names.get(element.group)
            if name is None:
                continue
            if float(element.weight) > best[0]:
                best = (float(element.weight), name)
        if best[1] is not None:
            labels[index] = digit_of(best[1])
    return labels
