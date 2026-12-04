"""Shared machinery and the Quest budget.

THE BUDGET IS THE SDK'S, NOT OURS. Every number here was read from
``AvatarPerformanceStatLevels_Quest`` inside the installed VRChat SDK
rather than from documentation, because documentation drifts and the
asset is what the client actually enforces.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

from blender_scripts.authoring.lb_retopo import common as retopo  # noqa: E402
from blender_scripts.authoring.lb_unity import common as unity  # noqa: E402

WORK = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
OUT_DIR = WORK / "0.6.0-quest"

# Reused rather than redeclared: one definition of what is frozen.
FACE_BLEND = unity.FACE_BLEND
FROZEN_DIRS = unity.FROZEN_DIRS
ARMATURE = unity.ARMATURE
SHELL = unity.SHELL
EYE_L, EYE_R = unity.EYE_L, unity.EYE_R
TEETH_UP, TEETH_LO, TONGUE = unity.TEETH_UP, unity.TEETH_LO, unity.TONGUE
MESH_ORDER = unity.MESH_ORDER

open_face = unity.open_face
refuse_frozen = unity.refuse_frozen
frozen_manifests = unity.frozen_manifests
job_from_argv = retopo.job_from_argv
write_json = retopo.write_json
announce = retopo.announce
sha256_file = retopo.sha256_file
triangle_count = retopo.triangle_count
verts_array = retopo.verts_array
world_bounds = retopo.world_bounds

#: VRChat's Quest tiers, read from the SDK's own stat-level assets.
#: `materials` is MATERIAL SLOTS across every renderer, not unique
#: materials -- six meshes with one material each is six slots, which
#: is what the PC build actually scores.
QUEST_TIERS = {
    "excellent": {"triangles": 7500, "materials": 1, "skinned_meshes": 1,
                  "meshes": 1, "bones": 75, "texture_mb": 10},
    "good": {"triangles": 10000, "materials": 1, "skinned_meshes": 1,
             "meshes": 1, "bones": 90, "texture_mb": 18},
    "medium": {"triangles": 15000, "materials": 2, "skinned_meshes": 2,
               "meshes": 2, "bones": 150, "texture_mb": 25},
    "poor": {"triangles": 20000, "materials": 4, "skinned_meshes": 2,
             "meshes": 2, "bones": 150, "texture_mb": 40},
}

#: The tier this derivative targets.
#:
#: WHY MEDIUM AND NOT GOOD. `good` allows ONE mesh and ONE material
#: slot, which would force the mouth into the body mesh -- and the two
#: carry different shape-key sets (61 on the body, 17 on the lower
#: teeth, 19 on the tongue). Reconciling those is surgery on the face
#: rig for one tier. `medium` keeps the split exactly where the rig
#: already works:
#:
#:     mesh 1   body + both eyes      61 shape keys   1 material
#:     mesh 2   teeth + tongue        20 shape keys   1 material
#:                                   (20 BLOCKS / 19 deltas)
#:
#: This read 36 and was the only factually wrong shape-key count in
#: the tree. 36 assumed 17 + 19 with DISJOINT names; Beeruz_TeethLower's
#: names are a strict SUBSET of Beeruz_Tongue's, so the merge
#: de-duplicates. Every recorded Quest build says 20.
#:
#: The eyes already share the body material and the body atlas, so
#: folding them in costs nothing and saves two renderers.
TARGET_TIER = "medium"

#: The two groups above, by source object name.
BODY_GROUP = (SHELL, EYE_L, EYE_R)
MOUTH_GROUP = (TEETH_UP, TEETH_LO, TONGUE)

#: What the merged objects are called in the Quest deliverable.
BODY_OBJECT = "Zyvrax_Body"
MOUTH_OBJECT = "Zyvrax_Mouth"

#: Head room. Landing exactly on a threshold is landing on the wrong
#: side of it the first time anything is added, so the reducer aims
#: under the tier and the check asserts against the tier.
TRIANGLE_SAFETY = 0.97


def budget(tier: str = TARGET_TIER) -> dict:
    if tier not in QUEST_TIERS:
        raise SystemExit(
            f"unknown Quest tier {tier!r}; "
            f"known: {', '.join(QUEST_TIERS)}")
    return dict(QUEST_TIERS[tier])


def guard_output(path) -> Path:
    """Every write goes through the frozen-directory refusal."""
    return refuse_frozen(path)


def rate(measured: dict, tier: str = TARGET_TIER) -> dict:
    """Score a measurement against a tier, field by field.

    Returns the verdict AND the margin, because "it passed" without a
    margin is a number nobody can act on next time.
    """
    want = budget(tier)
    rows = {}
    unmeasured = []
    for key, limit in want.items():
        got = measured.get(key)
        if got is None:
            # NOT THE SAME AS FAILING. `texture_mb` is a runtime figure
            # only the SDK can measure inside Unity, so a Blender stage
            # cannot score it. Treating "not measured" as "over budget"
            # made a completely conforming export report itself as a
            # failure. It is surfaced instead, so it can be neither
            # mistaken for a pass nor silently dropped.
            rows[key] = {"limit": limit, "measured": None,
                         "within": None, "note": "not measured here"}
            unmeasured.append(key)
            continue
        rows[key] = {"limit": limit, "measured": got,
                     "within": got <= limit,
                     "headroom": limit - got}
    scored = [r for r in rows.values() if r.get("within") is not None]
    return {"tier": tier, "fields": rows,
            "unmeasured": unmeasured,
            "scored_fields": len(scored),
            "within_budget": bool(scored) and all(
                r["within"] for r in scored)}


# --- what decimation is not allowed to flatten ------------------------
#
# MEASURED, NOT ASSUMED. Blender's Decimate COLLAPSE modifier has a
# `vertex_group` and neither the tooltip nor the manual says which way
# round it works, so it was probed on a 3,362-triangle grid with one
# half marked, at ratio 0.5:
#
#   invert=False, factor>=0.1  ->  marked half keeps    41 / 1681
#   invert=True,  factor>=0.1  ->  marked half keeps 1,640 / 1681
#   factor=0.0                 ->  no effect at all   (901 / 780)
#
# So the group names what collapses HARDEST, and protecting a region
# means marking it and INVERTING. `vertex_group_factor` turned out to
# be a switch rather than a dial -- 0.1, 0.25, 0.5, 0.75, 0.9 and 1.0
# all produced the identical 41/1640 split. The dial is the WEIGHT:
#
#   weight 0.25 -> marked keeps 59.6%   weight 0.75 -> 82.6%
#   weight 0.50 -> 63.1%                weight 1.00 -> 97.6%
#
# which is why the protect group below is built from each vertex's own
# accumulated skin weight rather than painted 1.0 flat. Deep in a
# finger the hand bones own the vertex outright and it is protected
# outright; across the wrist that sum tapers and the protection tapers
# with it. A hard 1.0 boundary would put a density cliff exactly where
# the arm meets the hand.
#
# `q11_protect_probe` re-runs the same question on THIS body and
# records the answer beside the deliverable.
PROTECT_GROUP = "quest_protect"

#: The bones whose vertices decimation must not flatten. Hands and
#: digits because that is where the spike came from; eyes because a
#: 24x14 sphere reduced by a third reads as faceted at conversational
#: distance. FOUR digits -- `Ring` is deliberately absent.
PROTECT_DIGITS = ("Thumb", "Index", "Middle", "Little")
PROTECT_JOINTS = ("Proximal", "Intermediate", "Distal")

#: How hard to protect, as a multiplier on each vertex's own share.
#:
#: MEASURED: this is not a dial. `q11_protect_probe` swept it over
#: 0.25, 0.5, 0.75 and 1.0 and every value produced the identical
#: mesh, because the protected region is a tenth of the body and even
#: a small cost penalty makes every edge outside it cheaper. It is
#: kept as a parameter so the probe can demonstrate that, and shipped
#: at full.
PROTECT_STRENGTH = 1.0

#: Any vertex with at least this much protected-bone weight is
#: protected OUTRIGHT rather than in proportion.
#:
#: WHY, MEASURED. Protecting the digits by their own accumulated
#: weight restored every digit to the master's vertex count, and the
#: Quest tier still failed `posed_cross_digit_aspect` at 33.96 against
#: the PC master's 10.39. The faces that fail it are the interdigital
#: CROTCH, and a crotch vertex is mostly owned by the Hand -- its
#: digit share is a fraction, so it was only fractionally protected
#: and collapsed into slivers that stretch when a fist closes.
#:
#: Binarising at a low threshold pulls the crotch in at full strength
#: without pulling in the whole palm, which costs 3,509 triangles and
#: fixes nothing.
PROTECT_BINARISE_AT = 0.15


def digit_bone_names() -> set:
    """The four digits only, both sides -- no palm, no wrist."""
    names = set()
    for side in ("Left", "Right"):
        for digit in PROTECT_DIGITS:
            for joint in PROTECT_JOINTS:
                names.add(side + digit + joint)
    return names


def hand_bone_names() -> set:
    """Every bone from the wrist out, both sides."""
    return digit_bone_names() | {"LeftHand", "RightHand"}


def eye_bone_names() -> set:
    return {"LeftEye", "RightEye"}


def head_bone_names() -> set:
    """The face, as the COST side of any protection decision.

    Triangles moved into the hands come out of somewhere, and this is
    the somewhere that matters: an avatar is read at conversational
    distance by its face.
    """
    return {"Head", "Neck", "Jaw", "LeftEar1", "LeftEar2",
            "RightEar1", "RightEar2"}


def protect_bone_names() -> set:
    """WHAT THE PIPELINE ACTUALLY PROTECTS -- digits and eyes.

    CHOSEN FROM `q11_protect_probe`, at the Good body target of 9,148
    triangles, against the shipped baseline:

        plan        digit tris   hand tris   head tris   mirror
        baseline           344         798       1,666   11.81mm
        digits           1,891       2,299       1,358    6.16mm
        whole hand       1,891       5,396         552    6.16mm
        hand at 60%        646       3,236         924    9.69mm

    Protecting the DIGITS restores them to the PC master exactly --
    LeftMiddle 175 vertices, the source's own number -- and drops the
    two hands' mirror residual to the source's own 6.16mm, for 308
    head triangles. Protecting the whole HAND buys nothing more for
    the digits and costs the head two thirds of its surface, because
    the palm is 3,509 of the 5,399 hand triangles and none of the
    defect. The palm is left to collapse.

    The eyes are in here for `q6_good`, which decimates a mesh the
    eyeballs have already been merged into. On the PC body they weigh
    0 triangles, because there the eyes are still their own objects --
    which is exactly why the faceting is a Good-tier-only defect.

    NOT INCLUDED: `use_symmetry`. It was measured on this body with a
    geometry fingerprint, twice, and produced BIT-IDENTICAL meshes on
    and off. The two hands are not topologically mirrored in the
    source -- 462 left digit vertices against 499 right -- so there is
    no symmetric pairing for the option to preserve. It remains
    available in `_decimate_to` and is not switched on, because a
    switch that does nothing is worse than no switch at all.
    """
    return digit_bone_names() | eye_bone_names()


def build_protect_group(obj, bone_names, name: str = PROTECT_GROUP,
                        strength: float = PROTECT_STRENGTH,
                        binarise_at: float = PROTECT_BINARISE_AT,
                        extra_indices=None) -> dict:
    """A vertex group whose weight is the vertex's own hand/eye share.

    THE GROUP IS AN INSTRUMENT, NOT A DELIVERABLE. Strip it before
    anything else reads the mesh: a `quest_protect` weight of 1.0
    outranks every finger bone, so any code that asks a vertex for its
    strongest influence -- `q10`'s digit labelling, for one -- gets
    `quest_protect` and silently loses the whole hand.

    Returns what it marked, so the caller can report it rather than
    trust it. A vertex with no influence from `bone_names` is left OUT
    of the group entirely: Blender treats an absent vertex as weight 0,
    and adding it explicitly at 0.0 would only make the report longer.
    """
    existing = obj.vertex_groups.get(name)
    if existing is not None:
        obj.vertex_groups.remove(existing)
    group = obj.vertex_groups.new(name=name)

    present = sorted(bone_names & {g.name for g in obj.vertex_groups})
    indices = {g.index for g in obj.vertex_groups
               if g.name in bone_names}
    extra = set(extra_indices or ())
    marked = 0
    full = 0
    total = 0.0
    for vertex in obj.data.vertices:
        share = 0.0
        for element in vertex.groups:
            if element.group in indices:
                share += float(element.weight)
        if vertex.index in extra:
            share = 1.0
        if share <= 0.0:
            continue
        share = min(1.0, share)
        if binarise_at > 0.0 and share >= binarise_at:
            share = 1.0
        share *= strength
        if share <= 0.0:
            continue
        group.add([vertex.index], share, "REPLACE")
        marked += 1
        total += share
        if share >= 0.999:
            full += 1
    return {"group": name,
            "strength": strength,
            "binarise_at": binarise_at,
            "extra_vertices": len(extra),
            "source_bones": present,
            "vertices_marked": marked,
            "vertices_fully_protected": full,
            "mean_weight": round(total / marked, 4) if marked else 0.0}


def crotch_vertices(obj) -> list:
    """Vertices on a face that touches two digits at once.

    THE CROTCH, BY TOPOLOGY RATHER THAN BY WEIGHT. Protecting the
    digits by their own skin weight restored every digit to the
    master's vertex count and the Quest tier still produced a sliver
    of aspect 33.96 between two fingers in a fist, against the PC
    master's 10.39. The face that did it was
    `[150, 149, 3722]` -- and 3722 is a vertex the COLLAPSE created,
    in the palm, joining two crotch vertices. No weight rule can
    protect a vertex that does not exist yet; the fix is to hold the
    surface it would otherwise be created from.

    Small on purpose: this is a few dozen vertices where the fingers
    meet, not the palm, which is 3,509 triangles and none of the
    defect.
    """
    from blender_scripts.authoring.lb_quest import (
        q10_hand_forensics as forensics,
    )

    labels, _cross = forensics._vertex_digits(obj)
    if not any(labels):
        return []
    marked = set()
    for polygon in obj.data.polygons:
        seen = {labels[i] for i in polygon.vertices if labels[i]}
        if len(seen) > 1:
            marked.update(int(i) for i in polygon.vertices)
    return sorted(marked)


def strip_protect_group(obj, name: str = PROTECT_GROUP) -> bool:
    """Take the instrument off. Returns whether there was one."""
    group = obj.vertex_groups.get(name)
    if group is None:
        return False
    obj.vertex_groups.remove(group)
    return True


#: A face belongs to a protected region when its corners average at
#: least this much protect weight -- so a face lands on whichever side
#: of the boundary most of it lies on.
REGION_FACE_MIN = 0.5


def protect_weights(obj, name: str = PROTECT_GROUP) -> list:
    """Per-vertex weight in `name`, 0.0 where the vertex is absent."""
    group = obj.vertex_groups.get(name)
    weights = [0.0] * len(obj.data.vertices)
    if group is None:
        return weights
    index = group.index
    for vertex in obj.data.vertices:
        for element in vertex.groups:
            if element.group == index:
                weights[vertex.index] = float(element.weight)
                break
    return weights


def region_triangles(obj, weights, minimum: float = REGION_FACE_MIN) -> int:
    """How many triangles lie inside the weighted region."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    count = 0
    for tri in mesh.loop_triangles:
        if sum(weights[i] for i in tri.vertices) / 3.0 >= minimum:
            count += 1
    return count


def measure_region(obj, bone_names, minimum: float = REGION_FACE_MIN) -> int:
    """Region triangle count, with the instrument built and removed.

    MEASURED WITHOUT BINARISING, deliberately. Binarising is a
    decision about what to PROTECT; letting it into the measurement
    too would silently redraw the region every time that threshold
    moved, and every number in this wave's reports would stop being
    comparable with the one before it.
    """
    build_protect_group(obj, bone_names, strength=1.0, binarise_at=0.0)
    weights = protect_weights(obj)
    strip_protect_group(obj)
    return region_triangles(obj, weights, minimum)


# --------------------------------------------------------------------
# Where a derivative CAME FROM
# --------------------------------------------------------------------

#: Which blend each Quest stage reads, matching each stage's own
#: default. Declared here so `derive_master` can start the walk
#: without importing every stage module.
STAGE_INPUTS = {
    "q8_good_export": "q6_good.blend",
    "q6_good": "q3_textures.blend",
    "q4_export": "q3_textures.blend",
    "q3_textures": "q2_merge.blend",
    "q2_merge": "q1_reduce.blend",
}


def derive_master(out_dir, start: str = "q8_good_export") -> dict:
    """Walk a Quest stage chain back to the PC master it derives from.

    WHY THE ANDROID FBX COULD NOT BE CERTIFIED. `q8_good_export`
    recorded the FBX's own digest and nothing about where the geometry
    came from, so `certify-release` reported link 2 as UNPROVEN in
    those words: it "records the FBX's own digest and NOT the master
    it was exported from, so this FBX cannot be bound to a
    generation". The PC export has recorded `source_blend` and
    `source_sha256` since it was written; the Quest export never did,
    and a derivative that cannot name its master cannot be said to be
    at the intended generation -- which is the whole question a
    release round asks.

    DERIVED FROM THE RECORDS ON DISK, not passed in. Every stage
    already writes the blend it read and the blend it wrote, so the
    lineage is walkable: q8 <- q6 <- q3 <- q2 <- q1 <- the master. An
    argument could be typed wrong and would then bind a derivative to
    a generation it was not built from -- which is worse than
    UNPROVEN, because it looks current.

    Returns the master, its hash and the chain that was walked, or a
    row naming the link that could not be followed. It never guesses.
    """
    out_dir = Path(out_dir)
    scanned = {}

    def producer(blend: Path):
        """Which stage record, in the blend's OWN directory, says it
        wrote this file.

        SCANNED PER DIRECTORY AND NOT ONCE. A recovery writes its
        successor stages into a new directory and reads the earlier
        ones from where they already are, so the lineage crosses
        directories -- and a walk that only knew its own stopped at
        the boundary and reported an intermediate blend as the
        master, which is a wrong generation rather than a missing one.
        """
        directory = blend.parent
        if directory not in scanned:
            found = {}
            for path in sorted(directory.glob("q*.json")):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                wrote = data.get("blend")
                if wrote:
                    found[Path(wrote).resolve()] = {
                        "stage": data.get("stage") or path.stem,
                        "record": path.name,
                        "directory": directory.name,
                        "source": data.get("source_blend")}
            scanned[directory] = found
        return scanned[directory].get(blend)

    chain, seen = [], set()
    first = STAGE_INPUTS.get(start)
    cursor = (out_dir / first).resolve() if first else None
    if cursor is None:
        return {"resolved": False, "chain": chain,
                "why": f"no stage input is declared for {start!r}"}
    while True:
        if cursor in seen:
            return {"resolved": False, "chain": chain,
                    "why": f"the stage lineage loops at {cursor.name}"}
        seen.add(cursor)
        row = producer(cursor)
        if row is None:
            # No stage record anywhere claims to have written this
            # file, so it is the blend the chain came FROM: the
            # master.
            return _master_row(cursor, chain)
        chain.append({"blend": cursor.name, "stage": row["stage"],
                      "record": row["record"],
                      "directory": row["directory"]})
        if not row["source"]:
            return {"resolved": False, "chain": chain,
                    "why": f"{row['record']} records no `source_blend`,"
                           f" so the lineage stops there"}
        cursor = Path(row["source"]).resolve()


def _master_row(path, chain) -> dict:
    if not path.is_file():
        return {"resolved": False, "chain": chain,
                "why": f"the lineage names {path} and it is not there"}
    return {"resolved": True,
            "source_blend": path.as_posix(),
            "source_sha256": sha256_file(path),
            "chain": chain,
            "why": "walked from this stage's own input back through "
                   "every stage record to the first blend this "
                   "directory did not write"}
