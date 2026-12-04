"""C6 -- are the eyes actually recessed, and where does the gaze point?

WHY THIS EXISTS RATHER THAN REUSING `f0_landmarks`. The recession
everyone has been quoting -- 4.571mm left, 5.434mm right -- is
`lid_min_radius - eyeball_radius`: the closest eyelid vertex measured
as a RADIUS about the eye centre, minus the ball's radius. That is a
proxy. It answers "how far out does the nearest lid vertex sit" and
not "does the cornea sit behind the face", which is the thing that
looks sunken. The two differ by however much the lid is off the gaze
axis, and nobody has measured that.

So this casts rays instead:

  * from the eye PIVOT along the eye's own forward, into the eyeball
    mesh -- the true corneal apex, rather than a nominal 23.004mm;
  * the same ray into the head shell -- if it hits, the cornea is
    behind skin on the gaze axis, which is not "sunken", it is
    occluded;
  * the eyelid margin ring, projected onto the same axis, giving the
    APERTURE PLANE. Recession is then the signed distance from the
    apex to that plane: positive means the cornea sits behind the
    opening, which is what reads as sunken.

It also measures what the correction will have to preserve or move:
the rest divergence of each eye off straight ahead, the aperture the
iris has to travel inside, the eyeball mesh origin against its own
bone, the eyeball's triangle count per build, and the lid-follow shape
keys against the travel their own geometry demands.

EVERY NUMBER IS PER SIDE AND MIRRORED. The sockets are known to be
topologically asymmetric -- 48 rim vertices against 54 -- so a single
averaged figure would hide the thing most likely to read as wrong.

READ-ONLY. Opens each build, measures, writes one JSON.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

from blender_scripts.authoring.lb_correct import common  # noqa: E402
from blender_scripts.authoring.lb_face import faceops  # noqa: E402
from blender_scripts.authoring.lb_quest import common as quest  # noqa: E402

#: Straight ahead, in this rig's world frame: -Y is forward, Z is up.
FORWARD = Vector((0.0, -1.0, 0.0))

#: The gaze limits the descriptor ships, used to size the travel the
#: lid-follow shapes are asked for. Read from the manifest so this
#: cannot drift away from what is actually published.
MANIFEST = REPO_ROOT / "manifests" / "lord-zyvrax.json"

SIDES = ("Left", "Right")


def _limits() -> dict:
    import json

    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return data["descriptor"]["eye_look"]["limits"]


def _bone_frame(armature, name):
    bone = armature.data.bones.get(name)
    if bone is None:
        return None
    head = armature.matrix_world @ Vector(bone.head_local)
    tail = armature.matrix_world @ Vector(bone.tail_local)
    direction = tail - head
    if direction.length == 0:
        return None
    return head, direction.normalized(), direction.length


def _angles(direction: Vector, sign: float) -> dict:
    """How far off straight ahead this eye rests.

    OUTWARD IS SIGNED BY SIDE. +X is character left on this rig, so a
    left eye pointing at +X and a right eye pointing at -X are the
    same defect, and averaging their raw x would report zero.
    """
    horizontal = Vector((direction.x, direction.y, 0.0))
    outward = 0.0
    if horizontal.length > 0:
        horizontal = horizontal.normalized()
        outward = math.degrees(math.atan2(sign * horizontal.x,
                                          -horizontal.y))
    elevation = math.degrees(math.asin(
        max(-1.0, min(1.0, direction.z))))
    return {"outward_deg": round(outward, 4),
            "elevation_deg": round(elevation, 4),
            "off_straight_deg": round(math.degrees(math.acos(
                max(-1.0, min(1.0, direction.dot(FORWARD))))), 4)}


def _ray(obj, origin: Vector, direction: Vector):
    """Cast in the object's own space; return (hit, distance, point)."""
    inverse = obj.matrix_world.inverted()
    local_origin = inverse @ origin
    local_dir = (inverse.to_3x3() @ direction).normalized()
    hit, location, _normal, index = obj.ray_cast(local_origin,
                                                 local_dir)
    if not hit:
        return {"hit": False}
    world = obj.matrix_world @ location
    return {"hit": True, "index": int(index),
            "distance_mm": round((world - origin).length * 1000.0, 4),
            "point": [round(float(c), 6) for c in world]}


#: Angles off the gaze axis at which the surrounding face is sampled.
#: "Sunken" can mean two different things and they need separating:
#: the cornea sitting behind the LID OPENING, and the whole eye
#: sitting in a deep socket behind the BROW AND CHEEK. The first is
#: measured by the aperture plane; this is the second.
SOCKET_ANGLES = (30.0, 45.0, 60.0)
SOCKET_AZIMUTHS = 12


def _socket_wall(shell, pivot: Vector, direction: Vector) -> dict:
    """Where the face around the eye sits, along the gaze axis.

    Rays are fired in cones around the eye's forward and every hit is
    projected back onto that forward. If the brow and cheek project
    further forward than the cornea does, the eye sits in a well and
    reads as deep-set however flush it is with its own eyelids.
    """
    up = Vector((0.0, 0.0, 1.0))
    across = direction.cross(up)
    if across.length == 0:
        across = Vector((1.0, 0.0, 0.0))
    across = across.normalized()
    up = across.cross(direction).normalized()

    rows = {}
    for angle in SOCKET_ANGLES:
        theta = math.radians(angle)
        depths = []
        misses = 0
        for step in range(SOCKET_AZIMUTHS):
            phi = 2.0 * math.pi * step / SOCKET_AZIMUTHS
            ray = (direction * math.cos(theta)
                   + (across * math.cos(phi) + up * math.sin(phi))
                   * math.sin(theta)).normalized()
            hit = _ray(shell, pivot, ray)
            if not hit["hit"]:
                misses += 1
                continue
            point = Vector(hit["point"])
            depths.append((point - pivot).dot(direction))
        if not depths:
            rows["%g" % angle] = {"hits": 0, "misses": misses}
            continue
        rows["%g" % angle] = {
            "hits": len(depths), "misses": misses,
            "depth_along_gaze_mm": {
                "mean": round(float(np.mean(depths)) * 1000.0, 4),
                "min": round(float(np.min(depths)) * 1000.0, 4),
                "max": round(float(np.max(depths)) * 1000.0, 4)},
        }
    return rows


def _iris_direction(eyeball, pivot: Vector) -> dict:
    """Which way the PAINTED iris looks, from the base-colour atlas.

    THIS DECIDES WHAT A GAZE CORRECTION MAY ROTATE. The eye BONE rests
    19.78 degrees outward. If the iris is painted straight ahead, the
    bone is simply mis-aimed and rotating the bone alone fixes the
    gaze. If the iris is painted down the bone's own axis, rotating
    the bone alone would leave the iris looking outward while VRChat
    believed it was looking forward -- worse than before, and
    invisible to every check that only reads bones.

    The pupil is the darkest region of the eyeball's texture, so the
    darkest decile of its vertices is averaged and its direction taken
    from the eye centre. If the eyeball carries no image, that is
    reported rather than assumed.
    """
    material = (eyeball.data.materials[0]
                if eyeball.data.materials else None)
    if material is None or material.node_tree is None:
        return {"measured": False, "why": "the eyeball has no material"}
    image = None
    for node in material.node_tree.nodes:
        if node.type == "TEX_IMAGE" and node.image is not None:
            image = node.image
            break
    if image is None:
        return {"measured": False,
                "why": "the eyeball material carries no image"}
    uv = eyeball.data.uv_layers.active
    if uv is None:
        return {"measured": False, "why": "the eyeball has no UVs"}

    width, height = image.size
    if width == 0 or height == 0:
        return {"measured": False, "why": "the image has no pixels"}
    pixels = np.array(image.pixels[:], dtype=np.float32)
    pixels = pixels.reshape(height, width, 4)

    coords = {}
    for polygon in eyeball.data.polygons:
        for loop_index in polygon.loop_indices:
            vertex = eyeball.data.loops[loop_index].vertex_index
            coords.setdefault(vertex, uv.data[loop_index].uv.copy())

    # THE VISIBLE CAP ONLY. Measured the hard way: sampling the whole
    # sphere put the "iris" 144 degrees off the bone forward -- at the
    # BACK of the eyeball, inside the head, where the atlas happens to
    # be darkest. The back of a sphere cannot be looking at anything.
    #
    # The cap is taken about STRAIGHT AHEAD rather than about the bone
    # forward, and it is wide (78 degrees). Narrowing it around the
    # bone would bias the answer toward the very hypothesis being
    # tested -- that the iris follows the bone.
    centre_all = Vector((0.0, 0.0, 0.0))
    for vertex in coords:
        centre_all += (eyeball.matrix_world
                       @ eyeball.data.vertices[vertex].co)
    centre_all /= float(len(coords))

    samples = []
    for vertex, coord in coords.items():
        world = eyeball.matrix_world @ eyeball.data.vertices[vertex].co
        outward = world - centre_all
        if outward.length == 0:
            continue
        outward = outward.normalized()
        if outward.dot(FORWARD) < 0.2:
            continue
        x = int(min(width - 1, max(0, coord[0] * width)))
        y = int(min(height - 1, max(0, coord[1] * height)))
        red, green, blue = pixels[y, x, 0:3]
        luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue
        chroma = float(max(red, green, blue) - min(red, green, blue))
        samples.append((float(luma), vertex, world, chroma))
    if len(samples) < 6:
        return {"measured": False,
                "why": "too few eyeball vertices face forward"}

    samples.sort(key=lambda row: row[0])
    take = max(3, len(samples) // 6)

    def cluster(rows):
        """Mean direction and angular spread of a set of samples."""
        centre = Vector((0.0, 0.0, 0.0))
        for row in rows:
            centre += row[2]
        centre /= float(len(rows))
        heading = centre - centre_all
        if heading.length == 0:
            return None
        heading = heading.normalized()
        widest = max(math.degrees(math.acos(max(-1.0, min(1.0,
            (row[2] - centre_all).normalized().dot(heading)))))
            for row in rows)
        return heading, widest

    # BOTH ENDS OF THE HISTOGRAM. An iris is not necessarily the dark
    # part: this avatar is a neon character, and the eyeball's visible
    # cap turned out to carry a BRIGHT band on a darker surround
    # rather than a dark pupil on a bright sclera. Looking only for
    # dark would have found nothing and concluded there was no eye.
    darkest = samples[:take]
    brightest = samples[-take:]
    dark = cluster(darkest)
    bright = cluster(brightest)

    # THE THIRD ATTEMPT, AND THE HONEST ANSWER IS STILL "NOT FROM
    # HERE". Luma over the whole sphere found the BACK of the eyeball,
    # 144 degrees off forward, inside the head. Restricted to the
    # visible cap it found a 42-degree "bright band", and this stage
    # concluded there was no iris at all. Then the board was rendered
    # and showed a bright GREEN feline eye with a slit pupil in every
    # single frame -- so the conclusion was wrong, and it was wrong
    # because a bright green iris is neither the darkest nor
    # distinctively the brightest thing on the ball.
    #
    # Chroma does find the green. It does NOT give a usable axis: the
    # saturated region spans 43 degrees on the left and 64 on the
    # right, and the two sides' means disagree by 18 degrees, because
    # a feline eye is almost ENTIRELY iris and the visible cap is
    # nearly all of it. All three clusters are reported with their
    # spreads so a reader can see that none of them is tight, rather
    # than being handed a mean that looks like a measurement.
    #
    # WHAT THIS MEANS FOR A CORRECTION: the iris-to-bone offset is
    # UNKNOWN to about +-10 degrees, so no correction should rotate
    # the eyeball MESH on the strength of it. Rotating the BONE alone
    # is safe either way -- the painted eye does not move at rest, so
    # the avatar looks the same, and only the gaze RANGE changes.
    by_chroma = sorted(samples, key=lambda row: row[3])
    chromatic = by_chroma[-take:]
    iris = cluster(chromatic)
    if dark is None:
        return {"measured": False, "why": "the dark cluster is centred"}
    direction, _dark_spread = dark

    # HOW TIGHT IS THE CLUSTER? A painted pupil is a disc; a texture
    # with no pupil gives a smear, and a smear's direction means
    # nothing. The spread is reported so the reader can tell which
    # this is instead of trusting the mean.
    spread = max(math.degrees(math.acos(max(-1.0, min(1.0, (
        (row[2] - centre_all).normalized()).dot(direction)))))
        for row in darkest)

    # AND A MAP, because a centroid cannot tell "one dark disc" from
    # "dark speckle everywhere" and this eyeball turned out to be the
    # second. The visible cap is flattened onto the eye's own across
    # and up axes and averaged into cells, so the reader can see
    # whether there is a pupil at all.
    up = Vector((0.0, 0.0, 1.0))
    across = FORWARD.cross(up).normalized()
    up = across.cross(FORWARD).normalized()
    cells = {}
    for luma, _vertex, world, _chroma in samples:
        offset = (world - centre_all).normalized()
        column = int(round(3.5 + offset.dot(across) * 3.5))
        rowi = int(round(3.5 + offset.dot(up) * 3.5))
        cells.setdefault((rowi, column), []).append(luma)
    grid = []
    for rowi in range(7, -1, -1):
        line = []
        for column in range(8):
            values = cells.get((rowi, column))
            line.append(round(float(np.mean(values)), 3)
                        if values else None)
        grid.append(line)
    flat = [v for row in grid for v in row if v is not None]

    return {
        "measured": True,
        "sampled_vertices": len(samples),
        "darkest_vertices": len(darkest),
        "luma_range": [round(samples[0][0], 4),
                       round(samples[-1][0], 4)],
        "luma_cut": round(samples[take - 1][0], 4),
        "cluster_spread_deg": round(spread, 3),
        "direction": [round(float(c), 6) for c in direction],
        "image": image.name,
        "bright_cluster": ({
            "direction": [round(float(c), 6) for c in bright[0]],
            "spread_deg": round(bright[1], 3),
            "luma_floor": round(samples[-take][0], 4),
        } if bright else None),
        "iris_cluster": ({
            "direction": [round(float(c), 6) for c in iris[0]],
            "spread_deg": round(iris[1], 3),
            "chroma_floor": round(by_chroma[-take][3], 4),
            "chroma_range": [round(by_chroma[0][3], 4),
                             round(by_chroma[-1][3], 4)],
            "vertices": len(chromatic),
        } if iris else None),
        "luma_grid": grid,
        "luma_grid_axes": "rows top-to-bottom are +up to -up; columns "
                          "left-to-right are -across to +across, in "
                          "the STRAIGHT-AHEAD frame",
        "luma_grid_spread": (round(float(np.std(flat)), 4) if flat
                             else None),
        "has_distinct_pupil": bool(
            flat and (max(flat) - min(flat)) > 0.25
            and spread < 30.0),
    }


def _eye_object(side: str):
    name = common.__dict__.get("EYE_" + side[0].upper())
    from blender_scripts.authoring.lb_unity import common as unity

    wanted = unity.EYE_L if side == "Left" else unity.EYE_R
    return bpy.data.objects.get(wanted), (name or wanted)


def _eye_vertices_in(shell, side: str):
    """The eyeball's vertices inside a MERGED shell, by their bone.

    WHY THIS EXISTS. A PC master keeps each eyeball as its own object
    and `_eye_object` finds it by name. The Quest derivative merges
    every renderer into one mesh to reach two skinned meshes, so the
    eyeballs stop being objects and three eye gates -- pivot, socket
    recession, lid follow -- went UNMEASURED on a derivative whose
    eyes are perfectly present and whose 1248 protected eye triangles
    the reduction is measured to have kept.

    The vertices are still identifiable: they are the ones the eye
    BONE dominates, which is the same thing that made them protected
    in the first place. Measuring them is the same measurement, taken
    on a mesh that was merged rather than on one that was not.
    """
    bone = side + "Eye"
    groups = {group.index: group.name for group in shell.vertex_groups}
    indices = []
    for vertex in shell.data.vertices:
        best, weight = None, 0.0
        for element in vertex.groups:
            if element.weight > weight:
                best, weight = groups.get(element.group), element.weight
        if best == bone:
            indices.append(vertex.index)
    return indices


def _subset_triangles(obj, indices) -> int:
    """Triangles every one of whose corners is in the subset."""
    wanted = set(indices)
    obj.data.calc_loop_triangles()
    return sum(1 for tri in obj.data.loop_triangles
               if all(index in wanted for index in tri.vertices))


def _sphere(obj, indices=None):
    """Centre and radius of an eyeball, from its own vertices.

    `indices` narrows it to a subset of a merged shell; without it the
    whole object is the eyeball, which is the un-merged case.
    """
    vertices = (obj.data.vertices if indices is None
                else [obj.data.vertices[i] for i in indices])
    points = np.array([tuple(obj.matrix_world @ v.co)
                       for v in vertices], dtype=np.float64)
    centre = points.mean(axis=0)
    radii = np.linalg.norm(points - centre, axis=1)
    return (Vector(centre), float(radii.mean()), float(radii.min()),
            float(radii.max()))


def _rim(shell, side: str):
    """The eyelid margin ring, from the shell's own interior flags."""
    points = faceops.verts(shell) if hasattr(faceops, "verts") else None
    if points is None:
        points = np.array([tuple(v.co) for v in shell.data.vertices],
                          dtype=np.float64)
    try:
        groups, _flags = faceops.interior_rims(shell, points)
    except SystemExit:
        return None
    key = "eye_left" if side == "Left" else "eye_right"
    indices = groups.get(key)
    if not indices:
        return None
    return indices, points


def _aperture(shell, indices, points, pivot: Vector,
              direction: Vector) -> dict:
    """The opening the iris has to live inside, in the EYE's own frame.

    Measured in a frame built on the eye's forward rather than on
    world X/Y/Z: a socket 19.85 degrees off straight ahead reports a
    misleadingly wide "x extent" in world axes.
    """
    up = Vector((0.0, 0.0, 1.0))
    across = direction.cross(up)
    if across.length == 0:
        across = Vector((1.0, 0.0, 0.0))
    across = across.normalized()
    up = across.cross(direction).normalized()

    world = shell.matrix_world
    depths, widths, heights = [], [], []
    for index in indices:
        co = world @ Vector(points[index])
        offset = co - pivot
        depths.append(offset.dot(direction))
        widths.append(offset.dot(across))
        heights.append(offset.dot(up))
    return {
        "vertices": len(indices),
        "depth_along_gaze_mm": {
            "mean": round(float(np.mean(depths)) * 1000.0, 4),
            "min": round(float(np.min(depths)) * 1000.0, 4),
            "max": round(float(np.max(depths)) * 1000.0, 4)},
        "width_mm": round((max(widths) - min(widths)) * 1000.0, 4),
        "height_mm": round((max(heights) - min(heights)) * 1000.0, 4),
        "centre_offset_mm": {
            "across": round(float(np.mean(widths)) * 1000.0, 4),
            "up": round(float(np.mean(heights)) * 1000.0, 4)},
    }


def _lid_follow(shell, indices, points, radius: float,
                limits: dict, side: str) -> dict:
    """What the lid-follow shapes move, against what the ball demands.

    An eyeball of radius r rotating by theta moves its surface -- and
    the lid riding on it -- by r*sin(theta). A lid that travels less
    than that is a lid the iris slides under.
    """
    keys = shell.data.shape_keys
    if keys is None:
        return {"shape_keys": None}
    basis = keys.key_blocks[0]
    out = {}
    # WHICH SHAPES VRCHAT ACTUALLY PLAYS. The descriptor names
    # `Blink`, `LookUp` and `LookDown` and nothing else -- see
    # `manifests/lord-zyvrax.json`, eye_look. The `EyeLidFollow*`
    # shapes LB-FACE1 authored are NOT referenced by it, so a finding
    # about their travel is a finding about geometry the client never
    # drives. Both sets are measured here and each row says which it
    # is.
    driven = {"LookUp", "LookDown", "Blink"}
    for name, limit in (("LookUp", limits["up"]),
                        ("LookDown", limits["down"]),
                        ("EyeLidFollowUp" + side, limits["up"]),
                        ("EyeLidFollowDown" + side, limits["down"])):
        block = keys.key_blocks.get(name)
        if block is None:
            out[name] = {"present": False,
                         "driven_by_descriptor": name in driven}
            continue
        travel = 0.0
        for index in indices:
            delta = (Vector(block.data[index].co)
                     - Vector(basis.data[index].co))
            travel = max(travel, delta.length)
        required = radius * math.sin(math.radians(limit))
        out[name] = {
            "present": True,
            "driven_by_descriptor": name in driven,
            "limit_deg": limit,
            "measured_travel_mm": round(travel * 1000.0, 4),
            "required_travel_mm": round(required * 1000.0, 4),
            "fraction_of_required": (round(travel / required, 4)
                                     if required > 0 else None),
        }
    return out


def survey(blend: Path, shell_name: str, eyes_are_objects: bool,
           limits=None, sides=None) -> dict:
    """The eye survey. `limits` and `sides` default to Lord Zyvrax's.

    THEY ARE PARAMETERS NOW because this survey is the only eye
    measurement the factory has, and the generic motion harness needs
    it for avatars whose manifest is not `MANIFEST`. The defaults keep
    every existing caller -- `c6`'s own main, `c9_verify` -- reading
    exactly the same numbers from exactly the same file.
    """
    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
    armature = common.armature_of(bpy.data.objects)
    shell = bpy.data.objects.get(shell_name)
    if shell is None:
        return {"missing_object": shell_name}
    limits = _limits() if limits is None else dict(limits)
    sides = SIDES if sides is None else tuple(sides)

    out = {"blend": str(blend), "shell": shell_name, "sides": {}}
    for side in sides:
        row = {}
        frame = _bone_frame(armature, side + "Eye")
        if frame is None:
            out["sides"][side] = {"missing_bone": side + "Eye"}
            continue
        pivot, direction, bone_length = frame
        row["bone"] = {
            "head": [round(float(c), 6) for c in pivot],
            "forward": [round(float(c), 6) for c in direction],
            "length_mm": round(bone_length * 1000.0, 3),
        }
        row["rest_gaze"] = _angles(direction,
                                   common.side_sign(side))

        eyeball, subset = None, None
        if eyes_are_objects:
            eyeball, _name = _eye_object(side)
        if eyeball is None:
            # MERGED SHELL. The Quest derivative folds every renderer
            # into one mesh, so the eyeball stops being an object and
            # starts being the vertices its bone dominates. Same
            # measurement, different container.
            subset = _eye_vertices_in(shell, side)
            if subset:
                eyeball = shell
        if eyeball is not None:
            centre, mean_r, min_r, max_r = _sphere(eyeball, subset)
            row["eyeball"] = {
                "object": eyeball.name,
                "found_as": ("object" if subset is None
                             else "vertices dominated by "
                                  + side + "Eye in the merged shell"),
                "vertices_used": (len(eyeball.data.vertices)
                                  if subset is None else len(subset)),
                "origin": [round(float(c), 6)
                           for c in eyeball.matrix_world.translation],
                "centre": [round(float(c), 6) for c in centre],
                "radius_mm": {"mean": round(mean_r * 1000.0, 4),
                              "min": round(min_r * 1000.0, 4),
                              "max": round(max_r * 1000.0, 4)},
                # THE EYE'S TRIANGLES, not the shell's. On a merged
                # mesh `triangle_count(eyeball)` is the whole body,
                # which would report a 624-triangle eyeball as 9700.
                "triangles": (quest.triangle_count(eyeball)
                              if subset is None
                              else _subset_triangles(eyeball, subset)),
                "vertices": (len(eyeball.data.vertices)
                             if subset is None else len(subset)),
                "centre_off_pivot_mm": round(
                    (centre - pivot).length * 1000.0, 4),
                "origin_off_pivot_mm": round(
                    (eyeball.matrix_world.translation - pivot).length
                    * 1000.0, 4),
            }
            if subset is None:
                row["cornea_ray"] = _ray(eyeball, pivot, direction)
            else:
                # A RAY CANNOT SEPARATE THEM ON A MERGED SHELL. Cast
                # from the pivot, which sits inside the eyeball, the
                # first surface hit IS the cornea -- so `cornea_ray`
                # and `shell_ray` would return one number twice and
                # the face reading would be silently lost. The cornea
                # apex is measurable without a ray: it is the eye
                # vertex that reaches furthest along the gaze.
                apex_mm = max(
                    ((eyeball.matrix_world
                      @ eyeball.data.vertices[i].co) - pivot).dot(
                          direction)
                    for i in subset) * 1000.0
                row["cornea_ray"] = {
                    "hit": True,
                    "distance_mm": round(apex_mm, 4),
                    "method": "farthest vertex of the eye subset along "
                              "the gaze. A ray from a pivot inside a "
                              "merged shell hits the cornea and can "
                              "no longer see the face behind it.",
                }
            iris = _iris_direction(eyeball, pivot)
            if iris.get("measured"):
                painted = Vector(iris["direction"])
                iris["angles"] = _angles(painted,
                                         common.side_sign(side))
                iris["off_bone_forward_deg"] = round(
                    math.degrees(math.acos(max(-1.0, min(
                        1.0, painted.dot(direction))))), 4)
                for key in ("bright_cluster", "iris_cluster"):
                    row_cluster = iris.get(key)
                    if not row_cluster:
                        continue
                    lit = Vector(row_cluster["direction"])
                    row_cluster["angles"] = _angles(
                        lit, common.side_sign(side))
                    row_cluster["off_bone_forward_deg"] = round(
                        math.degrees(math.acos(max(-1.0, min(
                            1.0, lit.dot(direction))))), 4)
            row["iris"] = iris
        row["shell_ray"] = _ray(shell, pivot, direction)
        row["socket_wall"] = _socket_wall(shell, pivot, direction)
        apex = row.get("cornea_ray", {}).get("distance_mm")
        if apex is not None:
            # THE SECOND SENSE OF SUNKEN: cornea against the brow and
            # cheek rather than against its own eyelids. Positive means
            # the face stands proud of the cornea.
            row["socket_depth_mm"] = {
                angle: round(facts["depth_along_gaze_mm"]["mean"] - apex,
                             4)
                for angle, facts in row["socket_wall"].items()
                if "depth_along_gaze_mm" in facts}

        rim = _rim(shell, side)
        if rim is not None:
            indices, points = rim
            row["aperture"] = _aperture(shell, indices, points, pivot,
                                        direction)
            apex = row.get("cornea_ray", {}).get("distance_mm")
            plane = row["aperture"]["depth_along_gaze_mm"]["mean"]
            if apex is not None:
                # POSITIVE means the cornea sits BEHIND the opening.
                row["recession_mm"] = round(plane - apex, 4)
            radius = (row.get("eyeball", {})
                      .get("radius_mm", {}).get("mean"))
            if radius:
                row["lid_follow"] = _lid_follow(
                    shell, indices, points, radius / 1000.0, limits,
                    side)
        out["sides"][side] = row

    left = out["sides"].get("Left", {})
    right = out["sides"].get("Right", {})
    symmetry = {}
    if "bone" in left and "bone" in right:
        a = Vector(left["bone"]["head"])
        b = Vector(right["bone"]["head"])
        symmetry["bone_head_mirror_mm"] = round(
            (a - Vector((-b.x, b.y, b.z))).length * 1000.0, 5)
        fa = Vector(left["bone"]["forward"])
        fb = Vector(right["bone"]["forward"])
        symmetry["forward_mirror_deg"] = round(math.degrees(math.acos(
            max(-1.0, min(1.0, fa.dot(
                Vector((-fb.x, fb.y, fb.z))))))), 5)
    for key in ("recession_mm",):
        if key in left and key in right:
            symmetry[key + "_delta"] = round(
                abs(left[key] - right[key]), 4)
    if "eyeball" in left and "eyeball" in right:
        symmetry["origin_off_pivot_mm"] = {
            "Left": left["eyeball"]["origin_off_pivot_mm"],
            "Right": right["eyeball"]["origin_off_pivot_mm"]}
    if "aperture" in left and "aperture" in right:
        symmetry["aperture_vertices"] = {
            "Left": left["aperture"]["vertices"],
            "Right": right["aperture"]["vertices"]}
    out["symmetry"] = symmetry
    out["limits"] = limits

    # WORST-CASE GAZE. The descriptor's outer limit is added to the
    # rest divergence, because Eye Look rotates FROM the rest pose --
    # it does not correct it.
    worst = {}
    for side in sides:
        rest = out["sides"].get(side, {}).get("rest_gaze")
        if not rest:
            continue
        worst[side] = {
            "rest_outward_deg": rest["outward_deg"],
            "outward_at_outer_limit_deg": round(
                rest["outward_deg"] + limits["outer"], 4),
            "outward_at_inner_limit_deg": round(
                rest["outward_deg"] - limits["inner"], 4),
            "converges": rest["outward_deg"] - limits["inner"] < 0.0,
        }
    out["gaze_envelope"] = worst
    return out


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "c6_eye_probe.json")

    from blender_scripts.authoring.lb_quest.q6_good import GOOD_OBJECT

    from blender_scripts.authoring.lb_unity import common as unity

    work = REPO_ROOT / "builds" / "_work" / "lord-beeruz"
    published = Path(job.get("published_quest", work / "0.6.0-quest"))
    protected = Path(job.get("protected_quest",
                             work / "0.6.1-quest-protected"))
    # THE FINAL SUCCESSOR, not an intermediate. This first defaulted
    # to `c5_hand_repair.blend`, which is the hand repair BEFORE the
    # eye correction, so the row labelled "repaired" reported the
    # uncorrected 19.78 degrees of divergence and looked like a
    # correction that had done nothing.
    repaired = Path(job.get(
        "repaired_pc",
        out_dir / "lord-zyvrax-1.0.0-pc-repaired.blend"))

    builds = {
        "pc_frozen": (unity.FROZEN_FACE_BLEND, common.SHELL, True),
        "pc_corrected": (
            out_dir / "lord-zyvrax-0.9.0-pc-corrected.blend",
            common.SHELL, True),
        "pc_repaired": (repaired, common.SHELL, True),
        "good_published": (published / "q6_good.blend", GOOD_OBJECT,
                           False),
        "good_protected": (protected / "q6_good.blend", GOOD_OBJECT,
                           False),
    }

    surveys = {}
    for tag, (blend, shell, objects) in builds.items():
        if not Path(blend).is_file():
            surveys[tag] = {"missing": str(blend)}
            continue
        surveys[tag] = survey(Path(blend), shell, objects)

    verdict = {}
    for tag, block in surveys.items():
        if "sides" not in block:
            continue
        row = {}
        for side, facts in block["sides"].items():
            row[side] = {
                "rest_outward_deg": facts.get("rest_gaze", {}).get(
                    "outward_deg"),
                "recession_mm": facts.get("recession_mm"),
                "cornea_ray_mm": facts.get("cornea_ray", {}).get(
                    "distance_mm"),
                "shell_ray_hit": facts.get("shell_ray", {}).get("hit"),
                "eyeball_triangles": facts.get("eyeball", {}).get(
                    "triangles"),
                "origin_off_pivot_mm": facts.get("eyeball", {}).get(
                    "origin_off_pivot_mm"),
                "aperture_height_mm": facts.get("aperture", {}).get(
                    "height_mm"),
                "socket_depth_mm": facts.get("socket_depth_mm"),
            }
        row["gaze_envelope"] = block.get("gaze_envelope")
        row["symmetry"] = block.get("symmetry")
        verdict[tag] = row

    payload = {
        "stage": "c6_eye_probe",
        "read_only": True,
        "frame": "BLENDER world space, Z up, -Y forward; mm and degrees",
        "builds": {k: str(v[0]) for k, v in builds.items()},
        "surveys": surveys,
        "verdict": verdict,
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "c6_eye_probe.json", payload)
    common.announce({"stage": "c6_eye_probe", "ok": True,
                     "verdict": verdict})


if __name__ == "__main__":
    main()
