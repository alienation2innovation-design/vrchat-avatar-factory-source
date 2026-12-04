"""The ten interfaces the head, the hands and the body must all hit.

T3. Nothing is authored until this binds. The head, the hands and the
body are internal regions of ONE character; if each invents its own
connecting loops, its own UV zones and its own share of the budget, the
assembly stage is where that gets discovered -- which is exactly how the
component-replacement lineage failed, one station window at a time.

THIS STAGE WRITES NO GEOMETRY. It reads the approved GLB (fresh import,
re-hashed first, thrown away) and the candidate (opened, never saved) and
measures. Both sources are read-only.

WHERE EACH NUMBER COMES FROM, because the two sources are not
interchangeable:

  the GLB is the APPEARANCE authority -- silhouette, proportions, the
  eye and muzzle landmarks, the body frame;

  the candidate is the FUNCTIONAL/TOPOLOGICAL authority and nothing more
  -- the neck and wrist rings it already carries, the oral cavity the
  GLB does not have at all. It is never visual authority for the visible
  neutral-rest lips or muzzle.

A SEAM IS AN ORDERED CLOSED CURVE CUT FROM THE APPROVED SURFACE. The
first version of this stage selected every vertex within 6 mm of a plane
and reported the mean radius -- 247 vertices for a wrist, a 238 mm
"circumference" beside a 63 mm p90 radius, 15 mm of spread at the neck.
Those are statistics about a cloud, and two regions cannot stitch to a
cloud. `factory/qa/seamloop.py` now intersects the GLB's triangles with
the plane, stitches the segments into ordered curves, chooses the
intended anatomical loop, and resamples it to a planned vertex count.

WHO OWNS WHAT, restated because the seam is where it would slip: the
plane is ANCHORED by the candidate's bones -- rig anchors and functional
measurement, which is all the candidate is authority for -- and the
CROSS-SECTIONAL SHAPE comes entirely from the approved GLB. The
candidate's refused wrist and neck surface never becomes the new shape
authority.

THE TWO WRISTS ARE MEASURED SEPARATELY, per side, and that is the whole
of item 2. The hands are not a mirror pair -- Middle differs 4.40 mm,
Thumb 2.55 mm -- and the defect this lineage is recovering from is a Left
thumb reported `substituted: true` at a borrowed 49.34 mm and then
mirrored onto the Right.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import master_regions
from blender_scripts.authoring.lord_z import render_common
from factory.qa import measuredfacts
from factory.qa import seamloop

RECEIPT_SCHEMA = "af-lord-z-whole-character-interfaces/1"
INSTRUMENT = "whole_character_interfaces"
INSTRUMENT_VERSION = "1"

#: EVERY RING IS ANCHORED TO A BONE, and this is the correction that
#: makes the numbers mean anything. The first run cut a horizontal band
#: through the whole body at a height taken from the FOUNDATION's frame
#: -- which is the MASTER's frame, origin-centred -- and applied it to
#: the CANDIDATE, which is floor-at-zero. The two differ by 0.950155 m,
#: so the "neck" band landed in mid-torso and returned a 139 mm radius
#: with 67 mm of spread. A band across a whole body is not a ring.
#:
#: So: the plane comes from the bone (its head, its direction), the
#: capture is a SPHERE around the bone head rather than a slab across the
#: body, and a missing bone RAISES. A landmark that cannot be extracted
#: may never borrow, mirror or fall back to a fraction -- that rule
#: exists because `lb_rig/landmarks.py::digits()` did all three and put a
#: substituted 49.34 mm Left thumb onto the Right.
#: THE NORMAL IS THE LIMB AXIS, NOT THE BONE'S OWN DIRECTION, and this
#: correction is the difference between a seam and a diagonal slice.
#: `LeftHand` in this rig points [0.707, -0.003, -0.708] -- 45 degrees
#: down and outward, because that is how the hand hangs -- so a plane
#: perpendicular to it cuts the hand corner to corner. The first run did
#: exactly that and produced a 382 mm "wrist" at eccentricity 5.06.
#:
#: Each station therefore names TWO bones: the plane passes through
#: `at`'s head, and the normal is the direction from `from_`'s head to
#: `at`'s head -- the limb arriving at that joint.
#: `t` is a WINDOW, not a point. The exact station is SEARCHED for on
#: the approved surface: sections are cut across the window and the
#: NARROWEST circular one wins. That is not a convenience -- the
#: narrowest circular section along a limb axis IS the anatomical joint,
#: and picking a fixed fraction instead is how a "neck" ends up catching
#: the shoulders (measured: 115 mm half-width at t=0.5, eccentricity
#: 2.49, refused by the gate).
SEAM_STATIONS = {
    "neck": {"at": "Head", "from_": "Neck", "window": (0.10, 1.40)},
    "wrist-left": {"at": "LeftHand", "from_": "LeftLowerArm",
                   "window": (0.55, 1.05)},
    "wrist-right": {"at": "RightHand", "from_": "RightLowerArm",
                    "window": (0.55, 1.05)},
}

#: How many stations to try across a window.
STATION_SAMPLES = 25

#: The planned interface vertex count per seam. Both adjacent regions
#: build to exactly this, from exactly these coordinates.
SEAM_VERTICES = {"neck": 32, "wrist-left": 24, "wrist-right": 24}

#: Which regions consume each seam. Both sides must declare the SAME
#: ordered loop and the SAME digest, or the join has two versions.
SEAM_CONSUMERS = {
    "neck": ("head-face-ears", "neck-shoulders"),
    "wrist-left": ("forearms-wrists", "hands-digits"),
    "wrist-right": ("forearms-wrists", "hands-digits"),
}

#: Only triangles within this of the plane can cross it. A numpy
#: pre-filter, so the pure stitcher sees hundreds of triangles instead
#: of 1,959,522.
SECTION_BAND_M = 0.05

#: THE TWO FRAMES NEVER SHARED AN ORIGIN. The master is origin-centred
#: (floor -0.950973 -> crown +0.950901) and the candidate is
#: floor-at-zero (0 -> 1.900311). A matched camera aimed at the master
#: therefore sits 0.95 m too low for the candidate, and the first pair
#: this stage rendered had the candidate's head clipped off the top of
#: frame. Measured in Phase 1 and carried here.
#:
#: The candidate is moved INTO the master's frame, in the throwaway
#: scene, never saved. Moving the camera instead would make the two
#: camera blocks differ, and `boardevidence.pair_refusals` would refuse
#: the pair -- correctly, because a framing difference and a shape
#: difference look identical in a render.
CANDIDATE_TO_MASTER_OFFSET_M = (0.000426, 0.134623, 0.950155)


def bone_heads(label="candidate") -> dict:
    """{bone name: (head_world, direction_world)} for the open file.

    RAISES if there is no armature. The candidate carries a 65-bone rig;
    a file that does not is not the candidate.
    """
    import bpy

    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(armatures) != 1:
        raise common.JobError(
            f"{label}: expected exactly one armature, found "
            f"{[o.name for o in armatures]}")
    rig = armatures[0]
    world = np.array(rig.matrix_world)
    out = {}
    for bone in rig.data.bones:
        head = np.array(bone.head_local) @ world[:3, :3].T + world[:3, 3]
        tail = np.array(bone.tail_local) @ world[:3, :3].T + world[:3, 3]
        direction = tail - head
        norm = float(np.linalg.norm(direction))
        out[bone.name] = (head, direction / norm if norm else
                          np.array([0.0, 0.0, 1.0]))
    return out


def reconcile_frame(offset=CANDIDATE_TO_MASTER_OFFSET_M) -> dict:
    """Move the candidate into the master's frame. In memory only.

    Returns what was moved, so the translation is evidence rather than a
    silent correction.
    """
    import bpy
    from mathutils import Vector

    delta = Vector([-float(v) for v in offset])
    moved = []
    for obj in bpy.data.objects:
        if obj.parent is None:
            obj.location = obj.location + delta
            moved.append(obj.name)
    bpy.context.view_layer.update()
    return {"applied_m": [round(-float(v), 9) for v in delta],
            "moved_roots": sorted(moved),
            "why": ("the master is origin-centred and the candidate is "
                    "floor-at-zero; a matched camera cannot show both "
                    "until one is moved, and moving the CAMERA would make "
                    "the two camera blocks differ"),
            "saved": False}


def _mesh_world(obj):
    mesh = obj.data
    raw = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", raw)
    world = np.array(obj.matrix_world)
    return raw.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]


def _scene_points():
    """Every visible mesh vertex in the open file, in world space."""
    import bpy

    chunks = [_mesh_world(o) for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.vertices)]
    if not chunks:
        raise common.JobError("the scene holds no mesh vertices")
    return np.vstack(chunks)


def scene_triangles(limit_point=None, limit_normal=None,
                    band=SECTION_BAND_M):
    """Every triangle in the open file, world space, near the plane.

    The pre-filter is numpy and the intersection is pure Python, so the
    geometry that decides a seam is the same code the unit suite
    exercises -- on hundreds of triangles rather than two million.
    """
    import bpy

    out = []
    for obj in bpy.data.objects:
        if obj.type != "MESH" or not len(obj.data.vertices):
            continue
        mesh = obj.data
        mesh.calc_loop_triangles()
        raw = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", raw)
        world = np.array(obj.matrix_world)
        points = raw.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        idx = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", idx)
        tris = points[idx.reshape(-1, 3)]
        if limit_point is not None:
            d = (tris - np.asarray(limit_point)) @ np.asarray(limit_normal)
            keep = (np.abs(d).min(axis=1) <= band)
            tris = tris[keep]
        out.append(tris)
    if not out:
        raise common.JobError("the scene holds no triangles")
    return np.vstack(out)


def search_station(tris, origin, axis, window, *, count, label) -> tuple:
    """The NARROWEST CIRCULAR section across the window, and the profile.

    Returns `(seam, t, profile)`. The profile is every station tried and
    what it measured, so the choice is inspectable rather than asserted.
    RAISES when no station in the window yields a usable seam.

    Narrowest-and-circular is not a convenience: along a limb axis, the
    narrowest circular section IS the joint. A fixed fraction is what put
    a "neck" section through the shoulders.
    """
    normal = axis / float(np.linalg.norm(axis))
    lo, hi = window
    profile, best = [], None
    for i in range(STATION_SAMPLES):
        t = lo + (hi - lo) * i / float(STATION_SAMPLES - 1)
        anchor = origin + axis * t
        row = {"t": round(t, 6)}
        try:
            seam = seamloop.build_seam(
                tris, tuple(float(v) for v in anchor),
                tuple(float(v) for v in normal), count=count,
                label=f"{label}@t={t:.3f}", shape_source="approved_glb")
        except seamloop.SeamError as exc:
            row["refused"] = str(exc).split(": ", 1)[-1][:120]
            profile.append(row)
            continue
        row.update(perimeter_mm=seam["perimeter_mm"],
                   eccentricity=seam["eccentricity"],
                   raw_points=seam["raw_vertex_count"],
                   selection=seam["selection"])
        profile.append(row)
        # THE LOOP MUST CONTAIN THE LIMB AXIS. Without this, "narrowest"
        # runs away into the FINGERS: past the wrist the plane starts
        # cutting individual digits, which are narrower than any wrist.
        # Measured -- the right "wrist" came out at 102.8 mm perimeter,
        # r 14.9..18.1 mm, selection "the anchor is inside no curve",
        # and the render showed a red ring around a thumb.
        if "containing the anchor" not in seam["selection"]:
            row["not_eligible"] = ("the section does not contain the limb "
                                   "axis; it is a digit or a detached part")
            continue
        if best is None or seam["perimeter_mm"] < best[0]["perimeter_mm"]:
            best = (seam, t)
    if best is None:
        raise common.JobError(
            f"{label}: no station in t={lo:.2f}..{hi:.2f} produced a seam "
            f"containing the limb axis. Profile: {profile}")
    # A minimum ON THE EDGE of the window is not a minimum; it means the
    # true narrowest station is outside what was searched, and reporting
    # the edge would be reporting the search, not the anatomy.
    step = (hi - lo) / float(STATION_SAMPLES - 1)
    if best[1] <= lo + step / 2 or best[1] >= hi - step / 2:
        raise common.JobError(
            f"{label}: the narrowest eligible station is at t={best[1]:.4f}, "
            f"on the EDGE of the window t={lo:.2f}..{hi:.2f}. The true "
            f"minimum is outside the search, so this is the search's "
            f"answer and not the anatomy's")
    return best[0], best[1], profile


def build_seams(bones, *, offset_to_candidate) -> dict:
    """The three ordered seam curves, cut from the APPROVED surface.

    `bones` carries each station's origin, axis and window ALREADY
    reconciled into the master frame: the candidate anchors the plane,
    the GLB supplies the shape and the exact station.
    """
    out = {}
    for name, (origin, axis, window) in sorted(bones.items()):
        normal = axis / float(np.linalg.norm(axis))
        mid = origin + axis * ((window[0] + window[1]) / 2.0)
        span = float(np.linalg.norm(axis)) * (window[1] - window[0]) / 2.0
        raw = scene_triangles(mid, normal, band=span + SECTION_BAND_M)
        if not len(raw):
            raise common.JobError(
                f"{name}: no triangle near the {window} station window")
        tris = [tuple(map(tuple, t)) for t in raw]
        seam, t, profile = search_station(
            tris, origin, axis, window, count=SEAM_VERTICES[name],
            label=name)
        reconciled = seamloop.reconcile(seam, offset_to_candidate)
        consumers = SEAM_CONSUMERS[name]
        out[name] = {
            "loop": seam,
            "reconciled_into_candidate_frame": reconciled,
            "consumed_by": {region: {"digest": seam["digest"],
                                     "vertex_count": seam["vertex_count"]}
                            for region in consumers},
            "triangles_considered": int(len(tris)),
            "station_t": round(t, 6),
            "station_profile": profile,
        }
    return out


#: How far back the cross-section camera sits, as a multiple of the
#: seam's own radius. Close enough to read the curve against the
#: surface; wide enough to show what the curve is sitting ON.
#: 7x the seam radius put the camera INSIDE the candidate's forearm --
#: the limb is thicker than the seam it carries, so a distance scaled
#: only by the seam radius is not enough clearance. 14x with a wider
#: lens reads the ring against the limb from outside it.
CROSS_SECTION_FRAMING = 14.0
CROSS_SECTION_FOCAL = 50.0
#: Lifted out of the seam plane as well, so the ring is not edge-on
#: behind the limb it goes around.
CROSS_SECTION_ELEVATION = 0.30

#: The curve lies ON the surface it was cut from, so from outside it is
#: hidden by that surface. It is pushed out radially by this much -- a
#: visualisation offset, recorded, never fed back into a measurement.
SEAM_RENDER_OFFSET_M = 0.0025


def seam_object(name, ordered_points, *, thickness=0.0035,
                offset=SEAM_RENDER_OFFSET_M):
    """The chosen curve as a real TUBE, for a diagnostic render.

    Not an edge loop with a Wireframe modifier: that modifier needs
    FACES and an edge-only mesh gives it none, so the first version of
    this rendered nothing at all and the board looked like a plain clay
    shot. The tube is built here, in Python, out of quads.

    Pushed `offset` outward from the curve's own centroid so it is not
    buried in the surface it was cut from. That offset is for the
    PICTURE only; the measured loop keeps its own coordinates.
    """
    import bpy
    from mathutils import Vector

    pts = [Vector([float(c) for c in p]) for p in ordered_points]
    centre = sum(pts, Vector((0.0, 0.0, 0.0))) / float(len(pts))
    pushed = [p + (p - centre).normalized() * float(offset) for p in pts]

    verts, faces = [], []
    n = len(pushed)
    rings = []
    for i in range(n):
        tangent = (pushed[(i + 1) % n] - pushed[i - 1]).normalized()
        seed = Vector((0.0, 0.0, 1.0))
        if abs(tangent.dot(seed)) > 0.9:
            seed = Vector((1.0, 0.0, 0.0))
        u = tangent.cross(seed).normalized() * float(thickness)
        v = tangent.cross(u).normalized() * float(thickness)
        base = len(verts)
        for corner in (u + v, u - v, -u - v, -u + v):
            verts.append(tuple(pushed[i] + corner))
        rings.append(base)
    for i in range(n):
        a, b = rings[i], rings[(i + 1) % n]
        for k in range(4):
            k2 = (k + 1) % 4
            faces.append((a + k, a + k2, b + k2, b + k))

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.color = (0.95, 0.15, 0.12, 1.0)
    return obj


def render_cross_section(out_dir, *, subject, label, ordered_points, anchor,
                         normal, surface_objects, radius_m):
    """[surface + selected curve], close, from outside the seam plane.

    The camera looks ALONG a direction in the seam plane, so the curve
    reads as a curve rather than as a dot.
    """
    import bpy
    from mathutils import Vector

    seam = seam_object(f"af_seam_{label}", ordered_points)
    scene = render_common.configure_scene(treatment="clay")
    # OBJECT colour, so the curve is not the same grey as the surface it
    # is drawn on. SINGLE would render a red curve invisible.
    scene.display.shading.color_type = "OBJECT"
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name != seam.name:
            obj.color = (0.62, 0.62, 0.66, 1.0)

    # Looking mostly DOWN the seam normal, so the curve reads as a ring
    # on the limb rather than as a line hidden behind it.
    normal = Vector([float(v) for v in normal]).normalized()
    seed = Vector((0.0, 0.0, 1.0))
    if abs(normal.dot(seed)) > 0.9:
        seed = Vector((1.0, 0.0, 0.0))
    side = normal.cross(seed).normalized()
    up = normal.cross(side).normalized()
    view = (normal * 0.80 + side * 0.52
            + up * CROSS_SECTION_ELEVATION).normalized()
    centre = Vector([float(v) for v in anchor])
    distance = max(float(radius_m), 0.02) * CROSS_SECTION_FRAMING

    camera = render_common.place_camera(
        f"xsec-{subject}-{label}",
        {"position_m": list(centre + view * distance),
         "look_at_m": list(centre),
         "focal_mm": CROSS_SECTION_FOCAL})

    allow = sorted(list(surface_objects) + [seam.name])
    path = Path(out_dir) / f"xsec-{subject}-{label}.png"
    block = render_common.render_to(
        path, camera, treatment="clay", allow_list=allow, subject=subject,
        tile="cross-section", subject_of={n: subject for n in allow},
        annotations=(seam.name,))
    return {"path": str(path), "camera": block, "allow_list": allow,
            "seam_object": seam.name}


def measure_target_landmarks(frame) -> dict:
    """Eye and muzzle landmarks, from the APPROVED GLB.

    The GLB has NO mouth aperture and no oral cavity -- S2 authored
    those -- so what is measured here is the closed-mouth EXTERIOR the
    rebuilt neutral rest must match, plus the eye neighbourhood the
    recesses are rebuilt against.
    """
    points = _scene_points()
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = float(hi[2] - lo[2]) or 1.0
    head = points[points[:, 2] >= lo[2] + 0.785 * span]
    hlo, hhi = head.min(axis=0), head.max(axis=0)
    return {
        "head_bounds_min_m": [round(float(v), 6) for v in hlo],
        "head_bounds_max_m": [round(float(v), 6) for v in hhi],
        "head_vertices": int(head.shape[0]),
        "muzzle_forward_m": round(float(hlo[1]), 6),
        "mouth_aperture_present": False,
        "why_no_aperture": (
            "the approved GLB is one closed shell with zero boundary "
            "edges; the mouth opening and the oral cavity were authored "
            "by S2 and exist only in the candidate"),
        "bounds_min_m": [round(float(v), 6) for v in lo],
        "bounds_max_m": [round(float(v), 6) for v in hi],
    }


def run(job: dict) -> dict:
    """The registered `measure-interfaces` action. Read-only, both ways."""
    import bpy
    from factory.qa import writerprovenance

    owner = common.transaction_owner("lord_z measure_interfaces")
    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if s.role == "approved_glb"), None)
    if glb is None:
        raise common.JobError("job lacks an approved_glb snapshot")

    candidate_path = Path(job["candidate"]["path"])
    cand_sha, cand_bytes = common.sha256_file(candidate_path)
    if cand_sha != job["candidate"]["sha256"]:
        raise common.JobError(
            f"the candidate hashes {cand_sha}; the job binds "
            f"{job['candidate']['sha256']}. Refusing to open it.")
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    if glb_sha != glb.sha256:
        raise common.JobError(
            f"the approved GLB hashes {glb_sha}; the job binds "
            f"{glb.sha256}. Refusing to import it.")

    foundation = job.get("foundation") or {}
    if not foundation.get("skeleton_roots"):
        raise common.JobError(
            "the job carries no foundation skeleton_roots; every band "
            "here is derived from the foundation's own landmarks, never "
            "from a constant invented in this module")
    frame = master_regions._frame(foundation)
    # The foundation describes the MASTER's frame. It is carried in the
    # receipt as evidence of the mismatch, never used to place a seam on
    # the candidate.

    cameras = job["review_cameras"]
    out_dir = Path(job["staging"]) / "interfaces"
    started = time.time()

    # --- the CANDIDATE: rig anchors and functional measurement only ----
    bpy.ops.wm.open_mainfile(filepath=str(candidate_path), load_ui=False)
    # The bone anchors, in the candidate's own frame. These and nothing
    # else are what the candidate contributes to a seam: WHERE the plane
    # sits. The shape on that plane comes from the GLB.
    bones = bone_heads("candidate")
    anchors_candidate_frame = {}
    for name, station in sorted(SEAM_STATIONS.items()):
        for key in ("at", "from_"):
            if station[key] not in bones:
                raise common.JobError(
                    f"{name}: the candidate rig has no bone "
                    f"{station[key]!r}; it carries {len(bones)}. A landmark "
                    f"that cannot be extracted RAISES rather than borrowing "
                    f"one")
        at_head = bones[station["at"]][0]
        from_head = bones[station["from_"]][0]
        axis = at_head - from_head
        length = float(np.linalg.norm(axis))
        if length <= 0:
            raise common.JobError(
                f"{name}: {station['from_']} and {station['at']} are at the "
                f"same point; there is no limb axis to cut across")
        normal = axis / length
        anchors_candidate_frame[name] = {
            "at_bone": station["at"], "from_bone": station["from_"],
            "window_t": list(station["window"]),
            "from_head_m": [round(float(v), 9) for v in from_head],
            "axis_m": [round(float(v), 9) for v in axis],
            "direction": [round(float(v), 9) for v in normal],
            "axis_length_mm": round(length * 1000.0, 4),
            "why": ("the normal is the LIMB axis arriving at this joint, "
                    "never the joint bone's own direction; the exact "
                    "station is searched for on the approved surface"),
        }

    # Measure first, in the candidate's own frame; move afterwards, for
    # the render only.
    reconciliation = reconcile_frame()
    cand_allow, cand_of = render_common.scene_subject("candidate")
    cand_boards = render_common.render_all(
        out_dir, cameras, treatment="clay", prefix="candidate",
        allow_list=cand_allow, subject="candidate", tile="whole-character",
        subject_of=cand_of)

    # --- the APPROVED GLB: appearance authority, fresh scene -----------
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb.path))
    target_landmarks = measure_target_landmarks(frame)

    # THE SEAMS. Anchors move from the candidate's frame into the
    # master's (subtract the same offset the render applies), the plane
    # is cut through the APPROVED surface, and the resulting ordered
    # curve is reconciled back for the candidate-frame diagnostic.
    to_master = [-float(v) for v in CANDIDATE_TO_MASTER_OFFSET_M]
    anchors_master_frame = {
        name: (np.array(row["from_head_m"], dtype=np.float64)
               + np.array(to_master),
               np.array(row["axis_m"], dtype=np.float64),
               tuple(row["window_t"]))
        for name, row in anchors_candidate_frame.items()}
    seams = build_seams(anchors_master_frame,
                        offset_to_candidate=CANDIDATE_TO_MASTER_OFFSET_M)

    tgt_allow, tgt_of = render_common.scene_subject("meshy-target")
    tgt_boards = render_common.render_all(
        out_dir, cameras, treatment="clay", prefix="meshy-target",
        allow_list=tgt_allow, subject="meshy-target", tile="whole-character",
        subject_of=tgt_of)

    # ONE RAW MEASUREMENT RECEIPT PER INTERFACE, written first and never
    # overwritten. The stage receipt below is a stage receipt; it is not
    # a measured fact, and `interfacecontract` correctly refused a
    # contract whose six envelopes all named it. Six interfaces citing
    # one receipt would also have made the two wrists indistinguishable,
    # which is the exact defect item 2 exists to prevent.
    facts_dir = Path(job["staging"]) / "facts"
    measurements = {
        "neck": {"loop": seams["neck"]["loop"],
                 "reconciled": seams["neck"][
                     "reconciled_into_candidate_frame"],
                 "anchor": anchors_candidate_frame["neck"],
},
        "wrist-left": {"loop": seams["wrist-left"]["loop"],
                       "reconciled": seams["wrist-left"][
                           "reconciled_into_candidate_frame"],
                       "anchor": anchors_candidate_frame["wrist-left"],
},
        "wrist-right": {"loop": seams["wrist-right"]["loop"],
                        "reconciled": seams["wrist-right"][
                            "reconciled_into_candidate_frame"],
                        "anchor": anchors_candidate_frame["wrist-right"],
},
        "eye-recess": {k: v for k, v in target_landmarks.items()
                       if k.startswith("head_")},
        "oral-cavity": {
            "mouth_aperture_present":
                target_landmarks["mouth_aperture_present"],
            "why_no_aperture": target_landmarks["why_no_aperture"],
            "muzzle_forward_m": target_landmarks["muzzle_forward_m"]},
        "frame": {"candidate_to_master_offset_m":
                  reconciliation["applied_m"],
                  "master_bounds_min_m": target_landmarks["bounds_min_m"],
                  "master_bounds_max_m": target_landmarks["bounds_max_m"]},
    }
    facts = {}
    for name, measurement in sorted(measurements.items()):
        fact_path, fact_sha = measuredfacts.write_receipt(
            facts_dir / f"{name}.json", measurement=measurement,
            instrument=INSTRUMENT, instrument_version=INSTRUMENT_VERSION,
            operation_id=job.get("operation_id"))
        facts[name] = {"receipt_path": str(fact_path),
                       "receipt_sha256": fact_sha}

    # --- cross-section diagnostics -------------------------------------
    # The TARGET side is rendered here, while the GLB is still open.
    target_xsec = {}
    for name, row in sorted(seams.items()):
        loop = row["loop"]
        radius = loop["perimeter_mm"] / 1000.0 / (2 * np.pi)
        target_xsec[name] = render_cross_section(
            out_dir, subject="meshy-target", label=name,
            ordered_points=loop["ordered_points_m"],
            anchor=loop["anchor_m"],
            normal=loop["normal"], surface_objects=tgt_allow,
            radius_m=radius)

    # Then the CANDIDATE side, from a fresh open of the candidate, with
    # the reconciled curve. A third file load rather than a guess about
    # what survived the previous one.
    bpy.ops.wm.open_mainfile(filepath=str(candidate_path), load_ui=False)
    cand_surface, _of = render_common.scene_subject("candidate")
    candidate_xsec = {}
    for name, row in sorted(seams.items()):
        loop = row["reconciled_into_candidate_frame"]
        radius = loop["perimeter_mm"] / 1000.0 / (2 * np.pi)
        candidate_xsec[name] = render_cross_section(
            out_dir, subject="candidate", label=name,
            ordered_points=loop["ordered_points_m"],
            anchor=loop["centroid_m"],
            normal=loop["normal"], surface_objects=cand_surface,
            radius_m=radius)

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"],
        "action": job["action"],
        "component": job["component"],
        "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {
            "path": str(glb.path), "sha256": glb_sha, "bytes": glb_bytes,
            "gate": "GATE-LB-VR1-VISUAL",
            "owns": ("silhouette, proportions, the visible neutral-rest "
                     "surface including the lips and muzzle"),
        },
        "functional_authority": {
            "path": str(candidate_path), "sha256": cand_sha,
            "bytes": cand_bytes,
            "owns": ("internal oral cavity construction, lip separation "
                     "topology, the mouth-opening interface, facial "
                     "deformation-loop intent, and the neck and wrist "
                     "rings it already carries"),
            "does_not_own": ("the visible neutral-rest lips or muzzle. "
                             "MESH_VISUAL_REUSE: REFUSED"),
        },
        "frame": {k: (round(float(v), 9) if isinstance(v, (int, float))
                      else v) for k, v in frame.items()},
        "seams": seams,
        "anchors_candidate_frame": anchors_candidate_frame,
        "supersedes": {
            "what": "the slab-selected vertex bands this stage used to report",
            "preserved_at": ("docs/r14/evidence/phase-2/"
                             "t3-interface-receipt.json, commit 5bf96c8a"),
            "why": ("a 247-vertex band with a 238 mm circumference beside a "
                    "63 mm p90 radius is a statistic about a cloud. Two "
                    "regions cannot stitch to a cloud, so the code that "
                    "produced it is deleted rather than kept as a second "
                    "way to measure a seam."),
        },
        "measurement_receipts": facts,
        "frame_reconciliation": reconciliation,
        "target_landmarks": target_landmarks,
        "boards": {"candidate": cand_boards, "meshy-target": tgt_boards},
        "cross_sections": {"meshy-target": target_xsec,
                           "candidate": candidate_xsec},
        "visible_objects": {"candidate": cand_allow,
                            "meshy-target": tgt_allow},
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
