# -*- coding: utf-8 -*-
"""HYBRID_GAME_ASSET_RETOPO. Stage A: the whole-character blockout.

Gary's ruling, 2026-09-19: weighted global decimation is permanently
REJECTED_METHOD and may not be reopened under another threshold or
protection variation. Clean authored topology carries the silhouettes
and the major raised forms; the master's fine relief is transferred
through baked maps at Stage C. The objective is still ONE complete
assembled Lord Z under 70,000 triangles.

WHY VOXEL REMESH, AND WHY NOT QUADRIFLOW. This repo already measured
it: `bpy.ops.object.quadriflow_remesh` has an INPUT-SIZE CEILING
between 27,888 and 30,624 triangles and refuses anything above it in
0.00 seconds with the mesh untouched -- the isolated head was refused
on arrival at 224,144 triangles and never examined. The master is
1,959,522. QuadriFlow cannot see this character at all.

Voxel remesh is a different kind of operation from the rejected one. A
decimator COLLAPSES the existing surface, which is how it folded panels
through each other and added self-intersections. A voxel remesh builds
a NEW closed surface from the source's volume, so it cannot inherit a
fold and cannot intersect itself -- which is the acceptance gate the
decimation route could not pass.

ADAPTIVITY is what reclaims the broad fields: it simplifies where the
surface is flat and keeps density where it curves. That is the same
principle the curvature protection established, applied by an operator
that produces a manifold rather than one that tears.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import fast_preview
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import retopo_head
from blender_scripts.authoring.lord_z import t4_donor

RECEIPT_SCHEMA = "af-lord-z-hybrid-retopo/1"
INSTRUMENT = "hybrid_retopo"
INSTRUMENT_VERSION = "1"

CEILING = 70000
RESERVE = 1505

#: Stage A's blockout density. The voxel size sets how fine the new
#: surface can be anywhere; adaptivity then gives back the flat areas.
#: A first value is chosen from the character's own scale rather than
#: typed: fingers are the thinnest thing that must survive.
BLOCKOUT_VOXEL_M = 0.0045

#: ADAPTIVITY IS SWEPT, NOT GUESSED. At 0.035 the blockout came out at
#: 271,328 triangles: the voxel size was right -- fingers and ears
#: survived -- and the broad fields were barely touched. The voxel size
#: stays fixed, because it decides what CAN be resolved anywhere, and
#: the adaptivity rises until the whole character is under the ceiling.
#: The sweep runs inside one stage and every trial is reported.
#: The first sweep stopped one step short: 271,328 / 183,666 / 135,380
#: / 103,606 / 83,176 / 70,370 -- monotone, and 370 over the ceiling at
#: its last value. The range is extended rather than the method
#: changed; the low values are dropped because they are already known
#: to be far too large to keep re-running.
BLOCKOUT_ADAPTIVITY_SWEEP = (0.40, 0.55, 0.66, 0.78, 0.90)
BLOCKOUT_HEADROOM = 2000

#: STAGE B. Gary's correction, 2026-09-19: one avatar instance does NOT
#: require one connected mesh component. Uniqueness means exactly one
#: OWNER for each visible feature. That is what makes the identity
#: budget reachable: each region becomes its own coherent mesh and is
#: remeshed at ITS OWN density, instead of one uniform voxel field
#: starving the face to feed the thighs.
#:
#: Stage A's ledger was upside down -- the head held 6,002 triangles of
#: 63,980 while thighs and lower legs held 24,500 between them.
IDENTITY_REGIONS = ("head-face-ears", "hands-digits")

#: Low adaptivity where the form IS the identity, high where it is a
#: broad field whose triangles are being reclaimed.
ADAPTIVITY_IDENTITY = 0.05
ADAPTIVITY_BROAD = 0.45

#: The solver for a region's voxel size. Triangle count scales roughly
#: as 1/voxel^2, so one measured trial predicts the next.
VOXEL_TRIES = 5
VOXEL_MIN_M, VOXEL_MAX_M = 0.0009, 0.030
VOXEL_TOLERANCE = 0.06

#: The functional objects come from the WORKING AVATAR and are never
#: voxel-fused into the head: an eye remeshed into a skull stops being
#: an eye. They are counted inside the head allocation.
FUNCTIONAL_HINTS = ("eye", "tooth", "teeth", "tongue")


def voxel_blockout(source, voxel=BLOCKOUT_VOXEL_M):
    """One clean closed surface from the master's volume, under budget.

    The voxel size is fixed -- it decides whether a finger or an ear
    can exist at all -- and the adaptivity is swept upward until the
    result fits, which is how the broad low-curvature fields give their
    triangles back.
    """
    import bpy

    source.data.calc_loop_triangles()
    before = len(source.data.loop_triangles)

    trials, kept, chosen = [], None, None
    for adaptivity in BLOCKOUT_ADAPTIVITY_SWEEP:
        trial = source.copy()
        trial.data = source.data.copy()
        trial.name = "af_blockout_trial"
        bpy.context.scene.collection.objects.link(trial)
        bpy.context.view_layer.update()

        modifier = trial.modifiers.new(name="af_remesh", type="REMESH")
        modifier.mode = "VOXEL"
        modifier.voxel_size = float(voxel)
        modifier.adaptivity = float(adaptivity)
        if hasattr(modifier, "use_smooth_shade"):
            modifier.use_smooth_shade = True
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = trial
        trial.select_set(True)
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        trial.data.calc_loop_triangles()
        got = len(trial.data.loop_triangles)
        trials.append({"adaptivity": float(adaptivity), "triangles": got})
        if got == before:
            bpy.data.objects.remove(trial, do_unlink=True)
            raise common.JobError(
                f"the remesh returned the input unchanged at {got} "
                f"triangles; it did not run")
        if got <= CEILING - BLOCKOUT_HEADROOM:
            kept, chosen = trial, float(adaptivity)
            break
        bpy.data.objects.remove(trial, do_unlink=True)

    if kept is None:
        raise common.JobError(
            f"no adaptivity in {list(BLOCKOUT_ADAPTIVITY_SWEEP)} brought "
            f"the blockout under {CEILING - BLOCKOUT_HEADROOM}; the "
            f"trials were {trials}")

    kept.name = "af_blockout"
    kept.data.calc_loop_triangles()
    return kept, {"before": before,
                  "after": len(kept.data.loop_triangles),
                  "voxel_size_m": float(voxel),
                  "adaptivity_chosen": chosen,
                  "adaptivity_trials": trials,
                  "why_the_voxel_size_is_fixed": (
                      "it decides what can be resolved anywhere -- "
                      "fingers and ear rims -- while adaptivity only "
                      "decides how much the FLAT areas give back")}


def remove_debris(obj, min_faces=12):
    """Drop the crumbs a voxel remesh sheds. Reports exactly what went.

    Where the source is thinner than one voxel the remesh can leave a
    few-face blob beside the body. Three 6-face crumbs appeared next to
    a 39,463-face body. They are deleted and named, not tolerated --
    the acceptance list says no shards.
    """
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.faces.ensure_lookup_table()

    seen, groups = set(), []
    for face in mesh.faces:
        if face.index in seen:
            continue
        stack, group = [face], []
        while stack:
            here = stack.pop()
            if here.index in seen:
                continue
            seen.add(here.index)
            group.append(here)
            for edge in here.edges:
                for other in edge.link_faces:
                    if other.index not in seen:
                        stack.append(other)
        groups.append(group)

    groups.sort(key=len, reverse=True)
    doomed = [f for group in groups[1:] if len(group) < min_faces
              for f in group]
    removed = [{"faces": len(group),
                "centre_m": [round(float(v), 5) for v in
                             (sum((f.calc_center_median() for f in group),
                                  group[0].calc_center_median() * 0.0)
                              / len(group))]}
               for group in groups[1:] if len(group) < min_faces]
    if doomed:
        bmesh.ops.delete(mesh, geom=doomed, context="FACES")
        bmesh.ops.delete(mesh, geom=[v for v in mesh.verts
                                     if not v.link_faces],
                         context="VERTS")
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    obj.data.calc_loop_triangles()
    return {"components_before": len(groups),
            "removed": removed,
            "faces_removed": sum(r["faces"] for r in removed),
            "kept_body_faces": len(groups[0]) if groups else 0,
            "min_faces_to_survive": min_faces}


def run_blockout(job: dict) -> dict:
    """`retopo-blockout`: Stage A, the whole-character clean blockout."""
    import bpy
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_retopo blockout")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-a"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    if glb is None:
        raise common.JobError("no approved master in the snapshots")
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)

    target, master_triangles = fast_preview.import_master(glb.path)
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = t4_donor.bone_segments(rig)
    source_overlaps = fast_preview.self_intersections(target)

    candidate, remesh = voxel_blockout(target)
    debris = remove_debris(candidate)
    remesh["after_debris_removal"] = len(candidate.data.loop_triangles)
    checks = fast_preview.reduction_checks(candidate)
    row = checks["self_intersections"]
    row["in_the_intact_master"] = source_overlaps
    row["added_by_the_blockout"] = (row["overlapping_face_pairs"]
                                    - source_overlaps)
    # THE RULING'S GATE IS "ZERO ADDED", and an absolute zero is a
    # stricter line than Gary drew. The first blockout came in at 12
    # against the master's 34 -- it REMOVED 22 -- and my own gate
    # refused it anyway. That is the invented-threshold trap, and the
    # gate now says what the ruling says.
    row["refused"] = row["added_by_the_blockout"] > 0

    shards = checks["disconnected_shards"]
    shards["note"] = ("a voxel remesh can part a surface thinner than "
                      "one voxel; the sizes say whether that is a body "
                      "plus some ornaments or a torn shell")
    ledger = fast_preview.density_by_region(candidate, segments, offset)
    total = sum(ledger.values())

    cameras = fast_preview.frame_cameras(candidate, segments, offset)
    boards = {}
    for treatment in ("clay", "wireframe"):
        render_common.configure_scene(
            treatment="clay", resolution=render_common.BOARD_RESOLUTION)
        added = (render_common.wireframe_modifier()
                 if treatment == "wireframe" else [])
        for name in cameras:
            for subject, obj, tag in (("candidate", candidate,
                                       "candidate"),
                                      ("meshy-target", target, "target")):
                image = (out_dir /
                         f"{tag}-{name}-{treatment}-{operation}.png")
                if image.exists():
                    raise common.JobError(f"{image} already exists")
                boards[f"{tag}|{name}|{treatment}"] = {
                    "path": str(image), "subject": subject,
                    "treatment": treatment,
                    "block": render_common.render_to(
                        image, cameras[name], treatment="clay",
                        allow_list=[obj.name], subject=subject,
                        tile="whole-character",
                        subject_of={obj.name: subject})}
        for obj, mod in added:
            obj.modifiers.remove(mod)

    problems = [r["what"] for r in checks.values() if r.get("refused")]
    if remesh["after"] > CEILING:
        problems.append(f"{remesh['after']} triangles is over {CEILING}")

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "retopo-blockout",
        "route": "HYBRID_GAME_ASSET_RETOPO",
        "stage": "A -- whole-character clean topology blockout",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "gate": "GATE-LB-VR1-VISUAL",
                                 "triangles": master_triangles},
        "rig_authority": {"path": str(job["candidate"]["path"]),
                          "sha256": job["candidate"]["sha256"],
                          "armature": rig.name,
                          "bones": len(rig.data.bones)},
        "method": {
            "what": "voxel remesh of the intact master, with adaptivity",
            "why_not_quadriflow": (
                "measured in this repo: it has an input-size ceiling "
                "between 27,888 and 30,624 triangles and refuses "
                "anything larger in 0.00 seconds. The master is "
                "1,959,522."),
            "why_not_the_rejected_decimator": (
                "a decimator COLLAPSES the existing surface, which is "
                "how it folded panels through each other. A voxel "
                "remesh builds a NEW closed surface from the volume, so "
                "it cannot inherit a fold."),
            "weighted_global_decimation": "REJECTED_METHOD, not reopened",
        },
        "remesh": remesh, "debris_removed": debris,
        "triangle_ledger_by_region": ledger,
        "triangles": remesh["after_debris_removal"],
        "ledger_total": total,
        "ceiling": CEILING, "reserve_still_identified": RESERVE,
        "checks": checks,
        "built_from": "the intact master, not either rejected candidate",
        "stages_remaining": ["B identity-feature topology",
                             "C UV and master-detail bake",
                             "D assembled neutral-rest review"],
        "textured_boards": ("not at this stage: a remesh carries no UVs, "
                            "and the master's colour arrives at Stage C "
                            "through the bake. Clay and wireframe are "
                            "what a blockout is judged on."),
        "problems": problems,
        "verdict": "REFUSED" if problems else "BLOCKOUT_BUILT",
        "approves": "NOTHING.",
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


def split_by_region(master, segments, offset, grow_rings=4):
    """One coherent mesh per budget region, with an overlap band.

    Each face goes to the region of its nearest bone segment, then every
    region grows a few rings past its border so neighbours overlap
    INSIDE the body. A seam that overlaps cannot show a gap, and the
    overlap is interior, so it is not a second visible surface.
    """
    import bmesh
    import bpy

    points = retopo_head.world_points(master)
    moved = [(name, region, head - offset, tail - offset)
             for name, region, head, tail in segments]
    centres = np.array([tuple(p.center) for p in master.data.polygons])
    world = np.array(master.matrix_world)
    centres = centres @ world[:3, :3].T + world[:3, 3]
    names, region_of = t4_donor.assign_regions(centres, moved)

    parts = {}
    for index, name in enumerate(names):
        wanted = set(int(i) for i in np.nonzero(region_of == index)[0])
        if not wanted:
            continue
        obj = master.copy()
        obj.data = master.data.copy()
        obj.name = "af_part_%s" % name
        bpy.context.scene.collection.objects.link(obj)

        mesh = bmesh.new()
        mesh.from_mesh(obj.data)
        mesh.faces.ensure_lookup_table()
        keep = {f.index for f in mesh.faces if f.index in wanted}
        for _ in range(int(grow_rings)):
            edge = set()
            for index_ in list(keep):
                for vert in mesh.faces[index_].verts:
                    for face in vert.link_faces:
                        edge.add(face.index)
            keep |= edge
        doomed = [f for f in mesh.faces if f.index not in keep]
        bmesh.ops.delete(mesh, geom=doomed, context="FACES")
        bmesh.ops.delete(mesh, geom=[v for v in mesh.verts
                                     if not v.link_faces], context="VERTS")
        # CLOSED BEFORE IT IS REMESHED. A voxel remesh needs a VOLUME:
        # an open patch has no inside, so the grid produced a shell that
        # shattered -- 596 components for the head, 307 for the hands,
        # and debris removal then correctly threw nearly all of it away,
        # leaving the head 42 faces. Filling the cut boundary gives the
        # remesh something solid to sample, and the caps are interior.
        bmesh.ops.holes_fill(mesh, edges=list(mesh.edges), sides=0)
        mesh.normal_update()
        mesh.to_mesh(obj.data)
        mesh.free()
        obj.data.update()
        obj.data.calc_loop_triangles()
        if not len(obj.data.loop_triangles):
            bpy.data.objects.remove(obj, do_unlink=True)
            continue
        parts[name] = obj
    return parts


def remesh_to_budget(obj, target, adaptivity, tries=VOXEL_TRIES):
    """Solve the voxel size that lands this part on its allocation."""
    import bpy

    low, high = obj.bound_box[0], obj.bound_box[6]
    span = max(abs(high[i] - low[i]) for i in range(3)) or 0.1
    voxel = max(VOXEL_MIN_M, min(VOXEL_MAX_M, span / 40.0))

    trials, best, best_gap = [], None, None
    for _ in range(int(tries)):
        trial = obj.copy()
        trial.data = obj.data.copy()
        trial.name = obj.name + "_try"
        bpy.context.scene.collection.objects.link(trial)
        bpy.context.view_layer.update()
        modifier = trial.modifiers.new(name="af_remesh", type="REMESH")
        modifier.mode = "VOXEL"
        modifier.voxel_size = float(voxel)
        modifier.adaptivity = float(adaptivity)
        if hasattr(modifier, "use_smooth_shade"):
            modifier.use_smooth_shade = True
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = trial
        trial.select_set(True)
        try:
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        except RuntimeError as problem:
            bpy.data.objects.remove(trial, do_unlink=True)
            raise common.JobError(
                "%s refused a %.4f m voxel: %s" % (obj.name, voxel,
                                                   problem))
        trial.data.calc_loop_triangles()
        got = len(trial.data.loop_triangles)
        trials.append({"voxel_m": round(float(voxel), 5), "triangles": got})

        gap = abs(got - target) / float(max(target, 1))
        if best is None or (got <= target * (1.0 + VOXEL_TOLERANCE)
                            and gap < best_gap):
            if best is not None:
                bpy.data.objects.remove(best, do_unlink=True)
            best, best_gap = trial, gap
        else:
            bpy.data.objects.remove(trial, do_unlink=True)
        if got <= target * (1.0 + VOXEL_TOLERANCE) and gap <= VOXEL_TOLERANCE:
            break
        # triangles scale as 1/voxel^2, so one trial predicts the next
        voxel = float(np.clip(voxel * np.sqrt(got / float(max(target, 1))),
                              VOXEL_MIN_M, VOXEL_MAX_M))

    if best is None:
        raise common.JobError("%s produced no usable remesh" % obj.name)
    best.name = obj.name.replace("af_part_", "af_region_")
    best.data.calc_loop_triangles()
    return best, {"target": int(target),
                  "achieved": len(best.data.loop_triangles),
                  "adaptivity": float(adaptivity), "trials": trials}


def functional_objects(path):
    """Eyes, teeth and tongue from the working avatar. Never remeshed."""
    import bpy

    existing = {o.name for o in bpy.data.objects}
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.objects = list(src.objects)
    found = {}
    for obj in dst.objects:
        if obj is None or obj.type != "MESH":
            continue
        if obj.name in existing:
            continue
        low = obj.name.lower()
        if not any(hint in low for hint in FUNCTIONAL_HINTS):
            continue
        bpy.context.scene.collection.objects.link(obj)
        obj.data.calc_loop_triangles()
        found[obj.name] = obj
    bpy.context.view_layer.update()
    return found


def assembled_copy(name, objects):
    """One display object from the separate parts, for a single tile.

    The parts stay separate -- that is the point -- but a board allows
    exactly one object per tile, so the tile gets a throwaway copy.
    """
    import bpy

    points, faces = [], []
    for source in objects:
        base = len(points)
        world = source.matrix_world
        points.extend([tuple(world @ v.co) for v in source.data.vertices])
        faces.extend([tuple(base + int(i) for i in p.vertices)
                      for p in source.data.polygons])
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def run_identity(job: dict) -> dict:
    """`retopo-identity`: Stage B, identity-priority topology."""
    import bpy
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_retopo identity")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-b"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    glb_sha, glb_bytes = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)
    allocation = dict(contract["interfaces"]["triangle-targets"]["regions"])

    target, master_triangles = fast_preview.import_master(glb.path)
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = t4_donor.bone_segments(rig)
    source_overlaps = fast_preview.self_intersections(target)

    working = functional_objects(job["candidate"]["path"])
    functional = sum(len(o.data.loop_triangles) for o in working.values())

    parts = split_by_region(target, segments, offset)
    built, ledger = {}, {}
    for name, part in sorted(parts.items()):
        want = int(allocation.get(name, 2000))
        if name == "head-face-ears":
            # the eyes, teeth and tongue are counted INSIDE the head's
            # allocation, because they are part of the head a person sees
            want = max(2000, want - functional)
        adaptivity = (ADAPTIVITY_IDENTITY if name in IDENTITY_REGIONS
                      else ADAPTIVITY_BROAD)
        region, report = remesh_to_budget(part, want, adaptivity)
        debris = remove_debris(region)
        region.data.calc_loop_triangles()
        report["after_debris_removal"] = len(region.data.loop_triangles)
        report["debris"] = debris
        built[name] = region
        ledger[name] = report
        bpy.data.objects.remove(part, do_unlink=True)

    total = sum(r["after_debris_removal"] for r in ledger.values())
    whole = total + functional

    census = {}
    for name, obj in list(built.items()) + list(working.items()):
        census[name] = fast_preview.reduction_checks(obj)
    added = sum(c["self_intersections"]["overlapping_face_pairs"]
                for c in census.values()) - source_overlaps

    display = assembled_copy(
        "af_stage_b", list(built.values()) + list(working.values()))
    cameras = fast_preview.frame_cameras(display, segments, offset)

    boards = {}
    for treatment in ("clay", "wireframe"):
        render_common.configure_scene(
            treatment="clay", resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier()
                 if treatment == "wireframe" else [])
        for name in cameras:
            for subject, obj, tag in (("candidate", display, "candidate"),
                                      ("meshy-target", target, "target")):
                image = (out_dir /
                         f"{tag}-{name}-{treatment}-{operation}.png")
                if image.exists():
                    raise common.JobError(f"{image} already exists")
                boards[f"{tag}|{name}|{treatment}"] = {
                    "path": str(image), "subject": subject,
                    "treatment": treatment,
                    "block": render_common.render_to(
                        image, cameras[name], treatment="clay",
                        allow_list=[obj.name], subject=subject,
                        tile="whole-character",
                        subject_of={obj.name: subject})}
        for obj, mod in extra:
            obj.modifiers.remove(mod)

    problems = []
    if whole > CEILING:
        problems.append("%d triangles is over %d" % (whole, CEILING))
    if added > 0:
        problems.append("%d self-intersections added" % added)
    for name, rows in census.items():
        if rows["open_borders"]["boundary_edges"]:
            problems.append("%s has %d open edges" % (
                name, rows["open_borders"]["boundary_edges"]))
        if rows["non_manifold"]["edges"]:
            problems.append("%s has %d non-manifold edges" % (
                name, rows["non_manifold"]["edges"]))

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "retopo-identity",
        "route": "HYBRID_GAME_ASSET_RETOPO",
        "stage": "B -- identity-priority topology",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "gate": "GATE-LB-VR1-VISUAL"},
        "one_owner_not_one_blob": (
            "Gary's correction: one avatar instance does not require one "
            "connected component. Each region is its own coherent mesh, "
            "remeshed at ITS OWN density, which is what makes the "
            "identity budget reachable at all."),
        "allocation_used": allocation,
        "region_ledger": ledger,
        "functional_objects": {name: len(o.data.loop_triangles)
                               for name, o in working.items()},
        "functional_triangles": functional,
        "functional_rule": ("taken from the working avatar and never "
                            "voxel-fused into the head; counted inside "
                            "the head allocation"),
        "triangles_regions": total, "triangles_with_functional": whole,
        "ceiling": CEILING, "reserve_still_identified": RESERVE,
        "self_intersections": {"in_the_intact_master": source_overlaps,
                               "across_all_parts": added + source_overlaps,
                               "ADDED": added},
        "per_part_checks": census,
        "boards": boards,
        "stage_a_was": ("STRUCTURAL_SCAFFOLD_PASS, "
                        "VISUAL_CHARACTER_FAIL_EXPECTED, not a test "
                        "candidate; its voxel result is scaffold only"),
        "problems": problems,
        "verdict": "REFUSED" if problems else "IDENTITY_TOPOLOGY_BUILT",
        "approves": "NOTHING. Gary must see the restored assembled form.",
        "seconds": round(time.time() - started, 3),
        "wrote_blend": False, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt


# =====================================================================
# STAGE B, ATTEMPT 2 -- one bounded whole-character pass (Gary, 2026-09-20)
# =====================================================================
#
# Attempt 1 restored the identity budget and was refused for 220 added
# self-intersections, a dark seam through the abdomen where regions met,
# a floating speck, a crystalline voxel skin and debris in the broad
# regions. Attempt 2 keeps its correction (each region remeshed at its
# own density from a CAPPED cut) and adds what attempt 1 lacked:
#
#   TRIM        every remeshed face is re-assigned to its nearest bone
#               segment; faces outside the region's own territory -- the
#               overlap band and the interior caps -- are deleted. No
#               duplicate surface, no cap, one owner per patch.
#   RELAX+WRAP  boundary ring pinned, Smooth then Shrinkwrap onto the
#               approved master, twice: the voxel crystallinity goes,
#               the surface returns to the master.
#   DEBRIS      per region, before assembly.
#   ASSEMBLE    adjacent boundary loops paired by proximity and BRIDGED
#               into one body mesh, owner kept per face in `af_region`;
#               a final whole-body shrinkwrap. Eyes, teeth and tongue
#               stay separate objects.
#   GATES       added self-intersections, open seam, non-manifold,
#               duplicate surface, owner merge, lost functional object,
#               budget -- refused together, never one at a time.
#   SAVED       candidate.blend under the operation, with a stage report,
#               so the result is bytes and not a recipe.

RELAX_ITERATIONS = 2
RELAX_SMOOTH_FACTOR = 0.5
RELAX_SMOOTH_REPEAT = 4
TRIM_INTERIOR_VOXELS = 2.0
DUPLICATE_SURFACE_M = 0.0005
BRIDGE_PAIR_MAX_M = 0.06
BOARD_VIEWS_B2 = ("front", "three-quarter-front-left", "back",
                  "face", "hand-left", "hand-right", "jewellery")


def _bvh(obj):
    import bpy
    from mathutils.bvhtree import BVHTree

    return BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())


def trim_to_territory(region, master, master_tree, segments, offset, name, voxel):
    """Delete faces the region does not own: those whose centroid is
    nearer another region's bones (the overlap band) and those far
    inside the master (the caps). Returns what went."""
    import bmesh
    from mathutils import Vector

    inverse = master.matrix_world.inverted()
    moved = [(n, r, head - offset, tail - offset)
             for n, r, head, tail in segments]
    mesh = bmesh.new()
    mesh.from_mesh(region.data)
    mesh.faces.ensure_lookup_table()
    world = np.array(region.matrix_world)
    centres = np.array([tuple(f.calc_center_median()) for f in mesh.faces])
    if not len(centres):
        mesh.free()
        return {"removed_band": 0, "removed_interior": 0, "kept": 0}
    centres_w = centres @ world[:3, :3].T + world[:3, 3]
    names, region_of = t4_donor.assign_regions(centres_w, moved)
    mine = names.index(name)
    band = [f for f, r in zip(mesh.faces, region_of) if int(r) != mine]
    interior = []
    limit = TRIM_INTERIOR_VOXELS * float(voxel)
    for f, c in zip(mesh.faces, centres_w):
        local = inverse @ Vector(c)
        hit = master_tree.find_nearest(local)
        if hit[0] is not None and (hit[0] - local).length > limit:
            interior.append(f)
    doomed = list({f.index: f for f in band + interior}.values())
    if doomed:
        bmesh.ops.delete(mesh, geom=doomed, context="FACES")
        bmesh.ops.delete(mesh, geom=[v for v in mesh.verts if not v.link_faces],
                         context="VERTS")
    kept = len(mesh.faces)
    mesh.to_mesh(region.data)
    mesh.free()
    region.data.update()
    region.data.calc_loop_triangles()
    return {"removed_band": len(band), "removed_interior": len(interior),
            "kept": kept, "interior_limit_m": round(limit, 5)}


def relax_and_wrap(region, master, iterations=RELAX_ITERATIONS):
    """Smooth the voxel crystallinity away, then put every vertex back on
    the master. Boundary ring vertices are pinned (vertex group weight 0)
    so an open border does not shrink."""
    import bmesh
    import bpy

    mesh = bmesh.new()
    mesh.from_mesh(region.data)
    mesh.verts.ensure_lookup_table()
    boundary = {v.index for e in mesh.edges if len(e.link_faces) == 1
                for v in e.verts}
    mesh.free()
    # The VertexGroup handle is re-fetched BY NAME at every use: the
    # first run of this stage died with a UnicodeDecodeError reading
    # `group.name` -- a stale RNA pointer after modifier_apply rebuilt
    # the object's deform layer. A name string cannot dangle.
    if region.vertex_groups.get("af_free") is None:
        region.vertex_groups.new(name="af_free")
    group_name = "af_free"
    free = [i for i in range(len(region.data.vertices)) if i not in boundary]
    if free:
        region.vertex_groups[group_name].add(free, 1.0, "REPLACE")
    if boundary:
        region.vertex_groups[group_name].add(list(boundary), 0.0, "REPLACE")

    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = region
    region.select_set(True)
    for _ in range(int(iterations)):
        smooth = region.modifiers.new(name="af_relax", type="SMOOTH")
        smooth.factor = RELAX_SMOOTH_FACTOR
        smooth.iterations = RELAX_SMOOTH_REPEAT
        smooth.vertex_group = group_name
        bpy.ops.object.modifier_apply(modifier=smooth.name)
        wrap = region.modifiers.new(name="af_wrap", type="SHRINKWRAP")
        wrap.target = master
        wrap.wrap_method = "NEAREST_SURFACEPOINT"
        wrap.vertex_group = group_name
        bpy.ops.object.modifier_apply(modifier=wrap.name)
    region.data.calc_loop_triangles()
    return {"iterations": int(iterations), "pinned_boundary_vertices": len(boundary),
            "smooth_factor": RELAX_SMOOTH_FACTOR, "smooth_repeat": RELAX_SMOOTH_REPEAT,
            "wrap": "NEAREST_SURFACEPOINT onto the approved master"}


def _boundary_loops(mesh):
    """Boundary edge loops of a bmesh as lists of edges, walked."""
    edges = [e for e in mesh.edges if len(e.link_faces) == 1]
    unused = set(edges)
    loops = []
    while unused:
        start = unused.pop()
        loop, front = [start], start.verts[1]
        prev = start
        guard = 0
        while guard < 200000:
            guard += 1
            nxt = None
            for e in front.link_edges:
                if e in unused:
                    nxt = e
                    break
            if nxt is None:
                break
            unused.discard(nxt)
            loop.append(nxt)
            front = nxt.other_vert(front)
            prev = nxt
            if front in start.verts:
                break
        loops.append(loop)
    return loops


def assemble_body(regions, master):
    """Join every region into ONE mesh, bridge adjacent boundary loops,
    keep the owner per face, shrinkwrap the result onto the master."""
    import bmesh
    import bpy
    from mathutils import Vector

    names = sorted(regions)
    points, faces, owners = [], [], []
    for index, name in enumerate(names):
        obj = regions[name]
        base = len(points)
        world = obj.matrix_world
        points.extend([tuple(world @ v.co) for v in obj.data.vertices])
        for p in obj.data.polygons:
            faces.append(tuple(base + int(i) for i in p.vertices))
            owners.append(index)
    data = bpy.data.meshes.new("af_stage_b2_body")
    data.from_pydata(points, [], faces)
    data.update()
    body = bpy.data.objects.new("af_stage_b2_body", data)
    bpy.context.scene.collection.objects.link(body)

    mesh = bmesh.new()
    mesh.from_mesh(data)
    mesh.faces.ensure_lookup_table()
    layer = mesh.faces.layers.int.new("af_region")
    for f, owner in zip(mesh.faces, owners):
        f[layer] = owner
    bmesh.ops.remove_doubles(mesh, verts=mesh.verts, dist=1e-6)

    loops = _boundary_loops(mesh)
    centroids = []
    for loop in loops:
        verts = {v for e in loop for v in e.verts}
        centroids.append(sum((v.co for v in verts), Vector()) / max(len(verts), 1))
    # pair loops by nearest centroid, each used once, only if close
    used, pairs, unpaired = set(), [], []
    order = sorted(range(len(loops)), key=lambda i: -len(loops[i]))
    for i in order:
        if i in used:
            continue
        best, best_d = None, None
        for j in range(len(loops)):
            if j == i or j in used:
                continue
            d = (centroids[i] - centroids[j]).length
            if best is None or d < best_d:
                best, best_d = j, d
        if best is not None and best_d <= BRIDGE_PAIR_MAX_M:
            used |= {i, best}
            pairs.append((i, best, best_d))
        else:
            unpaired.append((i, len(loops[i]), None if best is None else round(best_d, 4)))
    bridged, failed = [], []
    for i, j, d in pairs:
        owner_a = max((f[layer] for e in loops[i] for f in e.link_faces), default=0)
        try:
            result = bmesh.ops.bridge_loops(mesh, edges=list(loops[i]) + list(loops[j]))
            for f in result.get("faces", []):
                f[layer] = owner_a
            bridged.append({"loop_a_edges": len(loops[i]), "loop_b_edges": len(loops[j]),
                            "centroid_gap_m": round(d, 4), "faces": len(result.get("faces", []))})
        except Exception as problem:   # bmesh raises ValueError/RuntimeError
            failed.append({"loop_a_edges": len(loops[i]), "loop_b_edges": len(loops[j]),
                           "why": str(problem)[:160]})
    bmesh.ops.triangulate(mesh, faces=[f for f in mesh.faces if len(f.verts) > 3])
    mesh.to_mesh(data)
    mesh.free()
    data.update()

    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = body
    body.select_set(True)
    wrap = body.modifiers.new(name="af_wrap_all", type="SHRINKWRAP")
    wrap.target = master
    wrap.wrap_method = "NEAREST_SURFACEPOINT"
    bpy.ops.object.modifier_apply(modifier=wrap.name)
    data.calc_loop_triangles()
    return body, names, {"loops": len(loops), "pairs_bridged": bridged,
                         "pairs_failed": failed, "loops_unpaired": unpaired}


def duplicate_surface_pairs(obj, distance=DUPLICATE_SURFACE_M):
    """Face pairs that are not neighbours yet sit on top of each other
    (centroid within `distance` and normals aligned): a doubled skin."""
    import bmesh
    from mathutils.kdtree import KDTree

    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.faces.ensure_lookup_table()
    mesh.normal_update()
    tree = KDTree(len(mesh.faces))
    centres = [f.calc_center_median() for f in mesh.faces]
    for i, c in enumerate(centres):
        tree.insert(c, i)
    tree.balance()
    pairs = 0
    for i, f in enumerate(mesh.faces):
        neighbours = {o.index for e in f.edges for o in e.link_faces}
        for _co, j, _d in tree.find_range(centres[i], distance):
            if j <= i or j in neighbours:
                continue
            if f.normal.dot(mesh.faces[j].normal) > 0.9:
                pairs += 1
    mesh.free()
    return pairs


def region_face_counts(body, names):
    import bmesh

    mesh = bmesh.new()
    mesh.from_mesh(body.data)
    layer = mesh.faces.layers.int.get("af_region")
    counts = {n: 0 for n in names}
    if layer is not None:
        for f in mesh.faces:
            counts[names[f[layer]]] += 1
    mesh.free()
    return counts


def run_identity_2(job: dict) -> dict:
    """`retopo-identity-2`: Stage B attempt 2, one bounded pass."""
    import bpy
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hybrid_retopo identity-2")
    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-b2"
    out_dir.mkdir(parents=True, exist_ok=True)

    snapshots = common.require_snapshots(job)
    glb = next((s for s in snapshots if "model.glb" in str(s.path)), None)
    if glb is None:
        raise common.JobError("no approved master in the snapshots")
    glb_sha, _ = common.sha256_file(Path(glb.path))
    contract = retopo_head.load_contract(job["repo_root"])
    offset = np.array(contract["interfaces"]["frame"][
        "candidate_to_master_offset_m"], dtype=np.float64)
    allocation = dict(contract["interfaces"]["triangle-targets"]["regions"])

    target, master_triangles = fast_preview.import_master(glb.path)
    rig = fast_preview.candidate_armature(job["candidate"]["path"])
    segments = t4_donor.bone_segments(rig)
    source_overlaps = fast_preview.self_intersections(target)
    master_tree = _bvh(target)

    working = functional_objects(job["candidate"]["path"])
    functional = sum(len(o.data.loop_triangles) for o in working.values())

    # 1 + 2: allocation and per-region remesh from capped cuts
    parts = split_by_region(target, segments, offset)
    regions, ledger = {}, {}
    for name, part in sorted(parts.items()):
        want = int(allocation.get(name, 2000))
        if name == "head-face-ears":
            want = max(2000, want - functional)
        adaptivity = (ADAPTIVITY_IDENTITY if name in IDENTITY_REGIONS
                      else ADAPTIVITY_BROAD)
        region, report = remesh_to_budget(part, want, adaptivity)
        voxel = report["trials"][-1]["voxel_m"] if report["trials"] else BLOCKOUT_VOXEL_M
        # 3: trim to territory (band + caps), then 4: relax and wrap
        report["trim"] = trim_to_territory(region, target, master_tree, segments,
                                           offset, name, voxel)
        report["relax"] = relax_and_wrap(region, target)
        report["debris"] = remove_debris(region)
        region.data.calc_loop_triangles()
        report["after_trim_relax_debris"] = len(region.data.loop_triangles)
        regions[name] = region
        ledger[name] = report
        bpy.data.objects.remove(part, do_unlink=True)

    # 5: assemble one body, owners kept per face
    body, names, assembly = assemble_body(regions, target)
    for region in regions.values():
        bpy.data.objects.remove(region, do_unlink=True)
    counts = region_face_counts(body, names)
    body_checks = fast_preview.reduction_checks(body)
    body_overlaps = body_checks["self_intersections"]["overlapping_face_pairs"]
    functional_checks = {n: fast_preview.reduction_checks(o) for n, o in working.items()}
    duplicates = duplicate_surface_pairs(body)
    body_triangles = len(body.data.loop_triangles)
    whole = body_triangles + functional
    added = body_overlaps - source_overlaps

    # 6: the gates, all at once
    problems = []
    if added > 0:
        problems.append("%d self-intersections added beyond the master's %d" % (added, source_overlaps))
    if body_checks["open_borders"]["boundary_edges"]:
        problems.append("open seam: %d boundary edges on the body" %
                        body_checks["open_borders"]["boundary_edges"])
    if body_checks["non_manifold"]["edges"]:
        problems.append("%d non-manifold edges on the body" % body_checks["non_manifold"]["edges"])
    if duplicates:
        problems.append("%d duplicate-surface face pairs" % duplicates)
    for name, n in counts.items():
        if n == 0:
            problems.append("owner merge: region %s owns no faces" % name)
    for hint in FUNCTIONAL_HINTS:
        if not any(hint in n.lower() for n in working):
            problems.append("functional object missing: %s" % hint)
    if len(working) < 5:
        problems.append("only %d functional objects found, 5 expected" % len(working))
    if whole > CEILING:
        problems.append("%d triangles is over %d" % (whole, CEILING))
    if assembly["pairs_failed"]:
        problems.append("%d interface bridges failed" % len(assembly["pairs_failed"]))

    # 7: boards -- candidate clay + wireframe, target textured + clay + wireframe
    display = assembled_copy("af_stage_b2", [body] + list(working.values()))
    cameras = fast_preview.frame_cameras(display, segments, offset)
    cameras = {k: v for k, v in cameras.items() if k in BOARD_VIEWS_B2}
    boards = {}
    for treatment in ("textured", "clay", "wireframe"):
        engine_treatment = "textured" if treatment == "textured" else "clay"
        render_common.configure_scene(treatment=engine_treatment,
                                      resolution=render_common.BOARD_RESOLUTION)
        extra = (render_common.wireframe_modifier() if treatment == "wireframe" else [])
        for name in cameras:
            subjects = (("candidate", display, "candidate"), ("meshy-target", target, "target"))
            if treatment == "textured":
                subjects = (("meshy-target", target, "target"),)
            for subject, obj, tag in subjects:
                image = out_dir / f"{tag}-{name}-{treatment}-{operation}.png"
                if image.exists():
                    raise common.JobError(f"{image} already exists")
                boards[f"{tag}|{name}|{treatment}"] = {
                    "path": str(image), "subject": subject, "treatment": treatment,
                    "block": render_common.render_to(
                        image, cameras[name], treatment=engine_treatment,
                        allow_list=[obj.name], subject=subject,
                        tile="whole-character", subject_of={obj.name: subject})}
        for obj, mod in extra:
            obj.modifiers.remove(mod)
    bpy.data.objects.remove(display, do_unlink=True)

    # 8: save the candidate -- bytes, not a recipe
    blend = Path(job["staging"]) / "candidate.blend"
    for o in list(bpy.data.objects):
        if o.name.startswith("af_blockout_trial") or o.name.endswith("_try"):
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    report_path = stage_report.write_stage_report(
        blend, "lord_z hybrid_retopo identity-2",
        extra={"operation_id": operation, "verdict": "REFUSED" if problems else "BUILT"})
    blend_sha, blend_bytes = common.sha256_file(blend)

    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "retopo-identity-2",
        "route": "HYBRID_GAME_ASSET_RETOPO",
        "stage": "B -- identity-priority topology, attempt 2 of 2",
        "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": owner,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "appearance_authority": {"path": str(glb.path), "sha256": glb_sha,
                                 "gate": "GATE-LB-VR1-VISUAL", "triangles": master_triangles},
        "rig_authority": {"path": str(job["candidate"]["path"]),
                          "sha256": job["candidate"]["sha256"]},
        "rollback_baseline": "Stage A lord-z-stagea4-20260919T043035Z: 63,980 triangles, "
                             "one component, 0 boundary, 0 non-manifold, -18 added intersections",
        "attempt_1": "lord-z-stageb3-20260919T045743Z REFUSED: 220 added self-intersections, "
                     "dark abdomen seam, floating speck, crystalline skin, debris",
        "method": {
            "1_allocation": allocation,
            "2_remesh": "capped region cuts, voxel remesh to budget, identity/broad adaptivity",
            "3_trim": "faces re-assigned to nearest bone segment; band and interior caps deleted",
            "4_relax_wrap": {"iterations": RELAX_ITERATIONS, "smooth_factor": RELAX_SMOOTH_FACTOR,
                             "smooth_repeat": RELAX_SMOOTH_REPEAT,
                             "wrap": "NEAREST_SURFACEPOINT onto the master, boundary ring pinned"},
            "5_assemble": "adjacent boundary loops paired by proximity and bridged; owner per face "
                          "in af_region; final whole-body shrinkwrap; functional objects separate",
        },
        "region_ledger": ledger,
        "assembly": assembly,
        "owner_face_counts": counts,
        "functional_objects": {n: len(o.data.loop_triangles) for n, o in working.items()},
        "functional_triangles": functional,
        "triangles_body": body_triangles, "triangles_with_functional": whole,
        "ceiling": CEILING, "reserve_still_identified": RESERVE,
        "self_intersections": {"in_the_intact_master": source_overlaps,
                               "body": body_overlaps, "ADDED": added},
        "duplicate_surface_pairs": duplicates,
        "body_checks": body_checks,
        "functional_checks": functional_checks,
        "boards": boards,
        "candidate_textured_boards": (
            "NOT AT THIS STAGE: a remesh carries no UVs; the master's colour arrives at "
            "Stage C through the bake. The TARGET is shown textured under "
            "BRIGHT_VIVID_REVIEW beside the candidate's clay and wireframe."),
        "candidate_blend": {"path": str(blend), "sha256": blend_sha, "bytes": blend_bytes,
                            "stage_report": str(report_path)},
        "problems": problems,
        "verdict": "REFUSED" if problems else "IDENTITY_TOPOLOGY_BUILT",
        "approves": "NOTHING. Gary judges the visible form from the boards.",
        "seconds": round(time.time() - started, 3),
        "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
