# -*- coding: utf-8 -*-
"""POSE BOARDS -- read-only, matched, framed by measurement (Gary 2026-09-22:
"Stop again with matched before/after close-ups and full-character boards for
only the refused regions", and "render palm-side and back-of-hand views in
addition to the current side-biased views").

Loads TWO candidates -- a BEFORE and an AFTER -- into one scene, poses both
armatures identically, and renders each named view of each subject under ONE
camera block and ONE lighting block, so a before/after pair is comparable by
construction. A view is framed from the MEASURED extent of the bones it names
(the 0.25 m fixed distance of run 114042Z framed skin, not a hand), and the
camera is placed from the subject's own bounds so both halves of a pair sit
at the same size. Writes images and a receipt. Writes no .blend, changes
nothing, approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common

RECEIPT_SCHEMA = "af-lord-z-pose-boards/1"
INSTRUMENT = "pose_boards"
INSTRUMENT_VERSION = "1"
AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}
FRAME_GAIN = 2.6
#: a view names the bones it frames and the direction it looks FROM, in the
#: subject's own frame (x right, -y front, z up)
VIEWS = {
    "hand-left-palm": {"bones": ("LeftHand", "LeftMiddleProximal", "LeftMiddleDistal", "LeftThumbDistal"), "dir": (0.35, -0.55, -0.75)},
    "hand-left-back": {"bones": ("LeftHand", "LeftMiddleProximal", "LeftMiddleDistal", "LeftThumbDistal"), "dir": (0.35, -0.35, 0.87)},
    "hand-left-side": {"bones": ("LeftHand", "LeftMiddleProximal", "LeftMiddleDistal"), "dir": (0.92, -0.35, 0.15)},
    "hand-right-palm": {"bones": ("RightHand", "RightMiddleProximal", "RightMiddleDistal", "RightThumbDistal"), "dir": (-0.35, -0.55, -0.75)},
    "hand-right-back": {"bones": ("RightHand", "RightMiddleProximal", "RightMiddleDistal", "RightThumbDistal"), "dir": (-0.35, -0.35, 0.87)},
    "hand-right-side": {"bones": ("RightHand", "RightMiddleProximal", "RightMiddleDistal"), "dir": (-0.92, -0.35, 0.15)},
    "elbow-left": {"bones": ("LeftUpperArm", "LeftLowerArm"), "dir": (0.45, -0.85, 0.25)},
    "elbow-right": {"bones": ("RightUpperArm", "RightLowerArm"), "dir": (-0.45, -0.85, 0.25)},
    "wrist-left": {"bones": ("LeftLowerArm", "LeftHand"), "dir": (0.5, -0.8, 0.3)},
    "wrist-right": {"bones": ("RightLowerArm", "RightHand"), "dir": (-0.5, -0.8, 0.3)},
    "hip": {"bones": ("Hips", "LeftUpperLeg", "RightUpperLeg"), "dir": (0.6, -0.75, 0.25)},
    "knee-left": {"bones": ("LeftUpperLeg", "LeftLowerLeg"), "dir": (0.5, -0.82, 0.25)},
    "knee-right": {"bones": ("RightUpperLeg", "RightLowerLeg"), "dir": (-0.5, -0.82, 0.25)},
    "neck": {"bones": ("Neck", "Head", "UpperChest"), "dir": (0.45, -0.85, 0.25)},
    "whole": {"bones": None, "dir": (0.0, -1.0, 0.0)},
    "whole-three-quarter": {"bones": None, "dir": (0.6, -0.8, 0.0)},
}


def _apply(rig, rot):
    import bpy
    for b in rig.pose.bones:
        b.rotation_mode = "XYZ"; b.rotation_euler = (0.0, 0.0, 0.0); b.location = (0.0, 0.0, 0.0); b.scale = (1.0, 1.0, 1.0)
    for name, spec in (rot or {}).items():
        b = rig.pose.bones.get(name)
        if b is None:
            continue
        axis, deg = spec
        e = list(b.rotation_euler); e[AXIS_INDEX[axis]] = math.radians(float(deg)); b.rotation_euler = e
    bpy.context.view_layer.update()


def _load(path: Path, tag: str):
    import bpy
    with bpy.data.libraries.load(str(path), link=False) as (src, dst):
        dst.objects = list(src.objects); dst.images = list(src.images); dst.materials = list(src.materials)
    mesh = rig = None
    for o in dst.objects:
        if o is None:
            continue
        bpy.context.scene.collection.objects.link(o)
        if o.type == "MESH" and o.name.startswith("af_candidate"):
            mesh = o
        if o.type == "ARMATURE":
            rig = o if rig is None or len(o.data.bones) > len(rig.data.bones) else rig
    if mesh is None or rig is None:
        raise common.JobError("%s carries no af_candidate and armature" % path)
    mesh.name = "af_%s" % tag; rig.name = "af_rig_%s" % tag
    bpy.context.view_layer.update()
    return mesh, rig


def _frame(rig, mesh, bones, direction):
    """Camera spec from the MEASURED extent of the named bones (or the whole subject)."""
    A = np.array(rig.matrix_world)
    if bones:
        pts = []
        for n in bones:
            b = rig.data.bones.get(n)
            if b is None:
                continue
            pts.append(np.array(b.head_local) @ A[:3, :3].T + A[:3, 3]); pts.append(np.array(b.tail_local) @ A[:3, :3].T + A[:3, 3])
        pts = np.array(pts)
    else:
        me = mesh.data; n_ = len(me.vertices); co = np.empty(n_ * 3); me.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
        M = np.array(mesh.matrix_world); pts = co @ M[:3, :3].T + M[:3, 3]
    aim = pts.mean(axis=0); span = max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 0.05)
    eye = np.asarray(direction, dtype=np.float64); eye /= np.linalg.norm(eye)
    return {"position_m": (aim + eye * span * FRAME_GAIN).tolist(), "look_at_m": aim.tolist(), "focal_mm": 85.0, "span_m": round(span, 4)}


def run_boards(job: dict) -> dict:
    import bpy
    from factory.qa import writerprovenance, boardevidence

    started = time.time(); operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "boards"; out_dir.mkdir(parents=True, exist_ok=True)
    timeline, problems = [], []
    def mark(w): timeline.append({"t_s": round(time.time() - started, 1), "step": w})
    subjects = {}
    bpy.ops.wm.read_homefile(use_empty=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for tag in ("before", "after"):
        spec = job.get(tag)
        if not spec:
            continue
        p = Path(spec["path"]); sha, _ = common.sha256_file(p)
        if spec.get("sha256") and spec["sha256"] != sha:
            raise common.JobError("%s is not the named candidate" % tag)
        mesh, rig = _load(p, tag)
        subjects[tag] = {"path": str(p), "sha256": sha, "mesh": mesh, "rig": rig}
        mark("%s loaded: %s" % (tag, sha[:12]))
    if not subjects:
        raise common.JobError("no subject given")
    poses = job["poses"]            # {name: {"rot": {...}, "keys": {shape: value}}}
    views = [v for v in job.get("views") or list(VIEWS) if v in VIEWS]
    render_common.configure_scene(treatment="textured", resolution=render_common.BOARD_RESOLUTION)
    render_common.colour_management(bpy.context.scene)
    boards, blocks = {}, {}
    for pname, pspec in poses.items():
        for tag, s in subjects.items():
            _apply(s["rig"], pspec.get("rot"))
            ks = s["mesh"].data.shape_keys
            if ks:
                for kb in ks.key_blocks:
                    if kb.name != "Basis":
                        kb.value = float((pspec.get("keys") or {}).get(kb.name, 0.0))
            bpy.context.view_layer.update()
        for view in views:
            spec_by_tag = {}
            for tag, s in subjects.items():
                spec_by_tag[tag] = _frame(s["rig"], s["mesh"], VIEWS[view]["bones"], VIEWS[view]["dir"])
            # ONE camera for the pair: the before subject's framing, so the two are comparable
            spec = spec_by_tag.get("before") or spec_by_tag["after"]
            for tag, s in subjects.items():
                cam = render_common.place_camera("af-pb-%s-%s-%s" % (pname, tag, view), spec)
                bpy.context.view_layer.update()
                image = out_dir / f"{pname}-{tag}-{view}.png"
                blk = render_common.render_to(image, cam, treatment="textured", allow_list=[s["mesh"].name], subject="candidate", tile="whole-character", subject_of={s["mesh"].name: "candidate"})
                boards[f"{pname}|{tag}|{view}"] = {"path": str(image), "camera_spec": spec}
                blocks.setdefault(f"{pname}|{view}", {})[tag] = blk
        mark("pose %s rendered" % pname)
    # every pair must share its camera block, or the comparison is void
    unmatched = []
    for key, pair in blocks.items():
        if len(pair) == 2 and boardevidence.camera_digest(pair["before"]) != boardevidence.camera_digest(pair["after"]):
            unmatched.append(key)
    if unmatched:
        problems.append("unmatched camera blocks: %s" % unmatched[:5])
    for tag, s in subjects.items():
        _apply(s["rig"], {})
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "pose-boards", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "blender_version": common.blender_version(), "read_only": True,
        "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "subjects": {t: {"path": s["path"], "sha256": s["sha256"]} for t, s in subjects.items()},
        "poses": {k: {"rot": {n: list(v) for n, v in (p.get("rot") or {}).items()}, "keys": p.get("keys") or {}} for k, p in poses.items()},
        "views": views, "frame_gain": FRAME_GAIN, "boards": boards, "lighting": render_common.lighting_block(bpy.context.scene),
        "timeline": timeline, "problems": problems, "verdict": "BOARDS" if not problems else "BOARDS_UNMATCHED",
        "output": {"candidate_written": False, "read_only": True},
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
