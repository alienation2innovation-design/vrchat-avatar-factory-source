"""Produce a FACE REVIEW checkpoint: a fresh, review-only .blend (NOT a candidate) with a labelled timeline of face states, for interactive viewing in Blender.

    blender --background --python blender_scripts/qa/face_checkpoint.py --
        --source <candidate.blend> --spec <spec.json> --out <new dir> --authorization <authorization.json>

The source is only OPENED. The review blend is a copy made in memory and saved ONCE to `<out>/face-review.blend`; it carries shape-key and eye-bone keyframes (constant
interpolation, so each state is HELD) with a timeline marker per state, plus `<out>/face-review.checkpoint.json` (the sidecar `tools.af.open_interactive.check_checkpoint` reads):
source sha256 binding, the output's sha256, the timeline labels and a face startup view. It is labelled FACE_REVIEW_CHECKPOINT_NOT_A_CANDIDATE: never exported, built, tested,
promoted or published, and its hash must never be used as a candidate hash.

STATES (frame: label): 1 neutral; 12 AA; 24 PP; 36 OU; 48 BLINK half; 60 BLINK full; 72 gaze up; 84 gaze down; 96 gaze left; 108 gaze right; 120 neutral again.
Mouth/blink states drive the body's own shape keys (vrc.v_aa, vrc.v_pp, vrc.v_ou, Blink) at full or half value. Gaze states rotate the eye bones by a fixed REVIEW angle about the
documented local axes (local X + raises the gaze, local Z + turns toward the character's left: lb_face f5_finalize rotation_convention); they are a review pose, not the descriptor's
authored limits. Lower teeth/tongue companions are driven by the same-named keys when they exist on their meshes.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

# Blender's sys.path is the script directory, not the repository: the factory imports below need the root (the probe and the stage do the same).
REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-face-review-checkpoint/1"
KIND = "FACE_REVIEW_CHECKPOINT_NOT_A_CANDIDATE"
REQUIRED_KEYS = ("vrc.v_aa", "vrc.v_pp", "vrc.v_ou", "Blink")
GAZE_DEG = 15.0
#: (frame, label, {shape key: value}, gaze) ; gaze in {None, up, down, left, right}
TIMELINE = [
    (1, "neutral", {}, None), (12, "AA (vrc.v_aa 1.0)", {"vrc.v_aa": 1.0}, None), (24, "PP (vrc.v_pp 1.0)", {"vrc.v_pp": 1.0}, None), (36, "OU (vrc.v_ou 1.0)", {"vrc.v_ou": 1.0}, None),
    (48, "BLINK half (Blink 0.5)", {"Blink": 0.5}, None), (60, "BLINK full (Blink 1.0)", {"Blink": 1.0}, None),
    (72, "gaze up (review %d deg)" % GAZE_DEG, {}, "up"), (84, "gaze down (review %d deg)" % GAZE_DEG, {}, "down"),
    (96, "gaze left (review %d deg)" % GAZE_DEG, {}, "left"), (108, "gaze right (review %d deg)" % GAZE_DEG, {}, "right"), (120, "neutral again", {}, None),
]
GAZE_EULER = {None: (0.0, 0.0), "up": (1.0, 0.0), "down": (-1.0, 0.0), "left": (0.0, 1.0), "right": (0.0, -1.0)}      # (x, z) sign about the eye bone's local axes


class CheckpointRefused(Exception):
    pass


#: ATTRIBUTION (review-only): flat diagnostic colours that say WHICH faces a visible strip lies on. Colours are bright and unlike the avatar's palette on purpose.
ATTRIBUTION_SETS = (("AF_REVIEW_SOCKET_LEFT", "eye_left_positive_x", False, (1.0, 0.0, 0.0), "Left eye lb_interior socket faces (flagged)"),
                    ("AF_REVIEW_SOCKET_RIGHT", "eye_right_negative_x", False, (0.0, 0.3, 1.0), "Right eye lb_interior socket faces (flagged)"),
                    ("AF_REVIEW_LIDRIM_LEFT", "eye_left_positive_x", True, (1.0, 0.6, 0.0), "Left eye EXTERIOR faces on the rim (first ring, not flagged)"),
                    ("AF_REVIEW_LIDRIM_RIGHT", "eye_right_negative_x", True, (0.0, 0.9, 0.9), "Right eye EXTERIOR faces on the rim (first ring, not flagged)"))


def attribution_legend(sets):
    return [{"material": m, "role": role, "exterior_rim_ring": ring, "colour_rgb": list(c), "faces": n, "what": what} for (m, role, ring, c, what), n in sets]


def apply_attribution(bpy, body, attr, probe_doc):
    """On the REVIEW COPY only: give the verified socket faces (and optionally the first exterior ring around each socket) distinct flat materials. Everything else keeps its original material.

    The three interior components are recomputed from the blend's own lb_interior attribute and must equal the probe's roles and per-component face-index hashes, or the checkpoint refuses.
    """
    from blender_scripts.qa import facial_interior_probe as probe
    mesh = body.data
    nv, nf = len(mesh.vertices), len(mesh.polygons)
    co = np.empty(nv * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    loop_v = np.empty(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", loop_v)
    starts = np.empty(nf, dtype=np.int64)
    totals = np.empty(nf, dtype=np.int64)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    face_verts = [[int(x) for x in loop_v[s:s + t]] for s, t in zip(starts, totals)]
    attribute = mesh.attributes.get("lb_interior")
    if attribute is None or attribute.domain != "FACE" or attribute.data_type != "INT":
        raise CheckpointRefused("the source has no FACE/INT lb_interior attribute")
    flags = np.empty(nf, dtype=np.int64)
    attribute.data.foreach_get("value", flags)
    flagged = [bool(f) for f in flags]
    comps = probe.components(face_verts, flagged)
    centroids = [co[sorted({v for f in c for v in face_verts[f]})].mean(axis=0) for c in comps]
    roles = probe.classify([list(map(float, c)) for c in centroids], [float(c[0]) for c in centroids])
    if roles != probe_doc["roles"]:
        raise CheckpointRefused("interior component roles differ from the probe's: %s vs %s" % (roles, probe_doc["roles"]))
    by_role = {c["role"]: c for c in probe_doc["components"]}
    mi = np.empty(nf, dtype=np.int64)
    mesh.polygons.foreach_get("material_index", mi)
    first = len(body.material_slots)
    sets = []
    for slot, (mat_name, role, ring, colour, _what) in enumerate(ATTRIBUTION_SETS):
        if ring and not attr.get("rim_ring", True):
            continue
        comp = comps[roles[role]]
        got = hashlib.sha256(np.asarray(comp, dtype="<i8").tobytes()).hexdigest()
        if got != by_role[role]["face_indices_sha256"]:
            raise CheckpointRefused("%s faces are not the exact set the probe measured" % role)
        if ring:
            loop = probe.boundary_loop(face_verts, flagged, comp)
            rim_edges = {(min(a, b), max(a, b)) for a, b in zip(loop, loop[1:] + loop[:1])}
            faces = sorted({f for f, vs in enumerate(face_verts) if not flagged[f] and any((min(vs[k], vs[(k + 1) % len(vs)]), max(vs[k], vs[(k + 1) % len(vs)])) in rim_edges for k in range(len(vs)))})
        else:
            faces = list(comp)
        sets.append(((mat_name, role, ring, colour, _what), len(faces)))
        mat = bpy.data.materials.new(mat_name)
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = tuple(colour) + (1.0,)
        bsdf.inputs["Roughness"].default_value = 1.0
        mat.diffuse_color = tuple(colour) + (1.0,)
        body.data.materials.append(mat)
        mi[np.asarray(faces, dtype=np.int64)] = first + len(sets) - 1
    mesh.polygons.foreach_set("material_index", mi)
    return attribution_legend(sets)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def sidecar(source_path, source_sha, out_blend, out_sha, spec_sha, view, frames, parent=None):
    """The checkpoint record: bound to the source, honest about being a review blend."""
    return {"schema": SCHEMA, "kind": KIND, "refusals": [], "output_frames": frames, "scrub_worst_mm": None, "forward_world": [0.0, -1.0, 0.0],
            "candidate": {"path": str(source_path), "sha256": source_sha, "note": "the SOURCE the review blend was made from; this checkpoint is not that candidate"},
            "output": {"path": str(out_blend), "sha256": out_sha, "bytes": Path(out_blend).stat().st_size}, "spec_sha256": spec_sha,
            "timeline": [{"frame": f, "label": lab, "shape_keys": keys, "gaze": g} for f, lab, keys, g in TIMELINE], "view": view,
            "parent_provenance": parent,           # None = the source IS the writer-bound original; otherwise the verified face_finish chain it came from
            "claims": "none: a navigation aid for a person; no approval, no candidate identity, never exported or published"}


def main():
    import bpy

    from factory.supervisor.lease import assert_inherited_transaction
    assert_inherited_transaction("face_checkpoint")
    argv = sys.argv[sys.argv.index("--") + 1:]
    a = dict(zip(argv[::2], argv[1::2]))
    source, spec_path, out_dir, auth_path = (Path(a[k]).resolve() for k in ("--source", "--spec", "--out", "--authorization"))
    if out_dir.exists():
        raise FileExistsError(out_dir)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    src_sha = sha_file(source)
    auth = json.loads(auth_path.read_text(encoding="utf-8"))
    if src_sha != spec["source_sha256"] or auth.get("source_sha256") != src_sha or auth.get("iteration_id") != spec["writer_iteration"]:
        raise CheckpointRefused("source/spec/authorization are not bound to the same source and writer iteration")
    if auth.get("spec_sha256") != sha_file(spec_path):
        raise CheckpointRefused("authorization is bound to a different spec")

    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)                 # READ; the review blend is saved to a different path below
    body = bpy.data.objects.get(spec["body_object"])
    if body is None or body.type != "MESH" or body.data.shape_keys is None:
        raise CheckpointRefused("body %r missing or has no shape keys" % spec["body_object"])
    blocks = body.data.shape_keys.key_blocks
    missing = [k for k in REQUIRED_KEYS if k not in blocks]
    if missing:
        raise CheckpointRefused("required shape keys missing: %s" % missing)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    eyes = []
    for side in ("Left", "Right"):
        name = spec["eye_bones"][side]
        found = [(o, o.pose.bones[name]) for o in arms if name in o.pose.bones]
        if len(found) != 1:
            raise CheckpointRefused("eye bone %r: %d matches (need exactly one)" % (name, len(found)))
        eyes.append(found[0])

    legend = None
    attr = spec.get("attribution")
    if attr:
        probe_path = Path(attr["probe"]).resolve()
        if sha_file(probe_path) != attr["probe_sha256"]:
            raise CheckpointRefused("attribution probe hash mismatch")
        probe_doc = json.loads(probe_path.read_text(encoding="utf-8"))
        if probe_doc.get("status") != "PROBE_OK":
            raise CheckpointRefused("attribution probe is not PROBE_OK")
        legend = apply_attribution(bpy, body, attr, probe_doc)
        if attr.get("hide_eyeballs"):
            for name in spec["eye_objects"].values():
                eye = bpy.data.objects.get(name)
                if eye is None:
                    raise CheckpointRefused("eye object %r missing" % name)
                eye.hide_set(True)                                   # review copy only; the viewer can unhide them in the outliner

    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, TIMELINE[-1][0]
    companions = [o for o in bpy.data.objects if o.type == "MESH" and o != body and o.data.shape_keys and any(k in o.data.shape_keys.key_blocks for k in REQUIRED_KEYS)]
    drivers = [body] + companions
    for _arm, pb in eyes:
        pb.rotation_mode = "XYZ"
    for frame, label, values, gaze in TIMELINE:
        for obj in drivers:
            for key in REQUIRED_KEYS:
                kb = obj.data.shape_keys.key_blocks.get(key)
                if kb is None:
                    continue
                kb.value = float(values.get(key, 0.0))
                kb.keyframe_insert("value", frame=frame)
        x, z = GAZE_EULER[gaze]
        for _arm, pb in eyes:
            pb.rotation_euler = (math.radians(GAZE_DEG) * x, 0.0, math.radians(GAZE_DEG) * z)
            pb.keyframe_insert("rotation_euler", frame=frame)
        scene.timeline_markers.new(label, frame=frame)
    for obj in drivers + [o for o, _ in eyes]:
        ad = obj.data.shape_keys.animation_data if obj.type == "MESH" else obj.animation_data
        if ad and ad.action:
            for fc in ad.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"                                    # each state is HELD
    scene.frame_set(1)
    scene["af_review_only"] = KIND
    scene["af_review_source_sha256"] = src_sha

    heads = [np.array(o.matrix_world) @ np.r_[np.array(pb.head), 1.0] for o, pb in eyes]
    mid = ((heads[0] + heads[1]) / 2.0)[:3]
    view = {"focus_world": [float(mid[0]), float(mid[1]), float(mid[2] - 0.035)], "distance_m": 0.42, "orientation": "front", "shading": "SOLID", "color_type": "MATERIAL" if legend else "TEXTURE",
            "note": "simple held close-up; orbit/zoom freely; toggle clay/material in the UI"}
    out_dir.mkdir(parents=True, exist_ok=False)
    review = out_dir / "face-review.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(review), compress=False)
    out_sha = sha_file(review)
    side = review.with_suffix(".checkpoint.json")
    side.write_text(json.dumps(dict(sidecar(source, src_sha, review, out_sha, sha_file(spec_path), view, TIMELINE[-1][0], auth.get("parent")),
                                                       attribution=None if not legend else {"legend": legend, "probe_sha256": spec["attribution"]["probe_sha256"], "hide_eyeballs": bool(spec["attribution"].get("hide_eyeballs")),
                                                                                            "label": "REVIEW-ONLY DIAGNOSTIC TINTS on a copy: the source and every production material are unchanged; never export this file"}), indent=1) + chr(10), encoding="utf-8")
    if sha_file(source) != src_sha:
        raise CheckpointRefused("the source changed during the run")
    print(json.dumps({"status": "CHECKPOINT_OK", "review_blend": str(review), "sha256": out_sha, "source_sha256": src_sha}))


if __name__ == "__main__":
    try:
        main()
    except CheckpointRefused as exc:
        sys.stderr.write("CHECKPOINT REFUSED: %s\n" % exc)
        raise SystemExit(17)
