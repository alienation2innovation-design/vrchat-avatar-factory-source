"""POSE SNAPSHOT: the only part of a pose measurement that runs inside the application (hang review 2026-11-18).

The session steps m04_measure_pose and h02_hand_orientation used to extract AND calculate in the application's timer callback.  They now call `session_step` here, which
only reads the scene (posed and rest skin, triangles, weights, posed and rest bones of the original and the candidate), checks that the candidate shown is the saved
version it is bound to, and writes one snapshot file.  Everything that is calculated from it runs outside the application (factory/qa/pose_measure.py through
tools/diag_measure.py), on the snapshot's bytes, so a later pose cannot change a pending result and a long calculation cannot stop the window answering.

A snapshot (.npz) holds, per figure f in `figures`:  f_body_rest, f_body_posed, f_body_tri, f_garments_posed, f_garments_tri, f_body_groups, f_body_w_vertex /
_bone / _value (sparse weights: vertex index, index into f_body_groups, weight), the same for garments, f_bone_names, f_bone_parent (index, -1 = none),
f_bone_rest_head / _tail, f_bone_pose_head / _tail (armature space) and f_bone_pose_quat; and `meta`, a JSON text: schema, session, request, pose label, the candidate
binding (version, file sha256, dependency digest, motion-state equality), a signature of the posed bones, the seconds each extraction section took, and when.

`selftest` builds two synthetic figures of a requested size in an EMPTY scene, poses them, runs the very same extraction on them and removes them again: it is how the
extraction's cost inside the application is measured without loading an avatar (the diagnostic queue's `selftest` request; empty-scene sessions only)."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

SNAPSHOT_SCHEMA = "af-pose-snapshot/1"
FIGURE_OBJECTS = {"original": ("Armature", "Lord_Z_Base_Body", "Lord_Z_Garments"), "candidate": ("ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments")}
PER_FIGURE = ("body_rest", "body_posed", "body_tri", "garments_posed", "garments_tri", "body_groups", "body_w_vertex", "body_w_bone", "body_w_value", "garments_groups",
              "garments_w_vertex", "garments_w_bone", "garments_w_value", "bone_names", "bone_parent", "bone_rest_head", "bone_rest_tail", "bone_pose_head", "bone_pose_tail", "bone_pose_quat")
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------------------------------------ extraction (application side)
def _mesh_arrays(ob, dg):
    me = ob.data
    nv = len(me.vertices)
    rest = np.empty(nv * 3, np.float32)
    (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", rest)
    e = ob.evaluated_get(dg)
    em = e.to_mesh()
    posed = np.empty(len(em.vertices) * 3, np.float32)
    em.vertices.foreach_get("co", posed)
    em.calc_loop_triangles()
    tri = np.empty(len(em.loop_triangles) * 3, np.int32)
    em.loop_triangles.foreach_get("vertices", tri)
    e.to_mesh_clear()
    return rest.reshape(-1, 3), posed.reshape(-1, 3), tri.reshape(-1, 3)


def _sparse_weights(ob):
    vi, gi, val = [], [], []
    for v in ob.data.vertices:
        i = v.index
        for ge in v.groups:
            vi.append(i); gi.append(ge.group); val.append(ge.weight)
    return [g.name for g in ob.vertex_groups], np.asarray(vi, np.int32), np.asarray(gi, np.int32), np.asarray(val, np.float32)


def extract_figure(arm, body, garments, dg) -> tuple:
    """(arrays of one figure, seconds per section).  Reads only; nothing in the scene is changed."""
    sec, t = {}, time.perf_counter()
    rest, posed, tri = _mesh_arrays(body, dg)
    grest, gposed, gtri = _mesh_arrays(garments, dg) if garments is not None else (np.zeros((0, 3), np.float32),) * 2 + (np.zeros((0, 3), np.int32),)
    sec["meshes_s"] = time.perf_counter() - t; t = time.perf_counter()
    groups, vi, gi, val = _sparse_weights(body)
    ggroups, gvi, ggi, gval = _sparse_weights(garments) if garments is not None else ([], np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32))
    sec["weights_s"] = time.perf_counter() - t; t = time.perf_counter()
    bones = list(arm.data.bones)
    names = [b.name for b in bones]
    idx = {n: i for i, n in enumerate(names)}
    pb = arm.pose.bones
    out = {"body_rest": rest, "body_posed": posed, "body_tri": tri, "garments_posed": gposed, "garments_tri": gtri,
           "body_groups": np.array(groups), "body_w_vertex": vi, "body_w_bone": gi, "body_w_value": val,
           "garments_groups": np.array(ggroups), "garments_w_vertex": gvi, "garments_w_bone": ggi, "garments_w_value": gval,
           "bone_names": np.array(names), "bone_parent": np.array([idx[b.parent.name] if b.parent else -1 for b in bones], np.int32),
           "bone_rest_head": np.array([list(b.head_local) for b in bones], np.float64), "bone_rest_tail": np.array([list(b.tail_local) for b in bones], np.float64),
           "bone_pose_head": np.array([list(pb[n].head) for n in names], np.float64), "bone_pose_tail": np.array([list(pb[n].tail) for n in names], np.float64),
           "bone_pose_quat": np.array([list(pb[n].rotation_quaternion) if pb[n].rotation_mode == "QUATERNION" else list(pb[n].matrix_basis.to_quaternion()) for n in names], np.float64)}
    sec["bones_s"] = time.perf_counter() - t
    return out, sec


def extract(bpy, objects=None) -> tuple:
    """(arrays, meta parts) for every figure present.  `objects`: {figure: (armature, body, garments) object names}; default the session's own names."""
    dg = bpy.context.evaluated_depsgraph_get()
    arrays, sections, present = {}, {}, []
    for fig, (an, bn, gn) in (objects or FIGURE_OBJECTS).items():
        arm, body, gar = bpy.data.objects.get(an), bpy.data.objects.get(bn), bpy.data.objects.get(gn)
        if arm is None or body is None:
            continue
        a, sec = extract_figure(arm, body, gar, dg)
        arrays.update({"%s_%s" % (fig, k): v for k, v in a.items()})
        sections[fig] = {k: round(v, 4) for k, v in sec.items()}
        present.append(fig)
    arrays["figures"] = np.array(present)
    return arrays, sections


def pose_signature(arrays) -> str:
    h = hashlib.sha256()
    for fig in [str(x) for x in arrays["figures"]]:
        for k in ("bone_pose_head", "bone_pose_tail", "bone_pose_quat", "body_posed"):
            h.update(np.ascontiguousarray(arrays["%s_%s" % (fig, k)]).tobytes())
    return h.hexdigest()


def write_snapshot(path, arrays, meta) -> str:
    """write once, to a new name; returns the snapshot's sha256.  The file is built under a temporary name of its own and published without replacing anything
    (factory.avatar.publish_once): a destination that exists, also one that appears while the snapshot is being written, is left exactly as it is and this raises
    FileExistsError."""
    from factory.avatar import publish_once as PO
    path = Path(path)
    if os.path.lexists(str(path)):
        raise FileExistsError("a snapshot is written once: %s exists" % path)
    with PO.staged(path) as tmp:
        with open(tmp, "wb") as fh:
            np.savez(fh, meta=np.array(json.dumps(meta)), **arrays)
        sha = _sha_file(tmp)                                             # the bytes that are about to be published; the destination is a link to (or a copy of) exactly these
    return sha


def load_snapshot(path) -> tuple:
    """(arrays as a dict, meta dict); raises ValueError when the file is not a complete snapshot"""
    try:
        z = np.load(path, allow_pickle=False)
        arrays = {k: z[k] for k in z.files}
    except Exception as exc:  # noqa: BLE001 - a truncated or foreign file is not a snapshot
        raise ValueError("the snapshot cannot be read (%s: %s)" % (type(exc).__name__, str(exc)[:120]))
    try:
        meta = json.loads(str(arrays.pop("meta")))
    except Exception:  # noqa: BLE001
        raise ValueError("the snapshot has no readable meta record")
    if meta.get("schema") != SNAPSHOT_SCHEMA or "figures" not in arrays:
        raise ValueError("the file is not an %s snapshot" % SNAPSHOT_SCHEMA)
    for fig in [str(x) for x in arrays["figures"]]:
        missing = [k for k in PER_FIGURE if "%s_%s" % (fig, k) not in arrays]
        if missing:
            raise ValueError("the snapshot lacks %s for figure %s" % (", ".join(missing[:4]), fig))
    if pose_signature(arrays) != meta.get("pose_signature"):
        raise ValueError("the snapshot's arrays do not carry the pose signature its meta record names")
    return arrays, meta


# ------------------------------------------------------------------------------------------------------------------------------------------------ the session step
def _dense(n_vertices, groups, vi, gi, val, order):
    W = np.zeros((n_vertices, len(order)), np.float32)
    col = {g: j for j, g in enumerate(order)}
    m = np.array([col.get(groups[g], -1) for g in range(len(groups))], int)
    keep = m[gi] >= 0
    W[vi[keep], m[gi][keep]] = val[keep]
    return W


def motion_state_against_reference(bpy, arrays, ref_path, candidate_sha256) -> dict:
    """the candidate shown against the SAVED file's own arrays (weights joined by vertex-group name, every shape key, rest bone matrices): what m04 checked before it bound a
    measurement to a saved version.  Uses the weights this snapshot extracted, so the check costs no second pass over the mesh."""
    R = np.load(ref_path, allow_pickle=False)
    if str(R["saved_sha256"]) != candidate_sha256:
        raise AssertionError("the motion-state reference belongs to another file")
    out = {"reference": Path(ref_path).name, "reference_sha256": _sha_file(ref_path)}
    ok = True
    for key, pre in (("ARM_A_Body", "candidate_body"), ("ARM_A_Garments", "candidate_garments")):
        ob = bpy.data.objects[key]
        groups = [str(x) for x in arrays[pre + "_groups"]]
        ref_groups = [str(x) for x in R[key + "_groups"]]
        okg = sorted(groups) == ref_groups
        dw = None
        if okg:
            W = _dense(len(ob.data.vertices), groups, arrays[pre + "_w_vertex"], arrays[pre + "_w_bone"], arrays[pre + "_w_value"], ref_groups)
            dw = float(np.abs(W.astype(float) - R[key + "_W"].astype(float)).max()) if W.shape == R[key + "_W"].shape else None
        kb = ob.data.shape_keys.key_blocks if ob.data.shape_keys else []
        okk = [k.name for k in kb] == [str(x) for x in R[key + "_key_names"]]
        dk = None
        if okk:
            dk = 0.0
            buf = np.empty(len(ob.data.vertices) * 3, np.float32)
            for i, k in enumerate(kb):
                k.data.foreach_get("co", buf)
                dk = max(dk, float(np.abs(buf.reshape(-1, 3).astype(float) - R[key + "_keys"][i].astype(float)).max()))
        out[key] = {"vertex_groups_identical_by_name": bool(okg), "max_weight_difference": dw, "shape_key_names_identical": bool(okk), "max_shape_key_difference_mm": None if dk is None else round(dk * 1000, 6)}
        ok = ok and okg and dw is not None and dw <= 1e-6 and okk and dk is not None and dk <= 0.0000005
    bn = [str(x) for x in R["bone_names"]]
    ab = bpy.data.objects["ARM_A_Armature"].data.bones
    okb = sorted(b.name for b in ab) == bn
    db = max(float(np.abs(np.array(ab[n].matrix_local, float) - R["bone_matrix"][i]).max()) for i, n in enumerate(bn)) if okb else None
    out["bones"] = {"names_identical": bool(okb), "max_rest_matrix_difference": db}
    out["equal"] = bool(ok and okb and db is not None and db <= 1e-6)
    return out


def session_step(ns, kind) -> dict:
    """What the live steps m04_measure_pose.py (kind 'pose') and h02_hand_orientation.py (kind 'hands') now do, in the session's own namespace `ns`:
    ARGS: label=<name>  out=<snapshot .npz under candidate/, new>  version=<saved version shown>  |  trial=<name of an unsaved trial: bound to nothing, never evidence>.
    It extracts and writes the snapshot and returns its record.  The measurement itself is `python -m tools.diag_measure <kind> --snapshot ... --out ...`, outside the
    application (a `compute` step of tools/diag_batch.py), and only that result is a measurement."""
    bpy, D, ARGS, STATE = ns["bpy"], Path(ns["D"]), ns.get("ARGS", {}), ns.get("STATE", {})
    OUT = D / "candidate"
    t_all = time.perf_counter()
    name = str(ARGS["out"])
    if not name.endswith(".npz") or "/" in name or "\\" in name:
        raise ValueError("out must be a new .npz file name under candidate/")
    dst = OUT / name
    if dst.exists():
        raise FileExistsError("a snapshot is written once: %s exists" % dst)
    trial = str(ARGS.get("trial", ""))
    arrays, sections = extract(bpy)
    t_ext = time.perf_counter() - t_all
    t = time.perf_counter()
    binding = {"version": "TRIAL " + trial, "candidate_sha256": None, "dependency_digest": None, "rest_coordinates_equal_the_saved_file": None, "motion_state": None} if trial else None
    if not trial:
        version = str(ARGS["version"])
        man = json.loads((OUT / "deps" / version / "MANIFEST.json").read_text())
        rbk = json.loads((OUT / ("readback_lord-z-arm-a-%s.json" % version)).read_text())
        same = hashlib.sha256(np.ascontiguousarray(arrays["candidate_body_rest"]).tobytes()).hexdigest() == rbk["meshes"]["body"]["coordinates_sha256_float32"]
        if not same:
            raise AssertionError("the candidate shown is not the saved %s" % version)
        ref = OUT / ("motion_state_reference_%s.npz" % version)
        if not ref.is_file():
            raise AssertionError("no motion-state reference for %s: run x05_motion_state_equals_saved.py with reference= first" % version)
        motion = motion_state_against_reference(bpy, arrays, ref, man["candidate_sha256"])
        if not motion["equal"]:
            raise AssertionError("the candidate shown does NOT move like the saved %s (weights / shape keys / bones differ): %s" % (version, json.dumps(motion)))
        binding = {"version": version, "candidate_sha256": man["candidate_sha256"], "dependency_digest": man["dependency_digest"], "rest_coordinates_equal_the_saved_file": bool(same), "motion_state": motion}
    t_bind = time.perf_counter() - t
    sess = {}
    try:
        sess = json.loads((D / "SESSION.json").read_text())
    except Exception:  # noqa: BLE001 - recorded as unknown; the measuring tool refuses a snapshot without a session
        pass
    meta = {"schema": SNAPSHOT_SCHEMA, "kind": kind, "label": str(ARGS.get("label", "")), "pose": str(STATE.get("pose_label", "neutral")), "session": sess.get("session"),
            "request": ns.get("REQUEST"), "candidate_binding": binding, "pose_signature": pose_signature(arrays), "created_utc": _now(),
            "original": "byte copy of z4m 2039ce4a, never saved",
            "seconds_in_the_application": {"extraction_s": round(t_ext, 4), "by_figure": sections, "identity_checks_s": round(t_bind, 4)},
            "note": "a snapshot is input to a measurement, not a measurement"}
    t = time.perf_counter()
    sha = write_snapshot(dst, arrays, meta)
    rec = {"snapshot": str(dst), "sha256": sha, "seconds": dict(meta["seconds_in_the_application"], write_s=round(time.perf_counter() - t, 4), total_s=round(time.perf_counter() - t_all, 4))}
    STATE["last_snapshot"] = rec
    return rec


# ------------------------------------------------------------------------------------------------------------------------------------------------ synthetic self-test (empty scene)
SELFTEST_PREFIX = "AF_SELFTEST_"


def _synthetic_bones():
    names = [("Hips", None, (0, 0, 0.9), (0, 0, 1.0)), ("Spine", "Hips", (0, 0, 1.0), (0, 0, 1.12)), ("Chest", "Spine", (0, 0, 1.12), (0, 0, 1.24)), ("UpperChest", "Chest", (0, 0, 1.24), (0, 0, 1.38)),
             ("Neck", "UpperChest", (0, 0, 1.38), (0, 0, 1.48)), ("Head", "Neck", (0, 0, 1.48), (0, 0, 1.7))]
    for side, sg in (("Left", 1.0), ("Right", -1.0)):
        names += [(side + "Shoulder", "UpperChest", (sg * 0.04, 0, 1.3), (sg * 0.19, 0, 1.37)), (side + "UpperArm", side + "Shoulder", (sg * 0.19, 0, 1.37), (sg * 0.37, 0.0, 1.15)),
                  (side + "LowerArm", side + "UpperArm", (sg * 0.37, 0.0, 1.15), (sg * 0.54, -0.02, 0.97)), (side + "Hand", side + "LowerArm", (sg * 0.54, -0.02, 0.97), (sg * 0.6, -0.04, 0.9))]
        for j, f in enumerate(FINGERS):
            base = np.array([sg * 0.6, -0.08 + 0.02 * j, 0.9]) if f != "Thumb" else np.array([sg * 0.555, -0.10, 0.935])     # the thumb base sits off the knuckle plane, as on a hand
            prev = side + "Hand"
            for s_, seg in enumerate(("Proximal", "Intermediate", "Distal")):
                h = base + np.array([sg * 0.03, 0, -0.035]) * s_
                names.append((side + f + seg, prev, tuple(h), tuple(h + np.array([sg * 0.03, 0, -0.035]))))
                prev = side + f + seg
    return names


def _grid_mesh(n_vertices, radius, centre, squash):
    rows = max(8, int(round((n_vertices / 2.0) ** 0.5)))
    cols = max(8, n_vertices // rows)
    th = np.linspace(0.02, np.pi - 0.02, rows)[:, None]
    ph = np.linspace(0, 2 * np.pi, cols, endpoint=False)[None, :]
    x = radius * np.sin(th) * np.cos(ph) * squash[0]
    y = radius * np.sin(th) * np.sin(ph) * squash[1]
    z = radius * np.cos(th) * squash[2] + 0 * ph
    co = np.stack([x, y, z], -1).reshape(-1, 3) + np.asarray(centre)
    idx = np.arange(rows * cols).reshape(rows, cols)
    a, b = idx[:-1], idx[1:]
    quads = np.stack([a, np.roll(a, -1, 1), np.roll(b, -1, 1), b], -1).reshape(-1, 4)
    return co, quads


def build_synthetic(bpy, tag, n_body, n_garment, offset_x=0.0):
    """one synthetic figure (armature with the humanoid bone names the measurements use, a skinned body with three shape keys, a skinned garment), in an empty scene"""
    scene = bpy.context.scene
    ad = bpy.data.armatures.new(SELFTEST_PREFIX + tag + "_armature")
    arm = bpy.data.objects.new(SELFTEST_PREFIX + tag + "_Armature", ad)
    scene.collection.objects.link(arm)
    win = bpy.context.window_manager.windows[0]
    area = next(a for a in win.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    bpy.context.view_layer.objects.active = arm
    with bpy.context.temp_override(window=win, area=area, region=region, active_object=arm, object=arm, selected_objects=[arm], selected_editable_objects=[arm]):
        bpy.ops.object.mode_set(mode="EDIT")
        made = {}
        for name, parent, head, tail in _synthetic_bones():
            eb = ad.edit_bones.new(name)
            eb.head, eb.tail = head, tail
            if parent:
                eb.parent = made[parent]
            made[name] = eb
        bpy.ops.object.mode_set(mode="OBJECT")
    bone_names = [b.name for b in ad.bones]
    objs = [arm]
    for kind, n, radius, centre, squash in (("Body", n_body, 0.45, (0, 0, 1.15), (1.3, 0.45, 1.25)), ("Garments", n_garment, 0.47, (0, 0, 1.3), (1.0, 0.5, 0.35))):
        co, quads = _grid_mesh(n, radius, centre, squash)
        me = bpy.data.meshes.new(SELFTEST_PREFIX + tag + "_" + kind + "_mesh")
        me.from_pydata(co.tolist(), [], quads.tolist())
        me.update()
        ob = bpy.data.objects.new(SELFTEST_PREFIX + tag + "_" + kind, me)
        scene.collection.objects.link(ob)
        ob.parent = arm
        heads = np.array([list(ad.bones[b].head_local) for b in bone_names])
        d = np.linalg.norm(co[:, None, :] - heads[None, :, :], axis=2)
        near = np.argsort(d, axis=1)[:, :3]                               # every vertex carried by its three nearest bones
        for j, b in enumerate(bone_names):
            vg = ob.vertex_groups.new(name=b)
            for rank, w in ((0, 0.6), (1, 0.3), (2, 0.1)):
                sel = np.where(near[:, rank] == j)[0]
                if len(sel):
                    vg.add(sel.tolist(), w, "ADD")
        ob.shape_key_add(name="Basis")
        for kname in ("Key_A", "Key_B"):
            ob.shape_key_add(name=kname)
        m = ob.modifiers.new("Armature", "ARMATURE")
        m.object = arm
        objs.append(ob)
    arm.location = (offset_x, 0.0, 0.0)
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    arm.pose.bones["LeftUpperArm"].rotation_quaternion = (0.92388, 0.0, 0.38268, 0.0)
    arm.pose.bones["RightLowerArm"].rotation_quaternion = (0.92388, 0.38268, 0.0, 0.0)
    return objs


def remove_synthetic(bpy):
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.armatures):
        for x in [x for x in coll if x.name.startswith(SELFTEST_PREFIX)]:
            coll.remove(x)


def selftest(bpy, request) -> dict:
    """build two synthetic figures of the requested size, pose them, run `extract` on them exactly as a session step would, write the snapshot to request['out'], and remove
    the figures again.  Returns the seconds of each part; the build and the removal are the test's own cost, the extraction is the cost a session step has."""
    if any(x.name.startswith(SELFTEST_PREFIX) for x in bpy.data.objects):
        raise RuntimeError("synthetic objects of an earlier self-test are still in the scene")
    sec, t = {}, time.perf_counter()
    try:
        o = build_synthetic(bpy, "original", int(request["vertices"]), int(request["garment_vertices"]), 0.0)
        c = build_synthetic(bpy, "candidate", int(request["vertices"]), int(request["garment_vertices"]), 2.8)
        bpy.context.view_layer.update()
        sec["build_synthetic_s"] = round(time.perf_counter() - t, 4); t = time.perf_counter()
        arrays, sections = extract(bpy, {"original": tuple(x.name for x in o), "candidate": tuple(x.name for x in c)})
        sec["extraction_s"] = round(time.perf_counter() - t, 4); t = time.perf_counter()
        meta = {"schema": SNAPSHOT_SCHEMA, "kind": "selftest", "label": str(request.get("label", "synthetic")), "pose": "synthetic", "session": request.get("session"), "request": request.get("request"),
                "candidate_binding": {"version": "SYNTHETIC", "candidate_sha256": None, "dependency_digest": None, "rest_coordinates_equal_the_saved_file": None, "motion_state": None},
                "pose_signature": pose_signature(arrays), "created_utc": _now(), "original": "synthetic figure",
                "seconds_in_the_application": {"extraction_s": sec["extraction_s"], "by_figure": sections, "build_synthetic_s": sec["build_synthetic_s"]},
                "synthetic": {"vertices": int(request["vertices"]), "garment_vertices": int(request["garment_vertices"])}, "note": "synthetic data: not an avatar and not a measurement of one"}
        sha = write_snapshot(request["out"], arrays, meta)
        sec["write_s"] = round(time.perf_counter() - t, 4)
        sec["snapshot_sha256"] = sha
    finally:
        t = time.perf_counter()
        remove_synthetic(bpy)
        sec["remove_synthetic_s"] = round(time.perf_counter() - t, 4)
    return sec


# ------------------------------------------------------------------------------------------------------------------------------------------------ synthetic arrays without the application
def synthetic_arrays(n_body=25000, n_garment=15000, move=None) -> dict:
    """the arrays of a snapshot for two synthetic figures of the same layout the in-application self-test builds, made with numpy alone (tests and offline timing).
    `move`: {figure: {bone name: (rotation matrix 3x3 | None, translation (3,))}} applied rigidly to the posed skin carried mostly by that bone and to that bone's and
    its descendants' posed head / tail; the rest pose is never changed."""
    arrays = {"figures": np.array(["original", "candidate"])}
    spec = _synthetic_bones()
    names = [s[0] for s in spec]
    idx = {n: i for i, n in enumerate(names)}
    parent = np.array([idx[s[1]] if s[1] else -1 for s in spec], np.int32)
    head = np.array([s[2] for s in spec], float)
    tail = np.array([s[3] for s in spec], float)
    for fig in ("original", "candidate"):
        out = {}
        for kind, n, radius, centre, squash in (("body", n_body, 0.45, (0, 0, 1.15), (1.3, 0.45, 1.25)), ("garments", n_garment, 0.47, (0, 0, 1.3), (1.0, 0.5, 0.35))):
            co, quads = _grid_mesh(n, radius, centre, squash)
            tri = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(np.int32)
            d = np.linalg.norm(co[:, None, :] - head[None, :, :], axis=2)
            near = np.argsort(d, axis=1)[:, :3]
            vi = np.repeat(np.arange(len(co)), 3).astype(np.int32)
            gi = near.reshape(-1).astype(np.int32)
            val = np.tile(np.array([0.6, 0.3, 0.1], np.float32), len(co))
            out[kind] = (co.astype(np.float32), tri, vi, gi, val)
        co, tri, vi, gi, val = out["body"]
        gco, gtri, gvi, ggi, gval = out["garments"]
        ph, pt_, posed = head.copy(), tail.copy(), co.astype(float).copy()
        for bone, (R, tr) in ((move or {}).get(fig) or {}).items():
            b = idx[bone]
            below = [i for i in range(len(names)) if i == b or _descends(parent, i, b)]
            piv = head[b]
            Rm = np.eye(3) if R is None else np.asarray(R, float)
            for i in below:
                ph[i] = (ph[i] - piv) @ Rm.T + piv + np.asarray(tr, float)
                pt_[i] = (pt_[i] - piv) @ Rm.T + piv + np.asarray(tr, float)
            W = np.zeros((len(co), len(names)), np.float32)
            np.add.at(W, (vi, gi), val)
            sel = W[:, below].sum(1) > 0.5
            posed[sel] = (posed[sel] - piv) @ Rm.T + piv + np.asarray(tr, float)
        arrays.update({"%s_body_rest" % fig: co, "%s_body_posed" % fig: posed.astype(np.float32), "%s_body_tri" % fig: tri, "%s_garments_posed" % fig: gco, "%s_garments_tri" % fig: gtri,
                       "%s_body_groups" % fig: np.array(names), "%s_body_w_vertex" % fig: vi, "%s_body_w_bone" % fig: gi, "%s_body_w_value" % fig: val,
                       "%s_garments_groups" % fig: np.array(names), "%s_garments_w_vertex" % fig: gvi, "%s_garments_w_bone" % fig: ggi, "%s_garments_w_value" % fig: gval,
                       "%s_bone_names" % fig: np.array(names), "%s_bone_parent" % fig: parent, "%s_bone_rest_head" % fig: head, "%s_bone_rest_tail" % fig: tail,
                       "%s_bone_pose_head" % fig: ph, "%s_bone_pose_tail" % fig: pt_, "%s_bone_pose_quat" % fig: np.tile(np.array([1.0, 0, 0, 0]), (len(names), 1))})
    return arrays


def _descends(parent, i, b) -> bool:
    while i >= 0:
        i = int(parent[i])
        if i == b:
            return True
    return False


def synthetic_meta(arrays, session="synthetic-session", kind="pose") -> dict:
    return {"schema": SNAPSHOT_SCHEMA, "kind": kind, "label": "synthetic", "pose": "synthetic", "session": session, "request": None,
            "candidate_binding": {"version": "SYNTHETIC", "candidate_sha256": None, "dependency_digest": None, "rest_coordinates_equal_the_saved_file": None, "motion_state": None},
            "pose_signature": pose_signature(arrays), "created_utc": _now(), "original": "synthetic figure", "seconds_in_the_application": None, "note": "synthetic data: not an avatar"}
