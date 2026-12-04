"""SAVE the three candidate objects to a NEW versioned file (the session and the opened z4m copy are not saved), READ THEM BACK from that file and compare the saved data
with the parent and with the design.  The candidate body may carry extra vertices (local forearm subdivision); the parent's vertices keep their indices.  Checked on the
read-back data: what moved and what was reweighted, and WHERE (per side, along the arm); the whole protected hand region (every vertex beyond the transition zone, palm
included) in hand-local coordinates; everything outside the arm scope; joints; garments.  The read-back copies are removed again.
DEPENDENCIES (added after v006, whose textures a later version had overwritten): every image the candidate's own materials read from the candidate folder must sit in
this version's own folder candidate/deps/<version>/; otherwise NOTHING is saved.  After the save the image paths are read back from the file, hashed, and bound with
the file's hash in deps/<version>/MANIFEST.json (factory.avatar.candidate_dependencies).
c05 (2026-11-18): the manifest now covers EVERY external image the saved file reads.  Candidate-owned images are bound in the version's own folder as before; images
the candidate reads but does not own (the parent's garment textures at their shared location) are bound as explicit IMMUTABLE SHARED dependencies (path + sha256, verified
live, never written by the candidate).  The references are read back from the SAVED FILE itself: every image datablock in the file (so images reached only through a
nested node group count too), not only the top-level material nodes.  Any reference the manifest does not bind stops the step.  A declaration for the approval-readiness
check is written beside the manifest (the Lead copies it to avatar-projects/<product>/candidate-dependencies/<sha256>.json).
ARGS: name=<file stem ending in the version, e.g. lord-z-arm-a-v010>  design=<npz>"""
import sys
if "C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration" not in sys.path:
    sys.path.insert(0, "C:/Projects/vrchat-avatar-factory/worktrees/relay-producer-integration")
from pathlib import Path as _P
from factory.avatar import candidate_dependencies as CDEP
import importlib
CDEP = importlib.reload(CDEP)                                          # a long-running session otherwise keeps the module it first imported
import hashlib
import numpy as np
NS = globals()
OUT = D / "candidate"
stem = str(ARGS["name"]); design = str(ARGS["design"])
p = OUT / (stem + "_NOT_APPLIED.blend")
EXISTING = str(ARGS.get("existing", "")) in ("1", "1.0")               # complete the read-back and binding of a file THIS step already saved (it stopped after the save); nothing is re-saved
assert p.exists() if EXISTING else not p.exists(), "never overwrites"
version = stem.rsplit("-", 1)[-1]
vdir = CDEP.version_dir(OUT / "deps", version).resolve()


def own_images(ob_list):
    """images read from inside the candidate folder (the candidate's own); shared source images outside it are the parent's and are not this file's to version"""
    res = {}
    for o_ in ob_list:
        for m_ in o_.data.materials:
            if m_ and m_.use_nodes:
                for n_ in m_.node_tree.nodes:
                    if n_.type == "TEX_IMAGE" and n_.image and not n_.image.packed_file:
                        ip = _P(bpy.path.abspath(n_.image.filepath)).resolve()
                        if OUT.resolve() in ip.parents:
                            res[n_.image.name] = ip
    return res


_bad = {k: str(v) for k, v in own_images([bpy.data.objects["ARM_A_Body"], bpy.data.objects["ARM_A_Garments"]]).items() if v.parent != vdir}
assert not _bad, "candidate-owned images outside this version's own folder %s: %s" % (vdir, _bad)
objs = {k: bpy.data.objects[n] for k, n in (("arm", "ARM_A_Armature"), ("body", "ARM_A_Body"), ("garments", "ARM_A_Garments"))}
loc = objs["arm"].location.copy()
objs["arm"].location = (0.0, 0.0, 0.0)
for pb in objs["arm"].pose.bones:
    pb.rotation_mode = "QUATERNION"; pb.rotation_quaternion = (1, 0, 0, 0); pb.location = (0, 0, 0); pb.scale = (1, 1, 1)
hidden = {k: o.hide_viewport for k, o in objs.items()}
bpy.context.view_layer.update()
if not EXISTING:
    bpy.data.libraries.write(str(p), set(objs.values()), fake_user=True)
objs["arm"].location = loc
file_sha = hashlib.sha256(p.read_bytes()).hexdigest()
Z = np.load(D.parent / "diagnosis" / design, allow_pickle=True)
names = [str(n) for n in Z["bone_names"]]
bi = {n: i for i, n in enumerate(names)}
with bpy.data.libraries.load(str(p), link=False) as (src, dst):
    in_file = sorted(src.objects)
    dst.objects = ["ARM_A_Armature", "ARM_A_Body", "ARM_A_Garments"]
rb = dict(zip(("arm", "body", "garments"), dst.objects))


def basis(o):
    me = o.data; b = np.empty(len(me.vertices) * 3, np.float32)
    (me.shape_keys.key_blocks[0].data if me.shape_keys else me.vertices).foreach_get("co", b)
    return b.reshape(-1, 3)


def weights(o):
    W = np.zeros((len(o.data.vertices), len(names)), np.float32); vg = {g.index: g.name for g in o.vertex_groups}
    for v in o.data.vertices:
        for ge in v.groups:
            if vg.get(ge.group) in bi:
                W[v.index, bi[vg[ge.group]]] = ge.weight
    return W


parent = {"arm": bpy.data.objects["Armature"], "body": bpy.data.objects["Lord_Z_Base_Body"], "garments": bpy.data.objects["Lord_Z_Garments"]}
rep = {"schema": "lead-arm-candidate-readback/2", "file": p.name, "sha256": file_sha, "bytes": p.stat().st_size, "objects_in_file": in_file, "design": design,
       "parent_blend_sha256": "2039ce4ac232e1edf621383945b31dd11b3e87a1b8f34220eb3e5b9cc6f435b8", "meshes": {}}
co, W = basis(rb["body"]), weights(rb["body"])
pco, pW = basis(parent["body"]), weights(parent["body"])
n0 = len(pco)
moved = np.linalg.norm(co[:n0].astype(float) - pco.astype(float), axis=1)
dW = np.abs(W[:n0] - pW).sum(1)
DIG = ("Thumb", "Index", "Middle", "Ring", "Little")
body = {"vertices": int(len(co)), "parent_vertices": n0, "vertices_added_by_local_subdivision": int(len(co) - n0), "polygons": len(rb["body"].data.polygons), "parent_polygons": len(parent["body"].data.polygons),
        "vertices_moved_against_parent": int((moved > 1e-7).sum()), "max_move_mm": round(float(moved.max()) * 1000, 3), "vertices_reweighted_against_parent": int((dW > 1e-5).sum()),
        "coordinates_sha256_float32": hashlib.sha256(np.ascontiguousarray(co).tobytes()).hexdigest(), "shape_keys": len(rb["body"].data.shape_keys.key_blocks),
        "uv_layers": [l.name for l in rb["body"].data.uv_layers], "materials": [m.name if m else None for m in rb["body"].data.materials], "row_sum_min_max": [round(float(W.sum(1).min()), 4), round(float(W.sum(1).max()), 4)], "sides": {}}
scope = np.zeros(len(co), bool)
for side, sg in (("Left", 1.0), ("Right", -1.0)):
    centre, fd = Z["%s_zone_centre" % side], Z["%s_zone_fd" % side]
    s_end = float(Z["%s_zone_s_end" % side]); Js, ud = Z["%s_new_UpperArm" % side], Z["%s_ud" % side]
    sv = (co.astype(float) - centre) @ fd
    rad = np.linalg.norm((co.astype(float) - centre) - np.outer(sv, fd), axis=1)
    onside = sg * co[:, 0] > 0.0
    chain = pW[:, [bi[n] for n in names if n.startswith(side) and any(k in n for k in ("UpperArm", "LowerArm", "Hand") + DIG)]].sum(1)
    chain_all = np.zeros(len(co)); chain_all[:n0] = chain; chain_all[n0:] = 1.0 * (onside[n0:])
    # the protected hand: EVERY vertex of this arm beyond the end of the transition zone (palm, back of the hand, thumb, fingers, claws), not only digit-weighted skin
    hand = onside & (sv > s_end) & (rad < 0.30) & (chain_all > 0.5)
    hand0 = hand[:n0]

    def frame(armobj):
        b_ = armobj.data.bones
        o_ = np.array(b_[side + "MiddleProximal"].head_local); x_ = np.array(b_[side + "IndexProximal"].head_local) - np.array(b_[side + "LittleProximal"].head_local); x_ /= np.linalg.norm(x_)
        y_ = np.array(b_[side + "MiddleProximal"].tail_local) - o_; y_ -= x_ * (y_ @ x_); y_ /= np.linalg.norm(y_)
        return o_, np.stack([x_, y_, np.cross(x_, y_)])
    o1, R1 = frame(rb["arm"]); o0, R0 = frame(parent["arm"])
    l1 = (co[:n0][hand0].astype(float) - o1) @ R1.T; l0 = (pco[hand0].astype(float) - o0) @ R0.T
    hw = np.abs(W[:n0][hand0] - pW[hand0])
    dig_cols = [bi[n] for n in names if n.startswith(side) and any(k in n for k in DIG)]
    # where things changed along this arm
    arm_side = onside[:n0] & (chain > 0.0)
    mv = arm_side & (moved > 1e-7)
    rw = onside[:n0] & (dW > 1e-5)
    t_s = (pco.astype(float) - Js) @ ud
    d_s = np.linalg.norm(pco.astype(float) - Js, axis=1)
    body["sides"][side] = {
        "transition_zone_end_mm_from_elbow_centre": round(s_end * 1000, 1),
        "protected_hand": {"vertices (all skin beyond the zone: palm, back, thumb, fingers, claws)": int(hand0.sum()), "max_change_in_hand_local_coordinates_mm": round(float(np.linalg.norm(l1 - l0, axis=1).max()) * 1000, 6),
                           "digit_weight_max_change": round(float(hw[:, dig_cols].max()), 6), "hand_and_forearm_weight_max_change (the wrist blend reaches into the hand base)": round(float(hw.max()), 4),
                           "vertices_with_any_weight_change": int((hw.sum(1) > 1e-5).sum()), "new_vertices_inside_the_hand": int(hand[n0:].sum())},
        "geometry_changed": {"vertices": int(mv.sum()), "s_range_mm_from_elbow_centre": [round(float(sv[:n0][mv].min()) * 1000, 1), round(float(sv[:n0][mv].max()) * 1000, 1)] if mv.any() else None,
                             "max_mm": round(float(moved[mv].max()) * 1000, 3) if mv.any() else 0.0},
        "weights_changed": {"vertices": int(rw.sum()), "farthest_from_the_shoulder_joint_toward_the_torso_mm": round(float(d_s[rw & (t_s < 0)].max()) * 1000, 1) if (rw & (t_s < 0)).any() else 0.0,
                            "s_max_mm_from_elbow_centre": round(float(sv[:n0][rw].max()) * 1000, 1)}}
    scope[:n0] |= onside[:n0] & ((chain > 0.0) | (d_s < 0.23))
    scope[n0:] |= onside[n0:]
out = ~scope[:n0]
body["outside_the_arm_and_shoulder_scope"] = {"vertices": int(out.sum()), "max_move_mm": round(float(moved[out].max()) * 1000, 6), "max_weight_change": round(float(dW[out].max()), 6),
                                               "scope": "skin carried by an arm chain, plus skin within 230 mm of a shoulder joint on that side (where the shoulder blend acts)"}
body["equals_the_in_session_candidate_exactly"] = bool(len(co) == len(objs["body"].data.vertices) and np.array_equal(co, basis(objs["body"])) and np.array_equal(W, weights(objs["body"])))
rep["meshes"]["body"] = body
gco, gW = basis(rb["garments"]), weights(rb["garments"])
pg, pgW = basis(parent["garments"]), weights(parent["garments"])
gm = np.linalg.norm(gco.astype(float) - pg.astype(float), axis=1)
rep["meshes"]["garments"] = {"vertices": int(len(gco)), "same_topology_as_parent": bool(len(gco) == len(pg) and len(rb["garments"].data.polygons) == len(parent["garments"].data.polygons)),
                             "positions_max_difference_from_the_design_mm": round(float(np.abs(gco - Z["garments_new"].astype(np.float32)).max()) * 1000, 6),
                             "weights_max_difference_from_the_design": round(float(np.abs(gW - Z["garments_W_new"]).max()), 6), "vertices_moved_against_parent": int((gm > 1e-7).sum()), "max_move_mm": round(float(gm.max()) * 1000, 3),
                             "vertices_reweighted_against_parent": int((np.abs(gW - pgW).sum(1) > 1e-5).sum()), "coordinates_sha256_float32": hashlib.sha256(np.ascontiguousarray(gco).tobytes()).hexdigest(),
                             "materials": [m.name if m else None for m in rb["garments"].data.materials]}
bones = {}
for b in rb["arm"].data.bones:
    ob = parent["arm"].data.bones[b.name]
    Ra, Rb = np.array(ob.matrix_local)[:3, :3], np.array(b.matrix_local)[:3, :3]
    mvd = float(np.linalg.norm(np.array(b.head_local) - np.array(ob.head_local))) * 1000
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))
    if mvd > 1e-4 or ang > 0.01:
        bones[b.name] = {"head": [round(x, 6) for x in b.head_local], "head_moved_mm": round(mvd, 3), "length_mm": [round(ob.length * 1000, 2), round(b.length * 1000, 2)], "rest_orientation_change_deg": round(ang, 3)}
rep["bones_that_differ_from_the_parent"] = bones
rep["finger_bones_max_head_move_mm"] = round(max(float(np.linalg.norm(np.array(b.head_local) - np.array(parent["arm"].data.bones[b.name].head_local))) for b in rb["arm"].data.bones if any(k in b.name for k in DIG)) * 1000, 6)
rep["joints_against_the_design_mm"] = {side: {k: round(float(np.linalg.norm(np.array(rb["arm"].data.bones[side + k].head_local) - Z["%s_new_%s" % (side, k)])) * 1000, 4) for k in ("UpperArm", "LowerArm", "Hand")} for side in ("Left", "Right")}
rep["images"] = sorted({(n.image.name, n.image.filepath, bool(n.image.packed_file)) for o in (rb["body"], rb["garments"]) for m in o.data.materials if m and m.use_nodes for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image})
own = own_images([rb["body"], rb["garments"]])
assert all(v.parent == vdir for v in own.values()), "the saved file reads an image outside its own version folder"
# every image datablock IN THE SAVED FILE (nested node groups included): read from the file itself, then removed again
_before = set(bpy.data.images)
with bpy.data.libraries.load(str(p), link=False) as (src_, dst_):
    dst_.images = list(src_.images)
file_images = []
for im_ in dst_.images:
    if im_ is None:
        continue
    file_images.append({"image": im_.name, "source": im_.source, "packed": bool(im_.packed_file), "path": str(_P(bpy.path.abspath(im_.filepath)).resolve()) if im_.filepath else None})
for im_ in [i_ for i_ in bpy.data.images if i_ not in _before]:
    if im_.users == 0:
        bpy.data.images.remove(im_)
refs = sorted({r_["path"] for r_ in file_images if r_["path"] and not r_["packed"] and r_["source"] == "FILE"})
owned_paths = sorted({r_ for r_ in refs if _P(r_).parent == vdir})
shared_paths = sorted({r_ for r_ in refs if OUT.resolve() not in _P(r_).parents})
stray = sorted(set(refs) - set(owned_paths) - set(shared_paths))
assert not stray, "the saved file reads candidate-folder images outside its own version folder: %s" % stray
manifest = CDEP.bind(p, version, OUT / "deps", owned_paths, shared=shared_paths)
unbound = CDEP.reference_problems(refs, manifest)
assert not unbound, "unbound references in the saved file: %s" % unbound
manifest["images_in_the_saved_file"] = file_images
CDEP.write_once(vdir / "MANIFEST.json", json.dumps(manifest, indent=1).encode())
rep["dependencies"] = {"manifest": str(vdir / "MANIFEST.json"), "dependency_digest": manifest["dependency_digest"], "files": [{"name": e["name"], "kind": CDEP.kind_of(e), "path": e["path"], "sha256": e["sha256"], "bytes": e["bytes"]} for e in manifest["dependencies"]],
                       "problems_now": CDEP.verify(manifest)}
rep["candidate_binding"] = CDEP.evidence_binding(manifest)
rep["images_all_in_the_saved_file"] = file_images
rep["images"] = [[r_["image"], r_["path"], r_["packed"]] for r_ in file_images if r_["path"]]      # the rows the readiness check reads: every external reference of the file
rb_path = OUT / ("readback_%s.json" % stem)
rb_path.write_text(json.dumps(rep, indent=1))
CDEP.write_once(vdir / "DECLARATION.json", json.dumps({"schema": "af-candidate-dependency-declaration/1", "candidate_sha256": file_sha,
    "manifest": {"path": str(vdir / "MANIFEST.json"), "sha256": CDEP.sha256_file(vdir / "MANIFEST.json")}, "saved_file_references": {"path": str(rb_path), "sha256": CDEP.sha256_file(rb_path)}}, indent=1).encode())
for o in rb.values():
    d_ = o.data
    bpy.data.objects.remove(o, do_unlink=True)
    if d_.users == 0:
        (bpy.data.armatures if isinstance(d_, bpy.types.Armature) else bpy.data.meshes).remove(d_)
NS.update(ARM_A_LABEL="%s_NOT_APPLIED.blend  sha256 %s | in-session objects, equal to the saved file (read-back record)" % (stem, file_sha[:16]))
