# -*- coding: utf-8 -*-
"""CUFF TARGET DIAGNOSTIC -- one inexpensive ASSEMBLED wrist-and-hand candidate
(Gary 2026-09-25, after rejecting cuff candidate 1d6a9e34).

Derivation TARGET_AUTHORING. The final Lord Z target governs appearance
(the job's `appearance_authority`, hash-bound); the Meshy-derived cuff is
construction MATERIAL. This stage:

  * opens the parent (d45) at rest -- its file is never written;
  * appends the REFUSED closed cuffs exactly as built (the bound component);
  * applies at most one DECLARED, scoped authoring correction (job
    `correction`; none for the plain diagnostic);
  * saves the assembly as a SEPARATE candidate in the staging (adopts
    nothing);
  * renders the parent alone and the assembly from one camera plan (whole
    character and wrists, textured and clay);
  * measures, per side and along that forearm's own bone axis, where the
    cuff rims, the parent's pale wrap and skin band, the wrist joint and the
    hand sit, and how much of the parent's old painted cuff still shows
    outside the new cuff -- so a defect can be classed INHERITED (parent) or
    INTRODUCED (cuff).

Measurements are technical support. Nothing here reports visual success;
Gary judges appearance against the target.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import wrist_corrected_candidate as CC
from blender_scripts.authoring.lord_z import wrist_clay_silhouette as W
from blender_scripts.authoring.lord_z import cuff_wrist_pattern as WP

SCHEMA = "af-lord-z-cuff-target-diagnostic/1"
SIDES = ("Left", "Right")

#: The only corrections this stage knows. Each is ONE scoped operation on the
#: component (never on the parent); parameters arrive in the job and are
#: recorded. An unknown correction refuses.
CORRECTIONS = ("slide_along_forearm", "scale_along_forearm", "slide_and_scale_along_forearm",
               "wrist_transition_material", "wrist_pattern_texture")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _abs(repo_root, p):
    p = Path(p)
    return p if p.is_absolute() else Path(repo_root) / p


def _side_of(name):
    n = name.lower()
    if "left" in n or n.endswith((".l", "_l")):
        return "Left"
    if "right" in n or n.endswith((".r", "_r")):
        return "Right"
    return None


def _bones(rig):
    """{side: (lower_arm_head, hand_head, hand_tail)} in world space."""
    M = np.array(rig.matrix_world)
    out = {}
    for side in SIDES:
        low = next((b for b in rig.data.bones if "lowerarm" in b.name.lower().replace("_", "").replace(" ", "")
                    and _side_of(b.name) == side), None)
        hand = next((b for b in rig.data.bones if b.name.lower().replace(" ", "") in (
                     "%shand" % side.lower(), "hand.%s" % side[0].lower(), "hand_%s" % side[0].lower(),
                     "%s_hand" % side.lower(), "hand%s" % side.lower())), None)
        if hand is None:
            hand = next((b for b in rig.data.bones if b.parent is low and "hand" in b.name.lower()), None)
        if low is None or hand is None:
            raise common.JobError("no LowerArm/Hand bones for %s" % side)

        def w(v):
            return (M[:3, :3] @ np.array(v)) + M[:3, 3]
        out[side] = {"lower_arm": low.name, "hand": hand.name, "elbow": w(low.head_local),
                     "wrist": w(hand.head_local), "hand_tail": w(hand.tail_local)}
    return out


def _axial(points, elbow, wrist):
    axis = wrist - elbow
    L = float(np.linalg.norm(axis))
    axis = axis / L
    rel = points - elbow
    s = rel @ axis
    r = np.linalg.norm(rel - np.outer(s, axis), axis=1)
    return s * 1000.0, r * 1000.0, L * 1000.0, axis


def _material_faces(obj, needle):
    me = obj.data
    idx = [i for i, m in enumerate(me.materials) if m is not None and needle in m.name.lower()]
    if not idx:
        return np.zeros(0, dtype=np.int64)
    mi = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("material_index", mi)
    return np.nonzero(np.isin(mi, idx))[0]


def _face_points(obj, faces):
    pts = CC._world_points(obj)
    me = obj.data
    out = []
    for f in faces:
        out.append(pts[list(me.polygons[int(f)].vertices)].mean(axis=0))
    return np.array(out) if out else np.zeros((0, 3))


def measure(bpy, body, cuffs, bones, poking=None):
    """Per side: where each part sits along the forearm (mm from the elbow joint)."""
    rows = {}
    for side in SIDES:
        b = bones[side]
        cuff = cuffs.get(side)
        row = {"bones": {"lower_arm": b["lower_arm"], "hand": b["hand"]}}
        s_c, r_c, L, axis = _axial(CC._world_points(cuff), b["elbow"], b["wrist"]) if cuff else (None,) * 4
        _s, _r, L, axis = _axial(np.array([b["wrist"]]), b["elbow"], b["wrist"])
        row["forearm_length_mm"] = round(L, 1)
        if cuff is not None:
            row["cuff"] = {"proximal_mm": round(float(np.percentile(s_c, 1)), 1),
                           "distal_mm": round(float(np.percentile(s_c, 99)), 1),
                           "length_mm": round(float(np.percentile(s_c, 99) - np.percentile(s_c, 1)), 1),
                           "outer_radius_p95_mm": round(float(np.percentile(r_c, 95)), 1),
                           "distal_rim_to_wrist_joint_mm": round(float(L - np.percentile(s_c, 99)), 1)}
        for label, needle in (("pale_wrap", "wrap"), ("wrist_skin", "wrist_skin")):
            fp = _face_points(body, _material_faces(body, needle))
            if len(fp):
                s_w, r_w, _L, _a = _axial(fp, b["elbow"], b["wrist"])
                near = (r_w < 80) & (s_w > -50) & (s_w < L + 150)
                if near.any():
                    row[label] = {"from_mm": round(float(np.percentile(s_w[near], 1)), 1),
                                  "to_mm": round(float(np.percentile(s_w[near], 99)), 1),
                                  "faces": int(near.sum())}
        # the forearm's own radius just proximal of the cuff (the arm the cuff must sit on)
        pb = CC._world_points(body)
        s_b, r_b, _L, _a = _axial(pb, b["elbow"], b["wrist"])
        if cuff is not None:
            band = (s_b > row["cuff"]["proximal_mm"] - 25) & (s_b < row["cuff"]["proximal_mm"] - 5) & (r_b < 70)
            if band.any():
                row["forearm_radius_above_cuff_mm"] = round(float(np.median(r_b[band])), 1)
        hs, hr, _L, _a = _axial(np.array([b["hand_tail"]]), b["elbow"], b["wrist"])
        row["hand_bone_tail_mm"] = round(float(hs[0]), 1)
        rows[side] = row
    if poking:
        for side in SIDES:
            if side in poking:
                rows[side]["parent_surface_poking_through_cuff"] = poking[side]
    return rows


def _coord_sha(obj):
    co = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
    obj.data.vertices.foreach_get("co", co)
    return hashlib.sha256(co.tobytes()).hexdigest()


def wrist_transition_material(bpy, body, cuffs, bones, spec):
    """MATERIAL ONLY, on the separate candidate's copy of the parent: the
    parent's pale wrap faces distal of the split get the target's wrist colour.
    The split sits at `cream_fraction` of the visible gap from the cuff's distal
    rim to the wrap's end, per side. No coordinate moves (proved by hash)."""
    before = _coord_sha(body)
    me = body.data
    wrap_idx = [i for i, m in enumerate(me.materials) if m is not None and "wrap" in m.name.lower()]
    if len(wrap_idx) != 1:
        raise common.JobError("expected one pale-wrap material on the parent, found %d" % len(wrap_idx))
    src = me.materials[wrap_idx[0]]
    new = src.copy()
    new.name = "af_wrist_band_target"
    lin = [((c / 255.0 + 0.055) / 1.055) ** 2.4 for c in spec["colour_srgb"]] + [1.0]
    bsdf = next((n for n in new.node_tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)         if new.use_nodes else None
    if bsdf is not None:
        for l in list(new.node_tree.links):
            if l.to_socket == bsdf.inputs["Base Color"]:
                new.node_tree.links.remove(l)
        bsdf.inputs["Base Color"].default_value = lin
    new.diffuse_color = lin
    me.materials.append(new)
    new_index = len(me.materials) - 1
    mi = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("material_index", mi)
    pts = CC._world_points(body)
    done = {}
    for side in SIDES:
        b = bones[side]
        f = float(spec["per_side"][side]["cream_fraction"])
        faces = np.nonzero(mi == wrap_idx[0])[0]
        cen = np.array([pts[list(me.polygons[int(i)].vertices)].mean(axis=0) for i in faces])
        s, r, L, _a = _axial(cen, b["elbow"], b["wrist"])
        mine = (r < 80) & (s > -50) & (s < L + 150)
        s_c, _r, _L, _a = _axial(CC._world_points(cuffs[side]), b["elbow"], b["wrist"])
        rim = float(np.percentile(s_c, 99))
        end = float(np.percentile(s[mine], 99))
        split = rim + f * (end - rim)
        pick = faces[mine & (s > split)]
        mi[pick] = new_index
        done[side] = {"cuff_distal_rim_mm": round(rim, 1), "wrap_end_mm": round(end, 1),
                      "split_mm": round(split, 1), "cream_fraction": f, "faces_recoloured": int(len(pick)),
                      "wrap_faces_on_this_arm": int(mine.sum())}
    me.polygons.foreach_set("material_index", mi)
    me.update()
    after = _coord_sha(body)
    if after != before:
        raise common.JobError("the material correction moved coordinates")
    return {"name": "wrist_transition_material", "scope": spec.get("scope"), "why": spec.get("why"),
            "per_side": done, "material": new.name, "colour_srgb": spec["colour_srgb"],
            "colour_evidence": spec.get("colour_evidence"),
            "parent_coordinates_sha256_before": before, "after": after, "coordinates_unchanged": True}


def correct(bpy, cuffs, bones, spec, body=None, out_dir=None):
    """ONE declared, scoped correction."""
    name = spec.get("name")
    if name not in CORRECTIONS:
        raise common.JobError("unknown correction %r; allowed %s" % (name, CORRECTIONS))
    if name == "wrist_pattern_texture":
        return WP.author(bpy, body, cuffs, bones, spec, out_dir)
    if name == "wrist_transition_material":
        return wrist_transition_material(bpy, body, cuffs, bones, spec)
    done = {}
    for side in SIDES:
        o = cuffs[side]
        b = bones[side]
        prm = (spec.get("per_side") or {}).get(side) or {}
        axis = b["wrist"] - b["elbow"]
        axis = axis / np.linalg.norm(axis)
        co = CC._world_points(o)
        s = (co - b["elbow"]) @ axis
        rec = {"side": side}
        if name in ("scale_along_forearm", "slide_and_scale_along_forearm"):
            k = float(prm["axial_scale"])
            anchor = float(np.percentile(s, 99)) if prm.get("anchor", "distal") == "distal" else float(np.percentile(s, 1))
            co = co + np.outer((s - anchor) * (k - 1.0), axis)
            rec.update({"axial_scale": k, "anchor": prm.get("anchor", "distal")})
        if name in ("slide_along_forearm", "slide_and_scale_along_forearm"):
            d = float(prm["slide_mm"]) / 1000.0
            co = co + axis * d
            rec["slide_mm"] = float(prm["slide_mm"])
        M = np.array(o.matrix_world)
        Minv = np.linalg.inv(M)
        local = co @ Minv[:3, :3].T + Minv[:3, 3]
        o.data.vertices.foreach_set("co", local.reshape(-1))
        o.data.update()
        done[side] = rec
    return {"name": name, "scope": spec.get("scope"), "why": spec.get("why"), "per_side": done}


def run_diagnostic(job: dict) -> dict:
    import bpy
    common.transaction_owner("lord_z cuff target diagnostic")
    started = time.time()
    repo_root = Path(job.get("repo_root") or ".")
    out_dir = Path(job["staging"]) / "stage-cuff-target-diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline = []

    def mark(w):
        row = {"t_s": round(time.time() - started, 1), "step": w}
        timeline.append(row)
        with open(out_dir / "progress.log", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + chr(10))

    if job.get("derivation") != "TARGET_AUTHORING":
        raise common.JobError("the job carries no bound TARGET_AUTHORING work")
    cs = job["construction_source"]
    auth = job.get("appearance_authority") or {}
    comp_path = _abs(repo_root, cs["path"])
    if _sha(comp_path) != cs["sha256"]:
        raise common.JobError("the bound component no longer hashes to its binding")
    auth_path = _abs(repo_root, auth.get("path") or "")
    if not auth_path.is_file() or _sha(auth_path) != auth.get("sha256"):
        raise common.JobError("the appearance authority is missing or not the bound target")
    subject = Path(job["subject"]["path"])
    subject_sha = _sha(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named parent")
    plan = json.loads(Path(job["camera_plan"]).read_text(encoding="utf-8"))
    spec = job.get("correction")
    mark("bound component %s, target %s, parent %s, correction %s"
         % (cs["sha256"][:12], auth["sha256"][:12], subject_sha[:12], (spec or {}).get("name")))

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    CC._rest(rig)
    bpy.context.view_layer.update()
    bones = _bones(rig)
    with bpy.data.libraries.load(str(comp_path), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n in cs["objects"]]
    cuffs = {}
    for o in dst.objects:
        if o is None:
            continue
        bpy.context.scene.collection.objects.link(o)
        cuffs[_side_of(o.name.replace("af_cuff_", "").split("_")[0])] = o
    if set(cuffs) != set(SIDES):
        raise common.JobError("the component lacks a cuff for %s" % sorted(set(SIDES) - set(cuffs)))
    comp_receipt = job.get("component_receipt")
    poking = None
    if comp_receipt and Path(comp_receipt).is_file():
        cr = json.loads(Path(comp_receipt).read_text(encoding="utf-8"))
        poking = {s: {k: cr["intended_fit"][s].get(k) for k in ("poking_vertices", "in_shell_vertices",
                                                                 "span_triangles_touching")}
                  for s in SIDES if s in (cr.get("intended_fit") or {})}
    before = measure(bpy, body, cuffs, bones, poking)
    mark("measured before: %s" % json.dumps(before)[:600])
    # the REFUSED cuff's own defects, tracked apart from the wrist pattern:
    # geometry vs shading, and a 3D fit profile (never one front-view gap)
    cuff_defects = WP.shading_and_fit(bpy, body, cuffs, bones)
    mark("cuff shading/fit: %s" % json.dumps({s_: {k: v for k, v in d.items() if k != "fit"}
                                                for s_, d in cuff_defects.items()})[:500])
    operations = [{"name": "assemble", "scope": "append the two REFUSED closed cuffs of %s unchanged onto the parent at rest"
                   % cs["sha256"][:12]}]
    correction = None
    if spec:
        correction = correct(bpy, cuffs, bones, spec, body=body, out_dir=out_dir)
        operations.append({"name": correction["name"], "scope": correction["scope"] or "component only",
                           "why": correction["why"], "per_side": correction["per_side"]})
        mark("correction %s" % json.dumps(correction)[:400])
    after = measure(bpy, body, cuffs, bones, None) if spec else None

    cand = out_dir / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(cand), copy=True)
    cand_sha = _sha(cand)
    mark("candidate saved %s" % cand_sha[:12])

    images, render_error = {}, None
    try:
        images["parent"] = W.render_set(plan, out_dir / "boards" / "parent", "parent")
        images["assembled"] = W.render_set(plan, out_dir / "boards" / "assembled", "assembled",
                                           allow=["af_candidate"] + [cuffs[s].name for s in SIDES])
        # SHADING DIAGNOSTIC (after the candidate is saved; reverted, never saved):
        # the same cuffs smooth-shaded -- what shading alone would change
        saved_smooth = {}
        for s_ in SIDES:
            m_ = cuffs[s_].data
            arr = np.empty(len(m_.polygons), dtype=bool)
            m_.polygons.foreach_get("use_smooth", arr)
            saved_smooth[s_] = arr
            m_.polygons.foreach_set("use_smooth", np.ones(len(m_.polygons), dtype=bool))
            m_.update()
        wrist_plan = [p_ for p_ in plan if not p_["name"].startswith("full-")]
        images["assembled-smoothshaded"] = W.render_set(wrist_plan, out_dir / "boards" / "assembled-smoothshaded",
                                                        "assembled-smoothshaded",
                                                        allow=["af_candidate"] + [cuffs[s].name for s in SIDES])
        for s_ in SIDES:
            cuffs[s_].data.polygons.foreach_set("use_smooth", saved_smooth[s_])
            cuffs[s_].data.update()
    except Exception:                                            # pragma: no cover
        import traceback
        render_error = traceback.format_exc()
    mark("rendered %s" % {k: len(v) for k, v in images.items()})

    receipt = {
        "schema": SCHEMA, "action": job.get("action"), "operation_id": str(job.get("operation_id") or ""),
        "verdict": "DIAGNOSTIC_RENDERED" if not render_error else "RENDER_ERROR",
        "derivation": job["derivation"],
        "candidate": {"path": str(cand), "sha256": cand_sha, "adopted": False,
                      "role": "SEPARATE assembled diagnostic; the parent file is untouched"},
        "target_authoring": {
            "parent": {"path": str(subject), "sha256": subject_sha},
            "components": {"sha256": cs["sha256"], "objects_used": sorted(cs["objects"]),
                           "status": "REFUSED by Gary 2026-09-25 -- construction material only"},
            "appearance_authority": {"id": auth.get("id"), "path": auth.get("path"), "sha256": auth["sha256"]},
            "operations": operations},
        "measurements": {"note": "technical support only; never visual success",
                         "before_correction": before, "after_correction": after,
                         "refused_cuff_defects": cuff_defects},
        "correction": correction,
        "images": images, "camera_plan": plan, "render_error": render_error,
        "approves": "NOTHING. Gary judges appearance against the final target.",
        "timeline": timeline, "seconds": round(time.time() - started, 1),
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
