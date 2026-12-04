"""STEP 1 -- the MATERIAL-ONLY diagnostic. It is not a repair.

Gary's ruling of 2026-09-24 separates two root causes that the audit
found together, and requires each to be demonstrated ON ITS OWN before
anything is integrated. This stage does the material half and NOTHING
else:

  * `AF_EXTRA_BAND_Left` and `AF_EXTRA_BAND_Right` lose all visible
    ownership,
  * the empty material slot goes,
  * the affected forearm faces return to the body-skin material,
  * the P-8k hand materials and UVs are retained untouched,
  * and NO VERTEX MOVES.

THE LAST ONE IS THE POINT, so it is proved rather than asserted. Every
vertex coordinate is hashed before and after and the two digests must
be equal; if they are not, the stage refuses and saves nothing. A
diagnostic that quietly moved geometry could not tell anyone which
defect the materials caused.

WHICH MATERIAL IS "THE BODY" IS MEASURED, NOT NAMED. The band faces are
restored to the material owned by their own PROXIMAL edge-neighbours --
the surface the band was cut out of. A name in a job file would be a
guess that looks like a fact; an adjacency is a measurement. Where the
neighbourhood does not agree, the stage refuses rather than picking.

AND THE RESTORATION IS CHECKED AGAINST THE ATLAS, not just the slot
index. Reassigning a face to the body material proves nothing if its
UVs land on the atlas background: this repository has already shipped a
0.99988 island coverage beside a 47%-magenta atlas. So every restored
face is sampled at its UV centroid and classified, and the receipt
carries the distribution. That is what makes this a diagnostic -- it
says exactly which defects material correction alone removes, and which
survive it.

`run_material_only` never writes a file called `candidate`. The output
is `MATERIAL-ONLY-diagnostic.blend`, nothing descends from it, and the
receipt says so.
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common

SIDES = ("Left", "Right")
INTERFACE_REL = "contracts/components/lord-z/pre-authoring-geometry.json"
INTERFACE_KEY = {"Left": "wrist-left", "Right": "wrist-right"}
STATION_T = {"Left": 0.7375, "Right": 0.779167}

#: The prefixes that may never own a visible face. Kept in one place --
#: `factory/qa/wristgates.py` is the gate half of the same rule.
DEBUG_PREFIXES = ("AF_EXTRA_", "AF_DEBUG_", "AF_TMP_", "STATION_RED",
                  "AF_DIAG_")

#: Distinct flat colours for the material-ID board, assigned by role.
ROLE_COLOUR = {
    "body": (0.15, 0.45, 1.00),
    "hand": (1.00, 0.85, 0.10),
    "bracer": (0.10, 0.90, 0.35),
    "connector": (1.00, 0.20, 0.85),
    "unclassified": (1.00, 0.10, 0.10),
}


def _is_debug(name) -> bool:
    return any(str(name).startswith(p) for p in DEBUG_PREFIXES)


def _rest(rig):
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)


def _world_points(obj) -> np.ndarray:
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(obj.matrix_world, dtype=np.float64)
    return co @ M[:3, :3].T + M[:3, 3]


def _coordinate_digest(obj) -> dict:
    """Hash the LOCAL coordinates, exactly as they are stored.

    World points would fold the object matrix into the digest and a
    stage that only moved the object would look like a stage that moved
    the mesh. This hashes what the file holds.
    """
    import hashlib
    me = obj.data
    co = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", co)
    return {"vertices": int(len(me.vertices)),
            "sha256": hashlib.sha256(co.tobytes()).hexdigest()}


def _face_material_names(obj) -> list:
    """Per polygon, the NAME of its material -- or None for an empty
    slot. Names survive slot renumbering; indices do not, which is the
    whole reason the check is written this way."""
    me = obj.data
    slots = [s.material.name if s.material else None
             for s in obj.material_slots]
    idx = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", idx)
    out = []
    for i in idx:
        out.append(slots[i] if 0 <= i < len(slots) else None)
    return out


def _classify(rgb):
    """Name the colour families the ruling calls out. Identical to the
    audit's classifier, so the two sets of figures are comparable."""
    r, g, b = [float(x) for x in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    v, c = mx, mx - mn
    if v < 0.16:
        return "black"
    if c < 0.06:
        return "grey/white"
    if mx == r:
        h = ((g - b) / c) % 6
    elif mx == g:
        h = (b - r) / c + 2
    else:
        h = (r - g) / c + 4
    h *= 60.0
    s = c / max(v, 1e-6)
    if 250 <= h <= 330 and s > 0.10:
        return "purple-skin"
    if 70 <= h < 170:
        return "green"
    if 35 <= h < 70:
        return "gold"
    if 20 <= h < 35:
        return "pale-gold" if v > 0.62 else "gold"
    if (h < 20 or h > 330) and v > 0.62 and s < 0.42:
        return "peach/pink"
    if h < 20 or h > 330:
        return "red/pink"
    return "other(h=%d)" % int(h)


def _base_colour_image(material):
    """The image feeding this material's Base Color, if there is one."""
    if material is None or not material.use_nodes:
        return None
    bsdf = next((n for n in material.node_tree.nodes
                 if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return None
    inp = bsdf.inputs.get("Base Color")
    if inp is None or not inp.is_linked:
        return None
    stack, seen = [inp.links[0].from_node], set()
    while stack:
        n = stack.pop()
        if n.name in seen:
            continue
        seen.add(n.name)
        if n.type == "TEX_IMAGE" and n.image is not None:
            return n.image
        for i in n.inputs:
            for link in i.links:
                stack.append(link.from_node)
    return None


def _proximal_neighbour_material(obj, band_faces, axis_of, station_of,
                                 face_s):
    """Which material did this band come OUT of?

    For each side, walk the edge-neighbours of the band faces, keep the
    ones that are not debug and not distal of the band, and take the
    material they agree on. Returns (name, evidence) or (None, evidence)
    when they do not agree.
    """
    me = obj.data
    names = _face_material_names(obj)
    edge_faces = defaultdict(list)
    for poly in me.polygons:
        for key in poly.edge_keys:
            edge_faces[key].append(poly.index)
    votes = Counter()
    for fi in band_faces:
        for key in me.polygons[fi].edge_keys:
            for nb in edge_faces[key]:
                if nb in band_faces:
                    continue
                name = names[nb]
                if name is None or _is_debug(name):
                    continue
                if face_s[nb] > face_s[fi]:
                    continue          # distal -- that is the hand side
                votes[name] += 1
    if not votes:
        return None, {"votes": {}, "why": "no proximal non-debug neighbour"}
    ordered = votes.most_common()
    top, top_n = ordered[0]
    second_n = ordered[1][1] if len(ordered) > 1 else 0
    evidence = {"votes": dict(ordered), "winner": top,
                "margin": int(top_n - second_n)}
    if second_n and top_n < 2 * second_n:
        return None, dict(evidence, why="the neighbourhood does not agree")
    return top, evidence


def colour_by_station(obj, face_s, band_faces, side_sign, *, bin_mm=4.0,
                      window_mm=110.0):
    """What COLOUR does each slice of the limb actually render?

    The material-ID board answered "which material owns this face" and
    the answer was "one material owns nearly all of it" -- bracer, skin
    and the pale band alike. That makes ownership useless for locating
    the remaining defect, because on this candidate the colour comes
    from WHERE THE UVs LAND, not from the slot.

    So this samples the base-colour atlas at every face's UV centroid,
    bins by station along the limb axis, and reports the dominant class
    per bin with its share. A run of "peach/pink" or "grey/white" at a
    station is then a located defect rather than an impression, and it
    is attributable: `from_band` says whether the faces in that bin are
    ones this stage reassigned or ones that were always body.
    """
    me = obj.data
    names = _face_material_names(obj)
    uvl = me.uv_layers.active
    if uvl is None:
        return {"UNMEASURED": "no active UV layer"}
    images = {}
    for slot in obj.material_slots:
        if slot.material is None:
            continue
        image = _base_colour_image(slot.material)
        if image is None:
            images[slot.material.name] = None
            continue
        w, h = image.size
        images[slot.material.name] = (
            image.name, w, h,
            np.array(image.pixels[:], dtype=np.float32).reshape(h, w, 4))

    bins = defaultdict(lambda: {"classes": Counter(), "materials": Counter(),
                                "from_band": 0, "faces": 0,
                                "degenerate_uv": 0})
    for fi, s in face_s.items():
        if abs(s) > window_mm:
            continue
        name = names[fi]
        entry = images.get(name)
        key = int(np.floor(s / bin_mm) * bin_mm)
        row = bins[key]
        row["faces"] += 1
        row["materials"][name] += 1
        if fi in band_faces:
            row["from_band"] += 1
        if not entry:
            row["classes"]["UNSAMPLED"] += 1
            continue
        _, w, h, px = entry
        uvs = np.array([uvl.data[li].uv
                        for li in me.polygons[fi].loop_indices],
                       dtype=np.float64)
        # A COLLAPSED UV IS NOT A COLOUR. The first version of this
        # probe sampled the centroid and reported "purple-skin 1.00"
        # across 65 mm of wrist that renders flat pale metal, because
        # every one of those faces points at the same texel. Reporting
        # a texel as a region is the same error as reporting island
        # coverage as atlas coverage. Measure the UV area first.
        x_uv, y_uv = uvs[:, 0], uvs[:, 1]
        uv_area = 0.5 * abs(np.dot(x_uv, np.roll(y_uv, -1))
                            - np.dot(y_uv, np.roll(x_uv, -1)))
        if uv_area < 1e-9:
            row["degenerate_uv"] += 1
            row["classes"]["DEGENERATE_UV"] += 1
            continue
        u, v = uvs.mean(axis=0)
        x = int(np.clip(u, 0.0, 0.999999) * (w - 1))
        y = int(np.clip(v, 0.0, 0.999999) * (h - 1))
        row["classes"][_classify(px[y, x, :3])] += 1

    out = []
    for key in sorted(bins):
        row = bins[key]
        top, n = row["classes"].most_common(1)[0]
        out.append({
            "s_mm": key,
            "faces": row["faces"],
            "dominant_colour": top,
            "share": round(n / row["faces"], 4),
            "classes": dict(row["classes"].most_common()),
            "materials": dict(row["materials"].most_common()),
            "from_band": row["from_band"],
            "degenerate_uv": row["degenerate_uv"],
        })
    return out


def run_material_only(job: dict) -> dict:
    import bpy
    common.transaction_owner("lord_z wrist material-only diagnostic")

    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-wrist-material-diagnostic"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline, refusals = [], []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1),
                         "step": what})

    repo_root = Path(job.get("repo_root") or ".")
    subject = Path(job["subject"]["path"])
    subject_sha, _ = common.sha256_file(subject)
    declared = job["subject"].get("sha256")
    if declared and declared != subject_sha:
        raise common.JobError(
            "the subject is not the declared candidate: %s" % subject_sha)

    geo = json.loads((repo_root / INTERFACE_REL).read_text(encoding="utf-8"))
    interfaces = geo["interfaces"]

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects["af_candidate"]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    _rest(rig)
    bpy.context.view_layer.update()
    me = obj.data
    mark("candidate opened: %d polygons" % len(me.polygons))

    # ---------------- freeze the geometry -----------------------------
    before_coords = _coordinate_digest(obj)
    before_names = _face_material_names(obj)
    before_slots = [s.material.name if s.material else None
                    for s in obj.material_slots]
    before_counts = Counter(n for n in before_names)
    mark("coordinates frozen at %s" % before_coords["sha256"][:12])

    # ---------------- limb-local station coordinates ------------------
    A = np.array(rig.matrix_world, dtype=np.float64)
    centres = np.array([list(p.center) for p in me.polygons],
                       dtype=np.float64)
    M = np.array(obj.matrix_world, dtype=np.float64)
    centres_w = centres @ M[:3, :3].T + M[:3, 3]
    face_s = {}
    face_s_side = {}
    stations = {}
    for side in SIDES:
        lo = rig.data.bones[side + "LowerArm"]
        hb = rig.data.bones[side + "Hand"]
        lo_h = np.array(lo.head_local, dtype=np.float64) @ A[:3, :3].T + A[:3, 3]
        hd_h = np.array(hb.head_local, dtype=np.float64) @ A[:3, :3].T + A[:3, 3]
        chord = hd_h - lo_h
        length = float(np.linalg.norm(chord))
        axis = chord / length
        station = lo_h + chord * STATION_T[side]
        ring = np.asarray(
            interfaces[INTERFACE_KEY[side]]
            ["reconciled_into_candidate_frame"]["ordered_points_m"],
            dtype=np.float64)
        ring_c = ring.mean(axis=0)
        stations[side] = {
            "station_m": [float(x) for x in station],
            "axis": [float(x) for x in axis],
            "axis_length_mm": round(length * 1000.0, 4),
            "ring_centroid_m": [float(x) for x in ring_c],
            "ring_radius_max_mm": round(float(
                interfaces[INTERFACE_KEY[side]]["loop"]["radius_max_m"])
                * 1000.0, 4),
        }
        sgn = 1.0 if side == "Left" else -1.0
        s_all = (centres_w - station) @ axis
        mine = {}
        for i in range(len(me.polygons)):
            if sgn * centres_w[i, 0] > abs(hd_h[0]) * 0.55:
                mine[i] = float(s_all[i]) * 1000.0
        face_s.update(mine)
        face_s_side[side] = mine
    mark("stations measured")

    # ---------------- what the debug materials own --------------------
    band_by_side = {}
    for side in SIDES:
        want = "AF_EXTRA_BAND_%s" % side
        faces = {i for i, n in enumerate(before_names) if n == want}
        band_by_side[side] = faces
    all_band = set().union(*band_by_side.values()) if band_by_side else set()
    debug_owned = {n: c for n, c in before_counts.items()
                   if n and _is_debug(n)}
    empty_slots = [i for i, n in enumerate(before_slots) if n is None]
    mark("debug census: %s, empty slots %s"
         % (debug_owned, empty_slots))

    # ---------------- which material is the body ----------------------
    body_choice = {}
    for side in SIDES:
        faces = band_by_side[side]
        if not faces:
            body_choice[side] = {"material": None,
                                 "evidence": {"why": "no band faces"}}
            continue
        missing_s = [f for f in faces if f not in face_s]
        if missing_s:
            refusals.append(
                "%s: %d band faces have no limb-local station"
                % (side, len(missing_s)))
            body_choice[side] = {"material": None,
                                 "evidence": {"why": "no station"}}
            continue
        name, evidence = _proximal_neighbour_material(
            obj, faces, None, None, face_s)
        body_choice[side] = {"material": name, "evidence": evidence}
        if name is None:
            refusals.append(
                "%s: the band's proximal neighbourhood does not agree on a "
                "body material: %s" % (side, evidence))
        elif _is_debug(name):
            refusals.append(
                "%s: the proximal neighbour is itself a debug material (%s)"
                % (side, name))
    mark("body material derived: %s"
         % {s: body_choice[s]["material"] for s in SIDES})

    if refusals:
        return _refuse(job, out_dir, operation, subject, subject_sha,
                       refusals, timeline, started,
                       {"before": {"slots": before_slots,
                                   "faces_by_material": dict(before_counts),
                                   "empty_slots": empty_slots,
                                   "debug_owned": debug_owned},
                        "body_choice": body_choice,
                        "stations": stations})

    # ---------------- the reassignment --------------------------------
    slot_of = {n: i for i, n in enumerate(before_slots) if n}
    expected = list(before_names)
    reassigned = defaultdict(list)
    for side in SIDES:
        target = body_choice[side]["material"]
        if target is None:
            continue
        for fi in band_by_side[side]:
            me.polygons[fi].material_index = slot_of[target]
            expected[fi] = target
            reassigned[side].append(fi)
    mark("reassigned %s"
         % {s: len(v) for s, v in reassigned.items()})

    # ---------------- drop the empty and the now-unused debug slots ---
    after_idx = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", after_idx)
    used = set(int(i) for i in after_idx)
    drop = sorted({i for i, n in enumerate(before_slots)
                   if n is None or (_is_debug(n) and i not in used)},
                  reverse=True)
    # POP FIRST, THEN ASSIGN. `materials.pop()` renumbers the surviving
    # faces' `material_index` itself, so computing the new indices before
    # popping shifts them a second time -- measured here as 3,659 faces
    # carrying the wrong material, the first at polygon 65516. Reading
    # the slot list back AFTER the pop is the only source that cannot be
    # stale. (`materials.clear()` is not an option at all: it resets
    # every face to slot 0, which is how this repository once shipped a
    # set of mottled hands.)
    for i in drop:
        obj.data.materials.pop(index=i)
    survivors = [s.material.name if s.material else None
                 for s in obj.material_slots]
    new_slot_of = {n: i for i, n in enumerate(survivors) if n}
    for poly in me.polygons:
        name = expected[poly.index]
        if name is None:
            refusals.append(
                "face %d has no material and cannot be renumbered"
                % poly.index)
            break
        if name not in new_slot_of:
            refusals.append(
                "face %d wants material %r, which did not survive the slot "
                "drop %s" % (poly.index, name, drop))
            break
        poly.material_index = new_slot_of[name]
    mark("dropped slots %s; %d remain" % (drop, len(obj.material_slots)))

    # ---------------- verify, do not assert ---------------------------
    after_coords = _coordinate_digest(obj)
    after_names = _face_material_names(obj)
    after_slots = [s.material.name if s.material else None
                   for s in obj.material_slots]
    after_counts = Counter(after_names)

    if after_coords != before_coords:
        refusals.append(
            "GEOMETRY MOVED: %s -> %s. A material-only diagnostic that "
            "moved a vertex proves nothing about either root cause."
            % (before_coords["sha256"][:12], after_coords["sha256"][:12]))
    mismatched = [i for i in range(len(after_names))
                  if after_names[i] != expected[i]]
    if mismatched:
        refusals.append(
            "%d faces do not carry the intended material after slot "
            "renumbering (first: %s)"
            % (len(mismatched), mismatched[:8]))
    still_debug = {n: c for n, c in after_counts.items()
                   if n and _is_debug(n)}
    if still_debug:
        refusals.append("debug materials still own faces: %s" % still_debug)
    leftover = [n for n in after_slots
                if n is None or (n and str(n).startswith("AF_EXTRA_"))]
    if leftover:
        refusals.append("slots survive that must not: %s" % leftover)

    # ---------------- did the ATLAS actually restore them? ------------
    atlas_report = {}
    for side in SIDES:
        faces = reassigned.get(side) or []
        target = body_choice[side]["material"]
        if not faces or target is None:
            atlas_report[side] = {"UNMEASURED": "nothing was reassigned"}
            continue
        material = bpy.data.materials.get(target)
        image = _base_colour_image(material)
        if image is None:
            atlas_report[side] = {
                "UNMEASURED": "the body material has no base-colour image; "
                              "its restored colour cannot be sampled"}
            continue
        w, h = image.size
        px = np.array(image.pixels[:], dtype=np.float32).reshape(h, w, 4)
        uvl = me.uv_layers.active
        classes = Counter()
        degenerate = 0
        for fi in faces:
            uvs = np.array([uvl.data[li].uv
                            for li in me.polygons[fi].loop_indices],
                           dtype=np.float64)
            x_uv, y_uv = uvs[:, 0], uvs[:, 1]
            uv_area = 0.5 * abs(np.dot(x_uv, np.roll(y_uv, -1))
                                - np.dot(y_uv, np.roll(x_uv, -1)))
            if uv_area < 1e-9:
                degenerate += 1
                classes["DEGENERATE_UV"] += 1
                continue
            u, v = uvs.mean(axis=0)
            x = int(np.clip(u, 0.0, 0.999999) * (w - 1))
            y = int(np.clip(v, 0.0, 0.999999) * (h - 1))
            classes[_classify(px[y, x, :3])] += 1
        total = sum(classes.values())
        purple = classes.get("purple-skin", 0)
        atlas_report[side] = {
            "image": image.name,
            "faces_sampled": total,
            "colour_classes": dict(classes.most_common()),
            "degenerate_uv_faces": degenerate,
            "purple_share": round(purple / total, 5) if total else None,
            "what_this_proves": (
                "the share of restored faces whose UVs land on purple skin "
                "in the body atlas. A face reassigned to the body material "
                "whose UVs land on the atlas background is still wrong, and "
                "a slot-index census cannot tell the two apart."),
            "and_what_it_does_not": (
                "a face with ZERO UV AREA samples one texel and is reported "
                "here as DEGENERATE_UV, never as a colour. The first run of "
                "this probe called 65 mm of wrist 'purple-skin 1.00' because "
                "every face in it pointed at the same pixel."),
        }
    mark("atlas sampled: %s"
         % {s: atlas_report[s].get("purple_share") for s in SIDES})

    # ---------------- WHAT COLOUR IS ACTUALLY THERE, BY STATION -------
    # The ID board showed one material owning bracer, skin and the pale
    # band alike, so ownership cannot locate what is left. This can.
    station_colour = {}
    for side in SIDES:
        station_colour[side] = colour_by_station(
            obj, face_s_side.get(side, {}), band_by_side.get(side, set()),
            1.0 if side == "Left" else -1.0)
    mark("colour profiled by station")

    ledger = {
        "before": {"slots": before_slots,
                   "faces_by_material": dict(before_counts),
                   "empty_slots": empty_slots,
                   "debug_owned": debug_owned},
        "after": {"slots": after_slots,
                  "faces_by_material": dict(after_counts),
                  "empty_slots": [i for i, n in enumerate(after_slots)
                                  if n is None]},
        "body_choice": body_choice,
        "reassigned": {s: len(v) for s, v in reassigned.items()},
        "dropped_slots": drop,
        "stations": stations,
        "coordinates": {"before": before_coords, "after": after_coords,
                        "identical": before_coords == after_coords},
        "atlas_restoration": atlas_report,
        "colour_by_station": station_colour,
    }

    if refusals:
        return _refuse(job, out_dir, operation, subject, subject_sha,
                       refusals, timeline, started, ledger)

    out_blend = out_dir / "MATERIAL-ONLY-diagnostic.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), copy=True)
    diag_sha, _ = common.sha256_file(out_blend)
    ledger["diagnostic"] = {
        "path": str(out_blend), "sha256": diag_sha,
        "what_it_is": (
            "STEP 1 of the correction order. It is NOT a candidate, NOT a "
            "completed repair and nothing descends from it. It exists to "
            "show which defects disappear from material correction alone."),
    }
    mark("diagnostic saved %s" % diag_sha[:12])

    boards = _render_boards(job, out_dir, obj, rig, stations, after_slots,
                            body_choice, interfaces)
    ledger["boards"] = boards
    mark("boards rendered: %d" % boards.get("count", 0))

    receipt = {
        "schema": "af-lord-z-wrist-material-diagnostic-receipt/1",
        "operation_id": operation,
        "verdict": "MATERIAL_DIAGNOSTIC_COMPLETE",
        "is_a_repair": False,
        "subject": {"path": str(subject), "sha256": subject_sha},
        "ledger": ledger,
        "refusals": [],
        "approves": ("NOTHING. This is STEP 1 of four and it is explicitly "
                     "not a completed repair. The geometry defect is "
                     "untouched by design."),
        "timeline": timeline,
        "seconds": round(time.time() - started, 1),
    }
    _write_receipt(job, out_dir, receipt)
    return receipt


def _refuse(job, out_dir, operation, subject, subject_sha, refusals,
            timeline, started, ledger):
    receipt = {
        "schema": "af-lord-z-wrist-material-diagnostic-receipt/1",
        "operation_id": operation,
        "verdict": "REFUSED",
        "is_a_repair": False,
        "subject": {"path": str(subject), "sha256": subject_sha},
        "ledger": ledger,
        "refusals": refusals,
        "approves": "NOTHING.",
        "timeline": timeline,
        "seconds": round(time.time() - started, 1),
    }
    _write_receipt(job, out_dir, receipt)
    raise common.JobError(
        "wrist material diagnostic REFUSED: %s" % "; ".join(refusals[:6]))


def _write_receipt(job, out_dir, receipt):
    payload = json.dumps(
        receipt, indent=2, sort_keys=True,
        default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    ) + "\n"
    (out_dir / "receipt.json").write_text(payload, encoding="utf-8",
                                          newline="\n")
    target = Path(job["receipt"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(payload, encoding="utf-8", newline="\n")


#: Frame WIDTH in metres, not a distance: `place_camera` is fed
#: `size * 85 / 36`, which is exactly the distance at which an 85 mm
#: lens on a 36 mm sensor frames `size` across. The wrist loop alone is
#: about 100 mm wide, so the first pass at 0.085 m framed less than the
#: wrist and could not be reviewed. 0.24 m carries forearm, cuff, wrist
#: and hand in one frame; 0.11 m is the detail pass for the cuff border.
FRAME_REVIEW_M = 0.24
FRAME_DETAIL_M = 0.11


def _wrist_cameras(stations, interfaces):
    """Matched close cameras, one framing per wrist, both sides alike."""
    plan = []
    for side in SIDES:
        centre = np.asarray(stations[side]["ring_centroid_m"],
                            dtype=np.float64)
        sgn = 1.0 if side == "Left" else -1.0
        for tag, direction in (
                ("dorsal", (0.0, -0.55, 0.84)),
                ("palm", (0.0, -0.55, -0.84)),
                ("side", (sgn, -0.18, 0.10)),
                ("oblique", (sgn * 0.62, -0.70, 0.35))):
            plan.append(("wrist-%s-%s" % (side, tag), centre,
                         np.asarray(direction, dtype=np.float64),
                         FRAME_REVIEW_M))
        plan.append(("cuffedge-%s-dorsal" % side, centre,
                     np.asarray((0.0, -0.55, 0.84), dtype=np.float64),
                     FRAME_DETAIL_M))
    return plan


def _render_boards(job, out_dir, obj, rig, stations, slots, body_choice,
                   interfaces):
    """Matched bright wrist close-ups, plus a material-ID board.

    The ID board recolours every material to a flat emission by ROLE and
    renders -- AFTER the diagnostic blend is saved and hashed, so the
    saved file never carries these colours.
    """
    import bpy
    board_dir = Path(job.get("boards_dir") or (out_dir / "boards"))
    board_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    cameras = _wrist_cameras(stations, interfaces)

    for treatment in ("textured", "clay"):
        render_common.configure_scene(
            treatment=treatment, resolution=render_common.BOARD_RESOLUTION)
        render_common.colour_management(bpy.context.scene)
        for name, aim, direction, size in cameras:
            eye = direction / float(np.linalg.norm(direction))
            cam = render_common.place_camera(
                "md_%s_%s" % (treatment, name),
                {"position_m": (aim + eye * (size * 85.0 / 36.0)).tolist(),
                 "look_at_m": [float(x) for x in aim],
                 "focal_mm": 85.0})
            path = board_dir / ("material-only-%s-%s.png"
                                % (name, treatment))
            rows[path.name] = render_common.render_to(
                path, cam, treatment=treatment,
                allow_list=["af_candidate"], subject="candidate",
                tile="whole-character",
                subject_of={"af_candidate": "candidate"})

    # -- the material-ID board -----------------------------------------
    roles = _roles_for(slots, body_choice)
    saved = {}
    for name in slots:
        if not name:
            continue
        material = bpy.data.materials.get(name)
        if material is None:
            continue
        saved[name] = material.use_nodes
        material.use_nodes = True
        tree = material.node_tree
        tree.nodes.clear()
        emit = tree.nodes.new("ShaderNodeEmission")
        colour = ROLE_COLOUR.get(roles.get(name, "unclassified"),
                                 ROLE_COLOUR["unclassified"])
        emit.inputs[0].default_value = (*colour, 1.0)
        emit.inputs[1].default_value = 1.0
        out = tree.nodes.new("ShaderNodeOutputMaterial")
        tree.links.new(emit.outputs[0], out.inputs[0])

    render_common.configure_scene(
        treatment="textured", resolution=render_common.BOARD_RESOLUTION)
    render_common.colour_management(bpy.context.scene)
    for name, aim, direction, size in cameras:
        eye = direction / float(np.linalg.norm(direction))
        cam = render_common.place_camera(
            "mid_%s" % name,
            {"position_m": (aim + eye * (size * 85.0 / 36.0)).tolist(),
             "look_at_m": [float(x) for x in aim], "focal_mm": 85.0})
        path = board_dir / ("material-id-%s.png" % name)
        rows[path.name] = render_common.render_to(
            path, cam, treatment="textured",
            allow_list=["af_candidate"], subject="candidate",
            tile="whole-character",
            subject_of={"af_candidate": "candidate"})

    return {"dir": str(board_dir), "count": len(rows),
            "legend": {role: list(colour)
                       for role, colour in ROLE_COLOUR.items()},
            "roles": roles,
            "note": ("the ID colours were applied AFTER the diagnostic "
                     "blend was saved and hashed; the saved file does not "
                     "carry them"),
            "cameras": rows}


def _roles_for(slots, body_choice):
    """Name each surviving material's role, by evidence where there is
    any and `unclassified` where there is not. An honest red patch on
    the ID board beats a confident wrong legend."""
    bodies = {v["material"] for v in body_choice.values() if v["material"]}
    roles = {}
    for name in slots:
        if not name:
            continue
        if name in bodies:
            roles[name] = "body"
        elif "bracer" in name.lower() or "cuff" in name.lower():
            roles[name] = "bracer"
        elif "connector" in name.lower():
            roles[name] = "connector"
        elif name.startswith("Material_0") and name not in bodies:
            roles[name] = "hand"
        else:
            roles[name] = "unclassified"
    return roles
