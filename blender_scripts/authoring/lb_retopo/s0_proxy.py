"""S0 -- build the retopology PROXY and tag it.

The approved master is 1,018,750 vertices split into 383 UV-seam shells
with 77,212 boundary edges and 240,723 faces a recalc would flip. As
Gary's approved LOOK that is fine and it stays exactly as it is. As a
RETOPOLOGY REFERENCE it is unusable: a remesher needs one consistently
wound surface, and a surface-deviation query needs a mesh whose normals
mean something.

So this stage makes a COPY -- the proxy -- and repairs the copy:

  * merge by distance 2e-5 m, which closes the UV seam splits (they are
    coincident duplicates, not real holes),
  * recalculate normals outward,
  * delete loose geometry.

It then measures the copy, samples the approved base-colour texture per
vertex, classifies the palette, finds the anatomy, and writes both as
mesh attributes so that every later stage reads the same regions.

NOTHING here writes the master. The proxy is the only thing saved.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bmesh  # noqa: E402
import bpy  # noqa: E402
import numpy as np  # noqa: E402

from blender_scripts.authoring.lb_retopo import anatomy, common  # noqa: E402

WELD_DISTANCE = 2e-5


def _diagnostics(obj, heavy=True):
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    out = {
        "vertices": len(bm.verts),
        "edges": len(bm.edges),
        "faces": len(bm.faces),
        "tris": sum(1 for f in bm.faces if len(f.verts) == 3),
        "quads": sum(1 for f in bm.faces if len(f.verts) == 4),
        "ngons": sum(1 for f in bm.faces if len(f.verts) > 4),
        "triangles": sum(max(0, len(f.verts) - 2) for f in bm.faces),
        "boundary_edges": sum(1 for e in bm.edges if e.is_boundary),
        "non_manifold_edges": sum(1 for e in bm.edges if not e.is_manifold),
        "loose_vertices": sum(1 for v in bm.verts if not v.link_edges),
        "loose_edges": sum(1 for e in bm.edges if not e.link_faces),
        "area_m2": round(sum(f.calc_area() for f in bm.faces), 6),
    }
    if heavy:
        probe = bm.copy()
        probe.faces.ensure_lookup_table()
        before = [tuple(round(c, 5) for c in f.normal) for f in probe.faces]
        bmesh.ops.recalc_face_normals(probe, faces=probe.faces[:])
        probe.faces.ensure_lookup_table()
        after = [tuple(round(c, 5) for c in f.normal) for f in probe.faces]
        out["faces_a_recalc_would_flip"] = sum(
            1 for a, b in zip(before, after) if a != b)
        out["normals_consistent"] = out["faces_a_recalc_would_flip"] == 0
        probe.free()

        seen = set()
        sizes = []
        for vert in bm.verts:
            if vert.index in seen:
                continue
            stack, size = [vert], 0
            seen.add(vert.index)
            while stack:
                cur = stack.pop()
                size += 1
                for edge in cur.link_edges:
                    other = edge.other_vert(cur)
                    if other is not None and other.index not in seen:
                        seen.add(other.index)
                        stack.append(other)
            sizes.append(size)
        sizes.sort(reverse=True)
        out["component_count"] = len(sizes)
        out["component_sizes_top10"] = sizes[:10]
    bm.free()
    return out


def _build_proxy(source):
    """Duplicate, weld, repair normals. The source object is untouched."""
    proxy_mesh = source.data.copy()
    proxy_mesh.name = "beeruz_proxy_mesh"
    proxy = bpy.data.objects.new(common.PROXY_OBJECT, proxy_mesh)
    bpy.context.collection.objects.link(proxy)
    proxy.matrix_world = source.matrix_world.copy()

    bm = bmesh.new()
    bm.from_mesh(proxy_mesh)
    before = len(bm.verts)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=WELD_DISTANCE)
    welded = before - len(bm.verts)
    loose = [v for v in bm.verts if not v.link_edges]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(proxy_mesh)
    bm.free()
    proxy_mesh.update()
    return proxy, {"welded_vertices": welded,
                   "weld_distance_m": WELD_DISTANCE,
                   "loose_vertices_deleted": len(loose)}


def _palette(rgb, sample=60000, k=8, seed=0):
    """k-means over a deterministic sample -- the character's real palette."""
    rng = np.random.default_rng(seed)
    take = rng.choice(len(rgb), size=min(sample, len(rgb)), replace=False)
    pts = rgb[take]
    centres = pts[rng.choice(len(pts), size=k, replace=False)].copy()
    for _ in range(24):
        d = ((pts[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
        lab = d.argmin(axis=1)
        for j in range(k):
            m = lab == j
            if m.any():
                centres[j] = pts[m].mean(axis=0)
    d = ((pts[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    lab = d.argmin(axis=1)
    rows = []
    for j in range(k):
        m = lab == j
        rows.append({"rgb": [round(float(v), 4) for v in centres[j]],
                     "share": round(float(m.mean()), 4)})
    rows.sort(key=lambda r: -r["share"])
    return rows


def _clusters(points, indices, cell, min_count):
    """Spatial clusters of a candidate vertex subset, largest first."""
    if len(indices) == 0:
        return []
    xyz = points[indices]
    mn = xyz.min(axis=0)
    ijk = np.floor((xyz - mn) / cell).astype(np.int64)
    cells = {}
    for n, key in enumerate(map(tuple, ijk)):
        cells.setdefault(key, []).append(n)
    seen = {}
    label = 0
    for start in cells:
        if start in seen:
            continue
        stack = [start]
        seen[start] = label
        while stack:
            cx, cy, cz = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nb = (cx + dx, cy + dy, cz + dz)
                        if nb in cells and nb not in seen:
                            seen[nb] = label
                            stack.append(nb)
        label += 1
    groups = {}
    for key, members in cells.items():
        groups.setdefault(seen[key], []).extend(members)
    out = []
    for members in groups.values():
        if len(members) < min_count:
            continue
        sub = xyz[members]
        out.append({
            "count": len(members),
            "centroid": [round(float(v), 5) for v in sub.mean(axis=0)],
            "min": [round(float(v), 5) for v in sub.min(axis=0)],
            "max": [round(float(v), 5) for v in sub.max(axis=0)],
            "vertex_indices": np.asarray(indices)[members],
        })
    out.sort(key=lambda c: -c["count"])
    return out


def _assign_regions(points, matclass, bounds, report):
    """Label every proxy vertex with a :data:`common.REGIONS` id."""
    z = points[:, 2]
    x = points[:, 0]
    y = points[:, 1]
    lo_z = bounds["min"][2]
    height = bounds["height_z_m"]
    region = np.full(len(points), common.REGION_ID["unassigned"],
                     dtype=np.int32)

    neck_z, neck_info = anatomy.find_neck(points, lo_z, height)
    report["neck"] = neck_info

    head = z > neck_z
    region[head] = common.REGION_ID["head"]
    region[(z > neck_z - 0.06) & (z <= neck_z)] = common.REGION_ID["neck"]

    # --- ears -------------------------------------------------------
    # An ear is a lateral run of head vertices separated from the skull
    # by a real gap in X. Measured per horizontal slab, so it works on a
    # head whose ears start above the skull's widest point.
    head_idx = np.nonzero(head)[0]
    ear_l, ear_r = [], []
    slabs = 40
    hz = z[head_idx]
    hlo, hhi = hz.min(), hz.max()
    span = max(1e-9, hhi - hlo)
    sidx = np.clip(((hz - hlo) / span * slabs).astype(np.int32), 0, slabs - 1)
    for s in range(slabs):
        members = head_idx[sidx == s]
        if len(members) < 40:
            continue
        segs = anatomy.axis_gaps(x[members], min_gap=0.012)
        if len(segs) < 2:
            continue
        for seg in segs:
            if seg["lo"] <= 0.0 <= seg["hi"]:
                continue                      # the skull segment
            target = ear_l if seg["lo"] > 0 else ear_r
            target.extend(members[seg["indices"]])
    if ear_l:
        region[np.asarray(ear_l)] = common.REGION_ID["ear_left"]
    if ear_r:
        region[np.asarray(ear_r)] = common.REGION_ID["ear_right"]
    report["ears"] = {
        "method": "per-slab gap in X of >= 12 mm, outer segments only",
        "ear_left_vertices": len(ear_l),
        "ear_right_vertices": len(ear_r),
    }

    # --- body: one plan-view pass ------------------------------------
    # Everything below the neck is segmented SLAB BY SLAB into connected
    # blobs seen from above. One pass answers four questions: which blob
    # is an arm, which is the tail, which are the legs, and where the
    # crotch is (the highest slab that still shows two leg blobs).
    #
    # It has to be one pass, because the A-pose defeats every
    # axis-threshold shortcut. Both HANDS hang at z = -0.10 m, well
    # below the hip line and beside the baggy trousers, so "below the
    # hip is leg" swallows them (the first pass produced two empty hand
    # regions and a leg 100,000 vertices bigger than its mirror), and
    # "beyond x = 0.19 m is arm" eats the outside of the trouser leg.
    # In plan view none of that is ambiguous: an arm blob's centre sits
    # past x = 0.30 m, a leg blob's never does.
    body = ~head & (z <= neck_z - 0.06)
    region[body] = common.REGION_ID["torso"]

    hands = {}
    x_max = float(np.abs(x).max())
    joints = {}
    for side, name_hand in ((1, "hand_left"), (-1, "hand_right")):
        joint, info = anatomy.find_limb_joint(
            points, side, lo_abs=x_max * 0.55, hi_abs=x_max * 0.95)
        hands[name_hand] = info
        joints[side] = joint
    report["wrists"] = hands

    hip_z = lo_z + height * 0.52
    body_idx = np.nonzero(body)[0]
    slabs = 110
    zl = z[body_idx]
    zlo, zhi = float(zl.min()), float(zl.max())
    zspan = max(1e-9, zhi - zlo)
    sidx = np.clip(((zl - zlo) / zspan * slabs).astype(np.int32), 0, slabs - 1)

    tail_idx, leg_left_idx, leg_right_idx = [], [], []
    arm_left_idx, arm_right_idx = [], []
    crotch_z = None
    slab_rows = []
    ARM_CX = 0.30
    for s in range(slabs):
        members = body_idx[sidx == s]
        if len(members) < 60:
            continue
        labels, n_lab = anatomy.grid_components(points[members][:, :2],
                                                cell=0.012)
        blobs = []
        for lab in range(n_lab):
            sel = labels == lab
            if sel.sum() < 30:
                continue
            sub = points[members[sel]]
            blobs.append({
                "members": members[sel],
                "n": int(sel.sum()),
                "cx": float(sub[:, 0].mean()),
                "cy": float(sub[:, 1].mean()),
                "x_extent": float(sub[:, 0].ptp()),
            })
        if not blobs:
            continue

        arms = [b for b in blobs if abs(b["cx"]) > ARM_CX]
        for blob in arms:
            (arm_left_idx if blob["cx"] > 0 else
             arm_right_idx).extend(blob["members"].tolist())
        arm_ids = {id(b) for b in arms}
        rest = [b for b in blobs if id(b) not in arm_ids]

        tail_blob = None
        candidates = [b for b in rest
                      if b["cy"] > 0.055 and b["x_extent"] < 0.13
                      and abs(b["cx"]) < 0.10]
        if candidates and len(rest) > 1:
            tail_blob = max(candidates, key=lambda b: b["cy"])
            tail_idx.extend(tail_blob["members"].tolist())

        legs = [b for b in rest if b is not tail_blob]
        slab_z = float(zlo + zspan * (s + 0.5) / slabs)
        if slab_z < hip_z:
            # Split by each VERTEX's own x, not by the blob's centroid.
            # Above the crotch both legs are one trouser blob whose
            # centroid sits near x = 0, and sending that whole blob to
            # whichever side it happened to land on made one leg 89,000
            # vertices heavier than its mirror.
            for blob in legs:
                mem = blob["members"]
                leg_left_idx.extend(mem[x[mem] >= 0].tolist())
                leg_right_idx.extend(mem[x[mem] < 0].tolist())
            # A crotch needs two blobs on OPPOSITE sides, not just two
            # blobs -- a hanging sash panel is also "two blobs".
            if (any(b["cx"] > 0.02 for b in legs)
                    and any(b["cx"] < -0.02 for b in legs)):
                crotch_z = max(crotch_z if crotch_z is not None else -1e9,
                               float(zlo + zspan * (s + 1) / slabs))
        slab_rows.append({
            "slab": s, "z": round(slab_z, 4), "blobs": len(blobs),
            "arms": len(arms), "legs": len(legs), "tail": bool(tail_blob),
        })

    for idx, rid in ((leg_left_idx, "leg_left"), (leg_right_idx, "leg_right"),
                     (tail_idx, "tail"), (arm_left_idx, "arm_left"),
                     (arm_right_idx, "arm_right")):
        if idx:
            region[np.asarray(idx)] = common.REGION_ID[rid]

    for side, name_arm, name_hand in ((1, "arm_left", "hand_left"),
                                      (-1, "arm_right", "hand_right")):
        joint = joints.get(side)
        if joint is None:
            continue
        limb = region == common.REGION_ID[name_arm]
        region[limb & (x * side > joint)] = common.REGION_ID[name_hand]

    # The bare foot begins where the trouser cuff and its anklets end.
    # Found by density, not by the single lowest stray dark texel: the
    # lowest slab in which garment vertices are still 15% of the slab.
    cloth = np.isin(matclass, [common.MAT_CLASS_ID["cloth_green"],
                               common.MAT_CLASS_ID["cloth_dark"],
                               common.MAT_CLASS_ID["gold"]])
    ankles = {}
    for name_leg, name_foot in (("leg_left", "foot_left"),
                                ("leg_right", "foot_right")):
        leg_sel = region == common.REGION_ID[name_leg]
        if not leg_sel.any():
            continue
        lz = z[leg_sel]
        bands = 60
        blo, bhi = float(lz.min()), float(lz.max())
        bspan = max(1e-9, bhi - blo)
        bidx = np.clip(((lz - blo) / bspan * bands).astype(np.int32),
                       0, bands - 1)
        leg_cloth = cloth[leg_sel]
        ankle_z = blo + bspan * 0.10
        for bnd in range(bands):
            m = bidx == bnd
            if m.sum() < 40:
                continue
            if leg_cloth[m].mean() >= 0.15:
                ankle_z = float(blo + bspan * bnd / bands)
                break
        foot = leg_sel & (z < ankle_z)
        region[foot] = common.REGION_ID[name_foot]
        ankles[name_foot] = {
            "ankle_z_m": round(float(ankle_z), 5),
            "height_above_ground_m": round(float(ankle_z - lo_z), 5),
            "foot_vertices": int(foot.sum()),
        }

    report["lower_body"] = {
        "hip_z_m": round(float(hip_z), 5),
        "crotch_z_m": (round(float(crotch_z), 5)
                       if crotch_z is not None else None),
        "method": "per-slab plan-view connected blobs, 12 mm grid",
        "slabs": slab_rows,
    }
    report["ankles"] = ankles
    report["tail"] = {
        "tail_vertices": len(tail_idx),
        "rule": "per slab: the blob with the largest centre-Y, given "
                "centre-Y > 55 mm and X-extent < 130 mm",
    }
    if tail_idx:
        tp = points[np.asarray(tail_idx)]
        report["tail"]["bounds"] = {
            "min": [round(float(v), 5) for v in tp.min(axis=0)],
            "max": [round(float(v), 5) for v in tp.max(axis=0)],
        }
    return region


def _face_landmarks(points, rgb, matclass, region, neck_z, report):
    """Locate the irises and the painted mouth line on the master.

    Both are TEXTURE features on this asset -- the eyes are flat painted
    discs and the mouth is a painted line -- so both are found in colour
    space and then confirmed in geometry (two iris clusters must be
    mirror partners; the mouth line must sit below them on the midline).
    """
    head = (region == common.REGION_ID["head"])
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx = rgb.max(axis=1)
    mn = rgb.min(axis=1)
    sat = np.where(mx > 1e-6, (mx - mn) / np.maximum(mx, 1e-6), 0.0)

    iris = head & (g > r * 1.10) & (g > b * 1.30) & (sat > 0.30) & (mx > 0.25)
    iris_idx = np.nonzero(iris)[0]
    iris_clusters = _clusters(points, iris_idx, cell=0.006, min_count=30)

    eyes = {}
    for cluster in iris_clusters[:6]:
        cx = cluster["centroid"][0]
        side = "left" if cx > 0 else "right"
        if side in eyes:
            continue
        eyes[side] = cluster
    report["iris"] = {
        "candidate_vertices": int(iris.sum()),
        "clusters": [{k: v for k, v in c.items() if k != "vertex_indices"}
                     for c in iris_clusters[:6]],
    }

    landmarks = {}
    mark = np.zeros(len(points), dtype=np.int32)
    for side, cluster in eyes.items():
        mark[cluster["vertex_indices"]] = 1 if side == "left" else 2
        mnv = np.array(cluster["min"])
        mxv = np.array(cluster["max"])
        landmarks[f"eye_{side}"] = {
            "centre": cluster["centroid"],
            "extent": [round(float(v), 5) for v in (mxv - mnv)],
            "vertices": cluster["count"],
        }

    if "left" in eyes and "right" in eyes:
        el = np.array(eyes["left"]["centroid"])
        er = np.array(eyes["right"]["centroid"])
        report["eye_line"] = {
            "separation_m": round(float(abs(el[0] - er[0])), 5),
            "z_difference_m": round(float(abs(el[2] - er[2])), 5),
            "mean_z_m": round(float((el[2] + er[2]) / 2), 5),
            "mirror_consistent": bool(abs(abs(el[0]) - abs(er[0])) < 0.006),
        }
        eye_z = float((el[2] + er[2]) / 2)
    else:
        eye_z = None

    # --- nose and mouth line -----------------------------------------
    # The first pass searched "dark vertices below the eyes" and came
    # back with a 24 cm-deep blob centred 59 mm off the midline: it had
    # found the shadowed inside of an ear and the collar. Both are below
    # the eyes and both are dark.
    #
    # So the search is now anchored to the MUZZLE, which is defined
    # geometrically rather than by colour: the muzzle is the part of the
    # head that sticks out in front of the eye plane. On this character
    # that isolates the snout cleanly, and inside it the darkest band on
    # the midline is the nose, with the painted mouth line directly
    # under it.
    if eye_z is None:
        return landmarks, mark

    z = points[:, 2]
    y = points[:, 1]
    x = points[:, 0]
    eye_y = float(np.mean([landmarks["eye_left"]["centre"][1],
                           landmarks["eye_right"]["centre"][1]]))
    muzzle = head & (y < eye_y) & (z < eye_z + 0.01) & (z > eye_z - 0.14)
    report["muzzle"] = {
        "definition": "head vertices in front of the eye plane "
                      f"(y < {round(eye_y, 5)} m) within 140 mm below the "
                      "eye line",
        "vertices": int(muzzle.sum()),
        "front_y_m": round(float(y[muzzle].min()), 5) if muzzle.any() else None,
    }

    # Vertical darkness scan on the muzzle's midline strip.
    strip = muzzle & (np.abs(x) < 0.022)
    bands = 36
    scan = []
    if strip.any():
        sz = z[strip]
        blo, bhi = float(sz.min()), float(sz.max())
        span = max(1e-9, bhi - blo)
        bidx = np.clip(((sz - blo) / span * bands).astype(np.int32),
                       0, bands - 1)
        smx = mx[strip]
        for bnd in range(bands):
            m = bidx == bnd
            if m.sum() < 12:
                continue
            scan.append({
                "z": round(float(blo + span * (bnd + 0.5) / bands), 5),
                "n": int(m.sum()),
                "mean_value": round(float(smx[m].mean()), 4),
                "p05_value": round(float(np.percentile(smx[m], 5)), 4),
            })
    report["muzzle_midline_scan"] = scan

    # LOCAL CONTRAST, not a global threshold. The painted mouth is a
    # thin darkening ON a mid-purple muzzle; every absolute cut-off
    # either misses it (the line is lighter than the nose) or drags in
    # the whole shaded underside of the jaw. Comparing each vertex with
    # the median of its own 10 mm neighbourhood removes the shading and
    # leaves the paint.
    #
    # The window also reaches BELOW the detected neck plane on purpose:
    # the narrowest horizontal slice of this character is at z = 0.5745,
    # which passes through the JAW, not the throat -- the collar and the
    # ruff around it are wider than the chin. A muzzle window clipped to
    # "above the neck" cut the mouth in half.
    import mathutils

    snout = ((z < eye_z - 0.02) & (z > neck_z - 0.055)
             & (y < eye_y + 0.01) & (np.abs(x) < 0.10))
    snout_idx = np.nonzero(snout)[0]
    contrast = np.zeros(len(points))
    if len(snout_idx) > 50:
        tree = mathutils.kdtree.KDTree(len(snout_idx))
        for i, vi in enumerate(snout_idx):
            tree.insert(mathutils.Vector(points[vi]), i)
        tree.balance()
        local = np.empty(len(snout_idx))
        for i, vi in enumerate(snout_idx):
            hits = tree.find_range(mathutils.Vector(points[vi]), 0.010)
            if len(hits) < 4:
                local[i] = mx[vi]
                continue
            local[i] = np.median(mx[snout_idx[[h[1] for h in hits]]])
        contrast[snout_idx] = mx[snout_idx] - local

    report["muzzle_contrast"] = {
        "window": {"z": [round(float(neck_z - 0.055), 5),
                         round(float(eye_z - 0.02), 5)],
                   "y_max": round(float(eye_y + 0.01), 5),
                   "abs_x_max": 0.10},
        "vertices": int(snout.sum()),
        "radius_m": 0.010,
        "p01": round(float(np.percentile(contrast[snout_idx], 1)), 5)
        if len(snout_idx) else None,
        "p05": round(float(np.percentile(contrast[snout_idx], 5)), 5)
        if len(snout_idx) else None,
    }

    cut = float(np.percentile(contrast[snout_idx], 4.0)) if len(snout_idx) \
        else 0.0
    anomaly = np.nonzero(snout & (contrast <= cut))[0]
    groups = _clusters(points, anomaly, cell=0.005, min_count=15)
    report["muzzle_anomaly_clusters"] = [
        {k: v for k, v in c.items() if k != "vertex_indices"}
        for c in groups[:10]]

    mid = [c for c in groups
           if c["min"][0] < 0.006 and c["max"][0] > -0.006]
    if mid:
        nose = max(mid, key=lambda c: c["centroid"][2])
        landmarks["nose_ridge"] = {
            "centre": nose["centroid"], "min": nose["min"],
            "max": nose["max"], "vertices": nose["count"],
            "note": "nose + philtrum + mouth are ONE connected dark ridge "
                    "on the albedo; this blob is all three. The mouth is "
                    "separated from it by the wings-first trace below.",
        }
        mark[nose["vertex_indices"]] = 3

    mouth, trace_info = anatomy.trace_mouth_line(
        points, contrast, snout, nose_z=eye_z - 0.040)
    report["mouth_trace"] = trace_info
    if mouth is not None:
        landmarks["mouth_line"] = {
            "corner_left": mouth["corner_left"],
            "corner_right": mouth["corner_right"],
            "centre": mouth["centre"],
            "half_width_m": mouth["half_width_m"],
            "corner_drop_m": mouth["corner_drop_m"],
            "fit": mouth["fit"],
            "curve": mouth["curve"],
        }
        fit = mouth["fit"]
        if fit is not None:
            hw = float(fit["valid_half_width_m"])
            coef = fit["z_of_x"]
            near = snout & (np.abs(x) <= hw)
            zline = np.polyval(coef, x)
            mark[near & (np.abs(z - zline) < 0.0022)] = 4
    return landmarks, mark


def main():
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    started = time.time()

    source = common.open_master()
    report = {
        "stage": "s0_proxy",
        "retopo_version": job.get("retopo_version"),
        "master": {
            "blend": common.MASTER_BLEND.as_posix(),
            "expected_sha256": common.MASTER_SHA256,
            "meshy_task_id": common.MESHY_TASK_ID,
            "opened": "read-only; bpy.data.filepath cleared after load",
        },
        "source_mesh": _diagnostics(source, heavy=False),
    }

    proxy, weld = _build_proxy(source)
    report["weld"] = weld
    report["proxy_mesh"] = _diagnostics(proxy, heavy=True)

    points = common.verts_array(proxy)
    bounds = common.world_bounds([proxy])
    report["bounds"] = bounds

    base_image = bpy.data.images["Image_0"]
    rgb = common.sample_vertex_colours(proxy, base_image)
    matclass, sat, val = common.classify_colours(rgb)
    report["palette"] = _palette(rgb)
    report["matclass_counts"] = {
        common.MAT_CLASSES[c]: int((matclass == c).sum())
        for c in sorted(common.MAT_CLASSES)
    }

    region = _assign_regions(points, matclass, bounds, report)
    report["region_counts"] = {
        common.REGIONS[r]: int((region == r).sum())
        for r in sorted(common.REGIONS)
    }
    landmarks, landmark_mark = _face_landmarks(
        points, rgb, matclass, region,
        float(report["neck"]["neck_z_m"]), report)
    report["landmarks"] = landmarks
    report["landmark_marks"] = {
        "attribute": "lb_landmark",
        "codes": {"1": "iris_left", "2": "iris_right", "3": "nose",
                  "4": "mouth_line"},
        "counts": {str(c): int((landmark_mark == c).sum())
                   for c in (1, 2, 3, 4)},
    }

    common.set_int_attribute(proxy, "lb_landmark", landmark_mark)
    common.set_int_attribute(proxy, "lb_region", region)
    common.set_int_attribute(proxy, "lb_matclass", matclass)
    common.set_colour_attribute(proxy, "lb_basecolour", rgb)

    common.only([proxy])
    blend_path = out_dir / "proxy" / "proxy.blend"
    common.save_as(blend_path)
    report["proxy_blend"] = blend_path.as_posix()
    report["wall_seconds"] = round(time.time() - started, 1)

    common.write_json(out_dir / "s0_proxy.json", report)
    common.announce({"stage": "s0_proxy", "ok": True,
                     "proxy_blend": blend_path.as_posix()})


# Guarded. Blender runs a --python script as __main__, so this still
# fires for a stage run -- but an unguarded call meant that merely
# IMPORTING a stage module executed it. s10_review imported one
# constant from s4_uvbake and re-ran the entire bake as a side effect.
if __name__ == "__main__":
    main()
