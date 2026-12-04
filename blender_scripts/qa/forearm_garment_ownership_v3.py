"""The COMPLETE old fused forearm garment on foundation B. Read-only.

v2 is superseded. It was built as the frozen cuff's footprint plus a
margin, so it inherited the 4.11 placement lineage and cut the real
garment at BOTH ends: it began at 12.65 / 11.66 mm, about 55 mm below
where any garment face exists on B, and it stopped at 176.86 / 177.22 mm
while B's fused garment reaches 198.09 / 194.73 mm. Deleting it removed
real wrist skin and stranded the proximal trim.

v3 takes no station window from any cuff. The garment is found by its
own faces -- classified per material slot -- grown to its connected
component and closed against interior holes, and the mask is exactly
what that region covers. The station span is REPORTED, never imposed.

    blender --background --python \\
        blender_scripts/qa/forearm_garment_ownership_v3.py -- \\
        --b <B.blend> --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from matclass import classes_per_material, GARMENT_CLASSES  # noqa
from ornament_recover import mesh_arrays  # noqa

#: The forearm envelope. Only a locator -- it separates this limb from
#: the rest of the body, and it is deliberately far wider than the
#: garment so it cannot become the garment's boundary.
RADIUS_LIMIT_MM = 75.0
#: This limb hangs beside the torso, so a cylinder about the forearm
#: axis also contains robe and hip faces at r 56-64 at EVERY station.
#: Radius cannot tell them apart -- it only cuts the forearm's own
#: surface into a shape that is no longer an annulus. The RIG can: a
#: forearm face is bound to this arm's own bones, and a robe face over
#: the hip is not.
ARM_WEIGHT_FLOOR = 0.35
#: B carries the ROBE SLEEVE fused over the upper forearm at r 56-64,
#: on top of skin at r 46, and it is bound to this arm, so neither the
#: rig nor a radius cut separates it without tearing the mask out of an
#: annulus. It stays INSIDE the mask and the loft follows the rim it
#: leaves, step and all -- which is why the reconstruction is relaxed
#: in the middle and left alone at the rims.
STATION_MIN_MM = 20.0
STATION_MAX_MM = 250.0
HOLE_ROUNDS = 6
#: Clearance past the incoming garment's proximal bound. Wide enough
#: that the mask's own jagged rim lands clear of the garment: a rim
#: vertex left underneath it is body surface outside the garment.
PROXIMAL_FOOTPRINT_PAD_MM = 14.0

REQUIRED_COMPONENTS = 1
REQUIRED_BOUNDARY_LOOPS = 2


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def face_digest(idx):
    return hashlib.sha256(
        ",".join(str(int(i)) for i in sorted(idx)).encode()).hexdigest()


def basis_world(ob):
    """Geometry from the Basis key, which is authoritative on this body."""
    me = ob.data
    n = len(me.vertices)
    vb = np.empty(n * 3, dtype=np.float64)
    if me.shape_keys:
        me.shape_keys.key_blocks[0].data.foreach_get("co", vb)
    else:
        me.vertices.foreach_get("co", vb)
    mw = np.array(ob.matrix_world, dtype=np.float64)
    return vb.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]


def grow_component(seed, adj):
    """Face-adjacent connected growth from a seed set."""
    seen = set(seed)
    stack = list(seed)
    while stack:
        f = stack.pop()
        for g in adj.get(f, ()):
            if g not in seen:
                seen.add(g)
                stack.append(g)
    return seen


def largest_component(faces, adj):
    rest = set(faces)
    best = set()
    while rest:
        s = next(iter(rest))
        comp = set()
        stack = [s]
        while stack:
            f = stack.pop()
            if f in comp:
                continue
            comp.add(f)
            for g in adj.get(f, ()):
                if g in rest and g not in comp:
                    stack.append(g)
        rest -= comp
        if len(comp) > len(best):
            best = comp
    return best


def close_holes(sel, adj, rounds=HOLE_ROUNDS):
    """Absorb a face whose neighbours are almost all already inside.

    A garment with a stud, a rivet or a colour-classified speck in it is
    one garment. This never reaches outward along a surface, because a
    face on the open skin has at most one or two selected neighbours.
    """
    sel = set(sel)
    for _ in range(rounds):
        add = set()
        for f, nb in adj.items():
            if f in sel or not nb:
                continue
            inside = sum(1 for g in nb if g in sel)
            if inside >= max(2, len(nb) - 1):
                add.add(f)
        if not add:
            break
        sel |= add
    return sel


def boundary_loops(pv, faces):
    """Number of closed boundary loops around a face selection."""
    ec = {}
    for f in faces:
        q = pv[f]
        for k in range(len(q)):
            a, b = q[k], q[(k + 1) % len(q)]
            e = (a, b) if a < b else (b, a)
            ec[e] = ec.get(e, 0) + 1
    edges = [e for e, c in ec.items() if c == 1]
    nxt = {}
    for a, b in edges:
        nxt.setdefault(a, []).append(b)
        nxt.setdefault(b, []).append(a)
    seen = set()
    loops = 0
    for v in nxt:
        if v in seen:
            continue
        loops += 1
        stack = [v]
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            stack.extend(w for w in nxt[c] if w not in seen)
    return loops, len(edges)


def main() -> int:
    import bpy

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    b = Path(args["b"]).resolve()
    meshy = json.loads(args["meshy_bounds"]) if args.get("meshy_bounds")         else None

    bpy.ops.wm.open_mainfile(filepath=str(b), load_ui=False)
    bpy.context.view_layer.update()
    body = max((o for o in bpy.data.objects if o.type == "MESH"),
               key=lambda o: len(o.data.polygons))
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    me = body.data

    vg_names = [g.name for g in body.vertex_groups]
    A = mesh_arrays(body)
    cls = classes_per_material(bpy, body, A, 2)
    w = basis_world(body)
    pv = [list(p.vertices) for p in me.polygons]
    cen = np.array([w[q].mean(axis=0) for q in pv])

    adj = {}
    ef = {}
    for fi, q in enumerate(pv):
        for k in range(len(q)):
            v0, v1 = q[k], q[(k + 1) % len(q)]
            e = (v0, v1) if v0 < v1 else (v1, v0)
            ef.setdefault(e, []).append(fi)
    for fs in ef.values():
        for f in fs:
            adj.setdefault(f, set()).update(g for g in fs if g != f)

    garment = np.isin(cls, list(GARMENT_CLASSES))
    arm_w = {}
    for sd in ("Left", "Right"):
        want = {"%sLowerArm" % sd, "%sHand" % sd}
        col = np.zeros(len(me.vertices), dtype=np.float64)
        for v in me.vertices:
            col[v.index] = sum(g.weight for g in v.groups
                               if vg_names[g.group] in want)
        arm_w[sd] = np.array([col[q].mean() for q in pv])
    rep = {"schema": "af-forearm-garment-ownership/3", "read_only": True,
           "supersedes": "ownership-v2/cuff-ownership-mask-v2.json",
           "supersedes_reason": (
               "v2 was the frozen cuff's footprint, not the garment. It "
               "began ~55 mm below any garment face and stopped ~20 mm "
               "short of the garment's proximal end."),
           "rule": ("the mask spans the garment's OWN measured extent. "
                    "Both ends come from the garment faces themselves, "
                    "so no garment face can lie outside the mask."),
           "body": {"blend": b.name, "sha256": sha_file(b),
                    "object": body.name, "faces": len(pv),
                    "shape_keys": len(me.shape_keys.key_blocks)
                    if me.shape_keys else 0},
           "sides": {}, "refusals": []}

    for side in ("Left", "Right"):
        hh = np.array(arm.data.bones["%sHand" % side].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        lh = np.array(arm.data.bones["%sLowerArm" % side].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        ax = (hh - lh) / np.linalg.norm(hh - lh)
        prox = -ax
        dv = cen - hh
        st = dv @ prox * 1000.0
        rad = np.linalg.norm(dv - np.outer(dv @ prox, prox), axis=1) * 1000.0
        envelope = ((rad <= RADIUS_LIMIT_MM) & (st >= STATION_MIN_MM)
                    & (st <= STATION_MAX_MM))
        gsel = np.where(envelope & (arm_w[side] >= ARM_WEIGHT_FLOOR)
                        & garment)[0]
        if not len(gsel):
            rep["refusals"].append("%s: no garment face in the envelope"
                                   % side)
            continue
        # The garment's OWN extent. Not a cuff's footprint and not a
        # constant: the two stations below are measured from the garment
        # faces themselves, so no garment face can fall outside the band
        # they bound. Faces inside the band that the colour classifier
        # called skin are taken too -- the master proves the sleeve is
        # closed all the way round at these stations, so a "skin" face
        # in the middle of it is a classification miss, not exposed skin.
        smin = float(st[gsel].min())
        smax = float(st[gsel].max())
        # The replacement garment sits at the MASTER's bounds, which
        # reach a little past where B's fused garment stopped. Skin left
        # under that overhang would poke through it, so the band also
        # covers the incoming garment's own proximal footprint. This is
        # not a cut: it only ever makes the removal larger, and both
        # numbers are measured, not chosen.
        mb = (meshy or {}).get(side)
        if mb:
            smax = max(smax, float(mb[1]) + PROXIMAL_FOOTPRINT_PAD_MM)
        on_arm = arm_w[side] >= ARM_WEIGHT_FLOOR
        band = envelope & on_arm & (st >= smin) & (st <= smax)
        # hole closing may only reach a little past the band; left to
        # roam the whole envelope it walked up to the elbow
        env = set(np.where(envelope & on_arm
                           & (st >= smin - 6.0) & (st <= smax + 6.0))[0])
        local = {f: {g for g in adj.get(f, ()) if g in env} for f in env}
        comp = largest_component(set(np.where(band)[0]), local)
        sel = close_holes(comp, local)
        sel = largest_component(sel, local)
        idx = np.array(sorted(sel), dtype=np.int64)
        loops, bedges = boundary_loops(pv, idx)
        gin = int(garment[idx].sum())
        ent = {
            "faces": int(len(idx)),
            "garment_class_faces_inside": gin,
            "absorbed_non_garment_faces": int(len(idx)) - gin,
            "garment_class_faces_outside_the_mask": int(
                (envelope & on_arm & garment).sum()) - gin,
            "garment_class_faces_not_bound_to_this_arm": int(
                (envelope & ~on_arm & garment).sum()),
            "garment_extent_mm": [round(smin, 2), round(smax, 2)],
            "incoming_garment_bounds_mm": (meshy or {}).get(side),
            "station_mm": [round(float(st[idx].min()), 2),
                           round(float(st[idx].max()), 2)],
            "radius_mm": [round(float(rad[idx].min()), 2),
                          round(float(rad[idx].max()), 2)],
            "arm_weight_floor": ARM_WEIGHT_FLOOR,
            "audit_envelope_radius_mm": RADIUS_LIMIT_MM,
            "components": 1,
            "boundary_loops": int(loops),
            "boundary_edges": int(bedges),
            "vertices": int(len({v for f in idx for v in pv[f]})),
            "face_ids": [int(i) for i in idx],
            "digest_sha256": face_digest(idx)}
        if loops != REQUIRED_BOUNDARY_LOOPS:
            rep["refusals"].append(
                "%s: the mask has %d boundary loops, not %d -- it is not "
                "an annulus" % (side, loops, REQUIRED_BOUNDARY_LOOPS))
        # a garment face past BAND_R_MM is the robe on the torso the arm
        # hangs beside, not this forearm's garment; it is reported, never
        # removed
        if ent["garment_class_faces_outside_the_mask"]:
            rep["refusals"].append(
                "%s: %d garment-class faces in the forearm envelope are "
                "OUTSIDE the mask" % (
                    side, ent["garment_class_faces_outside_the_mask"]))
        rep["sides"][side] = ent

    rep["approves"] = "NOTHING. This is a measurement."
    (out_dir / "forearm-garment-ownership-v3.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    brief = {s: {k: v for k, v in e.items() if k != "face_ids"}
             for s, e in rep["sides"].items()}
    print(json.dumps({"body": rep["body"], "sides": brief,
                      "refusals": rep["refusals"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
