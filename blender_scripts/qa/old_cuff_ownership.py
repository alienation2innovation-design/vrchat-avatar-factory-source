"""The EXACT old fused cuff face set on foundation B, per side.

Gary ruled the later single-cuff rebuild is a **REPLACE**: delete the old
fused cuff from `Beeruz_Body` and keep the separate cuff object as the
only instance. A REPLACE stage needs an ownership mask it can delete and
afterwards prove it deleted the same faces that were measured. No pass
has ever persisted one: the only face-index sets in the tree are four
camera-scoped ray-hit lists taken on a body that had already been holed
by the rejected passes.

METHOD, and why each half is the way it is.

*The region is geometric.* The band comes from the wrist axis, the frozen
cuff's own authored station limits and mesh connectivity -- the one
construction that has passed its gates on this foundation
(`rebuild_from_b.py:190-268`, reproducing 1,463 / 1,437 faces, one
component, two boundary loops). Colour is the banned method for the
boundary and the reason is recorded at `rebuild_from_b.py:193-197`: on
B's forearm a colour mask returns 31-35 components with 13-14 single-face
islands. A cuff band is a region, not a colour.

*THE GARMENT AND THE SKIN ARE INTERLEAVED ON ONE SURFACE.* This is the
finding that decides the method, and it was measured here rather than
assumed. Dumping every band face's station, radius, class and area:

    station      faces  garment   median r skin   median r garment
      0- 15 mm     881      382           33.9 mm          35.2 mm
     15- 60 mm     348        0        33 - 39 mm                -
     60-153 mm     234      131        38 - 46 mm       34 - 43 mm

The radii agree to about a millimetre at every station, so there is NO
outer garment shell over an inner skin shell -- it is a single surface
whose TEXTURE alternates, 35% of its faces classified garment and 44%
(Left) / 53% (Right) of its area. A colour selection therefore returns
confetti (31-35 components, 13-14 single-face islands, measured on this
same forearm and recorded at `rebuild_from_b.py:193-197`), and no
station interval can take the garment without taking the skin beside it.

*So the mask is the new cuff's own footprint.* The removal region is the
band restricted to the frozen cuff's authored station span -- the
surface the new cuff occludes and nothing else. It is an annulus by
construction, its boundary comes from the wrist axis alone, and no
colour enters it. The garment content INSIDE it is reported as evidence
that the old cuff is really there, and as the reason the later REPLACE
must reconstruct forearm skin in the hole rather than expecting to have
excised a garment cleanly. That reconstruction is not optional and this
artifact says so.

*And it must close.* The result is refused unless it is exactly one
connected component with exactly two boundary loops, because that is
what an annulus around a forearm is and anything else cannot be deleted
without tearing the surface.

Geometry is read from the **Basis key**, not `mesh.vertices`: on
`Beeruz_Body` Basis is authoritative and the two diverge by up to
3.042 mm.

Read-only. Nothing is deleted, nothing is written to any blend.

    blender --background --python blender_scripts/qa/old_cuff_ownership.py -- \\
        --b <0.8.1 rigged.blend> --cuffs <frozen cuff blend> --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from waist_component_fix import classes_smoothed  # noqa
from ornament_recover import mesh_arrays  # noqa
from lb_retopo.common import MAT_CLASS_ID  # noqa

GARMENT_CLASSES = (MAT_CLASS_ID["cloth_green"], MAT_CLASS_ID["cloth_dark"],
                   MAT_CLASS_ID["gold"])

#: `rebuild_from_b.py`'s constants, reproduced so the band is the same
#: band that passed its gates on this foundation.
RADIUS_LIMIT_MM = 100.0
BAND_MARGIN_MM = 8.0
HOLE_ROUNDS = 4

#: Width of a garment-fraction profile bin. The profile is EVIDENCE and
#: never chooses the mask boundary. Binned by width rather than into a
#: fixed count because 60 equal bins over this window leave a dozen
#: empty: the band carries 881 faces of median 1.5 mm2 in its first
#: 15 mm and faces of 17-200 mm2 after that, and an Otsu split of a
#: profile with empty bins picked 52 faces on one side and 68 unrelated
#: ones on the other.
PROFILE_BIN_MM = 5.0

REQUIRED_COMPONENTS = 1
REQUIRED_BOUNDARY_LOOPS = 2


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def basis_world(ob):
    me = ob.data
    n = len(me.vertices)
    buf = np.empty(n * 3, dtype=np.float64)
    if me.shape_keys is not None:
        me.shape_keys.key_blocks[0].data.foreach_get("co", buf)
    else:
        me.vertices.foreach_get("co", buf)
    m = np.array(ob.matrix_world, dtype=np.float64)
    return buf.reshape(n, 3) @ m[:3, :3].T + m[:3, 3]


def cyl(p, jc, prox, e1, e2):
    rel = np.atleast_2d(p) - jc
    st = rel @ prox
    rad = rel - np.outer(st, prox)
    return (st * 1000.0, np.linalg.norm(rad, axis=1) * 1000.0,
            np.degrees(np.arctan2(rad @ e2, rad @ e1)))


def otsu(values, weights, bins):
    """The split between two modes of a weighted profile.

    Standard Otsu: the threshold maximising between-class variance. It is
    DERIVED from this profile. A typed-in "garment fraction above 0.5"
    would have been a guess about a body it never measured, and guesses
    at thresholds are what produced the confetti masks.
    """
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    best, best_var = None, -1.0
    for t in np.unique(values):
        lo = values <= t
        hi = ~lo
        wl, wh = weights[lo].sum(), weights[hi].sum()
        if wl <= 0 or wh <= 0:
            continue
        ml = float((values[lo] * weights[lo]).sum() / wl)
        mh = float((values[hi] * weights[hi]).sum() / wh)
        var = wl * wh * (mh - ml) ** 2
        if var > best_var:
            best, best_var = float(t), var
    return best


def longest_run(flags):
    """The maximal contiguous run of True, as (start, stop_exclusive)."""
    best = (0, 0)
    i = 0
    n = len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < n and flags[j]:
            j += 1
        if j - i > best[1] - best[0]:
            best = (i, j)
        i = j
    return best


def components_and_loops(bm, faces):
    """(component count, boundary loop count) of a face set."""
    want = set(int(f) for f in faces)
    seen, comps = set(), 0
    for i in want:
        if i in seen:
            continue
        comps += 1
        stack = [i]
        while stack:
            c = stack.pop()
            if c in seen or c not in want:
                continue
            seen.add(c)
            for e in bm.faces[c].edges:
                for g in e.link_faces:
                    if g.index in want and g.index not in seen:
                        stack.append(g.index)
    bedges = [e for e in bm.edges
              if sum(1 for g in e.link_faces if g.index in want) == 1]
    seen_e, loops = set(), 0
    bset = {e.index for e in bedges}
    for e in bedges:
        if e.index in seen_e:
            continue
        loops += 1
        stack = [e]
        while stack:
            c = stack.pop()
            if c.index in seen_e:
                continue
            seen_e.add(c.index)
            for v in c.verts:
                for e2 in v.link_edges:
                    if e2.index in bset and e2.index not in seen_e:
                        stack.append(e2)
    return comps, loops, bedges


def main() -> int:
    import bpy
    import bmesh

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bpath = Path(args["b"]).resolve()
    cpath = Path(args["cuffs"]).resolve()

    rep = {"schema": "af-old-cuff-ownership/1",
           "read_only": True,
           "purpose": ("the exact ownership mask a later single-cuff "
                       "REPLACE deletes from Beeruz_Body; NOTHING is "
                       "deleted here"),
           "method": {
               "region": ("wrist axis + the frozen cuff's authored "
                          "station limits + mesh connectivity, as "
                          "rebuild_from_b.py:190-268"),
               "interval": ("the mask is the band restricted to the "
                            "frozen cuff's own authored station span -- "
                            "the surface the new cuff occludes. No "
                            "colour enters the boundary"),
               "why_not_colour": ("the garment and the skin are "
                                  "interleaved on ONE surface at the "
                                  "same radius, so neither a colour nor "
                                  "a station rule separates them; the "
                                  "hole must be re-skinned"),
               "geometry_read_from": "the Basis shape key",
               "refuses_unless": "1 connected component, 2 boundary loops"},
           "foundation": {
               "blend": bpath.name,
               "sha256": hashlib.sha256(bpath.read_bytes()).hexdigest()},
           "frozen_cuffs": {
               "blend": cpath.name,
               "sha256": hashlib.sha256(cpath.read_bytes()).hexdigest()},
           "sides": {}, "refusals": [], "approves": "NOTHING."}

    bpy.ops.wm.open_mainfile(filepath=str(bpath), load_ui=False)
    bpy.context.view_layer.update()
    body = max([o for o in bpy.data.objects
                if o.type == "MESH" and len(o.data.polygons)],
               key=lambda o: len(o.data.polygons))
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    rep["body"] = {"object": body.name,
                   "faces": len(body.data.polygons),
                   "vertices": len(body.data.vertices),
                   "shape_keys": (len(body.data.shape_keys.key_blocks)
                                  if body.data.shape_keys else 0)}

    with bpy.data.libraries.load(str(cpath)) as (sa, da):
        da.objects = [n for n in sa.objects if "ArmCuff" in n]
    cuffs = {}
    for ob in da.objects:
        if ob is None or ob.type != "MESH":
            continue
        bpy.context.collection.objects.link(ob)
        cuffs["Left" if "Left" in ob.name else "Right"] = ob
    bpy.context.view_layer.update()
    if set(cuffs) != {"Left", "Right"}:
        raise SystemExit("REFUSED: expected one frozen cuff per side")

    A = mesh_arrays(body)
    cls = classes_smoothed(bpy, body, A, 2)
    if cls is None:
        raise SystemExit("REFUSED: the body has no texture or UV layer, so "
                         "the garment fraction cannot be measured")
    wb = basis_world(body)
    pv = [list(p.vertices) for p in body.data.polygons]
    cen = np.array([wb[v].mean(axis=0) for v in pv])
    area = np.empty(len(pv), dtype=np.float64)
    body.data.polygons.foreach_get("area", area)
    garment = np.isin(cls, GARMENT_CLASSES)
    rep["body"]["garment_class_faces"] = int(garment.sum())

    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.faces.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.verts.ensure_lookup_table()

    for side in ("Left", "Right"):
        hh = np.array(arm.data.bones["%sHand" % side].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        lh = np.array(arm.data.bones["%sLowerArm" % side].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        ax = (hh - lh) / np.linalg.norm(hh - lh)
        prox = -ax
        ref = np.array([0.0, 0.0, 1.0])
        e1 = ref - prox * float(ref @ prox)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(prox, e1)
        elbow = float((lh - hh) @ prox * 1000.0)

        st, r, _th = cyl(cen, hh, prox, e1, e2)
        cst = cyl(basis_world(cuffs[side]), hh, prox, e1, e2)[0]
        span = [float(cst.min()), float(cst.max())]
        lo = span[0] - BAND_MARGIN_MM
        hi = span[1] + BAND_MARGIN_MM

        # ---- the band: region + connectivity, largest component ------
        want = set(np.flatnonzero((r <= RADIUS_LIMIT_MM) & (st >= 0.0)
                                  & (st <= elbow) & (st >= lo)
                                  & (st <= hi)).tolist())
        seen, comps = set(), []
        for i in want:
            if i in seen:
                continue
            stack, comp = [i], []
            while stack:
                c = stack.pop()
                if c in seen or c not in want:
                    continue
                seen.add(c)
                comp.append(c)
                for e in bm.faces[c].edges:
                    for g in e.link_faces:
                        if g.index in want and g.index not in seen:
                            stack.append(g.index)
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        band = set(comps[0]) if comps else set()
        for _ in range(HOLE_ROUNDS):
            add = set()
            for f in bm.faces:
                if f.index in band:
                    continue
                nb = [g.index for e in f.edges for g in e.link_faces
                      if g.index != f.index]
                if nb and all(n in band for n in nb):
                    add.add(f.index)
            if not add:
                break
            band |= add
        bidx = np.array(sorted(band), dtype=np.int64)
        bcomp, bloops, _be = components_and_loops(bm, bidx)

        # ---- the garment-fraction profile, as EVIDENCE only -----------
        nb = max(1, int(round((hi - lo) / PROFILE_BIN_MM)))
        edges = np.linspace(lo, hi, nb + 1)
        which = np.clip(np.digitize(st[bidx], edges) - 1, 0, nb - 1)
        frac = np.zeros(nb)
        wgt = np.zeros(nb)
        for b in range(nb):
            sel = bidx[which == b]
            if not len(sel):
                continue
            a = area[sel]
            wgt[b] = float(a.sum())
            frac[b] = float(a[garment[sel]].sum() / max(a.sum(), 1e-12))

        # ---- the mask: the frozen cuff's own footprint ----------------
        st_lo, st_hi = span
        mask = bidx[(st[bidx] >= st_lo) & (st[bidx] <= st_hi)]
        mcomp, mloops, _me = components_and_loops(bm, mask)
        mverts = sorted({v.index for i in mask for v in bm.faces[int(i)].verts})
        marea = float(area[mask].sum())
        mgar = float(area[mask][garment[mask]].sum())

        ent = {
            "axis": {"station_0": "the %sHand bone head" % side,
                     "increases_toward": "the %sLowerArm head (elbow)"
                                         % side,
                     "elbow_station_mm": round(elbow, 3)},
            "frozen_cuff_span_mm": [round(x, 3) for x in span],
            "band": {
                "window_mm": [round(lo, 3), round(hi, 3)],
                "margin_mm": BAND_MARGIN_MM,
                "radius_limit_mm": RADIUS_LIMIT_MM,
                "faces": int(len(bidx)),
                "components_in_window": len(comps),
                "components": bcomp,
                "boundary_loops": bloops,
                "hole_closing_rounds": HOLE_ROUNDS},
            "garment_fraction_profile": {
                "role": ("EVIDENCE ONLY -- the mask boundary comes from "
                         "the cuff station span, not from this"),
                "bin_width_mm": PROFILE_BIN_MM,
                "bin_edges_mm": [round(float(x), 3) for x in edges],
                "fraction": [round(float(x), 4) for x in frac],
                "area_mm2": [round(float(x) * 1e6, 1) for x in wgt],
                "empty_bins": int((wgt <= 0).sum())},
            "ownership_mask": {
                "boundary_source": ("the frozen cuff's authored station "
                                    "span; geometric, no colour"),
                "station_span_mm": [round(st_lo, 3), round(st_hi, 3)],
                "faces": int(len(mask)),
                "vertices": len(mverts),
                "components": mcomp,
                "boundary_loops": mloops,
                "area_mm2": round(marea * 1e6, 1),
                "garment_area_share": round(mgar / max(marea, 1e-12), 4),
                "garment_faces": int(garment[mask].sum()),
                "skin_and_other_faces": int((~garment[mask]).sum()),
                "interleaved": ("the garment and skin faces sit at the "
                                "same radius on one surface, so deleting "
                                "this mask removes both and the rebuild "
                                "MUST reconstruct forearm skin in the "
                                "hole"),
                "share_of_band_faces": round(
                    len(mask) / max(len(bidx), 1), 4),
                "face_index_sha256": hashlib.sha256(
                    np.ascontiguousarray(
                        np.sort(mask).astype(np.int64)).tobytes()
                ).hexdigest(),
                "face_indices": [int(x) for x in np.sort(mask)]},
        }
        if bcomp != REQUIRED_COMPONENTS or bloops != REQUIRED_BOUNDARY_LOOPS:
            rep["refusals"].append(
                "%s: the band is %d component(s) with %d boundary loops; "
                "it must be %d and %d" % (side, bcomp, bloops,
                                          REQUIRED_COMPONENTS,
                                          REQUIRED_BOUNDARY_LOOPS))
        if mcomp != REQUIRED_COMPONENTS or mloops != REQUIRED_BOUNDARY_LOOPS:
            rep["refusals"].append(
                "%s: the ownership mask is %d component(s) with %d "
                "boundary loops; a deletable annulus is %d and %d"
                % (side, mcomp, mloops, REQUIRED_COMPONENTS,
                   REQUIRED_BOUNDARY_LOOPS))
        if not len(mask):
            rep["refusals"].append("%s: the ownership mask is empty" % side)
        rep["sides"][side] = ent

    bm.free()
    rep["verdict"] = "MASK_MEASURED" if not rep["refusals"] else "REFUSED"

    (out_dir / "old-cuff-ownership.json").write_text(
        json.dumps(rep, indent=2) + chr(10), encoding="utf-8",
        newline=chr(10))
    summary = {s: {k: v for k, v in rep["sides"][s]["ownership_mask"].items()
                   if k != "face_indices"}
               for s in rep["sides"]}
    print(json.dumps({"band": {s: rep["sides"][s]["band"]
                               for s in rep["sides"]},
                      "ownership_mask": summary,
                      "refusals": rep["refusals"],
                      "verdict": rep["verdict"]}, indent=2))
    return 0 if not rep["refusals"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
