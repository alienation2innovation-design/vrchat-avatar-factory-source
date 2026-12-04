"""Count how many LAYERS of a feature a ray leaving the limb axis crosses.

THE INSTRUMENT THAT WAS MISSING. Lord Z's cuff was duplicated four times
and every check that should have caught it looked at the wrong thing:

* `cuff_refit_board.py` counted objects NAMED `ArmCuff` (two) and
  full-figure meshes (one) and reported
  `one_body_one_cuff_per_side: true`. A cuff fused into `Beeruz_Body`
  owns no object, so a name census cannot see it at all.
* the collision survey counted triangle crossings and found ZERO, on
  both sides, in all five poses -- because the refit had deliberately
  expanded the new cuff until it ENCLOSED the old one. Collision-freedom
  was the achievement that hid the duplicate.

So this counts neither names nor collisions. It marches a ray outward
from the limb axis at each (station, sector) sample, through EVERY mesh
in the scene including the body, and counts how many separate layers of
garment it passes through. Two is wrong however clean the numbers are.

WHAT A "LAYER" IS. Two consecutive hits are the same layer only when
they belong to the SAME OBJECT and are within `LAYER_GAP_MM` of each
other. Both halves are load-bearing and each was learnt from a wrong
answer:

* the gap alone is not enough. Measured on the rejected candidate with a
  5 mm gap and no ownership test, the body's fused cuff merged with the
  new cuff's INNER WALL at 579 of 1152 samples and the census reported
  the duplicate at only 141 -- because the refit had seated the new cuff
  0.8 mm off the arm, so no threshold above 0.8 mm can separate them.
  An ownership change always ends a layer.
* the owner alone is not enough either. A closed cuff shell gives an
  outer-wall and an inner-wall hit 2 mm apart on one object and is ONE
  garment, and one named object carrying two genuinely separate visible
  layers is the fourth failure mode Gary named. The gap test inside a
  single owner is what sees both.

READ FROM THE BASIS KEY, not `mesh.vertices`. On `Beeruz_Body` Basis is
authoritative and `mesh.vertices` is stale by up to 3.042 mm. The
evaluated mesh is used where a modifier stack matters.

HIDDEN GEOMETRY IS COUNTED SEPARATELY, not ignored. `visible_instances`
excludes `hide_render` objects because Gary's rules are about what is
visible; `instances_including_hidden` includes them, because the
four-arm incident was two full master instances sitting in the file
behind `hide_render = True` until a deny-list-by-prefix subject
selection un-hid them.

Read-only: opens a candidate, measures, writes one JSON. No geometry,
no candidate blend, no texture is written.

    blender --background --python blender_scripts/qa/feature_layer_census.py -- \\
        --candidate <blend> --out <dir> [--features arm_cuff]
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

#: Garment classes. A feature layer must be one of these.
GARMENT_CLASSES = (MAT_CLASS_ID["cloth_green"], MAT_CLASS_ID["cloth_dark"],
                   MAT_CLASS_ID["gold"])

RINGS = 24
SECTORS = 48
RAY_REACH_MM = 160.0

#: Two hits closer than this are the same layer. The authored cuff shell
#: is 2.0 mm thick and the fused cuff sits on the body surface, so a
#: value between the shell thickness and the standoff separates them.
LAYER_GAP_MM = 5.0

#: Station margin around the source object's own span.
WINDOW_MARGIN_MM = 4.0

#: A layer ordinal counts as an instance only if it appears in at least
#: this share of the samples. One stray sample is not an instance, and
#: the histogram is reported so the choice is auditable rather than
#: asserted.
INSTANCE_MIN_SHARE = 0.05

#: Lord Z's axis-based features. Each names the two bones whose heads
#: define the axis (station 0 at the first, increasing toward the
#: second) and the object-name fragment whose own span sets the station
#: window. A feature with no separate object needs `--window`.
FEATURES = {
    "arm_cuff": {
        "sides": ("Left", "Right"),
        "bones": ("{side}Hand", "{side}LowerArm"),
        "window_from": "ArmCuff_{side}",
        "describe": "the wrist cuff garment",
    },
    "arm_band": {
        "sides": ("Left", "Right"),
        "bones": ("{side}Hand", "{side}LowerArm"),
        "window_from": "ArmBand_{side}",
        "describe": "the forearm armband garment",
    },
    "ankle_band": {
        "sides": ("Left", "Right"),
        "bones": ("{side}Foot", "{side}LowerLeg"),
        "window_from": "AnkleBand_{side}",
        "describe": "the ankle band garment",
    },
}


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def basis_or_verts(ob):
    """World coordinates from the Basis key when there is one.

    On `Beeruz_Body` Basis is authoritative and `mesh.vertices` diverges
    from it by up to 3.042 mm, which is more than the clearance every
    cuff decision was made on.
    """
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


def main() -> int:
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cand = Path(args["candidate"]).resolve()
    want = [f for f in (args.get("features") or "arm_cuff").split(",") if f]

    rep = {"schema": "af-feature-layer-census/1",
           "read_only": True,
           "counts_fused_as_an_instance": True,
           "counting_rule": (
               "layers of garment crossed by a ray leaving the limb axis; "
               "neither object names nor triangle collisions. A feature "
               "fused into the receiving object is a layer owned by it"),
           "candidate": {
               "blend": cand.name,
               "sha256": hashlib.sha256(cand.read_bytes()).hexdigest()},
           "layer_gap_mm": LAYER_GAP_MM,
           "samples_per_side": RINGS * SECTORS,
           "instance_min_share": INSTANCE_MIN_SHARE,
           "features": {}, "notes": [], "approves": "NOTHING."}

    bpy.ops.wm.open_mainfile(filepath=str(cand), load_ui=False)
    bpy.context.view_layer.update()
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        raise SystemExit("REFUSED: the candidate carries no armature, so "
                         "no limb axis can be derived")
    arm = arms[0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.polygons)]
    body_name = args.get("body") or max(
        meshes, key=lambda o: len(o.data.polygons)).name
    rep["receiving_object"] = body_name
    rep["receiving_object_source"] = (
        "--body" if args.get("body") else
        "the largest mesh in the candidate, named so the contract can "
        "match it rather than inferring it again")

    # ---- per-object geometry, classes and a BVH ------------------------
    dep = bpy.context.evaluated_depsgraph_get()
    objs = {}
    for ob in meshes:
        A = mesh_arrays(ob)
        cls = classes_smoothed(bpy, ob, A, 2)
        w = basis_or_verts(ob)
        tri, idx = [], []
        pv = [list(p.vertices) for p in ob.data.polygons]
        for fi, vs in enumerate(pv):
            for k in range(1, len(vs) - 1):
                tri.append((vs[0], vs[k], vs[k + 1]))
                idx.append(fi)
        objs[ob.name] = {
            "object": ob,
            "bvh": BVHTree.FromPolygons([tuple(q) for q in w], tri,
                                        all_triangles=True),
            "tri_face": idx,
            "classes": cls,
            "faces": len(pv),
            "hidden": bool(ob.hide_render),
            "classified": cls is not None,
        }
        if cls is None:
            rep["notes"].append(
                "%s has no texture or UV layer, so its faces cannot be "
                "classified; its hits are counted as UNCLASSIFIED and "
                "never as garment" % ob.name)

    def frame(side, bones):
        a = np.array(arm.data.bones[bones[0].format(side=side)].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        b = np.array(arm.data.bones[bones[1].format(side=side)].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        ax = (a - b) / np.linalg.norm(a - b)
        prox = -ax
        ref = np.array([0.0, 0.0, 1.0])
        e1 = ref - prox * float(ref @ prox)
        e1 /= np.linalg.norm(e1)
        return a, prox, e1, np.cross(prox, e1)

    for fname in want:
        spec = FEATURES.get(fname)
        if spec is None:
            raise SystemExit("REFUSED: unknown feature %r; known: %s"
                             % (fname, sorted(FEATURES)))
        rep["features"][fname] = {}
        for side in spec["sides"]:
            try:
                jc, prox, e1, e2 = frame(side, spec["bones"])
            except KeyError as exc:
                rep["features"][fname][side] = {
                    "unmeasured": "missing bone %s" % exc}
                continue

            # ---- the station window ---------------------------------
            frag = spec["window_from"].format(side=side)
            src = [n for n in objs if frag in n]
            if args.get("window"):
                lo, hi = [float(x) for x in args["window"].split(":")]
                window_from = "explicit --window"
            elif src:
                st = cyl(basis_or_verts(objs[src[0]]["object"]),
                         jc, prox, e1, e2)[0]
                lo = float(st.min()) - WINDOW_MARGIN_MM
                hi = float(st.max()) + WINDOW_MARGIN_MM
                window_from = src[0]
            else:
                rep["features"][fname][side] = {
                    "unmeasured": (
                        "no object matching %r and no --window, so the "
                        "station window is undeclared. A feature that "
                        "exists only fused into the body needs its window "
                        "given explicitly" % frag)}
                continue

            stations = np.linspace(lo, hi, RINGS)
            thetas = np.linspace(0.0, 2.0 * np.pi, SECTORS, endpoint=False)
            hist_vis, hist_all = {}, {}
            layer_owners = {}
            stacked_vis = 0
            samples = 0
            for st_mm in stations:
                A0 = jc + prox * (st_mm / 1000.0)
                for th in thetas:
                    d = e1 * np.cos(th) + e2 * np.sin(th)
                    hits = []
                    for name, rec in objs.items():
                        o = A0.copy()
                        for _step in range(12):
                            loc, _n, ti, _dd = rec["bvh"].ray_cast(
                                Vector(o), Vector(d),
                                RAY_REACH_MM / 1000.0)
                            if loc is None or ti is None:
                                break
                            p = np.array(loc)
                            fi = rec["tri_face"][ti]
                            cls = rec["classes"]
                            garment = bool(
                                cls is not None
                                and int(cls[fi]) in GARMENT_CLASSES)
                            hits.append({
                                "owner": name,
                                "radius_mm": float(
                                    np.linalg.norm(p - A0)) * 1000.0,
                                "garment": garment,
                                "hidden": rec["hidden"]})
                            o = p + d * 1e-4
                    # garment hits only, sorted outward, merged by gap
                    g = sorted([h for h in hits if h["garment"]],
                               key=lambda h: h["radius_mm"])
                    layers = []
                    for h in g:
                        same = (layers
                                and h["owner"] == layers[-1]["owner"]
                                and (h["radius_mm"]
                                     - layers[-1]["outer_mm"]
                                     <= LAYER_GAP_MM))
                        if same:
                            layers[-1]["outer_mm"] = h["radius_mm"]
                            layers[-1]["hits"] += 1
                        else:
                            layers.append({"inner_mm": h["radius_mm"],
                                           "outer_mm": h["radius_mm"],
                                           "owner": h["owner"],
                                           "hits": 1,
                                           "hidden": h["hidden"]})
                    vis = [ly for ly in layers if not ly["hidden"]]
                    samples += 1
                    hist_all[len(layers)] = hist_all.get(len(layers), 0) + 1
                    hist_vis[len(vis)] = hist_vis.get(len(vis), 0) + 1
                    if len(vis) >= 2:
                        stacked_vis += 1
                    # INSTANCES ARE KEYED BY OWNER, not by how far out
                    # the layer happened to be. Keyed by ordinal, the
                    # Left cuff's innermost layer was the body's fused
                    # cuff at 474 samples and the new cuff at 553, and
                    # the modal label read "Beeruz_ArmCuff_Left" -- the
                    # fused instance disappeared into a summary, which is
                    # the whole failure being fixed here.
                    per_owner = {}
                    for ly in vis:
                        k = per_owner.get(ly["owner"], 0)
                        per_owner[ly["owner"]] = k + 1
                        key = (ly["owner"], k)
                        ent = layer_owners.setdefault(
                            key, {"samples": 0, "radius_mm": [],
                                  "ordinals": {}})
                        ent["samples"] += 1
                        ent["radius_mm"].append(ly["inner_mm"])
                        ordinal = vis.index(ly)
                        ent["ordinals"][ordinal] =                             ent["ordinals"].get(ordinal, 0) + 1

            floor = max(1, int(round(samples * INSTANCE_MIN_SHARE)))
            instances, below = [], []
            for key in sorted(layer_owners, key=lambda t: (t[0], t[1])):
                owner, k = key
                ent = layer_owners[key]
                rr = np.array(ent["radius_mm"])
                row = {
                    "owner": owner,
                    "layer_index_within_owner": k,
                    "fused": bool(owner == body_name),
                    "samples": ent["samples"],
                    "share_of_samples": round(ent["samples"] / max(samples, 1),
                                              4),
                    "ordinals_from_inside": {str(o): n for o, n
                                             in sorted(ent["ordinals"].items())},
                    "radius_mm": {
                        "p5": round(float(np.percentile(rr, 5)), 2),
                        "p50": round(float(np.percentile(rr, 50)), 2),
                        "p95": round(float(np.percentile(rr, 95)), 2)}}
                (instances if ent["samples"] >= floor else below).append(row)

            rep["features"][fname][side] = {
                "describe": spec["describe"],
                "station_window_mm": [round(lo, 3), round(hi, 3)],
                "station_window_from": window_from,
                "samples": samples,
                "visible_layer_histogram": {str(k): v for k, v
                                            in sorted(hist_vis.items())},
                "layer_histogram_including_hidden": {
                    str(k): v for k, v in sorted(hist_all.items())},
                "stacked_samples": stacked_vis,
                "visible_instances": len(instances),
                "instances_including_hidden": max(hist_all) if hist_all
                                              else 0,
                "instance_sample_floor": floor,
                "instances": instances,
                "below_instance_floor": below}

    (out_dir / "feature-layer-census.json").write_text(
        json.dumps(rep, indent=2) + chr(10), encoding="utf-8",
        newline=chr(10))
    print(json.dumps({"candidate": rep["candidate"],
                      "features": rep["features"],
                      "notes": rep["notes"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
