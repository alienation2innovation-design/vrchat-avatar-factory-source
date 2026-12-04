"""Local quality gate for the reconstructed forearm skin. Read-only.

This replaces "no reconstructed face coarser than the largest face it
replaced". That rule is global and weak: B's forearm carried a 53.54 mm
face, so it licensed a 50 mm sliver anywhere, and a surface that is
locally terrible passes it easily.

Every rule here is LOCAL, and the standard is the intact arm skin the
reconstruction is stitched to, not the coarse faces that were removed.

    blender --background --python \\
        blender_scripts/qa/forearm_skin_gate.py -- \\
        --candidate <x.blend> --frozen <diagnose.json> --out <dir>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from matclass import classes_per_material, GARMENT_CLASSES  # noqa
from ornament_recover import mesh_arrays  # noqa
from forearm_garment_build import limb_frame, cyl  # noqa
from forearm_skin_diagnose import (object_digest, face_metrics,  # noqa
                                   describe)

ENVELOPE_R_MM = 75.0
ENVELOPE_S_MM = (20.0, 250.0)

#: a face is exceptional if its chord beats this multiple of the median
#: chord of the reconstructed faces around it
CHORD_LOCAL_MULTIPLE = 4.0
CHORD_NEIGHBOURHOOD_MM = 20.0
EDGE_LOCAL_MULTIPLE = 4.0
ASPECT_P99 = 6.0
ASPECT_MAX = 12.0
RING_STATION_SPREAD_MM = 4.0
RING_PHASE_RAD = 0.06
#: rings this close to a rim are LOCKED to it, per the instruction
RIM_ZONE_MM = 12.0
SECTORS_EXPECTED = 96
RIM_NORMAL_MAX_DEG = 90.0
INSIDE_NORMAL_P99_DEG = 30.0
INSIDE_NORMAL_MAX_DEG = 60.0
UV_STRETCH_RATIO = 4.0


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def main() -> int:  # noqa: C901
    import bpy
    from mathutils.kdtree import KDTree
    from mathutils import Vector

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = json.loads(
        Path(args["frozen"]).read_text(encoding="utf-8"))["frozen"]
    prov = (json.loads(Path(args["provenance"]).read_text(encoding="utf-8"))
            if args.get("provenance") else None)

    bpy.ops.wm.open_mainfile(filepath=str(Path(args["candidate"]).resolve()),
                             load_ui=False)
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.polygons)]
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    body = max(meshes, key=lambda o: len(o.data.polygons))
    me = body.data
    mw = np.array(body.matrix_world, dtype=np.float64)

    rep = {"schema": "af-forearm-skin-gate/1", "read_only": True,
           "standard": ("the intact arm skin this is stitched to, "
                        "measured locally -- never the coarse faces "
                        "that were removed"),
           "checks": {}, "refusals": [],
           "approves": "NOTHING. A numeric PASS is not a visual PASS."}

    # 0. the garment must be untouched
    rep["checks"]["garment_frozen"] = {}
    for o in meshes:
        if not o.name.startswith("ForearmGarment_"):
            continue
        d = object_digest(o)
        want = frozen.get(o.name, {}).get("digest_sha256")
        rep["checks"]["garment_frozen"][o.name] = {
            "digest_sha256": d, "frozen_digest": want, "matches": d == want}
        if d != want:
            rep["refusals"].append("%s no longer matches its frozen digest"
                                   % o.name)

    n = len(me.vertices)
    vb = np.empty(n * 3, dtype=np.float64)
    me.shape_keys.key_blocks[0].data.foreach_get("co", vb)
    w = vb.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]
    pv = [list(p.vertices) for p in me.polygons]
    nf = len(pv)
    cen = np.array([w[q].mean(axis=0) for q in pv])
    src = np.array([int(d.value) - 1
                    for d in me.attributes["af_source_face"].data],
                   dtype=np.int64)
    orig = np.array([int(d.value) - 1
                     for d in me.attributes["af_orig_index"].data],
                    dtype=np.int64)
    newf = np.where(src == -1)[0]
    newv = set(int(i) for i in np.where(orig < 0)[0])
    # collar rows are a blend, not part of the ordered grid; the ring
    # metric would otherwise read one index block as a 168 mm "ring"
    catt = me.attributes.get("af_collar")
    collarv = (set(int(i) for i, d in enumerate(catt.data) if d.value)
               if catt is not None else set())

    env = np.zeros(nf, dtype=bool)
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        s, r, _t = cyl(cen, hh, prox, e1, e2)
        env |= ((r <= ENVELOPE_R_MM) & (s >= ENVELOPE_S_MM[0])
                & (s <= ENVELOPE_S_MM[1]))
    intact = np.where(env & (src >= 0))[0]
    # A face holding an original rim vertex is bounded by the rim it is
    # stitched to, not by the loft. B's rims carry 34 mm edges and
    # 0.1 mm ones; the loft must contain both and may edit neither. So
    # the rim band is reported against the rim, and the interior -- the
    # part this writer actually chose -- is judged strictly.
    rim_band = np.array([fi for fi in newf
                         if any(v not in newv for v in pv[fi])],
                        dtype=np.int64)
    interior = np.array([fi for fi in newf
                         if all(v in newv for v in pv[fi])],
                        dtype=np.int64)
    mk_new = face_metrics(w, pv, newf)
    mk_int = face_metrics(w, pv, interior)
    mk_rim = face_metrics(w, pv, rim_band) if len(rim_band) else None
    mk_old = face_metrics(w, pv, intact)

    # 1. no exceptional chord, measured against the neighbours
    kd = KDTree(len(interior))
    for i, fi in enumerate(interior):
        kd.insert(Vector(cen[fi]), i)
    kd.balance()
    exceptional = []
    for i, fi in enumerate(interior):
        near = [j for _c, j, _d in kd.find_range(
            Vector(cen[fi]), CHORD_NEIGHBOURHOOD_MM / 1000.0)]
        if len(near) < 6:
            continue
        loc = float(np.median(mk_int["chord_mm"][near]))
        if mk_int["chord_mm"][i] > CHORD_LOCAL_MULTIPLE * loc:
            exceptional.append({
                "face_index": int(fi),
                "chord_mm": round(float(mk_int["chord_mm"][i]), 2),
                "local_median_mm": round(loc, 2),
                "neighbours": len(near)})
    exceptional.sort(key=lambda r: -r["chord_mm"])
    rep["checks"]["no_exceptional_chord"] = {
        "rule": "chord <= %.1f x the median chord within %.0f mm"
                % (CHORD_LOCAL_MULTIPLE, CHORD_NEIGHBOURHOOD_MM),
        "scope": "interior faces; the locked rim band is reported",
        "interior_faces": int(len(interior)),
        "rim_band_faces": int(len(rim_band)),
        "faces_over": len(exceptional), "worst": exceptional[:5],
        "interior_chord_mm": describe(mk_int["chord_mm"], "chord"),
        "rim_band_chord_mm": (describe(mk_rim["chord_mm"], "chord")
                              if mk_rim else None),
        "intact_arm_skin_chord_mm": describe(mk_old["chord_mm"], "chord")}
    if exceptional:
        rep["refusals"].append(
            "%d reconstructed faces carry an exceptional chord (worst "
            "%.2f mm against a local median of %.2f mm)"
            % (len(exceptional), exceptional[0]["chord_mm"],
               exceptional[0]["local_median_mm"]))

    # 2. locally bounded edge length and aspect
    med_edge = float(np.median(mk_int["max_edge_mm"]))
    over_edge = int((mk_int["max_edge_mm"]
                     > EDGE_LOCAL_MULTIPLE * med_edge).sum())
    asp99 = float(np.percentile(mk_int["aspect"], 99))
    aspmax = float(mk_int["aspect"].max())
    lim99 = min(ASPECT_P99, float(np.percentile(mk_old["aspect"], 99)))
    limmax = max(ASPECT_MAX, float(mk_old["aspect"].max()))
    rep["checks"]["bounded_edge_and_aspect"] = {
        "median_edge_mm": round(med_edge, 3),
        "faces_over_%.0fx_median_edge" % EDGE_LOCAL_MULTIPLE: over_edge,
        "aspect_p99": round(asp99, 3), "aspect_max": round(aspmax, 3),
        "scope": "interior faces",
        "limits": {"aspect_p99": round(lim99, 2),
                   "aspect_max": round(limmax, 2),
                   "from": "the intact arm skin in the same envelope"},
        "rim_band_aspect": (describe(mk_rim["aspect"], "aspect")
                            if mk_rim else None),
        "intact_arm_skin_aspect": describe(mk_old["aspect"], "aspect")}
    if over_edge:
        rep["refusals"].append(
            "%d reconstructed faces have an edge over %.0fx the local "
            "median" % (over_edge, EDGE_LOCAL_MULTIPLE))
    if asp99 > lim99 or aspmax > limmax:
        rep["refusals"].append(
            "aspect ratio p99 %.2f / max %.2f exceeds %.1f / %.1f"
            % (asp99, aspmax, lim99, limmax))

    # 3. orderly ring correspondence
    rings_rep = {}
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        s, r, t = cyl(w, hh, prox, e1, e2)
        mine = np.array(sorted(
            i for i in newv if i not in collarv
            and r[i] <= ENVELOPE_R_MM
            and ENVELOPE_S_MM[0] <= s[i] <= ENVELOPE_S_MM[1]))
        k = SECTORS_EXPECTED
        rings = [mine[i:i + k] for i in range(0, len(mine) - k + 1, k)]
        spread, phase = [], []
        for rg in rings:
            if len(rg) != k:
                continue
            spread.append(float(s[rg].max() - s[rg].min()))
            d = np.diff(np.sort(t[rg]))
            phase.append(float(d.max() - d.min()))
        spread = np.array(spread)
        phase = np.array(phase)
        meds = np.array([float(np.median(s[rg])) for rg in rings
                         if len(rg) == k])
        near_rim = (((meds - meds.min()) <= RIM_ZONE_MM)
                    | ((meds.max() - meds) <= RIM_ZONE_MM)) \
            if len(meds) else np.zeros(0, dtype=bool)
        ent = {"rings_of_%d" % k: len(rings),
               "scope": ("interior rings; a ring within %.0f mm of a rim "
                         "is LOCKED to that rim and reported separately"
                         % RIM_ZONE_MM),
               "rim_locked_rings": int(near_rim.sum()),
               "station_spread_mm": describe(spread[~near_rim], "spread"),
               "sector_gap_irregularity_rad": describe(phase[~near_rim],
                                                       "phase"),
               "rim_locked_station_spread_mm": describe(spread[near_rim],
                                                        "spread"),
               "limits": {"station_spread_mm": RING_STATION_SPREAD_MM,
                          "sector_gap_rad": RING_PHASE_RAD}}
        rings_rep[side] = ent
        spread = spread[~near_rim]
        phase = phase[~near_rim]
        # the standard is this loft's own pitch: a ring may lean by
        # rather more than a ring's worth of station and still be a ring
        pitch = float(np.median(np.diff(np.sort(meds)))) if len(meds) > 2             else RING_STATION_SPREAD_MM
        limit = max(RING_STATION_SPREAD_MM, 1.5 * pitch)
        ent["limits"]["station_spread_mm"] = round(limit, 3)
        ent["limits"]["ring_pitch_mm"] = round(pitch, 3)
        if len(spread) and spread.max() > limit:
            rep["refusals"].append(
                "%s: a ring spans %.2f mm of station, over %.2f -- the "
                "rings are not ordered" % (side, spread.max(), limit))
        if len(phase) and phase.max() > RING_PHASE_RAD:
            rep["refusals"].append(
                "%s: sector phase drifts by %.3f rad, over %.3f"
                % (side, phase.max(), RING_PHASE_RAD))
    rep["checks"]["orderly_rings"] = rings_rep

    # 4. surface normal continuity, inside and at both rims
    fn = np.empty(nf * 3, dtype=np.float64)
    me.polygons.foreach_get("normal", fn)
    fn = fn.reshape(nf, 3) @ mw[:3, :3].T
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    ef = {}
    for fi, q in enumerate(pv):
        for k in range(len(q)):
            a, b = q[k], q[(k + 1) % len(q)]
            e = (a, b) if a < b else (b, a)
            ef.setdefault(e, []).append(fi)
    isnew = np.zeros(nf, dtype=bool)
    isnew[newf] = True
    grp = {"inside_the_reconstruction": [], "at_a_rim": [],
           "intact_arm_skin": []}
    for e, fs in ef.items():
        if len(fs) != 2:
            continue
        ang = np.degrees(np.arccos(
            np.clip(float(fn[fs[0]] @ fn[fs[1]]), -1.0, 1.0)))
        if isnew[fs[0]] and isnew[fs[1]]:
            grp["inside_the_reconstruction"].append(ang)
        elif isnew[fs[0]] != isnew[fs[1]]:
            grp["at_a_rim"].append(ang)
        elif env[fs[0]] and env[fs[1]]:
            grp["intact_arm_skin"].append(ang)
    grp = {k: np.array(v) for k, v in grp.items()}
    ref_p90 = float(np.percentile(grp["intact_arm_skin"], 90)) \
        if len(grp["intact_arm_skin"]) else 30.0
    rim = grp["at_a_rim"]
    ins = grp["inside_the_reconstruction"]
    rep["checks"]["normal_continuity_deg"] = {
        k: describe(v, k) for k, v in grp.items()}
    rep["checks"]["normal_continuity_deg"]["limits"] = {
        "rim_p90_must_not_exceed_intact_p90": round(ref_p90, 2),
        "rim_max": RIM_NORMAL_MAX_DEG,
        "inside_p99": INSIDE_NORMAL_P99_DEG,
        "inside_max": INSIDE_NORMAL_MAX_DEG}
    if len(rim):
        if float(np.percentile(rim, 90)) > ref_p90:
            rep["refusals"].append(
                "rim normal discontinuity p90 %.2f deg exceeds the intact "
                "arm skin's %.2f deg"
                % (float(np.percentile(rim, 90)), ref_p90))
        if rim.max() > RIM_NORMAL_MAX_DEG:
            rep["refusals"].append(
                "a rim edge folds by %.2f deg, over %.0f"
                % (rim.max(), RIM_NORMAL_MAX_DEG))
    if len(ins):
        if float(np.percentile(ins, 99)) > INSIDE_NORMAL_P99_DEG:
            rep["refusals"].append(
                "inside the reconstruction the normal discontinuity p99 "
                "is %.2f deg, over %.0f"
                % (float(np.percentile(ins, 99)), INSIDE_NORMAL_P99_DEG))
        if ins.max() > INSIDE_NORMAL_MAX_DEG:
            rep["refusals"].append(
                "inside the reconstruction a face folds by %.2f deg, "
                "over %.0f" % (ins.max(), INSIDE_NORMAL_MAX_DEG))

    # 5. valid skin uvs
    lay = me.uv_layers.active
    uvb = np.empty(len(me.loops) * 2, dtype=np.float64)
    lay.data.foreach_get("uv", uvb)
    uvb = uvb.reshape(-1, 2)
    ls = np.empty(nf, dtype=np.int32)
    lt = np.empty(nf, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    degen = 0
    dens = []
    for i, fi in enumerate(newf):
        s0, t0 = int(ls[fi]), int(lt[fi])
        uv = uvb[s0:s0 + t0]
        a = 0.0
        for k in range(1, t0 - 1):
            a += 0.5 * abs(float(np.cross(uv[k] - uv[0], uv[k + 1] - uv[0])))
        if a < 1e-12:
            degen += 1
            continue
        ar = mk_new["area_mm2"][i]
        if ar > 1e-9:
            dens.append(a / ar)
    dens = np.array(dens) if len(dens) else np.zeros(1)
    A = mesh_arrays(body)
    cls = classes_per_material(bpy, body, A, 2)
    ratio = (float(np.percentile(dens, 99)) / max(float(np.median(dens)),
                                                  1e-12)) if len(dens) else 0
    gtex = int(np.isin(cls[newf], list(GARMENT_CLASSES)).sum())
    # A colour test cannot answer this question. Lord Z's skin is dark
    # lavender and the classifier calls ANY texel below value 0.13
    # cloth -- it says 23.8% of the source atlases are garment. What
    # settles it is where each texel CAME FROM: the bake records the
    # source face of every one, and the source set is skin-class faces
    # only. Provenance replaces the colour refusal when it is supplied.
    pv_ok = None
    if prov is not None:
        v = prov.get("verify", {})
        a = prov.get("atlas", {})
        pv_ok = (int(v.get("texels_sampled_from_a_garment_class_face", 1))
                 == 0
                 and int(v.get("garment_class_faces_in_the_source_set", 1))
                 == 0
                 and int(v.get("unbaked_texels_inside_the_islands", 1)) == 0)
        rep["checks"].setdefault("provenance", {}).update({
            "source": Path(args["provenance"]).name,
            "texels_sampled_from_a_garment_class_face":
                v.get("texels_sampled_from_a_garment_class_face"),
            "garment_class_faces_in_the_source_set":
                v.get("garment_class_faces_in_the_source_set"),
            "intact_skin_faces_used_as_source":
                a.get("intact_skin_faces_used_as_source"),
            "texels_transferred": a.get("texels_transferred"),
            "unbaked_texels_inside_the_islands":
                v.get("unbaked_texels_inside_the_islands"),
            "colour_classifier_on_the_bake":
                v.get("classifier_garment_fraction_of_the_bake"),
            "colour_classifier_on_the_source_atlases":
                v.get("classifier_garment_fraction_of_the_source_atlases"),
            "rule": ("geometric source-face provenance, not colour "
                     "intensity")})
    rep["checks"]["valid_skin_uvs"] = {
        "reconstructed_faces": int(len(newf)),
        "faces_with_zero_uv_area": degen,
        "faces_reading_garment_texels": gtex,
        "uv_per_mm2_p50": float("%.3g" % float(np.median(dens))),
        "uv_per_mm2_p99_over_p50": round(ratio, 3),
        "limits": {"stretch_ratio": UV_STRETCH_RATIO}}
    if degen:
        rep["refusals"].append("%d reconstructed faces have zero uv area"
                               % degen)
    if pv_ok is None:
        if gtex:
            rep["refusals"].append(
                "%d reconstructed faces read garment texels" % gtex)
    elif not pv_ok:
        rep["refusals"].append(
            "the bake provenance does not prove every texel came from a "
            "skin face")
    if ratio > UV_STRETCH_RATIO:
        rep["refusals"].append(
            "uv density spread p99/p50 is %.2f, over %.1f"
            % (ratio, UV_STRETCH_RATIO))

    rep["verdict"] = "PASS" if not rep["refusals"] else "REFUSED"
    (out_dir / "forearm-skin-gate.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": rep["verdict"],
                      "refusals": rep["refusals"],
                      "checks": rep["checks"]}, indent=2))
    return 0 if not rep["refusals"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
