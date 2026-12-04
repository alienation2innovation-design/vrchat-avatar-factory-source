"""READ-ONLY: is everything OUTSIDE a scoped correction unchanged against
its baseline?

A scoped correction (replay-r1-assembly: forearms from the cuff's proximal
border to the hands) may change only what its scope names. This proves the
rest, index-free, because a rebuilt region renumbers vertices:

  * BODY VERTICES OUTSIDE SCOPE: every baseline vertex outside the scoped
    capsules must exist in the candidate at EXACTLY the same world position
    (hash of the rounded-to-1e-7 m coordinate; a 0.0 tolerance by default).
    Counted per region, with the worst offenders listed.
  * THEIR WEIGHTS: for each matched vertex, every vertex-group weight equal
    (max absolute difference reported, per group).
  * THEIR SHAPE KEYS: the same per-key delta at matched vertices.
  * EVERY OTHER MESH OBJECT: coordinates, face count, material names and UV
    hash identical.

A scope is a capsule per side along a bone pair: stations from
`from_mm` (measured from the proximal bone head toward the distal bone head)
onward, radius `radius_mm` from that axis, extended past the distal head by
`beyond_mm` (the hand). Scopes come from the caller, with their provenance.

    blender -b --factory-startup --python blender_scripts/qa/scope_preservation.py -- \\
        --baseline <a.blend> --candidate <b.blend> --mesh Beeruz_Body --out <report.json> \\
        --scope "LeftLowerArm,LeftHand,from=8.0,radius=95,beyond=260" \\
        --scope "RightLowerArm,RightHand,from=7.5,radius=95,beyond=260" \\
        [--ignore-objects LeftForearmCuff,RightForearmCuff] \
        [--allow-split "LeftUpperArm+ZLeftUpperArmTwist;..."]

Exit 0 always (it measures); the report's `verdict` is PRESERVED or CHANGED.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out, scopes = {}, []
    i = 0
    while i < len(argv):
        k = argv[i].lstrip("-").replace("-", "_")
        v = argv[i + 1] if i + 1 < len(argv) else ""
        if k == "scope":
            scopes.extend(x for x in v.split(";") if x)
        else:
            out[k] = v
        i += 2
    out["scope"] = scopes
    return out


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load(bpy, path, mesh_name):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    arm = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    out = {"bones": {}, "objects": {}}
    if arm is not None:
        M = np.array(arm.matrix_world)
        for b in arm.data.bones:
            out["bones"][b.name] = (np.array(b.head_local) @ M[:3, :3].T + M[:3, 3],
                                    np.array(b.tail_local) @ M[:3, :3].T + M[:3, 3])
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        me = ob.data
        Mw = np.array(ob.matrix_world)
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        W = co.reshape(-1, 3) @ Mw[:3, :3].T + Mw[:3, 3]
        rec = {"W": W, "faces": len(me.polygons),
               "materials": [m.name if m else None for m in me.materials]}
        if me.uv_layers.active is not None:
            uv = np.empty(len(me.loops) * 2)
            me.uv_layers.active.data.foreach_get("uv", uv)
            rec["uv_sha"] = hashlib.sha256(np.round(uv, 7).tobytes()).hexdigest()
        if ob.name == mesh_name:
            groups = [g.name for g in ob.vertex_groups]
            Wt = np.zeros((len(me.vertices), len(groups)), dtype=np.float32)
            for v in me.vertices:
                for g in v.groups:
                    if g.group < len(groups):
                        Wt[v.index, g.group] = g.weight
            rec["groups"], rec["weights"] = groups, Wt
            keys = {}
            if me.shape_keys:
                basis = None
                for kb in me.shape_keys.key_blocks:
                    kc = np.empty(len(me.vertices) * 3)
                    kb.data.foreach_get("co", kc)
                    kc = kc.reshape(-1, 3)
                    if basis is None:
                        basis = kc
                    keys[kb.name] = kc - basis
            rec["keys"] = keys
        out["objects"][ob.name] = rec
    return out


def _key(W, q=1e-7):
    return [tuple(x) for x in np.round(W / q).astype(np.int64)]


def main() -> int:
    import bpy
    a = _args()
    mesh = a.get("mesh") or "Beeruz_Body"
    ignore = set(x for x in (a.get("ignore_objects") or "").split(",") if x)
    base_p, cand_p = Path(a["baseline"]).resolve(), Path(a["candidate"]).resolve()
    B = _load(bpy, base_p, mesh)
    C = _load(bpy, cand_p, mesh)
    rep = {"schema": "af-scope-preservation/1",
           "baseline": {"path": base_p.as_posix(), "sha256": _sha(base_p)},
           "candidate": {"path": cand_p.as_posix(), "sha256": _sha(cand_p)},
           "mesh": mesh, "scopes": [], "objects": {}}
    Wb = B["objects"][mesh]["W"]
    Wc_all = C["objects"][mesh]["W"]
    in_scope = np.zeros(len(Wb), dtype=bool)
    cand_in_scope = np.zeros(len(Wc_all), dtype=bool)
    for spec in a["scope"]:
        parts = spec.split(",")
        prox, dist = parts[0], parts[1]
        kv = dict(p.split("=") for p in parts[2:])
        f, rad, beyond = float(kv["from"]), float(kv["radius"]), float(kv["beyond"])
        ph, dh = B["bones"][prox][0], B["bones"][dist][0]
        ax = (dh - ph) / np.linalg.norm(dh - ph)
        L = float(np.linalg.norm(dh - ph)) * 1000
        rel = Wb - ph
        st = rel @ ax * 1000
        r = np.linalg.norm(rel - np.outer(rel @ ax, ax), axis=1) * 1000
        sel = (st >= f) & (st <= L + beyond) & (r <= rad)
        in_scope |= sel
        relc = Wc_all - ph                      # the SAME (baseline) capsule on the candidate
        stc = relc @ ax * 1000
        rc = np.linalg.norm(relc - np.outer(relc @ ax, ax), axis=1) * 1000
        cand_in_scope |= (stc >= f) & (stc <= L + beyond) & (rc <= rad)
        rep["scopes"].append({"spec": spec, "baseline_vertices_in_scope": int(sel.sum())})
    outside = ~in_scope
    cand_W = C["objects"][mesh]["W"]
    cand_index = {k: i for i, k in enumerate(_key(cand_W))}
    kb = _key(Wb[outside])
    idx_out = np.flatnonzero(outside)
    matched = [(int(i), cand_index.get(k)) for i, k in zip(idx_out, kb)]
    missing = [i for i, j in matched if j is None]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from factory.limbs import proofs as PR
    both = PR.outside_scope_diff(Wb, in_scope, Wc_all, cand_in_scope)
    rep["body"] = {"baseline_vertices": int(len(Wb)), "outside_scope": int(outside.sum()),
                   "outside_scope_moved_or_missing": len(missing),
                   "outside_scope_added": len(both["added"]),
                   "added_examples_m": [Wc_all[i].round(6).tolist() for i in both["added"][:10]],
                   "directions": "baseline->candidate (moved or missing) AND candidate->baseline (added), "
                                 "one scope: the baseline's capsule applied to both",
                   "tolerance": "exact to 1e-7 m (rounded-coordinate hash)"}
    if missing:
        rep["body"]["worst_examples_m"] = [Wb[i].round(6).tolist() for i in missing[:10]]
        # where they are, and how far they went
        from mathutils.kdtree import KDTree
        kd = KDTree(len(cand_W))
        for i, p in enumerate(cand_W):
            kd.insert(p, i)
        kd.balance()
        dists = np.array([kd.find(Wb[i])[2] for i in missing]) * 1000
        rep["body"]["missing_nearest_candidate_mm"] = {
            "p50": round(float(np.median(dists)), 5), "max": round(float(dists.max()), 5),
            "under_0.001mm": int((dists < 0.001).sum())}
        gb = B["objects"][mesh]["groups"]
        wb = B["objects"][mesh]["weights"]
        dom = {}
        for i in missing:
            g = gb[int(np.argmax(wb[i]))] if wb[i].max() > 0 else "none"
            dom[g] = dom.get(g, 0) + 1
        rep["body"]["missing_by_dominant_group"] = dict(sorted(dom.items(), key=lambda kv: -kv[1]))
    pairs = [(i, j) for i, j in matched if j is not None]
    if pairs:
        bi = np.array([p[0] for p in pairs])
        ci = np.array([p[1] for p in pairs])
        gb, gc = B["objects"][mesh]["groups"], C["objects"][mesh]["groups"]
        wb, wc = B["objects"][mesh]["weights"], C["objects"][mesh]["weights"]
        worst = {}
        for g in sorted(set(gb) | set(gc)):
            xb = wb[bi, gb.index(g)] if g in gb else np.zeros(len(bi))
            xc = wc[ci, gc.index(g)] if g in gc else np.zeros(len(ci))
            d = float(np.abs(xb - xc).max()) if len(bi) else 0.0
            if d > 1e-6:
                worst[g] = round(d, 6)
        # A DECLARED SPLIT (`--allow-split "A+B;C+D"`) may redistribute weight
        # between its two groups outside the capsules -- a twist helper takes
        # its bone's share wherever that bone had weight, torso blend
        # included -- but only if each pair's per-vertex SUM is unchanged
        # (1e-6); every group outside a declared pair must still be identical.
        splits = {}
        for spec in [x for x in (a.get("allow_split") or "").split(";") if x]:
            ga, gbn = spec.split("+")
            col = lambda W, G, g: W[:, G.index(g)] if g in G else np.zeros(W.shape[0])   # noqa: E731
            sb = col(wb, gb, ga)[bi] + col(wb, gb, gbn)[bi]
            sc = col(wc, gc, ga)[ci] + col(wc, gc, gbn)[ci]
            drift = float(np.abs(sb - sc).max()) if len(bi) else 0.0
            moved = int((np.abs(col(wb, gb, ga)[bi] - col(wc, gc, ga)[ci]) > 1e-6).sum())
            splits[spec] = {"sum_drift_max": round(drift, 9), "vertices_redistributed": moved,
                            "ok": drift <= 1e-6}
            if drift <= 1e-6:
                worst.pop(ga, None)
                worst.pop(gbn, None)
        if splits:
            rep["body"]["declared_splits_outside_scope"] = splits
        rep["body"]["weights_changed_outside_scope"] = worst
        kbk, kck = B["objects"][mesh]["keys"], C["objects"][mesh]["keys"]
        kd = {}
        for k in sorted(set(kbk) | set(kck)):
            if k not in kbk or k not in kck:
                kd[k] = "missing in " + ("candidate" if k not in kck else "baseline")
                continue
            d = float(np.abs(kbk[k][bi] - kck[k][ci]).max()) * 1000
            if d > 1e-4:
                kd[k] = round(d, 5)
        rep["body"]["shape_key_deltas_changed_outside_scope_mm"] = kd
    for name, ob in B["objects"].items():
        if name == mesh or name in ignore:
            continue
        c = C["objects"].get(name)
        if c is None:
            rep["objects"][name] = "MISSING in candidate"
            continue
        same = (ob["W"].shape == c["W"].shape and np.array_equal(ob["W"], c["W"])
                and ob["faces"] == c["faces"] and ob["materials"] == c["materials"]
                and ob.get("uv_sha") == c.get("uv_sha"))
        rep["objects"][name] = "IDENTICAL" if same else "CHANGED"
    rep["objects_added_in_candidate"] = sorted(set(C["objects"]) - set(B["objects"]))
    changed = (rep["body"]["outside_scope_moved_or_missing"] > 0
               or rep["body"]["outside_scope_added"] > 0
               or rep["body"].get("weights_changed_outside_scope")
               or rep["body"].get("shape_key_deltas_changed_outside_scope_mm")
               or any(v != "IDENTICAL" for v in rep["objects"].values()))
    rep["verdict"] = "CHANGED" if changed else "PRESERVED"
    out = Path(a["out"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("verdict", "body", "objects", "objects_added_in_candidate", "scopes")},
                     indent=1)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
