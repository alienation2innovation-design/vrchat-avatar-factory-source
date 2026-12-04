"""What each driven blend shape DOES on the imported renderers (numpy only): reads a PoseDump dump whose poses each drive one shape at 100 and reports, against the rest pose, which vertices of which renderer moved, how far, and -- for a
toggle -- whether the ITEM really disappears.

    python -m tools.phase.shape_function_check <dump dir> <out.json> [<body renderer>]

Pose names carry the meaning: `tog_<toggle shape>`, `vis_<viseme shape>`, `shape_<any other shape>` (Blink, Blink_L, LookUp...); `spec_poses()` builds that spec from a shape list.

WHY (lord-z, 2026-11-05): the `toggle` and `rig_movement` obligations had no instrument.  A configured enum, an available shape name or a successful build does not prove function; a baked vertex does.  What this measures and what it
does not: the shape's geometric effect on the exact prefab's own SkinnedMeshRenderers in the Editor.  It does not exercise the FX controller (the controller simulation and the FX build's own verify lines do), the VRChat client's
viseme driver, blinking, eye look or the expression menu -- those stay runtime items.

THE ITEM IS NOT "WHAT THE SHAPE MOVED".  Two earlier versions of the toggle verdict, both the same day, both wrong:
  1. "every moved vertex within 1 mm of ONE point" -- failed nine working toggles (a two-part item collapses to two points; the collar shrinks into the neck);
  2. "nothing the shape moved is left exposed" -- a FALSE PASS, reproduced by Codex on this module's own fixture: collapse one cuff of a pair and leave the other untouched, and the untouched one (100 cm2 in plain view) was never
     looked at, because the geometry under test was selected by the displacement under test.
The expected item is therefore established from the WHOLE delivery mesh, independently of the one shape being judged:
  * every vertex of the delivery renderer(s) must be OWNED by a toggle (moved by its shape).  Geometry no toggle owns is not ignored: each unowned connected cluster is attributed to the item it MIRRORS (the missing half of a
    pair: same size, mirrored position across the avatar's sagittal plane), else to the item it ADJOINS (shares a triangle with), else to the NEAREST item -- and it then counts as that item's geometry;
  * a toggle the caller declares PAIRED (its contract lists left and right pieces) must own geometry on both sides of that plane;
  * the item (owned + attributed vertices) is HIDDEN at full weight when the triangles touching it that still have a vertex outside the body keep at most `visible_cm2` of area.  A vertex another toggle owns, or an unmoved one,
    counts as outside unless it is itself beneath the skin.  Beneath the skin is a signed distance to the body's closed proxy when the imported body welds to a closed surface, otherwise the generalized winding number of its
    triangles (> 0.9); the output names which.
The partition of the delivery mesh (owned once / by several toggles / by none) is reported at the top level, pass or fail.  Limits of this determination, stated: ownership by the OTHER toggles and the mirror/adjacency rule are
geometric; which named piece a component is (wrist_left vs armband_left) is not established here -- a per-piece geometry record would be needed for that and the last one predates the rebuilt parts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

MOVED_MM = 0.1


def spec_poses(toggles=(), visemes=(), others=()):
    poses = [{"name": "rest", "muscles": {}}]
    for prefix, names in (("tog_", toggles), ("vis_", visemes), ("shape_", others)):
        for n in names:
            poses.append({"name": prefix + n, "muscles": {}, "shapes": {n: 100.0}})
    return poses


def _area(P, T):
    return 0.5 * np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1) if len(T) else np.zeros(0)


def _weld(P):
    """Unity splits vertices at UV seams and hard edges: connectivity is read on positions welded at 0.01 mm."""
    _u, first, inv = np.unique(np.round(P / 1e-5).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return inv.ravel(), first


def _clusters(mask, tris, wid):
    """Connected clusters of the vertices in `mask` (through triangle edges whose both ends are in the mask; welded positions are one vertex).  Returns a list of index arrays (unwelded vertex indices)."""
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    par = {}

    def find(a):
        while par.setdefault(a, a) != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for v in idx:
        find(int(wid[v]))
    for t in tris[mask[tris].any(axis=1)]:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            if mask[a] and mask[b]:
                ra, rb = find(int(wid[a])), find(int(wid[b]))
                if ra != rb:
                    par[ra] = rb
    groups = {}
    for v in idx:
        groups.setdefault(find(int(wid[v])), []).append(int(v))
    return [np.array(g) for g in groups.values()]


def _inside_fn(body_rest, body_tris):
    """(callable(points) -> bool array beneath the skin, info)."""
    from tools.phase import surface_clearance as SC  # noqa: PLC0415
    wid, first = _weld(body_rest)
    wt = wid[body_tris]
    wt = wt[(wt[:, 0] != wt[:, 1]) & (wt[:, 1] != wt[:, 2]) & (wt[:, 0] != wt[:, 2])]
    PV, PF, prep = SC.closed_proxy(body_rest[first], wt, max_hole_mm=60.0)
    info = {"welded_vertices": int(len(first)), "closed_proxy_valid": bool(prep["valid"]), "reason": prep.get("reason")}
    if prep["valid"]:
        info["inside_test"] = "signed distance to the closed proxy (more than 0.5 mm inside)"

        def inside(P):
            m = SC.signed_clearance(PV, PF, P)
            return np.asarray(m["valid"], bool) & (np.asarray(m["distance"]) * np.asarray(m["sign"]) * 1000.0 < -0.5)
        return inside, info
    orient = 1.0 if SC.signed_volume(body_rest, body_tris) >= 0 else -1.0
    info["inside_test"] = "generalized winding number of the imported body triangles > 0.9 (the welded surface is not a closed manifold, so no signed distance is claimed)"
    return (lambda P: SC.winding_number(body_rest, body_tris, P) * orient > 0.9), info


def measure(dump, body=None, visible_cm2=1.0, delivery=None, paired=()):
    """`body`: the skin renderer (inside test).  `delivery`: the renderer names whose every vertex must be owned by a toggle (default: every renderer a toggle moves).  `paired`: toggle SHAPE names that must own geometry on both
    sides of the avatar's sagittal plane."""
    D = Path(dump)
    meta = json.loads((D / "meta.json").read_text(encoding="utf-8"))
    R = meta["renderers"]
    names = [r["name"] for r in R]
    offs = np.cumsum([0] + [r["vertices"] for r in R])
    tris = [np.concatenate([np.fromfile(D / ("tris_%d_%d.bin" % (i, sm)), dtype=np.int32).reshape(-1, 3) for sm in range(len(r["submeshes"]))]) for i, r in enumerate(R)]
    load = lambda n: np.fromfile(D / ("pose_%s.bin" % n), dtype=np.float32).reshape(-1, 3).astype(np.float64)
    rest = load("rest")
    applied = meta.get("shapes_applied") or {}
    out = {"schema": "af-shape-function-check/2", "dump": str(D).replace("\\", "/"), "renderers": names, "moved_threshold_mm": MOVED_MM, "visible_cm2": visible_cm2, "shapes": {}}
    inside, mirror_x = None, None
    if body and body in names:
        bi = names.index(body)
        inside, out["body_proxy"] = _inside_fn(rest[offs[bi]:offs[bi + 1]], tris[bi])
        out["body_proxy"]["renderer"] = body
        mirror_x = float((rest[offs[bi]:offs[bi + 1], 0].min() + rest[offs[bi]:offs[bi + 1], 0].max()) / 2.0)
    else:
        out["body_proxy"] = None
    poses = {p["name"]: load(p["name"]) for p in meta["poses"] if p["name"] != "rest"}
    disp = {n: np.linalg.norm(P - rest, axis=1) * 1000.0 for n, P in poses.items()}
    kind_of = lambda n: {"tog": "toggle", "vis": "viseme", "sha": "shape"}.get(n[:3], "shape")
    togs = [n for n in poses if kind_of(n) == "toggle"]
    moved = {n: disp[n] > MOVED_MM for n in poses}

    # ---- the delivery mesh as a whole: who owns what (independent of any ONE shape)
    deliv = [i for i, r in enumerate(R) if (delivery is not None and r["name"] in delivery) or (delivery is None and r["name"] != body and any(moved[n][offs[i]:offs[i + 1]].any() for n in togs))]
    attributed = {n: {} for n in togs}                      # toggle -> renderer index -> list of (vertex indices (renderer-local), reason)
    out["delivery_partition"] = {}
    for i in deliv:
        seg = slice(offs[i], offs[i + 1])
        Rr = rest[seg]
        wid, _first = _weld(Rr)
        own = np.zeros(offs[i + 1] - offs[i], int)
        for n in togs:
            own += moved[n][seg]
        unowned = own == 0
        part = {"vertices": int(len(own)), "owned_by_one_toggle": int((own == 1).sum()), "owned_by_several_toggles": int((own > 1).sum()), "owned_by_no_toggle": int(unowned.sum()), "unowned_clusters": []}
        if unowned.any() and togs:
            mx = mirror_x if mirror_x is not None else float((Rr[:, 0].min() + Rr[:, 0].max()) / 2.0)
            mcl = {n: [(c, Rr[c].mean(axis=0), float(np.linalg.norm(Rr[c].max(axis=0) - Rr[c].min(axis=0))), len(np.unique(wid[c]))) for c in _clusters(moved[n][seg], tris[i], wid)] for n in togs}
            for C in _clusters(unowned, tris[i], wid):
                cc, csz = Rr[C].mean(axis=0), len(np.unique(wid[C]))
                mir = np.array([2 * mx - cc[0], cc[1], cc[2]])
                best = None
                for n in togs:                              # 1. the missing half of a pair
                    for _c, kc, kd, ksz in mcl[n]:
                        if 0.8 <= csz / max(ksz, 1) <= 1.25 and np.linalg.norm(mir - kc) <= max(0.02, 0.25 * kd) and abs(cc[0] - mx) > 0.01:
                            best = (n, "mirrors a component this toggle owns")
                            break
                    if best:
                        break
                if not best:                                # 2. geometry joined to an item
                    inC = np.zeros(len(own), bool)
                    inC[C] = True
                    tt = tris[i][inC[tris[i]].any(axis=1)]
                    share = {n: int((moved[n][seg][tt].any(axis=1)).sum()) for n in togs}
                    n = max(share, key=share.get)
                    if share[n] > 0:
                        best = (n, "shares %d triangle(s) with this toggle's geometry" % share[n])
                if not best:                                # 3. nothing ties it to an item: the nearest one answers for it
                    near = min(((float(np.linalg.norm(cc - kc)), n) for n in togs for _c, kc, _kd, _ks in mcl[n]), default=None)
                    if near:
                        best = (near[1], "owned by no toggle; nearest item (%.0f mm)" % (near[0] * 1000.0))
                if best:
                    attributed[best[0]].setdefault(i, []).append((C, best[1]))
                part["unowned_clusters"].append({"vertices": int(len(C)), "rest_centroid": [round(float(x), 4) for x in cc], "attributed_to": best[0].split("_", 1)[1] if best else None, "why": best[1] if best else "no toggle exists"})
        out["delivery_partition"][R[i]["name"]] = part

    for name in poses:
        kind, shape = kind_of(name), name.split("_", 1)[1]
        P, d = poses[name], disp[name]
        row = {"kind": kind, "shape": shape, "applied": applied.get(name) or [], "per_renderer": {}}
        for i, r in enumerate(R):
            seg = slice(offs[i], offs[i + 1])
            mv = moved[name][seg]
            extra = attributed.get(name, {}).get(i, []) if kind == "toggle" else []
            if not mv.any() and not extra:
                continue
            t, Ps, Rs = tris[i], P[seg], rest[seg]
            tm = mv[t]
            pr = {"moved_vertices": int(mv.sum()), "max_displacement_mm": round(float(d[seg].max()), 2), "half_moved_triangles": int((tm.any(axis=1) & ~tm.all(axis=1)).sum()), "fully_moved_triangles": int(tm.all(axis=1).sum())}
            if mv.any():
                pr["rest_centroid"] = [round(float(x), 4) for x in Rs[mv].mean(axis=0)]
            if kind == "toggle":
                item = mv.copy()
                for C, _why in extra:
                    item[C] = True
                pr["item_vertices"] = int(item.sum())
                pr["attributed_unowned"] = [{"vertices": int(len(C)), "why": why} for C, why in extra]
                ins = np.zeros(len(item), bool)
                if inside is not None and item.any():
                    ins[np.flatnonzero(item)] = inside(Ps[item])
                pr["beneath_skin"] = {"item_vertices_inside": int(ins.sum()), "item_vertices_outside": int(item.sum() - ins.sum())} if inside is not None else None
                touched = t[item[t].any(axis=1)]
                hidden_tri = (item[touched] & ins[touched]).all(axis=1)
                exposed = touched[~hidden_tri]
                ea = _area(Ps, exposed)
                pr["area_rest_cm2"] = round(float(_area(Rs, touched).sum() * 1e4), 2)
                pr["exposed_at_full_weight"] = {"triangles": int(len(exposed)), "area_cm2": round(float(ea.sum() * 1e4), 3), "largest_triangle_cm2": round(float(ea.max() * 1e4), 4) if len(ea) else 0.0}
                if mv.any():
                    mx = mirror_x if mirror_x is not None else float((Rs[:, 0].min() + Rs[:, 0].max()) / 2.0)
                    pr["sides"] = {"left_of_plane": int((Rs[mv][:, 0] < mx - 0.01).sum()), "right_of_plane": int((Rs[mv][:, 0] > mx + 0.01).sum()), "plane_from": "body renderer" if mirror_x is not None else "this renderer's own bounds"}
            row["per_renderer"][r["name"]] = pr
        row["renderers_moved"] = sorted(k for k, v in row["per_renderer"].items() if v["moved_vertices"])
        row["moved_vertices"] = int(sum(v["moved_vertices"] for v in row["per_renderer"].values()))
        row["max_displacement_mm"] = max([v["max_displacement_mm"] for v in row["per_renderer"].values()] or [0.0])
        if kind == "toggle":
            problems = []
            if not row["applied"]:
                problems.append("the shape was not found on any renderer")
            if not row["moved_vertices"]:
                problems.append("no vertex moved")
            if len(row["renderers_moved"]) > 1:
                problems.append("more than one renderer moved: " + ", ".join(row["renderers_moved"]))
            for rn, v in row["per_renderer"].items():
                ex = v["exposed_at_full_weight"]
                if ex["area_cm2"] > visible_cm2:
                    problems.append("%s: at full weight %.1f cm2 of the item (of %.1f cm2) is still exposed in %d triangles" % (rn, ex["area_cm2"], v["area_rest_cm2"], ex["triangles"]))
                    for a in v["attributed_unowned"]:
                        problems.append("%s: %d vertices no toggle owns belong with this item (%s)" % (rn, a["vertices"], a["why"]))
                if shape in paired and v.get("sides") and (v["sides"]["left_of_plane"] == 0 or v["sides"]["right_of_plane"] == 0):
                    problems.append("%s: the item is declared as a left/right pair and owns geometry on one side only (%s)" % (rn, {k: v["sides"][k] for k in ("left_of_plane", "right_of_plane")}))
            row["verdict"], row["problems"] = ("PASS" if not problems else "FAIL"), problems
        out["shapes"][name] = row
    return out


if __name__ == "__main__":
    res = measure(sys.argv[1], body=sys.argv[3] if len(sys.argv) > 3 else None)
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
    print("delivery partition:", json.dumps({k: {a: b for a, b in v.items() if a != "unowned_clusters"} for k, v in res["delivery_partition"].items()}))
    for k, v in res["shapes"].items():
        print("%-28s %-7s moved %6d  max %7.2f mm  %s %s" % (k, v["kind"], v["moved_vertices"], v["max_displacement_mm"], ",".join(v["renderers_moved"]), v.get("verdict", "")))
