"""The trouser outer-line measure of lz-trouser-silhouette (`trouser_taper_max_to_hem_mm`), as ONE pure function, so the lane can predict a sub-candidate before a blend exists and every reading is taken
the same way (dr-0412's instrument, the one tools/phase/garment_profile_author.py uses for its own closure):

  per leg (the sign of x), the trouser-cloth vertices between z_bottom and z_top are cut into horizontal bands; a band's OUTER X is the `pct`-th percentile of |x| in it (the silhouette a front view
  shows); TAPER = outer x at the widest band between the hem band and the hip band, minus outer x at the hem band; STATION = where that widest band sits, as a fraction of the hem-to-hip span.

    python -m tools.phase.trouser_taper <product> <candidate blend sha256>      (reads the cached component snapshot; numpy only, no application)

This is a REST-FORM reading on the Blender-side geometry.  The recorded criterion is judged on the Unity renderers after transfer and by Gary's separate visual verdict: a reading here is a prediction
and a comparison between sub-candidates, never the closure."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

DEFAULTS = {"band_m": 0.01, "outer_percentile": 90, "z_top_m": 0.8, "z_bottom_m": 0.2, "hip_z_m": 0.79, "hem_z_m": 0.19}


class TaperRefused(ValueError):
    """The leg cannot be measured (too few cloth vertices, or no band reaches the hip or the hem)."""


def profile(P, *, z_bottom_m, z_top_m, band_m=0.01, outer_percentile=90, min_per_band=4):
    """(band centres, outer x per band) of one leg's cloth vertices P (n x 3, metres).  A band with fewer than `min_per_band` vertices is interpolated from its neighbours."""
    P = np.asarray(P, float)
    edges = np.arange(z_bottom_m, z_top_m + band_m, band_m)
    centres = (edges[:-1] + edges[1:]) / 2
    r = np.full(len(centres), np.nan)
    for k, (z0, z1) in enumerate(zip(edges[:-1], edges[1:])):
        m = (P[:, 2] >= z0) & (P[:, 2] < z1)
        if m.sum() >= min_per_band:
            r[k] = np.percentile(np.abs(P[m, 0]), outer_percentile)
    have = ~np.isnan(r)
    if have.sum() < 4:
        raise TaperRefused("only %d of %d bands hold cloth" % (int(have.sum()), len(centres)))
    return centres, np.interp(centres, centres[have], r[have])


def taper(P, *, hip_z_m, hem_z_m, **kw):
    """{taper_max_to_hem_mm, max_station_fraction, outer_x_hip_mm, outer_x_max_mm, outer_x_hem_mm, max_station_z_m} for one leg."""
    centres, r = profile(P, **kw)
    kh, kb = int(np.argmin(np.abs(centres - hip_z_m))), int(np.argmin(np.abs(centres - hem_z_m)))
    if kh <= kb:
        raise TaperRefused("the hip band is not above the hem band")
    span = (centres >= centres[kb]) & (centres <= centres[kh])
    kmax = int(np.argmax(np.where(span, r, -1)))
    return {"taper_max_to_hem_mm": round(float(r[kmax] - r[kb]) * 1000, 1), "max_station_fraction": round(float((centres[kmax] - centres[kb]) / (centres[kh] - centres[kb])), 3),
            "outer_x_hip_mm": round(float(r[kh]) * 1000, 1), "outer_x_max_mm": round(float(r[kmax]) * 1000, 1), "outer_x_hem_mm": round(float(r[kb]) * 1000, 1), "max_station_z_m": round(float(centres[kmax]), 4)}


def measure(V, cloth_vertices, *, legs=(("left", 1.0), ("right", -1.0)), min_vertices=50, **params):
    """Both legs of one garment: V (all vertices, metres), cloth_vertices (indices of the trouser cloth).  Returns {legs{name: reading}, worst_taper_mm, params}."""
    prm = {**DEFAULTS, **params}
    V = np.asarray(V, float)
    idx = np.asarray(sorted(cloth_vertices), dtype=int)
    out = {}
    for name, sign in legs:
        sel = idx[(np.sign(V[idx, 0]) == sign) & (V[idx, 2] >= prm["z_bottom_m"]) & (V[idx, 2] <= prm["z_top_m"])]
        if len(sel) < min_vertices:
            raise TaperRefused("%s leg selects only %d cloth vertices" % (name, len(sel)))
        out[name] = taper(V[sel], hip_z_m=prm["hip_z_m"], hem_z_m=prm["hem_z_m"], z_bottom_m=prm["z_bottom_m"], z_top_m=prm["z_top_m"], band_m=prm["band_m"], outer_percentile=prm["outer_percentile"])
    return {"legs": out, "worst_taper_mm": max(v["taper_max_to_hem_mm"] for v in out.values()), "params": prm, "reading": "rest form, Blender-side geometry: a prediction, not the Unity-renderer closure"}


STRAIGHTEN_DEFAULTS = {"pivot_x_m": 0.11, "low_z_m": 0.33, "low_margin_m": 0.012, "pin_below_z_m": 0.21, "hip_margin_m": 0.02, "scale_floor": 0.5, "smooth_bands": 5, "body_clearance_m": 0.008,
                       "body_x_max_m": 0.30}


def body_floor(B, centres, band_m, *, clearance_m, x_max_m):
    """Per band: the body's own outer |x| on this side (vertices with |x| < x_max_m, so a hanging hand is not the leg) plus the clearance, widened to the larger of each band and its two neighbours.
    The cloth's target line may never go under it: this is a floor on the LINE (smooth, per band), not a per-vertex clamp."""
    B = np.asarray(B, float)
    ax = np.abs(B[:, 0])
    f = np.full(len(centres), -np.inf)
    for k, z in enumerate(centres):
        m = (B[:, 2] >= z - band_m / 2) & (B[:, 2] < z + band_m / 2) & (ax < x_max_m)
        if m.any():
            f[k] = ax[m].max() + clearance_m
    return np.array([f[max(0, k - 1):k + 2].max() for k in range(len(f))])


def straighten_leg(P, *, hip_z_m, hem_z_m, z_bottom_m, z_top_m, band_m=0.01, outer_percentile=90, pivot_x_m=0.11, low_z_m=0.33, low_margin_m=0.012, pin_below_z_m=0.21, hip_margin_m=0.02,
                   scale_floor=0.5, smooth_bands=5, body=None, body_clearance_m=0.008, body_x_max_m=0.30):
    """OUTER-LATERAL-ONLY straightening of one leg's cloth (plan v6 of lz-trouser-silhouette): returns (D, table).  D is the displacement of every row of P (n x 3); ONLY x is ever non-zero, and only
    for vertices outside the pivot line |x| > pivot_x_m, so front/back depth, the inner leg, the crotch and every height stay exactly where they are (attempt-4 scaled about the band centroid,
    squeezed depth too and needed a body clamp that made the legs lumpy; this mapping has no clamp at all: a target that would need one is refused by the caller's clearance measure instead).

    Target outer line r_t(z): the straight line from the hip band's own outer x down to (hem outer x + low_margin_m) at low_z_m, held at that value below low_z_m; a band that is already inside the
    line keeps its own value (nothing is pushed out).  Bands within hip_margin_m of the hip band and bands below pin_below_z_m are pinned (scale 1): the sash seam and the ankle gather do not move.
    Per band the outer half is scaled about the pivot by s = (r_t - pivot) / (r - pivot), smoothed over `smooth_bands` bands and interpolated linearly in height per vertex, so the mapping is one
    smooth, monotone compression in x: it cannot fold the cloth over itself (s > 0) and it refuses a scale below scale_floor (the cloth's texture and folds would be crushed)."""
    P = np.asarray(P, float)
    centres, r = profile(P, z_bottom_m=z_bottom_m, z_top_m=z_top_m, band_m=band_m, outer_percentile=outer_percentile)
    kh, kb = int(np.argmin(np.abs(centres - hip_z_m))), int(np.argmin(np.abs(centres - hem_z_m)))
    if kh <= kb:
        raise TaperRefused("the hip band is not above the hem band")
    r_low = float(r[kb]) + low_margin_m
    line = np.where(centres <= low_z_m, r_low, np.interp(centres, [low_z_m, centres[kh]], [r_low, float(r[kh])]))
    if body is not None:                                              # the hip's own widest point stands outside a straight hip-to-low line (dispatch 5 of lz-trouser-silhouette refused itself: 3 vertices 1.2 mm off the hip)
        line = np.maximum(line, body_floor(body, centres, band_m, clearance_m=body_clearance_m, x_max_m=body_x_max_m))
    r_t = np.minimum(r, line)
    free = (centres > pin_below_z_m) & (centres < centres[kh] - hip_margin_m)
    scale = np.ones(len(centres))
    scale[free] = (r_t[free] - pivot_x_m) / np.maximum(r[free] - pivot_x_m, 1e-6)
    if scale.min() < scale_floor:
        raise TaperRefused("the line needs a lateral scale of %.2f at z %.2f m (floor %.2f)" % (float(scale.min()), float(centres[int(np.argmin(scale))]), scale_floor))
    h = smooth_bands // 2
    sm = np.array([scale[max(0, k - h):k + h + 1].mean() for k in range(len(scale))])
    # NOTE: the smoothing averages a band with more-compressed neighbours, so the smoothed line can come INSIDE the clearance margin by a few millimetres (never to the body: the margin is what absorbs it).
    # Forcing the floor back after smoothing was tried (dispatch 6, 2026-11-05): it kinks the scale profile and the writer's smoothness gate refused it (fold angle p95 20.1 -> 22.3 deg).  The hard limit
    # is the writer's own clearance floor against the body's triangle surface, measured on the result.
    sm = np.minimum(sm, 1.0)
    sm[~free] = 1.0                                                   # the smoothing must not leak into the pinned bands (found by the unit test: 1.1 mm at the gather)
    s_v = np.interp(P[:, 2], centres, sm)
    ax = np.abs(P[:, 0])
    out = ax > pivot_x_m
    new_ax = np.where(out, pivot_x_m + (ax - pivot_x_m) * s_v, ax)
    D = np.zeros_like(P)
    D[:, 0] = np.sign(P[:, 0]) * (new_ax - ax)
    return D, {"band_z_m": [round(float(z), 3) for z in centres], "outer_before_mm": [round(float(x) * 1000, 1) for x in r], "target_line_mm": [round(float(x) * 1000, 1) for x in r_t],
               "scale_per_band": [round(float(x), 3) for x in sm], "scale_min": round(float(sm.min()), 3), "moved_vertices": int((np.abs(D[:, 0]) > 1e-9).sum()),
               "max_move_mm": round(float(np.abs(D[:, 0]).max()) * 1000, 1)}


def straighten(V, cloth_vertices, *, legs=(("left", 1.0), ("right", -1.0)), body=None, **params):
    """Both legs: (D over all of V, {leg: table}, indices moved).  Same selection as `measure`.  `body` (m x 3 body vertices) makes the line respect the body's own outline plus a clearance."""
    prm = {**DEFAULTS, **STRAIGHTEN_DEFAULTS, **params}
    V = np.asarray(V, float)
    idx = np.asarray(sorted(cloth_vertices), dtype=int)
    D = np.zeros_like(V)
    tables = {}
    for name, sign in legs:
        sel = idx[(np.sign(V[idx, 0]) == sign) & (V[idx, 2] >= prm["z_bottom_m"]) & (V[idx, 2] <= prm["z_top_m"])]
        if len(sel) < 50:
            raise TaperRefused("%s leg selects only %d cloth vertices" % (name, len(sel)))
        bs = None if body is None else np.asarray(body, float)[np.sign(np.asarray(body, float)[:, 0]) == sign]
        d, tables[name] = straighten_leg(V[sel], hip_z_m=prm["hip_z_m"], hem_z_m=prm["hem_z_m"], z_bottom_m=prm["z_bottom_m"], z_top_m=prm["z_top_m"], band_m=prm["band_m"], outer_percentile=prm["outer_percentile"],
                                         body=bs, **{k: prm[k] for k in STRAIGHTEN_DEFAULTS})
        D[sel] = d
    return D, tables, np.nonzero(np.abs(D).sum(axis=1) > 1e-12)[0]


def carry(V, vertices, tables, *, pivot_x_m=STRAIGHTEN_DEFAULTS["pivot_x_m"], legs=(("left", 1.0), ("right", -1.0))):
    """Displacement (n x 3 over all of V, x only) that makes OTHER pieces lying on the leg -- a side flap, a hanging sash tail -- follow the straightened cloth: each named vertex gets the SAME lateral
    scale the cloth got at its height on its side (the leg's `scale_per_band`), about the same pivot.  The mapping is the cloth's own, so a piece that lay outside the cloth stays outside it and a
    piece is never torn: vertices inside the pivot line or in the pinned bands do not move, and the scale is continuous in height.  Sub-candidate 1 of lane 3 moved the cloth alone and left the side
    flap hanging in the air where the bulge used to be."""
    V = np.asarray(V, float)
    D = np.zeros_like(V)
    idx = np.asarray(sorted(vertices), dtype=int)
    if not len(idx):
        return D
    for name, sign in legs:
        t = tables[name]
        sel = idx[np.sign(V[idx, 0]) == sign]
        if not len(sel):
            continue
        sv = np.interp(V[sel, 2], np.asarray(t["band_z_m"], float), np.asarray(t["scale_per_band"], float))
        ax = np.abs(V[sel, 0])
        new_ax = np.where(ax > pivot_x_m, pivot_x_m + (ax - pivot_x_m) * sv, ax)
        D[sel, 0] = sign * (new_ax - ax)
    return D


def _front_profile(P, centres, band_m, percentile, forward_sign):
    f = forward_sign * P[:, 1]
    out = np.full(len(centres), np.nan)
    for k, z in enumerate(centres):
        m = np.abs(P[:, 2] - z) <= band_m
        if m.sum() >= 4:
            out[k] = np.percentile(f[m], percentile)
    ok = ~np.isnan(out)
    if ok.sum() < 3:
        raise TaperRefused("the leg has no readable front profile")
    return np.interp(centres, centres[ok], out[ok])


def straighten_depth_leg(P, *, z_low_m, z_high_m, pivot_forward_m, fullness_m, band_m=0.012, percentile=95, forward_sign=-1.0, scale_floor=0.5, smooth_bands=9, step_m=0.01, margin_m=0.04):
    """FORWARD-DEPTH straightening of one leg's rest shape (lz-trouser-silhouette, dr-0482): (D, table).  Attempt-11 moved only x, so the front's forward bump survived.  Only y moves, only on cloth forward of
    the pivot, only toward the body, between z_low_m and z_high_m (with a smooth edge inside margin_m).  Target front: the straight line between the leg's own smoothed front at z_low_m and z_high_m, plus
    `fullness_m` of cloth at mid-span (a sine, zero at both ends).  fullness_m is a declared parameter: a hypothesis to check against the approved design, never a design decision of this function."""
    P = np.asarray(P, float)
    centres = np.arange(z_low_m - margin_m, z_high_m + margin_m + step_m / 2, step_m)
    F = _front_profile(P, centres, band_m, percentile, forward_sign)
    F = np.convolve(np.pad(F, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    fl, fh = np.interp(z_low_m, centres, F), np.interp(z_high_m, centres, F)
    frac = np.clip((centres - z_low_m) / (z_high_m - z_low_m), 0.0, 1.0)
    T = fl + (fh - fl) * frac + fullness_m * np.sin(frac * np.pi)
    inside = (centres >= z_low_m) & (centres <= z_high_m)
    scale = np.ones(len(centres))
    scale[inside] = np.minimum(1.0, (T[inside] - pivot_forward_m) / np.maximum(F[inside] - pivot_forward_m, 1e-6))
    if scale.min() < scale_floor:
        raise TaperRefused("the depth line needs a scale of %.2f at z %.2f m (floor %.2f)" % (float(scale.min()), float(centres[int(np.argmin(scale))]), scale_floor))
    h = smooth_bands // 2
    sm = np.minimum(1.0, np.convolve(np.pad(scale, h, mode="edge"), np.ones(smooth_bands) / smooth_bands, mode="valid"))
    table = {"band_z_m": [round(float(z), 3) for z in centres], "front_before_mm": [round(float(x) * 1000, 1) for x in F], "target_line_mm": [round(float(x) * 1000, 1) for x in T], "scale_per_band": [round(float(x), 4) for x in sm],
             "scale_min": round(float(sm.min()), 3), "fullness_mm": round(float(fullness_m) * 1000, 1), "pivot_forward_m": pivot_forward_m, "forward_sign": forward_sign}
    D = _depth_move(P, table)
    table["moved_vertices"] = int((np.abs(D[:, 1]) > 1e-9).sum())
    table["max_move_mm"] = round(float(np.abs(D[:, 1]).max()) * 1000, 1)
    return D, table


def _depth_move(P, table):
    """The displacement of the depth mapping at any point: the cloth's own scale at its height, about the pivot, forward of the pivot only."""
    fs, pivot = float(table["forward_sign"]), float(table["pivot_forward_m"])
    z = np.asarray(table["band_z_m"], float); sc = np.asarray(table["scale_per_band"], float)
    s_v = np.interp(P[:, 2], z, sc, left=1.0, right=1.0)
    f = fs * P[:, 1]
    fwd = f > pivot
    D = np.zeros_like(P)
    D[fwd, 1] = fs * ((pivot + (f[fwd] - pivot) * s_v[fwd]) - f[fwd])
    return D


def straighten_depth(V, cloth_vertices, *, z_low_m, z_high_m, pivot_forward_m, fullness_m, legs=(("left", 1.0), ("right", -1.0)), z_bottom_m=0.2, z_top_m=0.86, **kw):
    """Both legs: (D over all of V, {leg: table}, indices moved)."""
    V = np.asarray(V, float)
    idx = np.asarray(sorted(cloth_vertices), dtype=int)
    D = np.zeros_like(V)
    tables = {}
    for name, sign in legs:
        sel = idx[(np.sign(V[idx, 0]) == sign) & (V[idx, 2] >= z_bottom_m) & (V[idx, 2] <= z_top_m)]
        if len(sel) < 50:
            raise TaperRefused("%s leg selects only %d cloth vertices" % (name, len(sel)))
        D[sel], tables[name] = straighten_depth_leg(V[sel], z_low_m=z_low_m, z_high_m=z_high_m, pivot_forward_m=pivot_forward_m, fullness_m=fullness_m, **kw)
    return D, tables, np.nonzero(np.abs(D).sum(axis=1) > 1e-12)[0]


def carry_depth(V, vertices, tables, *, pivot_forward_m, legs=(("left", 1.0), ("right", -1.0))):
    """Pieces lying on the leg (side flap, sash tail) take the cloth's own depth scale at their height and side, so they keep lying on it."""
    V = np.asarray(V, float)
    D = np.zeros_like(V)
    idx = np.asarray(sorted(vertices), dtype=int)
    if not len(idx):
        return D
    for name, sign in legs:
        sel = idx[np.sign(V[idx, 0]) == sign]
        if len(sel):
            D[sel] = _depth_move(V[sel], {**tables[name], "pivot_forward_m": pivot_forward_m})
    return D


def depth_prominence(P, *, z_low_m, z_high_m, band_m=0.012, percentile=95, forward_sign=-1.0, chord_m=0.08):
    """Largest local forward bump of the front outline in the span: the outline against its chord over +-chord_m.  Metres."""
    P = np.asarray(P, float)
    centres = np.arange(z_low_m, z_high_m + 0.0001, 0.01)
    F = _front_profile(P, centres, band_m, percentile, forward_sign)
    k = max(1, int(round(chord_m / 0.01)))
    return max([0.0] + [float(F[i] - 0.5 * (F[i - k] + F[i + k])) for i in range(k, len(F) - k)])


def key_displacement(V, D, key_name, restore_keys, legs=(("left", 1.0), ("right", -1.0))):
    """The displacement a SHAPE KEY's rows get when the Basis got D.  A key normally keeps its delta (rows + D).  A key named in restore_keys[leg] keeps its ABSOLUTE rows on that leg's side (0 there):
    it is the pose corrective that fires when that hip bends, and with it fully on the cloth is exactly where it was before the straightening -- the room the thigh needs comes back with the bend
    (sub-candidate 2 of lane 3 kept every delta and the crouch put three times as much cloth inside the legs)."""
    V = np.asarray(V, float)
    out = np.array(D, float, copy=True)
    for name, sign in legs:
        if key_name in (restore_keys or {}).get(name, ()):
            out[np.sign(V[:, 0]) == sign] = 0.0
    return out


def triangles(obj, slot_index=None):
    """(m x 3) triangle fan of a snapshot object's polygons (one material slot, or all)."""
    lv, ps, pt, pm = (np.asarray(obj[k]) for k in ("loop_vert", "poly_start", "poly_total", "poly_mat"))
    out = []
    for s, t, m in zip(ps, pt, pm):
        if slot_index is not None and m != slot_index:
            continue
        vs = lv[s:s + t]
        out.extend((vs[0], vs[i], vs[i + 1]) for i in range(1, t - 1))
    return np.asarray(out, dtype=int)


def smoothness(V, tris):
    """Fold sharpness of a surface: the angle between the normals of every pair of triangles sharing an edge.  {p50, p95, max (degrees), over_60, edges}.  The smoothness gate of plan v6 compares
    this before and after on the SAME triangles: a straightening that crumples the cloth raises it (the lumpy legs of attempt-4), a smooth compression barely moves it."""
    V = np.asarray(V, float)
    n = np.cross(V[tris[:, 1]] - V[tris[:, 0]], V[tris[:, 2]] - V[tris[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-14
    n[ok] /= ln[ok][:, None]
    seen, ang = {}, []
    for f, t in enumerate(tris):
        if not ok[f]:
            continue
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            k = (a, b) if a < b else (b, a)
            g = seen.pop(k, None)
            if g is None:
                seen[k] = f
            else:
                ang.append(float(np.degrees(np.arccos(np.clip(n[f] @ n[g], -1.0, 1.0)))))
    a = np.asarray(ang) if ang else np.zeros(1)
    return {"p50_deg": round(float(np.percentile(a, 50)), 2), "p95_deg": round(float(np.percentile(a, 95)), 2), "max_deg": round(float(a.max()), 1), "over_60": int((a > 60).sum()), "edges": int(len(ang))}


def material_vertices(obj, slot_index):
    """Vertex indices used by the polygons of one material slot of a snapshot object (tools/phase/component_digest snapshot arrays)."""
    lv, ps, pt, pm = (np.asarray(obj[k]) for k in ("loop_vert", "poly_start", "poly_total", "poly_mat"))
    used = np.zeros(len(obj["verts"]), bool)
    for s, t in zip(ps[pm == slot_index], pt[pm == slot_index]):
        used[lv[s:s + t]] = True
    return np.nonzero(used)[0]


def from_snapshot(repo, sha, *, garment="Lord_Z_Garments", material="Lord_Z_cloth_green", **params):
    """The reading for a candidate from its cached component snapshot (builds/_avatar/_component-snapshots/<sha>): no application is started."""
    from tools.phase import component_digest as CD
    base = Path(repo) / "builds" / "_avatar" / "_component-snapshots" / sha
    if not base.with_suffix(".json").is_file():
        raise TaperRefused("no component snapshot of %s (take one with tools/phase/component_snapshot.py)" % sha[:12])
    snap = CD.load(base)
    if (snap.get("blend") or {}).get("sha256") != sha:
        raise TaperRefused("the cached snapshot is not of the candidate it is filed under")
    obj = snap["objects"].get(garment)
    if obj is None:
        raise TaperRefused("the snapshot has no object %s" % garment)
    slots = [str(s) for s in obj.get("slots") or []]
    if material not in slots:
        raise TaperRefused("%s has no material slot %s (slots: %s)" % (garment, material, ", ".join(slots)))
    out = measure(obj["verts"], material_vertices(obj, slots.index(material)), **params)
    out["subject"] = {"candidate_sha256": sha, "object": garment, "material": material}
    return out


if __name__ == "__main__":
    print(json.dumps(from_snapshot(Path(__file__).resolve().parents[2], sys.argv[2]), indent=1))
