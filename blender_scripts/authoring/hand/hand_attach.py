"""Attach one P-8k rest-form hand to a body socket, by the P-8k integration method.

Replay R1 (2026-09-26). The worn 0.8.1 chain joined its hand through the
connector assembler, which welds part vertex i to seam vertex i and needs a
dense, regular part contour (hand4-a's retopology gave 166 vertices at its
wrist). The ACCEPTED P-8k rest form is reduced: 72 contour vertices for a
58-vertex seam, and even an optimal survivor choice leaves a 30.8 deg twist
and 2 crossings (connector assembler, 94a0cfb5). The P-8k lineage's own
integration method -- `lord_z/hand_integration.py`, the FAN ANNULUS -- bridges
any two vertex counts without welding an arc. This stage is that method with
every old-body constant replaced by a measurement of THIS body:

  * the body opening is the connector's own seam (`extract_connector` at the
    station `wrist_component_sweep` measured), not a contract ring;
  * the hand is placed RIGIDLY by the two Hand-bone frames (source P-8k rig ->
    this rig) and scaled uniformly about the Hand head by the measured bulk
    scale, so it keeps its exact relation to the wrist joint -- never shifted
    along the limb to meet a ring (the "hand 60 mm distal" defect);
  * the hand rim is planed at the SAME bone-relative station plus `collar`,
    so the join is a short collar (not the refused 72 mm "sleeve");
  * a 24-point ring is measured midway between the two planar loops at 24
    angles, and each loop is fanned to it in contiguous DP arcs
    (`hand_integration._bucket`, `_fan_annulus`);
  * every new face gets REAL UVs, extrapolated from its own side's surface,
    and the gate refuses a degenerate UV face (the wrist band that "had no UVs
    at all" is the known failure this closes).

Refuses rather than writes a candidate when any gate fails.

    blender -b --python blender_scripts/authoring/hand/hand_attach.py -- \
        --socket <socket.blend> --connector <connector.json> \
        --part <rest-form.blend> --part-source <P-8k blend> --side Left \
        --scale 0.991035973 --collar-mm 14 --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-hand-attach/1"
RING_POSITIONS = 24
TWIST_LIMIT_DEG = 15.0
#: A retextured face whose texel density is below this fraction of the ORIGINAL
#: surface's has collapsed onto (almost) one texel -- the "wrist band with no
#: UVs" failure. The reference is EXTERNAL: a density measured on the faces
#: being judged lets a uniformly collapsed or compressed mapping define its own
#: normal (Codex 2026-09-26: an all-zero map gave median 0 and the strict
#: comparison rejected nothing).
DEGENERATE_DENSITY_FRACTION = 0.01


def polygon_uv_area(pts):
    """Fan-triangulated UV area of one polygon; NaN if any coordinate is not finite."""
    P = np.asarray(pts, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] != 2 or len(P) < 3 or not np.isfinite(P).all():
        return float("nan")
    return float(sum(0.5 * abs(float(np.cross(P[i] - P[0], P[i + 1] - P[0])))
                     for i in range(1, len(P) - 1)))


def reference_uv_density(uv_triangles, surface_triangles):
    """Median texel density of a reference surface, from (3,2) UV and (3,3)
    world triangles; NaN when no triangle yields a finite positive density."""
    dens = []
    for uv_t, xyz in zip(uv_triangles, surface_triangles):
        a = polygon_uv_area(uv_t)
        X = np.asarray(xyz, dtype=np.float64)
        g = 0.5 * float(np.linalg.norm(np.cross(X[1] - X[0], X[2] - X[0])))
        if np.isfinite(a) and a > 0.0 and g > 0.0:
            dens.append(a / g)
    return float(np.median(dens)) if dens else float("nan")


def uv_collapse_verdict(faces, reference_density, fraction=DEGENERATE_DENSITY_FRACTION):
    """{counts..., problems} for retextured faces given as (uv_area | None, surface_area).

    FAILS: no faces; a reference that is not finite and positive; a face with
    no UV (None), a non-finite or negative UV area, or a non-positive /
    non-finite surface area; a face whose density is below `fraction` x the
    reference. A tiny face mapped at the right density passes -- its UV area
    is small because the face is.
    """
    out = {"degenerate_rule": "texel density < %.2f x the reference" % fraction,
           "missing_uv_faces": 0, "invalid_uv_faces": 0, "invalid_surface_faces": 0,
           "degenerate_uv_faces": 0, "tiny_faces_uv_area_below_1e-9": 0, "problems": []}
    if not faces:
        out["problems"].append("no retextured faces to judge")
        return out
    ref = reference_density
    if not (isinstance(ref, (int, float)) and np.isfinite(ref) and ref > 0.0):
        out["problems"].append("no valid external reference density (%r)" % (ref,))
        return out
    for uv_area, surface in faces:
        if uv_area is None:
            out["missing_uv_faces"] += 1
            continue
        if not np.isfinite(uv_area) or uv_area < 0.0:
            out["invalid_uv_faces"] += 1
            continue
        if not (np.isfinite(surface) and surface > 0.0):
            out["invalid_surface_faces"] += 1
            continue
        if uv_area < 1e-9:
            out["tiny_faces_uv_area_below_1e-9"] += 1
        if uv_area / surface < fraction * ref:
            out["degenerate_uv_faces"] += 1
    for key, what in (("missing_uv_faces", "carry no UV"),
                      ("invalid_uv_faces", "carry non-finite UV"),
                      ("invalid_surface_faces", "have no valid surface area"),
                      ("degenerate_uv_faces",
                       "collapsed below %.2f x the reference density" % fraction)):
        if out[key]:
            out["problems"].append("%d retextured faces %s" % (out[key], what))
    return out


#: A retextured face's texels must come from ITS OWN part of the original wrist.
#: The face's UV centroid is carried back through the ORIGINAL mesh's UV layout
#: to the 3D place it samples, and that place must lie within this distance of
#: where the face's own radial ray met the original surface. Replay R1 export
#: 194503Z: 20-58% of band faces distal of the station sampled texels whose
#: original place was 0.8-1.0 m away (vest and trousers), because each corner
#: was projected on its own and the corners of one face landed in DIFFERENT UV
#: islands -- the face then spans the atlas between them. Density cannot see
#: it: a face straddling islands has a LARGE UV area, not a collapsed one.
BACKPROJECT_LIMIT_MM = 15.0
#: A UV centroid this close (UV units) outside an original island still reads that
#: island's colour: the adopted bake dilates 4 px past every island on a 4096 atlas.
UV_MARGIN = 4.0 / 4096.0


def uv_islands(tris, tri_uvs, tol=1e-6):
    """Island id per triangle: triangles sharing an edge whose two ends carry the
    SAME UV on both sides are one island. `tris` (n,3) vertex indices, `tri_uvs`
    (n,3,2). A 3D edge along a UV seam joins nothing."""
    tris = np.asarray(tris, dtype=np.int64)
    uvs = np.asarray(tri_uvs, dtype=np.float64)
    parent = list(range(len(tris)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen = {}
    q = 1.0 / tol
    for t, (tri, tuv) in enumerate(zip(tris, uvs)):
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            ua, ub = tuv[k], tuv[(k + 1) % 3]
            if a > b:
                a, b, ua, ub = b, a, ub, ua
            key = (a, b, tuple(np.round(ua * q).astype(np.int64)), tuple(np.round(ub * q).astype(np.int64)))
            other = seen.setdefault(key, t)
            if other != t:
                ra, rb = find(other), find(t)
                if ra != rb:
                    parent[rb] = ra
    roots = [find(i) for i in range(len(tris))]
    ids = {r: n for n, r in enumerate(dict.fromkeys(roots))}
    return np.array([ids[r] for r in roots], dtype=np.int64)


def barycentric(P, h):
    """Barycentric weights of point `h` in triangle `P` (3,k); zeros-safe."""
    P = np.asarray(P, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    v0, v1, v2 = P[1] - P[0], P[2] - P[0], h - P[0]
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    d20, d21 = v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    b1 = (d11 * d20 - d01 * d21) / den if den else 0.0
    b2 = (d00 * d21 - d01 * d20) / den if den else 0.0
    return np.array([1.0 - b1 - b2, b1, b2])


def backprojection_verdict(offsets_mm, limit_mm=BACKPROJECT_LIMIT_MM):
    """{counts..., problems} for retextured faces given as the distance (mm)
    between the original place their UV samples and their own original place;
    None means the UV lies in NO triangle of the original layout (empty atlas).

    FAILS: no faces; a UV outside every original triangle; a non-finite
    offset; an offset over the limit."""
    out = {"backproject_rule": "UV centroid's original place within %.1f mm of the face's own" % limit_mm,
           "faces_judged": 0, "uv_outside_original_layout": 0, "invalid_offsets": 0,
           "faces_sampling_elsewhere": 0, "offset_mm": None, "problems": []}
    if not offsets_mm:
        out["problems"].append("no retextured faces to back-project")
        return out
    good = []
    for d in offsets_mm:
        out["faces_judged"] += 1
        if d is None:
            out["uv_outside_original_layout"] += 1
            continue
        if not np.isfinite(d) or d < 0.0:
            out["invalid_offsets"] += 1
            continue
        good.append(float(d))
        if d > limit_mm:
            out["faces_sampling_elsewhere"] += 1
    if good:
        g = np.array(good)
        out["offset_mm"] = {"median": round(float(np.median(g)), 3), "p95": round(float(np.percentile(g, 95)), 3),
                            "max": round(float(g.max()), 3)}
    for key, what in (("uv_outside_original_layout", "have a UV centroid in no original triangle"),
                      ("invalid_offsets", "have a non-finite back-projection"),
                      ("faces_sampling_elsewhere", "sample texels from more than %.1f mm away" % limit_mm)):
        if out[key]:
            out["problems"].append("%d retextured faces %s" % (out[key], what))
    return out


def hull_perimeter(pts2):
    """Perimeter of the 2D convex hull (monotone chain); 0 for < 3 points."""
    pts = sorted(set(map(tuple, np.round(np.asarray(pts2, dtype=np.float64), 9))))
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    hull = np.array(lower[:-1] + upper[:-1])
    return float(np.linalg.norm(hull - np.roll(hull, -1, axis=0), axis=1).sum())


def section_girths(co, edges, origin, axis, u, stations):
    """Girth of the mesh's plane section at each station along `axis` (convex
    hull of every edge's crossing point), in the plane (u, axis x u)."""
    co = np.asarray(co, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.int64)
    axis = np.asarray(axis, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    v = np.cross(axis, u)
    st = (co - origin) @ axis
    out = []
    for s0 in stations:
        a, b = st[edges[:, 0]] - s0, st[edges[:, 1]] - s0
        # an edge touching the plane (an end ON it) crosses it too
        hit = ((a * b) <= 0) & ((a != 0) | (b != 0))
        cr, a, b = edges[hit], a[hit], b[hit]
        if len(cr) < 3:
            out.append(float("nan"))
            continue
        t = a / (a - b)
        pts = co[cr[:, 0]] + (co[cr[:, 1]] - co[cr[:, 0]]) * t[:, None]
        out.append(hull_perimeter(np.stack([pts @ u, pts @ v], axis=1)))
    return np.array(out)


def wrist_station(stations, girths):
    """The ANATOMICAL WRIST of a part: the narrowest section proximal of its
    widest (the palm), refined by a parabola through its neighbours."""
    s = np.asarray(stations, dtype=np.float64)
    g = np.asarray(girths, dtype=np.float64)
    ok = np.isfinite(g)
    s, g = s[ok], g[ok]
    # a part's CUT END is not its wrist: its first sections are partial and
    # ragged (82 / 76 mm on the P-8k rest forms). Skip the first 12 mm, and any
    # section under half the part's median girth.
    keep = (s >= s.min() + 0.012) & (g >= 0.5 * np.median(g))
    s, g = s[keep], g[keep]
    peak = int(np.argmax(g))
    if peak < 2:
        raise ValueError("no section proximal of the widest one: no wrist to find")
    # the wrist is the FIRST LOCAL MINIMUM met walking proximally, downhill,
    # from the palm's peak (on a 3-sample smoothed profile): a partial section
    # near a cut end lies beyond the forearm's bulge and is never reached
    # (P-8k Left: 196 mm at the cut, forearm 260 at +22, wrist 217 at +58,
    # palm 361 at +136)
    gs = np.convolve(np.pad(g, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
    i = peak
    while i > 0 and gs[i - 1] <= gs[i]:
        i -= 1
    if 0 < i < len(g) - 1:
        y0, y1, y2 = g[i - 1], g[i], g[i + 1]
        den = y0 - 2 * y1 + y2
        if den > 1e-12:
            return float(s[i] + 0.5 * (y0 - y2) / den * (s[i + 1] - s[i]))
    return float(s[i])


def girth_matched_station(stations, girths, target):
    """The station, on the PALM side of the part's wrist, where its section
    girth first reaches `target` (linear between samples); None if never."""
    s = np.asarray(stations, dtype=np.float64)
    g = np.asarray(girths, dtype=np.float64)
    ok = np.isfinite(g)
    s, g = s[ok], g[ok]
    w = wrist_station(s, g)
    for k in range(len(s) - 1):
        if s[k] >= w and g[k] < target <= g[k + 1]:
            return float(s[k] + (target - g[k]) / (g[k + 1] - g[k]) * (s[k + 1] - s[k]))
    return None


def smooth_factor(thetas, factors, order=2):
    """Least-squares Fourier fit of a per-angle factor up to `order`
    harmonics: the shape change an ellipse can make, without the jitter of
    two loops sampled at their own vertices. Returns a callable of theta."""
    th = np.asarray(thetas, dtype=np.float64)
    f = np.asarray(factors, dtype=np.float64)
    cols = [np.ones_like(th)]
    for k in range(1, order + 1):
        cols += [np.cos(k * th), np.sin(k * th)]
    A = np.stack(cols, axis=1)
    coef, *_ = np.linalg.lstsq(A, f, rcond=None)

    def at(t_):
        t_ = np.asarray(t_, dtype=np.float64)
        out = coef[0] * np.ones_like(t_)
        for k in range(1, order + 1):
            out = out + coef[2 * k - 1] * np.cos(k * t_) + coef[2 * k] * np.sin(k * t_)
        return out
    return at


def handover_length(offsets, part_girths, orig_girths, lo, hi):
    """How far past the rim the donor band follows the ORIGINAL wrist: the
    offset in [lo, hi] where the donor's section girth comes closest to the
    original surface's -- where the two sources already agree, so the handover
    changes the least. Returns (length, |difference| there)."""
    o = np.asarray(offsets, dtype=np.float64)
    d = np.abs(np.asarray(part_girths, dtype=np.float64) - np.asarray(orig_girths, dtype=np.float64))
    ok = np.isfinite(d) & (o >= lo - 1e-9) & (o <= hi + 1e-9)
    if not ok.any():
        raise ValueError("no station in [%.1f, %.1f] mm where both the donor and the original have a section"
                         % (lo * 1000, hi * 1000))
    k = np.where(ok)[0][int(np.argmin(d[ok]))]
    return float(o[k]), float(d[k])


def zip_twist(pairs, centre, u, v):
    """(systematic, worst) angular offset in degrees over the A->B edges a zip
    made: the MEAN signed offset is the twist the fan's gate has always
    measured (a wound collar); the worst single edge is reported beside it."""
    d = []
    for pa, pb in pairs:
        a = np.asarray(pa, dtype=np.float64) - centre
        b = np.asarray(pb, dtype=np.float64) - centre
        d.append((np.arctan2(b @ v, b @ u) - np.arctan2(a @ v, a @ u) + np.pi) % (2 * np.pi) - np.pi)
    d = np.degrees(np.asarray(d, dtype=np.float64))
    return float(abs(d.mean())), float(np.abs(d).max())


def start_near(loop_pts, ref_pt, centre, u, v):
    """Index of the loop vertex whose angle about `centre` (in the u, v plane)
    is nearest `ref_pt`'s. `_bridge_ordered` corresponds two loops by their
    cumulative angle FROM EACH LOOP'S FIRST VERTEX, so two loops must start at
    the same angle or the whole zip is rotated (134 deg worst on the first
    strip collar, dev 2026-09-27)."""
    P = np.asarray(loop_pts, dtype=np.float64) - centre
    a = np.arctan2(P @ v, P @ u)
    r = np.asarray(ref_pt, dtype=np.float64) - centre
    a0 = float(np.arctan2(r @ v, r @ u))
    return int(np.argmin(np.abs((a - a0 + np.pi) % (2 * np.pi) - np.pi)))


def morph_weight(s, start, length):
    """1 at `start`, smoothly to 0 at `start + length` (smoothstep), 0 beyond."""
    x = np.clip((np.asarray(s, dtype=np.float64) - start) / max(length, 1e-12), 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def winding_conflicts(polys, only=None):
    """Edges whose two faces traverse them in the SAME direction -- a face
    wound against its neighbour. `polys`: vertex-index sequences; `only`:
    optional set of polygon indices whose edges are the ones judged."""
    seen = {}
    for pi, poly in enumerate(polys):
        n = len(poly)
        for k in range(n):
            a, b = int(poly[k]), int(poly[(k + 1) % n])
            seen.setdefault((min(a, b), max(a, b)), []).append((pi, a < b))
    bad = 0
    for users in seen.values():
        if len(users) != 2:
            continue
        (p0, d0), (p1, d1) = users
        if only is not None and p0 not in only and p1 not in only:
            continue
        if d0 == d1:
            bad += 1
    return bad


def orient_created_faces(created, existing_is):
    """Flip created bmesh faces so each agrees with its neighbours, starting
    from the faces that share an edge with pre-existing (correctly wound)
    surface and spreading through the created set. Returns (flipped, unreached).

    The fan annulus builds the hand-side half on the far side of its ring with
    the same call as the body side, so that half came out wound INWARD
    (106 / 90 faces on 16e0b1eb): a clay ridge at the collar edge, and nothing
    measured it (diagnosis-16e0b1eb, defect 1)."""
    from collections import deque

    def forward(face, e):
        vs = [l.vert for l in face.loops]
        i = vs.index(e.verts[0])
        return vs[(i + 1) % len(vs)] == e.verts[1]

    # DECIDE FIRST, FLIP AFTER. `normal_flip()` reorders the loops of every
    # edge's radial cycle, so flipping a face while `e.link_faces` is being
    # iterated sends the iterator round forever -- the first two runs of this
    # spun for 20 and 7 minutes. Each face's pending flip is carried as a
    # parity and applied once the traversal is complete. Keyed by index; the
    # caller runs `bm.faces.index_update()` first.
    created = list(created)
    by_id = {f.index: f for f in created}
    flip = {}
    queue = deque()
    for f in created:
        if f.index in flip:
            continue
        for e in list(f.edges):
            for g in list(e.link_faces):
                if g.index not in by_id and existing_is(g):
                    flip[f.index] = forward(f, e) == forward(g, e)
                    queue.append(f)
                    break
            if f.index in flip:
                break
    while queue:
        f = queue.popleft()
        for e in list(f.edges):
            for g in list(e.link_faces):
                if g.index in by_id and g.index not in flip:
                    # agree when, after both pending flips, the edge is
                    # traversed in opposite directions
                    same = forward(f, e) == forward(g, e)
                    flip[g.index] = same != flip[f.index]
                    queue.append(g)
    flipped = 0
    for i, want in flip.items():
        if want:
            by_id[i].normal_flip()
            flipped += 1
    return flipped, len(set(by_id) - set(flip))


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def loop_point_at_angle(points, centre, u, v, theta):
    """The point where a planar, star-shaped loop crosses the ray at `theta`
    (linear interpolation on the loop edge that spans it)."""
    P = np.asarray(points, dtype=np.float64)
    ang = np.arctan2((P - centre) @ v, (P - centre) @ u)
    n = len(P)
    for i in range(n):
        a0, a1 = ang[i], ang[(i + 1) % n]
        d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        t = (theta - a0 + np.pi) % (2 * np.pi) - np.pi
        if d != 0.0 and 0.0 <= t / d <= 1.0:
            return P[i] + (P[(i + 1) % n] - P[i]) * (t / d)
    return P[int(np.argmin(np.abs((ang - theta + np.pi) % (2 * np.pi) - np.pi)))]


def main() -> int:
    import bmesh
    import bpy
    from mathutils import Vector
    from blender_scripts.authoring.lord_z import hand_integration as HI

    a = _args()
    # ABSOLUTE: `bpy.data.libraries.load` resolves a relative path against
    # the drive root, not the working directory
    socket, connector_path = Path(a["socket"]).resolve(), Path(a["connector"]).resolve()
    part_path, part_source = Path(a["part"]).resolve(), Path(a["part_source"]).resolve()
    side = a["side"]
    scale = float(a["scale"])
    collar = float(a.get("collar_mm", 14.0)) / 1000.0
    # PLACEMENT. "bone" (history): rigid Hand-bone frames + bulk scale only.
    # "wrist": then slide the part along the limb so its OWN anatomical wrist
    # (narrowest section proximal of its palm) sits on the body's wrist ring --
    # Gary rejected the bone-only placement (2026-09-27): the P-8k palm landed
    # ~50 mm down the limb, leaving the donor's slender wrist as an elongated,
    # pinched gap under the bracer and a late, abrupt flare.
    place = a.get("place", "bone")
    # place=station (replay-r1-assembly c3, Gary 2026-09-28): the part's OWN
    # anatomical wrist lands at --wrist-at-mm past the seam, the part's rim is
    # planed at --rim-at-mm past the seam, and neither is derived from a
    # garment's circumference -- the station comes from corroborated
    # anatomical landmarks, elected upstream and recorded as measured values
    wrist_at = float(a["wrist_at_mm"]) / 1000.0 if a.get("wrist_at_mm") not in (None, "") else None
    rim_at = float(a["rim_at_mm"]) / 1000.0 if a.get("rim_at_mm") not in (None, "") else None
    if place == "station" and (wrist_at is None or rim_at is None):
        raise SystemExit("place=station needs --wrist-at-mm and --rim-at-mm")
    # collar-project: "original" (default, the pre-cut body's surface) or
    # "none" (straight interpolation seam -> rim: a join that lies INSIDE a
    # separate garment must not be pushed back out onto the old sleeve)
    collar_project = a.get("collar_project", "original")
    morph_len = float(a.get("morph_mm", 0.0)) / 1000.0
    # THE JUNCTION (Codex 2026-09-27, after Gary's wrist rejection): "ring"
    # (history) pulls the donor rim onto the SEAM ring's radius, which holds
    # the wrist at the seam girth for the collar's length (262 mm from -70 to
    # -46, where both Meshy sources and Sept 8 already rise to 292) and leaves
    # a ridge at the rim. "original": the donor band follows the ORIGINAL
    # pre-cut wrist surface at the rim and hands over to its own surface where
    # the two agree. Collar "fan" (history) fans 57 body vertices to a
    # 24-vertex ring and on to 90 rim vertices -- the crumpled ring in the
    # clay; "strips" zips the seam loop through rings lying ON the original
    # surface to the rim, with no fan and no vertex moved.
    band_target = a.get("band_target", "ring")
    collar_build = a.get("collar_build", "fan")
    collar_rings = int(a.get("collar_rings", 3))
    collar_ring_verts = int(a.get("collar_ring_verts", 72))
    band_lo = float(a.get("band_min_mm", 14.0)) / 1000.0
    band_hi = float(a.get("band_max_mm", 30.0)) / 1000.0
    out = Path(a["out"])
    mesh_name = a.get("mesh", "Beeruz_Body")
    out.mkdir(parents=True, exist_ok=True)
    conn = json.loads(connector_path.read_text(encoding="utf-8"))
    report = {"schema": SCHEMA, "side": side,
              "inputs": {"socket": {"path": socket.as_posix(), "sha256": _sha(socket)},
                         "connector": {"path": connector_path.as_posix(), "sha256": _sha(connector_path)},
                         "part": {"path": part_path.as_posix(), "sha256": _sha(part_path)},
                         "part_source": {"path": part_source.as_posix(), "sha256": _sha(part_source)}},
              "parameters": {"scale": scale, "collar_mm": collar * 1000, "ring_positions": RING_POSITIONS,
                             "twist_limit_deg": TWIST_LIMIT_DEG, "band_target": band_target,
                             "collar_build": collar_build, "collar_rings": collar_rings,
                             "collar_ring_verts": collar_ring_verts,
                             "band_min_mm": band_lo * 1000, "band_max_mm": band_hi * 1000,
                             "place": place, "collar_project": collar_project},
              "method": "lord_z/hand_integration fan annulus on measured loops; rigid Hand-bone placement",
              "refusals": []}

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(socket), load_ui=False)
    body = bpy.data.objects[mesh_name]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    HI._rest(rig)
    base_pts, base_tris = HI._world_points(body), HI._triangles(body)
    bm0 = bmesh.new(); bm0.from_mesh(body.data)
    bm0.verts.ensure_lookup_table(); bm0.edges.ensure_lookup_table(); bm0.faces.ensure_lookup_table()
    base_topo = HI._topology(bm0)
    bm0.free()
    base_keys = HI._crossing_keys(base_pts, base_tris)

    # --- the ORIGINAL pre-cut body, whose wrist the new region replaces -----
    original = Path(a["original"]).resolve()
    report["inputs"]["original"] = {"path": original.as_posix(), "sha256": _sha(original)}
    body_material_name = body.data.materials[0].name
    with bpy.data.libraries.load(str(original)) as (src, dst):
        dst.objects = [mesh_name]
    ob = dst.objects[0]
    bpy.context.scene.collection.objects.link(ob)
    ob.data.calc_loop_triangles()
    opts = HI._world_points(ob)
    otris = np.array([[t.vertices[0], t.vertices[1], t.vertices[2]] for t in ob.data.loop_triangles])
    ouv = ob.data.uv_layers.active.data
    otri_uv = np.array([[ouv[li].uv[:] for li in t.loops] for t in ob.data.loop_triangles])
    from blender_scripts.qa import wrist_component_sweep as WCS
    Tb = HI._bone_matrix(rig, side + "Hand")
    Lb = HI._bone_matrix(rig, side + "LowerArm")
    ax_ = (Tb[:3, 3] - Lb[:3, 3]) / np.linalg.norm(Tb[:3, 3] - Lb[:3, 3])
    arm = WCS.arm_component(opts, otris, Lb[:3, 3], Tb[:3, 3] + ax_ * 0.12, 0.09, Tb[:3, 3])
    orig = {"points": opts, "tris": otris[arm], "tri_uvs": otri_uv[arm],
            "all_tris": otris, "all_tri_uvs": otri_uv}
    orig["reference_density"] = reference_uv_density(otri_uv[arm], opts[otris[arm]])
    orig["islands"] = uv_islands(otris[arm], otri_uv[arm])
    bpy.data.objects.remove(ob, do_unlink=True)
    report["original_wrist"] = {"arm_triangles": int(len(arm))}
    from mathutils.bvhtree import BVHTree as _BVH
    orig_tree = _BVH.FromPolygons([tuple(p) for p in opts], [tuple(int(i) for i in t) for t in otris[arm]])
    _oe = set()
    for t in otris[arm]:
        for x, y in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            _oe.add((min(x, y), max(x, y)))
    orig_edges = np.array(sorted(_oe), dtype=np.int64)

    def orig_radius(a_pt, dirn):
        """Distance from an axis point to the ORIGINAL wrist surface along a
        radial direction (first hit outward), or None."""
        hit = orig_tree.ray_cast(Vector(a_pt), Vector(dirn), 0.25)
        return None if hit[0] is None else float(np.linalg.norm(np.array(hit[0]) - a_pt))

    # --- the measured seam and frame ----------------------------------------
    frame = conn["frame"]
    origin = np.asarray(frame["origin"], dtype=np.float64)
    axis = np.asarray(frame["normal"], dtype=np.float64)
    T = HI._bone_matrix(rig, side + "Hand")
    lo = HI._bone_matrix(rig, side + "LowerArm")
    distal = T[:3, 3] - lo[:3, 3]
    if float(axis @ distal) < 0.0:
        axis = -axis
    seam = np.asarray(conn["seam_loop"]["world_coordinates"], dtype=np.float64)

    # --- bring the part and its source rig in -------------------------------
    with bpy.data.libraries.load(str(part_path)) as (src, dst):
        dst.objects = [n for n in src.objects if n.startswith("HAND_REST_")]
    hand = next(o for o in dst.objects if o is not None)
    bpy.context.scene.collection.objects.link(hand)
    with bpy.data.libraries.load(str(part_source)) as (src, dst):
        dst.armatures = list(src.armatures)
        rig_objects = [n for n in src.objects]
        dst.objects = rig_objects
    src_rig = next(o for o in dst.objects if o is not None and o.type == "ARMATURE")
    bpy.context.scene.collection.objects.link(src_rig)
    HI._rest(src_rig)
    bpy.context.view_layer.update()
    S = HI._bone_matrix(src_rig, side + "Hand")
    for o in dst.objects:
        if o is not None:
            bpy.data.objects.remove(o, do_unlink=True)
    X = T @ np.linalg.inv(S)
    R = X[:3, :3]
    det = float(np.linalg.det(R))
    orth = float(np.abs(R @ R.T - np.eye(3)).max())
    if abs(det - 1.0) > 1e-5 or orth > 1e-5:
        raise SystemExit("the %s placement is not a proper rigid rotation (det %.9f, orth %.9f)"
                         % (side, det, orth))
    head = T[:3, 3]
    p = HI._world_points(hand)
    q = p @ R.T + X[:3, 3]
    q = head + scale * (q - head)
    hand.matrix_world = np.eye(4).tolist()
    hand.data.vertices.foreach_set("co", q.reshape(-1).tolist())
    hand.data.update()
    # the part -> body map for every vertex the band blend does not touch:
    # translate by the slide, scale about the Hand head, then the rigid frame
    place_M = np.eye(4)
    place_M[:3, :3] = scale * R
    place_M[:3, 3] = head + scale * (X[:3, 3] - head)
    report["placement"] = {"rotation_det": round(det, 9), "orthonormality_error": round(orth, 9),
                           "translation_mm": [round(float(x) * 1000, 3) for x in X[:3, 3]],
                           "scale_about_hand_head": scale, "mode": place}
    if place in ("wrist", "girth", "station"):
        u_ = np.asarray(frame["tangent_u"], dtype=np.float64)
        pedges = np.array([e.vertices[:] for e in hand.data.edges], dtype=np.int64)
        st_ = (q - origin) @ axis
        stations = np.arange(st_.min() + 0.002, min(st_.max() - 0.002, st_.min() + 0.160), 0.002)
        girths = section_girths(q, pedges, origin, axis, u_, stations)
        s_wrist = wrist_station(stations, girths)
        slide = -s_wrist                       # the seam ring is station 0 of the frame
        seam_girth = hull_perimeter(np.stack([(seam - origin) @ u_, (seam - origin) @ np.cross(axis, u_)], axis=1))
        s_match = None
        if place == "girth":
            # the part section whose girth EQUALS the body's wrist ring, on the
            # palm side of the part's own wrist, lands on the rim: the palm
            # comes as close to the bracer as the part's shape allows, with no
            # narrower section left between them
            s_match = girth_matched_station(stations, girths, seam_girth)
            if s_match is None:
                raise SystemExit("the part never reaches the body's wrist girth %.1f mm distal of its wrist"
                                 % (seam_girth * 1000))
            slide = collar - s_match
        if place == "station":
            slide = wrist_at - s_wrist
        q = q + axis * slide
        place_M[:3, 3] = place_M[:3, 3] + axis * slide
        hand.data.vertices.foreach_set("co", q.reshape(-1).tolist())
        hand.data.update()
        report["placement"]["anatomical_wrist"] = {
            "rule": ("wrist: the part's anatomical wrist (first local minimum proximal of its palm) onto the "
                     "body's wrist ring; girth: the part's section matching the ring's girth, palm side of its "
                     "wrist, onto the rim; station: the part's anatomical wrist at --wrist-at-mm past the seam "
                     "(an elected anatomical station), rim planed at --rim-at-mm"),
            "wrist_at_mm": (round(wrist_at * 1000, 3) if wrist_at is not None else None),
            "rim_at_mm": (round(rim_at * 1000, 3) if rim_at is not None else None),
            "part_wrist_station_before_mm": round(s_wrist * 1000, 3),
            "body_wrist_ring_girth_mm": round(seam_girth * 1000, 2),
            "part_girth_matched_station_before_mm": (round(s_match * 1000, 3) if s_match is not None else None),
            "slide_along_limb_mm": round(slide * 1000, 3),
            "part_wrist_girth_mm": round(float(np.interp(s_wrist, stations[np.isfinite(girths)],
                                                         girths[np.isfinite(girths)])) * 1000, 2),
            "part_palm_girth_mm": round(float(np.nanmax(girths)) * 1000, 2),
            "part_profile_mm": [[round(float(s_) * 1000, 1), round(float(g_) * 1000, 1)]
                                for s_, g_ in zip(stations, girths) if np.isfinite(g_)]}

    report["placement"]["matrix_part_to_body"] = [[round(float(x), 12) for x in row] for row in place_M]
    report["placement"]["matrix_applies_to"] = ("every part vertex outside the wrist-band blend, from the part's "
                                                "world coordinates in its rest-form file")

    # --- plane the hand rim at the bone-relative station + collar -----------
    plane_co = origin + axis * (rim_at if place == "station" else collar)
    prox = float(((q - plane_co) @ axis).min()) * 1000.0
    if prox >= 0.0:
        report["refusals"].append("the placed hand begins %.2f mm distal of the collar plane: "
                                  "it does not reach the join" % prox)
    hb = bmesh.new(); hb.from_mesh(hand.data)
    bmesh.ops.bisect_plane(hb, geom=list(hb.verts) + list(hb.edges) + list(hb.faces), dist=1e-6,
                           plane_co=Vector(plane_co), plane_no=Vector(axis),
                           clear_outer=False, clear_inner=True)
    stray = [v for v in hb.verts if not v.link_faces]
    if stray:
        bmesh.ops.delete(hb, geom=stray, context="VERTS")
    # a plane can pass within a hair of existing vertices and leave sliver
    # faces whose texels collapse (replay-r1-assembly d2: 1 face under the
    # degenerate-UV floor, at the rim, depending only on where the plane
    # fell). Dissolve edges shorter than 0.1 mm the cut produced.
    n_before = len(hb.faces)
    bmesh.ops.dissolve_degenerate(hb, dist=1e-4, edges=list(hb.edges))
    report.setdefault("rim_cleanup", {})["faces_removed_by_dissolve_degenerate_0.1mm"] = n_before - len(hb.faces)
    hb.to_mesh(hand.data); hb.free()
    hand.data.update()
    if morph_len > 0.0:
        # THE DONOR WRIST BAND MEETS THE BODY: radially, per angle, the rim is
        # taken onto the body seam loop's radius and the correction fades to
        # nothing `morph_len` further on -- palm and fingers untouched
        u_ = np.asarray(frame["tangent_u"], dtype=np.float64)
        v_ = np.cross(axis, u_)
        hco = np.array([np.array(x.co) for x in hand.data.vertices])
        hst = (hco - origin) @ axis
        bm_r = bmesh.new(); bm_r.from_mesh(hand.data)
        rim = np.array([np.array(v.co) for v in bm_r.verts if any(e.is_boundary for e in v.link_edges)])
        bm_r.free()
        rc = rim.mean(axis=0)
        seam_c = seam.mean(axis=0)

        def ordered(pts, c):
            ang = np.arctan2((pts - c) @ v_, (pts - c) @ u_)
            return pts[np.argsort(ang)]
        rim_o, seam_o = ordered(rim, rc), ordered(seam, seam_c)

        def radius_at(pts, c, th):
            p_ = loop_point_at_angle(pts, c, u_, v_, th)
            d_ = p_ - c
            return float(np.linalg.norm(d_ - (d_ @ axis) * axis))
        conform = None
        if band_target == "original":
            pedges2 = np.array([e.vertices[:] for e in hand.data.edges], dtype=np.int64)
            offs = np.arange(0.002, band_hi + 0.0101, 0.002)
            g_part = section_girths(hco, pedges2, origin, axis, u_, collar + offs)
            g_orig = section_girths(opts, orig_edges, origin, axis, u_, collar + offs)
            L_h, d_h = handover_length(offs, g_part, g_orig, band_lo, band_hi)
            conform = {"handover_mm": round(L_h * 1000, 2), "girth_difference_there_mm": round(d_h * 1000, 2),
                       "profile_offset_part_original_mm": [
                           [round(float(o_) * 1000, 1), round(float(gp) * 1000, 1), round(float(go) * 1000, 1)]
                           for o_, gp, go in zip(offs, g_part, g_orig)]}
            morph_len = L_h
        w_ = morph_weight(hst, collar, morph_len)
        def principal(pts, c):
            q2 = np.stack([(pts - c) @ u_, (pts - c) @ v_], axis=1)
            _, sv, vt = np.linalg.svd(q2 - q2.mean(0), full_matrices=False)
            ang = float(np.degrees(np.arctan2(vt[0][1], vt[0][0]))) % 180.0
            return ang, float(sv[0] / max(sv[1], 1e-12))
        a_seam, r_seam = principal(seam_o, seam_c)
        a_rim, r_rim = principal(rim_o, rc)
        d_ang = ((a_rim - a_seam + 90.0) % 180.0) - 90.0
        report["section_axes"] = {"body_ring_major_deg": round(a_seam, 2), "body_ring_aspect": round(r_seam, 3),
                                  "part_rim_major_deg": round(a_rim, 2), "part_rim_aspect": round(r_rim, 3),
                                  "roll_mismatch_deg": round(d_ang, 2)}
        samp = np.linspace(-np.pi, np.pi, 72, endpoint=False)
        r_body = [radius_at(seam_o, seam_c, s_) for s_ in samp]
        r_rim = [radius_at(rim_o, rc, s_) for s_ in samp]
        raw = [b_ / max(r_, 1e-9) for b_, r_ in zip(r_body, r_rim)]
        # ADDITIVE, and only on the wrist surface: the difference between the
        # ring's and the rim's radius at each angle (two harmonics each) is
        # ADDED along the radial direction, faded out for anything standing
        # more than 20% off the rim's surface. A multiplicative scale moved the
        # thumb's base (now inside the band after the slide) by up to 78% and
        # the source registration could no longer find the hand (p95 16.8 mm).
        fb = smooth_factor(samp, r_body, order=2)
        fr = smooth_factor(samp, r_rim, order=2)
        moved = np.zeros(len(hco))
        misses_o = 0
        for i in (np.where(w_ > 0.0)[0] if conform is not None else []):
            # FOLLOW THE ORIGINAL WRIST: radially, from the donor's own surface
            # to the original pre-cut surface at the same station and angle,
            # fully at the rim and smoothly back to the donor by the handover.
            # A vertex standing well off the original (the thumb's base) is
            # left where it is.
            rel = hco[i] - origin
            s_i = float(rel @ axis)
            a_pt = origin + axis * s_i
            radial = rel - s_i * axis
            r = float(np.linalg.norm(radial))
            if r < 1e-9:
                continue
            d_ = radial / r
            r_o = orig_radius(a_pt, d_)
            if r_o is None:
                misses_o += 1
                continue
            off = r / max(r_o, 1e-9)
            w_r = 1.0 if off <= 1.15 else float(np.clip((1.30 - off) / 0.15, 0.0, 1.0))
            new = a_pt + d_ * (r + (r_o - r) * w_[i] * w_r)
            moved[i] = float(np.linalg.norm(new - hco[i]))
            hco[i] = new
        for i in (np.where(w_ > 0.0)[0] if conform is None else []):
            rel = hco[i] - rc
            radial = rel - (rel @ axis) * axis
            r = float(np.linalg.norm(radial))
            if r < 1e-9:
                continue
            th = float(np.arctan2(radial @ v_, radial @ u_))
            rr = float(fr(th))
            off_surface = r / max(rr, 1e-9)
            w_r = float(np.clip((1.2 - off_surface) / 0.15, 0.0, 1.0)) if off_surface > 1.05 else 1.0
            new = hco[i] + (radial / r) * (float(fb(th)) - rr) * w_[i] * w_r
            moved[i] = float(np.linalg.norm(new - hco[i]))
            hco[i] = new
        hand.data.vertices.foreach_set("co", hco.reshape(-1).tolist())
        hand.data.update()
        if conform is not None:
            conform["ray_misses"] = misses_o
            conform["rule"] = ("donor band vertices move radially onto the ORIGINAL pre-cut wrist surface at their "
                               "own station and angle, weight 1 at the rim and smoothstep to 0 at the handover (the "
                               "offset in [band_min, band_max] where donor and original girths agree best); vertices "
                               "more than 15-30% off the original surface are left in place")
            report["band_conform"] = conform
            if misses_o:
                report["refusals"].append("%d donor band vertices found no original surface" % misses_o)
        report["wrist_band_blend"] = {"length_mm": morph_len * 1000, "vertices_moved": int((moved > 0).sum()),
                                      "max_move_mm": round(float(moved.max()) * 1000, 3),
                                      "raw_factor_range": [round(min(raw), 4), round(max(raw), 4)],
                                      "rule": ("additive radial offset, per angle, from the rim's radius to the body "
                                               "ring's (both fitted to 2 harmonics), smoothstep to 0 along the limb, "
                                               "faded out for vertices more than 5-20% off the rim surface (the thumb)")}
    report["rim"] = {"plane_station_mm": round(float(conn["frame"].get("bone_relative", {}).get("station_m", 0.0)) * 1000
                                               + (rim_at if place == "station" else collar) * 1000, 3),
                     "hand_extended_proximal_of_plane_mm": round(-prox, 3)}

    # --- join, find the two loops, measure the ring, fan ---------------------
    hand_vcount = len(hand.data.vertices)
    hand_mats = [s.material for s in hand.material_slots]
    bpy.ops.object.select_all(action="DESELECT")
    hand.select_set(True); body.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    part_start = len(body.data.vertices) - hand_vcount
    bm = bmesh.new(); bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table(); bm.edges.ensure_lookup_table(); bm.faces.ensure_lookup_table()
    cycles = HI._boundary_cycles_near(bm, origin, 0.16)
    loops = {"body": None, "hand": None}
    for verts, c in cycles:
        is_part = all(v.index >= part_start for v in verts)
        loops["hand" if is_part else "body"] = verts
    if not loops["body"] or not loops["hand"] or len(cycles) != 2:
        raise SystemExit("expected the body seam and the hand rim near the %s station; found %s"
                         % (side, [len(c[0]) for c in cycles]))
    # INDICES NOW, while the bmesh lives: a BMVert read after `bm.free()` raises,
    # and new ring vertices are appended after every existing one
    body_loop_idx = [x.index for x in loops["body"]]
    u = np.asarray(frame["tangent_u"], dtype=np.float64)
    v = np.cross(axis, u)
    thetas = np.linspace(-np.pi, np.pi, RING_POSITIONS, endpoint=False)
    bpts = np.array([np.array(x.co) for x in loops["body"]])
    hpts = np.array([np.array(x.co) for x in loops["hand"]])
    bc, hc = bpts.mean(axis=0), hpts.mean(axis=0)
    strip_rings = []
    if collar_build == "strips":
        new_faces, twist = {}, {}
        thetas_c = np.linspace(-np.pi, np.pi, collar_ring_verts, endpoint=False)
        misses_c = 0
        for k in range(1, collar_rings + 1):
            t_k = k / (collar_rings + 1.0)
            pts = []
            for th in thetas_c:
                P = ((1.0 - t_k) * loop_point_at_angle(bpts, bc, u, v, th)
                     + t_k * loop_point_at_angle(hpts, hc, u, v, th))
                s_ = float((P - origin) @ axis)
                a_pt = origin + axis * s_
                rad = P - a_pt
                rn = float(np.linalg.norm(rad))
                r_o = (orig_radius(a_pt, rad / rn) if rn > 1e-9 else None)                     if collar_project == "original" else None
                if r_o is None:
                    if collar_project == "original":
                        misses_c += 1
                    pts.append(P)
                else:
                    pts.append(a_pt + rad / rn * r_o)
            strip_rings.append((t_k, [bm.verts.new(Vector(p_)) for p_ in pts]))
        bm.verts.ensure_lookup_table(); bm.verts.index_update()
        chain = [list(loops["body"])] + [r_ for _, r_ in strip_rings] + [list(loops["hand"])]
        # every loop starts at the angle of the one before it
        cc = 0.5 * (bc + hc)
        for q_ in range(1, len(chain)):
            k0 = start_near([np.array(x.co) for x in chain[q_]], np.array(chain[q_ - 1][0].co), cc, u, v)
            chain[q_] = chain[q_][k0:] + chain[q_][:k0]
        names = ["body"] + ["strip%d" % k for k in range(1, collar_rings)] + ["hand"]
        missing_faces = 0
        twist_worst = {}
        for name, A_, B_ in zip(names, chain[:-1], chain[1:]):
            tris_, worst = HI._bridge_ordered(A_, B_, axis)
            in_a = {id(x) for x in A_}
            pairs = []
            for tri in tris_:
                for x in tri:
                    for y in tri:
                        if id(x) in in_a and id(y) not in in_a:
                            pairs.append((np.array(x.co), np.array(y.co)))
            systematic, local = zip_twist(pairs, cc, u, v)
            made = []
            for tri in tris_:
                try:
                    f_ = bm.faces.new(tri)
                    f_.smooth = True
                    made.append(f_)
                except ValueError:
                    missing_faces += 1
            new_faces[name] = made
            twist[name] = round(systematic, 4)
            twist_worst[name] = {"worst_edge_deg": round(local, 3),
                                 "bridge_worst_correspondence_deg": round(float(worst), 3)}
        report["collar_zip_local_offsets"] = twist_worst
        if misses_c:
            report["refusals"].append("%d collar ring points found no original surface" % misses_c)
        if missing_faces:
            report["refusals"].append("%d collar strip faces could not be created" % missing_faces)
    else:
        ring = np.array([0.5 * (loop_point_at_angle(bpts, bc, u, v, t) + loop_point_at_angle(hpts, hc, u, v, t))
                         for t in thetas])
        R2, rc2, u2, v2, _ax = HI._ring_frame(ring, axis)
        ring_ang = HI._angles_about(R2, rc2, u2, v2)
        ring_verts = [bm.verts.new(Vector(pt)) for pt in ring]
        bm.verts.ensure_lookup_table(); bm.verts.index_update()
        new_faces, twist, side_arcs = {}, {}, {}
    for name in (("body", "hand") if collar_build != "strips" else ()):
        arcs_d, _la = HI._bucket(loops[name], ring_ang, rc2, u2, v2)
        arcs = [arcs_d[k] for k in range(RING_POSITIONS)]
        offs = []
        for k, arc in enumerate(arcs):
            if arc:
                aa = HI._angles_about([np.array(x.co) for x in arc], rc2, u2, v2)
                offs.append(float(np.mean((aa - ring_ang[k] + np.pi) % (2 * np.pi) - np.pi)))
        twist[name] = round(abs(float(np.mean(offs))) * 180 / np.pi, 4) if offs else None
        new_faces[name] = HI._fan_annulus(bm, arcs, ring_verts)
        side_arcs[name] = arcs
    created_all = [f for fs in new_faces.values() for f in fs]
    bm.faces.index_update(); bm.verts.index_update()
    created_ids = {f.index for f in created_all}
    flipped, unreached = orient_created_faces(created_all, lambda g: g.index not in created_ids)
    # judged on every edge of a created face: its two faces must traverse it
    # in OPPOSITE directions
    ring_faces = {}
    for c in created_all:
        for e in c.edges:
            for g in e.link_faces:
                ring_faces[g.index] = [v.index for v in g.verts]
    order = sorted(ring_faces)
    polys = [ring_faces[i] for i in order]
    only = {k for k, i in enumerate(order) if i in created_ids}
    collar_conflicts = winding_conflicts(polys, only)
    report["winding"] = {"created_faces": len(created_all), "flipped_to_agree": flipped,
                         "unreached": unreached, "conflicting_edges": collar_conflicts}
    strip_ids = [(t_k, [x.index for x in r_]) for t_k, r_ in strip_rings]
    report["weld"] = {"body_loop_vertices": len(loops["body"]), "hand_rim_vertices": len(loops["hand"]),
                      "construction": ("strips: seam loop -> %d rings of %d %s -> rim, "
                                       "zipped by cumulative angle (hand_integration._bridge_ordered); twist = the "
                                       "MEAN signed angular offset of each zip's edges, as the fan's gate measures it; "
                                       "the worst edge is in collar_zip_local_offsets"
                                       % (collar_rings, collar_ring_verts,
                                          "on the ORIGINAL wrist surface" if collar_project == "original"
                                          else "interpolated seam->rim (not projected: the join lies inside a garment)")
                                       if collar_build == "strips" else "fan annulus through one 24-vertex ring"),
                      "ring_vertices": (collar_rings * collar_ring_verts if collar_build == "strips"
                                        else RING_POSITIONS),
                      "faces_created": {k: len(f) for k, f in new_faces.items()},
                      "systematic_twist_deg": twist}

    # --- materials and UVs: the replaced region carries the ORIGINAL wrist ----
    # Everything between the body seam and the new hand's own texture -- the
    # collar, plus the P-8k band that has an EMPTY material slot and zero-area
    # UVs (and the few faces on the DONOR body's material) -- replaces the
    # replay body's original wrist. So it takes the body's material and the UV
    # of the ORIGINAL pre-cut wrist surface, found by casting a ray radially
    # out from the limb axis. The hand's own atlas (its first non-body
    # material) is kept wherever it already is.
    from mathutils.bvhtree import BVHTree
    uv = bm.loops.layers.uv.active
    created = {f for fs in new_faces.values() for f in fs}
    mats = list(body.data.materials)
    body_mat = next(i for i, m in enumerate(mats) if m is not None and m.name == body_material_name)
    hand_atlas = [i for i, m in enumerate(mats) if m is not None and i != body_mat
                  and not m.name.startswith("LB_Beeruz_Body")]
    targets = [f for f in bm.faces if f in created or (f.verts[0].index >= part_start
                                                      and f.material_index not in hand_atlas)]
    tree = BVHTree.FromPolygons([tuple(p) for p in orig["points"]],
                                [tuple(int(i) for i in tri) for tri in orig["tris"]])
    def radial_hit(pnt):
        a_pt = origin + axis * float((pnt - origin) @ axis)
        radial = pnt - a_pt
        rn = float(np.linalg.norm(radial))
        if rn < 1e-9:
            return None
        hit = tree.ray_cast(Vector(a_pt), Vector(radial / rn), 0.25)
        return None if hit[0] is None else (np.array(hit[0]), int(hit[2]))

    islands = orig["islands"]
    island_trees = {}

    def nearest_in_island(k, pnt):
        # every corner of ONE face samples ONE UV island: a corner whose own ray
        # met another island is carried to the nearest point of the face's island
        if k not in island_trees:
            idx = np.where(islands == k)[0]
            island_trees[k] = (idx, BVHTree.FromPolygons(
                [tuple(p) for p in orig["points"]],
                [tuple(int(i) for i in orig["tris"][j]) for j in idx]))
        idx, itree = island_trees[k]
        loc, _n, j, _d = itree.find_nearest(Vector(pnt))
        return np.array(loc), int(idx[j])

    # the ORIGINAL body's whole UV layout, for locating a UV back on the surface
    all_uv = orig["all_tri_uvs"]
    uv_tree = BVHTree.FromPolygons([(float(p[0]), float(p[1]), 0.0) for p in all_uv.reshape(-1, 2)],
                                   [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(all_uv))])

    def locate(c_uv):
        """(UV distance outside the original layout, the 3D place it samples)."""
        loc, _n, j, dist = uv_tree.find_nearest(Vector((float(c_uv[0]), float(c_uv[1]), 0.0)))
        if j is None:
            return float("inf"), None
        w = barycentric(all_uv[j], np.array(loc)[:2])
        return float(dist), w @ orig["points"][orig["all_tris"][j]]

    def map_face(f, hits, k):
        # CONTINUE island k's own parametrisation past its edge: a corner whose ray
        # met another island is expressed in the nearest island-k triangle's
        # barycentric frame, UNCLAMPED. Clamping to the nearest point collapsed
        # seam faces onto the island border (2 degenerate faces, dev 2026-09-26).
        uvs, extrapolated = [], 0
        for l, h in zip(f.loops, hits):
            if h is None or int(islands[h[1]]) != k:
                pnt = h[0] if h is not None else np.array(l.vert.co)
                _loc, j = nearest_in_island(k, pnt)
                h = (pnt, j)
                extrapolated += 1
            w = barycentric(orig["points"][orig["tris"][h[1]]], h[0])
            uvs.append(w @ orig["tri_uvs"][h[1]])
        return uvs, extrapolated

    misses, projected, clamped = 0, 0, 0
    missed_faces = set()
    face_hit = {}
    for f in targets:
        f.material_index = body_mat
        if uv is None:
            continue
        hits = [radial_hit(np.array(l.vert.co)) for l in f.loops]
        centre = radial_hit(np.array(f.calc_center_median()))
        own = centre[0] if centre is not None else np.array(f.calc_center_median())
        # ONE island per face, chosen among the islands its centre and corners met
        # (the centre's first, so it wins ties): the mapping whose UV centroid lies
        # least outside the original layout, then samples nearest the face's own
        # place. Always taking the centre's island carried 2 Right faces past the
        # bake's dilation margin (attempt 7); a 3D-reach proxy made it 5.
        cands = [int(islands[centre[1]])] if centre is not None else []
        cands += [int(islands[h[1]]) for h in hits if h is not None and int(islands[h[1]]) not in cands]
        choice, best = None, None
        for k in cands:
            uvs, extrapolated = map_face(f, hits, k)
            outside, sampled = locate(np.mean(uvs, axis=0))
            score = (max(0.0, outside - UV_MARGIN),
                     float(np.linalg.norm(sampled - own)) if sampled is not None else float("inf"))
            if best is None or score < best:
                choice, best = (uvs, extrapolated), score
        if choice is None:
            misses += len(f.loops)
            missed_faces.add(f)
            continue
        face_hit[f] = centre
        for l, val in zip(f.loops, choice[0]):
            l[uv].uv = (float(val[0]), float(val[1]))
            projected += 1
        clamped += choice[1]

    # BACK-PROJECTION against the ORIGINAL layout, which the new mapping cannot
    # set: each face's STORED UV centroid is located in the original body's UV
    # triangles (the WHOLE body, so a sample on the vest is found as the vest) and
    # carried to the 3D place it samples; that must be the face's own part of the
    # wrist.
    offsets = []
    for f in targets:
        if uv is None or f in missed_faces:
            continue
        c_uv = np.mean([np.array(l[uv].uv, dtype=np.float64) for l in f.loops], axis=0)
        dist, sampled = locate(c_uv)
        if sampled is None or dist > UV_MARGIN:
            offsets.append(None)
            continue
        own = face_hit[f][0] if face_hit[f] is not None else np.array(f.calc_center_median())
        offsets.append(float(np.linalg.norm(sampled - own)) * 1000.0)
    backprojection = backprojection_verdict(offsets)
    # MEASURED FROM WHAT WAS WRITTEN: the stored UVs are read back, a face with a
    # corner the projection missed is MISSING, and the verdict is taken against the
    # ORIGINAL surface's texel density -- a reference the new mapping cannot set.
    faces_uv = []
    for f in targets:
        if uv is None or f in missed_faces:
            faces_uv.append((None, f.calc_area()))
            continue
        pts = [np.array(l[uv].uv, dtype=np.float64) for l in f.loops]
        faces_uv.append((polygon_uv_area(pts), f.calc_area()))
    verdict = uv_collapse_verdict(faces_uv, orig["reference_density"])
    # WHICH faces, so a refusal can be diagnosed rather than retried
    created_set = set(created)
    worst_faces = []
    for f, (uva, sa) in zip(targets, faces_uv):
        if uva is None or not (sa > 0):
            continue
        dens = uva / sa
        if dens < DEGENERATE_DENSITY_FRACTION * orig["reference_density"]:
            cen = np.array(f.calc_center_median())
            worst_faces.append({"kind": "collar" if f in created_set else "part_band",
                                "surface_mm2": round(sa * 1e6, 4), "uv_area": uva,
                                "density_over_reference": round(dens / orig["reference_density"], 5),
                                "station_mm": round(float((cen - origin) @ axis) * 1000.0, 3),
                                "vertices": len(f.verts)})
    report["collar_uv_degenerate_faces"] = worst_faces[:20]
    report["collar_uv"] = {"layer": uv.name if uv is not None else None,
                           "reference_density": orig["reference_density"],
                           "reference_is": ("median texel density (UV area / surface area) of the ORIGINAL "
                                            "arm surface the UVs are projected from, measured before any "
                                            "new face exists"),
                           **verdict,
                           "faces_retextured": len(targets),
                           "collar_faces": len(created),
                           "part_band_faces": len(targets) - len(created),
                           "corners_projected": projected, "ray_misses": misses,
                           "corners_extrapolated_in_face_island": clamped,
                           "original_uv_islands": int(islands.max()) + 1 if len(islands) else 0,
                           "backprojection": backprojection,
                           "body_material": body_material_name,
                           "hand_atlas_materials": [mats[i].name for i in hand_atlas],
                           "rule": ("collar and part band take the body material and the UV of the "
                                    "ORIGINAL pre-cut wrist surface, by a radial ray from the limb axis; "
                                    "all corners of one face from ONE UV island (the island the face "
                                    "centre's ray meets)")}
    if uv is None:
        report["refusals"].append("the body carries no active UV layer: nothing can be textured")
    if misses:
        report["refusals"].append("%d collar/band corners found no original surface" % misses)
    bm.normal_update()
    bm.to_mesh(body.data); bm.free()
    body.data.update()

    # --- weights: part = Hand, ring = mean of its body arc and Hand ----------
    gi = {g.name: g.index for g in body.vertex_groups}
    hand_g = body.vertex_groups.get(side + "Hand") or body.vertex_groups.new(name=side + "Hand")
    hand_g.add(list(range(part_start, part_start + hand_vcount)), 1.0, "REPLACE")
    me = body.data
    acc = {}
    for i in body_loop_idx:
        for g in me.vertices[i].groups:
            acc[g.group] = acc.get(g.group, 0.0) + g.weight / len(body_loop_idx)
    if collar_build == "strips":
        # each ring by its fraction of the way from the seam to the rim
        for t_k, ids in strip_ids:
            for gidx, w in acc.items():
                body.vertex_groups[gidx].add(ids, (1.0 - t_k) * w, "REPLACE")
            hand_g.add(ids, t_k + (1.0 - t_k) * acc.get(hand_g.index, 0.0), "REPLACE")
    else:
        ring_idx = list(range(len(me.vertices) - RING_POSITIONS, len(me.vertices)))
        for gidx, w in acc.items():
            body.vertex_groups[gidx].add(ring_idx, 0.5 * w, "REPLACE")
        hand_g.add(ring_idx, 0.5 + 0.5 * acc.get(hand_g.index, 0.0), "REPLACE")
    report["weights"] = {"part_vertices_to_Hand": hand_vcount, "ring_vertices": RING_POSITIONS,
                         "ring_rule": "half the body seam's mean weights, half Hand",
                         "note": "digits are weighted by the digit-rig step, not here"}

    # --- gates -----------------------------------------------------------------
    fp, ft = HI._world_points(body), HI._triangles(body)
    bmf = bmesh.new(); bmf.from_mesh(body.data)
    bmf.verts.ensure_lookup_table(); bmf.edges.ensure_lookup_table(); bmf.faces.ensure_lookup_table()
    topo = HI._topology(bmf)
    bmf.free()
    new_keys = [k for k in HI._crossing_keys(fp, ft) if k not in base_keys]
    gates = {
        "boundary_edges_not_increased": topo["boundary_edges"] <= base_topo["boundary_edges"] - len(loops["body"]),
        "zero_non_manifold_edges": topo["non_manifold_edges"] <= base_topo["non_manifold_edges"],
        "zero_new_self_intersections": len(new_keys) == 0,
        "zero_degenerate_uv_faces": not verdict["problems"],
        "uv_samples_own_wrist": not backprojection["problems"],
        "twist_within_limit": all(t is not None and t <= TWIST_LIMIT_DEG for t in twist.values()),
        "collar_winding_consistent": collar_conflicts == 0 and unreached == 0,
    }
    report["measured"] = {"topology": topo, "base_topology": base_topo,
                          "new_self_intersections": len(new_keys), "triangles": int(len(ft)),
                          "gates": gates}
    for name, ok in gates.items():
        if not ok:
            report["refusals"].append(name)
    if not report["refusals"]:
        blend = out / "attached.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
        report["candidate"] = {"path": blend.as_posix(), "sha256": _sha(blend)}
        from blender_scripts.authoring import stage_report
        report["stage_report"] = str(stage_report.write_stage_report(
            blend, stage="hand hand_attach",
            extra={"attach": str(out / "attach.json"), "side": side}))
    else:
        diag = out / "REFUSED-attach-diagnostic.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(diag), copy=True)
        report["refused_diagnostic"] = {"path": diag.as_posix(), "sha256": _sha(diag)}
    (out / "attach.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"side": side, "refusals": report["refusals"], "weld": report["weld"]}))
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
