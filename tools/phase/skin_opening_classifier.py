"""Opening-versus-penetration, attempt 3 (OFFLINE EXPERIMENT; not a live verdict).

Successor to unchanged attempt 2. Input arrays are validated before measuring;
each posed capped surface is checked without dropping its rest-pose partner.
An unverified posed enclosing tube cannot certify OPENING. Closure is a
topological check, not a proof against self-intersection or folded mouths.

Criterion, per VISIBLE SAMPLE of covered skin (never a triangle normal, never a centroid):
  each cloth piece that is a tube (two or more open edge loops, or none) is closed with caps over its open loops, at rest and in the pose.
  A sample is judged against every tube that ENCLOSED it at rest (winding number at rest > HI):
    inside that tube in the pose (winding > HI)                         -> seen through a mouth              -> OPENING
    outside (winding < LO) and the nearest point of the closed surface
        is on a CAP by more than TIE                                    -> it left through the mouth          -> OPENING
    outside and the nearest point is on CLOTH by more than TIE          -> it came through the cloth          -> PENETRATION
    anything between (winding LO..HI, or cap and cloth within TIE)      -> UNDECIDED
  a sample no tube enclosed at rest (covered only by sheets: banner, flap) -> UNDECIDED.
  PENETRATION by any tube wins; else UNDECIDED if any; else OPENING.
Pose verdict (limit unchanged, 1.0 cm2, per view): FAIL if penetration >= limit in a view; UNDECIDED (never clean) if penetration + undecided >= limit; else CLEAN."""
import json, sys
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree
from tools.phase import skin_showthrough as SS

LO, HI, TIE_M, LIMIT = 0.35, 0.65, 0.002, 1.0
PX = SS.PIXEL_M


def points(value, name, count=None, empty=False):
    a = np.asarray(value, dtype=float)
    if a.ndim != 2 or a.shape[1] != 3 or (not empty and not len(a)):
        raise ValueError(name + ': expected a nonempty N x 3 array')
    if count is not None and len(a) != count:
        raise ValueError(name + ': vertex/sample count changed')
    if not np.isfinite(a).all():
        raise ValueError(name + ': coordinates must be finite')
    # Welding uses micrometre-scale integer bins; refuse numeric overflow.
    if a.size and np.abs(a).max() >= np.iinfo(np.int64).max / 1e5 / 2:
        raise ValueError(name + ': coordinates exceed weld integer range')
    return a


def faces(value, name, vertices):
    a = np.asarray(value)
    if a.ndim != 2 or a.shape[1] != 3 or not len(a):
        raise ValueError(name + ': expected nonempty M x 3 indices')
    if a.dtype.kind not in 'iu' or a.min() < 0 or a.max() >= vertices:
        raise ValueError(name + ': indices must be integers within vertex range')
    return a.astype(np.int64, copy=False)


def weld(R):
    key = np.round(R * 1e5).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    return inv.ravel()


def pieces(inv, T):
    parent = np.arange(inv.max() + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b, c in inv[T]:
        ra = find(a); parent[find(b)] = ra; parent[find(c)] = ra
    return np.array([find(a) for a in inv[T[:, 0]]])


def loops(inv, T):
    """open edge loops of a triangle set as lists of DIRECTED edges (a, b) in the triangles' own winding, using original vertex indices"""
    E = {}
    for tri in T:
        for k in range(3):
            a, b = tri[k], tri[(k + 1) % 3]
            E.setdefault((min(inv[a], inv[b]), max(inv[a], inv[b])), []).append((a, b))
    open_e = [v[0] for v in E.values() if len(v) == 1]
    nxt = {}
    for a, b in open_e:
        nxt.setdefault(inv[a], []).append((a, b))
    out, used = [], set()
    for a, b in open_e:
        if (a, b) in used:
            continue
        loop, cur = [], (a, b)
        while cur not in used:
            used.add(cur); loop.append(cur)
            cand = [e for e in nxt.get(inv[cur[1]], []) if e not in used]
            if not cand:
                break
            cur = cand[0]
        out.append(loop)
    return out


def cap(loop, V, rings=6):
    """ring-subdivided cap over one loop, wound to close the surface (each cap triangle runs b -> a on a cloth edge a -> b). -> (vertices, triangles)"""
    ring0 = np.array([V[a] for a, _ in loop]); n = len(ring0); c = ring0.mean(0)
    verts = [ring0]
    for k in range(1, rings):
        verts.append(c + (ring0 - c) * (1 - k / rings))
    P = np.vstack(verts + [c[None]])
    tris = []
    for k in range(rings - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            a2, b2 = a + n, b + n
            tris += [(b, a, a2), (b, a2, b2)]
    last = (rings - 1) * n
    for i in range(n):
        tris.append((last + (i + 1) % n, last + i, len(P) - 1))
    return P, np.array(tris)


def winding(Q, V, T, chunk=400):
    out = np.zeros(len(Q))
    A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    for k in range(0, len(Q), chunk):
        q = Q[k:k + chunk, None, :]
        a, b, c = A[None] - q, B[None] - q, C[None] - q
        la, lb, lc = np.linalg.norm(a, axis=2), np.linalg.norm(b, axis=2), np.linalg.norm(c, axis=2)
        num = np.einsum("ijk,ijk->ij", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("ijk,ijk->ij", a, b) * lc + np.einsum("ijk,ijk->ij", b, c) * la + np.einsum("ijk,ijk->ij", c, a) * lb
        out[k:k + chunk] = np.arctan2(num, den).sum(1) / (2 * np.pi)
    return out


def tri_dist(Q, V, T, chunk=64):
    """EXACT distance from each point to a triangle set, every triangle tested: the minimum of the three edge SEGMENTS and, where the triangle has area and the
    point projects inside it, the distance to its plane.  A degenerate (collinear or point) face is therefore measured as its segments, never as one vertex."""
    if len(T) == 0:
        return np.full(len(Q), np.inf)
    A, B, C = V[T[:, 0]][None], V[T[:, 1]][None], V[T[:, 2]][None]
    N = np.cross(B - A, C - A); nn = np.linalg.norm(N, axis=2)
    area_ok = nn > 1e-14
    Nu = N / np.where(area_ok, nn, 1.0)[..., None]
    out = np.empty(len(Q))

    def seg(P, U0, U1):
        E = U1 - U0; ee = (E * E).sum(2)
        t = np.clip(((P - U0) * E).sum(2) / np.where(ee > 1e-30, ee, 1.0), 0, 1)
        return np.linalg.norm(P - (U0 + E * t[..., None]), axis=2)
    for k in range(0, len(Q), chunk):
        P = Q[k:k + chunk, None, :]
        d = np.minimum(np.minimum(seg(P, A, B), seg(P, B, C)), seg(P, C, A))
        h = ((P - A) * Nu).sum(2); X = P - Nu * h[..., None]                          # projection on the plane
        inside = area_ok & ((np.cross(B - A, X - A) * Nu).sum(2) >= 0) & ((np.cross(C - B, X - B) * Nu).sum(2) >= 0) & ((np.cross(A - C, X - C) * Nu).sum(2) >= 0)
        d = np.where(inside, np.minimum(d, np.abs(h)), d)
        out[k:k + chunk] = d.min(1)
    return out


class Tubes:
    def __init__(self, Rg, Tg):
        Rg = points(Rg, 'rest garment')
        Tg = faces(Tg, 'garment faces', len(Rg))
        self.vertex_count = len(Rg)
        inv = weld(Rg); pc = pieces(inv, Tg)
        self.items = []; self.unverified = []; self.summary = []
        for pid in np.unique(pc):
            T = Tg[pc == pid]; lp = loops(inv, T)
            self.summary.append({"triangles": int(len(T)), "open_loops": len(lp), "loop_sizes": sorted(len(x) for x in lp)})
            if len(lp) == 1 or len(T) < 50:
                self.summary[-1]["used_as"] = "not a tube (sheet or fragment)"
                continue
            ok = self._closed(Rg, T, lp)
            self.summary[-1]["used_as"] = "tube (closed with caps: verified)" if ok else "UNVERIFIED closure: skin near it is undecided"
            (self.items if ok else self.unverified).append((T, lp))

    @staticmethod
    def _closed(V, T, lp):
        """cloth + caps: every welded edge used exactly twice, once in each direction; every loop simple (no vertex twice)"""
        for loop in lp:
            a = [e[0] for e in loop]
            if len(loop) < 3 or loop[-1][1] != loop[0][0] and np.linalg.norm(V[loop[-1][1]] - V[loop[0][0]]) > 1e-5:
                return False
            pos = np.round(np.array([V[x] for x in a]) * 1e5).astype(np.int64)
            if len(np.unique(pos, axis=0)) != len(pos):
                return False
        cv, ct, off = [], [], 0
        for loop in lp:
            P, t = cap(loop, V); cv.append(P); ct.append(t + off); off += len(P)
        allV = np.vstack([V] + cv) if cv else V
        allT = np.vstack([T] + [x + len(V) for x in ct]) if ct else T
        inv = weld(allV); E = {}
        for tri in inv[allT]:
            for k in range(3):
                a, b = int(tri[k]), int(tri[(k + 1) % 3])
                if a == b:
                    return False
                E[(a, b)] = E.get((a, b), 0) + 1
        return all(n == 1 and E.get((b, a)) == 1 for (a, b), n in E.items())

    def surfaces(self, V, items=None):
        V = points(V, 'posed garment', self.vertex_count)
        out = []
        for T, lp in (self.items if items is None else items):
            cv, ct = [], []
            off = 0
            for loop in lp:
                P, t = cap(loop, V); cv.append(P); ct.append(t + off); off += len(P)
            CV = np.vstack(cv) if cv else np.zeros((0, 3)); CT = np.vstack(ct) if ct else np.zeros((0, 3), int)
            allV = np.vstack([V, CV]); allT = np.vstack([T, CT + len(V)]) if len(CT) else T
            valid = self._closed(V, T, lp)
            out.append({"V": V, "T": T, "CV": CV, "CT": CT, "allV": allV, "allT": allT,
                        "closure_valid": valid})
        return out


def classify(Qp, Qr, posed, rest, unverified=()):
    """class per sample: 1 penetration, 2 undecided, 3 opening"""
    Qp = points(Qp, 'posed queries', empty=True)
    Qr = points(Qr, 'rest queries', len(Qp), empty=True)
    if len(posed) != len(rest):
        raise ValueError('rest/pose surface count changed')
    n = len(Qp); pen = np.zeros(n, bool); und = np.zeros(n, bool); enclosed = np.zeros(n, bool)
    for su in unverified:                                         # a tube whose closure could not be verified: nothing near it is called an opening
        und |= tri_dist(Qp, su["V"], su["T"]) <= SS.DEFAULTS["near_m"]
    for sp, sr in zip(posed, rest):
        if not np.array_equal(sp['T'], sr['T']):
            raise ValueError('rest/pose component pairing changed')
        wr = np.abs(winding(Qr, sr["allV"], sr["allT"]))
        m = wr > HI
        und |= (wr > LO) & ~m                                     # not clearly enclosed at rest by this tube
        if not m.any():
            continue
        enclosed |= m
        idx = np.where(m)[0]
        if not sr.get('closure_valid', False) or not sp.get('closure_valid', False):
            und[idx] = True
            continue
        wp = np.abs(winding(Qp[idx], sp["allV"], sp["allT"]))
        out = wp < LO; mid = (wp >= LO) & (wp <= HI)
        und[idx[mid]] = True
        if out.any():
            io = idx[out]
            dc = tri_dist(Qp[io], sp["V"], sp["T"])
            dk = tri_dist(Qp[io], sp["CV"], sp["CT"]) if len(sp["CT"]) else np.full(len(io), np.inf)
            pen[io[dc + TIE_M < dk]] = True
            und[io[np.abs(dc - dk) <= TIE_M]] = True
    und |= ~enclosed
    return np.where(pen, 1, np.where(und, 2, 3))


def run(dump, poses=None, body_shift=None):
    D = Path(dump); g = json.loads((D / "geometry.json").read_text(encoding="utf-8"))
    Rg = points(SS._f32(D / 'rest_driven_V.f32'), 'rest garment')
    Rb = points(SS._f32(D / 'rest_driven_body.f32'), 'rest body')
    Tg = faces(np.asarray(g['triangles']).reshape(-1,3), 'garment faces', len(Rg))
    Tb = faces(np.asarray(g['body_triangles']).reshape(-1,3), 'body faces', len(Rb))
    have = sorted({p.name.split('_driven_body')[0] for p in D.glob('*_driven_body.f32')} - {'rest'})
    poses = list(have if poses is None else poses)
    if not poses or len(set(poses)) != len(poses):
        raise ValueError('pose set must be nonempty and unique')
    # Preflight every requested array before the old measurement can sample it.
    for p in poses:
        points(SS._f32(D / (p+'_driven_V.f32')), p+' garment', len(Rg))
        points(SS._f32(D / (p+'_driven_body.f32')), p+' body', len(Rb))
    base = SS.measure(D, poses=poses)
    if set(base.get('poses', {})) != set(poses):
        raise ValueError('not all requested poses were measured; no complete result is available')
    tubes = Tubes(Rg, Tg); rest_s = tubes.surfaces(Rg)
    V = SS.views(); out = {"pieces": tubes.summary, "tubes": len(tubes.items), "unverified_tubes": len(tubes.unverified), "poses": {}}
    for p, r in base["poses"].items():
        Pg, Pb = SS._f32(D / (p + "_driven_V.f32")), SS._f32(D / (p + "_driven_body.f32"))
        if body_shift is not None:
            Pb = points(body_shift(p, Pb, Pg, Tb, Rb), p+' shifted body', len(Rb))
        through = np.zeros(len(Tb), bool); through[r["_through_index"]] = True
        if body_shift is not None:                               # the synthetic body: recompute which covered triangles are through cloth, as measure() does
            through = shifted_through(D, Rg, Rb, Tg, Tb, Pg, Pb)
            print("   toy: covered triangles now counted through cloth:", int(through.sum()), "(before the push:", len(r["_through_index"]), ")")
        posed_s = tubes.surfaces(Pg); unver_s = tubes.surfaces(Pg, tubes.unverified)
        per = {}
        cache = {}
        for v in V:
            _, d, rr, u = v
            gx, gy, gz, _ = SS._samples(Pg, Tg, rr, u, d)
            bx, by, bz, bt = SS._samples(Pb, Tb, rr, u, d)
            x0, y0 = min(gx.min(), bx.min()), min(gy.min(), by.min())
            W = int((max(gx.max(), bx.max()) - x0) / PX) + 2; H = int((max(gy.max(), by.max()) - y0) / PX) + 2
            gp = ((gy - y0) / PX).astype(np.int64) * W + ((gx - x0) / PX).astype(np.int64)
            bp = ((by - y0) / PX).astype(np.int64) * W + ((bx - x0) / PX).astype(np.int64)
            zg = np.full(W * H, -np.inf); np.maximum.at(zg, gp, gz)
            zb = np.full(W * H, -np.inf); np.maximum.at(zb, bp, bz)
            win = (bz >= zb[bp] - 1e-9) & (bz > zg[bp] + 0.001) & through[bt]
            if not win.any():
                per[v[0]] = [0, 0, 0]; continue
            wi = np.where(win)[0]
            _, first = np.unique(np.stack([bt[wi], bp[wi]], 1), axis=0, return_index=True)      # one sample per (triangle, pixel), as the measurement counts
            si = wi[first]
            Q = np.outer(bx[si], rr) + np.outer(by[si], u) + np.outer(bz[si], d)
            t = Tb[bt[si]]; a, b, c = Pb[t[:, 0]], Pb[t[:, 1]], Pb[t[:, 2]]
            v0, v1, v2 = b - a, c - a, Q - a
            d00, d01, d11 = np.einsum("ij,ij->i", v0, v0), np.einsum("ij,ij->i", v0, v1), np.einsum("ij,ij->i", v1, v1)
            d20, d21 = np.einsum("ij,ij->i", v2, v0), np.einsum("ij,ij->i", v2, v1)
            den = np.maximum(d00 * d11 - d01 * d01, 1e-18)
            bv = (d11 * d20 - d01 * d21) / den; bw = (d00 * d21 - d01 * d20) / den
            Qr = Rb[t[:, 0]] * (1 - bv - bw)[:, None] + Rb[t[:, 1]] * bv[:, None] + Rb[t[:, 2]] * bw[:, None]
            cls = classify(Q, Qr, posed_s, rest_s, unver_s)
            per[v[0]] = [int((cls == 1).sum()), int((cls == 2).sum()), int((cls == 3).sum())]
        cm = (PX * 100) ** 2
        pen = max(per, key=lambda k: per[k][0]); pu = max(per, key=lambda k: per[k][0] + per[k][1]); tot = max(per, key=lambda k: sum(per[k]))
        row = {"whole_through_cm2": round(sum(per[tot]) * cm, 2), "whole_view": tot,
               "penetration_cm2": round(per[pen][0] * cm, 2), "penetration_view": pen,
               "penetration_or_undecided_cm2": round((per[pu][0] + per[pu][1]) * cm, 2), "pu_view": pu,
               "in_whole_view": {"penetration": round(per[tot][0] * cm, 2), "undecided": round(per[tot][1] * cm, 2), "opening": round(per[tot][2] * cm, 2)}}
        row["verdict"] = "FAIL" if row["penetration_cm2"] >= LIMIT else ("UNDECIDED" if row["penetration_or_undecided_cm2"] >= LIMIT else "CLEAN")
        row["old_check_cm2"] = r["through_cloth"]["worst_view_projected_cm2"]
        row['posed_unverified_tubes'] = [i for i,s in enumerate(posed_s) if not s['closure_valid']]
        row['per_view_counts'] = per
        out["poses"][p] = row
    return out


def shifted_through(D, Rg, Rb, Tg, Tb, Pg, Pb):
    o = SS.DEFAULTS
    V = SS.views(); seen_rest = np.zeros(len(Tb), bool)
    for v in V:
        seen_rest |= SS.visible(Rg, Tg, Rb, Tb, v, o["bias_m"])[0]
    tc = Rb[Tb].mean(1)
    hem = cKDTree(Rg[SS._open_edge_vertices(Rg, Tg)]).query(tc)[0]; near = cKDTree(Rg).query(tc)[0]
    covered = (~seen_rest) & (hem >= o["hem_m"]) & (near <= o["near_m"])
    seen = np.zeros(len(Tb), bool)
    for v in V:
        seen |= SS.visible(Pg, Tg, Pb, Tb, v, o["bias_m"])[0]
    Ng = SS._vertex_normals(Pg, Tg); pc = Pb[Tb].mean(1); dist, j = cKDTree(Pg).query(pc)
    signed = np.einsum("ij,ij->i", pc - Pg[j], Ng[j])
    return seen & covered & (signed > o["outside_m"]) & (dist <= o["near_m"])


def push_patch(height_above_hem_m, out_m=0.006, radius_m=0.025, leg_sign=1.0):
    """a body_shift: covered skin within radius of a seed on one lower leg, `height_above_hem_m` above the lowest hem at rest, is moved in the pose to just
    OUTSIDE the nearest posed cloth (cloth point + out_m along the cloth normal): a toy penetration at a chosen distance from the hem"""
    def shift(pose, Pb, Pg, Tb, Rb, Rg=None, Tg=None):
        Rg_, Tg_ = shift.Rg, shift.Tg
        # the seed is skin the CHECK calls covered (not seen at rest, at least hem_m from an open edge), on the lower leg, as close to the hem as `height_above_hem_m`
        # allows: the first version pushed skin that is visible at rest, which the check never judges, so it tested nothing
        o = SS.DEFAULTS; seen_rest = np.zeros(len(Tb), bool)
        for v in SS.views():
            seen_rest |= SS.visible(Rg_, Tg_, Rb, Tb, v, o["bias_m"])[0]
        tc = Rb[Tb].mean(1); hem_tree = cKDTree(Rg_[SS._open_edge_vertices(Rg_, Tg_)])
        covered = (~seen_rest) & (hem_tree.query(tc)[0] >= o["hem_m"]) & (cKDTree(Rg_).query(tc)[0] <= o["near_m"])
        cv = np.unique(Tb[covered]); hd = hem_tree.query(Rb[cv])[0]
        ok = (hd >= height_above_hem_m) & (hd <= height_above_hem_m + 0.02) & (Rb[cv, 1] < 0.45) & (Rb[cv, 0] * leg_sign > 0)
        if not ok.any():
            raise SystemExit("toy: no covered lower-leg skin %.0f to %.0f mm from a hem on this side" % (height_above_hem_m * 1000, height_above_hem_m * 1000 + 20))
        seed = cv[ok][np.argmin(hd[ok])]
        c = np.array([0.0, float(hd[ok].min()), 0.0])
        sel = np.where(np.linalg.norm(Rb - Rb[seed], axis=1) < radius_m)[0]
        # the patch is TRANSLATED as a whole (moving each vertex to its own nearest cloth vertex collapsed it to nothing: the cloth is coarser than the skin), along
        # the direction from the seed to its nearest cloth point, to out_m beyond the cloth there
        d, j = cKDTree(Pg).query(Pb[seed]); dirn = (Pg[j] - Pb[seed]) / max(d, 1e-9)
        P2 = Pb.copy(); P2[sel] = Pb[sel] + dirn * (d + out_m)
        shift.gap_m = float(d)
        shift.info = {"seed_rest": [round(float(x), 3) for x in Rb[seed]], "vertices_moved": int(len(sel)), "seed_distance_from_hem_mm_at_rest": round(float(c[1]) * 1000, 1), "skin_to_cloth_gap_mm_at_seed": round(shift.gap_m * 1000, 1)}
        return P2
    return shift


if __name__ == "__main__" and len(sys.argv) > 4 and sys.argv[4].startswith("toy:"):
    dump, outp, poses = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
    D = Path(dump); g = json.loads((D / "geometry.json").read_text(encoding="utf-8"))
    h = float(sys.argv[4].split(":")[1]); sh = push_patch(h)
    sh.Rg = SS._f32(D / "rest_driven_V.f32"); sh.Tg = np.array(g["triangles"], dtype=np.int64).reshape(-1, 3)
    res = run(dump, poses, body_shift=sh)
    Path(outp).write_text(json.dumps({"dump": dump, "toy": {"pushed_out_m": 0.006, "height_above_hem_m": h, **sh.info}, "LO": LO, "HI": HI, "TIE_M": TIE_M, "limit_cm2": LIMIT, **res}, indent=1), encoding="utf-8")
    print("toy", h, sh.info)
    for p_, r_ in res["poses"].items():
        print("%-20s pen %5.2f (%s) | pen+und %5.2f | whole view: pen %.2f und %.2f open %.2f -> %s" % (p_, r_["penetration_cm2"], r_["penetration_view"], r_["penetration_or_undecided_cm2"],
              r_["in_whole_view"]["penetration"], r_["in_whole_view"]["undecided"], r_["in_whole_view"]["opening"], r_["verdict"]))
    sys.exit(0)

if __name__ == "__main__":
    dump, outp = sys.argv[1], sys.argv[2]
    poses = sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[3] != "all" else None
    res = run(dump, poses)
    Path(outp).write_text(json.dumps({"dump": dump, "LO": LO, "HI": HI, "TIE_M": TIE_M, "limit_cm2": LIMIT, **res}, indent=1), encoding="utf-8")
    print("tubes used:", res["tubes"], "| unverified:", res["unverified_tubes"], "| largest pieces:", sorted(((s["triangles"], s["open_loops"], s.get("used_as", "")[:12]) for s in res["pieces"]), reverse=True)[:5])
    for p, r in res["poses"].items():
        print("%-20s old %5.1f | pen %5.2f (%s) | pen+und %5.2f | whole view: pen %.2f und %.2f open %.2f -> %s" % (p, r["old_check_cm2"], r["penetration_cm2"], r["penetration_view"], r["penetration_or_undecided_cm2"],
              r["in_whole_view"]["penetration"], r["in_whole_view"]["undecided"], r["in_whole_view"]["opening"], r["verdict"]))
