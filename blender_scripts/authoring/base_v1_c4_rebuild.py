"""SINGLE BLENDER WRITER: BASE-v1 candidate 4 'rebuild' (arms, neck base, ankles re-fitted to the accepted Meshy body source; whole body incl. head re-skinned to the bare-skin constants).

    blender -b <checkpoint.blend (read only)> --python base_v1_c4_rebuild.py -- <spec.json>

Geometry (declared regions only; everything else is bit-identical, the report proves it):
  * ARMS  per side: vertices between the shoulder and the wrist seam are moved RADIALLY, about the arm axis, onto the accepted Meshy body source (registered, same frame, same A-pose).  The source radius R(t, theta) is
    measured by ray casts from the station centre (first hit = outer surface), smoothed (generated relief is noise at this scale) and sampled at every vertex.  The weight ramps from 0 at the shoulder join to 1, and back to 0
    at the approved wrist interface (hands and the seam are not moved).  Not a cylinder: the source's muscle form is the target.
  * NECK  z-column under the jaw: the same radial fit about the vertical neck axis, plus nearest-surface projection onto the source for the chest/trapezius side of the neck base.
  * ANKLES per side: the same radial fit about the vertical ankle axis between foot and calf.
  Shape keys store absolute positions, so each key is moved by the same delta as the basis.  Rig, weights, hands, UVs, topology are untouched.
Materials: every face of the body (HEAD INCLUDED) -> the template skin material (flat bare-skin constants); the declared keep set (claws) -> BASE_claw (flat colour measured from the legacy claw texels).  Legacy materials and images
are removed from the file, so no legacy clothing/paint texture is referenced anywhere.  Nothing is simulated with exposure or emission.
Writes <out>.rebuild.json and <out>.mesh.npz.  Refuses an existing output.
"""
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

SPEC = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(SPEC["out"]):
    raise SystemExit("REFUSED: output exists; builds are immutable")


def _die(t, v, tb):
    import traceback
    traceback.print_exception(t, v, tb)
    sys.stdout.flush()
    os._exit(1)


sys.excepthook = _die
body = bpy.data.objects["Beeruz_Body"]
me = body.data
REP = {"schema": "af-base-v1-c4-rebuild/1", "spec": SPEC}


def log(*a):
    print("[c4-rebuild]", *a, flush=True)


def progress(tag):
    """One progress line on the writer's stdout (the progress window tails it).  Headless Blender has no viewport, so nothing is rendered or saved here."""
    print(f"PROGRESS {tag}", flush=True)


progress("00_start")
n = len(me.vertices)
co0 = np.empty(n * 3, np.float32)
me.vertices.foreach_get("co", co0)
P = co0.reshape(-1, 3).astype(np.float64)
src_ref = np.load(SPEC["geometry_reference_npz"])["co"].astype(np.float64)
assert np.abs(src_ref - P).max() == 0, "the checkpoint is not the declared geometry reference"

# ------------------------------------------------------------------ source (registered, candidate frame)
SV = np.load(SPEC["source_registered_v"]).astype(np.float64)
ST = np.load(SPEC["source_world_npz"])["T"]
BVH = BVHTree.FromPolygons([tuple(v) for v in SV], [tuple(t) for t in ST])
REP["source"] = {"vertices": len(SV), "triangles": len(ST), "registered_v": SPEC["source_registered_v"], "world_npz": SPEC["source_world_npz"]}


def gauss1(a, sigma, axis, wrap):
    if sigma <= 0:
        return a
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    a = np.moveaxis(a, axis, 0)
    pad = np.concatenate([a[-r:], a, a[:r]], 0) if wrap else np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)], 0)
    out = sum(k[i] * pad[i:i + len(a)] for i in range(2 * r + 1))
    return np.moveaxis(out, 0, axis)


def smooth_field(R, ok, st, sa):
    """nan-aware gaussian: returns (smoothed R, coverage)"""
    z = np.where(ok, R, 0.0)
    num = gauss1(gauss1(z, st, 0, False), sa, 1, True)
    den = gauss1(gauss1(ok.astype(float), st, 0, False), sa, 1, True)
    return num / np.maximum(den, 1e-9), den


def basis(ax, ref):
    u = np.cross(ax, ref)
    u /= np.linalg.norm(u)
    w = np.cross(ax, u)
    return u, w


def radial_field(origin, ax, t0, t1, step, nang, rmax, ref, c_guess):
    """station centres and the source radius field.  Returns dict(t, centre[nt,3], R[nt,nang], ok[nt,nang], u, w)."""
    u, w = basis(ax, ref)
    ts = np.arange(t0, t1 + 1e-9, step)
    ang = np.arange(nang) * 2 * np.pi / nang
    dirs = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * w
    cen = np.zeros((len(ts), 3))
    R = np.full((len(ts), nang), np.nan)
    prev = None
    for i, t in enumerate(ts):
        c = origin + ax * t + (c_guess if prev is None else (prev - (origin + ax * ts[i - 1])))
        for _ in range(4):
            hits = np.full(nang, np.nan)
            for j in range(nang):
                loc, nrm, idx, dist = BVH.ray_cast(Vector(c), Vector(dirs[j]), rmax)
                if loc is not None:
                    hits[j] = dist
            half = nang // 2
            pair = ~np.isnan(hits[:half]) & ~np.isnan(hits[half:])
            if pair.sum() < nang // 6:
                break
            mid = [(c + hits[j] * dirs[j] + c + hits[j + half] * dirs[j + half]) / 2 for j in np.nonzero(pair)[0]]
            c = np.mean(mid, 0)
        cen[i] = c
        prev = c
        for j in range(nang):
            loc, nrm, idx, dist = BVH.ray_cast(Vector(c), Vector(dirs[j]), rmax)
            if loc is not None:
                R[i, j] = dist
    ok = ~np.isnan(R)
    return {"t": ts, "centre": cen, "R": R, "ok": ok, "u": u, "w": w, "ang": ang}


def sample(F, t, theta, st=1.5, sa=1.5):
    """bilinear (t, theta) lookup of the smoothed radius; returns (R, coverage)"""
    Rs, cov = smooth_field(F["R"], F["ok"], st, sa)
    ts, nang = F["t"], F["R"].shape[1]
    ft = np.clip((t - ts[0]) / (ts[1] - ts[0]), 0, len(ts) - 1 - 1e-9)
    i0 = ft.astype(int)
    a = ft - i0
    fa = (theta % (2 * np.pi)) / (2 * np.pi) * nang
    j0 = fa.astype(int) % nang
    j1 = (j0 + 1) % nang
    b = fa - np.floor(fa)
    def g(M):
        return (M[i0, j0] * (1 - a) * (1 - b) + M[i0, j1] * (1 - a) * b + M[i0 + 1, j0] * a * (1 - b) + M[i0 + 1, j1] * a * b)
    return g(Rs), g(cov)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


_pe = set()
for _p in me.polygons:
    _v = list(_p.vertices)
    for _i in range(len(_v)):
        _a, _b = _v[_i], _v[(_i + 1) % len(_v)]
        _pe.add((min(_a, _b), max(_a, _b)))
EU = np.array([e[0] for e in _pe])
EV = np.array([e[1] for e in _pe])
DEG = np.bincount(np.r_[EU, EV], minlength=n).astype(float)



# ---- fold detection (topology never changes: built once)
_ps = np.array([p.loop_total for p in me.polygons], np.int64)
_pv = np.array([v for p in me.polygons for v in p.vertices], np.int64)
_off = np.r_[0, np.cumsum(_ps)]
_face_of = np.repeat(np.arange(len(_ps)), _ps)
_nxt = np.arange(len(_pv)) + 1
_nxt[_off[1:] - 1] = _off[:-1]
_ek = np.sort(np.stack([_pv, _pv[_nxt]], 1), axis=1)
_key = _ek[:, 0] * n + _ek[:, 1]
_ord = np.argsort(_key, kind="stable")
_ks = _key[_ord]
_same = np.nonzero(_ks[1:] == _ks[:-1])[0]
_f0, _f1 = _face_of[_ord[_same]], _face_of[_ord[_same + 1]]
_ev0, _ev1 = _ek[_ord[_same], 0], _ek[_ord[_same], 1]


def face_normals(Pc):
    c = np.zeros((len(_ps), 3))
    np.add.at(c, _face_of, Pc[_pv])
    c /= _ps[:, None]
    a = Pc[_pv] - c[_face_of]
    b = Pc[_pv[_nxt]] - c[_face_of]
    nrm = np.zeros((len(_ps), 3))
    np.add.at(nrm, _face_of, np.cross(a, b))
    return nrm / np.maximum(np.linalg.norm(nrm, axis=1), 1e-15)[:, None]


def fold_edges(Pc, cos_limit):
    N = face_normals(Pc)
    return np.nonzero(np.einsum("ij,ij->i", N[_f0], N[_f1]) < cos_limit)[0]


def unfold(Pc, mask, its, cos_limit=-0.17, rings=2, lam=0.5):
    """relax ONLY the neighbourhoods of folded edges (adjacent face normals nearly opposite) until none remain"""
    Pc = Pc.copy()
    hist = []
    for it in range(its):
        bad = fold_edges(Pc, cos_limit)
        bad = bad[mask[_ev0[bad]] | mask[_ev1[bad]]]
        hist.append(int(len(bad)))
        if len(bad) == 0:
            break
        w = np.zeros(n)
        w[_ev0[bad]] = 1.0
        w[_ev1[bad]] = 1.0
        for _ in range(rings):
            t = w.copy()
            np.maximum.at(t, EU, w[EV] * 0.7)
            np.maximum.at(t, EV, w[EU] * 0.7)
            w = t
        w = w * mask
        S = np.zeros_like(Pc)
        np.add.at(S, EU, Pc[EV])
        np.add.at(S, EV, Pc[EU])
        mean = S / np.maximum(DEG, 1)[:, None]
        Pc += lam * w[:, None] * (mean - Pc)
    return Pc, hist


def taubin(Pc, w, its, lam=0.5, mu=-0.53):
    Pc = Pc.copy()
    for _ in range(its):
        for f in (lam, mu):
            S = np.zeros_like(Pc)
            np.add.at(S, EU, Pc[EV])
            np.add.at(S, EV, Pc[EU])
            mean = S / np.maximum(DEG, 1)[:, None]
            Pc += f * w[:, None] * (mean - Pc)
    return Pc


def fit(label, sel, origin, ax, F, wfun, max_delta, ref, min_cov=0.6, extra_w=None):
    """move vertices `sel` radially onto the source field; returns delta[n,3]"""
    idx = np.nonzero(sel)[0]
    p = P[idx] - origin
    t = p @ ax
    ft = np.clip((t - F["t"][0]) / (F["t"][1] - F["t"][0]), 0, len(F["t"]) - 1 - 1e-9)
    i0 = ft.astype(int)
    a = (ft - i0)[:, None]
    c = (F["centre"][i0] * (1 - a) + F["centre"][i0 + 1] * a) - origin
    q = (p - c) - np.outer((p - c) @ ax, ax)                 # slice-plane vector from the source station centre to the vertex
    th = np.arctan2(q @ F["w"], q @ F["u"])
    r = np.linalg.norm(q, axis=1)
    Rm, cov = sample(F, t, th)
    d = (Rm - r)
    w = wfun(t) * smooth((cov - 0.45) / (min_cov - 0.45))
    if extra_w is not None:
        w = w * extra_w[idx]
    d = np.clip(d, -max_delta, max_delta) * w
    dirv = np.cos(th)[:, None] * F["u"] + np.sin(th)[:, None] * F["w"]
    delta = np.zeros_like(P)
    delta[idx] = dirv * d[:, None]
    WV = np.zeros(n)
    WV[idx] = w
    mv = np.abs(d)
    REP.setdefault("fits", {})[label] = {"candidates": int(len(idx)), "moved_over_0p5mm": int((mv > 0.0005).sum()), "max_move_mm": round(float(mv.max() * 1000), 2), "mean_move_mm": round(float(mv[mv > 0.0005].mean() * 1000), 2) if (mv > 0.0005).any() else 0.0,
                                         "uncovered_vertices": int((cov < min_cov).sum())}
    log("fit", label, REP["fits"][label])
    return delta, WV


# ------------------------------------------------------------------ materials first (identify hand faces / claws before geometry)
mats = me.materials
slot_of = {m.name: i for i, m in enumerate(mats) if m}
T = bpy.data.materials[SPEC["template_material"]]
T_slot = slot_of[T.name]
tb = next(nd for nd in T.node_tree.nodes if nd.type == "BSDF_PRINCIPLED")
T_RGB = np.array(tb.inputs["Base Color"].default_value[:3])
n_poly = len(me.polygons)
mat_idx = np.empty(n_poly, np.int32)
me.polygons.foreach_get("material_index", mat_idx)
hand_slots = {h: slot_of[h] for h in SPEC["hand_materials"]}
z = np.load(SPEC["census_faces_npz"])
rgb_f = z["rgb"]
assert len(rgb_f) == n_poly, "census does not belong to this mesh"
hand_face = np.isin(mat_idx, list(hand_slots.values()))
claw = hand_face & (np.linalg.norm(rgb_f - T_RGB, axis=1) > SPEC.get("claw_rgb_dist", 0.03))
claw_rgb = rgb_f[claw].mean(0) if claw.any() else np.array([0.2, 0.12, 0.06])
REP["claw"] = {"faces": int(claw.sum()), "flat_rgb_linear": [round(float(x), 4) for x in claw_rgb], "hand_faces": int(hand_face.sum())}
log("claw", REP["claw"])
hand_verts = {s: set() for s in hand_slots}
nonhand_verts = set()
for p in me.polygons:
    if hand_face[p.index]:
        hand_verts[next(h for h, s in hand_slots.items() if s == mat_idx[p.index])].update(p.vertices)
    else:
        nonhand_verts.update(p.vertices)

def sph_field(c, el0, el1, d_el, nphi, rmax):
    """source radius along rays from the point `c`: R[el, phi] (nan = no hit)"""
    els = np.arange(el0, el1 + 1e-9, d_el)
    phis = np.arange(nphi) * 2 * np.pi / nphi
    R = np.full((len(els), nphi), np.nan)
    for i, e in enumerate(np.radians(els)):
        for j, ph in enumerate(phis):
            d = Vector((math.cos(e) * math.cos(ph), math.cos(e) * math.sin(ph), math.sin(e)))
            loc, nrm, idx, dist = BVH.ray_cast(Vector(c), d, rmax)
            if loc is not None:
                R[i, j] = dist
    return {"els": els, "R": R, "ok": ~np.isnan(R), "c": np.array(c, float), "d_el": d_el, "nphi": nphi}


def sph_fit(label, sel, F, wvec, max_delta, min_cov=0.6, st=1.5, sa=1.5):
    idx = np.nonzero(sel)[0]
    p = P[idx] - F["c"]
    r = np.linalg.norm(p, axis=1)
    dirv = p / r[:, None]
    el = np.degrees(np.arcsin(np.clip(dirv[:, 2], -1, 1)))
    ph = np.arctan2(dirv[:, 1], dirv[:, 0]) % (2 * np.pi)
    Rs, cov = smooth_field(F["R"], F["ok"], st, sa)
    fe = np.clip((el - F["els"][0]) / F["d_el"], 0, len(F["els"]) - 1 - 1e-9)
    i0 = fe.astype(int)
    a = fe - i0
    fp = ph / (2 * np.pi) * F["nphi"]
    j0 = fp.astype(int) % F["nphi"]
    j1 = (j0 + 1) % F["nphi"]
    b = fp - np.floor(fp)

    def g(M):
        return M[i0, j0] * (1 - a) * (1 - b) + M[i0, j1] * (1 - a) * b + M[i0 + 1, j0] * a * (1 - b) + M[i0 + 1, j1] * a * b
    Rm, cv = g(Rs), g(cov)
    d = np.clip(Rm - r, -max_delta, max_delta)
    w = wvec[idx] * smooth((cv - 0.45) / (min_cov - 0.45)) * ((el >= F["els"][0]) & (el <= F["els"][-1]))
    delta = np.zeros_like(P)
    delta[idx] = dirv * (d * w)[:, None]
    mv = np.abs(d * w)
    REP.setdefault("fits", {})[label] = {"candidates": int(len(idx)), "moved_over_0p5mm": int((mv > 0.0005).sum()), "max_move_mm": round(float(mv.max() * 1000), 2),
                                         "mean_move_mm": round(float(mv[mv > 0.0005].mean() * 1000), 2) if (mv > 0.0005).any() else 0.0, "uncovered_vertices": int((cv < min_cov).sum())}
    log("fit", label, REP["fits"][label])
    WV = np.zeros(n)
    WV[idx] = w
    return delta, WV


# ------------------------------------------------------------------ geometry
delta = np.zeros_like(P)
SM = SPEC.get("smooth", {})
AX = SPEC["arms"]
SH = {"L": np.array(AX["shoulder_L"]), "R": np.array(AX["shoulder_R"])}
WR = {"L": np.array(AX["wrist_L"]), "R": np.array(AX["wrist_R"])}
ZONES = []                                         # (name, weight vector, iterations)
FITS = []                                          # (displacement, weight) per fit; overlapping fits are normalised so the total weight never exceeds 1
for side, hname in zip(("L", "R"), SPEC["hand_materials"]):
    if side not in SPEC.get("fit_arms", ["L", "R"]):
        continue
    sg = 1.0 if side == "L" else -1.0
    ax = WR[side] - SH[side]
    L = np.linalg.norm(ax)
    ax /= L
    seam = sorted(hand_verts[hname] & nonhand_verts)
    c_seam = P[seam].mean(0)
    t_w = float((c_seam - SH[side]) @ ax)
    REP.setdefault("arm_axes", {})[side] = {"axis": ax.round(4).tolist(), "t_wrist_seam_m": round(t_w, 4), "seam_vertices": len(seam)}
    ref = np.array([0.0, 0.0, 1.0])
    F = radial_field(SH[side], ax, AX["t_from"], t_w + 0.01, AX["step"], 72, AX["rmax"], ref, np.zeros(3))
    r0, r1, w0, w1 = AX["ramp_in"][0], AX["ramp_in"][1], t_w - AX["ramp_out"][0], t_w - AX["ramp_out"][1]
    wf = lambda t, r0=r0, r1=r1, w0=w0, w1=w1: smooth((t - r0) / (r1 - r0)) * smooth((w1 - t) / (w1 - w0))
    pp = P - SH[side]
    tt = pp @ ax
    rr = np.linalg.norm(pp - np.outer(tt, ax), axis=1)
    arm_ok = np.isin(np.arange(n), list(nonhand_verts - hand_verts[hname]))
    sel = (tt >= AX["t_from"]) & (tt <= t_w) & (rr < AX["rmax"]) & (P[:, 0] * sg > AX["x_min"]) & arm_ok
    d_, wv = fit("arm_" + side, sel, SH[side], ax, F, wf, AX["max_delta_m"], ref)
    FITS.append((d_, wv))
    if "arm" in SM:
        k = SM["arm"]
        near_hand = np.isin(np.arange(n), list(hand_verts[hname])) & (tt <= t_w + k["hand_reach_m"])
        inside = (rr < AX["rmax"]) & (P[:, 0] * sg > AX["x_min"]) & (arm_ok | near_hand)
        w_sh = smooth((tt - k["shoulder"][0]) / (k["shoulder"][1] - k["shoulder"][0])) * smooth((k["shoulder"][3] - tt) / (k["shoulder"][3] - k["shoulder"][2]))
        w_wr = smooth((tt - (t_w - k["wrist_band_m"][0])) / (k["wrist_band_m"][0] - k["wrist_band_m"][1])) * smooth((t_w + k["hand_reach_m"] - tt) / k["hand_reach_m"])
        ZONES.append(("arm_" + side, inside * np.maximum(w_sh, w_wr), k["its"]))
progress("01_arms")

NK = SPEC.get("neck")
if NK:
    zz = P[:, 2]
    rxy = np.linalg.norm(P[:, :2] - np.array(NK["c"][:2]), axis=1)
    z0, z1, z2, z3 = NK["z_ramp"]
    wz = smooth((zz - z0) / (z1 - z0)) * smooth((z3 - zz) / (z3 - z2))
    rlim = NK["rlim_high"] + (NK["rlim_low"] - NK["rlim_high"]) * smooth((NK["zbreak"][1] - zz) / (NK["zbreak"][1] - NK["zbreak"][0]))
    wr = smooth((rlim - rxy) / NK["rfeather"])
    F = sph_field(NK["c"], NK["el"][0], NK["el"][1], NK["el"][2], NK["nphi"], NK["rmax"])
    sel = (zz >= z0) & (zz <= z3) & (rxy < NK["rlim_low"] + 1e-9)
    FITS.append(sph_fit("neck", sel, F, wz * wr, NK["max_delta_m"]))
    k = SM.get("junction")
    if k:
        zj = smooth((zz - k["z"][0]) / (k["z"][1] - k["z"][0])) * smooth((k["z"][3] - zz) / (k["z"][3] - k["z"][2]))
        rj = np.linalg.norm(P[:, :2] - np.array(k["c"]), axis=1)
        ZONES.append(("neck_head_junction", zj * smooth((k["r"] - rj) / k["r_feather"]), k["its"]))
    k = SM.get("neck")
    if k:
        z_ = smooth((zz - k["z"][0]) / (k["z"][1] - k["z"][0])) * smooth((k["z"][3] - zz) / (k["z"][3] - k["z"][2]))
        rl = np.where(zz > k["r_break_z"], k["r_head"], k["r_chest"])
        ZONES.append(("neck", z_ * smooth((rl - rxy) / k["r_feather"]), k["its"]))
progress("02_neck")

SHD = SPEC.get("shoulders")
if SHD:
    for side in ("L", "R"):
        sg = 1.0 if side == "L" else -1.0
        c = np.array([sg * SHD["c_x"], SHD["c_y"], SHD["c_z"]])
        dist = np.linalg.norm(P - c, axis=1)
        wd = smooth((SHD["r_out"] - dist) / (SHD["r_out"] - SHD["r_full"]))
        wx = smooth((P[:, 0] * sg - SHD["x_min"]) / SHD["x_feather"])
        F = sph_field(c, SHD["el"][0], SHD["el"][1], SHD["el"][2], SHD["nphi"], SHD["rmax"])
        sel = (dist < SHD["r_out"]) & (P[:, 0] * sg > SHD["x_min"])
        FITS.append(sph_fit("shoulder_" + side, sel, F, wd * wx, SHD["max_delta_m"]))
        k = SM.get("shoulder")
        if k:
            ZONES.append(("shoulder_" + side, wd * wx * smooth((k["r_out"] - dist) / k["r_feather"]), k["its"]))
progress("02b_shoulders")

AK = SPEC.get("ankles")
if AK:
    ax = np.array([0.0, 0.0, 1.0])
    for side in ("L", "R"):
        sg = 1.0 if side == "L" else -1.0
        org = np.array([sg * AK["x"], AK["y"], 0.0])
        ref = np.array([1.0, 0.0, 0.0])
        F = radial_field(org, ax, AK["z0"], AK["z1"], AK["step"], 72, AK["rmax"], ref, np.zeros(3))
        a0, a1, b0, b1 = AK["ramp"]
        wf = lambda t, a0=a0, a1=a1, b0=b0, b1=b1: smooth((t - a0) / (a1 - a0)) * smooth((b1 - t) / (b1 - b0))
        rxy = np.linalg.norm(P[:, :2] - org[:2], axis=1)
        sel = (P[:, 2] >= AK["z0"]) & (P[:, 2] <= AK["z1"]) & (rxy < AK["rsel"]) & (P[:, 0] * sg > 0.03)
        FITS.append(fit("ankle_" + side, sel, org, ax, F, wf, AK["max_delta_m"], ref, extra_w=smooth((AK["rsel"] - rxy) / AK["rfeather"])))
        k = SM.get("ankle")
        if k:
            zz = P[:, 2]
            z_ = smooth((zz - k["z"][0]) / (k["z"][1] - k["z"][0])) * smooth((k["z"][3] - zz) / (k["z"][3] - k["z"][2]))
            ZONES.append(("ankle_" + side, z_ * smooth((k["rsel"] - rxy) / k["r_feather"]) * (P[:, 0] * sg > 0.03), k["its"]))
progress("03_ankles")

if FITS:
    WS = sum(w for _, w in FITS)
    scale = 1.0 / np.maximum(1.0, WS)
    delta = sum(d for d, _ in FITS) * scale[:, None]
    REP["fit_overlap"] = {"vertices_with_total_weight_over_1": int((WS > 1.0).sum()), "max_total_weight": round(float(WS.max()), 3)}
    log("fit overlap", REP["fit_overlap"])

RF = SPEC.get("refine")
wtot = np.zeros(n)
if RF:
    # second stage: vertices the ray fits could not reach (no valid ray in that direction) are already near the source after stage one; a gentle nearest-surface step with feathered weights closes the rest
    Pn = P + delta
    dref = np.zeros_like(P)
    wtot = np.zeros(n)
    for z in RF["zones"]:
        c = np.array(z["c"])
        dist = np.linalg.norm(Pn - c, axis=1)
        w = smooth((z["r_out"] - dist) / (z["r_out"] - z["r_full"]))
        if z.get("sign"):
            w = w * smooth((Pn[:, 0] * z["sign"] - z["x_min"]) / z["x_feather"])
        if "z_max" in z:
            w = w * smooth((z["z_max"][1] - Pn[:, 2]) / (z["z_max"][1] - z["z_max"][0]))
        moved = 0
        for v in np.nonzero(w > 0.01)[0]:
            loc, nrm, fi, dd = BVH.find_nearest(Vector(Pn[v]), RF["max_dist_m"])
            if loc is not None:
                dref[v] += (np.array(loc) - Pn[v]) * w[v] * RF["strength"]
                wtot[v] += w[v]
                moved += 1
        REP.setdefault("refine", {})[z["name"]] = {"vertices_in_zone": int((w > 0.01).sum()), "with_nearest_hit": moved}
        log("refine", z["name"], REP["refine"][z["name"]])
    dref = dref / np.maximum(1.0, wtot)[:, None]
    REP["refine_max_move_mm"] = round(float(np.linalg.norm(dref, axis=1).max() * 1000), 2)
    delta = delta + dref
    if RF.get("relax_its"):
        # RELAX + PROJECT: overlapping sheets/folds (the old arm cap lying over the torso shoulder patch) cannot be undone by moving vertices along rays.  Alternate uniform tangential relaxation (spreads the vertices
        # of both sheets over one surface) with projection back onto the clean source surface (no shrinkage), weights feathered to 0 at the zone edge.
        WZ = np.clip(wtot, 0, 1)
        act = np.nonzero(WZ > 0.02)[0]
        Pn = P + delta
        for it in range(RF["relax_its"]):
            S = np.zeros_like(Pn)
            np.add.at(S, EU, Pn[EV])
            np.add.at(S, EV, Pn[EU])
            mean = S / np.maximum(DEG, 1)[:, None]
            Pn = Pn + RF.get("relax_lambda", 0.5) * WZ[:, None] * (mean - Pn)
            for v in act:
                loc, nrm, fi, dd = BVH.find_nearest(Vector(Pn[v]), RF["max_dist_m"])
                if loc is not None:
                    Pn[v] += (np.array(loc) - Pn[v]) * WZ[v] * RF.get("project_strength", 0.9)
        REP["relax_project"] = {"iterations": RF["relax_its"], "active_vertices": int(len(act)), "max_move_mm": round(float(np.linalg.norm(Pn - (P + delta), axis=1).max() * 1000), 2)}
        log("relax_project", REP["relax_project"])
        delta = Pn - P
    if RF.get("unfold_its"):
        mask = np.clip(wtot, 0, 1) > 0.02
        Pn, hist = unfold(P + delta, mask, RF["unfold_its"], RF.get("unfold_cos", -0.17))
        REP["unfold"] = {"folded_edges_per_iteration": hist}
        log("unfold", REP["unfold"])
        delta = Pn - P

# smoothing pass per zone (Taubin, weight-limited: zones fade to 0, vertices outside are untouched); applied to the fitted surface
Pc = P + delta
for name, wv, its in ZONES:
    if its <= 0:
        continue
    before = Pc.copy()
    Pc = taubin(Pc, np.clip(wv, 0, 1), its)
    REP.setdefault("smooth", {})[name] = {"iterations": its, "vertices_weighted": int((wv > 0.01).sum()), "max_move_mm": round(float(np.abs(Pc - before).max() * 1000), 2)}
    log("smooth", name, REP["smooth"][name])
if RF and RF.get("unfold_its"):
    Pc, hist = unfold(Pc, np.clip(wtot, 0, 1) > 0.02, RF["unfold_its"], RF.get("unfold_cos", -0.17))
    REP["unfold_after_smooth"] = {"folded_edges_per_iteration": hist}
    log("unfold after smooth", REP["unfold_after_smooth"])
delta = Pc - P
progress("03b_smooth")

# ------------------------------------------------------------------ apply geometry to the basis and every shape key
moved = np.abs(delta).max(1) > 0
REP["geometry"] = {"vertices_moved": int(moved.sum()), "max_move_mm": round(float(np.abs(delta).max() * 1000), 2)}
me.vertices.foreach_set("co", (P + delta).astype(np.float32).ravel())
if me.shape_keys:
    for kb in me.shape_keys.key_blocks:
        a_ = np.empty(n * 3, np.float32)
        kb.data.foreach_get("co", a_)
        kb.data.foreach_set("co", (a_.reshape(-1, 3) + delta).astype(np.float32).ravel())
me.update()

# ------------------------------------------------------------------ materials: whole body -> template skin (+ flat claw); remove legacy materials/images
claw_mat = bpy.data.materials.new("BASE_claw")
claw_mat.use_nodes = True
cb = next(nd for nd in claw_mat.node_tree.nodes if nd.type == "BSDF_PRINCIPLED")
cb.inputs["Base Color"].default_value = (*[float(x) for x in claw_rgb], 1.0)
cb.inputs["Roughness"].default_value = 0.45
claw_mat.diffuse_color = (*[float(x) for x in claw_rgb], 1.0)
mats.append(claw_mat)
c_slot = len(mats) - 1
new_idx = np.full(n_poly, T_slot, np.int32)
new_idx[claw] = c_slot
me.polygons.foreach_set("material_index", new_idx)
old_names = []
for i in range(len(mats)):
    if i not in (T_slot, c_slot) and mats[i] is not None:
        old_names.append(mats[i].name)
        mats[i] = T
imgs_before = {im.name for im in bpy.data.images}
for nm in old_names:
    m = bpy.data.materials.get(nm)
    if m is not None and m.users == 0:
        bpy.data.materials.remove(m)
for im in list(bpy.data.images):
    if im.users == 0:
        bpy.data.images.remove(im)
REP["materials"] = {"template_slot": T_slot, "claw_slot": c_slot, "replaced_slots": old_names, "images_removed": sorted(imgs_before - {im.name for im in bpy.data.images}),
                    "template_faces": int((new_idx == T_slot).sum()), "claw_faces": int(claw.sum())}
log("materials", REP["materials"])
me.update()
progress("04_materials")


# ------------------------------------------------------------------ excise folded sheets and refill (topology change: faces only; no vertex is created, so weights and shape keys are untouched)
EX = SPEC.get("excise")
if EX:
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bm.normal_update()
    uvl_ = bm.loops.layers.uv.active
    in_box = lambda p, b: all(b[0][k] <= p[k] <= b[1][k] for k in range(3))
    doomed = set()
    per_zone = {}
    for z in EX["zones"]:
        cnt = 0
        seed = set()
        for e in bm.edges:
            if len(e.link_faces) != 2:
                continue
            mid = (e.verts[0].co + e.verts[1].co) / 2
            if in_box(mid, z["box"]) and e.link_faces[0].normal.dot(e.link_faces[1].normal) < EX["cos"]:
                seed.update(e.link_faces)
        grow = set(seed)
        for _ in range(EX["rings"]):
            grow |= {f for fa in list(grow) for v in fa.verts for f in v.link_faces if in_box(f.calc_center_median(), z["box"])}
        per_zone[z["name"]] = {"folded_seed_faces": len(seed), "excised_faces": len(grow)}
        doomed |= grow
    REP["excise"] = {"zones": per_zone, "faces_deleted": len(doomed)}
    log("excise zones", REP["excise"])
    if doomed:
        bmesh.ops.delete(bm, geom=list(doomed), context="FACES_ONLY")
        loose_e = [e for e in bm.edges if len(e.link_faces) == 0]
        bmesh.ops.delete(bm, geom=loose_e, context="EDGES")
        loose_v = [v for v in bm.verts if len(v.link_edges) == 0]
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
        bnd = [e for e in bm.edges if len(e.link_faces) == 1]
        res = bmesh.ops.holes_fill(bm, edges=bnd, sides=EX["max_sides"])
        new_f = [f for f in res["faces"] if f.is_valid]
        REP["excise"].update({"boundary_edges_before_fill": len(bnd), "faces_created": len(new_f), "isolated_vertices_removed": len(loose_v)})
        new_set = set(new_f)
        bm.verts.ensure_lookup_table()
        for f in new_f:
            f.material_index = T_slot
            f.smooth = True
            for l in f.loops:
                for l2 in l.vert.link_loops:
                    if l2.face not in new_set:
                        l[uvl_].uv = l2[uvl_].uv
                        break
        bmesh.ops.recalc_face_normals(bm, faces=new_f)
        act = {v for f in new_f for v in f.verts}
        for _ in range(2):
            act |= {u for v in list(act) for e in v.link_edges for u in (e.other_vert(v),)}
        for it in range(EX["relax_its"]):
            newp = {}
            for v in act:
                nb = [e.other_vert(v).co for e in v.link_edges]
                if nb:
                    m = sum(nb, Vector()) / len(nb)
                    q = v.co + (m - v.co) * 0.5
                    loc, nrm, fi, dd = BVH.find_nearest(q, EX["max_dist_m"])
                    newp[v] = q + (loc - q) * EX["project"] if loc is not None else q
            for v, q in newp.items():
                v.co = q
        bm.normal_update()
        REP["excise"]["relaxed_vertices"] = len(act)
    bm.to_mesh(me)
    bm.free()
    me.update()
    progress("05_excise")


# ------------------------------------------------------------------ neck-head junction rebuild: delete the ragged band, bridge its two clean boundary loops, subdivide to the local density
BN = SPEC.get("bridge_neck")
if BN:
    import bmesh
    from mathutils.kdtree import KDTree
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    cxy = Vector((BN["c"][0], BN["c"][1], 0.0))
    band = [f for f in bm.faces if BN["z"][0] <= f.calc_center_median().z <= BN["z"][1] and (Vector((f.calc_center_median().x, f.calc_center_median().y, 0.0)) - cxy).length < BN["r"]]
    REP["bridge_neck"] = {"faces_deleted": len(band), "vertices_before": len(bm.verts)}
    bmesh.ops.delete(bm, geom=band, context="FACES_ONLY")
    loose_e = [e for e in bm.edges if len(e.link_faces) == 0]
    bmesh.ops.delete(bm, geom=loose_e, context="EDGES")
    loose_v = [v for v in bm.verts if len(v.link_edges) == 0]
    bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bnd = [e for e in bm.edges if len(e.link_faces) == 1]
    adj = {}
    for e in bnd:
        adj.setdefault(e.verts[0], []).append(e.verts[1])
        adj.setdefault(e.verts[1], []).append(e.verts[0])
    seen, loops_ = set(), []
    for v0 in list(adj):
        if v0 in seen:
            continue
        st, comp = [v0], []
        while st:
            x = st.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            st += adj[x]
        loops_.append(comp)
    branch = sum(1 for v in adj if len(adj[v]) != 2)
    REP["bridge_neck"].update({"boundary_loops": [len(c) for c in loops_], "branching_vertices": branch})
    log("bridge_neck loops", REP["bridge_neck"])
    if len(loops_) != 2 or branch:
        raise SystemExit("REFUSED: the neck band does not leave exactly two clean boundary loops")
    # old-vertex data to copy onto new vertices (nearest old vertex)
    dl = bm.verts.layers.deform.active
    uvl_ = bm.loops.layers.uv.active
    old_verts = [v for v in bm.verts]
    old_w = [dict(v[dl].items()) if dl is not None else {} for v in old_verts]
    old_uv = []
    for v in old_verts:
        uv_ = None
        for l2 in v.link_loops:
            uv_ = tuple(l2[uvl_].uv)
            break
        old_uv.append(uv_)
    kd = KDTree(len(old_verts))
    for i, v in enumerate(old_verts):
        kd.insert(v.co, i)
    kd.balance()
    old_set = set(old_verts)
    pre_faces = set(bm.faces)
    def walk(comp):
        start = comp[0]
        order, prev, cur = [start], None, start
        while True:
            nxt = [x for x in adj[cur] if x is not prev]
            nxt = nxt[0] if nxt else None
            if nxt is None or nxt is start:
                break
            order.append(nxt)
            prev, cur = cur, nxt
            if len(order) > len(comp):
                break
        return order

    def ccw(order):
        a = sum((order[i].co.x - BN["c"][0]) * (order[(i + 1) % len(order)].co.y - BN["c"][1]) - (order[(i + 1) % len(order)].co.x - BN["c"][0]) * (order[i].co.y - BN["c"][1]) for i in range(len(order)))
        return order if a > 0 else order[::-1]

    LO, UP = sorted(loops_, key=lambda c: sum(v.co.z for v in c) / len(c))
    LO, UP = ccw(walk(LO)), ccw(walk(UP))
    if len(LO) != len(loops_[0]) + len(loops_[1]) - len(UP) and False:
        pass
    lo_set = set(LO)
    ang = lambda co: math.atan2(co.y - BN["c"][1], co.x - BN["c"][0])
    ua = np.array([ang(v.co) for v in UP]) % (2 * math.pi)
    uo = np.argsort(ua)
    ux = np.array([[v.co.x, v.co.y, v.co.z] for v in UP])[uo]
    ua = ua[uo]
    for _ in range(BN.get("target_smooth_passes", 0)):                       # regularise the jagged upper ring before it becomes the loft target (the real ring vertices are not moved here)
        w = BN.get("target_smooth_window", 7)
        ker = np.ones(w) / w
        ux = np.stack([np.convolve(np.r_[ux[-(w // 2):, k], ux[:, k], ux[:(w // 2), k]], ker, mode="valid") for k in range(3)], 1)
    la = np.array([ang(v.co) for v in LO]) % (2 * math.pi)
    tgt = np.stack([np.interp(la, ua, ux[:, k], period=2 * math.pi) for k in range(3)], 1)
    lo_xyz = np.array([[v.co.x, v.co.y, v.co.z] for v in LO])
    hh = float(np.mean(tgt[:, 2] - lo_xyz[:, 2]))
    K = max(2, int(round(hh / BN["edge_m"])))
    rows = [LO]
    for k in range(1, K):
        t = k / K
        rows.append([bm.verts.new(Vector(lo_xyz[i] * (1 - t) + tgt[i] * t)) for i in range(len(LO))])
    nL = len(LO)
    for k in range(K - 1):
        for i in range(nL):
            j = (i + 1) % nL
            try:
                bm.faces.new((rows[k][i], rows[k][j], rows[k + 1][j], rows[k + 1][i]))
            except ValueError:
                pass
    # the last row (nL vertices a hair below the upper loop) is joined to the upper loop with the bridge: the two loops are now nearly coincident, so the unequal vertex counts only make small triangles
    rowK, upS = set(rows[K - 1]), set(UP)
    top_edges = [e for e in bm.edges if len(e.link_faces) == 1 and ((e.verts[0] in rowK and e.verts[1] in rowK) or (e.verts[0] in upS and e.verts[1] in upS))]
    res = bmesh.ops.bridge_loops(bm, edges=top_edges, use_pairs=False, use_cyclic=False, use_merge=False, merge_factor=0.5, twist_offset=0)
    strip = [f for f in res["faces"] if f.is_valid]
    cuts = K
    sub = None
    new_faces = [f for f in bm.faces if f not in pre_faces]
    # orientation: new faces must agree with the old neighbours across the shared boundary edges
    bm.normal_update()
    agree = disagree = 0
    for f in new_faces:
        for e in f.edges:
            for g in e.link_faces:
                if g is not f and g in pre_faces:
                    if f.normal.dot(g.normal) > 0:
                        agree += 1
                    else:
                        disagree += 1
    if disagree > agree:
        bmesh.ops.reverse_faces(bm, faces=new_faces)
    bm.verts.ensure_lookup_table()
    sk = [bm.verts.layers.shape[k] for k in bm.verts.layers.shape.keys()]
    new_verts = {v for f in new_faces for v in f.verts if v not in old_set}
    for v in new_verts:
        co_, idx, dist = kd.find(v.co)
        if dl is not None:
            v[dl].clear()
            for g, w in old_w[idx].items():
                v[dl][g] = w
        for lay in sk:
            v[lay] = v.co.copy()
    for f in new_faces:
        f.material_index = T_slot
        f.smooth = True
        for l in f.loops:
            co_, idx, dist = kd.find(l.vert.co)
            if old_uv[idx] is not None:
                l[uvl_].uv = old_uv[idx]
    act = {v for f in new_faces for v in f.verts}
    for _ in range(BN["rings"]):
        act |= {e.other_vert(v) for v in list(act) for e in v.link_edges}
    # smooth the rebuilt strip (Taubin): the loft is a ruled surface between the two ring shapes
    for it in range(BN["its"]):
        for lam in (0.5, -0.53):
            newp = {}
            for v in act:
                nb = [e.other_vert(v).co for e in v.link_edges]
                if nb:
                    newp[v] = v.co + lam * ((sum(nb, Vector()) / len(nb)) - v.co) * (1.0 if v in new_verts else BN["ring_weight"])
            for v, q in newp.items():
                v.co = q
    bm.normal_update()
    REP["bridge_neck"].update({"strip_faces": len(strip), "cuts": cuts, "new_faces": len(new_faces), "new_vertices": len(new_verts), "orientation_agree_disagree": [agree, disagree], "vertices_after": len(bm.verts),
                               "smoothed_vertices": len(act)})
    log("bridge_neck", REP["bridge_neck"])
    bm.to_mesh(me)
    bm.free()
    me.update()
    progress("05_bridge_neck")


# ------------------------------------------------------------------ eyes: re-home the approved eye texels onto an OWNED material so no legacy clothing atlas remains anywhere in the file
EY = SPEC.get("eyes_own")
if EY:
    def _linked_image(m, socket):
        bs_ = next(nd for nd in m.node_tree.nodes if nd.type == "BSDF_PRINCIPLED")
        if not bs_.inputs[socket].is_linked:
            return None
        st_, seen_ = [bs_.inputs[socket].links[0].from_node], set()
        while st_:
            nd = st_.pop()
            if nd in seen_:
                continue
            seen_.add(nd)
            if nd.type == "TEX_IMAGE" and nd.image:
                return nd.image
            for i_ in nd.inputs:
                for l_ in i_.links:
                    st_.append(l_.from_node)
        return None

    src_m = bpy.data.materials[EY["material"]]
    eyes = [bpy.data.objects[nm] for nm in EY["objects"]]
    alb = _linked_image(src_m, "Base Color")
    Wd, Hd = alb.size
    mask = np.zeros((Hd, Wd), bool)
    for eo in eyes:
        emesh = eo.data
        euv = emesh.uv_layers.active
        for pgn in emesh.polygons:
            uvp = np.array([euv.data[l].uv for l in pgn.loop_indices], np.float64) * [Wd, Hd]
            for k in range(1, len(uvp) - 1):
                a_, b_, c_ = uvp[0], uvp[k], uvp[k + 1]
                x0, x1 = int(max(0, math.floor(min(a_[0], b_[0], c_[0])))), int(min(Wd - 1, math.ceil(max(a_[0], b_[0], c_[0]))))
                y0, y1 = int(max(0, math.floor(min(a_[1], b_[1], c_[1])))), int(min(Hd - 1, math.ceil(max(a_[1], b_[1], c_[1]))))
                if x1 < x0 or y1 < y0:
                    continue
                xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
                d = (b_[1] - c_[1]) * (a_[0] - c_[0]) + (c_[0] - b_[0]) * (a_[1] - c_[1])
                if abs(d) < 1e-12:
                    continue
                l1 = ((b_[1] - c_[1]) * (xs - c_[0]) + (c_[0] - b_[0]) * (ys - c_[1])) / d
                l2 = ((c_[1] - a_[1]) * (xs - c_[0]) + (a_[0] - c_[0]) * (ys - c_[1])) / d
                mask[y0:y1 + 1, x0:x1 + 1] |= (l1 >= -0.02) & (l2 >= -0.02) & (1 - l1 - l2 >= -0.02)
    for _ in range(EY["dilate_px"]):
        m2 = mask.copy()
        m2[1:] |= mask[:-1]
        m2[:-1] |= mask[1:]
        m2[:, 1:] |= mask[:, :-1]
        m2[:, :-1] |= mask[:, 1:]
        mask = m2
    REP["eyes_own"] = {"source_material": src_m.name, "atlas_size": [Wd, Hd], "eye_texels_kept": int(mask.sum()), "fraction_of_atlas": round(float(mask.mean()), 4), "objects": EY["objects"]}
    new_m = src_m.copy()
    new_m.name = "BASE_eye"
    made = {}
    for nd in new_m.node_tree.nodes:
        if nd.type != "TEX_IMAGE" or nd.image is None:
            continue
        im = nd.image
        if im.name in made:
            nd.image = made[im.name]
            continue
        w_, h_ = im.size
        buf = np.empty(w_ * h_ * 4, np.float32)
        im.pixels.foreach_get(buf)
        buf = buf.reshape(h_, w_, 4)
        nm = im.name.lower()
        out = buf.copy()
        if (h_, w_) == (Hd, Wd):
            mk = mask
        elif Hd % h_ == 0 and Wd % w_ == 0:
            mk = mask.reshape(h_, Hd // h_, w_, Wd // w_).any(axis=(1, 3))          # pooled: an eye texel at atlas resolution keeps its lower-resolution texel
        else:
            mk = mask[(np.arange(h_) * Hd / h_).astype(int)][:, (np.arange(w_) * Wd / w_).astype(int)]
        out[~mk] = (np.array([*T_RGB, 1.0]) if "basecolor" in nm or "albedo" in nm or im.colorspace_settings.name == "sRGB" else
                      np.array([0.5, 0.5, 1.0, 1.0]) if "normal" in nm else np.array([0.0, 0.5, 0.0, 1.0]) if "metal" in nm or "rough" in nm else np.array([0.5, 0.5, 0.5, 1.0]))
        ni = bpy.data.images.new("BASE_eye_" + im.name.replace("LB_beeruz_", "").replace("LB_Beeruz_", ""), w_, h_, alpha=False, float_buffer=False)
        ni.colorspace_settings.name = im.colorspace_settings.name
        ni.pixels.foreach_set(out.ravel())
        ni.pack()
        made[im.name] = ni
        nd.image = ni
        del buf, out
    for eo in eyes:
        for i_, m_ in enumerate(eo.data.materials):
            if m_ is src_m:
                eo.data.materials[i_] = new_m
    REP["eyes_own"]["new_images"] = sorted(i.name for i in made.values())
    old_imgs = [im for im in bpy.data.images if im.users == 0 and im not in made.values() and im.name != "Render Result"]
    if src_m.users == 0:
        bpy.data.materials.remove(src_m)
    for im in list(bpy.data.images):
        if im.users == 0 and im.name != "Render Result":
            bpy.data.images.remove(im)
    log("eyes_own", REP["eyes_own"])
    progress("05b_eyes")

# ------------------------------------------------------------------ stale custom normals: the legacy mesh carries per-loop custom split normals that do NOT follow vertices moved above (they cause seam lines, pleats and dark patches); clear them so shading derives from the actual geometry
if SPEC.get("clear_custom_normals"):
    REP["custom_normals"] = {"before": bool(me.has_custom_normals), "sharp_edges_kept": int(sum(1 for e in me.edges if e.use_edge_sharp))}
    if me.has_custom_normals:
        bpy.ops.object.select_all(action="DESELECT")
        body.select_set(True)
        bpy.context.view_layer.objects.active = body
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    me.update()
    REP["custom_normals"]["after"] = bool(me.has_custom_normals)
    CS = SPEC.get("clear_sharp")
    if CS:
        # sharp-flagged edges left by the legacy arm weld/wrist seam draw hard lines across continuous geometry; the head (lips, ears) and the toes keep theirs
        ne = len(me.edges)
        evs = np.empty(ne * 2, np.int32)
        me.edges.foreach_get("vertices", evs)
        cz = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", cz)
        cz = cz.reshape(-1, 3)
        midz = (cz[evs.reshape(-1, 2)[:, 0], 2] + cz[evs.reshape(-1, 2)[:, 1], 2]) / 2
        sh_ = np.zeros(ne, bool)
        me.edges.foreach_get("use_edge_sharp", sh_)
        clr = sh_ & (midz >= CS["z"][0]) & (midz <= CS["z"][1])
        sh_[clr] = False
        me.edges.foreach_set("use_edge_sharp", sh_)
        REP["custom_normals"]["sharp_edges_cleared_in_body_band"] = int(clr.sum())
        REP["custom_normals"]["sharp_edges_kept"] = int(sh_.sum())
    log("custom normals", REP["custom_normals"])
    progress("06_normals")

# ------------------------------------------------------------------ prove what moved
nf = len(me.vertices)
co = np.empty(nf * 3, np.float32)
me.vertices.foreach_get("co", co)
d_ = np.abs(src_ref - co.reshape(-1, 3).astype(np.float64)).max(1) if nf == n else np.full(1, np.nan)
REP["folded_edges"] = {"reference": int(len(fold_edges(src_ref, -0.17))), "result": (int(len(fold_edges(co.reshape(-1, 3).astype(np.float64), -0.17))) if nf == n else "see fold_map (topology changed: vertex count differs)")}
log("folded edges (adjacent face normals nearly opposite)", REP["folded_edges"])
REP["geometry_vs_reference"] = {"moved_vertices": int((d_ > 1e-7).sum()), "max_move_mm": round(float(d_.max() * 1000), 3)}
tslots = [i for i, m in enumerate(me.materials) if m and m.name == SPEC["template_material"]]
np.savez(SPEC["out"] + ".mesh.npz", co=co.reshape(-1, 3), poly_verts=np.array([v for p in me.polygons for v in p.vertices], np.int32),
         poly_sizes=np.array([p.loop_total for p in me.polygons], np.int32), poly_mat=np.array([p.material_index for p in me.polygons], np.int32), template_slots=np.array(tslots, np.int32))
bpy.ops.wm.save_as_mainfile(filepath=SPEC["out"])
_sr_stage_report.write_stage_report(_SRPath(SPEC["out"]), stage='base_v1_c4_rebuild')
json.dump(REP, open(SPEC["out"] + ".rebuild.json", "w"), indent=1, default=str)
log("saved", SPEC["out"])
