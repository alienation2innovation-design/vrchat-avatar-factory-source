"""Arm candidate lineage A, OFFLINE: carry the garments with the body design.  The garments' design is not changed; only their FIT to the repaired arm:
  * a rigid piece (every vertex on the same bones with the same weights: cuff, armband) stays rigid and keeps its weights; a rigid piece that sits on the wrist transition
    zone is scaled as ONE piece, radially about the forearm axis, by the body's own scale at its level, so it keeps its shape and its clearance;
  * a soft piece takes the body's NEW weights from the nearest body skin, only where the body's weights changed (shoulder, elbow, wrist).
Writes design_<tag>_full.npz (body and garments: positions, weights; joints) and design_<tag>_garments.json.  Usage: python -B a05_garments.py <tag>"""
import json
import sys

import numpy as np

import arm_common as C

TAG = sys.argv[1]
Z = np.load(C.OUT / ("design_%s.npz" % TAG), allow_pickle=True)
PA = np.load(C.OUT.parent / "session" / "candidate" / "parent_arrays.npz", allow_pickle=True)
names = [str(n) for n in PA["bone_names"]]
ix = {n: i for i, n in enumerate(names)}
G, GT, GW = PA["garments_co"].astype(float), PA["garments_tri"].astype(int), PA["garments_W"].astype(float)
Vb, Vb_new, Wb, Wb_new = Z["V_old"], Z["V_new"], Z["W_old"].astype(float), Z["W_new"].astype(float)
Gn, GWn = G.copy(), GW.copy()
# connected pieces of the garment mesh
parent = np.arange(len(G))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a


for t in GT:
    ra, rb, rc = find(t[0]), find(t[1]), find(t[2])
    parent[rb] = ra; parent[rc] = ra
root = np.array([find(i) for i in range(len(G))])
comps = {r: np.where(root == r)[0] for r in np.unique(root)}
# nearest body vertex for every garment vertex (parent positions), in chunks
near_i, near_d = np.zeros(len(G), int), np.zeros(len(G))
for a in range(0, len(G), 500):
    d = np.linalg.norm(G[a:a + 500, None, :] - Vb[None, :, :], axis=2)
    near_i[a:a + 500] = d.argmin(1); near_d[a:a + 500] = d.min(1)
changed_b = np.abs(Wb_new - Wb).sum(1) > 1e-4
rep = {"schema": "lead-arm-candidate-garments/1", "tag": TAG, "pieces": len(comps), "rigid_pieces_on_a_wrist_zone": [], "soft_vertices_reweighted": 0, "rigid_pieces_kept": 0}
rigid = {}
wrist_pieces = set()
OPTS = sys.argv[2:]
METAL_KEEPS_ITS_WEIGHTS = "metal-rigid" in OPTS
CUFF_RIGID = "cuff-rigid" in OPTS or "cuff-ellipse" in OPTS
CUFF_ELLIPSE = "cuff-ellipse" in OPTS
BT = PA["body_tri"].astype(int)
_rel = [o for o in OPTS if o.startswith("relief=")]
Vfit = np.load(C.OUT / _rel[0].split("=", 1)[1], allow_pickle=True)["coarse_body"] if _rel else Vb_new
CUFF_MARGIN = 0.012
mat_names = ["Lord_Z_cloth_green", "Lord_Z_cloth_black", "Lord_Z_cloth_panel", "Lord_Z_gold", "Lord_Z_gem"]
METAL = [3, 4]
vm = np.zeros(len(G), int); vm[GT[:, 0]] = PA["garments_tri_material"]; vm[GT[:, 1]] = PA["garments_tri_material"]; vm[GT[:, 2]] = PA["garments_tri_material"]
OUT_TAG = TAG + ("m" if METAL_KEEPS_ITS_WEIGHTS else "") + ("e" if CUFF_ELLIPSE else ("c" if CUFF_RIGID else ""))
_out = [o for o in OPTS if o.startswith("out=")]
OUT_TAG += _out[0].split("=", 1)[1] if _out else ""
assert not (C.OUT / ("design_%s_full.npz" % OUT_TAG)).exists(), "a design file is written once: a saved version reads it (give out=<suffix>)"
for r, idx in comps.items():
    rigid[r] = bool(np.abs(GW[idx] - GW[idx][0]).max() < 2e-3)
for side in ("Left", "Right"):
    zs, zk, zc = Z["%s_zone_ss" % side], Z["%s_zone_k" % side], Z["%s_zone_cen" % side]
    centre, fd = Z["%s_zone_centre" % side], Z["%s_zone_fd" % side]
    s_from, s_end = float(Z["%s_zone_s_from" % side]), float(Z["%s_zone_s_end" % side])
    sv = (G - centre) @ fd
    rad = np.linalg.norm((G - centre) - np.outer(sv, fd), axis=1)
    inz = (sv > s_from) & (sv < s_end) & (rad < 0.14)
    # the pieces that ride the wrist (short along the arm, wholly inside the zone: the cuff ring, its bezel and its gem) are ONE accessory: scaled together by one factor
    # about one axis, so the cuff keeps its shape; the factor is the smallest that keeps the clearance to the body it had (5th percentile and minimum), found by trial
    cuff = [idx for r, idx in comps.items() if inz[idx].all() and (sv[idx].max() - sv[idx].min()) < 0.06]
    soft = [idx for r, idx in comps.items() if inz[idx].any() and not (inz[idx].all() and (sv[idx].max() - sv[idx].min()) < 0.06)]
    if cuff:
        ci = np.concatenate(cuff)
        wrist_pieces.update(int(i) for i in ci)
        s_mid = (sv[ci].min() + sv[ci].max()) / 2
        c_mid = np.array([np.interp(s_mid, zs, zc[:, j]) for j in range(3)])
        ax_pt = c_mid + np.outer(sv[ci] - s_mid, fd)
        slide = 0.0
        if CUFF_RIGID:
            # the cuff is a bracelet: it rides the FOREARM as one rigid piece and ends short of the wrist hinge, so the hand hinges beyond it instead of through it
            s_hinge = float((Z["%s_new_Hand" % side] - centre) @ fd)
            slide = min(0.0, (s_hinge - CUFF_MARGIN) - float(sv[ci].max()))
            s_mid = s_mid + slide
            c_mid = np.array([np.interp(s_mid, zs, zc[:, j]) for j in range(3)])
            ax_pt = c_mid + np.outer(sv[ci] + slide - s_mid, fd)
            c_old = np.array([np.interp(s_mid - slide, zs, zc[:, j]) for j in range(3)])
            base = G[ci] + fd * slide + (c_mid - (c_old + fd * slide))          # slid along the arm, and kept centred on the arm's own centreline there
            radial = base - ax_pt
            G_cuff_base = base
        else:
            G_cuff_base = G[ci]
            radial = G[ci] - ax_pt
        if CUFF_ELLIPSE:
            # ONE smooth oval scale for the whole cuff, fitted to the skin it sits on (the candidate's final surface, relief included, sampled densely): every direction
            # around the arm gets the gap GAP between the cuff's inner face and the skin; the cuff becomes an oval ring that matches this wrist, on each side separately
            GAP = 0.0016
            e1c = np.cross(fd, [0.0, 1.0, 0.0]); e1c /= np.linalg.norm(e1c); e2c = np.cross(fd, e1c)
            sb = (Vfit - centre) @ fd
            tri_near = BT[((sb[BT] > sv[ci].min() + slide - 0.004) & (sb[BT] < sv[ci].max() + slide + 0.004)).any(1)]
            tri_near = tri_near[(np.linalg.norm(Vfit[tri_near].mean(1) - c_mid, axis=1) < 0.10)]
            bar = np.random.default_rng(7).dirichlet([1, 1, 1], size=(len(tri_near), 24))
            pts = np.einsum("tkc,tcd->tkd", bar, Vfit[tri_near]).reshape(-1, 3)
            ps = (pts - centre) @ fd
            pts = pts[(ps > sv[ci].min() + slide - 0.002) & (ps < sv[ci].max() + slide + 0.002)]
            pq = pts - (c_mid + np.outer((pts - c_mid) @ fd, fd))
            NB = 48
            binof = lambda q_: ((np.arctan2(q_ @ e2c, q_ @ e1c) + np.pi) / (2 * np.pi) * NB).astype(int) % NB
            rb_ = np.zeros(NB); np.maximum.at(rb_, binof(pq), np.linalg.norm(pq, axis=1))
            rq = np.linalg.norm(radial, axis=1); cb = binof(radial)
            rc_ = np.full(NB, np.inf); np.minimum.at(rc_, cb, rq)
            okb = (rb_ > 0) & np.isfinite(rc_)
            ang = (np.arange(NB) + 0.5) / NB * 2 * np.pi - np.pi

            def low(vals, good, upper):
                """harmonics 0..3 fitted to the bins; raised (upper) or lowered until it bounds every bin on the safe side"""
                A_ = np.stack([np.ones(NB)] + [f(k_ * ang) for k_ in (1, 2, 3, 4, 5) for f in (np.cos, np.sin)], 1)
                co_ = np.linalg.lstsq(A_[good], vals[good], rcond=None)[0]
                res = vals[good] - A_[good] @ co_
                co_[0] += float(res.max() if upper else res.min())
                return lambda t_: co_[0] + sum(co_[1 + 2 * j] * np.cos((j + 1) * t_) + co_[2 + 2 * j] * np.sin((j + 1) * t_) for j in range(5))

            skin = low(rb_, okb, True)                                 # the skin's outline under the cuff (its largest radius along the cuff's length, per direction), as a smooth oval
            inner = low(rc_, okb, False)                               # the cuff's own inner face, as a smooth oval
            th_v = np.arctan2(radial @ e2c, radial @ e1c)
            r_new = rq - inner(th_v) + skin(th_v) + GAP                # the cuff keeps its own thickness, rims, bezel and gem; only its ring follows this wrist with one gap all round
            Gn[ci] = ax_pt + radial / np.maximum(rq[:, None], 1e-9) * r_new[:, None]
            GWn[ci] = 0.0; GWn[ci, ix[side + "LowerArm"]] = 1.0
            rc_new = np.full(NB, np.inf); np.minimum.at(rc_new, cb, r_new)
            gap_after = (rc_new[okb] - rb_[okb]) * 1000
            rep["rigid_pieces_on_a_wrist_zone"].append({"side": side, "pieces": len(cuff), "vertices": int(len(ci)), "slid_along_the_arm_mm": round(slide * 1000, 1),
                                                        "fit": "the cuff's ring follows the skin's smooth outline under it (harmonics 0 to 5) with one gap; its own thickness, rims, bezel and gem are kept",
                                                        "ring_mean_radius_mm (before, after)": [round(float(rq.mean()) * 1000, 1), round(float(r_new.mean()) * 1000, 1)],
                                                        "gap_between_cuff_inner_face_and_skin_mm (min, median, max over directions)": [round(float(gap_after.min()), 2), round(float(np.median(gap_after)), 2), round(float(gap_after.max()), 2)],
                                                        "skin_radius_under_it_mm (min, max)": [round(float(rb_[okb].min()) * 1000, 1), round(float(rb_[okb].max()) * 1000, 1)], "weights": "rigid on the lower arm"})
            continue_soft = True
        else:
            continue_soft = False
        if CUFF_ELLIPSE:
            for idx in soft:
                pass
            continue
        local_new = np.where(np.linalg.norm(Vb_new - c_mid, axis=1) < 0.09)[0]
        d_old = np.array([np.linalg.norm(Vb[local_new] - p, axis=1).min() for p in G[ci]])
        chosen = None
        for k in np.arange(1.0, 1.6001, 0.01):
            P_ = G_cuff_base + radial * (k - 1.0)
            d_new = np.array([np.linalg.norm(Vb_new[local_new] - p, axis=1).min() for p in P_])
            ok_ = (d_new.min() >= 0.0014 and np.percentile(d_new, 5) >= 0.0032) if CUFF_RIGID else (d_new.min() >= d_old.min() - 1e-4 and np.percentile(d_new, 5) >= np.percentile(d_old, 5) - 1e-4)   # a slid cuff is fitted to ONE stated clearance on both sides (nearest skin vertex: at least 1.4 mm, 5th percentile 3.2 mm), not to whatever it had where it used to sit
            if ok_:
                chosen = (float(k), d_new)
                break
        assert chosen, "no cuff scale up to 1.6 keeps its clearance"
        Gn[ci] = G_cuff_base + radial * (chosen[0] - 1.0)
        if CUFF_RIGID:
            GWn[ci] = 0.0; GWn[ci, ix[side + "LowerArm"]] = 1.0
        rep["rigid_pieces_on_a_wrist_zone"].append({"side": side, "pieces": len(cuff), "vertices": int(len(ci)), "s_range_mm": [round(float(sv[ci].min()) * 1000, 1), round(float(sv[ci].max()) * 1000, 1)], "scale": round(chosen[0], 3),
                                                    "body_scale_under_it": [round(float(np.interp(sv[ci].min(), zs, zk)), 3), round(float(np.interp(sv[ci], zs, zk).max()), 3)],
                                                    "nearest_body_vertex_mm before (min, p5, median)": [round(float(x) * 1000, 2) for x in (d_old.min(), np.percentile(d_old, 5), np.median(d_old))],
                                                    "nearest_body_vertex_mm after (min, p5, median)": [round(float(x) * 1000, 2) for x in (chosen[1].min(), np.percentile(chosen[1], 5), np.median(chosen[1]))],
                                                    "slid_along_the_arm_mm": round(slide * 1000, 1), "weights": "rigid on the lower arm" if CUFF_RIGID else "unchanged (the piece keeps the lower-arm / hand blend it had)"})
    for idx in soft:
        m = idx[inz[idx]]
        c_at = np.stack([np.interp(sv[m], zs, zc[:, j]) for j in range(3)], 1)
        radial = (G[m] - c_at) - np.outer((G[m] - c_at) @ fd, fd)
        Gn[m] = G[m] + radial * (np.interp(sv[m], zs, zk) - 1.0)[:, None]
for r, idx in comps.items():
    m = idx[(near_d[idx] < 0.035) & changed_b[near_i[idx]]]
    m = np.array([i for i in m if int(i) not in wrist_pieces], int)
    if METAL_KEEPS_ITS_WEIGHTS and np.isin(vm[idx], METAL).mean() > 0.5:
        band = None
        for side in ("Left", "Right"):                                    # a metal band around the upper arm rides the upper arm as one rigid piece (its old weights straddled the OLD joint, which sat under it)
            Js, Je, ud = Z["%s_new_UpperArm" % side], Z["%s_new_LowerArm" % side], Z["%s_ud" % side]
            t = (G[idx] - Js) @ ud; rr = np.linalg.norm((G[idx] - Js) - np.outer(t, ud), axis=1)
            if t.min() > 0.07 and t.max() < float((Je - Js) @ ud) + 0.01 and rr.max() < 0.12:
                band = side
        if band:
            GWn[idx] = 0.0; GWn[idx, ix[band + "UpperArm"]] = 1.0
            rep.setdefault("upper_arm_bands_made_rigid_on_the_upper_arm", []).append({"side": band, "vertices": int(len(idx)), "old_mean_weights": {names[j]: round(float(GW[idx].mean(0)[j]), 2) for j in np.argsort(-GW[idx].mean(0))[:3]}})
            continue
    if METAL_KEEPS_ITS_WEIGHTS and len(m) and np.isin(vm[idx], METAL).mean() > 0.5:      # a metal piece (collar, bands) is not cloth: it keeps the weights it was given and does not stretch with the skin
        rep.setdefault("metal_pieces_left_on_their_weights", []).append(int(len(idx)))
        continue
    if rigid[r]:
        rep["rigid_pieces_kept"] += 1
        continue
    if len(m):
        GWn[m] = Wb_new[near_i[m]]
        rep["soft_vertices_reweighted"] += int(len(m))
# clearance after: nearest NEW body vertex for garment vertices that moved or sit on the arms
chk = np.where(np.linalg.norm(Gn - G, axis=1) > 1e-9)[0]
if len(chk):
    d_new = np.array([np.linalg.norm(Vfit - Gn[i], axis=1).min() for i in chk])
    d_old = near_d[chk]
    rep["moved_garment_vertices"] = int(len(chk)); rep["max_garment_move_mm"] = round(float(np.linalg.norm(Gn - G, axis=1).max()) * 1000, 2)
    rep["nearest_body_vertex_distance_mm"] = {"before_min": round(float(d_old.min()) * 1000, 2), "after_min": round(float(d_new.min()) * 1000, 2), "before_median": round(float(np.median(d_old)) * 1000, 2), "after_median": round(float(np.median(d_new)) * 1000, 2)}
rep["garment_row_sums_min_max"] = [float(GWn.sum(1).min()), float(GWn.sum(1).max())]
keep = {k: Z[k] for k in Z.files if k not in ("V_old", "V_new", "W_old", "W_new", "names")}
np.savez_compressed(C.OUT / ("design_%s_full.npz" % OUT_TAG), body_old=Vb, body_new=Vb_new, body_W_old=Wb.astype(np.float32), body_W_new=Wb_new.astype(np.float32), garments_old=G, garments_new=Gn,
                    garments_W_old=GW.astype(np.float32), garments_W_new=GWn.astype(np.float32), bone_names=np.array(names), **keep)
(C.OUT / ("design_%s_garments.json" % OUT_TAG)).write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
