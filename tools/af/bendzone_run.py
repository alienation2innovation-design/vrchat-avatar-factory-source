"""K2 runner: baseline weight zones + posed bend distribution + counterfactual
scans. ``python -m tools.af.bendzone_run --out <dir>`` (inputs read-only)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from factory.limbs import bendzone as bz
from factory.limbs import lbs_attrib as L
from factory.limbs.bendzone_cf import (Profiles, deform_rows, move_joint, rest_inverses, weights_resplit,
                                       weights_shifted)
from tools.af.bendzone_study import LADDER, SIDES, SideStudy, bone_names

WORK = Path("C:/Projects/vrchat-avatar-factory/builds/_work/lord-z-replay-r1")
SKIN = WORK / "b10-skin" / "b49d6ae0-skin.npz"
VERIFY = WORK / "verify-b49d6ae0-20260929T124801Z"
DUMP = VERIFY / "unity-parity" / "play-probe-report-pose-transforms.json"
REPLAY = VERIFY / "play-render-ladder" / "replay.json"
CROSS_LO = 80.0


class Setup:
    """Everything fixed across evaluations for one side."""

    def __init__(self, sk, tris, side, dump, mp):
        self.side = side
        self.st = SideStudy(sk, side, tris["Beeruz_Body"], tris[side + "ForearmCuff"])
        st = self.st
        self.dump, self.mp, self.rest = dump, mp, sk["rest"]
        self.rest_inv = rest_inverses(self.rest)
        self.rows = np.where((st.r < 120.0) & (st.s > -10.0) & (st.s < st.s_end + 40.0))[0]
        self.pos = -np.ones(len(st.co_mm), int)
        self.pos[self.rows] = np.arange(len(self.rows))
        cr = (st.r < 120.0) & (st.s > CROSS_LO) & (st.s < st.s_end + 40.0)
        keep = cr[st.tris_body].all(axis=1)
        self.tris_x = st.tris_body[keep]
        self.tris_c = st.tris_cuff
        ein = (st.s > 100.0) & (st.s < 300.0) & (st.r < 120.0)
        self.tris_e = st.tris_body[ein[st.tris_body].all(axis=1)]
        self.tang = bz.centreline_tangent(st.cl, st.centres)
        self.prof = {"body": Profiles(st, "body"), "cuff": Profiles(st, "cuff")}
        self.rest_g = bz.ring_girth(st.co_mm, st.rings)
        self.elbow_rings = np.where((st.centres > 80.0) & (st.centres < st.s_end - 50.0))[0]
        self.rest_cross = self._cross(st.co_mm, self.cuff_rest_mm())
        self.worlds_cache = {}

    def cuff_rest_mm(self):
        return self.st.cuff.co * 1000.0

    def _cross(self, body_mm, cuff_mm):
        b = body_mm[self.tris_x]
        c = cuff_mm[self.tris_c]
        return {"cuff_body": bz.tri_pairs_crossing(c, b),
                "body_self": bz.self_crossing_pairs(body_mm, self.tris_x)}

    def worlds(self, pose):
        if pose not in self.worlds_cache:
            self.worlds_cache[pose] = L.posed_worlds(self.dump, self.dump["poses"][pose], self.mp, self.rest)
        return self.worlds_cache[pose]

    def carry(self, worlds):
        n = bone_names(self.side)["U"]
        return worlds[n][:3, :3] @ self.rest[n][:3, :3].T

    def points(self, worlds, rest_inv, Wb=None, Wc=None):
        """Posed body (rows only, full array elsewhere = rest) and cuff, mm."""
        st = self.st
        Wb = st.body.W if Wb is None else Wb
        Wc = st.cuff.W if Wc is None else Wc
        P = st.co_mm.copy()
        P[self.rows] = deform_rows(st.body.co[self.rows], Wb[self.rows], st.body.cols, worlds, rest_inv) * 1000.0
        C = deform_rows(st.cuff.co, Wc, st.cuff.cols, worlds, rest_inv) * 1000.0
        return P, C

    def measure(self, P, C, worlds, cross=True, with_centroid=False):
        st = self.st
        R = self.carry(worlds)
        swing, total = bz.ring_swing_profile(st.co_mm, P, st.rings, st.area, R, self.tang)
        zone = bz.bend_zone(st.centres, swing, plateau_window=(st.s_end - 45.0, st.s_end - 8.0))
        out = {"swing": zone, "rotation_total_plateau_deg": float(np.nanmedian(
            total[(st.centres > st.s_end - 45.0) & (st.centres < st.s_end - 8.0)]))}
        pl = zone["plateau_deg"]
        if zone["bends"]:
            run = np.maximum.accumulate(np.nan_to_num(swing, nan=0.0))
            out["bend_done_at_cuff_rim"] = float(np.interp(st.cuff_rim["p1"], st.centres, run) / pl)
        g = bz.ring_girth(P, st.rings) / self.rest_g
        ge = g[self.elbow_rings]
        out["elbow_girth_min"] = float(np.nanmin(ge))
        out["elbow_girth_min_at"] = float(st.centres[self.elbow_rings][int(np.nanargmin(ge))])
        if with_centroid:
            Cr = bz.ring_centroids(st.co_mm, st.rings, st.area)
            Cp = bz.ring_centroids(P, st.rings, st.area)
            th = bz.added_bend_profile(Cr, Cp, R, half=3)
            out["centroid"] = bz.bend_zone(st.centres, th, plateau_window=(st.s_end - 45.0, st.s_end - 8.0))
        out["edge_stretch"] = bz.edge_stretch(st.co_mm, P, self.tris_e)
        if cross:
            x = self._cross(P, C)
            out["cuff_body_pairs"] = x["cuff_body"]
            out["body_self_pairs"] = x["body_self"]
        return out, swing


def load_all():
    z = np.load(SKIN)
    tris = {k[:-6]: z[k] for k in z.files if k.endswith("__tris")}
    sk = L.load_skin(SKIN, SKIN.with_suffix(".json"))
    dump = L.load_dump(DUMP)
    rep = json.loads(REPLAY.read_text(encoding="utf-8"))
    mp = L.mapping(dump, sk["rest"], rep["mapping"])
    return sk, tris, dump, rep, mp


def zones_for(sset):
    """Weight zones, body and cuff, per the mission (item 1)."""
    st = sset.st
    n = bone_names(st.side)
    keys = ["U", "Z", "Z1", "L", "H"]
    names = [n[k] for k in keys] + ["other"]

    def table(sk, s, mask):
        cen, mem = bz.bin_members(s, mask, 0.0, st.s_end + 12.0, half=4.0)
        cols = [sk.col(n[k]) for k in keys]
        oth = 1.0 - np.sum(cols, axis=0)
        W = np.stack(cols + [oth], axis=1)
        return cen, mem, bz.ring_weight_table(W, mem), W

    out = {"names": names}
    for label, sk, s, mask in (("body", st.body, st.s, st.arm_mask),
                               ("cuff", st.cuff, st.cs, np.ones(len(st.cs), bool))):
        cen, mem, tab, W = table(sk, s, mask)
        cnt = np.array([len(m) for m in mem])
        tab = np.where((cnt >= 3)[:, None], tab, np.nan)
        z = bz.weight_zones(cen, tab, names, n["U"])
        # vertex-level rigid extent: the first vertex (proximal to distal) whose UpperArm weight < 0.99
        wu = sk.col(n["U"])
        m_ok = mask & (s > 0.0)
        below = m_ok & (wu < 0.99) & (s > (z["rigid_start"] or 0.0))
        z["first_nonrigid_vertex"] = float(s[below].min()) if below.any() else None
        # the leftover: where does UpperArm weight last exceed 0.01
        z["U_last_above_0.01"] = float(s[m_ok & (wu > 0.01)].max()) if (m_ok & (wu > 0.01)).any() else None
        # the forearm chain's own extent: first vertex where any non-UpperArm chain weight exceeds 0.01
        ch = sum(sk.col(n[k]) for k in ("Z", "Z1", "L"))
        z["chain_first_above_0.01"] = float(s[m_ok & (ch > 0.01)].min()) if (m_ok & (ch > 0.01)).any() else None
        z["chain_full_above_0.99"] = float(s[m_ok & (ch > 0.99)].min()) if (m_ok & (ch > 0.99)).any() else None
        z["centres"] = cen.tolist()
        z["table"] = np.round(np.where(np.isfinite(tab), tab, -1.0), 4).tolist()
        dom = np.array(names)[np.nanargmax(np.where(np.isfinite(tab), tab, -1.0), axis=1)]
        z["dominant"] = dom.tolist()
        out[label] = z
    out["bones_s"] = st.bone_s
    out["cuff_rim"] = st.cuff_rim
    out["Lu_mm"], out["Lf_mm"] = st.Lu, st.Lf
    return out


def _js(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def baseline(setups, dump, rep, mp):
    """Skinner revalidation + posed bend distribution over the whole ladder."""
    out = {"validation": {}, "poses": {}}
    rest = list(setups.values())[0].rest
    out["validation"]["mapping"] = {"rest_residual_mm": mp["rest_residual_mm"], "agrees_with_replay": mp["agrees_with_replay"]}
    for side, S in setups.items():
        st = S.st
        wr = dump["poses"]["rest"]
        w_rest = S.worlds("rest")
        P0, C0 = S.points(w_rest, S.rest_inv)
        d = np.linalg.norm(P0 - st.co_mm, axis=1)[S.rows]
        # exactly-identity check: bones at their own rest matrices
        wI = {n: M for n, M in rest.items()}
        P1, C1 = S.points(wI, S.rest_inv)
        d1 = np.linalg.norm(P1 - st.co_mm, axis=1)[S.rows]
        out["validation"].setdefault("rest_cross_pairs", {})[side] = S.rest_cross
        out["validation"][side] = {"rest_from_dump_max_mm": float(d.max()), "rest_identity_max_mm": float(d1.max()),
                                   "cuff_rest_from_dump_max_mm": float(np.linalg.norm(C0 - st.cuff.co * 1000.0, axis=1).max())}
        # wrist girth versus the replay, over the ladder
        wm = L.wrist_members(st.body, rest, side)
        wrest = L.slice_girths(st.body.co, wm)
        diffs = []
        for lab, pose in LADDER.items():
            w = S.worlds(pose)
            Pfull = st.body.deform(w)
            g = float(np.nanmin(L.slice_girths(Pfull, wm) / wrest))
            ref = rep["poses"][pose]["sides"][side]["wrist_min_girth_ratio"]
            diffs.append(abs(g - ref))
        out["validation"][side]["wrist_girth_vs_replay_worst_abs_diff"] = float(max(diffs))
    for lab, pose in LADDER.items():
        out["poses"][str(lab)] = {}
        for side, S in setups.items():
            w = S.worlds(pose)
            P, C = S.points(w, S.rest_inv)
            m, sw = S.measure(P, C, w, cross=True, with_centroid=True)
            # replay cross-check: the replay's own body/garment pair counts
            m["replay_crossing_pairs"] = rep["poses"][pose]["garments"][side + "ForearmCuff"]["crossing_pairs"]
            m["swing_profile"] = {"s": S.st.centres.tolist(), "deg": [None if not np.isfinite(x) else round(float(x), 3) for x in sw]}
            out["poses"][str(lab)][side] = m
    return out


def scan(setups, poses=(45, 90, 120), cs=(140, 160, 180, 200, 220, 240), Ls=(30, 60, 90, 120, 160),
         ds=(-60, -40, -20, 20, 40, 60), progress=True):
    res = {"a_resplit": [], "b_joint": [], "today_fit": {}}
    for side, S in setups.items():
        st = S.st
        prof = S.prof["body"]
        # fit today's rule to a smoothstep (c0, L0) on the proximal share
        cen, pu = prof.centres, prof.pu_bins
        ok = np.isfinite(pu)
        best = None
        for c in np.arange(150, 280, 1.0):
            for Lw in np.arange(10, 200, 2.0):
                err = float(np.mean((bz.proximal_share(cen[ok], c, Lw) - pu[ok]) ** 2))
                if best is None or err < best[0]:
                    best = (err, c, Lw)
        res["today_fit"][side] = {"c0": best[1], "L0": best[2], "rms": best[0] ** 0.5}
        # neutral surface identity for the counterfactual weights (rest bones = exactly rest)
        wI = {n: M for n, M in S.rest.items()}
        pre = {}
        for pl in poses:
            pre[pl] = S.worlds(LADDER[pl])
        c0, L0 = best[1], best[2]
        configs = [("a", c, Lw) for c in cs for Lw in Ls] + [("a", c0, L0)]
        t0 = time.time()
        for kind, c, Lw in configs:
            Wb = weights_resplit(st, "body", prof, c, Lw)
            # rows outside the arm region keep today's weights (torso vertices project onto the extended ends)
            Wb[~st.arm_mask] = st.body.W[~st.arm_mask]
            Wc = weights_resplit(st, "cuff", S.prof["cuff"], c, Lw)
            Pn, _ = S.points(wI, S.rest_inv, Wb, Wc)
            ident = float(np.linalg.norm(Pn - st.co_mm, axis=1)[S.rows].max())
            row = {"side": side, "c": float(c), "L": float(Lw), "rest_identity_max_mm": ident,
                   "weights_total_dev": float(np.abs(Wb.sum(axis=1) - st.body.W.sum(axis=1)).max()), "poses": {}}
            for pl in poses:
                P, C = S.points(pre[pl], S.rest_inv, Wb, Wc)
                m, _ = S.measure(P, C, pre[pl])
                row["poses"][str(pl)] = m
            res["a_resplit"].append(row)
        for d in (0,) + tuple(ds):
            Wb = weights_shifted(st, "body", prof, d)
            Wb[~st.arm_mask] = st.body.W[~st.arm_mask]
            Wc = weights_shifted(st, "cuff", S.prof["cuff"], d)
            w0, r0 = move_joint(wI, S.rest, side, d)
            ri = rest_inverses(r0)
            Pn, _ = S.points(w0, ri, Wb, Wc)
            ident = float(np.linalg.norm(Pn - st.co_mm, axis=1)[S.rows].max())
            row = {"side": side, "d": float(d), "rest_identity_max_mm": ident,
                   "weights_total_dev": float(np.abs(Wb.sum(axis=1) - st.body.W.sum(axis=1)).max()), "poses": {}}
            for pl in poses:
                w, r = move_joint(pre[pl], S.rest, side, d)
                P, C = S.points(w, rest_inverses(r), Wb, Wc)
                m, _ = S.measure(P, C, w)
                row["poses"][str(pl)] = m
            res["b_joint"].append(row)
        if progress:
            print(side, "scan done in %.0fs" % (time.time() - t0), flush=True)
    return res


def cf_curves(setups, pose=90, c=180.0, length=90.0, d=-40.0):
    """Swing profiles of two chosen counterfactuals at one pose (for the
    diagrams): (a) weights only (c, L) and (b) the joint moved by d."""
    out = {}
    wI = {n: M for n, M in list(setups.values())[0].rest.items()}
    for side, S in setups.items():
        st = S.st
        w = S.worlds(LADDER[pose])
        Wb = weights_resplit(st, "body", S.prof["body"], c, length)
        Wb[~st.arm_mask] = st.body.W[~st.arm_mask]
        Wc = weights_resplit(st, "cuff", S.prof["cuff"], c, length)
        P, C = S.points(w, S.rest_inv, Wb, Wc)
        _, sa = S.measure(P, C, w, cross=False)
        Wb2 = weights_shifted(st, "body", S.prof["body"], d)
        Wb2[~st.arm_mask] = st.body.W[~st.arm_mask]
        Wc2 = weights_shifted(st, "cuff", S.prof["cuff"], d)
        w2, r2 = move_joint(w, S.rest, side, d)
        P2, C2 = S.points(w2, rest_inverses(r2), Wb2, Wc2)
        _, sb = S.measure(P2, C2, w2, cross=False)
        conv = lambda a: [None if not np.isfinite(x) else round(float(x), 3) for x in a]
        out[side] = {"a": {"s": st.centres.tolist(), "deg": conv(sa), "c": c, "L": length},
                     "b": {"s": st.centres.tolist(), "deg": conv(sb), "d": d}}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-scan", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sk, tris, dump, rep, mp = load_all()
    setups = {side: Setup(sk, tris, side, dump, mp) for side in SIDES}
    res = {"schema": bz.SCHEMA, "inputs": {"skin": sk["provenance"], "dump": {"path": dump["path"], "sha256": dump["sha256"]},
                                            "replay": REPLAY.as_posix()},
           "zones": {s: zones_for(S) for s, S in setups.items()}}
    (out / "zones.json").write_text(json.dumps(res, indent=1, default=_js) + "\n", encoding="utf-8", newline="\n")
    base = baseline(setups, dump, rep, mp)
    res["baseline"] = base
    (out / "baseline.json").write_text(json.dumps(res, indent=1, default=_js) + "\n", encoding="utf-8", newline="\n")
    print("baseline written", flush=True)
    if not a.no_scan:
        res["scan"] = scan(setups)
        (out / "scan.json").write_text(json.dumps(res, indent=1, default=_js) + "\n", encoding="utf-8", newline="\n")
        print("scan written", flush=True)
        (out / "cf-curves-90.json").write_text(json.dumps(cf_curves(setups), indent=1, default=_js) + "\n",
                                               encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
