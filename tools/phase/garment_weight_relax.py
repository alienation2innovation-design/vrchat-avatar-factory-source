"""Bounded skin-weight relaxation of a garment HOST (trousers) at the places it is measured to stretch (avatar-agnostic, numpy + scipy; the Blender writer is garment_weight_apply.py).

    python -m tools.phase.garment_weight_relax <spec.json>
spec = {garment_npz (tools/phase/garment_dump.py), poses_npz (per-pose bone matrices + posed body: 'mats','pose_names','bone_names','BV','BF'), host_toggle, out_npz, report,
        poses: {pose name: {host corrective key: weight}},      the poses and the corrective weights the controller drives at them
        frozen_band_m (default 0.05, |x| around the symmetry plane), rings (3), iterations (10), lam (0.5), stretch_threshold (2.0), min_rest_edge_m (0.005),
        relift: {zones_npz: npz of {corrective key: (N,) zone mask}, poses: {corrective key: pose it is measured at}} optional (the zones are the product's own, never defaults)}

WHY (measured on the exact candidate, Unity dump + offline model validated against it): the edges that stretch beyond 2x in sit / crouch sit on SHARP weight transitions (L1 weight difference across them 0.31 against 0.04 for the rest
of the cloth: Hips -> UpperLeg at the hip band, UpperLeg -> LowerLeg at the knee).  Raising a corrective's strength does not touch them (a 150% hip corrective changed nothing).  What the data supports is to soften the transition:

    1. DEFECT vertices = every host vertex on an edge whose posed/rest length ratio exceeds the threshold in ANY listed pose (edges shorter than min_rest_edge_m at rest are float noise and are excluded from the ratio).
    2. ZONE = the defect vertices grown by `rings` mesh rings, host only, minus the FROZEN BAND around the symmetry plane: the crotch seam is where the two legs part, a single-leg pose stretches it by construction, and
       relaxing it makes a one-leg raise worse (measured: 3.19x -> 4.4x), so it keeps its weights exactly.
    3. Laplacian relaxation of the weight rows inside the zone (lam toward the neighbour mean, `iterations` times); a leg bone never gains weight on the opposite half of the body; at most 4 influences; rows renormalised.
Rest positions are untouched (skinning is the identity at rest), so the standing appearance is exact; the host's correctives are re-lifted out of the body against the NEW weights by joint_correctives.lift_violators."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.phase import skin_opt as SO  # noqa: E402


class Model:
    """the garment host as the skinning arithmetic sees it: LBS(V0 + sum_k w_k * corr_k, W, mats[pose])"""

    def __init__(self, spec):
        g = np.load(spec["garment_npz"])
        d = np.load(spec["poses_npz"])
        from tools.phase import unity_pose_dump_to_npz as UP
        self.pose_source = UP.require_unity_poses(d, bool(spec.get("allow_offline_poses")), "garment_weight_relax")
        self.bone_names = [str(x) for x in g["bone_names"]]
        bd = [str(x) for x in d["bone_names"]]
        self.pose_names = [str(x) for x in d["pose_names"]]
        self.mats = d["mats"][:, [bd.index(n) for n in self.bone_names]]
        self.BV, self.BF = d["BV"], d["BF"]
        self.V0 = g["V"].astype(float)
        self.F = g["F"]
        self.host = g["own:" + spec["host_toggle"]].astype(bool)
        self.W0 = g["W"].astype(float)
        self.corr = {k[5:]: g[k].astype(float) for k in g.files if k.startswith("corr:")}
        self.pose_weights = spec["poses"]
        n = len(self.V0)
        e = np.unique(np.sort(np.vstack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]), axis=1), axis=0)
        self.E = e[self.host[e[:, 0]] & self.host[e[:, 1]]]
        self.rest_len = np.linalg.norm(self.V0[self.E[:, 0]] - self.V0[self.E[:, 1]], axis=1)
        self.keep = self.rest_len > float(spec.get("min_rest_edge_m", 0.005))
        self.A = sp.coo_matrix((np.ones(len(self.E) * 2), (np.r_[self.E[:, 0], self.E[:, 1]], np.r_[self.E[:, 1], self.E[:, 0]])), shape=(n, n)).tocsr()

    def posed(self, W, pose, keys=None):
        k = keys if keys is not None else self.corr
        hd = sum(float(v) * k[n] for n, v in self.pose_weights.get(pose, {}).items())
        P, _ = SO.lbs(self.V0 + hd, W, self.mats[self.pose_names.index(pose)][None])
        return P[0]

    def stretch(self, P):
        s = np.linalg.norm(P[self.E[:, 0]] - P[self.E[:, 1]], axis=1) / np.maximum(self.rest_len, 1e-9)
        return np.where(self.keep, s, 1.0)


def defect_vertices(m: Model, W, threshold=2.0):
    bad = np.zeros(len(m.V0), bool)
    for p in m.pose_weights:
        k = np.where(m.stretch(m.posed(W, p)) > threshold)[0]
        bad[m.E[k].ravel()] = True
    return bad


def relax_weights(m: Model, W0, defect, *, frozen_band_m=0.05, rings=3, iterations=10, lam=0.5, max_influences=4, left_bone="LeftUpperLeg"):
    """(new weights, zone mask).  See the module docstring for the rules."""
    free = np.abs(m.V0[:, 0]) > frozen_band_m
    seed = defect & free
    zone = seed.copy()
    for _ in range(rings):
        zone = zone | ((m.A @ zone.astype(float)) > 0)
    zone &= m.host & free
    deg = np.asarray(m.A.sum(1)).ravel()
    deg[deg == 0] = 1
    W = W0.copy()
    for _ in range(iterations):
        W[zone] = (1 - lam) * W[zone] + lam * ((m.A @ W) / deg[:, None])[zone]
    names = m.bone_names
    x = m.V0[:, 0]
    lx = np.median(x[np.argmax(W0, axis=1) == names.index(left_bone)])
    left_side = (x * lx) > 0
    for i, nm in enumerate(names):
        if ("Leg" in nm or "Foot" in nm or "Toes" in nm) and (nm.startswith("Left") or nm.startswith("Right")):
            opp = zone & ((~left_side) if nm.startswith("Left") else left_side)
            W[opp, i] = np.minimum(W[opp, i], W0[opp, i])           # a leg bone never gains weight on the other half
    for v in np.where(zone)[0]:
        row = W[v]
        if (row > 1e-4).sum() > max_influences:
            keep = np.argsort(-row)[:max_influences]
            r = np.zeros_like(row)
            r[keep] = row[keep]
            row = r
        W[v] = row / row.sum()
    return W, zone


def relift_keys(m: Model, W, zones):
    """host correctives lifted out of the body against the NEW weights (joint_correctives.lift_violators); zones = {key: (zone mask, pose)}"""
    from tools.phase import joint_correctives as JC
    out = {}
    for key, (zone, pose) in zones.items():
        i = m.pose_names.index(pose)
        out[key], _n = JC.lift_violators(m.V0, m.F, W, m.mats[i], m.BV[i].astype(float), m.BF, m.corr[key].copy(), zone)
    return out


def distribute_residual(residual, key_weights: dict, key_masks: dict):
    """Split a rest-space residual displacement (N, 3) over the correctives that are ACTIVE at a pose so that sum_k w_k * delta_k = residual wherever any of them reaches the vertex: delta_k = residual * w_k / sum_j w_j^2,
    the sum over the keys j with w_j > 0 whose mask covers the vertex.  Returns {key: delta (N, 3)}."""
    n = len(residual)
    den = np.zeros(n)
    for k, w in key_weights.items():
        if w > 0:
            den += (w * w) * key_masks[k]
    ok = den > 0
    out = {}
    for k, w in key_weights.items():
        d = np.zeros_like(residual)
        if w > 0:
            d[ok] = residual[ok] * (w * key_masks[k][ok] / den[ok])[:, None]
        out[k] = d
    return out


def joint_lift(m: Model, W, keys, zones, poses, *, min_clear=0.004, passes=2, smooth_iters=3, cap=0.030, band_m=0.0):
    """A corrective is lifted out of the body at its OWN pose, but the avatar drives several at once (sit = hip90 + knee90 on both sides, crouch = hip90 .22 + hip110 .78 + knee135): the SUM still clips.  For each combined pose, in
    order, the residual clipping of the summed result is lifted out along the body normal (joint_correctives.lift_violators) and the rest-space residual is distributed back over the keys active at that pose
    (distribute_residual).  poses = [{pose, weights: {host key: weight}}]; zones = {key: (N,) mask}.  Returns new keys."""
    from tools.phase import joint_correctives as JC
    keys = {k: v.copy() for k, v in keys.items()}
    union = np.max([np.asarray(z, float) for z in zones.values()], axis=0) * (np.abs(m.V0[:, 0]) > band_m)      # the symmetry band is never lifted: it is where the two legs part
    masks = {k: (np.asarray(z, float) > 0.5).astype(float) for k, z in zones.items()}
    for _ in range(passes):
        for sp_ in poses:
            i = m.pose_names.index(sp_["pose"])
            hd = sum(float(w) * keys[k] for k, w in sp_["weights"].items())
            tot, _n = JC.lift_violators(m.V0, m.F, W, m.mats[i], m.BV[i].astype(float), m.BF, hd, union, min_clear=min_clear, smooth_iters=smooth_iters, cap=cap)
            resid = tot - hd
            if not np.any(np.abs(resid) > 1e-9):
                continue
            for k, d in distribute_residual(resid, sp_["weights"], masks).items():
                keys[k] = keys[k] + d
    return keys


def metrics(m: Model, W, keys=None, poses=None):
    from tools.phase import joint_correctives as JC
    host = np.where(m.host)[0]
    out = {}
    for p in poses or m.pose_weights:
        P = m.posed(W, p, keys)
        s = m.stretch(P)
        c = JC.clearance(P[host], m.BV[m.pose_names.index(p)].astype(float), m.BF)
        out[p] = {"stretch_max": round(float(s.max()), 2), "edges_over_2x": int((s > 2).sum()), "edges_over_1p5x": int((s > 1.5).sum()), "clipped_fraction": round(float((c < 0).mean()), 4), "clearance_p5_mm": round(float(np.percentile(c, 5)) * 1000, 1)}
    return out


def run(spec):
    m = Model(spec)
    W0 = m.W0
    bad = defect_vertices(m, W0, float(spec.get("stretch_threshold", 2.0)))
    W1, zone = relax_weights(m, W0, bad, frozen_band_m=float(spec.get("frozen_band_m", 0.05)), rings=int(spec.get("rings", 3)), iterations=int(spec.get("iterations", 10)), lam=float(spec.get("lam", 0.5)))
    keys = None
    if spec.get("relift"):
        zn = np.load(spec["relift"]["zones_npz"])
        keys = relift_keys(m, W1, {k: (zn[k].astype(float), pose) for k, pose in spec["relift"]["poses"].items()})
    if spec.get("joint_lift"):
        zn2 = np.load(spec["relift"]["zones_npz"])
        jl = spec["joint_lift"]
        keys = joint_lift(m, W1, keys if keys is not None else m.corr, {k: zn2[k] for k in zn2.files}, jl["poses"], min_clear=float(jl.get("min_clear", 0.004)), passes=int(jl.get("passes", 2)), smooth_iters=int(jl.get("smooth_iters", 3)), cap=float(jl.get("cap", 0.030)), band_m=float(jl.get("band_m", 0.0)))
    rep = {"pose_source": m.pose_source, "defect_vertices": int(bad.sum()), "zone_vertices": int(zone.sum()), "changed_vertices": int((np.abs(W1 - W0).sum(1) > 1e-9).sum()), "before": metrics(m, W0), "after": metrics(m, W1, keys)}
    sh = {}
    for p in ("sit", "crouch"):
        if p in m.pose_weights:
            d = np.linalg.norm(m.posed(W1, p, keys) - m.posed(W0, p), axis=1)[m.host]
            sh[p] = {"mean_mm": round(float(d.mean()) * 1000, 1), "p99_mm": round(float(np.percentile(d, 99)) * 1000, 1), "max_mm": round(float(d.max()) * 1000, 1)}
    rep["posed_surface_shift_vs_before"] = sh
    np.savez(spec["out_npz"], W=W1, zone=zone, defect=bad, host=m.host, bone_names=np.array(m.bone_names), **({"key:" + k: v for k, v in keys.items()} if keys else {}))
    Path(spec["report"]).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))), indent=1))
