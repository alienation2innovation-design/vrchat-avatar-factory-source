"""Offline silhouette-shaping variants on the captured pre-silhouette shell (silhouette_capture.py): roughness (T16 measure on the dense shell), outline (T15 measure) and fit to the shaping target, per variant.
Diagnostic only; nothing here writes geometry into the repo or counts against any allowance.

python -B docs/r14/evidence/f4/support-trace/silhouette_offline.py CAPTURE.pkl OUT.json
"""
import copy
import os
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import opening_defects as OD, s6t_run as T, s6t_shape as SHP, trousers_instruments as TI, visual_defects as VD     # noqa: E402

cap = pickle.loads(Path(sys.argv[1]).read_bytes())
Ws0, G, keep, W, BV, BF, y0, lm, ease = cap["Ws"], cap["G"], cap["keep"], cap["W"], cap["BV"], cap["BF"], cap["y0"], cap["lm"], cap["ease"]
shape_cfg = cap["shape_cfg_full"]
parts = T.body_parts()
ROOT = (7.671434307537441e-05, 0.18132266093577656)
kb = np.zeros(len(BV), bool)
for n in TI.KEEP_PARTS:
    kb |= parts[n]
Fk = G[keep]
zs_ = np.round(np.arange(0.24, float(shape_cfg["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
z_out = tuple(shape_cfg["z_out"])
Z_IN, Z_IND = tuple(shape_cfg.get("z_in", (0.235, 0.25))), tuple(shape_cfg.get("z_in_depth", (0.45, 0.55)))


def targets(P):
    return SHP.build_targets(zs_, P, BV, parts, W, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=BF, shell_F=Fk)


def shape(P, e, hook=None):
    Tt = targets(P)
    if hook:
        Tt = hook(Tt)
    return SHP.shape_to_profile(P, Tt, y0, z_in=Z_IN, z_in_depth=Z_IND, z_out=z_out, ease=e)[0]


def measure(P):
    rough = OD.roughness(P, Fk, ROOT, 1.07)
    t15 = VD.transition_defects(P, Fk, 1.0, exclude_xy=np.asarray(ROOT), body=(BV, BF, kb))
    Tt = targets(P)
    mis = np.abs(Tt["cur"][:, :4] - Tt["tgt"][:, :4]) * 1000.0
    sel = (zs_ >= 0.3) & (zs_ <= 0.99)
    zoneA, zoneB = (zs_ >= 0.30) & (zs_ < 0.78), (zs_ >= 0.78) & (zs_ <= 0.95)
    deficit = np.maximum(np.stack([Tt["tgt"][:, 2] - Tt["cur"][:, 2], Tt["cur"][:, 3] - Tt["tgt"][:, 3]], 1), 0.0) * 1000.0      # extreme standing INSIDE its depth target (the retopology later has to push it out)
    return {"deficit_B_max_mm": round(float(np.nanmax(deficit[zoneB])), 2), "deficit_B_p95_mm": round(float(np.nanpercentile(deficit[zoneB], 95)), 2), "misfit_A_p95_mm": round(float(np.nanpercentile(mis[zoneA], 95)), 2), "misfit_B_p95_mm": round(float(np.nanpercentile(mis[zoneB], 95)), 2), "misfit_B_max_mm": round(float(np.nanmax(mis[zoneB])), 2), "T16_share_over_1mm": round(rough["share_over_1mm"], 4), "T16_p90_mm": round(rough["p90_mm"], 3), "T15_max_slope": round(t15.get("max_abs_slope", float("nan")), 3), "T15_pinches": t15.get("pinches") if isinstance(t15.get("pinches"), int) else None,
            "T15_worst": [t15.get("worst_direction"), t15.get("worst_z")], "target_misfit_p95_mm": round(float(np.nanpercentile(mis[sel], 95)), 2), "target_misfit_max_mm": round(float(np.nanmax(mis[sel])), 2)}


def passes(n, e=ease, hook=None):
    P = Ws0.copy()
    out = []
    for _ in range(n):
        P = shape(P, e, hook)
        out.append(measure(P))
    return P, out


from scipy import ndimage as ndi


def smoothing_hook(cols, sigma, z_lo=0.0, z_hi=9.0, one_sided=False):
    """tgt' = cur + S(tgt - cur): the shift table smoothed along z for the chosen extreme columns, only inside [z_lo, z_hi] (blended over 3 bins)."""
    def hook(Tt):
        Tt = dict(Tt)
        cur = np.stack([SHP._fill(Tt["cur"][:, k]) for k in range(4)], 1)
        tgt = np.stack([SHP._fill(Tt["tgt"][:, k]) for k in range(4)], 1)
        d = tgt - cur
        ds = ndi.gaussian_filter1d(d, sigma, axis=0, mode="nearest")
        w = ((zs_ >= z_lo) & (zs_ <= z_hi)).astype(float)
        w = ndi.gaussian_filter1d(w, 3.0)
        new = d.copy()
        for k in cols:
            sm = ds[:, k]
            if one_sided:                                   # never less outward than the raw shift: back (col 2) outward = +, front (col 3) outward = -
                sm = np.maximum(sm, d[:, k]) if k == 2 else np.minimum(sm, d[:, k]) if k == 3 else sm
            new[:, k] = (1 - w) * d[:, k] + w * sm
        tg = Tt["tgt"].copy()
        tg[:, :4] = cur + new
        Tt["tgt"] = tg
        return Tt
    return hook


res = {"before_shaping": measure(Ws0)}
variants = {"production_3_passes": (3, ease, None)} if os.environ.get("VARIANTS") not in ("2", "3") else {}
import os
EXTRA = os.environ.get("VARIANTS") == "2"
V3 = os.environ.get("VARIANTS") == "3"
SETS = (("depth_s3_z_ge_0.78", (2, 3), 3.0, 0.78, 9), ("back_s4_z_ge_0.78", (2,), 4.0, 0.78, 9)) if not EXTRA else (("depth_s4_z_ge_0.78", (2, 3), 4.0, 0.78, 9), ("depth_s6_z_ge_0.78", (2, 3), 6.0, 0.78, 9), ("depth_s4_z_ge_0.74", (2, 3), 4.0, 0.74, 9), ("depth_s4_z_0.78_1.03", (2, 3), 4.0, 0.78, 1.03), ("back_s6_z_ge_0.78", (2,), 6.0, 0.78, 9))
if V3:
    SETS = (("depth_s6_z_ge_0.78", (2, 3), 6.0, 0.78, 9, False), ("depth_s6_onesided", (2, 3), 6.0, 0.78, 9, True), ("depth_s4_onesided", (2, 3), 4.0, 0.78, 9, True))
else:
    SETS = tuple(x + (False,) for x in SETS)
for nm, cols, sg, lo, hi, os_ in SETS:
    variants[nm] = (3, ease, smoothing_hook(cols, sg, lo, hi, os_))
for name, (n, e, hook) in variants.items():
    _, rows = passes(n, e, hook)
    res[name] = rows
    print(name, json.dumps(rows), flush=True)
Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=float) + chr(10), encoding="utf-8", newline=chr(10))
