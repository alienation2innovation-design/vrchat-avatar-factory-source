"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes): where is each ring family supported by the ACTUAL body, and what does the profile stage do to the saved a2 source at several family-window placements?

python -B docs/r14/evidence/f4/support-trace/window_diagnostic.py
Reads cycle-2 attempt a2's derivation receipt and source (scratch) and the ship body; writes window-diagnostic.json beside this file.  Production code only: s6_profile (repaired), garment_support, deformation_integrity.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6_profile as PR, s6t_landmarks as LM
from tools.phase import s6_garment_derive as S6, s6_shell as SH
from tools.phase import deformation_integrity as DI, garment_support as GS
from tools.phase.s6t_run import body_parts, weld_map

PIECE = Path("C:/Users/developer/AppData/Local/Temp/claude/cycle2/a2")
OUT = Path(__file__).with_name("window-diagnostic.json")
receipt = json.loads((PIECE / "trousers.derivation.json").read_text())
r = receipt["registration"]
v, f, uv, tex = S6.load_generation(receipt["source_path"])
v = LM.apply_piecewise(v, r["zmin_src"], r["piecewise"], *r["centre_src"], r["y0"])
w, inv, g = weld_map(v, f)
body = np.load("C:/s/z1/lod-z2.npz")
bv, bf = body["V"].astype(float), body["F"]
parts0 = body_parts()
parts, crotch = GS.with_upper_legs(bv, bf, parts0)
keep, _ = SH.open_generation(w, g, r["anchors"], None)
used = np.unique(g[keep].ravel())
gk = g[keep]
tail = parts0["tail"]
txy = bv[tail & (bv[:, 2] > 0.8)][:, :2].mean(0)
base = receipt["profile"]["params"]
out = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "crotch_z_m": crotch,
       "labels_z": {n: [float(bv[m, 2].min()), float(bv[m, 2].max())] for n, m in parts0.items() if n in ("thighs", "torso", "lower-legs")},
       "upper_legs_z": [float(bv[parts["upper-legs"], 2].min()), float(bv[parts["upper-legs"], 2].max())], "upper_legs_vertices": int(parts["upper-legs"].sum()),
       "variants": {}}


def outline(P):
    """per 10 mm height: lateral half-width (mm) and front/back extent (mm), tail zone excluded."""
    Pk = P[used]
    far = np.hypot(Pk[:, 0] - txy[0], Pk[:, 1] - txy[1]) > 0.09
    rows = {}
    for lo in np.arange(0.66, 0.97, 0.01):
        m = far & (Pk[:, 2] >= lo) & (Pk[:, 2] < lo + 0.01)
        if m.sum() < 8:
            continue
        rows[round(float(lo), 2)] = [round(float(np.abs(Pk[m, 0]).max()) * 1000, 1), round(float(Pk[m, 1].min()) * 1000, 1), round(float(Pk[m, 1].max()) * 1000, 1)]
    return rows


def slopes(rows):
    ks = sorted(rows)
    return max((abs(rows[b][0] - rows[a][0]) / 10.0 for a, b in zip(ks, ks[1:])), default=None)


out["source_outline"] = outline(w)
out["source_max_lateral_slope"] = slopes(out["source_outline"])
for name, pel_lo, leg_hi in (("a2_as_run", 0.86, 0.90), ("f4_default", 0.76, 0.84), ("cross_fork_a", 0.74, 0.82), ("cross_fork_b", 0.76, 0.82), ("cross_fork_c", 0.72, 0.80)):
    params = copy.deepcopy(base)
    params["z_pel_lo"], params["z_leg_hi"] = pel_lo, leg_hi
    rec = {"z_pel_lo": pel_lo, "z_leg_hi": leg_hi}
    for label, p in (("labels_only", parts0), ("with_upper_legs", parts)):
        try:
            model = PR.build(w[used], bv, p, params, BF=bf)
            prof = w.copy()
            prof[used] = PR.apply(w[used], model)                      # as the writer does: the open shell only
            rec[label] = {"status": "BUILT"}
            try:
                rec[label]["integrity"] = DI.require_intact(w, prof, gk, stage="profile")
            except DI.DeformationError as exc:
                rec[label]["integrity"] = {"pass": False, **{k: exc.report.get(k) for k in ("problems", "max_edge_stretch", "newly_collapsed_faces")}}
            rows = outline(prof)
            rec[label]["max_lateral_slope"] = slopes(rows)
            rec[label]["outline_mm"] = rows
        except PR.ProfileSupportError as exc:
            rec[label] = {"status": "REFUSED_UNSUPPORTED_BODY", "reason": str(exc)}
    out["variants"][name] = rec
    print(name, {k: (v_.get("status"), (v_.get("integrity") or {}).get("max_edge_stretch"), v_.get("max_lateral_slope")) for k, v_ in rec.items() if isinstance(v_, dict) and "status" in v_}, flush=True)
OUT.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("crotch z", crotch, "upper-legs z", out["upper_legs_z"], "source lateral slope", out["source_max_lateral_slope"])
