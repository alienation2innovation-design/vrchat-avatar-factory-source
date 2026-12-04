"""HOST DIAGNOSTIC (no writer, no Blender, no candidate bytes, no render): the step in the first silhouette pass at z 0.78 on the BACK of the shell.

Below the gather corridor (z < ease z0 = 0.78) the back (+y) extent is aimed at max(body + hug, RAW source depth) and may only move outward; inside the corridor it is aimed at the shell's own smoothed depth easing to the body offset and
may move either way.  The two rules disagree at z0, so the back extreme moves outward ~26 mm just below 0.78 and ~0 just above.  This script prints the per-height depth table (shell, raw, body, targets) and tests, in memory, two
continuous alternatives for the target below z0 (neither is adopted).

python -B docs/r14/evidence/f4/support-trace/back_depth_step.py     writes back-depth-step.json beside this file."""
import json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
from tools.phase import s6t_shape as SHP

OUT = Path(__file__).with_name("back-depth-step.json")
CACHE = Path("C:/Users/developer/AppData/Local/Temp/claude/C--Projects-vrchat-avatar-factory-worktrees-relay-producer-integration/8ef75458-53f6-469a-be5f-6413c8b2ff82/scratchpad/stages.npz")
Wenv = np.load(CACHE)["Wenv"]
sc, lm, ease = r["shape_cfg"], r["landmarks"], r["shape_cfg"]["ease"]
RIM = 1.012
SHP.Z_TOL_RAMP = tuple(sc.get("tol_ramp", SHP.Z_TOL_RAMP))
zs_ = np.round(np.arange(0.24, float(sc["z_out"][1]) + 0.0101, float(ease.get("grid_step_m", 0.002))), 4)
T = SHP.build_targets(zs_, Wenv, bv, parts, v, lm["z_crotch"], lm["z_cuff"], ease=ease, BF=bf, shell_F=gk)
e = np.unique(np.sort(np.vstack([gk[:, [0, 1]], gk[:, [1, 2]], gk[:, [2, 0]]]), axis=1), axis=0)
sel = (zs_ >= 0.70) & (zs_ <= 0.86)
rep = {"kind": "HOST_DIAGNOSTIC_NO_CANDIDATE", "back_depth_table_mm": [
    {"z": float(z), "shell_back": round(float(T["cur"][i, 2]) * 1000, 1), "raw_back": round(float(T["raw"][i, 2]) * 1000, 1), "body_back": round(float(T["body"][i, 2]) * 1000, 1), "target_back": round(float(T["tgt"][i, 2]) * 1000, 1)}
    for i, z in enumerate(zs_) if sel[i] and (round(z * 1000) % 10 == 0 or abs(z - 0.78) < 0.0045)]}
for row in rep["back_depth_table_mm"]:
    print(row, flush=True)


def run(T_, label):
    SHP.Z_TOL_RAMP = tuple(sc.get("tol_ramp", SHP.Z_TOL_RAMP))
    P4, si = SHP.shape_to_profile(Wenv, T_, r["y0"], z_in=tuple(sc.get("z_in", (0.235, 0.25))), z_in_depth=tuple(sc.get("z_in_depth", (0.45, 0.55))), z_out=tuple(sc["z_out"]), ease=ease)
    old = np.linalg.norm(Wenv[e[:, 0]] - Wenv[e[:, 1]], axis=1); new = np.linalg.norm(P4[e[:, 0]] - P4[e[:, 1]], axis=1)
    ok = old > 1e-8
    ratio = np.divide(new, old, out=np.ones_like(old), where=ok)
    mid = 0.5 * (Wenv[e[:, 0]] + Wenv[e[:, 1]])
    st = ok & (ratio > 4) & (mid[:, 2] <= RIM)
    d = np.linalg.norm(P4 - Wenv, axis=1)
    back = {}
    for lo in np.round(np.arange(0.70, 0.90, 0.02), 2):
        m = (P4[used][:, 2] >= lo) & (P4[used][:, 2] < lo + 0.02)
        back[str(lo)] = round(float(P4[used][m, 1].max()) * 1000, 1) if m.any() else None
    out = {"label": label, "stretched_gt4x_retained": int(st.sum()), "new_gt_12mm": int((st & (new > 0.012)).sum()), "new_mm_max": round(float(new[st].max() * 1000), 1) if st.any() else None, "max_shift_mm": round(float(si["max_shift_mm"]), 1),
           "shift_mm_p95_z_0.76_0.78_vs_0.78_0.80": [round(float(np.percentile(d[used][(Wenv[used][:, 2] >= lo) & (Wenv[used][:, 2] < lo + 0.02)], 95)) * 1000, 1) for lo in (0.76, 0.78)], "back_extent_after_mm_by_0.02": back}
    print(json.dumps(out), flush=True)
    return out


rep["as_run"] = run(T, "as run: raw-depth target below z0, shell-depth ramp above")
# alternative 1: below z0 aim the back at the shell's own smoothed depth too (no pull-out to the raw generation)
T1 = {k: (np.array(v_, copy=True) if isinstance(v_, np.ndarray) else v_) for k, v_ in T.items()}
yb = T["body"][:, 2] + float(ease.get("hug_m", SHP.HUG_M))
ref_b = SHP._moving_mean(np.where(np.isfinite(T["cur"][:, 2]), T["cur"][:, 2], yb), zs_, SHP.DEPTH_REF_WINDOW_M)
below = zs_ < ease["z0"]
T1["tgt"][below, 2] = np.fmax(yb, ref_b)[below]
rep["alt1_shell_depth_below_z0"] = run(T1, "alt 1: below z0 the back aims at the shell's own smoothed depth (no pull-out)")
# alternative 2: blend the raw-depth target into the shell-depth target over the 60 mm below z0
T2 = {k: (np.array(v_, copy=True) if isinstance(v_, np.ndarray) else v_) for k, v_ in T.items()}
s = SHP._smooth(None, (zs_ - (ease["z0"] - 0.06)) / 0.06)
T2["tgt"][below, 2] = ((1 - s) * T["tgt"][:, 2] + s * np.fmax(yb, ref_b))[below]
rep["alt2_blend_over_60mm_below_z0"] = run(T2, "alt 2: raw-depth target blended into the shell-depth target over the 60 mm below z0")
OUT.write_text(json.dumps(rep, indent=1, default=float) + "\n", encoding="utf-8", newline="\n")
print("wrote", OUT)
