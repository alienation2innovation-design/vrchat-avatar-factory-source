"""DIAGNOSTIC FIGURE (measurements, not a render of a candidate): the lateral outline through the hip transition for the registered source, the saved f4 and a2 prefits and the supported disjoint-family profile stage, with the
body's crotch, the two window placements and the leg evidence per height.  python -B docs/r14/evidence/f4/support-trace/figure.py"""
import copy, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHIP = Path("C:/Projects/vrchat-avatar-factory/builds/_work/base-v1/clothing-ready/ship/pieces-f4")
zs = np.arange(0.60, 1.00, 0.01)


def half_width(P, mask=None):
    far = np.hypot(P[:, 0] - txy[0], P[:, 1] - txy[1]) > 0.09
    out = []
    for lo in zs:
        m = far & (P[:, 2] >= lo) & (P[:, 2] < lo + 0.01)
        out.append(np.abs(P[m, 0]).max() * 1000 if m.sum() > 8 else np.nan)
    return np.array(out)


lowerbody = parts0["thighs"] | parts0["lower-legs"] | parts0["torso"]
lowerbody &= np.abs(bv[:, 0]) < 0.3                       # the torso label also holds a few arm-side vertices
curves = {"body (lower body skin)": half_width(bv[lowerbody]),
          "registered Meshy source (before any fit)": half_width(w[used])}
for name, path in (("f4 prefit (Gary rejected)", SHIP / "trousers.prefit.npz"), ("a2 prefit (cycle 2)", PIECE / "trousers.prefit.npz")):
    if Path(path).is_file():
        curves[name] = half_width(np.load(path)["V"].astype(float))
params = copy.deepcopy(base)
params.update(dict(z_leg_hi=0.78, z_pel_lo=0.82, leg_fade=(0.70, 0.78), pel_fade=(0.82, 0.90)))
m = PR.build(w[used], bv, parts, params, BF=bf)
Ws = w.copy()
Ws[used] = PR.apply(w[used], m)
curves["disjoint-family profile stage (supported body, in memory)"] = half_width(Ws[used])

RECON = json.loads(Path(__file__).with_name("codex-reconcile.json").read_text())          # codex_reconcile.py: displacement table, stage-by-stage half-widths and the B2 sheet
rows_ = RECON["transition_halfwidth"]["rows"]
fig = plt.figure(figsize=(17, 9.5))
gs = fig.add_gridspec(2, 2, width_ratios=[3, 2], height_ratios=[3, 1.35])
ax = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[1, 0])]
style = {"body (lower body skin)": ("k", 2.5, "-"), "registered Meshy source (before any fit)": ("#888", 1.5, "--"), "f4 prefit (Gary rejected)": ("#d62728", 2, "-"),
         "a2 prefit (cycle 2)": ("#ff7f0e", 2, "-"), "disjoint-family profile stage (supported body, in memory)": ("#1f77b4", 2.5, "-")}
for k, v in curves.items():
    c, lw, ls = style[k]
    lab_ = "profile stage, figure windows 0.70-0.78 / 0.82-0.90 (in memory; moves the source up to 44 mm below 0.78)" if k.startswith("disjoint") else k
    ax[0].plot(zs + 0.005, v, color=c, lw=lw, ls=ls, label=lab_)
zr = [x["z_bin_centre"] for x in rows_]
ax[0].plot(zr, [x["b2_sheet_mm"] for x in rows_], color="#9467bd", lw=2.2, ls="-.", label="B2 sheet half-width (approved reference, scaled by the leg unit)")
ax[0].plot(zr, [x["after_shape_stage_mm"] for x in rows_], color="#2ca02c", lw=2, ls="-", label="after envelope + 3 eased silhouette passes (in memory, lobe flatten not replayed)")
ax[0].set_xlim(0.60, 1.02)
ax[0].axvspan(0.86, 0.90, color="#ff7f0e", alpha=0.12, label="a2 ring-family window (0.86-0.90): no leg evidence above the crotch")
ax[0].axvspan(0.70, 0.78, color="#1f77b4", alpha=0.10, label="leg fade-out (proposed)")
ax[0].axvspan(0.82, 0.90, color="#2ca02c", alpha=0.10, label="pelvis fade-in (proposed)")
ax[0].axvspan(0.93, 0.95, color="#d62728", alpha=0.10, label="hug ramp 0.93-0.95 (pelvis fit = intent zone C start)")
ax[0].axvline(0.8316, color="k", ls=":", lw=1)
ax[0].text(0.8316, 232, " body crotch 0.832 (measured: two leg loops -> one)", fontsize=8)
ax[0].set_xlabel("height z (m)")
ax[0].set_ylabel("half-width |x| (mm), tail zone excluded")
ax[0].set_title("Lateral outline through the hip transition (measurements, not renders)")
ax[0].legend(fontsize=6.6, loc="lower left", framealpha=0.95)
ax[0].grid(alpha=0.3)
disp = RECON["displacement_figure_windows"]["bins"]
zc_ = [(b["z"][0] + b["z"][1]) / 2 for b in disp]
ax[2].bar(zc_, [b["max_mm"] for b in disp], width=0.018, color="#1f77b4", alpha=0.35, label="max displacement")
ax[2].bar(zc_, [b["p95_mm"] for b in disp], width=0.018, color="#1f77b4", label="95th percentile")
ax[2].set_xlim(0.60, 1.02)
ax[2].set_xlabel("height z (m)")
ax[2].set_ylabel("source displacement (mm)")
ax[2].set_title("Profile-stage displacement of the Meshy source (same windows): only z 0.78-0.82 is left unmoved", fontsize=9)
ax[2].legend(fontsize=8)
ax[2].grid(alpha=0.3)

# leg evidence per 10 mm row: body vertices vs surface points of the left leg family
legb = parts["thighs"] | parts["lower-legs"] | parts["upper-legs"]
LP = GS.surface_points(bv, bf, legb)
lab = parts0["thighs"] | parts0["lower-legs"]
rows = np.arange(0.40, 0.90, 0.01)
n_lab = [int(((bv[:, 2] >= z) & (bv[:, 2] < z + 0.01) & lab & (bv[:, 0] > 0.003)).sum()) for z in rows]
n_vert = [int(((bv[:, 2] >= z) & (bv[:, 2] < z + 0.01) & legb & (bv[:, 0] > 0.003)).sum()) for z in rows]
n_surf = [int(((LP[:, 2] >= z) & (LP[:, 2] < z + 0.01) & (LP[:, 0] > 0.003)).sum()) for z in rows]
ax[1].semilogy(rows + 0.005, np.maximum(n_lab, 0.8), color="#d62728", lw=2, label="labelled thighs/lower-legs vertices (what the fit had)")
ax[1].semilogy(rows + 0.005, np.maximum(n_vert, 0.8), color="#ff7f0e", lw=2, label="+ geometric upper legs (vertices)")
ax[1].semilogy(rows + 0.005, np.maximum(n_surf, 0.8), color="#1f77b4", lw=2.5, label="body surface points (0.004 m spacing)")
ax[1].axvline(0.8316, color="k", ls=":", lw=1)
ax[1].set_xlabel("height z (m)")
ax[1].set_ylabel("left-leg evidence points per 10 mm row (log)")
ax[1].set_title("Leg evidence per row: the label stops at z 0.717")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)
fig.tight_layout()
out = Path(__file__).with_name("support-trace-figure.png")
fig.savefig(out, dpi=110)
print(out)
